"""Route choice: OD paths, detours at controller nodes, turn probabilities and turning fractions."""

import logging
import math
from dataclasses import dataclass, field, fields

import networkx as nx
import numpy as np
from collections import defaultdict
from heapq import heappush, heappop
from pednstream.ltm.link import VirtualLink
from pednstream.ltm.node import Node

logger = logging.getLogger(__name__)

# How detours at controller nodes avoid the existing paths (see PathFinder._detour_graph).
DETOUR_EXPLORATION_MODES = ("penalize", "remove")


@dataclass(frozen=True)
class PathFinderParams:
    """Route-choice parameters: the ``simulation.path_finder`` section of the configuration.

    Turn utilities are ``alpha * distance + beta * congestion - omega * capacity`` plus
    normal noise of ``std_dev``. Distance (remaining, to the destination) and capacity are
    each turn's share of the sum over the turns of the choice; congestion is the next link's
    normalized density, from 0 (critical density or less) to 1 (jam density). Turn
    probabilities are proportional to ``exp(-temp * utility)``.

    Attributes:
        k_paths: Number of shortest paths per OD pair.
        temp: Temperature of the logit model: the higher, the sharper the choice.
        alpha: Weight of the remaining distance.
        beta: Weight of the congestion (normalized density) of the next link.
        omega: Weight of the capacity of the next link.
        std_dev: Standard deviation of the noise added to each turn utility (0: none).
        controller_k_paths: Maximum number of detour paths added per controller node.
        detour_exploration_mode: How detours avoid the existing paths of an OD pair:
            "penalize" makes their edges longer, "remove" takes them out of the search.
        detour_penalty_factor: Largest weight multiplier for penalized edges.
        max_detour_paths: Paths tried from each neighbor of a controller node.

    Raises:
        ValueError: If a value is out of range or the detour mode is unknown.
    """

    k_paths: int = 3
    temp: float = 0.1
    alpha: float = 1.0
    beta: float = 0.05
    omega: float = 0.05
    std_dev: float = 0
    controller_k_paths: int = 100
    detour_exploration_mode: str = "penalize"
    detour_penalty_factor: float = 2
    max_detour_paths: int = 3

    def __post_init__(self) -> None:
        """Check the values that would make route choice fail or misbehave."""
        if self.detour_exploration_mode not in DETOUR_EXPLORATION_MODES:
            raise ValueError(
                f"detour_exploration_mode must be one of {DETOUR_EXPLORATION_MODES}, "
                f"got {self.detour_exploration_mode!r}"
            )
        for name in ("k_paths", "max_detour_paths"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if self.controller_k_paths < 0:
            raise ValueError(f"controller_k_paths must be >= 0, got {self.controller_k_paths}")
        if self.std_dev < 0:
            raise ValueError(f"std_dev must be >= 0, got {self.std_dev}")

    @classmethod
    def from_mapping(cls, values) -> "PathFinderParams":
        """Build from a mapping such as the YAML section; unknown keys are an error.

        Args:
            values (Mapping | None): Parameter names and values; None gives the defaults.

        Returns:
            PathFinderParams: The parameters, with defaults for the missing ones.

        Raises:
            ValueError: If a key is not a parameter, or a value is invalid.
        """
        values = dict(values or {})
        valid = [f.name for f in fields(cls)]
        unknown = sorted(set(values) - set(valid), key=str)
        if unknown:
            raise ValueError(f"unknown parameter(s) {unknown}; valid ones are {valid}")
        return cls(**values)


@dataclass
class NodeTurnState:
    """Route-choice state of one intersection node, kept by the PathFinder.

    Built once by PathFinder.calculate_turn_probabilities; the probabilities are updated
    every step. "up"/"down" are the upstream/downstream node ids of a turn, -1 for the
    virtual link of an origin/destination.

    Attributes:
        ods_in_turns: {(up, down): {od_pair, ...}}: OD pairs whose paths make each turn.
        turns_distances: {od_pair: {up: {down: distance}}}: shortest remaining distance to
            the destination after each turn.
        up_od_probs: {up: {od_pair: P(od | up)}}: share of each OD pair in the flow coming
            from each upstream node, from the OD flows of the current step.
        node_turn_probs: {od_pair: {(up, down): P(down | up, od)}}: turn probabilities.
        current_turn_probs_step: {od_pair: step}: step of the last update of the turn
            probabilities of each OD pair.
        upstream_nodes: Upstream node id of each incoming link, in link order.
        downstream_nodes: Downstream node id of each outgoing link, in link order.
            Both are taken from the node's links when the state is created (at setup):
            the topology does not change during a run.
    """

    ods_in_turns: dict = field(default_factory=dict)
    turns_distances: dict = field(default_factory=dict)
    up_od_probs: defaultdict = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))
    node_turn_probs: dict = field(default_factory=dict)
    current_turn_probs_step: dict = field(default_factory=dict)
    upstream_nodes: list = field(default_factory=list)
    downstream_nodes: list = field(default_factory=list)


def k_shortest_paths(graph, origin, dest, k) -> list:
    """Find k shortest paths using Yen's algorithm with priority queue.
    
    Slower than the enumerate_shortest_simple_paths function.
    
    Args:
        graph (nx.DiGraph): Directed graph.
        origin (int): Source node id.
        dest (int): Target node id.
        k (int): Number of shortest paths to find.

    Returns:
        list[list[int]]: List of paths (each path is a list of node ids).
    
    """
    # Initialize
    A = []  # List of shortest paths found
    B = []  # Priority queue of candidate paths
    candidate_paths = {}  # Store candidate paths by ID
    next_path_id = 0  # Simple counter for path IDs
    found_paths = set()  # Keep track of paths we've already found

    # Find the shortest path using Dijkstra
    try:
        shortest_path = nx.shortest_path(graph, origin, dest, weight="weight")
        shortest_dist = nx.shortest_path_length(graph, origin, dest, weight="weight")
        path_tuple = tuple(shortest_path)  # Convert to tuple for hashing
        found_paths.add(path_tuple)
        candidate_paths[next_path_id] = (shortest_dist, shortest_path)
        A.append((shortest_dist, shortest_path))
        next_path_id += 1
    except nx.NetworkXNoPath:
        return []

    # ===== KEY PART: FINDING K DIFFERENT PATHS =====
    while len(A) < k:
        if not A:
            break

        prev_path = A[-1][1]

        for i in range(len(prev_path) - 1):
            spur_node = prev_path[i]
            spur_node_next = prev_path[
                i + 1
            ]  # set the distance between deviation node and the next node to inf

            root_path = prev_path[: i + 1]
            edges_removed = []
            nodes_removed = []

            # Remove nodes in root_path to avoid loops
            for node in root_path[:-1]:  # Exclude spur_node
                if node != spur_node and graph.has_node(node):
                    # Save all edges connected to this node before removing it
                    for neighbor in list(graph.neighbors(node)):
                        if graph.has_edge(node, neighbor):
                            edge_data = graph[node][
                                neighbor
                            ].copy()  # Copy edge attributes
                            edges_removed.append((node, neighbor, edge_data))

                    # Also save incoming edges (for directed graphs)
                    for neighbor in list(graph.predecessors(node)):
                        if graph.has_edge(neighbor, node):
                            edge_data_inv = graph[neighbor][node].copy()
                            edges_removed.append((neighbor, node, edge_data_inv))

                    nodes_removed.append(node)
                    graph.remove_node(node)

            # Handle the direct edge between spur_node and next node
            if graph.has_edge(spur_node, spur_node_next):
                original_weight = graph[spur_node][spur_node_next].get("weight", 1)
                graph[spur_node][spur_node_next]["weight"] = (
                    np.inf
                )  # Set to infi to avoid this edge

            try:
                spur_path = nx.shortest_path(graph, spur_node, dest, weight="weight")
                total_path = root_path[:-1] + spur_path

                # Restore removed nodes and their edges
                for node in nodes_removed:
                    graph.add_node(node)

                # Restore all removed edges
                for u, v, edge_data in edges_removed:
                    graph.add_edge(u, v, **edge_data)

                if tuple(total_path) in found_paths:
                    continue
                total_dist = sum(
                    graph[total_path[i]][total_path[i + 1]].get("weight", 1)
                    for i in range(len(total_path) - 1)
                )

                # Store the candidate path with next available ID
                candidate_paths[next_path_id] = (total_dist, total_path)
                heappush(B, (total_dist, next_path_id))
                next_path_id += 1
            except nx.NetworkXNoPath:
                pass
            finally:
                # Restore the edge weight
                if graph.has_edge(spur_node, spur_node_next):
                    graph[spur_node][spur_node_next]["weight"] = original_weight

        if B:
            # Get the shortest candidate from priority queue
            _, candidate_id = heappop(B)
            candidate = candidate_paths[candidate_id]
            path_tuple = tuple(candidate[1])
            if path_tuple not in found_paths:
                found_paths.add(path_tuple)
                A.append(candidate)

    return [path for _, path in A]


def enumerate_shortest_simple_paths(graph, origin, dest, max_paths=None) -> list:
    """Return the shortest simple paths from origin to destination, shortest first.

    Used to generate the paths of the OD pairs and the detours at controller nodes.

    Args:
        graph (nx.DiGraph): Directed graph, edge lengths in the "weight" attribute.
        origin (int): Source node id.
        dest (int): Target node id.
        max_paths (int, optional): Maximum number of paths to return. Without it every
            simple path is enumerated, which can be exponential in the graph size.

    Returns:
        list[list[int]]: List of paths (each path is a list of node ids); empty when the
        destination cannot be reached.
    """
    paths = []
    # shortest_simple_paths is a generator: NetworkXNoPath is raised while iterating.
    # NodeNotFound (an unknown origin or destination) is left to propagate.
    try:
        for path in nx.shortest_simple_paths(graph, origin, dest, weight="weight"):
            paths.append(path)
            if max_paths is not None and len(paths) >= max_paths:
                # TODO: commented-out code, to be reviewed by an expert (keep or remove).
                # print(f"Early stopping: Found {len(paths)} paths")
                break
    except nx.NetworkXNoPath:
        return []
    return paths


class PathFinder:
    """Handles path finding and path-related operations."""

    def __init__(
        self,
        links,
        params: "PathFinderParams | None" = None,
        controller_nodes=None,
        controller_links=None,
        od_manager=None,
    ):
        """Initialize the PathFinder with network links and parameters.
        
        Args:
            links (dict): Dictionary of links {(start_node, end_node): Link}.
            params (PathFinderParams, optional): Route-choice parameters; None gives the
                defaults.
            controller_nodes (Iterable[int], optional): Node IDs where detour paths are
                added (see expand_controller_paths). The Simulation passes the controller
                nodes plus both ends of every controller link (see ltm.simulation).
            controller_links (list, optional): IDs of the controller links (separators).
            od_manager (ODManager, optional): OD flows, needed to update turning fractions
                during the run (set_turning_fractions).
        

        Raises:
            TypeError: If params is not a PathFinderParams (e.g. a dict: use
                PathFinderParams.from_mapping).
        """
        if params is None:
            params = PathFinderParams()
        elif not isinstance(params, PathFinderParams):
            raise TypeError(
                f"params must be a PathFinderParams, got {type(params).__name__}; "
                "for a dict of values use PathFinderParams.from_mapping(values)"
            )
        self.params = params
        self.od_manager = od_manager
        self.od_paths = {}  # {(origin, dest): [path1, path2, ...]}
        self.graph = self._create_graph(links)
        self.links = links
        self.nodes_in_paths = set()
        self.node_to_od_pairs = {}  # {node_id: set((o1,d1), (o2,d2), ...)}, to get the relevant od pairs for the node
        self.turn_states = {}  # {node_id: NodeTurnState}, for the intersection nodes on paths
        self._initialized = False  # Add initialization flag
        self._link_cache_step = -1  # Last timestep for which link cache was built
        self._link_density_cache = {}  # {(node_id, down_node): normalized_density}
        self._link_capacity_cache = {}  # {(node_id, down_node): capacity}
        self._od_cache_step = -1  # Last timestep for which the OD flow cache was built
        self._od_manager_cache = {}  # {(origin, dest): flow}

        # Route-choice parameters are read from self.params (see PathFinderParams).
        # TODO: to be reviewed by an expert: epsilon is drawn here but never used. Removing
        # the draw would change the results of seeded runs (one draw fewer from NumPy's
        # global generator), so it is kept for now.
        self.epsilon = np.random.normal(0, params.std_dev)

        # Controller configuration
        self.controller_nodes = controller_nodes
        self.controller_links = controller_links
        self.controllers_enabled = (
            True if controller_nodes or controller_links else False
        )

    def _create_graph(self, links) -> nx.DiGraph:
        """Convert network to NetworkX graph.

        Args:
            links (dict): Dictionary of links {(start_node, end_node): Link}.

        Returns:
            nx.DiGraph: Directed graph, link lengths in the "weight" edge attribute.
        """
        G = nx.DiGraph()
        for (start, end), link in links.items():
            G.add_edge(start, end, weight=link.length)
        return G

    def is_controller_node(self, node_id) -> bool:
        """Check if a node is a controller node.

        Args:
            node_id: Node ID to check
        
        Returns:
            bool: True if node is a controller
        """
        if not self.controllers_enabled:
            return False

        if node_id not in self.controller_nodes:
            return False

        return True

    def find_od_paths(self, od_pairs, nodes) -> None:
        """Find k shortest paths and track which nodes and their OD pairs.

        Args:
            od_pairs (list): List of (origin, destination)
            nodes (dict): Dictionary of Node instances {node_id: Node}
        """
        for origin, dest in od_pairs:
            # TODO: commented-out code, to be reviewed by an expert (keep or remove).
            # paths = k_shortest_paths(self.graph, origin, dest, k=self.params.k_paths)
            paths = enumerate_shortest_simple_paths(
                self.graph, origin, dest, max_paths=self.params.k_paths
            )
            if not paths:
                logger.warning("No path found between %s and %s", origin, dest)
            self.od_paths[(origin, dest)] = paths
            self._register_paths((origin, dest), paths)

        # expand the paths at controller nodes
        if not self._initialized and self.controllers_enabled:
            for node in self.controller_nodes:
                total_paths_added = 0
                # A controller on no OD path has nothing to expand.
                for od_pair in self.node_to_od_pairs.get(node, ()):
                    remaining_budget = self.params.controller_k_paths - total_paths_added
                    if remaining_budget <= 0:
                        break  # Reached limit for this controller node
                    num_paths_before = len(self.od_paths[od_pair])
                    self.expand_controller_paths(nodes[node], od_pair, max_paths=remaining_budget)
                    num_paths_after = len(self.od_paths[od_pair])
                    paths_added = num_paths_after - num_paths_before
                    total_paths_added += paths_added
                    logger.debug(
                        "Controller node %s: added %d detour path(s) for OD %s (total %d/%d)",
                        node, paths_added, od_pair, total_paths_added, self.params.controller_k_paths,
                    )
        # Calculate and store turn probabilities for all nodes in paths
        self.calculate_all_turn_probs(nodes=nodes)

    def _register_paths(self, od_pair, paths) -> None:
        """Record the nodes of the paths of an OD pair (nodes_in_paths, node_to_od_pairs).

        Args:
            od_pair: (origin, destination) tuple
            paths (list[list[int]]): Paths of the OD pair to record
        """
        for path in paths:
            self.nodes_in_paths.update(path)
            for node in path:
                self.node_to_od_pairs.setdefault(node, set()).add(od_pair)

    def calculate_all_turn_probs(self, nodes) -> None:
        """Calculate and store turn probabilities for all nodes in paths.
        
        Args:
            nodes (dict): Dictionary of Node instances {node_id: Node}
        """
        # The first turn probabilities (step 0) use the link values of step 0.
        self._cache_link_attributes(0)
        for node_id in self.nodes_in_paths:
            if nodes[node_id].is_intersection:
                self.calculate_turn_probabilities(nodes[node_id])
        self._initialized = True

    def get_path_attributes(self, path) -> dict:
        """Calculate path attributes.
        
        Args:
            path (list): List of node IDs representing the path

        Returns:
            dict: Dictionary with path attributes (length, free_flow_time)
        """
        length = 0
        free_flow_time = 0

        for i in range(len(path) - 1):
            link = self.links[(path[i], path[i + 1])]
            length += link.length
            free_flow_time += link.length / link.free_flow_speed

        return {"length": length, "free_flow_time": free_flow_time}

    def calculate_path_distance(self, path, start_idx=0)-> float:
        """Calculate path distance from a given point to the destination.

        Args:
            path: List of node IDs representing the path
            start_idx: Index in path from where to start calculating distance

        Returns:
            float: Distance from start_idx to destination
        """
        distance = 0
        for i in range(start_idx, len(path) - 1):
            link = self.graph.edges[(path[i], path[i + 1])]
            if link:
                distance += link["weight"]
        return distance

    def expand_controller_paths(self, current_node: Node, od_pair, max_paths=None) -> list:
        """Expand paths at controller nodes by adding detours through non-path neighbors.

        For every existing path of the OD pair through the controller node, each outgoing
        neighbor of the node that is not the path's next or previous node starts a detour
        to the destination (see _detours_from_path). Detours are searched on a graph that
        steers them away from the existing paths (see _detour_graph).

        A detour is skipped when it would revisit a node or when the OD pair already has
        that path, so the new paths are unique and every one counts against max_paths.

        Args:
            current_node: The controller node
            od_pair: (origin, destination) tuple
            max_paths: Maximum number of new paths to add (defaults to controller_k_paths)

        Returns:
            list: New paths added for this OD pair
        """
        if max_paths is None:
            max_paths = self.params.controller_k_paths

        current_node_id = current_node.id
        origin, dest = od_pair
        # Nothing to expand at the destination (no downstream), or without budget.
        if max_paths <= 0 or current_node_id == dest:
            return []

        paths = self.od_paths[od_pair]
        neighbors = {
            link.end_node for link in current_node.outgoing_links if link.end_node is not None
        }
        detour_graph = self._detour_graph(paths, dest)
        seen = {tuple(p) for p in paths}  # existing and accepted paths, to skip duplicates

        new_paths = []
        for path in paths:
            if current_node_id not in path:
                continue
            new_paths.extend(
                self._detours_from_path(
                    path,
                    current_node_id,
                    dest,
                    neighbors,
                    detour_graph,
                    seen,
                    max_paths=max_paths - len(new_paths),
                )
            )
            if len(new_paths) >= max_paths:
                break  # Reached limit for this OD pair

        self.od_paths[od_pair].extend(new_paths)
        self._register_paths(od_pair, new_paths)
        return new_paths

    def _detour_graph(self, paths, dest) -> nx.DiGraph:
        """Copy of the graph that steers detour searches away from the given paths.

        Every edge used by the paths is either removed (mode "remove": forces completely
        different routes) or made longer (mode "penalize"). The penalty grows with the
        distance from the edge to the destination: from 1 (edge at the destination) to
        detour_penalty_factor (farthest edge), so detours branch off early rather than
        near the end.

        Args:
            paths (list[list[int]]): Existing paths of the OD pair
            dest (int): Destination node id

        Returns:
            nx.DiGraph: The modified copy; self.graph is not changed
        """
        detour_graph = self.graph.copy()

        # Distance from every node to the destination: one search on the reversed graph.
        dist_to_dest = nx.single_source_dijkstra_path_length(
            self.graph.reverse(copy=False), dest, weight="weight"
        )
        # Edges used by any path, with the distance from their end to the destination
        # (0 when the destination cannot be reached from there).
        used_edges = {}  # {(u, v): distance_to_dest}
        for p in paths:
            for edge in zip(p, p[1:]):
                if edge not in used_edges:
                    used_edges[edge] = dist_to_dest.get(edge[1], 0)

        if self.params.detour_exploration_mode == "remove":
            detour_graph.remove_edges_from(
                [edge for edge in used_edges if detour_graph.has_edge(*edge)]
            )
        elif used_edges:  # "penalize"
            max_dist = max(used_edges.values())
            for (u, v), dist in used_edges.items():
                if not detour_graph.has_edge(u, v):
                    continue
                if max_dist > 0:
                    dynamic_penalty = 1.0 + (self.params.detour_penalty_factor - 1.0) * dist / max_dist
                else:
                    dynamic_penalty = self.params.detour_penalty_factor
                original_weight = detour_graph[u][v].get("weight", 1)
                detour_graph[u][v]["weight"] = original_weight * dynamic_penalty
        return detour_graph

    def _detours_from_path(
        self, path, current_node_id, dest, neighbors, detour_graph, seen, max_paths
    ) -> list:
        """New paths that follow a path up to the controller node, then take a detour.

        A detour starts at a neighbor of the controller node that is neither the path's
        next nor previous node nor visited earlier on the path, and follows one of the
        max_detour_paths shortest paths from that neighbor to the destination on
        detour_graph. Detours that would revisit a node of the path, or give a path
        already in seen, are skipped.

        Args:
            path (list[int]): Existing path through the controller node
            current_node_id (int): The controller node
            dest (int): Destination node id
            neighbors (set[int]): Outgoing neighbors of the controller node
            detour_graph (nx.DiGraph): Graph to search detours on (see _detour_graph)
            seen (set[tuple]): Paths of the OD pair so far; new paths are added to it
            max_paths (int): Maximum number of paths to return

        Returns:
            list[list[int]]: New paths, at most max_paths
        """
        node_idx = path.index(current_node_id)
        prefix = path[: node_idx + 1]  # path up to and including the controller node
        prefix_nodes = set(path[:node_idx])  # nodes before the controller node
        prefix_and_current = set(prefix)
        up_node = path[node_idx - 1] if node_idx > 0 else -1  # -1: at the origin
        on_path_down = path[node_idx + 1] if node_idx < len(path) - 1 else None

        new_paths = []
        for neighbor in neighbors:
            # Skip the on-path neighbors, and neighbors visited earlier (immediate loop)
            if neighbor == on_path_down or neighbor == up_node or neighbor in prefix_nodes:
                continue

            # Several shortest paths from the neighbor to the destination, in case the
            # shortest one creates a loop. Empty when the neighbor cannot reach it.
            detour_paths = enumerate_shortest_simple_paths(
                detour_graph, neighbor, dest, max_paths=self.params.max_detour_paths
            )
            for detour_suffix in detour_paths:
                # detour_suffix = [neighbor, ..., dest]: a node after the neighbor that
                # is already in prefix + current_node would create a loop
                if set(detour_suffix[1:]) & prefix_and_current:
                    continue
                new_path = prefix + detour_suffix
                new_path_tuple = tuple(new_path)
                if new_path_tuple in seen:
                    continue
                seen.add(new_path_tuple)
                new_paths.append(new_path)
                if len(new_paths) >= max_paths:
                    return new_paths
        return new_paths

    def calculate_turn_probabilities(self, current_node) -> None:
        """Calculate turn probabilities including special cases for origin/destination nodes.

        This function is called only once at the initialization of the simulation
        
        Args:
            current_node: Node instance for which to calculate turn probabilities
        """
        # TODO: commented-out code, to be reviewed by an expert (keep or remove).
        # node = self.graph.nodes[current_node]
        current_node_id = current_node.id
        state = self._turn_state(current_node)
        relevant_od_pairs = self.node_to_od_pairs.get(current_node_id, set())
        for od_pair in relevant_od_pairs:
            paths = self.od_paths[od_pair]
            od_turn_distances = {}  # {(up_node, down_node): shortest_remaining_distance}
            origin, dest = od_pair

            for path in paths:
                try:
                    node_idx = path.index(current_node_id)

                    if current_node_id == origin:
                        down_node = path[node_idx + 1]
                        turn = (-1, down_node)
                    elif current_node_id == dest:
                        # Destination node: no need for turn probabilities
                        up_node = path[node_idx - 1]
                        turn = (up_node, -1)

                    elif node_idx < len(path) - 1:
                        up_node = path[node_idx - 1]
                        down_node = path[node_idx + 1]
                        turn = (up_node, down_node)

                    # TODO: commented-out code, to be reviewed by an expert (keep or remove).
                    # if not self._initialized:
                    remaining_dist = self.calculate_path_distance(
                        path, start_idx=node_idx
                    )

                    # Keep only the shortest remaining distance for this turn
                    if (
                        turn not in od_turn_distances
                        or remaining_dist < od_turn_distances[turn]
                    ):
                        od_turn_distances[turn] = remaining_dist
                        # TODO: commented-out code, to be reviewed by an expert (keep or remove).
                        # turns_od_dict[turn] = turns_od_dict.get(turn, []) + [od_pair] #no need recalculate
                        # if ods_in_turns is e
                        if not self._initialized:
                            # Use set to automatically handle duplicates with O(1) insertion
                            if turn not in state.ods_in_turns:
                                state.ods_in_turns[turn] = set()
                            state.ods_in_turns[turn].add(od_pair)

                except ValueError:
                    # Current node not in this path
                    continue

            if od_turn_distances:
                state.turns_distances[od_pair] = {}
                # Update distances in existing structure or create new
                for turn, distance in od_turn_distances.items():
                    up_node = turn[0]
                    down_node = turn[1]
                    if up_node not in state.turns_distances[od_pair]:
                        state.turns_distances[od_pair][up_node] = {}
                    state.turns_distances[od_pair][up_node][down_node] = distance
                    state.up_od_probs[up_node][od_pair] = (
                        0  # just assign od_pair to the upstream node
                    )

                # Calculate probabilities for each upstream node separately
                if od_pair not in state.node_turn_probs:
                    state.node_turn_probs[od_pair] = {}

            # calculate the turn probabilities based on the distances and num_pedestrians of the downstream nodes
            # TODO: calibrate the parameters
            # This is the first time we calculate the turn probabilities: time_step=0, with
            # the link values of step 0 (cached in calculate_all_turn_probs).
            self.update_node_turn_probs(current_node, od_pair, time_step=0)

    def _turn_state(self, node) -> NodeTurnState:
        """Route-choice state of a node, created the first time it is asked for.

        A new state is empty, except for the node's upstream and downstream node ids
        (-1 for a virtual link), taken from its links.

        Args:
            node: Node instance

        Returns:
            NodeTurnState: The node's state, kept in turn_states
        """
        state = self.turn_states.get(node.id)
        if state is None:
            state = self.turn_states[node.id] = NodeTurnState(
                upstream_nodes=[
                    link.start_node if link.start_node is not None else -1
                    for link in node.incoming_links
                ],
                downstream_nodes=[
                    link.end_node if link.end_node is not None else -1
                    for link in node.outgoing_links
                ],
            )
        return state

    def _cache_link_attributes(self, time_step) -> None:
        """Cache link density and capacity data for the current timestep.

        Called once per timestep before processing any nodes, so that
        update_node_turn_probs can look up pre-computed values instead of
        redundantly querying link objects across OD pairs.

        Args:
            time_step (int): Current simulation timestep
        """
        if self._link_cache_step == time_step:
            return  # already cached for this step

        density_ts = max(0, time_step - 1)
        capacity_ts = max(0, time_step - 2)
        density_cache = self._link_density_cache
        capacity_cache = self._link_capacity_cache
        density_cache.clear()
        capacity_cache.clear()

        for link_id, link in self.links.items():
            density_cache[link_id] = link.normalized_density(density_ts)
            capacity_cache[link_id] = link.receiving_capacity(capacity_ts)

        self._link_cache_step = time_step

    def update_node_turn_probs(self, node, od_pair, time_step) -> dict:
        """Update the turn probabilities for the node, P(down|up,od).

        This is optimized to use: Cached link attributes (density/capacity) to avoid redundant lookups.
        math.exp instead of np.exp for tiny arrays (2-3 elements).
        Direct dict assignment instead of dict(zip(...)) allocation

        Args:
            node: Node instance for which to update turn probabilities
            od_pair: (origin, destination) tuple
            time_step: Current simulation timestep

        Returns:
            dict: Updated turn probabilities for the node, P(down|up,od), as
            {od_pair: {(up, down): probability}} (the node's NodeTurnState.node_turn_probs)
        """
        node_id = node.id
        state = self._turn_state(node)
        # Reuse the probabilities within the same timestep so one choice set
        # is generated from one consistent utility/noise realization.
        if state.current_turn_probs_step.get(od_pair) == time_step:
            return state.node_turn_probs

        density_cache = self._link_density_cache
        capacity_cache = self._link_capacity_cache
        alpha = self.params.alpha
        beta = self.params.beta
        omega = self.params.omega
        neg_temp = -self.params.temp
        std_dev = self.params.std_dev
        od_probs = state.node_turn_probs[od_pair]

        for up_node, down_nodes in state.turns_distances[od_pair].items():
            if not down_nodes:
                continue

            n = len(down_nodes)
            # Build lists of turns, distances, densities, capacities using
            # plain Python — avoids np.array overhead for tiny n (typically 2-3)
            turns = []
            distances = []
            densities = []
            capacities = []
            for down_node, dist in down_nodes.items():
                turns.append((up_node, down_node))
                distances.append(dist)
                key = (node_id, down_node)
                if key in density_cache:
                    densities.append(density_cache[key])
                    capacities.append(capacity_cache[key])
                else:
                    # turn onto a virtual link (down_node == -1)
                    densities.append(VirtualLink.ROUTE_CHOICE_DENSITY)
                    capacities.append(VirtualLink.ROUTE_CHOICE_CAPACITY)

            # Compute utilities using plain Python math for small n
            sum_dist = sum(distances) + 1e-6
            sum_cap = sum(capacities) + 1e-6

            # Pre-generate noise if needed
            if std_dev != 0:
                noise = np.random.normal(0, std_dev, n)
            else:
                noise = None

            # Compute exp(-temp * utility) for each turn
            exp_utils = [0.0] * n
            for i in range(n):
                u = (
                    alpha * distances[i] / sum_dist
                    + beta * densities[i]
                    - omega * capacities[i] / sum_cap
                )
                if noise is not None:
                    u += noise[i]
                exp_utils[i] = math.exp(neg_temp * u)

            # Normalize to probabilities
            total = sum(exp_utils)
            if total > 0:
                inv_total = 1.0 / total
                for i in range(n):
                    od_probs[turns[i]] = exp_utils[i] * inv_total
            else:
                eq_prob = 1.0 / n
                for i in range(n):
                    od_probs[turns[i]] = eq_prob

        state.current_turn_probs_step[od_pair] = time_step
        return state.node_turn_probs

    def update_turning_fractions(self, node, time_step: int) -> np.ndarray:
        """Calculate turning fractions using stored turn probabilities: node_turn_probs.

        Args:
            node: Node instance for which to calculate turning fractions
            time_step: Current time step

        Returns:
            np.ndarray: Array of turning fractions for all outgoing links of the node

        Optimized to:
        - Cache link attributes once per timestep before processing
        - Batch-update all OD pairs' turn probs before assembling fractions
        - Use pre-fetched OD flow values

        """
        # Ensure link caches are fresh for this timestep
        self._cache_link_attributes(time_step)

        turning_fractions = np.zeros(node.edge_num)
        od_flows_cache = self._od_manager_cache  # pre-fetched in calculate_node_turning_fractions
        state = self._turn_state(node)

        # Update P(od|up) for each upstream node using pre-fetched flows
        for up_node, od_pairs in state.up_od_probs.items():
            total_flow = 0.0
            # First pass: calculate total flow
            for od_pair in od_pairs:
                flow = od_flows_cache.get(od_pair, 0.0)
                od_pairs[od_pair] = flow
                total_flow += flow

            # Second pass: normalize to get probabilities
            if total_flow > 0:
                inv_total = 1.0 / total_flow
                for od_pair in od_pairs:
                    od_pairs[od_pair] *= inv_total
            else:
                # If no flow, set equal probabilities
                n_pairs = len(od_pairs)
                eq_prob = 1.0 / n_pairs if n_pairs > 0 else 0.0
                for od_pair in od_pairs:
                    od_pairs[od_pair] = eq_prob

        # Batch-update turn probabilities for all OD pairs at this node first,
        # so each OD pair is computed exactly once (not once per turn reference).
        node_turn_probs = state.node_turn_probs
        for od_pair in node_turn_probs:
            self.update_node_turn_probs(node, od_pair, time_step=time_step)

        # Calculate final turning fractions (node ids cached in the state at setup)
        upstream_nodes = state.upstream_nodes
        downstream_nodes = state.downstream_nodes

        up_od_probs = state.up_od_probs
        ods_in_turns = state.ods_in_turns

        idx = 0
        for up in upstream_nodes:
            up_probs = up_od_probs.get(up)
            for down in downstream_nodes:
                if up == down:
                    continue
                turn = (up, down)
                prob_sum = 0.0

                # Get all OD pairs for this turn
                turn_od_pairs = ods_in_turns.get(turn)
                if turn_od_pairs and up_probs:
                    for od_pair in turn_od_pairs:
                        # P(down|up,od) from node_turn_probs
                        turn_prob = node_turn_probs[od_pair].get(turn, 0)
                        # P(od|up) from up_od_probs
                        od_prob = up_probs.get(od_pair, 0)
                        prob_sum += turn_prob * od_prob

                turning_fractions[idx] = prob_sum
                idx += 1

        return turning_fractions

    @staticmethod
    def check_fractions(node) -> bool:
        """Delegate turning fraction validation to the node."""
        return node.check_fractions()

    def _ensure_od_flow_cache(self, time_step: int, od_manager) -> None:
        """Pre-fetch all OD flows for the current timestep to avoid per-call overhead.

        This cache is shared across all nodes processed in the same timestep.
        
        Args:
            time_step (int): Current simulation timestep
            od_manager: ODManager instance to fetch OD flows
        """
        if self._od_cache_step != time_step:
            self._od_manager_cache = {}
            for od_pair in self.od_paths:
                self._od_manager_cache[od_pair] = od_manager.get_od_flow(
                    od_pair[0], od_pair[1], time_step
                )
            self._od_cache_step = time_step

    # RouteChoice protocol (pednstream.ltm.network.RouteChoice), used by Network.network_loading

    def is_on_route(self, node_id) -> bool:
        """Whether a node lies on an OD path; only those nodes assign flows.

        Args:
            node_id: Node ID

        Returns:
            bool: True if the node is on at least one path
        """
        return node_id in self.nodes_in_paths

    def set_turning_fractions(self, node, time_step: int) -> None:
        """Update node.turning_fractions from the OD flows of a time step.

        Nothing happens without an od_manager (see __init__).

        Args:
            node: Node instance
            time_step: Current time step
        """
        if self.od_manager is not None:
            self.calculate_node_turning_fractions(time_step, self.od_manager, node)

    def calculate_node_turning_fractions(self, time_step: int, od_manager, node) -> None:
        """Calculate turning fractions only for nodes that appear in OD paths.

        Args:
            time_step: Current time step
            od_manager: ODManager instance
            node: Node instance for which to calculate turning fractions

        Returns:
            None: Updates node.turning_fractions in place
        """
        # Only process nodes that appear in paths
        if node.id in self.nodes_in_paths:
            if node.is_intersection:
                # Pre-fetch OD flows once per timestep (shared across all nodes)
                self._ensure_od_flow_cache(time_step, od_manager)
                node.turning_fractions = self.update_turning_fractions(node, time_step)
                self.check_fractions(node)
