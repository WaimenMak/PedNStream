"""Nodes of the network: where links meet and flows are assigned (node model)."""

import logging

import numpy as np
from dataclasses import dataclass
from typing import Optional
from pednstream.ltm import solver
from pednstream.ltm.link import VirtualLink, VirtualLinkCreator, virtual_link_config

logger = logging.getLogger(__name__)  # per-step code: lazy "%s" arguments only

# Node types, which decide how flows are assigned at the node (see solver.solve).
NODE_TYPES = ("onetoone", "regular")


def node_type(incoming_links: int, outgoing_links: int, is_od: bool) -> str:
    """Type of a node, from its physical links and whether it is an origin/destination.

    A "onetoone" node has exactly two incoming and two outgoing links once its virtual
    links are added: each incoming link has a single onward link, so flows are assigned
    directly. Any other node is "regular" and uses the node model with turning fractions.

    - 2 in and 2 out (a node between two neighbors): "onetoone", unless it is an
      origin/destination, whose virtual links add a third pair: then "regular".
    - 1 in and 1 out (a dead end, which gets virtual links): "onetoone".
    - otherwise: "regular".

    Args:
        incoming_links (int): number of physical links that end at the node.
        outgoing_links (int): number of physical links that start at the node.
        is_od (bool): whether the node is an origin or a destination.

    Returns:
        str: "onetoone" or "regular".
    """
    if incoming_links == 2 and outgoing_links == 2:
        return "regular" if is_od else "onetoone"
    if incoming_links == 1 and outgoing_links == 1:
        return "onetoone"
    return "regular"


@dataclass(frozen=True)
class NodeConfig:
    """Static configuration for a Node. Only holds values known before simulation starts.

    Dynamic/runtime state (q, A_ub, mask, source_num, dest_num, edge_num,
    virtual links) lives on Node itself. Route-choice state (turn probabilities and the
    OD pairs per turn) is kept by the PathFinder, see path_finder.NodeTurnState.

    ``type`` is "onetoone" or "regular" (see node_type). The default, None, lets the
    Network derive it from the adjacency matrix; a given value is used as is.

    ``turning_fractions`` and ``demand`` are optional and only useful for networks built in
    code; the configuration loader (``pednstream.utils.config``) never sets them:

    - ``turning_fractions``: starting turning fractions, a flat array of length ``edge_num``
      (incoming x outgoing links, without U-turns) in the order the node model uses (see
      solver.py). They are used every step unless route choice updates them (a PathFinder
      does so for intersections on its routes). None: equal shares, set by
      ``Network.network_loading`` at the first step.
    - ``demand``: has no effect on a run. ``Network.allocate()`` resets the demand of every
      origin node to zeros; assign it afterwards with ``Network.set_demand()`` (the
      Simulation does this from the demand section of the configuration).
    """
    id: int
    type: Optional[str] = None
    turning_fractions: Optional[np.ndarray] = None  # starting turning fractions, see above
    demand: Optional[np.ndarray] = None  # overwritten by Network.allocate(), see above
    M: Optional[float] = 1e6            # penalty term for destination node
    w: Optional[float] = 1e-2           # penalty term for turning fractions
    is_controller: bool = False         # whether this node is a controller node (gate control)

    def __post_init__(self) -> None:
        """Check that a given node type is a known one."""
        if self.type is not None and self.type not in NODE_TYPES:
            raise ValueError(
                f"Node {self.id}: type must be one of {list(NODE_TYPES)} or None "
                f"(derived from the network), got {self.type!r}."
            )


class Node:
    """Represents a node in the traffic network."""

    def __init__(self, node_config: NodeConfig):
        """Initialize the Node with its static configuration."""
        # --- Static config (from NodeConfig) ---
        self.id = node_config.id
        self.turning_fractions = node_config.turning_fractions  # 1D array, length = edge_num
        self.demand = node_config.demand              # demand profile for origin node
        self.M = node_config.M                        # penalty for destination node
        self.w = node_config.w                        # penalty for turning fractions
        # "onetoone" or "regular". The Network derives it when the config gives None,
        # see Network._create_nodes.
        self._type = node_config.type
        self.is_controller = node_config.is_controller  # whether this is a controller node (gate control)

        # --- Link containers (populated externally by Network) ---
        self.incoming_links: list = []
        self.outgoing_links: list = []
        self.virtual_incoming_link = None
        self.virtual_outgoing_link = None

        # --- Runtime state (computed during simulation) ---
        self.q = None           # flows for each edge, set in assign_flows
        self.A_ub = None        # LP constraint matrix, built in get_matrix_A
        self.mask = None        # boolean mask, built in init_mask

    # ------------------------------------------------------------------
    # Properties: computed from the link lists, so they are always in sync
    # with them (no stored counts that could go stale).
    # ------------------------------------------------------------------

    @property
    def type(self) -> Optional[str]:
        """Type of the node, "onetoone" or "regular" (see node_type); read-only."""
        return self._type

    @property
    def source_num(self) -> int:
        """Number of incoming links (sources at this node)."""
        return len(self.incoming_links)

    @property
    def dest_num(self) -> int:
        """Number of outgoing links (destinations at this node)."""
        return len(self.outgoing_links)

    @property
    def is_intersection(self) -> bool:
        """Whether pedestrians choose between routes here (more than two incoming links).

        Links come in pairs (one per direction) and origin/destination nodes add a pair of
        virtual links, so a node with at most two incoming links has a single onward link
        from each upstream link: there is nothing to choose.
        """
        return self.source_num > 2

    @property
    def edge_num(self) -> int:
        """Number of turning edges (excludes U-turn from each source)."""
        return self.dest_num * self.source_num - self.source_num

    def create_virtual_links(self) -> None:
        """Create a pair of virtual links (in/out) for an origin/destination node.

        The virtual links are appended to the node's incoming and outgoing link lists.
        This is a topology-only step: time-series state is allocated later with
        ``Link.allocate_state()`` (see ``Network.allocate()``), and the demand profile
        is assigned by the simulation layer (see ``Network.set_demand()``).

        Returns:
           None.
        """
        for direction, is_incoming in (("in", True), ("out", False)):
            v_link = VirtualLinkCreator().create_link(virtual_link_config(self.id, direction))
            v_link.direction = direction

            if is_incoming:
                self.incoming_links.append(v_link)
                self.virtual_incoming_link = v_link
            else:
                self.outgoing_links.append(v_link)
                self.virtual_outgoing_link = v_link

        return None

    def init_mask(self):
        """Build the boolean mask for optimal flow assignment once all links are attached.

        Must be called after incoming/outgoing links are fully populated.
        source_num / dest_num / edge_num are live properties, so this is
        the only one-time computation that still needs an explicit trigger.
        """
        self.mask = np.ones([self.source_num, self.source_num], dtype=bool)
        np.fill_diagonal(self.mask, False)

    def get_matrix_A(self):
        """Get the matrix A_ub for the linear programming problem, only computed once."""
        row_num = self.source_num + self.dest_num
        # - source_num for the link from the same source-destination pair, now it is included in the source_num
        self.A_ub = np.zeros(
            (row_num, self.edge_num + self.source_num + 2 * self.edge_num)
        )  # 2 * edge_num for the penalty term

        # set the constraints for the source node
        for i in range(self.source_num):  # S[i]
            e = np.ones(self.dest_num)
            e[i] = 0
            self.A_ub[i, i * (self.dest_num) : (i + 1) * (self.dest_num)] = e

        # set the constraints for the destination node
        for j in range(self.dest_num):  # R[j]
            for k in range(self.source_num):
                if k != j:
                    self.A_ub[self.source_num + j, j + k * (self.dest_num)] = (
                        1  # consider the flow on
                    )
                else:
                    self.A_ub[self.source_num + j, j + k * self.dest_num] = 0

        # remove the columns for the flow from the same source-destination pair
        start_idx = [i * self.dest_num + i for i in range(self.source_num)]
        self.A_ub = np.delete(self.A_ub, start_idx, axis=1)

    def update_links(self, time_step):
        """Write the node flows of a time step to the cumulative flows of its links.

        The flow vector q is ordered [S1, S2, ..., R1, R2, ...]: first the outflow of
        each incoming link, then the inflow of each outgoing link, each already summed
        over all turning movements from or to that link.

        Args:
            time_step (int): current time step.
        """
        assert self.q is not None
        # whether length of q is number of edges
        assert len(self.q) == self.source_num + self.dest_num

        for i, link in enumerate(self.incoming_links):
            inflow = self.q[i]  # inflow into the node is the outflow of the link
            link.update_cum_outflow(inflow, time_step)

        for m, link in enumerate(self.outgoing_links):
            outflow = self.q[self.source_num + m]
            link.update_cum_inflow(outflow, time_step)

    def check_fractions(self):
        """Check if the turning fractions are valid and normalize if needed.

        Normalization strategy:
        - If sum > 0: normalize by dividing by sum (preserves relative magnitudes)
        - If sum == 0: fall back to equal probabilities (no information available)
        """
        fract = self.turning_fractions.reshape(self.dest_num, self.source_num - 1)

        for i in range(self.dest_num):
            row_sum = np.sum(fract[i])

            if np.abs(row_sum - 1) > 1e-3:
                if row_sum > 1e-6:
                    # Normalize by sum - preserves relative probabilities
                    fract[i] = fract[i] / row_sum
                    logger.debug(
                        "Turning fractions at node %s towards downstream %s sum to %s: normalized",
                        self.id, i, row_sum,
                    )
                else:
                    # No information available - use equal probabilities
                    fract[i] = np.ones(self.source_num - 1) / (self.source_num - 1)

        self.turning_fractions = fract.flatten()
        return self.turning_fractions

    def assign_flows(
        self,
        time_step: int,
        method: Optional[str] = None,
        *,
        type: Optional[str] = None,  # deprecated name of method, kept for old callers
    ):
        """Assign flows through the node for a time step (time_step starts from 1).

        Sending flows of the incoming links are computed first, then receiving flows
        of the outgoing links: a receiving flow subtracts the reverse link's sending
        flow, and the reverse links of the outgoing links are incoming links here.
        Virtual links carry the node's demand (in) and the destination penalty M (out).

        Args:
            time_step (int): current time step.
            method (str | None): solver variant for regular nodes, "classic" or
                "optimal" (see solver.solve). None (the default) means "classic".
            type (str | None): deprecated name of ``method``; passing it emits a
                DeprecationWarning.

        Raises:
            TypeError: If both ``method`` and the deprecated ``type`` are given.
        """
        method = solver._method_from_deprecated_type(method, type, "Node.assign_flows")
        s = np.zeros(self.source_num)
        r = np.zeros(self.dest_num)

        for i, link in enumerate(self.incoming_links):
            if isinstance(link, VirtualLink):
                s[i] = self.demand[time_step - 1]
            else:
                s[i] = link.calculate_sending_flow(time_step)

        for j, link in enumerate(self.outgoing_links):
            if isinstance(link, VirtualLink):
                r[j] = self.M
            else:
                r[j] = link.calculate_receiving_flow(time_step, with_reverse=True)

        if np.any(s < 0) or np.any(r < 0):
            # TODO: A dedicated exception (e.g. a SimulationError in pednstream/exceptions.py)
            # would be a better choice than Warning, which is meant for warnings.warn.
            raise Warning(
                f"Negative flows detected at time step {time_step}: s={s}, r={r}"
            )

        q = solver.solve(self, s, r, method=method)
        if q is not None:  # the optimal solver keeps the previous flows if it fails
            self.q = q
        self.update_links(time_step)
