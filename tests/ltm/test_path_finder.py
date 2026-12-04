"""Unit tests for PathFinder: general properties of paths, controller detours and fractions.

The networks are small synthetic grids, so the tests do not depend on a particular
scenario (the characterization goldens cover the corridor and Delft end to end).
"""

import logging

import networkx as nx
import numpy as np
import pytest

from pednstream.ltm import ODManager, PathFinder
from pednstream.ltm.network import Network
from pednstream.ltm.path_finder import enumerate_shortest_simple_paths
from pednstream.utils.config import PathFinderParams, ScenarioParams, build_configs

STEPS = 20

#  0 - 1 - 2
#  |   |   |
#  3 - 4 - 5
#  |   |   |
#  6 - 7 - 8
GRID_EDGES = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8)]
# Unequal lengths, so path order is decided by length rather than by tie-breaking.
GRID_LENGTHS = {(0, 1): 30, (1, 2): 35, (3, 4): 40, (4, 5): 30, (6, 7): 45, (7, 8): 30,
                (0, 3): 50, (3, 6): 30, (1, 4): 30, (4, 7): 35, (2, 5): 40, (5, 8): 30}


def make_network(origins, destinations, edges=GRID_EDGES, num_nodes=9, lengths=GRID_LENGTHS):
    adjacency = np.zeros((num_nodes, num_nodes), dtype=int)
    for i, j in edges:
        adjacency[i, j] = adjacency[j, i] = 1
    params = ScenarioParams(
        origin_nodes=tuple(origins),
        destination_nodes=tuple(destinations),
        simulation_steps=STEPS,
        unit_time=1.0,
        default_link={"length": 30, "width": 2, "free_flow_speed": 1.2, "k_critical": 2, "k_jam": 6},
        link_overrides={edge: {"length": length} for edge, length in (lengths or {}).items()},
        demand={},
        controller_nodes=frozenset(),
        controller_links=frozenset(),
        path_finder=PathFinderParams(),
        adjacency_matrix=adjacency,
    )
    network = Network(build_configs(params)["network"])
    network.create()
    network.allocate(STEPS)
    return network


def make_path_finder(network, od_pairs, controller_nodes=None, od_manager=None, **params):
    path_finder = PathFinder(
        network.links,
        params=PathFinderParams(**params),
        controller_nodes=controller_nodes,
        od_manager=od_manager,
    )
    path_finder.find_od_paths(od_pairs=od_pairs, nodes=network.nodes)
    return path_finder


def path_length(graph, path):
    return sum(graph[u][v]["weight"] for u, v in zip(path, path[1:]))


def assert_valid_paths(path_finder, od_pair):
    origin, dest = od_pair
    for path in path_finder.od_paths[od_pair]:
        assert path[0] == origin and path[-1] == dest
        assert len(set(path)) == len(path), f"path {path} revisits a node"
        assert all(path_finder.graph.has_edge(u, v) for u, v in zip(path, path[1:]))


# ----------------------------------------------------------------------------------------
# PathFinderParams
# ----------------------------------------------------------------------------------------

def test_params_reach_the_path_finder():
    params = PathFinderParams(
        k_paths=2, temp=4, alpha=2, beta=0.3, omega=0.2, std_dev=0.1, controller_k_paths=7,
        detour_exploration_mode="remove", detour_penalty_factor=3, max_detour_paths=1,
    )
    path_finder = PathFinder(make_network([0], [8]).links, params=params)
    assert path_finder.params is params
    for name, value in vars(params).items():
        assert getattr(path_finder, name) == value


def test_path_finder_without_params_uses_the_defaults():
    path_finder = PathFinder(make_network([0], [8]).links)
    assert path_finder.params == PathFinderParams()


def test_path_finder_rejects_a_dict():
    with pytest.raises(TypeError, match="from_mapping"):
        PathFinder(make_network([0], [8]).links, params={"path_finder": {"k_paths": 2}})


def test_params_from_mapping():
    assert PathFinderParams.from_mapping(None) == PathFinderParams()
    assert PathFinderParams.from_mapping({"k_paths": 5}) == PathFinderParams(k_paths=5)
    with pytest.raises(ValueError, match="theta"):
        PathFinderParams.from_mapping({"theta": 10})


@pytest.mark.parametrize(
    "values, match",
    [
        ({"detour_exploration_mode": "avoid"}, "detour_exploration_mode"),
        ({"k_paths": 0}, "k_paths"),
        ({"max_detour_paths": 0}, "max_detour_paths"),
        ({"controller_k_paths": -1}, "controller_k_paths"),
        ({"std_dev": -0.1}, "std_dev"),
    ],
)
def test_params_reject_invalid_values(values, match):
    with pytest.raises(ValueError, match=match):
        PathFinderParams(**values)


# ----------------------------------------------------------------------------------------
# enumerate_shortest_simple_paths
# ----------------------------------------------------------------------------------------

@pytest.fixture
def grid_graph():
    graph = nx.DiGraph()
    for (i, j), length in GRID_LENGTHS.items():
        graph.add_edge(i, j, weight=length)
        graph.add_edge(j, i, weight=length)
    return graph


def test_enumerate_returns_shortest_first_and_respects_max_paths(grid_graph):
    paths = enumerate_shortest_simple_paths(grid_graph, 0, 8, max_paths=4)
    assert len(paths) == 4
    lengths = [path_length(grid_graph, p) for p in paths]
    assert lengths == sorted(lengths)
    assert lengths[0] == nx.shortest_path_length(grid_graph, 0, 8, weight="weight")


def test_enumerate_unreachable_destination_returns_empty(grid_graph):
    grid_graph.add_node(99)
    assert enumerate_shortest_simple_paths(grid_graph, 0, 99, max_paths=3) == []


def test_enumerate_unknown_node_raises(grid_graph):
    with pytest.raises(nx.NodeNotFound):
        enumerate_shortest_simple_paths(grid_graph, 0, 123, max_paths=3)


# ----------------------------------------------------------------------------------------
# find_od_paths
# ----------------------------------------------------------------------------------------

def test_find_od_paths_bookkeeping_matches_paths():
    network = make_network(origins=[0, 2], destinations=[8, 6])
    od_pairs = [(0, 8), (2, 6)]
    path_finder = make_path_finder(network, od_pairs, k_paths=3)

    expected_nodes = set()
    expected_ods = {}
    for od_pair in od_pairs:
        assert len(path_finder.od_paths[od_pair]) == 3
        assert_valid_paths(path_finder, od_pair)
        for path in path_finder.od_paths[od_pair]:
            expected_nodes.update(path)
            for node in path:
                expected_ods.setdefault(node, set()).add(od_pair)
    assert path_finder.nodes_in_paths == expected_nodes
    assert path_finder.node_to_od_pairs == expected_ods


def test_find_od_paths_unreachable_od_gets_no_paths(caplog):
    # Two disconnected corridors: 0 - 1 - 2 and 3 - 4 - 5.
    network = make_network(
        origins=[0, 3], destinations=[2, 5],
        edges=[(0, 1), (1, 2), (3, 4), (4, 5)], num_nodes=6, lengths=None,
    )
    with caplog.at_level(logging.WARNING, logger="pednstream.ltm.path_finder"):
        path_finder = make_path_finder(network, [(0, 2), (0, 5)], k_paths=2)
    assert path_finder.od_paths[(0, 5)] == []
    assert path_finder.od_paths[(0, 2)] == [[0, 1, 2]]
    assert any("No path" in record.getMessage() for record in caplog.records)


def test_get_path_attributes_sums_link_length_and_free_flow_time():
    network = make_network(origins=[0], destinations=[8])
    path_finder = make_path_finder(network, [(0, 8)], k_paths=1)
    path = [0, 1, 4, 5, 8]
    links = [network.links[(u, v)] for u, v in zip(path, path[1:])]
    attributes = path_finder.get_path_attributes(path)
    assert attributes["length"] == pytest.approx(sum(link.length for link in links))
    assert attributes["free_flow_time"] == pytest.approx(
        sum(link.length / link.free_flow_speed for link in links)
    )


def test_is_controller_node():
    network = make_network(origins=[0], destinations=[8])
    with_controller = make_path_finder(network, [(0, 8)], controller_nodes={4}, k_paths=1)
    assert with_controller.is_controller_node(4)
    assert not with_controller.is_controller_node(1)
    network = make_network(origins=[0], destinations=[8])
    without = make_path_finder(network, [(0, 8)], k_paths=1)
    assert not without.is_controller_node(4)


# ----------------------------------------------------------------------------------------
# Controller detours
# ----------------------------------------------------------------------------------------

CONTROLLER_CASES = {
    # controller in the middle of the paths
    "middle": dict(origins=[0], destinations=[8], controller=4),
    # controller at the origin, a node with 4 neighbours: every path shares the prefix
    # [origin], so the same off-path neighbours are explored from each path.
    "origin": dict(origins=[4], destinations=[8], controller=4),
}


def build_controller_case(case, controller_k_paths=100):
    spec = CONTROLLER_CASES[case]
    network = make_network(spec["origins"], spec["destinations"])
    od_pair = (spec["origins"][0], spec["destinations"][0])
    k_paths = 2
    reference = make_path_finder(network, [od_pair], k_paths=k_paths)
    # A fresh network: the path finder writes turn data onto the nodes.
    network = make_network(spec["origins"], spec["destinations"])
    path_finder = make_path_finder(
        network, [od_pair], controller_nodes={spec["controller"]},
        k_paths=k_paths, controller_k_paths=controller_k_paths,
    )
    return reference, path_finder, od_pair, spec["controller"]


@pytest.mark.parametrize("case", CONTROLLER_CASES)
def test_controller_paths_are_valid_and_pass_the_controller(case):
    reference, path_finder, od_pair, controller = build_controller_case(case)
    paths = path_finder.od_paths[od_pair]
    assert len(paths) > len(reference.od_paths[od_pair]), "no detour was added"
    assert_valid_paths(path_finder, od_pair)
    assert all(controller in path for path in paths)
    assert path_finder.nodes_in_paths == {node for path in paths for node in path}


@pytest.mark.parametrize("case", CONTROLLER_CASES)
def test_controller_paths_are_unique_and_keep_original_order(case):
    reference, path_finder, od_pair, _ = build_controller_case(case)
    paths = path_finder.od_paths[od_pair]
    assert len({tuple(p) for p in paths}) == len(paths), "duplicate paths"
    original = reference.od_paths[od_pair]
    assert paths[: len(original)] == original


@pytest.mark.parametrize("case", CONTROLLER_CASES)
def test_controller_budget_limits_added_paths(case):
    reference, path_finder, od_pair, _ = build_controller_case(case, controller_k_paths=2)
    added = len(path_finder.od_paths[od_pair]) - len(reference.od_paths[od_pair])
    assert 0 < added <= 2


@pytest.mark.parametrize("case", CONTROLLER_CASES)
def test_controller_paths_are_deterministic(case):
    _, first, od_pair, _ = build_controller_case(case)
    _, second, _, _ = build_controller_case(case)
    assert first.od_paths == second.od_paths


def test_controller_remove_mode_detours_avoid_existing_edges():
    network = make_network(origins=[0], destinations=[8])
    path_finder = make_path_finder(
        network, [(0, 8)], controller_nodes={4}, k_paths=1, detour_exploration_mode="remove"
    )

    original, *detours = path_finder.od_paths[(0, 8)]
    assert detours, "no detour was added"
    assert_valid_paths(path_finder, (0, 8))
    used_edges = set(zip(original, original[1:]))
    for path in detours:
        suffix = path[path.index(4) + 1:]  # from the detour's first neighbor on
        assert not set(zip(suffix, suffix[1:])) & used_edges


def test_controller_off_all_paths_adds_nothing():
    network = make_network(origins=[0], destinations=[2])
    path_finder = make_path_finder(network, [(0, 2)], controller_nodes={6}, k_paths=1)
    assert path_finder.od_paths[(0, 2)] == [[0, 1, 2]]
    assert 6 not in path_finder.nodes_in_paths


# ----------------------------------------------------------------------------------------
# Route-choice state (NodeTurnState)
# ----------------------------------------------------------------------------------------

def test_turn_states_cover_the_intersections_on_paths():
    network = make_network(origins=[0, 2], destinations=[8, 6])
    path_finder = make_path_finder(network, [(0, 8), (2, 6)], k_paths=3)
    intersections = {n for n in path_finder.nodes_in_paths if network.nodes[n].is_intersection}
    assert set(path_finder.turn_states) == intersections
    for node_id, state in path_finder.turn_states.items():
        od_pairs = path_finder.node_to_od_pairs[node_id]
        assert set(state.turns_distances) == od_pairs == set(state.node_turn_probs)
        for od_pair, probs in state.node_turn_probs.items():
            for up_node in state.turns_distances[od_pair]:
                total = sum(p for (up, _), p in probs.items() if up == up_node)
                assert total == pytest.approx(1.0)


def test_path_finders_on_the_same_network_do_not_share_state():
    network = make_network(origins=[0], destinations=[8])
    with_detours = make_path_finder(network, [(0, 8)], controller_nodes={4}, k_paths=2)
    plain = make_path_finder(network, [(0, 8)], k_paths=2)
    fresh = make_path_finder(make_network(origins=[0], destinations=[8]), [(0, 8)], k_paths=2)

    assert plain.turn_states.keys() == fresh.turn_states.keys()
    for node_id, state in plain.turn_states.items():
        assert state.ods_in_turns == fresh.turn_states[node_id].ods_in_turns
        assert state.turns_distances == fresh.turn_states[node_id].turns_distances
    # The detours make more turns at the controller node than the plain paths do.
    assert with_detours.turn_states[4].ods_in_turns != plain.turn_states[4].ods_in_turns


def test_turn_states_cache_the_node_topology():
    network = make_network(origins=[0], destinations=[8])
    path_finder = make_path_finder(network, [(0, 8)], k_paths=3)
    for node_id, state in path_finder.turn_states.items():
        node = network.nodes[node_id]
        assert state.upstream_nodes == [
            -1 if link.start_node is None else link.start_node for link in node.incoming_links
        ]
        assert state.downstream_nodes == [
            -1 if link.end_node is None else link.end_node for link in node.outgoing_links
        ]


def test_set_turning_fractions_without_od_manager_changes_nothing():
    network = make_network(origins=[0], destinations=[8])
    path_finder = make_path_finder(network, [(0, 8)], k_paths=3)
    node = network.nodes[4]
    before = node.turning_fractions
    path_finder.set_turning_fractions(node, time_step=1)
    assert node.turning_fractions is before
    assert path_finder.is_on_route(4) and not path_finder.is_on_route(99)


# ----------------------------------------------------------------------------------------
# Turning fractions
# ----------------------------------------------------------------------------------------

def test_turning_fractions_are_probabilities_at_intersections():
    network = make_network(origins=[0, 2], destinations=[8, 6])
    od_pairs = [(0, 8), (2, 6)]
    od_manager = ODManager(STEPS)
    od_manager.init_od_flows([0, 2], [8, 6])
    for origin in (0, 2):
        network.set_demand(origin, np.full(STEPS + 1, 1.0))
    path_finder = make_path_finder(
        network, od_pairs, controller_nodes={4}, od_manager=od_manager, k_paths=3
    )

    np.random.seed(0)
    for t in (1, 2):
        network.network_loading(t, route_choice=path_finder)

    intersections = [
        network.nodes[n] for n in path_finder.nodes_in_paths if network.nodes[n].is_intersection
    ]
    assert intersections
    for node in intersections:
        fractions = node.turning_fractions
        assert fractions.shape == (node.edge_num,)
        assert np.all(np.isfinite(fractions))
        assert np.all((fractions >= 0) & (fractions <= 1 + 1e-9))
        rows = fractions.reshape(node.dest_num, node.source_num - 1)
        np.testing.assert_allclose(rows.sum(axis=1), 1.0, atol=1e-3)
