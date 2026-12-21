"""The node model solver: the method= argument and its deprecated name type=."""

import warnings

import numpy as np
import pytest

from pednstream.ltm import solver
from pednstream.ltm.link import LinkConfig
from pednstream.ltm.network import Network, NetworkConfig
from pednstream.ltm.node import NodeConfig


def _corridor_with_regular_middle_node(steps=5):
    """0 ⇄ 1 ⇄ 2 with origin 0 and destination 2; node 1 forced to "regular"."""
    adjacency_matrix = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    links = [
        LinkConfig(link_id=(i, j), start_node=i, end_node=j, unit_time=1.0, length=10.0,
                   width=2.0, free_flow_speed=1.0, k_critical=1.0, k_jam=5.0)
        for i, j in [(0, 1), (1, 0), (1, 2), (2, 1)]
    ]
    nodes = [NodeConfig(id=0), NodeConfig(id=1, type="regular"), NodeConfig(id=2)]
    network = Network(NetworkConfig(
        adjacency_matrix=adjacency_matrix, links=links, nodes=nodes,
        origin_nodes=[0], destination_nodes=[2],
    ))
    network.create()
    network.allocate(steps)
    network.set_demand(0, np.full(steps, 3.0))
    node = network.nodes[1]
    node.turning_fractions = np.ones(node.edge_num) / (node.dest_num - 1)
    node.get_matrix_A()
    return network, node


S = np.array([4.0, 2.0])
R = np.array([3.0, 5.0])


@pytest.mark.parametrize("method", ["classic", "optimal"])
def test_solve_with_method(method):
    _, node = _corridor_with_regular_middle_node()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        q = solver.solve(node, S, R, method=method)
    assert q.shape == (node.source_num + node.dest_num,)


@pytest.mark.parametrize("method", ["classic", "optimal"])
def test_solve_type_keyword_still_works_and_warns(method):
    _, node = _corridor_with_regular_middle_node()
    expected = solver.solve(node, S, R, method=method)
    with pytest.warns(DeprecationWarning, match="method="):
        q = solver.solve(node, S, R, type=method)
    np.testing.assert_array_equal(q, expected)


@pytest.mark.parametrize("method", ["classic", "optimal"])
def test_solve_rejects_both_method_and_type(method):
    # Also method="classic", the value the default stands for.
    _, node = _corridor_with_regular_middle_node()
    with pytest.raises(TypeError, match="both"):
        solver.solve(node, S, R, method=method, type="classic")


def test_solve_default_method_is_classic():
    _, node = _corridor_with_regular_middle_node()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        np.testing.assert_array_equal(
            solver.solve(node, S, R), solver.solve(node, S, R, method="classic")
        )


def test_solve_rejects_unknown_method():
    _, node = _corridor_with_regular_middle_node()
    with pytest.raises(ValueError, match="Invalid method"):
        solver.solve(node, S, R, method="fastest")


@pytest.mark.parametrize("method", ["classic", "optimal"])
def test_assign_flows_with_method(method):
    _, node = _corridor_with_regular_middle_node()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        node.assign_flows(1, method=method)
    assert node.q is not None


@pytest.mark.parametrize("method", ["classic", "optimal"])
def test_assign_flows_type_keyword_still_works_and_warns(method):
    _, expected = _corridor_with_regular_middle_node()
    expected.assign_flows(1, method=method)
    _, node = _corridor_with_regular_middle_node()
    with pytest.warns(DeprecationWarning, match="method=") as record:
        node.assign_flows(1, type=method)
    np.testing.assert_array_equal(node.q, expected.q)
    assert record[0].filename == __file__  # the warning points at the caller


@pytest.mark.parametrize("method", ["classic", "optimal"])
def test_assign_flows_rejects_both_method_and_type(method):
    # Also method="classic", the value the default stands for.
    _, node = _corridor_with_regular_middle_node()
    with pytest.raises(TypeError, match="both"):
        node.assign_flows(1, method=method, type="classic")


def test_assign_flows_default_method_is_classic():
    _, expected = _corridor_with_regular_middle_node()
    expected.assign_flows(1, method="classic")
    _, node = _corridor_with_regular_middle_node()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        node.assign_flows(1)
    np.testing.assert_array_equal(node.q, expected.q)


@pytest.mark.parametrize("method", ["classic", "optimal"])
def test_network_loading_does_not_warn(method):
    network, _ = _corridor_with_regular_middle_node()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for t in range(1, 4):
            network.network_loading(t, assign_flows_type=method)
