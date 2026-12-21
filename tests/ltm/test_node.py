"""Unit test of the Node module in the LTM package"""

from dataclasses import replace

import numpy as np
import pytest
from pednstream.ltm.link import LinkConfig
from pednstream.ltm.network import Network, NetworkConfig
from pednstream.ltm.node import Node, NodeConfig, node_type

@pytest.fixture
def node_config():
    id = 1
    turning_fractions = None
    demand  = None  
    M  = 1e6            
    w = 1e-2          
    is_controller = False   

    return NodeConfig(
        id=id,
        turning_fractions=turning_fractions,
        demand=demand,  
        M=M,
        w=w,
        is_controller=is_controller
    )



class TestNode:
    """Tests for the Node class"""

    def test_node_type_comes_from_config(self, node_config):
        """A node has the type of its config; None until the Network derives it."""
        assert Node(node_config).type is None
        assert Node(replace(node_config, type="regular")).type == "regular"

    def test_node_type_is_read_only(self, node_config):
        node = Node(node_config)
        with pytest.raises(AttributeError):
            node.type = "regular"


@pytest.mark.parametrize(
    "incoming, outgoing, is_od, expected",
    [
        (2, 2, False, "onetoone"),  # between two neighbours
        (2, 2, True, "regular"),  # virtual links add a third pair
        (1, 1, False, "onetoone"),  # dead end
        (1, 1, True, "onetoone"),
        (3, 3, False, "regular"),  # intersection
        (3, 3, True, "regular"),
    ],
)
def test_node_type_rule(incoming, outgoing, is_od, expected):
    assert node_type(incoming, outgoing, is_od) == expected


def test_node_config_rejects_unknown_type():
    with pytest.raises(ValueError, match="type must be one of"):
        NodeConfig(id=1, type="origin")


def _corridor_config(node_types):
    """0 ⇄ 1 ⇄ 2 with origin 0 and destination 2; node_types gives each NodeConfig.type."""
    adjacency_matrix = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    links = [
        LinkConfig(link_id=(i, j), start_node=i, end_node=j, unit_time=1.0, length=10.0,
                   width=2.0, free_flow_speed=1.0, k_critical=1.0, k_jam=5.0)
        for i, j in [(0, 1), (1, 0), (1, 2), (2, 1)]
    ]
    nodes = [NodeConfig(id=n, type=t) for n, t in enumerate(node_types)]
    return NetworkConfig(
        adjacency_matrix=adjacency_matrix, links=links, nodes=nodes,
        origin_nodes=[0], destination_nodes=[2],
    )


def test_network_derives_node_types_when_not_given():
    network = Network(_corridor_config([None, None, None]))
    network.create()
    assert {nid: node.type for nid, node in network.nodes.items()} == {
        0: "onetoone", 1: "onetoone", 2: "onetoone",
    }


def test_network_uses_given_node_type():
    network = Network(_corridor_config([None, "regular", None]))
    network.create()
    assert network.nodes[1].type == "regular"  # derived would be "onetoone"
    assert network.nodes[0].type == "onetoone"
