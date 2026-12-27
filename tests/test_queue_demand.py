"""Demand that cannot enter in a step waits at the origin (simulation.queue_demand)."""

import numpy as np
import pytest

import pednstream.utils  # noqa: F401  (must be imported before pednstream.ltm)
from pednstream.ltm.link import BaseLink
from pednstream.ltm.node import RegularNode


class _Street(BaseLink):
    """Street with a fixed receiving flow and nobody walking towards the origin."""

    def __init__(self, link_id, steps, capacity):
        super().__init__(link_id, None, None, steps)
        self.capacity = capacity
        self.receiving_flow = np.zeros(steps + 1)
        self.sending_flow = np.zeros(steps + 1)
        self.reverse_link = self

    def cal_sending_flow(self, t):
        return 0.0

    def cal_receiving_flow_with_reverse(self, t, reverse_sending_flow):
        return self.capacity


def _enter(demand, queue, capacity=100.0):
    """People entering per step at an origin that splits 50/50 over two streets."""
    T = len(demand)
    node = RegularNode(0)
    node.incoming_links = [_Street("a_in", T, capacity), _Street("b_in", T, capacity)]
    node.outgoing_links = [_Street("a", T, capacity), _Street("b", T, capacity)]
    node._create_virtual_link(0, "in", True, {"simulation_steps": T})
    node._create_virtual_link(0, "out", False, {"simulation_steps": T})
    node.init_node()
    node.get_matrix_A()
    node.demand = np.array(demand, dtype=float)
    node.queue_demand = queue
    # rows: from a, from b, from the origin (to a, to b)
    node.turning_fractions = np.array([0, 1, 0, 1, 0.5, 0.5], dtype=float)
    entered = []
    for t in range(1, T + 1):
        node.assign_flows(t)
        entered.append(node.q[2])
    return entered, node


def test_leftover_is_dropped_by_default():
    entered, node = _enter([3, 3], queue=False)
    assert entered == [2, 2]
    assert node.waiting_demand == 0


def test_leftover_waits_for_the_next_step():
    entered, node = _enter([3, 3], queue=True)
    assert entered == [2, 4]
    assert node.waiting_demand == 0


def test_people_blocked_by_a_full_street_wait_too():
    entered, node = _enter([10, 0, 0], queue=True, capacity=2.0)
    assert entered == [4, 4, 2]
    assert node.waiting_demand == 0


@pytest.mark.parametrize("queue", [False, True])
def test_entered_plus_waiting_never_exceeds_demand(queue):
    demand = [1, 0, 2, 5, 1, 1, 0, 3]
    entered, node = _enter(demand, queue)
    total = sum(entered) + node.waiting_demand
    assert total == sum(demand) if queue else total < sum(demand)
