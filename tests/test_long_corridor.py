"""A long corridor with demand at both ends: a full run conserves pedestrians and stays physical.

Six nodes in a row (0 - 1 - 2 - 3 - 4 - 5), 100 m streets, origins at both ends and no
destination nodes, so there is no route choice: every node splits its flow equally over
its outgoing links, and people leave the network at either end.
"""

import json

import numpy as np
import pytest

import pednstream as ps
from pednstream.utils.config import DemandParams, ScenarioParams, build_configs
from pednstream.utils.output_handler import OutputHandler

STEPS = 600
ORIGINS = (5, 0)
K_JAM = 6
DEFAULT_LINK = {
    "length": 100,  # 50 m shows spillback
    "width": 2,
    "free_flow_speed": 1.1,
    "k_critical": 2,
    "k_jam": K_JAM,
    "fd_type": "yperman",
    "bi_factor": 1,
}


@pytest.fixture(scope="module")
def simulation():
    adjacency = np.zeros((6, 6))
    for i in range(5):
        adjacency[i, i + 1] = adjacency[i + 1, i] = 1
    params = ScenarioParams(
        origin_nodes=ORIGINS,
        destination_nodes=(),
        simulation_steps=STEPS,
        unit_time=10,
        default_link=DEFAULT_LINK,
        link_overrides={},
        demand={
            origin: DemandParams(peak_lambda=25, base_lambda=5) for origin in ORIGINS
        },
        controller_nodes=frozenset(),
        controller_links=frozenset(),
        seed=1,  # the demand is random: a seed makes the test reproducible
        adjacency_matrix=adjacency,
    )
    sim = ps.Simulation.from_configs(build_configs(params))
    sim.run()
    return sim


def _totals(simulation, step):
    """People that entered, that left the network, and that are on a link at ``step``."""
    nodes = simulation.network.nodes.values()
    entered = sum(
        n.virtual_incoming_link.cumulative_outflow[step] for n in nodes if n.virtual_incoming_link
    )
    left = sum(
        n.virtual_outgoing_link.cumulative_inflow[step] for n in nodes if n.virtual_outgoing_link
    )
    on_links = sum(link.num_pedestrians[step] for link in simulation.network.links.values())
    return entered, left, on_links


def test_runs_every_step(simulation):
    assert simulation.time_step == STEPS
    assert simulation.path_finder is None  # no destinations: no route choice


def test_pedestrians_are_conserved(simulation):
    for step in (STEPS // 4, STEPS // 2, STEPS - 1):
        entered, left, on_links = _totals(simulation, step)
        assert entered - left == pytest.approx(on_links, rel=1e-5, abs=1e-3)
    entered, left, _ = _totals(simulation, STEPS - 1)
    assert entered > 0 and left > 0  # people entered and walked out at the far end


def test_both_origins_send_people(simulation):
    for origin in ORIGINS:
        node = simulation.network.nodes[origin]
        assert node.virtual_incoming_link.cumulative_outflow[STEPS - 1] > 0


def test_flows_and_densities_stay_physical(simulation):
    for link_id, link in simulation.network.links.items():
        assert link.inflow.min() >= 0, link_id
        assert link.outflow.min() >= 0, link_id
        assert link.num_pedestrians.min() >= 0, link_id
        assert link.density.min() >= 0, link_id
        assert link.density.max() <= K_JAM + 1e-6, link_id


def test_results_can_be_saved(simulation, tmp_path):
    handler = OutputHandler(base_dir=tmp_path, simulation_dir="long_corridor")
    handler.save_network_state(simulation)
    params = json.loads((handler.simulation_dir / "network_params.json").read_text())
    assert params["simulation_steps"] == STEPS
    assert len(json.loads((handler.simulation_dir / "link_data.json").read_text())) == 10
