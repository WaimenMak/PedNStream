"""Shared fixtures: a small simulated network with positions and a gate controller."""

import json
import textwrap
import warnings

import matplotlib
import pytest

matplotlib.use("Agg")

import pednstream as ps  # noqa: E402

STEPS = 100

SCENARIO = """
    network:
      origin_nodes: [0]
      destination_nodes: [3]
      adjacency_matrix: [[0,1,0,0],[1,0,1,1],[0,1,0,1],[0,1,1,0]]
    simulation:
      simulation_steps: {steps}
      unit_time: 1
      seed: 0
    controllers:
      nodes: [1]
    default_link:
      length: 10
      width: 2
      free_flow_speed: 1.1
      k_critical: 2
      k_jam: 6
    demand:
      origin_0:
        pattern: constant
        base_lambda: 1
"""
POSITIONS = {"0": [0, 0], "1": [10, 0], "2": [15, 8], "3": [20, 0]}


def write_scenario(folder, steps=STEPS):
    """Write the scenario (YAML and node positions) into ``folder``; returns the YAML path."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "node_positions.json").write_text(json.dumps(POSITIONS))
    path = folder / "sim_params.yaml"
    path.write_text(textwrap.dedent(SCENARIO.format(steps=steps)))
    return path


def build_simulation(folder, steps=STEPS):
    """A built (not yet run) simulation of the small scenario."""
    return ps.Simulation.from_configs(ps.load_config(write_scenario(folder, steps)))


def run_quietly(simulation):
    """Run, hiding the model's numerical warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simulation.run()
    return simulation


@pytest.fixture
def make_simulation(tmp_path):
    """Factory: ``make_simulation(steps=STEPS)`` builds a fresh (not yet run) simulation."""
    counter = iter(range(1000))
    return lambda steps=STEPS: build_simulation(tmp_path / f"scenario{next(counter)}", steps)


@pytest.fixture
def scenario_yaml(tmp_path):
    """Factory: ``scenario_yaml(steps)`` writes the scenario and returns its YAML path."""
    return lambda steps=STEPS: write_scenario(tmp_path / "scenario_files", steps)


@pytest.fixture
def steps():
    """Number of steps of the shared run."""
    return STEPS


@pytest.fixture(scope="session")
def simulation(tmp_path_factory):
    """A finished run of the small scenario."""
    return run_quietly(build_simulation(tmp_path_factory.mktemp("scenario")))


@pytest.fixture(scope="session")
def run_data(simulation):
    """RunData of the finished run."""
    return ps.viz.RunData.from_simulation(simulation)


@pytest.fixture(autouse=True)
def close_figures():
    """Close the figures (and collect the animations) a test created."""
    yield
    import gc

    import matplotlib.pyplot as plt

    plt.close("all")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # animations built only to be inspected
        gc.collect()
