"""OutputHandler: buffered, streamed saving of simulation results (steps 0..time_step)."""

import inspect
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pednstream.ltm.simulation import Simulation
from pednstream.utils.config import DemandParams, PathFinderParams, ScenarioParams, build_configs
from pednstream.utils.output_handler import (
    DEFAULT_BUFFER_SIZE,
    TIME_SERIES_METRICS,
    OutputHandler,
    link_records,
    network_params,
    node_records,
    open_buffered,
    write_json_object,
)

STEPS = 160
PARTIAL = 40


def corridor() -> Simulation:
    """Corridor 0-1-2-3-4: separator on 1-2, gate controller at node 3, two-way demand."""
    adjacency = np.zeros((5, 5))
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4)]:
        adjacency[i, j] = adjacency[j, i] = 1
    params = ScenarioParams(
        origin_nodes=(0, 4),
        destination_nodes=(4, 0),
        simulation_steps=STEPS,
        unit_time=1,
        default_link={"length": 30, "width": 3, "free_flow_speed": 1.2, "k_critical": 2, "k_jam": 6},
        link_overrides={},
        demand={
            0: DemandParams(pattern="constant", base_lambda=2),
            4: DemandParams(pattern="constant", base_lambda=1),
        },
        controller_nodes=frozenset({3}),
        controller_links=frozenset({(1, 2)}),
        seed=1,
        path_finder=PathFinderParams(k_paths=2),
        adjacency_matrix=adjacency,
        od_flows={},
    )
    return Simulation.from_configs(build_configs(params))


def run(until=None) -> Simulation:
    simulation = corridor()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simulation.run(until)
    return simulation


@pytest.fixture(scope="module")
def full_run():
    return run()


@pytest.fixture(scope="module")
def partial_run():
    return run(PARTIAL)


def save(simulation, folder) -> Path:
    handler = OutputHandler(base_dir=folder, simulation_dir="run")
    handler.save_network_state(simulation)
    handler.save_time_series(simulation)
    return handler.simulation_dir


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


# ---------------------------------------------------------------------- buffer
def test_default_buffer_size_is_one_mebibyte(tmp_path):
    assert DEFAULT_BUFFER_SIZE == 1024 * 1024
    assert OutputHandler(base_dir=tmp_path, simulation_dir="run").buffer_size == DEFAULT_BUFFER_SIZE
    assert OutputHandler(base_dir=tmp_path, simulation_dir="run", buffer_size=4096).buffer_size == 4096


@pytest.mark.parametrize("size, error", [(0, ValueError), (-1, ValueError), (1.5, TypeError),
                                         (True, TypeError), ("1024", TypeError)])
def test_invalid_buffer_size(tmp_path, size, error):
    with pytest.raises(error):
        OutputHandler(base_dir=tmp_path, simulation_dir="run", buffer_size=size)


def test_writes_wait_in_the_buffer_until_it_is_full(tmp_path):
    path = tmp_path / "out.txt"
    with open_buffered(path, buffer_size=64) as fh:
        for _ in range(64):
            fh.write("a")
        assert path.stat().st_size == 0  # 64 bytes, still in memory
        fh.write("b")
        assert path.stat().st_size >= 64  # buffer full: written to disk
        fh.write("c" * 200)  # larger than the buffer: written straight through
        assert path.stat().st_size == 265
    assert path.read_text() == "a" * 64 + "b" + "c" * 200


def test_handler_writes_through_its_buffer(tmp_path):
    handler = OutputHandler(base_dir=tmp_path, simulation_dir="run", buffer_size=32)
    with handler._open("x.txt") as fh:
        for _ in range(32):
            fh.write("x")
        assert (handler.simulation_dir / "x.txt").stat().st_size == 0
        fh.write("x")
        assert (handler.simulation_dir / "x.txt").stat().st_size > 0


def test_default_folder_is_next_to_the_calling_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # must not matter
    handler = OutputHandler(simulation_dir="run")
    try:
        assert handler.base_dir == Path(__file__).resolve().parent / "outputs"
        assert handler.simulation_dir.is_dir()
    finally:
        handler.simulation_dir.rmdir()
        if not any(handler.base_dir.iterdir()):
            handler.base_dir.rmdir()


# ---------------------------------------------------------------------- JSON writer
@pytest.mark.parametrize("indent", [None, 2, 0, "\t"])
@pytest.mark.parametrize("data", [
    {},
    {"a": 1},
    {"0-1": {"density": [0.1, 0.30000001192092896], "parameters": {"length": 30, "width": 3}},
     "1-0": {"empty_list": [], "empty_dict": {}, "links": [[0, 1], [1, 2]]}},
    {0: {"total": 1.5}, 12: None, 1.5: True, True: "yes", None: [1, "two"]},
])
def test_write_json_object_matches_json_dump(tmp_path, data, indent):
    path = tmp_path / "out.json"
    with open_buffered(path, buffer_size=16) as fh:
        write_json_object(fh, iter(data.items()), indent=indent)
    assert path.read_text() == json.dumps(data, indent=indent)


# ---------------------------------------------------------------------- records
def test_records_are_streamed_one_at_a_time(full_run):
    assert inspect.isgenerator(link_records(full_run))
    assert inspect.isgenerator(node_records(full_run))
    key, entry = next(link_records(full_run))
    assert key == "{}-{}".format(*next(iter(full_run.network.links)))
    assert "density" in entry


def test_link_records_content(full_run):
    links = dict(link_records(full_run))
    assert set(links) == {f"{u}-{v}" for u, v in full_run.network.links}
    with_gates = {k for k, v in links.items() if "back_gate_width" in v and "front_gate_width" in v}
    assert with_gates == {"2-3", "3-2", "3-4", "4-3"}  # links touching gate controller 3
    assert {k for k, v in links.items() if v.get("is_separator")} == {"1-2", "2-1"}
    link = full_run.network.links[(0, 1)]
    np.testing.assert_array_equal(links["0-1"]["density"], link.density)
    assert links["0-1"]["parameters"]["k_jam"] == link.k_jam


# ---------------------------------------------------------------------- saved files
def series_lengths(link_data):
    return {len(v) for entry in link_data.values() for v in entry.values() if isinstance(v, list)}


def test_full_run_files(full_run, tmp_path):
    folder = save(full_run, tmp_path)
    assert series_lengths(read(folder, "link_data")) == {STEPS + 1}
    nodes = read(folder, "node_data")
    assert {len(v["demand"]) for v in nodes.values() if v["demand"]} == {STEPS + 1}
    assert nodes["0"]["total_demand"] > 0 and nodes["4"]["total_outflow"] > 0
    params = read(folder, "network_params")
    assert params == json.loads(json.dumps(network_params(full_run)))
    assert params["simulation_steps"] == params["last_step"] == STEPS
    table = pd.read_csv(folder / "time_series.csv")
    assert list(table.columns) == ["time_step", "link_id", *TIME_SERIES_METRICS]
    assert table["time_step"].max() == STEPS
    assert len(table) == (STEPS + 1) * len(full_run.network.links)


def test_csv_holds_the_same_data_as_the_json(full_run, tmp_path):
    folder = save(full_run, tmp_path)
    links = read(folder, "link_data")
    table = pd.read_csv(folder / "time_series.csv")
    for link_id, rows in table.groupby("link_id"):
        assert rows["time_step"].tolist() == list(range(STEPS + 1))
        for metric in TIME_SERIES_METRICS:
            np.testing.assert_allclose(rows[metric].to_numpy(), links[link_id][metric], rtol=1e-6)


def test_partial_run_saves_only_simulated_steps(partial_run, tmp_path):
    folder = save(partial_run, tmp_path)
    assert series_lengths(read(folder, "link_data")) == {PARTIAL + 1}
    nodes = read(folder, "node_data")
    entered = partial_run.network.nodes[0].virtual_incoming_link.cumulative_outflow[PARTIAL]
    assert nodes["0"]["total_demand"] == entered > 0  # not the zero of a step not simulated yet
    params = read(folder, "network_params")
    assert params["last_step"] == PARTIAL and params["simulation_steps"] == STEPS
    table = pd.read_csv(folder / "time_series.csv")
    assert table["time_step"].max() == PARTIAL
    assert len(table) == (PARTIAL + 1) * len(partial_run.network.links)


def test_saving_is_independent_of_the_buffer_size(full_run, tmp_path):
    reference = save(full_run, tmp_path / "default")
    handler = OutputHandler(base_dir=tmp_path / "small", simulation_dir="run", buffer_size=7)
    handler.save_network_state(full_run)
    handler.save_time_series(full_run)
    for name in ("link_data.json", "node_data.json", "network_params.json", "time_series.csv"):
        assert (handler.simulation_dir / name).read_bytes() == (reference / name).read_bytes()


def test_load_simulation_round_trip(full_run, tmp_path):
    folder = save(full_run, tmp_path)
    data = OutputHandler.load_simulation(str(folder))
    assert set(data) == {"link_data", "node_data", "network_params", "time_series"}
    assert data["link_data"] == read(folder, "link_data")
    assert data["network_params"]["last_step"] == STEPS
    assert isinstance(data["time_series"], pd.DataFrame)
