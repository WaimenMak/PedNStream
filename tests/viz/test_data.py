"""RunData: copying results from a simulation, saving and loading them."""

import subprocess
import sys

import numpy as np
import pytest

import pednstream as ps
from pednstream.viz.data import LINK_METRICS


def test_from_simulation_copies_link_arrays(simulation, run_data, steps):
    links = list(simulation.network.links.values())
    assert run_data.last_step == steps
    assert [tuple(link) for link in run_data.layout.links.tolist()] == list(simulation.network.links)
    for metric in LINK_METRICS:
        assert run_data.series[metric].shape == (steps + 1, len(links))
        for k, link in enumerate(links):
            np.testing.assert_allclose(run_data.series[metric][:, k], getattr(link, metric), rtol=1e-6)


def test_layout(run_data):
    layout = run_data.layout
    assert layout.origin_nodes == (0,) and layout.destination_nodes == (3,)
    assert layout.controller_nodes == (1,)
    assert layout.position_of()[2] == (15.0, 8.0)
    assert (0, 3) in layout.od_paths
    for k, r in enumerate(layout.reverse):  # every link here is two-way
        assert tuple(layout.links[r]) == tuple(layout.links[k][::-1])


def test_people_entered_and_arrived(simulation, run_data):
    nodes = simulation.network.nodes
    assert run_data.entered[-1, 0] == pytest.approx(nodes[0].virtual_incoming_link.cumulative_outflow[-1])
    assert run_data.arrived[-1, 0] == pytest.approx(nodes[3].virtual_outgoing_link.cumulative_inflow[-1])
    assert run_data.entered[-1, 0] > 0


def test_npz_round_trip(run_data, tmp_path):
    path = run_data.save(tmp_path / "run")  # .npz added
    assert path.name == "run.npz"
    for loaded in (ps.viz.RunData.load(path), ps.viz.RunData.load(tmp_path)):
        assert loaded.last_step == run_data.last_step
        assert loaded.layout.od_paths == run_data.layout.od_paths
        assert loaded.layout.position_of() == run_data.layout.position_of()
        for name in ("links", "reverse", "width", "length", "is_separator", "node_ids"):
            np.testing.assert_array_equal(getattr(loaded.layout, name), getattr(run_data.layout, name))
        assert set(loaded.series) == set(run_data.series)
        for metric, values in run_data.series.items():
            np.testing.assert_array_equal(loaded.series[metric], values)
        np.testing.assert_array_equal(loaded.entered, run_data.entered)


def test_json_export_loads_back(run_data, tmp_path):
    run_data.save(tmp_path / "run.npz", json_export=True)
    (tmp_path / "run.npz").unlink()  # force the JSON loader
    loaded = ps.viz.RunData.load(tmp_path, positions=run_data.layout.position_of())
    assert loaded.layout.position_of() == run_data.layout.position_of()
    for metric in LINK_METRICS:
        np.testing.assert_array_equal(loaded.series[metric], run_data.series[metric])


def test_loads_output_handler_folder(simulation, run_data, tmp_path):
    output = ps.OutputHandler(base_dir=tmp_path, simulation_dir="run")
    output.save_network_state(simulation)
    loaded = ps.viz.RunData.load(output.simulation_dir)
    np.testing.assert_array_equal(loaded.layout.links, run_data.layout.links)
    assert loaded.layout.od_paths == run_data.layout.od_paths
    for metric in LINK_METRICS:
        np.testing.assert_allclose(loaded.series[metric], run_data.series[metric], rtol=1e-6)
    # Gates are only saved at controller nodes: elsewhere they read as fully open.
    assert not np.isnan(loaded.series["front_gate_width"]).any()


def test_load_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        ps.viz.RunData.load(tmp_path)


def test_access_helpers(run_data, steps):
    link = tuple(run_data.layout.links[0])
    np.testing.assert_array_equal(run_data.link_series("density", link), run_data.series["density"][:, 0])
    assert run_data.values("density", 10).shape == (run_data.layout.n_links,)
    with pytest.raises(KeyError):
        run_data.values("nope", 0)
    with pytest.raises(IndexError):
        run_data.values("density", steps + 1)
    with pytest.raises(KeyError):
        run_data.link_series("density", (0, 99))


def test_partial_run(make_simulation):
    simulation = make_simulation()
    simulation.run(until=30)
    data = ps.viz.RunData.from_simulation(simulation)
    assert data.last_step == 30
    assert data.series["density"].shape[0] == 31


def test_saving_needs_no_plotting_library(tmp_path, scenario_yaml):
    """Headless use: simulate and save without matplotlib ever being imported."""
    yaml_path = scenario_yaml(30)
    code = (
        "import sys, warnings; warnings.simplefilter('ignore'); import pednstream as ps\n"
        f"s = ps.Simulation.from_configs(ps.load_config({str(yaml_path)!r})); s.run()\n"
        f"ps.viz.RunData.from_simulation(s).save({str(tmp_path / 'run.npz')!r})\n"
        "print([m for m in ('matplotlib', 'pandas') if m in sys.modules])"
    )
    env = headless_env()
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert result.stdout.strip().splitlines()[-1] == "[]"
    assert (tmp_path / "run.npz").exists()


def test_json_export_needs_no_pandas(tmp_path, scenario_yaml):
    """The legacy JSON export streams through OutputHandler's writer without loading pandas."""
    yaml_path = scenario_yaml(30)
    code = (
        "import sys, warnings; warnings.simplefilter('ignore'); import pednstream as ps\n"
        f"s = ps.Simulation.from_configs(ps.load_config({str(yaml_path)!r})); s.run()\n"
        f"ps.viz.RunData.from_simulation(s).save({str(tmp_path / 'run.npz')!r}, json_export=True)\n"
        "print([m for m in ('matplotlib', 'pandas') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=headless_env(), check=True)
    assert result.stdout.strip().splitlines()[-1] == "[]"
    assert (tmp_path / "link_data.json").exists()


def headless_env():
    import os

    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "MPLBACKEND")}
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    return env
