"""The top-level package: `import pednstream as ps` is all a user needs."""

import ast
import json
import re
import subprocess
import sys
import textwrap
import tomllib
import warnings
from pathlib import Path

import pytest

import pednstream as ps

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "pednstream"

# Import name -> distribution name, where they differ.
DISTRIBUTION = {"yaml": "pyyaml"}


def test_public_names_resolve():
    for name in ps.__all__:
        assert getattr(ps, name) is not None, name
    assert set(ps.__all__) <= set(dir(ps))


def test_lazy_names_are_the_module_objects():
    from pednstream.utils.output_handler import OutputHandler

    import pednstream.viz

    assert ps.OutputHandler is OutputHandler
    assert ps.viz is pednstream.viz


def test_network_visualizer_was_removed():
    assert "NetworkVisualizer" not in ps.__all__
    with pytest.raises(AttributeError, match=r"NetworkVisualizer was removed.*pednstream\.viz"):
        ps.NetworkVisualizer  # noqa: B018
    # The names the message points to exist.
    for name in ("RunData", "plot_network", "plot_od_paths", "plot_link_series",
                 "animate_network", "LiveViewer"):
        assert name in ps.viz.__all__, name


def test_config_errors_share_a_base_class():
    from pednstream import exceptions

    assert ps.PedNStreamError is exceptions.PedNStreamError
    assert "PedNStreamError" in ps.__all__
    assert issubclass(ps.InvalidConfigError, ps.PedNStreamError)
    assert issubclass(ps.RequiredConfigError, ps.PedNStreamError)


def test_pednstream_error_catches_an_invalid_config(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(textwrap.dedent("""\
        network:
          adjacency_matrix: [[0, 1], [1, 0]]
          origin_nodes: [0]
          destination_nodes: [1]
        simulation:
          simulation_steps: 10
          unit_time: 1
        default_link:
          length: 10
          width: 2
          free_flow_speed: 1.2
          k_critical: 2
          k_jam: 6
        od_flows:
          "0_7": 1.0  # node 7 does not exist
    """))
    with pytest.raises(ps.PedNStreamError, match="destination 7") as raised:
        ps.load_config(path)
    assert isinstance(raised.value, ps.InvalidConfigError)


def test_unknown_attribute_raises():
    with pytest.raises(AttributeError, match="has no attribute 'Nope'"):
        ps.Nope  # noqa: B018


def test_import_does_not_load_plotting_or_pandas():
    code = (
        "import sys, pednstream; "
        "print([m for m in ('matplotlib', 'pandas') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_run_and_save_with_top_level_names_only(tmp_path):
    """Corridor 0 - 1 - 2, walked from 0 to 2."""
    config = tmp_path / "sim_params.yaml"
    config.write_text(textwrap.dedent("""
        network:
          origin_nodes: [0]
          destination_nodes: [2]
          adjacency_matrix: [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
        simulation:
          simulation_steps: 60
          unit_time: 1
          seed: 0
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
    """))

    simulation = ps.Simulation.from_configs(ps.load_config(config))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simulation.run()
    assert simulation.time_step == 60

    output = ps.OutputHandler(base_dir=tmp_path / "outputs", simulation_dir="corridor")
    output.save_network_state(simulation)
    nodes = json.loads((output.simulation_dir / "node_data.json").read_text())
    assert nodes["2"]["total_outflow"] > 0  # people reached the destination


def _module_level_imports(tree: ast.Module) -> set[str]:
    """Top-level package names imported when the module is imported (not inside functions)."""
    names = set()

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return  # imported only when called (e.g. optional folium in viz.web_map)
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return names


def test_module_level_imports_are_declared_dependencies():
    """Everything imported when pednstream is used must be installed by `pip install pednstream`."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    declared = {
        re.match(r"[A-Za-z0-9_.\-]+", spec).group(0).lower().replace("_", "-")
        for spec in project["dependencies"]
    }

    imported = set()
    for path in SRC.rglob("*.py"):
        if path.name == "depricated_network.py":
            continue
        imported |= _module_level_imports(ast.parse(path.read_text()))
    third_party = {
        name for name in imported
        if name not in sys.stdlib_module_names and name != "pednstream"
    }

    missing = {
        name for name in third_party
        if DISTRIBUTION.get(name, name).lower().replace("_", "-") not in declared
    }
    assert not missing, f"imported but not in [project].dependencies: {sorted(missing)}"


def test_ltm_exports():
    import pednstream.ltm as ltm
    from pednstream.ltm.network import NetworkConfig, RouteChoice
    from pednstream.ltm.solver import solve

    for name in ltm.__all__:
        assert getattr(ltm, name) is not None, name
    assert ltm.NetworkConfig is NetworkConfig
    assert ltm.RouteChoice is RouteChoice
    assert ltm.solve_node_flows is solve
    assert "NodeFlowSolver" not in ltm.__all__  # a star-import must not warn


def test_ltm_node_flow_solver_is_a_deprecated_alias():
    import pednstream.ltm as ltm

    with pytest.warns(DeprecationWarning, match="solve_node_flows"):
        alias = ltm.NodeFlowSolver
    assert alias is ltm.solve_node_flows
    with pytest.warns(DeprecationWarning, match="solve_node_flows"):
        from pednstream.ltm import NodeFlowSolver  # noqa: F401
    with pytest.raises(AttributeError, match="has no attribute 'Nope'"):
        ltm.Nope  # noqa: B018


def test_importing_ltm_does_not_warn():
    code = "import pednstream, pednstream.ltm, pednstream.utils; from pednstream.ltm import *"
    subprocess.run([sys.executable, "-W", "error::DeprecationWarning", "-c", code], check=True)
