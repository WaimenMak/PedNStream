"""Logging: one ``pednstream`` logger hierarchy, silent by default, set up by the user."""

import logging
import subprocess
import sys
import textwrap
import warnings

import pytest

import pednstream as ps
from pednstream.exceptions import InvalidConfigError
from pednstream.log import LOGGER_NAME, level_number, set_log_level
from pednstream.ltm import link_flow
from pednstream.ltm.link import LinkConfig, Regular

SCENARIO = """
    network:
      origin_nodes: [0]
      destination_nodes: [3]
      adjacency_matrix: [[0,1,0,0],[1,0,1,1],[0,1,0,1],[0,1,1,0]]
    simulation:
      simulation_steps: 30
      unit_time: 1
      seed: 0
      {log_level}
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


@pytest.fixture(autouse=True)
def restore_pednstream_logger():
    """Each test starts from, and leaves, the logger as the library sets it up."""
    logger = logging.getLogger(LOGGER_NAME)
    saved = logger.level, list(logger.handlers), logger.propagate
    yield
    for handler in logger.handlers:
        if handler not in saved[1]:
            handler.close()
    logger.setLevel(saved[0])
    logger.handlers[:] = saved[1]
    logger.propagate = saved[2]


def write_scenario(tmp_path, log_level=""):
    path = tmp_path / "sim_params.yaml"
    path.write_text(textwrap.dedent(SCENARIO.format(log_level=log_level)))
    return path


def run(path):
    simulation = ps.Simulation.from_configs(ps.load_config(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simulation.run()
    return simulation


def test_import_adds_only_a_null_handler():
    code = (
        "import logging, pednstream\n"
        "logger = logging.getLogger('pednstream')\n"
        "print(logger.level, [type(h).__name__ for h in logger.handlers], logging.getLogger().handlers)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "0 ['NullHandler'] []"


def test_modules_log_under_pednstream():
    for module in ("ltm.simulation", "ltm.path_finder", "ltm.od_manager", "ltm.link_flow", "ltm.node",
                   "viz.live", "viz.plots"):
        assert __import__(f"pednstream.{module}", fromlist=["logger"]).logger.name == f"pednstream.{module}"


def test_run_prints_nothing(tmp_path, capsys):
    run(write_scenario(tmp_path))
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_info_reports_setup_and_run(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        run(write_scenario(tmp_path))
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("Total demand of origin node 0") for m in messages)
    assert any(m.startswith("Routes:") for m in messages)
    assert any(m.startswith("Simulated steps 1 to 30 in") for m in messages)
    assert all(r.levelno >= logging.INFO for r in caplog.records)


def _negative_receiving_flow(time_step=2):
    common = dict(unit_time=1, length=12, width=2, free_flow_speed=1.4, k_critical=0.5, k_jam=5.0)
    link = Regular(LinkConfig(link_id=(1, 2), start_node=1, end_node=2, **common))
    link.allocate_state(10)
    # The reverse link occupies more than this link can store: the boundary is negative.
    return link_flow.receiving_flow(link, time_step, reverse_occupancy=1e6)


def test_negative_receiving_flow_is_a_debug_message(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        assert _negative_receiving_flow() == 0
    assert not caplog.records
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        _negative_receiving_flow()
    (record,) = caplog.records
    assert record.name == "pednstream.ltm.link_flow" and record.levelno == logging.DEBUG
    assert "Negative receiving flow" in record.getMessage() and "(1, 2)" in record.getMessage()


def test_configure_logging_does_not_duplicate_handlers(tmp_path, capsys):
    ps.configure_logging("INFO")
    ps.configure_logging("WARNING", file=tmp_path / "logs" / "run.log")
    logger = logging.getLogger(LOGGER_NAME)
    ours = [h for h in logger.handlers if getattr(h, "_pednstream", False)]
    assert len(ours) == 2  # one console, one file
    assert logger.level == logging.WARNING and logger.propagate is False
    logging.getLogger("pednstream.test").warning("hello %s", "file")
    for handler in ours:
        handler.flush()
    assert "hello file" in (tmp_path / "logs" / "run.log").read_text()
    assert capsys.readouterr().err.count("hello file") == 1


def test_configure_logging_file_only(tmp_path, capsys):
    ps.configure_logging("DEBUG", file=tmp_path / "run.log", console=False)
    logging.getLogger("pednstream.test").debug("quiet")
    assert capsys.readouterr().err == ""
    assert "quiet" in (tmp_path / "run.log").read_text()


def test_log_level_from_yaml(tmp_path):
    ps.Simulation.from_configs(ps.load_config(write_scenario(tmp_path, "log_level: debug")))
    assert logging.getLogger(LOGGER_NAME).level == logging.DEBUG


def test_invalid_log_level_in_yaml(tmp_path):
    with pytest.raises(InvalidConfigError, match="log_level"):
        ps.load_config(write_scenario(tmp_path, "log_level: LOUD"))


@pytest.mark.parametrize("level, expected", [("info", logging.INFO), ("WARNING", logging.WARNING), (10, 10)])
def test_level_names_and_numbers(level, expected):
    assert level_number(level) == expected
    set_log_level(level)
    assert logging.getLogger(LOGGER_NAME).level == expected


@pytest.mark.parametrize("level", ["LOUD", 0, -5, True])
def test_invalid_levels(level):
    with pytest.raises(ValueError):
        level_number(level)
