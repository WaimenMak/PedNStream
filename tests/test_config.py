"""Unit tests for pednstream.utils.config."""

import copy
import textwrap

import numpy as np
import pytest

from pednstream.exceptions import InvalidConfigError, RequiredConfigError
from pednstream.ltm.network import Network
from pednstream.utils.config import (
    LINK_PARAMETERS,
    DemandParams,
    PathFinderParams,
    ScenarioParams,
    build_configs,
    read_scenario,
    _validate_links,
    load_config,
    validate_config,
)

# Small network: 0 - 1 - 2 - 3, plus 1 - 4
ADJ = np.zeros((5, 5), dtype=int)
for i, j in [(0, 1), (1, 2), (2, 3), (1, 4)]:
    ADJ[i, j] = ADJ[j, i] = 1

DEFAULT_LINK = {
    "length": 50,
    "width": 2,
    "free_flow_speed": 1.1,
    "k_critical": 2,
    "k_jam": 6,
}

BASE_CONFIG = {
    "network": {"origin_nodes": [0, 2], "destination_nodes": [3]},
    "simulation": {"simulation_steps": 10, "unit_time": 1.0},
    "default_link": DEFAULT_LINK,
}

SCENARIO_YAML = """
network:
  origin_nodes: [0, 2]
  destination_nodes: [3]
simulation:
  simulation_steps: 10
  unit_time: 1.0
  seed: 42
  path_finder:
    k_paths: 3
default_link:
  length: 50
  width: 2
  free_flow_speed: 1.1
  k_critical: 2
  k_jam: 6
links:
  "1_2":
    length: 120
demand:
  origin_0:
    peak_lambda: 10
controllers:
  nodes: [1]
  links: ["2_3"]
od_flows_csv: my_od.csv
"""

OD_CSV = "origin,destination,weight\n0,3,10.5\n2,3,0\n9,3,1\n"


def make_params(**overrides) -> ScenarioParams:
    """ScenarioParams for the 5-node test network."""
    fields = dict(
        origin_nodes=(0, 2),
        destination_nodes=(3,),
        simulation_steps=10,
        unit_time=1.0,
        default_link=DEFAULT_LINK,
        link_overrides={},
        demand={},
        controller_nodes=frozenset(),
        controller_links=frozenset(),
        seed=42,
        path_finder=PathFinderParams(k_paths=3),
        adjacency_matrix=ADJ,
        od_flows={},
    )
    fields.update(overrides)
    return ScenarioParams(**fields)


def test_validate_config_accepts_valid_config():
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["od_flows"] = {"0_3": 10, "2_3": 5}
    cfg["demand"] = {"origin_0": {"peak_lambda": 10}}
    cfg["links"] = {"1_2": {"length": 120}}

    validate_config(cfg)


def _set(path, value):
    """Return a mutator that sets cfg[path[0]][path[1]]... = value."""
    def mutate(cfg):
        target = cfg
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return mutate


def _drop(path):
    def mutate(cfg):
        target = cfg
        for key in path[:-1]:
            target = target[key]
        target.pop(path[-1])
    return mutate


@pytest.mark.parametrize(
    "mutate, exc, match",
    [
        pytest.param(_drop(["network"]), RequiredConfigError, "section in configuration: network", id="missing-section"),
        pytest.param(_drop(["default_link", "k_jam"]), RequiredConfigError, "k_jam in section default_link", id="missing-field"),
        pytest.param(_set(["od_flows"], {"9_3": 1}), InvalidConfigError, "origin 9", id="od-unknown-origin"),
        pytest.param(_set(["od_flows"], {"0_9": 1}), InvalidConfigError, "destination 9", id="od-unknown-destination"),
        pytest.param(_set(["od_flows"], {"0-3": 1}), InvalidConfigError, "Invalid od_flows key", id="od-malformed-key"),
        pytest.param(
            lambda c: (_set(["network", "destination_nodes"], [])(c), _set(["od_flows"], {"0_3": 1})(c)),
            InvalidConfigError, "destination_nodes", id="od-without-destinations",
        ),
        pytest.param(
            lambda c: (_set(["od_flows"], {"0_3": 1})(c), _set(["od_flows_csv"], "od.csv")(c)),
            InvalidConfigError, "pick one", id="od-and-csv",
        ),
        pytest.param(
            lambda c: (_drop(["network", "destination_nodes"])(c), _set(["od_flows_csv"], "od.csv")(c)),
            InvalidConfigError, "destination_nodes", id="csv-without-destinations",
        ),
        pytest.param(_set(["demand"], {"node_0": {}}), InvalidConfigError, "Invalid demand key", id="demand-bad-prefix"),
        pytest.param(_set(["demand"], {"origin_x": {}}), InvalidConfigError, "Invalid demand key", id="demand-non-int"),
        pytest.param(_set(["demand"], {"origin_9": {}}), InvalidConfigError, "origin 9", id="demand-unknown-origin"),
        pytest.param(
            _set(["default_link", "k_jamm"], 6), InvalidConfigError,
            r"default_link: unknown parameter\(s\) \['k_jamm'\]", id="default-link-unknown-key",
        ),
        pytest.param(
            _set(["links"], {"1_2": {"lenght": 120}}), InvalidConfigError,
            r"links.1_2: unknown parameter\(s\) \['lenght'\]", id="link-unknown-key",
        ),
        pytest.param(
            _set(["simulation", "steps"], 10), InvalidConfigError,
            r"simulation: unknown parameter\(s\) \['steps'\]", id="simulation-unknown-key",
        ),
        pytest.param(
            _set(["demand"], {"origin_0": {"pattern": "constant", "lambda": 3}}), InvalidConfigError,
            r"demand.origin_0: unknown parameter\(s\) \['lambda'\]", id="demand-unknown-key",
        ),
        pytest.param(
            _set(["demand"], {"origin_0": {"peak_lamda": 3}}), InvalidConfigError,
            r"demand.origin_0: unknown parameter\(s\)", id="demand-default-pattern-unknown-key",
        ),
        pytest.param(
            _set(["simulation", "path_finder"], {"theta": 10}),
            InvalidConfigError, r"path_finder: unknown parameter\(s\) \['theta'\]", id="path-finder-unknown-key",
        ),
        pytest.param(
            _set(["simulation", "path_finder"], {"detour_exploration_mode": "avoid"}),
            InvalidConfigError, "detour_exploration_mode must be one of", id="path-finder-bad-mode",
        ),
    ],
)
def test_validate_config_rejects_invalid_config(mutate, exc, match):
    cfg = copy.deepcopy(BASE_CONFIG)
    mutate(cfg)

    with pytest.raises(exc, match=match):
        validate_config(cfg)


def test_validate_config_accepts_all_known_keys():
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["simulation"].update(
        seed=1, log_level="INFO", assign_flows_type="classic", path_finder={"k_paths": 2},
    )
    cfg["default_link"] = {name: 0.5 for name in LINK_PARAMETERS} | {"k_jam": 6, "fd_type": "yperman"}
    cfg["links"] = {"1_2": {"length": 120, "front_gate_width": 1.0}}
    cfg["demand"] = {
        "origin_0": {"pattern": "single_peak", "base_lambda": 1, "peak_lambda": 5, "peak_position": 0.3},
    }

    validate_config(cfg)


def test_custom_demand_pattern_accepts_any_key():
    """Custom patterns receive the whole demand section, so their keys are not checked."""
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["demand"] = {"origin_0": {"pattern": "my_pattern", "rate": 3, "anything": [1, 2]}}

    validate_config(cfg)


@pytest.mark.parametrize(
    "links, match",
    [
        pytest.param({"0_2": {}}, "no edge exists", id="link-missing-edge"),
        pytest.param({"0_99": {}}, "out of bounds", id="link-out-of-bounds"),
    ],
)
def test_validate_links_rejects_links_not_in_network(links, match):
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["links"] = links

    with pytest.raises(InvalidConfigError, match=match):
        _validate_links(cfg, adjacency_matrix=ADJ)


@pytest.mark.parametrize("adjacency_source", ["npy_file", "inline_yaml"])
def test_read_scenario_normalizes_config(tmp_path, adjacency_source):
    yaml_text = SCENARIO_YAML
    if adjacency_source == "npy_file":
        np.save(tmp_path / "adj_matrix.npy", ADJ)
    else:
        yaml_text = yaml_text.replace(
            "  destination_nodes: [3]\n",
            f"  destination_nodes: [3]\n  adjacency_matrix: {ADJ.tolist()}\n",
        )
    (tmp_path / "my_od.csv").write_text(OD_CSV)
    cfg_path = tmp_path / "sim.yaml"
    cfg_path.write_text(textwrap.dedent(yaml_text))

    params = read_scenario(cfg_path)

    np.testing.assert_array_equal(params.adjacency_matrix, ADJ)
    assert params.origin_nodes == (0, 2)
    assert params.destination_nodes == (3,)
    assert params.simulation_steps == 10
    assert params.seed == 42
    assert params.assign_flows_type == "classic"
    assert params.path_finder.k_paths == 3
    assert params.link_overrides == {(1, 2): {"length": 120}}
    assert isinstance(params.demand[0], DemandParams)
    assert params.demand[0].peak_lambda == 10
    assert params.controller_nodes == frozenset({1})
    assert params.controller_links == frozenset({(2, 3)})
    # Row with unknown origin 9 is filtered out, zero weight is kept
    assert params.od_flows == {(0, 3): 10.5, (2, 3): 0.0}


@pytest.mark.parametrize(
    "network_extra, match",
    [
        pytest.param("  adjacency_matrix: [[0, 1], [1, 0]]\n", "pick one", id="inline-and-file-adjacency"),
        pytest.param("", "no edge exists", id="link-not-in-network"),
    ],
)
def test_read_scenario_rejects_inconsistent_config(tmp_path, network_extra, match):
    np.save(tmp_path / "adj_matrix.npy", ADJ)
    cfg_path = tmp_path / "sim.yaml"
    cfg_path.write_text(
        "network:\n"
        "  origin_nodes: [0]\n"
        + network_extra
        + textwrap.dedent("""
        simulation:
          simulation_steps: 10
          unit_time: 1.0
        default_link:
          length: 50
          width: 2
          free_flow_speed: 1.1
          k_critical: 2
          k_jam: 6
        links:
          "0_2":
            length: 120
        """)
    )

    with pytest.raises(InvalidConfigError, match=match):
        read_scenario(cfg_path)


@pytest.mark.parametrize(
    "csv_text, exc",
    [
        pytest.param(None, FileNotFoundError, id="missing-file"),
        pytest.param("from,to,value\n0,3,1\n", InvalidConfigError, id="missing-columns"),
    ],
)
def test_od_flows_from_file_rejects_bad_input(tmp_path, csv_text, exc):
    csv_path = tmp_path / "od_flows.csv"
    if csv_text is not None:
        csv_path.write_text(csv_text)

    with pytest.raises(exc):
        make_params().od_flows_from_file(csv_path)


def test_build_configs_creates_links_and_nodes():
    params = make_params(
        link_overrides={(1, 2): {"length": 120, "front_gate_width": 0.5}},
        controller_links=frozenset({(2, 3)}),
        demand={0: DemandParams(peak_lambda=10)},
    )

    configs = build_configs(params)

    assert set(configs) == {"network", "simulation"}
    network_config, simulation_config = configs["network"], configs["simulation"]

    links = {link.link_id: link for link in network_config.links}
    assert set(links) == {
        (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (1, 4), (4, 1),
    }
    # Overrides apply in both directions; gate widths swap on the reverse link
    assert links[(1, 2)].length == links[(2, 1)].length == 120
    assert links[(0, 1)].length == 50
    assert (links[(1, 2)].front_gate_width, links[(1, 2)].back_gate_width) == (0.5, 2)
    assert (links[(2, 1)].front_gate_width, links[(2, 1)].back_gate_width) == (2, 0.5)
    assert {lid for lid, link in links.items() if link.is_controller} == {(2, 3), (3, 2)}

    # Node types are left to the Network: degree-1 and plain degree-2 nodes are
    # one-to-one; OD degree-2 nodes and hubs are regular
    assert all(node.type is None for node in network_config.nodes)
    network = Network(network_config)
    network.create()
    node_types = {node_id: node.type for node_id, node in network.nodes.items()}
    assert node_types == {
        0: "onetoone", 1: "regular", 2: "regular", 3: "onetoone", 4: "onetoone",
    }
    assert network_config.origin_nodes == (0, 2)
    assert network_config.destination_nodes == (3,)

    assert simulation_config.simulation_steps == 10
    assert simulation_config.unit_time == 1.0
    assert simulation_config.seed == 42
    assert simulation_config.assign_flows_type == "classic"
    assert simulation_config.path_finder == PathFinderParams(k_paths=3)
    assert simulation_config.demand_params is params.demand
    assert simulation_config.od_flows == {}


def test_build_configs_passes_od_flows():
    params = make_params(od_flows={(0, 3): 10.5, (2, 3): 0.0})

    simulation_config = build_configs(params)["simulation"]

    assert simulation_config.od_flows == {(0, 3): 10.5, (2, 3): 0.0}


def test_read_scenario_reads_edge_distances_and_positions(tmp_path):
    """edge_distances.pkl sets link lengths (YAML `links` wins); node_positions.json sets positions."""
    import json
    import pickle

    np.save(tmp_path / "adj_matrix.npy", ADJ)
    (tmp_path / "my_od.csv").write_text(OD_CSV)
    yaml_text = textwrap.dedent(SCENARIO_YAML).replace('  "1_2":\n    length: 120\n', '  "2_1":\n    width: 3\n')
    (tmp_path / "sim.yaml").write_text(yaml_text)
    distances = {
        (0, 1): 10.0, (1, 0): 11.0,  # the i < j distance is used for both directions
        (2, 1): 20.0,                # only the reverse key exists
        (2, 3): 30.0,
        (0, 3): 99.0,                # not a link: ignored
    }
    with open(tmp_path / "edge_distances.pkl", "wb") as f:
        pickle.dump(distances, f)
    (tmp_path / "node_positions.json").write_text(json.dumps({str(n): [n, 2 * n] for n in range(5)}))

    params = read_scenario(tmp_path / "sim.yaml")

    assert params.link_overrides == {
        (0, 1): {"length": 10.0},
        (2, 1): {"length": 20.0, "width": 3},  # YAML key kept, length added
        (2, 3): {"length": 30.0},
    }  # (1, 4) has no distance: default length
    assert params.positions == {n: (n, 2 * n) for n in range(5)}

    configs = build_configs(params)
    lengths = {link.link_id: link.length for link in configs["network"].links}
    assert lengths[(0, 1)] == lengths[(1, 0)] == 10.0
    assert lengths[(1, 2)] == lengths[(2, 1)] == 20.0
    assert lengths[(1, 4)] == DEFAULT_LINK["length"]
    assert configs["network"].positions[3] == (3, 6)


def test_yaml_link_length_wins_over_edge_distances(tmp_path):
    import pickle

    np.save(tmp_path / "adj_matrix.npy", ADJ)
    (tmp_path / "my_od.csv").write_text(OD_CSV)
    (tmp_path / "sim.yaml").write_text(textwrap.dedent(SCENARIO_YAML))  # links: 1_2 length 120
    with open(tmp_path / "edge_distances.pkl", "wb") as f:
        pickle.dump({(1, 2): 20.0}, f)

    assert read_scenario(tmp_path / "sim.yaml").link_overrides == {(1, 2): {"length": 120}}


# Unquoted "i_j" keys: YAML allows "_" as a digit separator, so 0_1 is read as the
# number 1. The loader must reject them with InvalidConfigError, not crash.
_UNQUOTED_BASE = """
network:
  adjacency_matrix: [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
  origin_nodes: [0]
  destination_nodes: [2]
simulation:
  simulation_steps: 10
  unit_time: 10
default_link:
  length: 50
  width: 1
  free_flow_speed: 1.5
  k_critical: 2
  k_jam: 6
demand:
  origin_0:
    peak_lambda: 5
"""


@pytest.mark.parametrize(
    "section, label",
    [
        pytest.param("od_flows:\n  0_2: 1\n", "od_flows", id="od_flows"),
        pytest.param("links:\n  0_1:\n    width: 2\n", "links", id="links"),
        pytest.param("controllers:\n  links: [1_2]\n", "controllers.links", id="controllers-links"),
    ],
)
def test_unquoted_pair_key_is_an_invalid_config(tmp_path, section, label):
    path = tmp_path / "sim_params.yaml"
    path.write_text(_UNQUOTED_BASE + section)

    with pytest.raises(InvalidConfigError, match=rf"Invalid {label} key .* quote it"):
        load_config(path)


@pytest.mark.parametrize(
    "section",
    [
        pytest.param("od_flows:\n  '0_2': 1\n", id="od_flows"),
        pytest.param("links:\n  '0_1':\n    width: 2\n", id="links"),
        pytest.param("controllers:\n  links: ['1_2']\n", id="controllers-links"),
    ],
)
def test_quoted_pair_key_loads(tmp_path, section):
    path = tmp_path / "sim_params.yaml"
    path.write_text(_UNQUOTED_BASE + section)

    load_config(path)
