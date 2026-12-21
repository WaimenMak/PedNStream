"""Configuration interface.

It enables users to load configuration parameters from a YAML file and validate them.
It also provides functionality to build NetworkConfig and SimulationConfig dataclasses
from the normalized scenario parameters.
"""

import csv
import json
import os
import pickle
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Any, Iterable, Optional, Mapping
from pednstream.exceptions import RequiredConfigError, InvalidConfigError
from pednstream.log import level_number
from pednstream.ltm.link import LinkConfig
from pednstream.ltm.network import NetworkConfig
from pednstream.ltm.node import NodeConfig
from pednstream.ltm.od_manager import BUILT_IN_PATTERNS, DEFAULT_PATTERN, DemandConfig
from pednstream.ltm.path_finder import PathFinderParams  # defined with the PathFinder
from dataclasses import dataclass, field, fields

# Expected filename of the adjacency matrix when
# provided as a separate file.
ADJ_MATRIX_FILENAME = "adj_matrix.npy"
# Optional data files next to the YAML file.
EDGE_DISTANCES_FILENAME = "edge_distances.pkl"  # {(i, j): length}, sets link lengths
NODE_POSITIONS_FILENAME = "node_positions.json"  # {"node_id": [x, y]}, used for plots

# Link parameters of the default_link section and of each links.<i_j> entry. Any other
# key is an error (see validate_config). Required ones must be in default_link; optional
# ones default to the LinkConfig defaults (None: the gate width defaults to the link
# width). The other LinkConfig fields (link_id, start_node, end_node, unit_time,
# is_controller) are set by the loader, not by the user.
REQUIRED_LINK_PARAMETERS = ("length", "width", "free_flow_speed", "k_critical", "k_jam")
_OPTIONAL_LINK_PARAMETER_NAMES = (
    "gamma",
    "bi_factor",
    "fd_type",
    "speed_noise_std",
    "activity_probability",
    "front_gate_width",
    "back_gate_width",
)
# The defaults are defined once, in LinkConfig.
_LINK_CONFIG_DEFAULTS = {f.name: f.default for f in fields(LinkConfig)}
OPTIONAL_LINK_PARAMETERS = {
    name: _LINK_CONFIG_DEFAULTS[name] for name in _OPTIONAL_LINK_PARAMETER_NAMES
}
LINK_PARAMETERS = REQUIRED_LINK_PARAMETERS + tuple(OPTIONAL_LINK_PARAMETERS)

# Keys of the simulation section (see read_scenario).
SIMULATION_KEYS = (
    "simulation_steps", "unit_time", "seed", "log_level", "assign_flows_type", "path_finder",
)


@dataclass
class SimulationConfig:
    """Configuration for simulation runtime and parameters."""
    simulation_steps: int
    unit_time: float
    assign_flows_type: str
    seed: Optional[int]
    path_finder: PathFinderParams
    demand_params: dict  # Original YAML demand section for generating runtime demand
    od_flows: dict       # OD flows mapping (origin, destination) -> flow
    log_level: Optional[str] = None  # level of every PedNStream logger; None: leave it as is


class DemandParams:
    """Demand settings of one origin: its ``demand.origin_<id>`` section, as attributes.

    Any key is kept, since custom demand patterns may read their own keys. Built-in
    patterns read the DemandConfig fields (see ltm.od_manager).
    """

    def __init__(self, **kwargs):
        """Store every setting as an attribute of the same name."""
        for k, v in kwargs.items():
            setattr(self, k, v)


@dataclass(frozen=True)
class ScenarioParams:
    """Normalized scenario specification from YAML config.

    Contains all the parameters needed to initialize a Network instance and run a simulation.
    """
    origin_nodes: tuple[int, ...]
    destination_nodes: tuple[int, ...]
    simulation_steps: int
    unit_time: float
    default_link: Mapping[str, Any]
    link_overrides: Mapping[tuple[int, int], Mapping[str, Any]]
    demand: Mapping[int, DemandParams]
    controller_nodes: Optional[frozenset[int]]
    controller_links: Optional[frozenset[tuple[int, int]]]
    # TODO: controller_schedule is not set by read_scenario and not read anywhere;
    # to be reviewed by an expert (keep for a future feature, or remove).
    controller_schedule: Optional[Mapping[int, Any]] = field(default_factory=dict)
    seed: int | None = None
    log_level: str | None = None
    assign_flows_type: str = "classic"
    path_finder: PathFinderParams = field(default_factory=PathFinderParams)
    adjacency_matrix: np.ndarray | None = None
    od_flows: Optional[Mapping[tuple[int, int], float]] = None
    # TODO: links is not set by read_scenario and not read anywhere (link settings are in
    # link_overrides); to be reviewed by an expert (keep or remove).
    links: Optional[Mapping[tuple[int, int], Mapping[str, Any]]] = None
    positions: Optional[Mapping[int, tuple[float, float]]] = None

    def od_flows_from_file(self, path: Path) -> None:
        """Load OD flows from a long-format CSV with columns: origin, destination, weight.

        Args:
            path (Path): Path to the CSV file containing OD flows.
        """
        object.__setattr__(
            self,
            "od_flows",
            _load_od_flows_from_csv(
                path,
                origin_nodes=self.origin_nodes,
                destination_nodes=self.destination_nodes,
            ),
        )
        return None


def _load_od_flows_from_csv(
    csv_path: Path,
    origin_nodes: tuple[int, ...],
    destination_nodes: tuple[int, ...]
) -> Dict[tuple, float]:
    """Load OD flows from a long-format CSV with columns: origin, destination, weight.

    Pairs whose origin/destination are not in the declared node lists are
    silently filtered out. Zero weights are preserved.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"od_flows_csv file not found: {csv_path}")

    origin_set = set(origin_nodes)
    destination_set = set(destination_nodes)
    od_flows: Dict[tuple, float] = {}

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        required_cols = {"origin", "destination", "weight"}
        if reader.fieldnames is None or not required_cols.issubset(reader.fieldnames):
            raise InvalidConfigError(
                f"od_flows_csv '{csv_path}' must have columns: "
                f"{sorted(required_cols)}; got {reader.fieldnames}"
            )

        for row in reader:
            o = int(row["origin"])
            d = int(row["destination"])
            if o not in origin_set or d not in destination_set:
                continue
            od_flows[(o, d)] = float(row["weight"])

    return od_flows


def _fetch_data_files(path: str) -> Dict[str, Path]:
    """Fetches data files from a directory.

    Args:
        path: Path to the simulation data directory containing files like adj_matrix.npy,
        node_positions.json, od_flows.csv, etc.

    Returns:
        dict: A dictionary containing paths to files at the root of path.
    """
    data_dir = Path(path)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Simulation data directory not found: {data_dir}")

    # filter only files
    data_files = {f.name: f for f in data_dir.iterdir() if f.is_file()}

    return data_files


def _read_edge_distances(path: Path) -> dict:
    """Read {(i, j): length} from a pickle file."""
    with open(path, "rb") as f:
        distances = pickle.load(f)
    if not isinstance(distances, dict):
        raise InvalidConfigError(
            f"{EDGE_DISTANCES_FILENAME} must contain a dict {{(i, j): length}}, got {type(distances).__name__}"
        )
    return distances


def _with_edge_lengths(
    link_overrides: dict, distances: dict, adjacency_matrix: np.ndarray
) -> dict:
    """Add a length to every link of the adjacency matrix that has a distance.

    Each link gets the (i, j), i < j, distance (or (j, i) if only that one exists), for
    both directions, so a street has the same length both ways. Entries that are not links
    of the adjacency matrix are ignored. A link listed in the YAML ``links`` section (in
    either direction) keeps its key, and a length set there wins.
    """
    merged = {key: dict(value) for key, value in link_overrides.items()}
    rows, cols = np.nonzero(np.triu(adjacency_matrix == 1, k=1))
    for i, j in zip(rows.tolist(), cols.tolist()):
        distance = distances.get((i, j), distances.get((j, i)))
        if distance is None:
            continue
        key = (j, i) if (j, i) in merged and (i, j) not in merged else (i, j)
        merged[key] = {"length": float(distance), **merged.get(key, {})}
    return merged


def _read_node_positions(path: Path) -> dict:
    """Read {node_id: (x, y)} from a JSON file with string keys."""
    with open(path, "r") as f:
        raw = json.load(f)
    return {int(node): tuple(position) for node, position in raw.items()}


def read_scenario(path: str | os.PathLike) -> ScenarioParams:
    """Read and validate a scenario configuration from a YAML file.

    Optional data files in the same folder are picked up automatically:

    - adj_matrix.npy: the adjacency matrix, unless the YAML defines one.
    - edge_distances.pkl: link lengths, {(i, j): length}. Both directions of a link get
      the (i, j), i < j, length. A length set in the YAML ``links`` section wins.
    - node_positions.json: node positions for plots, {"node_id": [x, y]}.

    Args:
        path: Path to the YAML configuration file (str or path-like, e.g. pathlib.Path).

    Returns:
        ScenarioParams: A dataclass containing the normalized scenario parameters.
    """
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    # Validate the configuration
    validate_config(config)

    # retrieve adjacency matrix from either YAML or .npy file
    data_files = _fetch_data_files(str(Path(path).parent))
    if config["network"].get("adjacency_matrix") and ADJ_MATRIX_FILENAME in data_files:
        raise InvalidConfigError(
            f"Both 'adjacency_matrix' in YAML and {ADJ_MATRIX_FILENAME} file found; pick one."
        )
    elif config["network"].get("adjacency_matrix"):
        adjacency_matrix = np.array(config["network"]["adjacency_matrix"])
    elif ADJ_MATRIX_FILENAME in data_files:
        adjacency_matrix = np.load(data_files[ADJ_MATRIX_FILENAME].as_posix())
    else:
        adjacency_matrix = None

    # Link overrides can only be checked once the adjacency matrix is known
    _validate_links(config, adjacency_matrix=adjacency_matrix)
    link_overrides = {
        _parse_pair_key(k, label="links", example="i_j"): v
        for k, v in config.get("links", {}).items()
    }
    if EDGE_DISTANCES_FILENAME in data_files and adjacency_matrix is not None:
        link_overrides = _with_edge_lengths(
            link_overrides, _read_edge_distances(data_files[EDGE_DISTANCES_FILENAME]), adjacency_matrix
        )
    positions = (
        _read_node_positions(data_files[NODE_POSITIONS_FILENAME])
        if NODE_POSITIONS_FILENAME in data_files else None
    )

    # Initialize ScenarioParams dataclass
    scenario_params = ScenarioParams(
        origin_nodes=tuple(config["network"]["origin_nodes"]),
        destination_nodes=tuple(config["network"].get("destination_nodes", [])),
        simulation_steps=config["simulation"]["simulation_steps"],
        unit_time=config["simulation"]["unit_time"],
        default_link=config["default_link"],
        link_overrides=link_overrides,
        demand={
            int(k.split("_")[1]): DemandParams(**v)
            for k, v in config.get("demand", {}).items()
        },
        od_flows={
            _parse_pair_key(k, label="od_flows", example="origin_destination"): v
            for k, v in config.get("od_flows", {}).items()
        },
        controller_nodes=frozenset(
            map(int, config.get("controllers", {}).get("nodes", []))
        ),
        controller_links=frozenset(
            _parse_pair_key(k, label="controllers.links", example="i_j")
            for k in config.get("controllers", {}).get("links", [])
        ),
        seed=config["simulation"].get("seed"),
        log_level=config["simulation"].get("log_level"),
        assign_flows_type=config["simulation"].get("assign_flows_type", "classic"),
        path_finder=PathFinderParams.from_mapping(config["simulation"].get("path_finder")),
        adjacency_matrix=adjacency_matrix,
        positions=positions,
    )

    # Load OD flows from CSV if specified, relative to the YAML file
    if "od_flows_csv" in config:
        scenario_params.od_flows_from_file(Path(path).parent / config["od_flows_csv"])

    return scenario_params


def _validate_od_flows(config: Dict[str, Any]) -> None:
    """Validate OD-flow key format and node membership."""
    if "od_flows" not in config:
        return

    origin_nodes = config["network"].get("origin_nodes", [])
    destination_nodes = config["network"].get("destination_nodes", [])

    if not destination_nodes:
        raise InvalidConfigError(
            "od_flows requires destination_nodes to be defined and non-empty"
        )

    for od_pair in config["od_flows"].keys():
        origin, dest = _parse_pair_key(
            od_pair,
            label="od_flows",
            example="origin_destination (e.g., '1_2')",
        )

        if origin not in origin_nodes:
            raise InvalidConfigError(
                f"od_flows key '{od_pair}': origin {origin} is not in origin_nodes {origin_nodes}"
            )

        if dest not in destination_nodes:
            raise InvalidConfigError(
                f"od_flows key '{od_pair}': destination {dest} is not in destination_nodes {destination_nodes}"
            )

    return None


def _validate_od_flows_csv(config: Dict[str, Any]) -> None:
    """Validate that od_flows_csv is not used together with od_flows.

    Also validates that destination_nodes is defined.
    """
    if "od_flows_csv" not in config:
        return

    if "od_flows" in config:
        raise InvalidConfigError(
            "Cannot specify both 'od_flows' and 'od_flows_csv'; pick one"
        )

    destination_nodes = config["network"].get("destination_nodes", [])
    if not destination_nodes:
        raise InvalidConfigError(
            "od_flows_csv requires destination_nodes to be defined and non-empty"
        )


def _validate_demand(config: Dict[str, Any]) -> None:
    """Validate demand key format and origin membership."""
    if "demand" not in config:
        return

    origin_nodes = config["network"].get("origin_nodes", [])

    for demand_key in config["demand"].keys():
        if not demand_key.startswith("origin_"):
            raise InvalidConfigError(
                f"Invalid demand key format: '{demand_key}'. Expected 'origin_X' (e.g., 'origin_0')"
            )

        try:
            origin_id = int(demand_key.split("_")[1])
        except (IndexError, ValueError) as exc:
            raise InvalidConfigError(
                f"Invalid demand key format: '{demand_key}'. Expected 'origin_X' where X is an integer"
            ) from exc

        if origin_id not in origin_nodes:
            raise InvalidConfigError(
                f"demand key '{demand_key}': origin {origin_id} is not in origin_nodes {origin_nodes}"
            )


def _validate_links(
    config: Dict[str, Any], adjacency_matrix: Optional[np.ndarray] = None
) -> None:
    """Validate link key format and edge existence when adjacency is available."""
    if "links" not in config or adjacency_matrix is None:
        return

    for link_key in config["links"].keys():
        i, j = _parse_pair_key(link_key, label="links", example="i_j (e.g., '1_2')")

        if i >= adjacency_matrix.shape[0] or j >= adjacency_matrix.shape[1]:
            raise InvalidConfigError(
                f"links key '{link_key}': node index out of bounds for adjacency matrix of shape {adjacency_matrix.shape}"
            )

        if adjacency_matrix[i, j] != 1:
            raise InvalidConfigError(
                f"links key '{link_key}': no edge exists between nodes {i} and {j} in adjacency matrix"
            )


def validate_config(config: Dict[str, Any]) -> None:
    """Validate structure of configuration parameters.

    Link overrides are checked against the adjacency matrix separately, once it is known
    (see read_scenario and _validate_links).

    Args:
        config: Configuration dictionary to validate

    Raises:
        RequiredConfigError: If required section/field is missing
        InvalidConfigError: If configuration value is invalid
    """
    required_fields = {
        "network": ["origin_nodes"],
        "simulation": ["simulation_steps", "unit_time"],
        "default_link": REQUIRED_LINK_PARAMETERS,
    }

    for section, names in required_fields.items():
        if section not in config:
            raise RequiredConfigError(
                f"Missing required section in configuration: {section}"
            )

        for name in names:
            if name not in config[section]:
                raise RequiredConfigError(
                    f"Missing required field in configuration: {name} in section {section}"
                )
    _validate_od_flows(config)
    _validate_od_flows_csv(config)
    _validate_demand(config)
    _validate_known_keys(config)
    _validate_log_level(config)
    _validate_path_finder(config)
    return None


def _reject_unknown_keys(section: str, values: Any, valid: Iterable[str]) -> None:
    """Raise InvalidConfigError if a mapping has keys that are not in valid."""
    if not isinstance(values, Mapping):
        return
    valid = list(valid)
    unknown = sorted(set(values) - set(valid), key=str)
    if unknown:
        raise InvalidConfigError(
            f"{section}: unknown parameter(s) {unknown}; valid ones are {valid}"
        )


def _validate_known_keys(config: Dict[str, Any]) -> None:
    """Reject unknown keys, so that typos (e.g. ``k_jamm``) are not silently ignored.

    Checked sections: simulation, default_link, each links.<i_j> entry, and each
    demand.origin_<id> whose pattern is built in (or not given: the default is built in).
    Custom patterns receive the whole demand section and may read any key. The
    simulation.path_finder keys are checked by _validate_path_finder.
    """
    _reject_unknown_keys("simulation", config["simulation"], SIMULATION_KEYS)
    _reject_unknown_keys("default_link", config["default_link"], LINK_PARAMETERS)
    for link_key, values in (config.get("links") or {}).items():
        _reject_unknown_keys(f"links.{link_key}", values, LINK_PARAMETERS)

    demand_keys = [f.name for f in fields(DemandConfig)]
    for origin_key, values in (config.get("demand") or {}).items():
        if isinstance(values, Mapping) and values.get("pattern", DEFAULT_PATTERN) in BUILT_IN_PATTERNS:
            _reject_unknown_keys(f"demand.{origin_key}", values, demand_keys)


def _validate_log_level(config: Dict[str, Any]) -> None:
    """Validate the optional simulation.log_level (a level name such as "INFO")."""
    level = config["simulation"].get("log_level")
    if level is None:
        return
    try:
        level_number(level)
    except ValueError as exc:
        raise InvalidConfigError(f"simulation.log_level: {exc}") from exc


def _validate_path_finder(config: Dict[str, Any]) -> None:
    """Validate the optional simulation.path_finder section (see PathFinderParams)."""
    try:
        PathFinderParams.from_mapping(config["simulation"].get("path_finder"))
    except (TypeError, ValueError) as exc:
        raise InvalidConfigError(f"simulation.path_finder: {exc}") from exc


# Building the NetworkConfig and SimulationConfig from the ScenarioParams


def _build_link_configs(
    adjacency_matrix: np.ndarray,
    default_link: Dict[str, Any],
    links_overrides: Mapping[tuple[int, int], Mapping[str, Any]],
    unit_time: float,
    controller_links: frozenset[tuple[int, int]] = frozenset(),
) -> list:
    """Build a list of LinkConfig objects from the adjacency matrix.

    For each edge (i, j) in the adjacency matrix, creates both a forward (i→j)
    and reverse (j→i) LinkConfig. Uses link-specific overrides when available,
    otherwise falls back to default_link parameters.

    Args:
        adjacency_matrix: NxN numpy array of 0s and 1s.
        default_link: Default link parameters from YAML (length, width, etc.)
        links_overrides: Link-specific overrides, keyed by (i, j) tuples.
        unit_time: Unit time for the simulation.
        controller_links: Set of controller links as (i, j) tuples, e.g. {(1, 2)}.

    Returns:
        List of LinkConfig dataclass instances.
    """
    link_configs = []
    num_nodes = adjacency_matrix.shape[0]

    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if adjacency_matrix[i, j] != 1:
                continue

            # Resolve parameters: check both (i, j) and (j, i) keys
            forward_key = (i, j)
            reverse_key = (j, i)
            if forward_key in links_overrides:
                merged_params = {**default_link, **links_overrides[forward_key]}
            elif reverse_key in links_overrides:
                merged_params = {**default_link, **links_overrides[reverse_key]}
            else:
                merged_params = dict(default_link)

            # Determine if this is a controller (separator) link
            is_controller = (
                forward_key in controller_links
                or reverse_key in controller_links
            )

            link_params = {name: merged_params[name] for name in REQUIRED_LINK_PARAMETERS}
            link_params.update(
                (name, merged_params.get(name, default))
                for name, default in OPTIONAL_LINK_PARAMETERS.items()
            )

            # Build forward LinkConfig (i → j)
            forward_config = LinkConfig(
                start_node=i,
                end_node=j,
                link_id=(i, j),
                unit_time=unit_time,
                is_controller=is_controller,
                **link_params,
            )

            # Build reverse LinkConfig (j → i): its front gate is the forward link's back
            # gate, and the other way round
            reverse_config = LinkConfig(
                start_node=j,
                end_node=i,
                link_id=(j, i),
                unit_time=unit_time,
                is_controller=is_controller,
                **{
                    **link_params,
                    "front_gate_width": link_params["back_gate_width"],
                    "back_gate_width": link_params["front_gate_width"],
                },
            )

            link_configs.append(forward_config)
            link_configs.append(reverse_config)

    return link_configs


def _build_node_configs(
    adjacency_matrix: np.ndarray,
    controller_nodes: set = set(),
) -> list:
    """Build a list of NodeConfig objects from the adjacency matrix.

    The node type is left as None, so the Network derives it from the adjacency matrix
    and the origin/destination nodes (see node.node_type). Demand is not set here: the
    Simulation generates it from the demand section.

    Args:
        adjacency_matrix: NxN numpy array of 0s and 1s.
        controller_nodes: Optional set of controller node IDs (gate control).

    Returns:
        List of NodeConfig dataclass instances.
    """
    if controller_nodes is None:
        controller_nodes = set()

    node_configs = []
    num_nodes = adjacency_matrix.shape[0]

    for node_id in range(num_nodes):
        node_config = NodeConfig(
            id=node_id,
            is_controller=node_id in controller_nodes,
        )
        node_configs.append(node_config)

    return node_configs


def build_configs(params: ScenarioParams, positions=None) -> dict[str, NetworkConfig | SimulationConfig]:
    """Build NetworkConfig and SimulationConfig dataclasses from the ScenarioParams (incl. its adjacency matrix).

    Args:
        params: ScenarioParams dataclass containing the normalized scenario parameters.
        positions: Optional dictionary of node positions; defaults to params.positions.

    Returns:
        dict: A dictionary containing 'network' and 'simulation' keys with their respective dataclass instances.

    """
    simulation_steps = params.simulation_steps
    unit_time = params.unit_time
    adjacency_matrix = params.adjacency_matrix

    # Build LinkConfig list
    controller_links = params.controller_links
    links_configs = _build_link_configs(
        adjacency_matrix=adjacency_matrix,
        default_link=params.default_link,
        links_overrides=params.link_overrides,
        unit_time=unit_time,
        controller_links=controller_links,
    )

    # Build NodeConfig list
    controller_nodes = params.controller_nodes
    nodes_configs = _build_node_configs(
        adjacency_matrix=adjacency_matrix,
        controller_nodes=controller_nodes,
    )

    # OD flows are already keyed by (origin, destination) tuples
    od_flows = dict(params.od_flows or {})

    network_config = NetworkConfig(
        adjacency_matrix=adjacency_matrix,
        links=links_configs,
        nodes=nodes_configs,
        origin_nodes=params.origin_nodes,
        destination_nodes=params.destination_nodes,
        positions=dict(positions if positions is not None else params.positions or {}),
    )

    simulation_config = SimulationConfig(
        simulation_steps=simulation_steps,
        unit_time=unit_time,
        assign_flows_type=params.assign_flows_type,
        seed=params.seed,
        log_level=params.log_level,
        path_finder=params.path_finder,
        demand_params=params.demand,
        od_flows=od_flows,
    )

    return {"network": network_config, "simulation": simulation_config}


def _parse_pair_key(key: str, label: str, example: str) -> tuple[int, int]:
    """Parse keys in the form 'i_j' and return integer tuple (i, j)."""
    if not isinstance(key, str):
        # YAML allows "_" as a digit separator, so an unquoted 0_7 is read as the
        # number 7 (and 1_23 and 12_3 both as 123): the node pair cannot be recovered.
        raise InvalidConfigError(
            f"Invalid {label} key {key!r}: expected an '{example}' string, got "
            f"{type(key).__name__}. YAML reads an unquoted key such as 0_7 as the "
            f"number 7; quote it, e.g. '0_7'."
        )
    try:
        parts = key.split("_")
        if len(parts) != 2:
            raise ValueError
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise InvalidConfigError(
            f"Invalid {label} key format: '{key}'. Expected '{example}'"
        ) from exc


def load_config(path: str | os.PathLike) -> dict:
    """Load a YAML configuration file and build configuration dataclasses.

    Args:
        path: Path to the YAML configuration file (str or path-like, e.g. pathlib.Path).

    Returns:
        dict: A dictionary containing 'network' and 'simulation' keys with their respective dataclasses.
    """
    scenario_params = read_scenario(path)
    configs = build_configs(scenario_params)
    return configs
