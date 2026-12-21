# Architecture

This page explains how PedNStream is put together: the main parts, what happens during a
run, the few concepts you need before changing the code, and where everything lives. How to
use the package is described in the [README](https://github.com/WaimenMak/PedNStream/blob/main/README.md); how to contribute in
[CONTRIBUTING.md](https://github.com/WaimenMak/PedNStream/blob/main/CONTRIBUTING.md).

## Overview

PedNStream simulates pedestrians on a network with the Link Transmission Model (LTM). The
network is a directed graph: every street is a pair of links, one per direction, and links
meet at nodes. Time advances in steps of `unit_time` seconds. At every step, each node
decides how many pedestrians cross it, from what its incoming links can send and what its
outgoing links can receive; then every link updates its density and speed.

The package has four layers. Each one only uses the layers before it:

```
  sim_params.yaml + data files
            │
            ▼
┌───────────────────────┐   load_config()      YAML → validated ScenarioParams
│ 1. Configuration      │ ───────────────────► → NetworkConfig + SimulationConfig
│    utils/config.py    │                        (plain dataclasses)
└───────────────────────┘
            │
            ▼
┌───────────────────────┐   Simulation          owns one run: demand, OD flows,
│ 2. Model              │   ├── Network         route choice, time loop
│    ltm/               │   │   ├── Node ──── solver (node model)
│                       │   │   └── Link ──── link_flow, fundamental_diagram
│                       │   ├── DemandGenerator, ODManager
│                       │   └── PathFinder      (route choice)
└───────────────────────┘
            │  results are read, never changed
            ▼
┌───────────────────────┐   RunData             arrays (time steps × links) + layout
│ 3. Results            │   OutputHandler       JSON / CSV files
│    viz/data.py,       │
│    utils/output_...   │
└───────────────────────┘
            │
            ▼
┌───────────────────────┐   plots, animations, live viewer, web map
│ 4. Visualization      │   (optional: matplotlib/folium are only imported here)
│    viz/               │
└───────────────────────┘
```

A few design rules hold throughout the code:

- **Configuration is data.** The configuration layer only produces dataclasses. The model
  never reads YAML, so a network can also be built in code (see
  `examples/build_network_in_code.py`).
- **Topology and run are separate.** `Network` holds the nodes, the links and their time
  series. `Simulation` owns everything that belongs to one run: the horizon, the demand,
  the OD flows, the route choice and the time loop.
- **The numerical core is plain functions.** The link flow model (`ltm/link_flow.py`), the
  node model (`ltm/solver.py`) and the fundamental diagram (`ltm/fundamental_diagram.py`)
  are functions that take a link or node and return numbers, so they can be read and
  tested in isolation.
- **Route choice is pluggable.** `Network` only knows the small `RouteChoice` protocol
  (`ltm/network.py`); `PathFinder` is its implementation.
- **Visualization is decoupled.** Results are copied into `RunData` (NumPy arrays only). No
  plotting library is imported while simulating, so runs work on headless systems, and the
  live viewer runs in a separate process.
- **Seeded runs are reproducible, bit for bit.** The order of random draws is part of the
  behavior (see *Randomness and reproducibility* below).
- **The library is silent.** It logs through Python's `logging` and never prints (see
  [CONTRIBUTING.md](https://github.com/WaimenMak/PedNStream/blob/main/CONTRIBUTING.md#logging)).

## The life of a run

### 1. Loading the configuration

`ps.load_config(path)` (`utils/config.py`) runs two steps:

1. `read_scenario(path)` reads the YAML file and checks it with `validate_config`: required
   sections and fields, unknown keys, OD pairs, demand keys, log level and route-choice
   parameters. It then reads the data files next to it (`adj_matrix.npy`,
   `edge_distances.pkl`, `node_positions.json`, an OD CSV), checks the link overrides
   against the adjacency matrix, and returns a frozen `ScenarioParams`.
2. `build_configs(params)` turns that into `{"network": NetworkConfig, "simulation":
   SimulationConfig}`. `NetworkConfig` holds the adjacency matrix and one `LinkConfig` per
   link (both directions of every street, defaults merged with the overrides) and one
   `NodeConfig` per node.

Configuration errors raise `RequiredConfigError` or `InvalidConfigError`, both subclasses
of `PedNStreamError` (`exceptions.py`).

### 2. Building the simulation

`Simulation(network_config, simulation_config)` (`ltm/simulation.py`) does, in this order:

1. Sets the log level and seeds NumPy's global generator, before any random draw.
2. `Network.create()`: creates the nodes and links, pairs every link with its reverse link,
   gives each node its type, adds virtual links to origins, destinations and dead ends,
   and fixes the order in which nodes are processed every step (`loading_order`).
3. `Network.allocate(simulation_steps)`: allocates the time-series arrays of every link.
4. Generates the demand of every origin (`DemandGenerator`) and stores it on the node.
5. If there are destinations: sets up the OD flows (`ODManager`) and the route choice
   (`PathFinder.find_od_paths`: paths per OD pair, detours at controllers, and the turn
   data of every intersection on a path).

### 3. One time step

`Simulation.step()` calls `Network.network_loading(t, route_choice, assign_flows_type)`,
then the observers:

```
for each node, in loading_order:
    route_choice.set_turning_fractions(node, t)     # intersections on a path only
    if the node lies on a path (or there is no route choice):
        node.assign_flows(t):
            s = sending flow of each incoming link    (link_flow.sending_flow)
            r = receiving flow of each outgoing link  (link_flow.receiving_flow)
            q = solver.solve(node, s, r)              (node model)
            write q to the links' cumulative in/outflows
for each link: update number of pedestrians and density at t
for each link: update speed, travel time, link flow at t   (needs all densities first)
for each observer: observer(simulation, t)
```

Virtual links stand for the outside world: the sending flow of an origin's incoming virtual
link is its demand, and the receiving flow of a destination's outgoing virtual link is a
large number (`NodeConfig.M`), so destinations absorb everyone who reaches them.

### 4. Results

Nothing is written during a run. Afterwards (or during it, from an observer):

- `viz.RunData.from_simulation(simulation)` copies the link time series into arrays of
  shape (time steps, links), plus the network layout (node positions, links, widths) and
  the OD paths. `RunData.save` writes a compressed `.npz` file; `RunData.load` reads it, or
  a folder written by `OutputHandler`.
- `utils.output_handler.OutputHandler` writes readable JSON and CSV files, streamed one
  link at a time through a buffer of a configurable size.
- The plotting functions in `viz/plots.py` only take a `RunData`.

## Concepts

### Links

| Class | Role |
|---|---|
| `BaseLink` | Identity, end nodes, cumulative inflow and outflow. |
| `Link` | A physical link: geometry, fundamental diagram, gates, density, speed, travel time. Its sending and receiving flows come from `link_flow.py`. |
| `Regular` | The usual link. Its speed depends on its own density and on its reverse link's (`BiDirectionalFd`, weighted by `bi_factor`). |
| `Separator` | A controller link: the corridor is split between the two directions by `separator_width`, so the directions do not slow each other down. |
| `VirtualLink` | Entry or exit of an origin, destination or dead end; it has no length or speed. |

Every link has two **gates**: `front_gate_width` limits the flow leaving it (sending flow),
`back_gate_width` the flow entering it (receiving flow). They default to the link's width
and are the control variables at controller nodes.

**Time-step convention.** Index 0 holds the initial state. At step `t`, sending and
receiving flows are computed from the state at `t - 1` and stored at index `t - 1`;
cumulative flows, the number of pedestrians, density and speed are stored at index `t`.
All arrays have `simulation_steps + 1` entries.

### Nodes and the node model

A node's flows are the vector `q = [outflow of each incoming link, inflow of each outgoing
link]`. Its **turning fractions** are a flat array of length `edge_num`: for each incoming
link, the shares towards every outgoing link except its own reverse link (no U-turns).
Without route choice they are equal shares.

The node **type** chooses the solver (`node.node_type`, `ltm/solver.py`):

- `"onetoone"`: two incoming and two outgoing links, so every incoming link has a single
  onward link. Its flow is the smaller of its sending flow and that link's receiving flow.
- `"regular"`: any other node. The `"classic"` method gives each turning movement the
  smaller of its demand and its share of the receiving flow; `"optimal"` solves a linear
  program that maximizes the total flow while staying close to the turning fractions.

The type is derived from the adjacency matrix unless `NodeConfig.type` sets it.

### Route choice

`PathFinder` (`ltm/path_finder.py`) works in two phases:

- **Set-up** (`find_od_paths`, once): the `k_paths` shortest paths of every OD pair, extra
  detour paths at controller nodes, and, for every intersection on a path, the turns that
  each OD pair can take there and their remaining distances (`NodeTurnState`).
- **Every step** (`set_turning_fractions`): at each intersection on a path (a node with more
  than two incoming links), each OD pair's turn probabilities come from a logit model over
  distance, congestion and capacity. They are mixed with the OD pairs' weights from the
  `ODManager` into the node's turning fractions. Link densities and capacities are cached
  once per step, since this code runs for every intersection at every step.

Only nodes on a path assign flows when route choice is active. Without destinations there
is no `PathFinder`, and every node uses its turning fractions as they are.

### Demand and OD flows

- `DemandGenerator` (`ltm/od_manager.py`) produces one demand profile per origin from the
  `demand` section: built-in patterns (`BUILT_IN_PATTERNS`) or custom functions passed to
  `Simulation(demand_patterns=...)`.
- `ODManager` holds the weight of every OD pair over time; the path finder reads it to
  split pedestrians between OD pairs at intersections.

### Controllers

Two kinds of controllers exist, and the code uses several names for them:

- a **controller node**, also called a *gater* (`controllers.nodes`,
  `NodeConfig.is_controller`, `Simulation.controller_gaters`): gate control at the node,
  through the gate widths of the links that meet there;
- a **controller link** (`controllers.links`, `LinkConfig.is_controller`): a `Separator`.

The simulation never changes controllers itself; user code does, between steps. The path
finder's `controller_nodes`, where it adds detours, are the controller nodes *plus* both
ends of every controller link, so they are not the same list as `controller_gaters`.

### Randomness and reproducibility

With a `seed`, a run gives the same results every time, bit for bit:

- the built-in demand patterns use one NumPy generator per origin, derived from the seed;
- everything else draws from NumPy's global generator, which the simulation seeds first:
  speed noise (`fundamental_diagram.py`), release and activity draws (`link_flow.py`), the
  reverse link's occupancy (`Regular` in `link.py`), route choice noise and one draw when
  the `PathFinder` is created (`path_finder.py`), and custom demand patterns.

So the **order** of the draws decides the results: the order of set-up (demand, then OD
flows, then path finder), the node `loading_order`, and the order of calls inside
`assign_flows` and `link_flow.py`. Code comments mark the places where order matters.
Changing it changes the results of every seeded run, and the characterization tests
(`tests/ltm/test_simulation_characterization.py`, `test_link_characterization.py`), which
compare full runs bit for bit with golden files in `tests/data/golden/`, will fail.

### Public API

| Import | Contents |
|---|---|
| `pednstream` (`ps`) | `Simulation`, `load_config`, `configure_logging`, `OutputHandler`, `viz`, `PedNStreamError`, `InvalidConfigError`, `RequiredConfigError`, `__version__` |
| `pednstream.viz` | `RunData`, `NetworkLayout`, `LiveViewer`, `plot_network`, `plot_od_paths`, `plot_link_series`, `plot_totals`, `animate_network`, `save_web_map`, `NetworkArtist`, `METRICS`, `DIRECTION_MODES` |
| `pednstream.ltm` | Building blocks: `Network`, `NetworkConfig`, `RouteChoice`, `Node`, `NodeConfig`, `Link`, `LinkConfig`, `Separator`, `PathFinder`, `PathFinderParams`, `ODManager`, `DemandGenerator`, `Simulation`, `solve_node_flows` |

`import pednstream` stays light: `viz`, `OutputHandler` (pandas) and the plotting
functions (matplotlib) are imported on first use (`__getattr__`, PEP 562). Old names keep
working for one release with a `DeprecationWarning`: `pednstream.ltm.NodeFlowSolver`, the
`type=` argument of `Node.assign_flows`/`solver.solve`, and `pednstream.utils.functions`.
`ps.NetworkVisualizer` was removed and raises an error that points to `pednstream.viz`.

## Code organization

```
src/pednstream/
├── __init__.py              public API, lazy imports
├── __version__.py           version (read by the build)
├── exceptions.py            PedNStreamError and the configuration errors
├── log.py                   configure_logging, set_log_level
├── ltm/                     the model
│   ├── simulation.py        Simulation: set-up of a run and the time loop
│   ├── network.py           Network, NetworkConfig, RouteChoice: topology, network loading
│   ├── node.py              Node, NodeConfig, node_type: virtual links, flow assignment
│   ├── solver.py            node model: flows across a node ("onetoone", "classic", "optimal")
│   ├── link.py              LinkConfig and the link classes: state, gates, speeds
│   ├── link_flow.py         sending and receiving flows of a link
│   ├── fundamental_diagram.py  speed as a function of density
│   ├── path_finder.py       PathFinder, PathFinderParams: paths, detours, turning fractions
│   └── od_manager.py        DemandGenerator (demand patterns), ODManager (OD weights)
├── utils/
│   ├── config.py            YAML loading, validation, building the config dataclasses
│   ├── output_handler.py    OutputHandler: results as JSON and CSV files
│   └── functions.py         deprecated: re-exports ltm/fundamental_diagram.py
└── viz/                     optional visualization
    ├── data.py              RunData, NetworkLayout: results as arrays, .npz save/load
    ├── render.py            drawing a network on a matplotlib axes (NetworkArtist)
    ├── plots.py             plot_network, plot_od_paths, plot_link_series, plot_totals, animate_network
    ├── live.py              LiveViewer: sends frames to the viewer process (shared memory)
    ├── _viewer.py           the viewer process (python -m pednstream.viz._viewer)
    └── web_map.py           save_web_map: interactive map (folium)
```

Imports between the parts, which keep the layers independent:

```
utils/config ──► ltm/network, ltm/node, ltm/link, ltm/path_finder (dataclasses), ltm/od_manager
ltm/simulation ──► ltm/network, ltm/od_manager, ltm/path_finder, log
ltm/network ──► ltm/node, ltm/link
ltm/node ──► ltm/solver, ltm/link
ltm/path_finder ──► ltm/node, ltm/link
ltm/link ──► ltm/link_flow, ltm/fundamental_diagram
utils/output_handler ──► ltm/link
viz/* ──► viz/data ──► utils/output_handler (JSON export, imported on use)
```

`viz/data` reads a `Simulation` passed to it, but does not import the model.

`ltm/solver.py`, `ltm/link_flow.py`, `ltm/fundamental_diagram.py` and `ltm/od_manager.py`
import nothing from PedNStream. Nothing in `ltm/` imports `viz/` or `utils/`.

Outside the package:

| Folder | Contents |
|---|---|
| `tests/` | pytest suite. `tests/ltm/`, `tests/utils/`, `tests/viz/` mirror the package; `tests/test_config.py` and `tests/test_public_api.py` cover loading and the public API; the characterization tests compare full runs with golden files in `tests/data/golden/`. |
| `examples/` | Example scripts. `delft_simulation.py`, `build_network_in_code.py` and `load_configuration.py` use the current API; the others still use older APIs. |
| `data/` | Scenario folders (`sim_params.yaml` and data files). |
| `scripts/` | Developer tools: dashboards and the golden-data generators. Not part of the package. |
| `docs/` | This documentation (Sphinx, MyST Markdown). |

## Common changes

- **A new link parameter**: add it to `LinkConfig` (`ltm/link.py`) with a default, and its
  name to `_OPTIONAL_LINK_PARAMETER_NAMES` in `utils/config.py`; the YAML key, its
  validation and its default then follow from those two places. Document it in the README.
- **A new built-in demand pattern**: a function `f(simulation_steps, config, rng)` in
  `ltm/od_manager.py`, registered in `BUILT_IN_PATTERNS`. Draw only from `rng`.
- **A new metric in the results**: add the time series to the link (`allocate_state` and
  the update methods), then its name to `LINK_METRICS` in `viz/data.py`, and its label,
  unit and color range to `METRICS` in `viz/render.py` to plot it.
- **A change to the model**: run the characterization tests. If results change on purpose,
  regenerate the golden files with the scripts in `scripts/` and say so in the pull request.
