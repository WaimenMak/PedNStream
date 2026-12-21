![Coverage Badge](badges/coverage.svg)
[![TUDelft DCC](https://img.shields.io/badge/tu_delft-DCC-black?style=flat&label=TU%20Delft&labelColor=%23000000%20&color=%2300A6D6)](https://dcc.tudelft.nl)
# PedNStream: Pedestrian Network Flow Simulator

PedNStream is a light-weight/Python-native pedestrian traffic simulation tool based on the Link Transmission Model (LTM). It enables modeling and simulation of pedestrian movements through complex networks, providing insights into crowd dynamics and flow behaviors.

## Key Features

- **Network-based Simulation**: Model pedestrian movement through interconnected pathways and decision points
- **Flexible Network Configuration**: Support for various network topologies from simple corridors to complex urban layouts
<!-- - **Dynamic Flow Modeling**: Incorporates traffic dynamics including densities, speeds, and queue formation -->
- **Customizable Parameters**: Configure link properties, flow speeds, and capacity constraints
- **Visualization Tools**: Analyze simulation outputs through interactive visualizations and animations

## Modular Design

### Network Module (`src/pednstream/ltm/network.py`)
Holds the network of links and nodes and loads it one time step at a time:
- Flow assignment based on the links' sending and receiving flows
- Integration of links and nodes

### Link Module (`src/pednstream/ltm/link.py`)
Models physical pathways with properties like:
- Length and width
- Free-flow speed
- Critical and jam densities
- Bi-directional flow support

### Node Module (`src/pednstream/ltm/node.py`)
Handles intersection points and decision making:
- Flow distribution between connected links
- Turning fraction calculation

### Path Finding (`src/pednstream/ltm/path_finder.py`)
Manages route choice and navigation:
- K shortest paths between origins and destinations
- Route choice based on a utility function

## Quick Start

### Basic Network Simulation

A scenario is a folder with a `sim_params.yaml` (see below) and, optionally,
`adj_matrix.npy`, `edge_distances.pkl` (link lengths) and `node_positions.json` (for plots).
Everything you need comes from a single import:

```python
import pednstream as ps

# Load the scenario and build the simulation (network, demand, OD flows and routes)
simulation = ps.Simulation.from_configs(ps.load_config("data/delft/sim_params.yaml"))

# Run every time step (or simulation.step() for one step at a time)
simulation.run()

# Save the results and plot them
data = ps.viz.RunData.from_simulation(simulation)
data.save("outputs/delft/run.npz")
ps.viz.plot_network(data, metric="density", save="outputs/delft/density.png")
```

A complete, commented walk-through is in [`examples/delft_simulation.py`](examples/delft_simulation.py).

### Configuration Example

```yaml
# sim_params.yaml
network:
  adjacency_matrix: [
    [0, 1, 1, 0, 0, 0],  # node 0
    [1, 0, 0, 1, 0, 0],  # node 1
    [1, 0, 0, 1, 1, 0],  # node 2
    [0, 1, 1, 0, 0, 1],  # node 3
    [0, 0, 1, 0, 0, 1],  # node 4
    [0, 0, 0, 1, 1, 0]   # node 5
  ]
  origin_nodes: [1]
  destination_nodes: [5]
simulation:
  unit_time: 10
  simulation_steps: 500
default_link:
  length: 50
  width: 1
  free_flow_speed: 1.5
  k_critical: 2
  k_jam: 6
demand:
  origin_1:
    peak_lambda: 15
    base_lambda: 5
```

An unknown key in `simulation`, `default_link`, a `links` entry or a `demand.origin_<id>`
section that uses a built-in pattern is an error (`InvalidConfigError`) when the
configuration is loaded, so a typo such as `k_jamm` is not silently ignored.

### Route Choice Parameters

Route choice is set in the optional `path_finder` section under `simulation`. Every key is
optional; a key that is not in the table below is an error when the configuration is loaded.

```yaml
simulation:
  path_finder:
    k_paths: 5
    temp: 10
    alpha: 1
    beta: 0.5
    omega: 0.8
```

At every step, pedestrians at an intersection choose their next link with a logit model.
Each possible turn gets a utility

```
utility = alpha * distance_share + beta * congestion - omega * capacity_share + noise
```

where `distance_share` is the turn's remaining distance to the destination as a share of the
sum over all turns of the choice, `capacity_share` is the same for the capacity of the next
link, and `congestion` is the next link's density scaled from 0 (critical density or less) to
1 (jam density). The probability of a turn is proportional to `exp(-temp * utility)`: short,
uncongested, high-capacity turns are preferred.

| Key | Default | Meaning |
|---|---|---|
| `k_paths` | `3` | Number of shortest paths (by length) generated per OD pair. |
| `temp` | `0.1` | Scale of the utilities. Despite the name, the **higher** it is, the sharper the choice (closer to always taking the best turn); near 0 every turn is about equally likely. |
| `alpha` | `1.0` | Weight of the remaining distance. |
| `beta` | `0.05` | Weight of the congestion of the next link. |
| `omega` | `0.05` | Weight of the capacity of the next link. |
| `std_dev` | `0` | Standard deviation of the normal noise added to each utility, drawn every step (0: no noise). It uses NumPy's global generator, seeded by `simulation.seed`. |
| `controller_k_paths` | `100` | Maximum number of detour paths added at each controller node (see below). |
| `detour_exploration_mode` | `"penalize"` | How detours avoid the existing paths of an OD pair: `"penalize"` makes their links longer for the search, `"remove"` leaves them out of it (forces completely different routes). |
| `detour_penalty_factor` | `2` | Largest length multiplier for penalized links (mode `"penalize"`): links next to the destination keep multiplier 1, the farthest ones get this factor, so detours branch off early. |
| `max_detour_paths` | `3` | Shortest paths tried from each neighbor of a controller node, in case the first ones loop back. |

The last four keys only matter with controller nodes, set in a top-level `controllers`
section (`nodes: [4, 7]`, and/or `links: ["1_2"]`, whose both end nodes become controllers).
At a controller node, the paths through it are extended with detours: from the node, through
each neighbor that is not on the path, to the destination.

### Logging

PedNStream prints nothing by itself. Every module logs under the `pednstream` logger, and
one call turns the messages on:

```python
ps.configure_logging("INFO")                                   # to the console
ps.configure_logging("DEBUG", file="outputs/run.log", console=False)   # to a file only
```

Or set the level per scenario in the YAML file:

```yaml
simulation:
  log_level: INFO
```

| Level | What you see |
|---|---|
| `WARNING` | Problems the run works around: no path between an OD pair, a live viewer that does not respond. |
| `INFO` | A few lines per run: demand per origin, routes found, run time, saved animations. |
| `DEBUG` | Also per-step events, such as a negative receiving flow set to 0 or turning fractions normalised. |

Levels apply to the whole Python process: for simulations built one after another, the
level of the last one applies. A message whose level is switched off costs well under a
microsecond. On the Delft scenario, `DEBUG` adds about 500 lines and no measurable run time.
Each message written costs a few microseconds, so code that logs at every step can slow
long runs.

#### How it works

PedNStream uses Python's standard `logging` module. Nothing is specific to PedNStream except
the small helper module `src/pednstream/log.py`.

```
pednstream                       <- level and handlers are set here (configure_logging, log_level)
├── pednstream.ltm.simulation    set-up summary, run start and end
├── pednstream.ltm.od_manager    demand defaults, OD flows
├── pednstream.ltm.path_finder   routes, missing paths
├── pednstream.ltm.link_flow     per-step link events
├── pednstream.ltm.node          per-step node events
├── pednstream.viz.live          live viewer
└── pednstream.viz.plots         saved animations
```

1. **One logger per module.** Each module creates its logger once, when it is imported:
   `logger = logging.getLogger(__name__)`. Because module names start with `pednstream.`,
   every logger is a child of the `pednstream` logger. A message goes up the tree to
   `pednstream`, so the level and output set there apply to the whole library. No logger is
   passed between objects. Each record carries its module's name, so you can see where a
   message comes from.
2. **Silent by default.** `import pednstream` attaches only a `logging.NullHandler` to the
   `pednstream` logger and sets no level, as the Python documentation recommends for
   libraries. Messages are dropped until you set up output: with `ps.configure_logging`, or
   with your own `logging` setup, because messages also reach the root logger.
3. **`configure_logging(level, file=None, console=True, fmt=...)`** sets the level of the
   `pednstream` logger, then attaches a console handler (stderr) and, if `file` is given, a
   file handler. It marks the handlers it adds, so calling it again replaces them instead of
   adding duplicates. While its handlers are attached it stops messages from also going to
   the root logger, so a line is never printed twice.
4. **`simulation.log_level` in the YAML** is checked when the configuration is loaded (an
   unknown name raises `InvalidConfigError`). It is applied as the first thing when the
   `Simulation` is built, so it already covers the set-up messages (demand, routes). It only
   sets the level; it adds no output, so combine it with `configure_logging` or your own
   handlers.
5. **Fine-grained control** works as in any Python program. For example, to see only the
   route messages at DEBUG:

   ```python
   import logging
   ps.configure_logging("INFO")
   logging.getLogger("pednstream.ltm.path_finder").setLevel(logging.DEBUG)
   ```

**When adding log messages to PedNStream:**

- Get the module's logger with `logging.getLogger(__name__)`. Never create handlers, and
  never call `print`.
- Choose the level from the table above: `WARNING` when the run works around a problem,
  `INFO` for at most a few lines per run, `DEBUG` for anything that can happen every step.
- In code that runs every step (`link_flow.py`, `link.py`, `node.py`, the turning fractions
  in `path_finder.py`), pass the values as arguments, never in an f-string:
  `logger.debug("Negative receiving flow %s on link %s", flow, link.link_id)`. The text is
  then only built when the message is actually written. If preparing the values costs
  something itself, check first:
  `if logger.isEnabledFor(logging.DEBUG): ...`.

## Example Scenarios

The `examples/` directory contains various simulation scenarios:
- `long_corridor.py`: Simple bi-directional flow in a corridor
- `nine_node.py`: Grid network with multiple OD pairs
- `delft_exp.py`: Real-world network simulation (Delft, Netherlands)
- `melbourne.py`: Large-scale urban network simulation

## Visualization

Visualisation lives in `pednstream.viz` and is optional: a simulation never needs it, so runs
work on headless systems. Results are copied into `RunData` (one array per metric, shaped
time steps × links), saved as a compact `.npz`, and drawn from there, now or later:

```python
data = ps.viz.RunData.from_simulation(simulation)    # or ps.viz.RunData.load("outputs/delft")
data.save("outputs/delft/run.npz")                   # json_export=True also writes the JSON files

ps.viz.plot_network(data, time_step=400, metric="density", direction="max", show=True)
ps.viz.plot_od_paths(data, save="outputs/delft/od_paths.png")
ps.viz.plot_link_series(data, links=[(162, 189)], metrics=("density", "speed"))
ps.viz.plot_totals(data, save="outputs/delft/pedestrians.png")

# every=5 draws every 5th step; fps=12 plays 12 frames per second. Save as .gif, .html or .mp4.
ps.viz.animate_network(data, metric="density", every=5, fps=12, save="outputs/delft/density.gif")
```

Nothing is shown unless `show=True`, and `save=` picks the file type from the extension.
Colours (`cmap`, `vmin`, `vmax`, or `"auto"`), the nodes shown, labels, gate widths
(`show_gates`) and how the two directions of a street are combined (`direction`: forward,
reverse, max, mean, sum) can be set on every map.

To watch a run live, a separate process draws the latest state while the simulation runs
without waiting for it:

```python
with ps.viz.LiveViewer(metric="density", every=5, max_fps=10) as viewer:
    simulation.add_observer(viewer)
    simulation.run()
```

An interactive web map needs folium: `pip install "pednstream[map]"`, then
`ps.viz.save_web_map(data, "map.html")`. The old `NetworkVisualizer` was removed in 0.1.0: use
`pednstream.viz` instead.

![Network Animation Example](./docs/_static/network_animation.gif)
## Demo on Delft Center
[Delft Center Simulation](./docs/_static/delft.mp4)

## Project Structure

```
project_root/
├── src/pednstream/            # The library: `import pednstream as ps`
│   ├── __init__.py            # Public API (Simulation, load_config, viz, ...)
│   ├── __version__.py         # Package version
│   ├── exceptions.py          # PedNStreamError and the configuration errors
│   ├── log.py                 # Logging switch (configure_logging)
│   ├── ltm/                   # The Link Transmission Model
│   │   ├── simulation.py      # Simulation: builds the network and runs the time steps
│   │   ├── network.py         # Network of nodes and links, network loading
│   │   ├── link.py            # Links (and separators): state and dynamics
│   │   ├── link_flow.py       # Sending and receiving flows of a link
│   │   ├── node.py            # Nodes: types, virtual links, flow assignment
│   │   ├── solver.py          # Node model: flows across a node in one step
│   │   ├── fundamental_diagram.py  # Speed-density relations and travel times
│   │   ├── path_finder.py     # Route choice and turning fractions
│   │   └── od_manager.py      # OD flows and demand patterns
│   ├── utils/
│   │   ├── config.py          # Load and validate YAML scenario configurations
│   │   ├── output_handler.py  # Save results to JSON/CSV files
│   │   └── functions.py       # Deprecated: moved to ltm/fundamental_diagram.py
│   └── viz/                   # Optional plots, animations, live view and web map
├── examples/                  # Example scripts
├── scripts/                   # Developer tools (dashboards, golden-data generators)
├── tests/                     # Test suite (pytest) and its data
├── data/                      # Scenario configurations and networks
└── docs/                      # Documentation sources
```

## Contributing

Contributions are welcome! Please check the issues page for current development priorities.

## License

PedNStream is released under the MIT License. See the [LICENSE](./LICENSE) file for details.

### Author Contributions
| [Role](https://credit.niso.org/contributor-roles-defined/) | Author                                                                                                |
| ---------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Conceptualization                                          | Mai, W. |
| Investigation                                              | Mai, W.          |
| Software                                                   | Mai, W. Garcia Alvarez, |


## Acknowlegdements

> - The design and development of *SedTRAILS Software* was supported by the [Digital Competence Centre](https://dcc.tudelft.nl/), Delft University of Technology.