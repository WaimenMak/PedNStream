![Coverage Badge](badges/coverage.svg)
[![TUDelft DCC](https://img.shields.io/badge/tu_delft-DCC-black?style=flat&label=TU%20Delft&labelColor=%23000000%20&color=%2300A6D6)](https://dcc.tudelft.nl)
# PedNStream: Pedestrian Network Flow Simulator

PedNStream is a light-weight/Python-native pedestrian traffic simulation tool based on the Link Transmission Model (LTM). It enables modeling and simulation of pedestrian movements through complex networks, providing insights into crowd dynamics and flow behaviors.

## Key Features

- **Network-based Simulation**: Model pedestrian movement in both directions of every street, through corridors and intersections, with the Link Transmission Model
- **Flexible Network Configuration**: One YAML file describes the network, link properties, demand and route choice, from simple corridors to complex urban layouts; it is checked when loaded, so typos are reported instead of ignored
- **Route Choice**: Several shortest paths per origin-destination pair, and a choice at every intersection that weighs distance, congestion and capacity
- **Control**: Gate widths at controller nodes and the lane split of separator links can be changed between time steps
- **Visualization Tools**: Analyze results through maps, time series, animations, a live view and an interactive web map; all optional, so simulations also run on headless systems

## Installation

PedNStream needs Python 3.11 or newer.

Once PedNStream is released on PyPI:

```bash
pip install pednstream
```

Until then, or for the latest version, install it from source:

```bash
git clone https://github.com/WaimenMak/PedNStream.git
cd PedNStream
pip install -e .
```

Optional extras: `[map]` for the interactive web map (folium), and `[dev]` for the tests,
linting and documentation tools, e.g. `pip install -e ".[map]"`.

## Quick Start

A scenario is a folder with a `sim_params.yaml` file and, optionally, data files next to it
(see [Configuration](#configuration)). Everything you need comes from a single import, and
the workflow is always the same:

```python
import pednstream as ps

# 1. Load the scenario: the YAML file is checked, and the data files next to it are read
configs = ps.load_config("data/delft/sim_params.yaml")

# 2. Build the simulation: network, demand of every origin, OD flows and routes
simulation = ps.Simulation.from_configs(configs)

# 3. Run every time step
simulation.run()

# 4. The results as arrays: save them, plot them, animate them
data = ps.viz.RunData.from_simulation(simulation)
data.save("outputs/delft/run.npz")
ps.viz.plot_network(data, metric="density", save="outputs/delft/density.png")
```

Steps 1 to 3 never need the visualization, so the simulation also runs on headless systems.
A complete, commented walk-through is in
[`examples/delft_simulation.py`](examples/delft_simulation.py); run
`python examples/delft_simulation.py --live` to also watch the density while it runs.

### Changing parameters

`load_config` returns `{"network": NetworkConfig, "simulation": SimulationConfig}`. Their
values can be changed before the simulation is built:

```python
import dataclasses

configs["simulation"].simulation_steps = 200
configs["simulation"].seed = 7
configs["simulation"].assign_flows_type = "optimal"   # node model solved as a linear program
# Route choice is a PathFinderParams: copy it with new values
configs["simulation"].path_finder = dataclasses.replace(
    configs["simulation"].path_finder, k_paths=3, temp=5)
```

### Running step by step

`run()` simulates all steps, `run(until=t)` stops after step `t`, and `step()` advances one
step, so you can inspect or change the network in between, for example to control it:

```python
simulation.run(until=100)
while simulation.time_step < simulation.simulation_steps:
    simulation.step()
    link = simulation.network.links[(162, 189)]   # links are keyed by (start node, end node)
    if link.density[simulation.time_step] > 3:
        link.front_gate_width = 0.5   # let fewer pedestrians leave the link
```

Every link has two gates: the front gate limits the flow leaving it, the back gate the flow
entering it (`front_gate_width` and `back_gate_width`, by default the link's width). On a
separator link (see `controllers` below), `separator_width` splits the corridor between
the two directions: setting it on one link gives the reverse link the rest of the width.

`simulation.add_observer(f)` calls `f(simulation, time_step)` after every step; observers
read the state but must not change it (the live viewer is one).

## Configuration

### Scenario folder

| File | Content |
|---|---|
| `sim_params.yaml` | The configuration, see below. |
| `adj_matrix.npy` | Adjacency matrix of the network (N×N, 1 where a link goes from node i to node j). Or give it as `network.adjacency_matrix` in the YAML file; one of the two is needed. |
| `edge_distances.pkl` | Optional: link lengths `{(i, j): length}` in meters, for both directions; they replace the default length (a `length` set under `links` wins). |
| `node_positions.json` | Optional: node positions `{"node_id": [x, y]}`, used for plots. |
| *(any name)*`.csv` | Optional: OD flows, named by `od_flows_csv` (see below). |

Every street is two links, one per direction, so the adjacency matrix is symmetric.

### Example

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

### Sections

**`network`** (required): `origin_nodes` (required), where pedestrians enter;
`destination_nodes`, where they leave; and optionally `adjacency_matrix`. Without
destination nodes there is no route choice, and pedestrians split equally over the
outgoing links of every node.

**`simulation`** (required):

| Key | Default | Meaning |
|---|---|---|
| `simulation_steps` | required | Number of time steps. |
| `unit_time` | required | Length of a time step, in seconds. |
| `seed` | none | Makes the run reproducible; without it every run differs. |
| `assign_flows_type` | `"classic"` | Node model: `"classic"`, or `"optimal"` (solved as a linear program). |
| `log_level` | none | Log level of PedNStream for this run, see [Logging](#logging). |
| `path_finder` | defaults | Route choice, see [Route Choice Parameters](#route-choice-parameters). |

**`default_link`** (required) sets the parameters of every link, and **`links`** overrides
them per street: `links: {"1_2": {width: 1.5}}` changes both links between nodes 1 and 2.

| Key | Default | Meaning |
|---|---|---|
| `length` | required | Length in meters. |
| `width` | required | Width in meters. |
| `free_flow_speed` | required | Walking speed at low density, in m/s. |
| `k_critical` | required | Density (pedestrians/m²) up to which pedestrians walk at free-flow speed. |
| `k_jam` | required | Density at which pedestrians stop; must be larger than `k_critical`. |
| `fd_type` | `"yperman"` | Shape of the speed-density relation: `"yperman"`, `"greenshields"` or `"smulders"`. |
| `bi_factor` | `1` | Weight of the opposite direction's density in the speed of a direction. |
| `gamma` | `0.002` | How much a group of pedestrians spreads out along the link. |
| `speed_noise_std` | `0` | Standard deviation of random noise added to the speed (0: none). |
| `activity_probability` | `0` | Chance that a pedestrian stops on the link for an activity in a step. |
| `front_gate_width` | `width` | Width of the gate at the end of the link (limits the flow leaving it). |
| `back_gate_width` | `width` | Width of the gate at the start of the link (limits the flow entering it). |

**`demand`**: one `origin_<id>` section per origin node (origins without one use the
defaults). The demand is the expected number of pedestrians entering per step; the actual
number is drawn from a Poisson distribution.

| Key | Default | Meaning |
|---|---|---|
| `pattern` | `"gaussian_peaks"` | Shape of the demand over the run, see below. |
| `base_lambda` | `5` | Demand outside the peaks. |
| `peak_lambda` | `10` | Height of the peaks above `base_lambda`. |
| `peak_position` | `0.5` | `single_peak` only: position of the peak, from 0 (start) to 1 (end of the run). |

| Pattern | Demand |
|---|---|
| `gaussian_peaks` | Two peaks, at 1/4 and 3/4 of the run. |
| `single_peak` | One peak at `peak_position`, 1/10 of the run wide. |
| `multi_peaks` | 1 to 6 peaks of random height, between 15% and 85% of the run. |
| `sudden_demand` | `gaussian_peaks` plus a burst of 20 to 49 extra pedestrians per step, for 10 to 19 steps at a random time. |
| `constant` | Exactly `base_lambda` every step. |

Custom patterns are functions `f(origin_id, params)` that return one value per step
(`simulation_steps + 1` values). Pass them to the simulation and select them by function
name; their `demand` section may contain any key:

```python
def evening_rush(origin_id, params):
    steps = params["simulation_steps"] + 1
    return np.linspace(0, 20, steps)   # demand rising from 0 to 20 pedestrians per step

simulation = ps.Simulation.from_configs(configs, demand_patterns=[evening_rush])
```

```yaml
demand:
  origin_1:
    pattern: evening_rush
```

**`od_flows`** or **`od_flows_csv`** (optional, one of the two, needs `destination_nodes`):
how pedestrians are distributed over origin-destination pairs. Values are relative weights:
a number, or a list with one value per step (`simulation_steps + 1` values). When given,
only the listed pairs get routes; without them every pair has the same weight.

```yaml
network:
  origin_nodes: [1]
  destination_nodes: [4, 5]
od_flows:
  "1_5": 10    # origin 1 to destination 5
  "1_4": 5     # half as many from origin 1 to destination 4
```

`od_flows_csv: od.csv` reads the same from a CSV file next to the YAML file, with the
columns `origin`, `destination` and `weight`.

**`controllers`** (optional): `nodes: [4, 7]` marks controller nodes, whose gate widths a
control algorithm changes between steps (`simulation.controller_gaters` lists them);
`links: ["1_2"]` makes the links between nodes 1 and 2 separators. At both kinds, route
choice adds detours (see below).

Keys such as `"1_5"` must be quoted: unquoted, YAML reads `1_5` as the number 15. An
unknown key in `simulation`, `default_link`, a `links` entry or a `demand.origin_<id>`
section that uses a built-in pattern is an error too (`InvalidConfigError`), so a typo such
as `k_jamm` is not silently ignored. All configuration errors derive from
`ps.PedNStreamError`.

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

The last four keys only matter with controllers (the top-level `controllers` section; both
end nodes of a separator link count as controller nodes here). At a controller node, the
paths through it are extended with detours: from the node, through each neighbor that is not
on the path, to the destination.

## Results

`RunData` holds the results as arrays, one per metric, shaped time steps × links (density,
speed, link_flow, num_pedestrians, inflow, outflow, travel_time, gate widths, ...), plus
the network layout and the OD paths:

```python
data = ps.viz.RunData.from_simulation(simulation)
data.save("outputs/delft/run.npz")       # compact; json_export=True also writes JSON files
data = ps.viz.RunData.load("outputs/delft")   # later, without simulating again
density = data.link_series("density", (162, 189))   # one link over time
```

For readable files instead, `ps.OutputHandler` writes `link_data.json`, `node_data.json`,
`network_params.json` and `time_series.csv`. It writes one link at a time through a memory
buffer (`buffer_size` bytes, default 1 MiB), so large networks need little extra memory,
and `RunData.load` reads that folder too:

```python
output = ps.OutputHandler(base_dir="outputs", simulation_dir="delft_files")
output.save_network_state(simulation)   # the three JSON files
output.save_time_series(simulation)     # time_series.csv
```

## Visualization

Visualization lives in `pednstream.viz` and is optional: a simulation never needs it, so
runs work on headless systems. Plots are drawn from `RunData`, now or later:

```python
ps.viz.plot_network(data, time_step=400, metric="density", direction="max", show=True)
ps.viz.plot_od_paths(data, save="outputs/delft/od_paths.png")
ps.viz.plot_link_series(data, links=[(162, 189)], metrics=("density", "speed"))
ps.viz.plot_totals(data, save="outputs/delft/pedestrians.png")

# every=5 draws every 5th step; fps=12 plays 12 frames per second. Save as .gif, .html or .mp4.
ps.viz.animate_network(data, metric="density", every=5, fps=12, save="outputs/delft/density.gif")
```

Nothing is shown unless `show=True`, and `save=` picks the file type from the extension.
Colors (`cmap`, `vmin`, `vmax`, or `"auto"`), the nodes shown, labels, gate widths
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

## Building a Network in Code

The building blocks are in `pednstream.ltm`: `NetworkConfig`, `LinkConfig` and `NodeConfig`
describe a network without a YAML file, and `Network`, `Link`, `Node`, `PathFinder`,
`Simulation` and the node model (`solve_node_flows`) are available for custom workflows.
[`examples/build_network_in_code.py`](examples/build_network_in_code.py) builds a corridor
this way, and [`examples/load_configuration.py`](examples/load_configuration.py) shows what
`load_config` returns.

## Logging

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
| `DEBUG` | Also per-step events, such as a negative receiving flow set to 0 or turning fractions normalized. |

Levels apply to the whole Python process: for simulations built one after another, the
level of the last one applies. A message whose level is switched off costs well under a
microsecond. On the Delft scenario, `DEBUG` adds about 500 lines and no measurable run time.
Each message written costs a few microseconds, so code that logs at every step can slow
long runs.

PedNStream uses Python's standard `logging` module, so finer control works as in any Python
program, for example to see only the route messages at DEBUG:

```python
import logging
ps.configure_logging("INFO")
logging.getLogger("pednstream.ltm.path_finder").setLevel(logging.DEBUG)
```

How logging works inside PedNStream, and how to add log messages, is described in
[CONTRIBUTING.md](CONTRIBUTING.md#logging).

## Example Scenarios

The `examples/` directory contains:
- `delft_simulation.py`: A complete run on the street network of Delft (Netherlands): load, simulate, save, plot, animate, and optionally watch it live
- `build_network_in_code.py`: A corridor built in code, without a YAML file
- `load_configuration.py`: What `load_config` returns

The other scripts in `examples/` use older APIs and are being updated.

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

| [Role](https://credit.niso.org/contributor-roles-defined/) | Author                |                                                                                |
| --------------------------------- | ---------------------------------------------- |
| Conceptualization                                          | Mai, W. |
| Investigation                                              | Mai, W.          |
| Software                                                   | Mai, W., Garcia Alvarez |

## Acknowledgements

> - The design and development of *PedNStream* was supported by the [Digital Competence Centre](https://dcc.tudelft.nl/), Delft University of Technology.
