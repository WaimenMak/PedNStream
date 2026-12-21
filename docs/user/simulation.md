# Simulations

A simulation needs a **scenario**: a folder with a `sim_params.yaml` file that describes the
network, the link properties, the demand and the route choice, plus optional data files
(adjacency matrix, link lengths, node positions). The keys of `sim_params.yaml` are
described in the
[README](https://github.com/WaimenMak/PedNStream/blob/main/README.md#configuration).
Everything you need comes from a single import, `import pednstream as ps`.

## Running a simulation

This script runs the Delft scenario shipped in `data/delft/` and saves its results. Run it
from the root of the repository:

```python
import pednstream as ps

ps.configure_logging("INFO")   # optional: show a few lines about the run

# 1. Load the scenario. The YAML file is checked, and the data files in the same folder
#    (adjacency matrix, link lengths, node positions) are read.
configs = ps.load_config("data/delft/sim_params.yaml")

# 2. Build the simulation: the network, the demand of every origin, the OD flows and the
#    routes between origins and destinations.
simulation = ps.Simulation.from_configs(configs)
network = simulation.network
print(f"{len(network.nodes)} nodes, {len(network.links)} links, "
      f"{simulation.simulation_steps} steps of {simulation.unit_time} s")

# 3. Run every time step.
simulation.run()

# 4. Collect the results as arrays and save them.
data = ps.viz.RunData.from_simulation(simulation)
print(f"{data.entered[-1].sum():.0f} pedestrians entered, "
      f"{data.arrived[-1].sum():.0f} arrived, "
      f"{data.total_on_network()[-1]:.0f} still walking")
data.save("outputs/delft/run.npz")
```

1. `ps.load_config` returns a dictionary with two configuration objects:
   `configs["network"]` (the topology and link properties) and `configs["simulation"]` (the
   parameters of the run). A mistake in the YAML file, such as a missing field or a
   misspelled key, raises an error that names the problem (`ps.InvalidConfigError` or
   `ps.RequiredConfigError`).
2. `ps.Simulation.from_configs` builds everything the run needs. With a `seed` in the
   configuration, every run gives exactly the same results.
3. `simulation.run()` simulates all `simulation_steps` time steps. Nothing is saved or drawn
   during the run.
4. `ps.viz.RunData` holds the results as NumPy arrays (see *Results* below). Saving and
   plotting are optional: steps 1 to 3 never need them, so simulations also run on servers
   without a display.

A longer, commented version of this script, which also draws figures and an animation, is
`examples/delft_simulation.py`.

## Examples

### Changing parameters before the run

The configuration objects can be changed after loading and before building the simulation,
for example to compare scenarios without editing the YAML file:

```python
import dataclasses

configs = ps.load_config("data/delft/sim_params.yaml")
configs["simulation"].simulation_steps = 200
configs["simulation"].seed = 7
configs["simulation"].assign_flows_type = "optimal"   # node model solved as a linear program

# Route choice parameters (simulation.path_finder) are read-only: copy them with new values
configs["simulation"].path_finder = dataclasses.replace(
    configs["simulation"].path_finder, k_paths=3, temp=5)

simulation = ps.Simulation.from_configs(configs)
```

Build a new `Simulation` for every run: a simulation runs once.

### Running step by step

`run(until=t)` stops after time step `t`, and `step()` simulates one step. In between, you
can read the state of the network, or change it, for example to control the crowd:

```python
simulation = ps.Simulation.from_configs(ps.load_config("data/delft/sim_params.yaml"))
simulation.run(until=100)            # steps 1 to 100

link = simulation.network.links[(162, 189)]   # the link from node 162 to node 189
while simulation.time_step < simulation.simulation_steps:
    t = simulation.step()            # simulates the next step and returns its number
    if link.density[t] > 3:          # pedestrians per square meter
        link.front_gate_width = 0.5  # let fewer pedestrians leave the link
    else:
        link.front_gate_width = link.width
```

Every link has two gates, at its end (`front_gate_width`, limits the flow leaving it) and
at its start (`back_gate_width`, limits the flow entering it); by default both are as wide
as the link. Controller nodes, listed in `simulation.controller_gaters`, are the nodes where
a control algorithm is meant to change gate widths. On a separator link,
`separator_width` splits the corridor between the two directions, and the opposite link
gets the rest of the width. Both are set in the `controllers` section of the configuration.

### Watching the run live

A viewer window can show the density while the simulation runs. It is drawn by a separate
process, so the simulation does not wait for it:

```python
with ps.viz.LiveViewer(metric="density", every=5, max_fps=10) as viewer:
    simulation.add_observer(viewer)
    simulation.run()
```

`simulation.add_observer(f)` works for your own functions too: `f(simulation, time_step)` is
called after every step. Observers may read the state but must not change it.

### Custom demand patterns

The demand of an origin follows one of the built-in patterns (`gaussian_peaks`,
`single_peak`, `multi_peaks`, `sudden_demand`, `constant`), chosen in the `demand` section.
A pattern can also be your own function, which returns the expected number of pedestrians
entering at every step (`simulation_steps + 1` values):

```python
import numpy as np

def evening_rush(origin_id, params):
    steps = params["simulation_steps"] + 1
    return np.linspace(0, 20, steps)   # rising from 0 to 20 pedestrians per step

simulation = ps.Simulation.from_configs(configs, demand_patterns=[evening_rush])
```

and in `sim_params.yaml`, for every origin that should use it:

```yaml
demand:
  origin_0:
    pattern: evening_rush
```

`params` holds the parameters of the run, including the whole `demand` section, so the
function can read its own settings from there.

### More example scripts

The `examples/` folder contains:

- `delft_simulation.py`: the complete workflow on Delft: load, simulate, save, plot, animate,
  and with `--live` watch the run.
- `build_network_in_code.py`: a network built in Python, without a YAML file.
- `load_configuration.py`: what `load_config` returns.

## Results

### What is recorded

During a run, every link records its state at every time step. `RunData` collects those
records into one array per metric, shaped (time steps + 1, links): row 0 is the initial
state, row `t` the state after step `t`.

| Metric | Unit | Meaning |
|---|---|---|
| `density` | ped/m² | Pedestrians per square meter on the link. |
| `speed` | m/s | Walking speed on the link. |
| `link_flow` | ped/m/s | Flow: density times speed. |
| `num_pedestrians` | ped | Pedestrians on the link. |
| `inflow`, `outflow` | ped/step | Pedestrians entering / leaving the link in the step. |
| `cumulative_inflow`, `cumulative_outflow` | ped | Pedestrians that have entered / left the link since the start. |
| `travel_time` | s | Time to walk the link at the current speed. |
| `front_gate_width`, `back_gate_width` | m | Width of the gates at the end and the start of the link. |
| `separator_width` | m | Width of a separator link's lane (empty, NaN, on other links). |

`RunData` also holds `entered` and `arrived`: the cumulative number of pedestrians that
entered at each origin and reached each destination, and `layout`: the nodes and their
positions, the links (in the same order as the columns of every array), their length and
width, the origins, destinations and controller nodes, and the paths of every OD pair.

### Reading results

```python
data = ps.viz.RunData.from_simulation(simulation)

data.metrics                              # names of the recorded metrics
data.series["density"]                    # array (time steps + 1, links)
data.values("density", 250)               # every link at step 250
data.link_series("speed", (162, 189))     # one link over the whole run
data.total_on_network()                   # pedestrians on the network at every step
data.layout.links                         # (start node, end node) of every column
```

`RunData` can also be built during a run (from an observer, or between `step()` calls); it
then holds the steps simulated so far (`data.last_step`).

The same values are available on the links themselves, as arrays of length
`simulation_steps + 1`: for example `simulation.network.links[(162, 189)].density`.

### Saving and loading

```python
data.save("outputs/delft/run.npz")                   # one compressed file
data = ps.viz.RunData.load("outputs/delft/run.npz")  # or the folder that contains it
```

Loading a saved run does not need the simulation again, so results can be plotted later or
on another computer. `data.save(..., json_export=True)` also writes the results as JSON
files.

For readable files, `ps.OutputHandler` writes `link_data.json` (every link's time series),
`node_data.json` (every node's links and demand, and the totals that entered at each origin
and arrived at each destination), `network_params.json` (the parameters of the
run) and `time_series.csv` (one row per link and step):

```python
output = ps.OutputHandler(base_dir="outputs", simulation_dir="delft_files")
output.save_network_state(simulation)   # the three JSON files
output.save_time_series(simulation)     # time_series.csv
```

It writes one link at a time through a memory buffer (`buffer_size`, in bytes, default 1 MiB),
so even large networks need little extra memory. `ps.viz.RunData.load("outputs/delft_files")`
reads that folder too.

Results are plotted and animated with `pednstream.viz`, see [Visualization](visualization.md).
