# Visualization

`pednstream.viz` turns the results of a simulation into maps, time series, animations, a
live view and an interactive web map. This guide shows how to do each of those tasks.

Visualization is optional: a simulation never needs it. You run the simulation first,
collect its results in a `RunData` object, and draw from that, right away or later from a
saved file. Every function in this guide takes a `RunData` as its first argument.

**Requirements.** Plots and animations use matplotlib, which is installed with PedNStream.
Saving animations as `.mp4` also needs [ffmpeg](https://ffmpeg.org/), and the web map needs
folium: `pip install "pednstream[map]"`.

## Load results for plotting

From a simulation you just ran (see [Simulations](simulation.md)):

```python
import pednstream as ps

simulation = ps.Simulation.from_configs(ps.load_config("data/delft/sim_params.yaml"))
simulation.run()

data = ps.viz.RunData.from_simulation(simulation)
data.save("outputs/delft/run.npz")        # optional: keep the results for later
```

Or from results saved earlier, without simulating again:

```python
data = ps.viz.RunData.load("outputs/delft/run.npz")
```

`RunData.load` also reads a folder written by `ps.OutputHandler`.

## Show or save a figure

No function opens a window unless you ask for it. Pass `save=` to write a file, `show=True`
to display the figure, or both:

```python
ps.viz.plot_network(data, save="outputs/delft/density.png")   # file type from the extension
ps.viz.plot_network(data, show=True)                           # needs a display
```

`save=` accepts any format matplotlib supports (`.png`, `.pdf`, `.svg`, ...); `dpi=` sets
the resolution. Every plotting function returns the matplotlib figure, so you can change it
further before saving it yourself. In a Jupyter notebook the returned figure is displayed
by the notebook.

## Draw the network at one time step

`plot_network` colors every street by a metric at one time step:

```python
ps.viz.plot_network(data, time_step=250, metric="density", save="outputs/delft/step250.png")
```

- `time_step`: the step to draw. Default: the last simulated step.
- `metric`: what to color by. The metrics are listed in the *Metrics reference* at the end
  of this page.

To find an interesting step, look at the totals first; for example, the step with the most
pedestrians on the network:

```python
import numpy as np

busiest = int(np.argmax(data.total_on_network()))
ps.viz.plot_network(data, busiest, metric="density", save="outputs/delft/busiest.png")
```

### Choose the colors

```python
ps.viz.plot_network(data, busiest, metric="speed", cmap="viridis", vmin=0, vmax="auto")
```

- `cmap`: any matplotlib color map name. Each metric has a default (for example, speed
  goes from red, slow, to green, fast).
- `vmin`, `vmax`: the range of the color scale. A number fixes it, `"auto"` takes it from
  the data, and `None` (the default) uses the metric's usual range. Fixed ranges make
  figures of different steps or runs comparable.

### Combine the two directions of a street

Every street is two links, one per direction, but it is drawn as one line. `direction`
chooses which value the line shows:

| `direction` | The line shows |
|---|---|
| `"max"` (default) | The larger of the two directions. |
| `"mean"` | Their average. |
| `"sum"` | Their sum (useful for counts such as `num_pedestrians` or `inflow`). |
| `"forward"` | The link from the lower to the higher node id only. |
| `"reverse"` | The opposite link only. |

### Show nodes, labels and gates

```python
ps.viz.plot_network(data, busiest, nodes="all", labels=True, show_gates=True)
```

- `nodes`: mark the origins and destinations (`"od"`, the default), `"all"` nodes, or
  `"none"`.
- `labels=True`: write the node ids, which helps to find the link ids you need for the
  other plots.
- `show_gates=True`: draw streets thinner where a gate or a separator narrows them, and mark
  the controller nodes. Use it when your scenario changes gate widths during the run.
- `linewidth`, `title`, `colorbar`, `legend` and `figsize` change the rest of the figure.

## Plot the routes

`plot_od_paths` draws the routes the simulation found between every origin and
destination, one color per OD pair:

```python
ps.viz.plot_od_paths(data, save="outputs/delft/od_paths.png")
ps.viz.plot_od_paths(data, od_pairs=[(0, 8)], max_paths=3, labels=True, show=True)
```

- `od_pairs`: only these `(origin, destination)` pairs. Default: all of them.
- `max_paths`: at most this many routes per pair.
- `legend`: list the pairs; by default only when there are at most 20.

## Plot links over time

`plot_link_series` draws metrics on selected links over the whole run, one panel per
metric:

```python
ps.viz.plot_link_series(data, links=[(162, 189), (189, 162)],
                        metrics=("density", "speed", "num_pedestrians"),
                        save="outputs/delft/links.png")
```

- `links`: links as `(start node, end node)`. Default: the three links that held the most
  pedestrians, a quick way to find the bottlenecks.
- `metrics`: the metrics to plot. Default: density, flow and speed.

To use the values in your own analysis instead, read them from `RunData`:
`data.link_series("density", (162, 189))` returns the array.

## Plot the totals

`plot_totals` shows how many pedestrians have entered, have arrived and are on the network
over time:

```python
ps.viz.plot_totals(data, save="outputs/delft/pedestrians.png")
```

## Make an animation

`animate_network` draws the network map at many time steps and plays them as an
animation. It takes the same drawing options as `plot_network` (`metric`, `direction`,
`cmap`, `vmin`, `vmax`, `nodes`, `labels`, `show_gates`, ...):

```python
ps.viz.animate_network(data, metric="density", every=5, fps=12, vmax="auto",
                       save="outputs/delft/density.gif")
```

How long and how smooth the animation is depends on two values:

- `every`: draw every n-th time step. `every=5` on a 500-step run gives about 100 frames.
  Fewer frames make smaller files that are saved faster.
- `fps`: frames per second. The animation lasts (number of frames) / `fps` seconds: here
  about 100 / 12 ≈ 8 seconds. Lower it to play slower.

`start` and `end` limit the animation to part of the run. The file type follows the
extension:

| Extension | Result |
|---|---|
| `.gif` | An animated image, for slides and web pages. |
| `.html` | A self-contained web page with play controls; also displays in Jupyter. |
| `.mp4` | A video. Needs ffmpeg installed. |

`show=True` plays the animation in a window instead of (or as well as) saving it. Keep the
returned object in a variable while it plays.

## Watch a simulation live

A `LiveViewer` shows a metric in a window while the simulation runs. The window is drawn by
a separate process, so the simulation does not slow down or wait for it:

```python
simulation = ps.Simulation.from_configs(ps.load_config("data/delft/sim_params.yaml"))

with ps.viz.LiveViewer(metric="density", every=5, max_fps=10) as viewer:
    simulation.add_observer(viewer)
    simulation.run()
```

- `every`: send every n-th step to the window (and always the last one).
- `max_fps`: the window redraws at most this many times per second; when the simulation
  is faster, steps in between are skipped.
- `keep_open`: the window stays open after the run until you close it (default), or closes
  with `keep_open=False`.
- The drawing options of `plot_network` also work: `direction`, `cmap`, `vmin`, `vmax`,
  `nodes`, `labels`, `show_gates`, `linewidth`, `figsize` and `title`.

The live view needs a display. On a server without one, `LiveViewer` raises an error before
the run starts: run without it and save plots or an animation afterwards. If the window
stops responding during a run, the simulation continues without it.

## Metrics reference

Every map, animation and time series can show these metrics. The color range is the
default used when `vmin`/`vmax` are not given.

| Metric | Unit | Default color range | Meaning |
|---|---|---|---|
| `density` | ped/m² | 0 to 8 | Pedestrians per square meter. |
| `speed` | m/s | 0 to 1.5 | Walking speed. |
| `link_flow` | ped/m/s | 0 to 3 | Density times speed. |
| `num_pedestrians` | ped | 0 to 100 | Pedestrians on the link. |
| `inflow`, `outflow` | ped/step | 0 to 40 | Pedestrians entering / leaving the link in a step. |
| `cumulative_inflow`, `cumulative_outflow` | ped | 0 to 1000 | Pedestrians that have entered / left since the start. |
| `travel_time` | s | 0 to 1000 | Time to walk the link at the current speed. |
| `front_gate_width`, `back_gate_width`, `separator_width` | m | 0 to 1; use `vmax="auto"` | Open width of the gates and of a separator's lane. |

`data.metrics` lists the metrics of a run.

## Troubleshooting

- **The network looks tangled or is not on a map.** Without `node_positions.json` in the
  scenario, nodes are placed automatically. Add the file (`{"node_id": [x, y]}`) for a
  faithful layout; positions given as longitude and latitude are drawn with the right
  aspect ratio.
- **Nothing appears.** Figures are only shown with `show=True`; in scripts, prefer `save=`.
- **`show=True needs a display`.** There is no screen to show the figure on (for example on
  a server, or when matplotlib uses the `Agg` backend). Use `save=` instead.
- **`LiveViewer needs a display`.** You are on a system without a screen (for example a
  server or a container). Save plots and animations after the run instead.
- **Saving an `.mp4` fails.** Install ffmpeg, or save a `.gif` or `.html` instead.
- **Colors are all the same.** The values are outside the default range of the metric: try
  `vmax="auto"`.
