# Logging

PedNStream prints nothing by itself. It reports what it does through Python's standard
`logging` module, and you choose whether to see those messages, and where.

## Show messages on the console

```python
import pednstream as ps

ps.configure_logging("INFO")

simulation = ps.Simulation.from_configs(ps.load_config("data/delft/sim_params.yaml"))
simulation.run()
```

The messages are written to the console (standard error), one line each, for example:

```
2026-12-21 15:33:51,313 INFO pednstream.ltm.simulation: Total demand of origin node 0: 5490
2026-12-21 15:33:51,314 WARNING pednstream.ltm.od_manager: No demand configuration for origin 146: using the defaults
...
2026-12-21 15:33:52,560 INFO pednstream.ltm.simulation: Routes: 700 paths for 140 OD pairs
2026-12-21 15:33:52,560 INFO pednstream.ltm.simulation: Simulating steps 1 to 500
2026-12-21 15:34:08,348 INFO pednstream.ltm.simulation: Simulated steps 1 to 500 in 15.8 s
```

Each line gives the time, the level, the part of PedNStream that wrote it, and the message.

Call `configure_logging` once, before building the simulation. Calling it again replaces the
previous setting.

## Choose a level

| Level | What you see |
|---|---|
| `"WARNING"` | Only problems the run works around, e.g. an origin without a demand section (it gets the default demand), an OD pair without a path, or a live viewer that stops responding. |
| `"INFO"` | Also a few lines per run: demand per origin, routes found, run time, saved animations. |
| `"DEBUG"` | Also events at every step, such as a negative flow set to 0. Can slow down long runs. |

`"ERROR"` and `"CRITICAL"` are accepted too.

## Write messages to a file

```python
ps.configure_logging("DEBUG", file="outputs/run.log")                  # console and file
ps.configure_logging("DEBUG", file="outputs/run.log", console=False)   # file only
```

Messages are added to the end of the file; its folder is created if needed.

## Set the level in the scenario file

```yaml
simulation:
  log_level: INFO
```

The level applies when the simulation is built. It only sets the level: to see the messages,
also call `ps.configure_logging()` (or set up `logging` yourself, see below).

## Change the line format

`fmt` takes a [`logging` format string](https://docs.python.org/3/library/logging.html#logrecord-attributes):

```python
ps.configure_logging("INFO", fmt="%(levelname)s %(message)s")
```

## Show the messages of one part only

Each part of PedNStream logs under its own name, below `pednstream`:

| Logger | Messages about |
|---|---|
| `pednstream.ltm.simulation` | Set-up of the run, start and end of the run. |
| `pednstream.ltm.od_manager` | Demand and OD flows. |
| `pednstream.ltm.path_finder` | Routes, OD pairs without a path. |
| `pednstream.ltm.link_flow`, `pednstream.ltm.node` | Events at every step. |
| `pednstream.viz.live`, `pednstream.viz.plots` | The live viewer and saved animations. |

For example, to see everything at `INFO` and the route messages at `DEBUG`:

```python
import logging

ps.configure_logging("INFO")
logging.getLogger("pednstream.ltm.path_finder").setLevel(logging.DEBUG)
```

## Use your own logging setup

Without `configure_logging`, PedNStream's messages go to Python's root logger like those of
any other library, so your own setup shows them:

```python
import logging

logging.basicConfig(level=logging.INFO)
```

## Good to know

- The level applies to the whole Python process. When you build several simulations one
  after another, the `log_level` of the last one applies.
- Messages that are switched off cost almost nothing. `DEBUG` can write a line at every
  step, so use it to investigate a problem, not for long runs.
