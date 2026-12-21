"""Save simulation results to JSON/CSV files, and load such folders back.

``OutputHandler`` writes a finished (or partly run) simulation into one folder:

- ``link_data.json``: every link's time series and parameters,
- ``node_data.json``: demand and links of every node, totals at origins and destinations,
- ``network_params.json``: run parameters and the routes found,
- ``time_series.csv`` (``save_time_series``): the main link series as one table.

All files cover the simulated steps ``0..time_step``. They are written one link (or node) at a
time through a memory buffer of ``buffer_size`` bytes, which is flushed to disk whenever it fills
up, so saving a large network needs little memory beyond the simulation itself.

For plots and animations, load a saved folder with ``pednstream.viz.RunData.load(folder)``.
"""

from __future__ import annotations

import inspect
import io
import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator, TextIO

import numpy as np

from pednstream.ltm.link import Separator

if TYPE_CHECKING:  # imported for type hints only, avoids an import cycle with pednstream.ltm
    import pandas as pd

    from pednstream.ltm.simulation import Simulation

DEFAULT_BUFFER_SIZE = 1 << 20  # 1 MiB

# Columns of time_series.csv after time_step and link_id (Link attribute names).
TIME_SERIES_METRICS = (
    "density",
    "speed",
    "inflow",
    "outflow",
    "num_pedestrians",
    "cumulative_inflow",
    "cumulative_outflow",
)
# Per-link series in link_data.json, in file order.
LINK_DATA_METRICS = (
    "density",
    "link_flow",
    "speed",
    "travel_time",
    "inflow",
    "outflow",
    "num_pedestrians",
    "cumulative_inflow",
    "cumulative_outflow",
    "sending_flow",
    "receiving_flow",
)


# ---------------------------------------------------------------------- writing
def open_buffered(path, buffer_size: int = DEFAULT_BUFFER_SIZE, newline=None) -> TextIO:
    """Open a text file for writing through a memory buffer of ``buffer_size`` bytes.

    The text layer passes every write straight on, so the buffer is the only place data waits;
    it is written to disk when it is full and when the file is closed.

    Args:
        path: file to create (or overwrite).
        buffer_size: buffer size in bytes.
        newline: as for ``open``; ``""`` for files written by the csv module or pandas.
    """
    raw = io.FileIO(path, "w")
    try:
        buffered = io.BufferedWriter(raw, buffer_size)
    except BaseException:
        raw.close()
        raise
    return io.TextIOWrapper(buffered, encoding="utf-8", newline=newline, write_through=True)


def write_json_object(fh: TextIO, items: Iterable, indent=None) -> None:
    """Write ``(key, value)`` pairs as one JSON object, one pair at a time.

    The output is the same as ``json.dump(dict(items), fh, indent=indent)``, but only one value
    is held as JSON text at a time, so ``items`` can be a generator over a large network.

    Args:
        fh: text file to write to.
        items: ``(key, value)`` pairs; keys are str, int, float, bool or None, as for json.
        indent: as for ``json.dump`` (None: one line).
    """
    if indent is None:
        separator, opening, closing = ", ", "", ""
    else:
        pad = indent if isinstance(indent, str) else " " * indent
        separator, opening, closing = ",", "\n" + pad, "\n"
    fh.write("{")
    empty = True
    for key, value in items:
        text = json.dumps(value, indent=indent)
        if indent is not None:
            text = text.replace("\n", "\n" + pad)
        name = key if isinstance(key, str) else json.dumps(key)  # json's rule for dict keys
        fh.write(("" if empty else separator) + opening + json.dumps(name) + ": " + text)
        empty = False
    fh.write("}" if empty else closing + "}")


# ---------------------------------------------------------------------- records
def _saved_steps(simulation: Simulation) -> int:
    """Number of saved time steps: 0..time_step (steps not simulated yet are left out)."""
    return simulation.time_step + 1


def link_records(simulation: Simulation) -> Iterator[tuple[str, dict]]:
    """Yield ``("u-v", entry)`` for each link: the content of ``link_data.json``, one link at a time.

    Gate widths are included for links that start or end at a controller node (gater, see
    ltm.simulation), and separator widths for separators (controller links).
    """
    end = _saved_steps(simulation)
    gaters = set(simulation.controller_gaters)
    for (u, v), link in simulation.network.links.items():
        entry = {metric: getattr(link, metric)[:end].tolist() for metric in LINK_DATA_METRICS}
        entry["parameters"] = {
            "length": link.length,
            "width": link.width,
            "free_flow_speed": link.free_flow_speed,
            "k_critical": link.k_critical,
            "k_jam": link.k_jam,
        }
        # Gate widths of the links around controller nodes (gaters), for visualization. The
        # key order matches the files written by earlier versions of PedNStream.
        gates = ("back", "front") if u in gaters else ("front", "back") if v in gaters else ()
        for gate in gates:
            entry[f"{gate}_gate_width"] = getattr(link, f"{gate}_gate_width_data")[:end].tolist()
        if isinstance(link, Separator) and hasattr(link, "separator_width_data"):
            entry["is_separator"] = True
            entry["separator_width"] = link.separator_width_data[:end].tolist()
        yield f"{u}-{v}", entry


def node_records(simulation: Simulation) -> Iterator[tuple[int, dict]]:
    """Yield ``(node_id, entry)`` for each node: the content of ``node_data.json``.

    Origins get ``total_demand`` (people that entered) and destinations ``total_outflow``
    (people that arrived), both at the last saved step.
    """
    end = _saved_steps(simulation)
    origins, destinations = set(simulation.origin_nodes), set(simulation.destination_nodes)
    for node_id, node in simulation.network.nodes.items():
        entry = {
            "demand": node.demand[:end].tolist() if node.demand is not None else [],
            "incoming_links": [link.link_id for link in node.incoming_links],
            "outgoing_links": [link.link_id for link in node.outgoing_links],
        }
        if node_id in origins:
            entry["total_demand"] = node.virtual_incoming_link.cumulative_outflow[end - 1]
        if node_id in destinations:
            entry["total_outflow"] = node.virtual_outgoing_link.cumulative_inflow[end - 1]
        yield node.id, entry


def network_params(simulation: Simulation) -> dict:
    """Content of ``network_params.json``.

    ``simulation_steps`` is the configured number of steps; ``last_step`` the last saved one
    (smaller after a partial run).
    """
    path_finder = simulation.path_finder
    return {
        "simulation_steps": simulation.simulation_steps,
        "unit_time": simulation.unit_time,
        "destination_nodes": simulation.destination_nodes,
        "origin_nodes": simulation.origin_nodes,
        "od_paths": (
            {f"{o}-{d}": paths for (o, d), paths in path_finder.od_paths.items()}
            if path_finder is not None else {}
        ),
        "last_step": simulation.time_step,
    }


def _time_series_frames(simulation: Simulation) -> Iterator[pd.DataFrame]:
    """Yield one table per link with the rows of ``time_series.csv`` (steps 0..time_step)."""
    import pandas as pd

    end = _saved_steps(simulation)
    steps = np.arange(end)
    for (u, v), link in simulation.network.links.items():
        columns = {"time_step": steps, "link_id": f"{u}-{v}"}
        columns.update({metric: getattr(link, metric)[:end] for metric in TIME_SERIES_METRICS})
        yield pd.DataFrame(columns)


class OutputHandler:
    """Save simulation outputs to files in one folder, through a memory buffer."""

    def __init__(self, base_dir=None, simulation_dir=None, buffer_size: int = DEFAULT_BUFFER_SIZE) -> None:
        """Choose (and create) the output folder.

        Args:
            base_dir (str or Path, optional): Base directory for outputs. If None, an 'outputs'
                folder next to the file that creates the handler.
            simulation_dir (str or Path, optional): Subdirectory for this simulation. If None,
                a timestamped one (``sim_YYYYmmdd_HHMMSS``).
            buffer_size (int): Size in bytes of the memory buffer files are written through
                (default 1 MiB). Smaller uses less memory, larger means fewer disk writes.
        """
        if isinstance(buffer_size, bool) or not isinstance(buffer_size, int):
            raise TypeError(f"buffer_size must be an int (bytes), got {type(buffer_size).__name__}")
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be at least 1 byte, got {buffer_size}")
        self.buffer_size = buffer_size

        if base_dir is None:
            # The caller's file; same as inspect.stack()[1].filename, without reading every frame.
            caller = inspect.currentframe().f_back
            caller_filename = inspect.getsourcefile(caller) or inspect.getfile(caller)
            caller_file = Path(caller_filename).resolve()
            caller_dir = caller_filename if caller_file.is_dir() else caller_file.parent
            self.base_dir = Path(caller_dir) / "outputs"
        else:
            self.base_dir = Path(base_dir)

        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if simulation_dir is not None:
            self.simulation_dir = self.base_dir / simulation_dir
        else:
            self.simulation_dir = self.base_dir / f"sim_{self.timestamp}"

        self.simulation_dir.mkdir(parents=True, exist_ok=True)

    def save_network_state(self, simulation: Simulation) -> None:
        """Save link, node and run data as JSON files (steps 0..time_step).

        Writes ``link_data.json``, ``node_data.json`` and ``network_params.json``.

        Args:
            simulation: the Simulation (its network holds the state, the run the parameters).
        """
        with self._open("link_data.json") as fh:
            write_json_object(fh, link_records(simulation), indent=2)
        with self._open("node_data.json") as fh:
            write_json_object(fh, node_records(simulation), indent=2)
        self._save_json(network_params(simulation), "network_params.json")

    def save_time_series(self, simulation: Simulation) -> None:
        """Save the main link series as ``time_series.csv`` (steps 0..time_step).

        One row per (link, time step), with the columns ``TIME_SERIES_METRICS``.

        Args:
            simulation: the Simulation.
        """
        import pandas as pd

        with self._open("time_series.csv", newline="") as fh:
            first = True
            for frame in _time_series_frames(simulation):
                frame.to_csv(fh, header=first, index=False)
                first = False
            if first:  # no links: header only
                columns = ["time_step", "link_id", *TIME_SERIES_METRICS]
                pd.DataFrame(columns=columns).to_csv(fh, index=False)

    def _open(self, filename: str, newline=None) -> TextIO:
        """Open a file of the simulation folder for buffered writing."""
        return open_buffered(self.simulation_dir / filename, self.buffer_size, newline=newline)

    def _save_json(self, data: dict, filename: str) -> None:
        """Save a dict as an indented JSON file of the simulation folder."""
        with self._open(filename) as fh:
            write_json_object(fh, data.items(), indent=2)

    @staticmethod
    def load_simulation(simulation_dir: str) -> dict:
        """Load a saved folder as plain Python data.

        For plots and animations use ``pednstream.viz.RunData.load(simulation_dir)``, which gives
        arrays per metric.

        Args:
            simulation_dir (str): folder written by ``OutputHandler``.

        Returns:
            dict: ``link_data``, ``node_data``, ``network_params`` (dicts) and ``time_series``
            (DataFrame), for the files that exist.
        """
        data = {}
        simulation_path = Path(simulation_dir)

        for filename in ['link_data.json', 'node_data.json', 'network_params.json']:
            filepath = simulation_path / filename
            if filepath.exists():
                with open(filepath, 'r') as f:
                    data[filename.replace('.json', '')] = json.load(f)

        csv_path = simulation_path / 'time_series.csv'
        if csv_path.exists():
            import pandas as pd

            data['time_series'] = pd.read_csv(csv_path)

        return data
