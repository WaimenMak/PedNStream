"""Simulation results as plain arrays: the data contract between the simulator and the plots.

``RunData`` holds a network layout (sent once) and one array per metric, shaped
``(time steps, links)`` in a fixed link order. It is built from a finished (or running)
simulation, saved to a compact ``.npz`` file, and loaded again, also from the legacy JSON
folders written by ``OutputHandler``.

This module only needs NumPy and the standard library, so saving results works on headless
systems without any plotting library.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from pednstream.ltm.simulation import Simulation

FORMAT_VERSION = 1

# Per-link time series recorded from the simulation (attribute name on Link).
LINK_METRICS = (
    "density",
    "link_flow",
    "speed",
    "num_pedestrians",
    "inflow",
    "outflow",
    "travel_time",
    "cumulative_inflow",
    "cumulative_outflow",
)
# Width of the open part of a link over time: gates on every link, separator only on separators.
GATE_METRICS = ("front_gate_width", "back_gate_width", "separator_width")


@dataclass
class NetworkLayout:
    """Static description of the network, everything a plot needs besides the time series."""

    node_ids: np.ndarray  # (n_nodes,) int
    positions: Optional[np.ndarray]  # (n_nodes, 2) float, or None when the network has none
    links: np.ndarray  # (n_links, 2) int, (start node, end node); the order of every series
    reverse: np.ndarray  # (n_links,) int, index of the opposite link, -1 if one-way
    width: np.ndarray  # (n_links,) float
    length: np.ndarray  # (n_links,) float
    is_separator: np.ndarray  # (n_links,) bool
    origin_nodes: tuple = ()
    destination_nodes: tuple = ()
    controller_nodes: tuple = ()  # gate controllers (Simulation.controller_gaters), see ltm.simulation
    od_paths: dict = field(default_factory=dict)  # {(origin, destination): [[node, ...], ...]}
    unit_time: float = 1.0

    @property
    def n_links(self) -> int:
        """Number of links."""
        return len(self.links)

    def link_index(self, link) -> int:
        """Index of link (u, v) in every series."""
        u, v = int(link[0]), int(link[1])
        matches = np.flatnonzero((self.links[:, 0] == u) & (self.links[:, 1] == v))
        if not len(matches):
            raise KeyError(f"No link {link!r} in the network.")
        return int(matches[0])

    def position_of(self) -> dict:
        """{node_id: (x, y)}; empty when the network has no positions."""
        if self.positions is None:
            return {}
        return {int(n): tuple(p) for n, p in zip(self.node_ids, self.positions)}

    @classmethod
    def from_simulation(cls, simulation: "Simulation") -> "NetworkLayout":
        """Describe the network of a simulation (links in the order of ``network.links``)."""
        network = simulation.network
        link_ids = list(network.links)
        index = {link_id: k for k, link_id in enumerate(link_ids)}
        links = list(network.links.values())
        node_ids = np.array(sorted(network.nodes), dtype=np.int64)
        configured = network.config.positions or {}
        positions = (
            np.array([configured[int(n)] for n in node_ids], dtype=np.float64)
            if configured and all(int(n) in configured for n in node_ids)
            else None
        )
        od_paths = {}
        if simulation.path_finder is not None:
            od_paths = {
                (int(o), int(d)): [[int(n) for n in path] for path in paths]
                for (o, d), paths in simulation.path_finder.od_paths.items()
            }
        return cls(
            node_ids=node_ids,
            positions=positions,
            links=np.array(link_ids, dtype=np.int64).reshape(-1, 2),
            reverse=np.array([index.get((v, u), -1) for (u, v) in link_ids], dtype=np.int64),
            width=np.array([link.width for link in links], dtype=np.float64),
            length=np.array([link.length for link in links], dtype=np.float64),
            is_separator=np.array([hasattr(link, "separator_width_data") for link in links], dtype=bool),
            origin_nodes=tuple(int(n) for n in simulation.origin_nodes),
            destination_nodes=tuple(int(n) for n in simulation.destination_nodes),
            controller_nodes=tuple(int(n) for n in simulation.controller_gaters),
            od_paths=od_paths,
            unit_time=float(simulation.unit_time),
        )


@dataclass
class RunData:
    """A simulation's results: layout plus time series up to ``last_step``.

    Attributes:
        layout: the network description.
        series: {metric: array (last_step + 1, n_links)}, float32. Separator widths are NaN on
            links that are not separators.
        entered: (last_step + 1, n_origins) cumulative people that entered at each origin, or None.
        arrived: (last_step + 1, n_destinations) cumulative people that arrived, or None.
        last_step: last simulated time step.
    """

    layout: NetworkLayout
    series: dict
    last_step: int
    entered: Optional[np.ndarray] = None
    arrived: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ build
    @classmethod
    def from_simulation(cls, simulation: "Simulation") -> "RunData":
        """Copy the time series the links already hold (no cost during the run)."""
        layout = NetworkLayout.from_simulation(simulation)
        end = simulation.time_step + 1
        links = list(simulation.network.links.values())
        series = {
            metric: np.stack([np.asarray(getattr(link, metric)[:end]) for link in links], axis=1).astype(np.float32)
            for metric in LINK_METRICS
        }
        for metric in ("front_gate_width", "back_gate_width"):
            series[metric] = np.stack(
                [np.asarray(getattr(link, f"{metric}_data")[:end]) for link in links], axis=1
            ).astype(np.float32)
        separator = np.full((end, len(links)), np.nan, dtype=np.float32)
        for k, link in enumerate(links):
            if layout.is_separator[k]:
                separator[:, k] = link.separator_width_data[:end]
        series["separator_width"] = separator

        nodes = simulation.network.nodes
        entered = np.stack(
            [nodes[o].virtual_incoming_link.cumulative_outflow[:end] for o in layout.origin_nodes], axis=1
        ).astype(np.float32) if layout.origin_nodes else None
        arrived = np.stack(
            [nodes[d].virtual_outgoing_link.cumulative_inflow[:end] for d in layout.destination_nodes], axis=1
        ).astype(np.float32) if layout.destination_nodes else None
        return cls(layout=layout, series=series, last_step=simulation.time_step, entered=entered, arrived=arrived)

    # ------------------------------------------------------------------ access
    @property
    def metrics(self) -> list:
        """Names of the recorded metrics."""
        return sorted(self.series)

    def values(self, metric: str, time_step: int) -> np.ndarray:
        """Per-link values of a metric at one time step."""
        if metric not in self.series:
            raise KeyError(f"Unknown metric {metric!r}; available: {self.metrics}")
        if not 0 <= time_step <= self.last_step:
            raise IndexError(f"time_step must be between 0 and {self.last_step}, got {time_step}")
        return self.series[metric][time_step]

    def link_series(self, metric: str, link) -> np.ndarray:
        """Time series of a metric on link (u, v)."""
        return self.series[metric][:, self.layout.link_index(link)]

    def total_on_network(self) -> np.ndarray:
        """People on the network at every time step."""
        return self.series["num_pedestrians"].sum(axis=1)

    # ------------------------------------------------------------------ save / load
    def save(self, path, json_export: bool = False) -> Path:
        """Save to a compressed ``.npz`` file.

        Args:
            path: file path (``.npz`` is added if missing).
            json_export: also write the legacy JSON files (link_data.json, node_data.json,
                network_params.json) next to it, for tools that read the old format.

        Returns:
            Path of the ``.npz`` file.
        """
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        layout = self.layout
        arrays = {
            "node_ids": layout.node_ids,
            "links": layout.links,
            "reverse": layout.reverse,
            "width": layout.width,
            "length": layout.length,
            "is_separator": layout.is_separator,
        }
        if layout.positions is not None:
            arrays["positions"] = layout.positions
        if self.entered is not None:
            arrays["entered"] = self.entered
        if self.arrived is not None:
            arrays["arrived"] = self.arrived
        arrays.update({f"series/{name}": values for name, values in self.series.items()})
        meta = {
            "format_version": FORMAT_VERSION,
            "last_step": self.last_step,
            "origin_nodes": list(layout.origin_nodes),
            "destination_nodes": list(layout.destination_nodes),
            "controller_nodes": list(layout.controller_nodes),
            "unit_time": layout.unit_time,
            "od_paths": [[o, d, paths] for (o, d), paths in layout.od_paths.items()],
        }
        arrays["meta"] = np.array(json.dumps(meta))
        np.savez_compressed(path, **arrays)
        if json_export:
            self._write_legacy_json(path.parent)
        return path

    @classmethod
    def load(cls, path, positions: Optional[dict] = None) -> "RunData":
        """Load a ``.npz`` file saved by ``save``, or a legacy JSON results folder.

        Args:
            path: ``.npz`` file, or a folder containing ``run.npz`` or ``link_data.json``.
            positions: {node_id: (x, y)} for legacy folders, which do not store positions.
        """
        path = Path(path)
        if path.is_dir():
            if (path / "run.npz").exists():
                path = path / "run.npz"
            elif (path / "link_data.json").exists():
                return cls._load_legacy_json(path, positions)
            else:
                raise FileNotFoundError(f"No run.npz or link_data.json in {path}")
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            layout = NetworkLayout(
                node_ids=data["node_ids"],
                positions=data["positions"] if "positions" in data else None,
                links=data["links"],
                reverse=data["reverse"],
                width=data["width"],
                length=data["length"],
                is_separator=data["is_separator"],
                origin_nodes=tuple(meta["origin_nodes"]),
                destination_nodes=tuple(meta["destination_nodes"]),
                controller_nodes=tuple(meta["controller_nodes"]),
                od_paths={(o, d): paths for o, d, paths in meta["od_paths"]},
                unit_time=meta["unit_time"],
            )
            series = {key.split("/", 1)[1]: data[key] for key in data.files if key.startswith("series/")}
            return cls(
                layout=layout,
                series=series,
                last_step=meta["last_step"],
                entered=data["entered"] if "entered" in data else None,
                arrived=data["arrived"] if "arrived" in data else None,
            )

    # Legacy JSON (OutputHandler.save_network_state) uses "u-v" link keys and str node keys.
    def _write_legacy_json(self, folder: Path) -> None:
        # Streamed writer of OutputHandler: one link at a time, through a memory buffer.
        # Imported here so that saving a .npz never loads it.
        from pednstream.utils.output_handler import open_buffered, write_json_object

        layout = self.layout

        def link_data():
            for k, (u, v) in enumerate(layout.links.tolist()):
                entry = {metric: self.series[metric][:, k].tolist() for metric in LINK_METRICS}
                entry["parameters"] = {"length": float(layout.length[k]), "width": float(layout.width[k])}
                for metric in ("front_gate_width", "back_gate_width"):
                    entry[metric] = self.series[metric][:, k].tolist()
                if layout.is_separator[k]:
                    entry["is_separator"] = True
                    entry["separator_width"] = self.series["separator_width"][:, k].tolist()
                yield f"{u}-{v}", entry

        node_data = {}
        for n in layout.node_ids.tolist():
            node_data[str(n)] = {
                "incoming_links": [[u, v] for u, v in layout.links.tolist() if v == n],
                "outgoing_links": [[u, v] for u, v in layout.links.tolist() if u == n],
            }
        if self.entered is not None:
            for i, o in enumerate(layout.origin_nodes):
                node_data[str(o)]["total_demand"] = float(self.entered[-1, i])
        if self.arrived is not None:
            for i, d in enumerate(layout.destination_nodes):
                node_data[str(d)]["total_outflow"] = float(self.arrived[-1, i])
        network_params = {
            "simulation_steps": self.last_step,
            "unit_time": layout.unit_time,
            "origin_nodes": list(layout.origin_nodes),
            "destination_nodes": list(layout.destination_nodes),
            "controller_nodes": list(layout.controller_nodes),
            "od_paths": {f"{o}-{d}": paths for (o, d), paths in layout.od_paths.items()},
        }
        for name, items in (("link_data", link_data()), ("node_data", node_data.items()),
                            ("network_params", network_params.items())):
            with open_buffered(folder / f"{name}.json") as fh:
                write_json_object(fh, items)

    @classmethod
    def _load_legacy_json(cls, folder: Path, positions: Optional[dict]) -> "RunData":
        link_data = json.loads((folder / "link_data.json").read_text())
        params = json.loads((folder / "network_params.json").read_text())
        keys = list(link_data)
        link_ids = [tuple(int(x) for x in key.split("-")) for key in keys]
        index = {link_id: k for k, link_id in enumerate(link_ids)}
        steps = min(len(entry["density"]) for entry in link_data.values())
        nodes = sorted({n for link in link_ids for n in link})

        def column(metric, default=np.nan):
            out = np.full((steps, len(keys)), default, dtype=np.float32)
            for k, key in enumerate(keys):
                if metric in link_data[key]:
                    out[:, k] = np.asarray(link_data[key][metric][:steps], dtype=np.float32)
            return out

        width = np.array([link_data[key].get("parameters", {}).get("width", np.nan) for key in keys], dtype=np.float64)
        series = {metric: column(metric) for metric in LINK_METRICS if any(metric in e for e in link_data.values())}
        for metric in ("front_gate_width", "back_gate_width"):  # only saved where gates are controlled
            gates = column(metric)
            missing = np.isnan(gates)
            gates[missing] = np.broadcast_to(width, gates.shape)[missing]  # elsewhere fully open
            series[metric] = gates
        if any("separator_width" in e for e in link_data.values()):
            series["separator_width"] = column("separator_width")
        if positions:
            pos = {int(n): p for n, p in positions.items()}
            positions_array = np.array([pos[n] for n in nodes], dtype=np.float64) if all(n in pos for n in nodes) else None
        else:
            positions_array = None
        layout = NetworkLayout(
            node_ids=np.array(nodes, dtype=np.int64),
            positions=positions_array,
            links=np.array(link_ids, dtype=np.int64).reshape(-1, 2),
            reverse=np.array([index.get((v, u), -1) for (u, v) in link_ids], dtype=np.int64),
            width=width,
            length=np.array([link_data[key].get("parameters", {}).get("length", np.nan) for key in keys], dtype=np.float64),
            is_separator=np.array([bool(link_data[key].get("is_separator")) for key in keys], dtype=bool),
            origin_nodes=tuple(int(n) for n in params.get("origin_nodes", [])),
            destination_nodes=tuple(int(n) for n in params.get("destination_nodes", [])),
            controller_nodes=tuple(int(n) for n in params.get("controller_nodes", [])),
            od_paths={
                tuple(int(x) for x in key.split("-")): [[int(n) for n in path] for path in paths]
                for key, paths in (params.get("od_paths") or {}).items()
            },
            unit_time=float(params.get("unit_time", 1.0)),
        )
        return cls(layout=layout, series=series, last_step=steps - 1)
