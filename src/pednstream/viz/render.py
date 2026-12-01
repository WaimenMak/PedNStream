"""Drawing the network: the one rendering path shared by plots, animations and the live view.

``NetworkArtist`` creates its matplotlib artists once (a ``LineCollection`` for the streets,
a scatter for the nodes) and ``update`` only changes colours (and widths, for gates), so
animations and live views stay fast on large networks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from pednstream.viz.data import NetworkLayout


@dataclass(frozen=True)
class MetricInfo:
    """How a metric is labelled and coloured by default."""

    label: str
    unit: str
    vmin: float
    vmax: float
    cmap: str = "RdYlGn_r"  # green = good (low), red = bad (high)

    @property
    def title(self) -> str:
        """Label with unit, for colour bars and axes."""
        return f"{self.label} ({self.unit})" if self.unit else self.label


# Default label, unit, colour range and colour map per metric (ranges from the former dashboard).
METRICS = {
    "density": MetricInfo("Density", "ped/m²", 0.0, 8.0),
    "link_flow": MetricInfo("Flow", "ped/m/s", 0.0, 3.0),
    "speed": MetricInfo("Speed", "m/s", 0.0, 1.5, cmap="RdYlGn"),  # high speed = good
    "num_pedestrians": MetricInfo("Pedestrians", "", 0.0, 100.0),
    "inflow": MetricInfo("Inflow", "ped/step", 0.0, 40.0),
    "outflow": MetricInfo("Outflow", "ped/step", 0.0, 40.0),
    "travel_time": MetricInfo("Travel time", "s", 0.0, 1000.0),
    "cumulative_inflow": MetricInfo("Cumulative inflow", "ped", 0.0, 1000.0),
    "cumulative_outflow": MetricInfo("Cumulative outflow", "ped", 0.0, 1000.0),
}

# How the two directions of a street are combined into the one line that is drawn.
DIRECTION_MODES = ("forward", "reverse", "max", "mean", "sum")
NODE_MODES = ("od", "all", "none")


def metric_info(metric: str) -> MetricInfo:
    """Defaults for a metric; unknown metrics get a generic label and range 0-1."""
    return METRICS.get(metric, MetricInfo(metric.replace("_", " ").capitalize(), "", 0.0, 1.0))


def streets(layout: NetworkLayout) -> tuple[np.ndarray, np.ndarray]:
    """One entry per street: (index of its forward link, index of its reverse link or -1).

    The forward link of a two-way street is the one with the smaller start node.
    """
    forward, reverse = [], []
    for k, (u, v) in enumerate(layout.links.tolist()):
        r = int(layout.reverse[k])
        if r >= 0 and u > v:
            continue  # drawn with its reverse link
        forward.append(k)
        reverse.append(r)
    return np.array(forward, dtype=np.int64), np.array(reverse, dtype=np.int64)


def combine_directions(values: np.ndarray, forward: np.ndarray, reverse: np.ndarray, mode: str) -> np.ndarray:
    """Combine per-link values into per-street values.

    ``forward``/``reverse`` fall back to the other direction on one-way streets; ``max``,
    ``mean`` and ``sum`` use both directions where they exist.
    """
    if mode not in DIRECTION_MODES:
        raise ValueError(f"direction must be one of {DIRECTION_MODES}, got {mode!r}")
    values = np.asarray(values, dtype=np.float64)
    fwd = values[forward]
    two_way = reverse >= 0
    rev = fwd.copy()
    rev[two_way] = values[reverse[two_way]]
    if mode == "forward":
        return fwd
    if mode == "reverse":
        return rev
    if mode == "max":
        return np.fmax(fwd, rev)
    if mode == "mean":
        return np.where(two_way, 0.5 * (fwd + rev), fwd)
    return np.where(two_way, fwd + rev, fwd)  # sum


def node_positions(layout: NetworkLayout) -> dict:
    """{node_id: (x, y)}: configured positions, or a fixed spring layout when there are none."""
    positions = layout.position_of()
    if positions:
        return positions
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(layout.node_ids.tolist())
    graph.add_edges_from(layout.links.tolist())
    return {int(n): tuple(p) for n, p in nx.spring_layout(graph, seed=42).items()}


def is_geographic(positions: dict) -> bool:
    """Positions look like (longitude, latitude)."""
    xy = np.array(list(positions.values()))
    return bool(len(xy)) and np.all(np.abs(xy[:, 0]) <= 180) and np.all(np.abs(xy[:, 1]) <= 90)


def style_axes(ax, positions: dict, geographic: Optional[bool] = None, padding: float = 0.05) -> None:
    """Hide axes, fit the network, and correct the aspect ratio for longitude/latitude."""
    xy = np.array(list(positions.values()))
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    pad = padding * max(x1 - x0, y1 - y0, 1e-9)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    if geographic is None:
        geographic = is_geographic(positions)
    ax.set_aspect(1 / np.cos(np.radians(xy[:, 1].mean())) if geographic else "equal")
    ax.set_axis_off()


class NetworkArtist:
    """Network drawn once into ``ax``; ``update`` recolours it for a new time step.

    Args:
        layout: network description.
        ax: matplotlib axes to draw into.
        metric: metric whose values are drawn (sets the default colour map and range).
        direction: how the two directions of a street are combined, one of DIRECTION_MODES.
        cmap: colour map name; default per metric.
        vmin, vmax: colour range; default per metric.
        nodes: "od" (origins and destinations), "all", or "none".
        labels: write node ids ("od" nodes or all nodes, following ``nodes``).
        show_gates: draw street width in proportion to the open width (gates, separators)
            and mark gate-controlled nodes.
        linewidth: line width of a fully open street.
        geographic: positions are longitude/latitude; None detects it.
        colorbar, legend: add a colour bar and a node legend.
    """

    def __init__(
        self,
        layout: NetworkLayout,
        ax,
        metric: str = "density",
        direction: str = "max",
        cmap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        nodes: str = "od",
        labels: bool = False,
        show_gates: bool = False,
        linewidth: float = 2.5,
        geographic: Optional[bool] = None,
        colorbar: bool = True,
        legend: bool = True,
    ):
        """Draw the network; the arguments are described on the class."""
        if direction not in DIRECTION_MODES:
            raise ValueError(f"direction must be one of {DIRECTION_MODES}, got {direction!r}")
        if nodes not in NODE_MODES:
            raise ValueError(f"nodes must be one of {NODE_MODES}, got {nodes!r}")
        info = metric_info(metric)
        self.layout = layout
        self.ax = ax
        self.metric = metric
        self.direction = direction
        self.show_gates = show_gates
        self.linewidth = linewidth
        self.forward, self.reverse = streets(layout)
        self.positions = node_positions(layout)

        segments = [
            (self.positions[int(u)], self.positions[int(v)])
            for u, v in layout.links[self.forward].tolist()
        ]
        self.lines = LineCollection(
            segments,
            cmap=cmap or info.cmap,
            norm=Normalize(info.vmin if vmin is None else vmin, info.vmax if vmax is None else vmax),
            linewidths=linewidth,
            capstyle="round",
            zorder=1,
        )
        self.lines.set_array(np.zeros(len(segments)))
        ax.add_collection(self.lines)
        style_axes(ax, self.positions, geographic)
        self._draw_nodes(nodes, labels, show_gates, legend)
        if colorbar:
            ax.figure.colorbar(self.lines, ax=ax, label=info.title, shrink=0.8)

    def _draw_nodes(self, nodes: str, labels: bool, show_gates: bool, legend: bool) -> None:
        layout, ax, pos = self.layout, self.ax, self.positions
        origins, destinations = set(layout.origin_nodes), set(layout.destination_nodes)
        groups = []
        if nodes == "all":
            others = [n for n in layout.node_ids.tolist() if n not in origins | destinations]
            groups.append((others, dict(s=8, c="dimgrey"), "Node"))
        if nodes in ("od", "all"):
            groups += [
                (sorted(origins - destinations), dict(s=60, c="tab:blue"), "Origin"),
                (sorted(destinations - origins), dict(s=60, c="tab:purple"), "Destination"),
                (sorted(origins & destinations), dict(s=60, c="tab:cyan"), "Origin and destination"),
            ]
        if show_gates and layout.controller_nodes:
            groups.append((list(layout.controller_nodes), dict(s=70, c="black", marker="D"), "Gate controller"))
        handles = []
        for ids, style, label in groups:
            if not ids:
                continue
            ax.scatter([pos[n][0] for n in ids], [pos[n][1] for n in ids],
                       zorder=3, edgecolors="white", linewidths=0.8, **style)
            handles.append(Line2D([], [], linestyle="", marker=style.get("marker", "o"),
                                  markerfacecolor=style["c"], markeredgecolor="white",
                                  markersize=8, label=label))
        if labels and nodes != "none":
            shown = layout.node_ids.tolist() if nodes == "all" else sorted(origins | destinations)
            for n in shown:
                ax.annotate(str(n), pos[n], fontsize=8, xytext=(3, 3), textcoords="offset points", zorder=4)
        if legend and handles:
            ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)

    def street_values(self, link_values: np.ndarray) -> np.ndarray:
        """Per-street values from per-link values, combined with ``direction``."""
        return combine_directions(link_values, self.forward, self.reverse, self.direction)

    def update(self, link_values: np.ndarray, open_fraction: Optional[np.ndarray] = None) -> None:
        """Recolour the streets from per-link values (and resize them from per-link open fractions)."""
        self.lines.set_array(self.street_values(link_values))
        if self.show_gates and open_fraction is not None:
            # The narrower direction: on a separator the two directions share the width.
            street_open = np.fmin(
                combine_directions(open_fraction, self.forward, self.reverse, "forward"),
                combine_directions(open_fraction, self.forward, self.reverse, "reverse"),
            )
            self.lines.set_linewidths(self.linewidth * (0.3 + 0.7 * np.clip(street_open, 0, 1)))


def open_fraction(series: dict, width: np.ndarray, time_step: int, is_separator: np.ndarray) -> np.ndarray:
    """Share of each link's width that is open: the narrowest gate, or the separator share."""
    gates = np.fmin(series["front_gate_width"][time_step], series["back_gate_width"][time_step])
    separator = series.get("separator_width")
    if separator is not None:
        gates = np.where(is_separator, np.fmin(gates, separator[time_step]), gates)
    return gates / width
