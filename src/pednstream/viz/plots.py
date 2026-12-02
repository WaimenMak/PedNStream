"""Plots and animations of simulation results.

Every function takes ``RunData`` (from ``RunData.from_simulation`` or ``RunData.load``) and
returns the figure (or animation). Nothing is displayed unless ``show=True``; ``save=`` writes
a file whose type follows its extension (.png, .svg, .pdf; animations: .gif, .html, .mp4).
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.collections import LineCollection

from pednstream.viz.data import RunData
from pednstream.viz.render import NetworkArtist, metric_info, node_positions, open_fraction, style_axes

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]
NON_INTERACTIVE_BACKENDS = {"agg", "pdf", "ps", "svg", "pgf", "cairo", "template"}


def has_display() -> bool:
    """True when matplotlib can open windows (or render inline in Jupyter)."""
    return matplotlib.get_backend().lower() not in NON_INTERACTIVE_BACKENDS


def require_display(what: str = "show=True") -> None:
    """Raise a clear error when ``what`` needs a display and there is none."""
    if not has_display():
        raise RuntimeError(
            f"{what} needs a display, but matplotlib is using the non-interactive "
            f"'{matplotlib.get_backend()}' backend (e.g. a headless system). "
            "Use save=<file> instead."
        )


def _finish(fig, show: bool, save: Optional[PathLike], dpi: int):
    if save is not None:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight")
    if show:
        require_display()
        plt.show()
    return fig


def _new_axes(ax, figsize):
    if ax is not None:
        return ax.figure, ax
    return plt.subplots(figsize=figsize)


def _color_range(data: RunData, metric: str, steps: Sequence[int], vmin, vmax, direction: str):
    """Explicit values, "auto" (data range over the shown steps), or the metric's default."""
    info = metric_info(metric)
    if "auto" in (vmin, vmax):
        values = data.series[metric][list(steps)]
        lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
        if direction == "sum":
            hi *= 2
        vmin = lo if vmin == "auto" else vmin
        vmax = (hi if hi > lo else lo + 1) if vmax == "auto" else vmax
    return (info.vmin if vmin is None else vmin), (info.vmax if vmax is None else vmax)


def _time_label(data: RunData, time_step: int) -> str:
    seconds = time_step * data.layout.unit_time
    return f"step {time_step} ({seconds / 60:.0f} min)" if seconds >= 60 else f"step {time_step} ({seconds:.0f} s)"


def plot_network(
    data: RunData,
    time_step: Optional[int] = None,
    metric: str = "density",
    *,
    direction: str = "max",
    cmap: Optional[str] = None,
    vmin=None,
    vmax=None,
    nodes: str = "od",
    labels: bool = False,
    show_gates: bool = False,
    linewidth: float = 2.5,
    title: Optional[str] = None,
    colorbar: bool = True,
    legend: bool = True,
    figsize=(10, 8),
    ax=None,
    show: bool = False,
    save: Optional[PathLike] = None,
    dpi: int = 150,
):
    """Map of one metric on every street at one time step.

    Args:
        data: simulation results.
        time_step: step to draw; default the last simulated step.
        metric: "density", "link_flow", "speed", "num_pedestrians", "inflow", "outflow", ...
        direction: combine a street's two directions: "forward", "reverse", "max", "mean", "sum".
        cmap: matplotlib colour map name; default per metric.
        vmin: lower end of the colour range: a number, "auto" (data), or None (metric default).
        vmax: upper end of the colour range: a number, "auto" (data), or None (metric default).
        nodes: mark "od" nodes, "all" nodes, or "none".
        labels: write node ids.
        show_gates: draw streets thinner where gates or separators narrow them.
        linewidth: line width of a fully open street.
        title: figure title; default metric and time.
        colorbar: add a colour bar.
        legend: add a legend of the node markers.
        figsize: figure size in inches.
        ax: draw into existing axes instead of a new figure.
        show: display the figure (needs a display).
        save: file to write; the type follows the extension.
        dpi: resolution of the saved file.

    Returns:
        The matplotlib figure.
    """
    time_step = data.last_step if time_step is None else time_step
    vmin, vmax = _color_range(data, metric, [time_step], vmin, vmax, direction)
    fig, ax = _new_axes(ax, figsize)
    artist = NetworkArtist(
        data.layout, ax, metric=metric, direction=direction, cmap=cmap, vmin=vmin, vmax=vmax,
        nodes=nodes, labels=labels, show_gates=show_gates, linewidth=linewidth,
        colorbar=colorbar, legend=legend,
    )
    artist.update(data.values(metric, time_step), _open(data, time_step) if show_gates else None)
    ax.set_title(title if title is not None else f"{metric_info(metric).label}, {_time_label(data, time_step)}")
    return _finish(fig, show, save, dpi)


def _open(data: RunData, time_step: int):
    layout = data.layout
    return open_fraction(data.series, layout.width, time_step, layout.is_separator)


def plot_od_paths(
    data: RunData,
    od_pairs: Optional[Iterable[tuple]] = None,
    *,
    max_paths: Optional[int] = None,
    cmap: str = "tab20",
    linewidth: float = 2.0,
    alpha: float = 0.7,
    legend: Optional[bool] = None,
    labels: bool = False,
    title: str = "OD paths",
    figsize=(10, 8),
    ax=None,
    show: bool = False,
    save: Optional[PathLike] = None,
    dpi: int = 150,
):
    """The routes found for each OD pair, one colour per pair, over the street network.

    Args:
        data: simulation results.
        od_pairs: pairs (origin, destination) to draw; default all.
        max_paths: draw at most this many paths per pair.
        cmap: colour map for the pairs.
        linewidth: line width of the paths.
        alpha: opacity of the paths.
        legend: list the pairs; default only when there are at most 20.
        labels: write the ids of origins and destinations.
        title: figure title.
        figsize: figure size in inches.
        ax: draw into existing axes instead of a new figure.
        show: display the figure (needs a display).
        save: file to write; the type follows the extension.
        dpi: resolution of the saved file.
    """
    layout = data.layout
    pairs = list(layout.od_paths) if od_pairs is None else [tuple(p) for p in od_pairs]
    missing = [p for p in pairs if p not in layout.od_paths]
    if missing:
        raise KeyError(f"No paths for OD pairs {missing}")
    positions = node_positions(layout)
    fig, ax = _new_axes(ax, figsize)
    base = [(positions[int(u)], positions[int(v)]) for u, v in layout.links.tolist()]
    ax.add_collection(LineCollection(base, colors="lightgrey", linewidths=1.0, zorder=1))
    colours = plt.get_cmap(cmap)
    handles = []
    for i, pair in enumerate(pairs):
        paths = layout.od_paths[pair][:max_paths]
        segments = [(positions[a], positions[b]) for path in paths for a, b in zip(path[:-1], path[1:])]
        colour = colours(i % colours.N)
        lines = LineCollection(segments, colors=[colour], linewidths=linewidth, alpha=alpha, zorder=2,
                               label=f"{pair[0]} → {pair[1]}")
        ax.add_collection(lines)
        handles.append(lines)
    od = sorted(set(layout.origin_nodes) | set(layout.destination_nodes))
    ax.scatter([positions[n][0] for n in od], [positions[n][1] for n in od], s=40, c="black", zorder=3)
    if labels:
        for n in od:
            ax.annotate(str(n), positions[n], fontsize=8, xytext=(3, 3), textcoords="offset points")
    style_axes(ax, positions)
    if legend or (legend is None and len(handles) <= 20):
        ax.legend(handles=handles, title="OD pairs", loc="upper right", fontsize=8)
    ax.set_title(title)
    return _finish(fig, show, save, dpi)


def plot_link_series(
    data: RunData,
    links: Optional[Iterable[tuple]] = None,
    metrics: Sequence[str] = ("density", "link_flow", "speed"),
    *,
    figsize=None,
    show: bool = False,
    save: Optional[PathLike] = None,
    dpi: int = 150,
):
    """Time series of metrics on selected links, one panel per metric.

    Args:
        data: simulation results.
        links: links (u, v) to plot; default the 3 links with the most pedestrians.
        metrics: metrics to plot, one panel each.
        figsize: figure size in inches; default grows with the number of metrics.
        show: display the figure (needs a display).
        save: file to write; the type follows the extension.
        dpi: resolution of the saved file.
    """
    if links is None:
        busiest = np.argsort(data.series["num_pedestrians"].max(axis=0))[::-1][:3]
        links = [tuple(data.layout.links[k]) for k in busiest]
    links = [tuple(int(x) for x in link) for link in links]
    fig, axes = plt.subplots(len(metrics), 1, sharex=True, squeeze=False,
                             figsize=figsize or (10, 2.5 * len(metrics)))
    steps = np.arange(data.last_step + 1)
    for ax, metric in zip(axes[:, 0], metrics):
        for link in links:
            ax.plot(steps, data.link_series(metric, link), label=f"{link[0]} → {link[1]}")
        ax.set_ylabel(metric_info(metric).title)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    axes[-1, 0].set_xlabel(f"Time step ({data.layout.unit_time:g} s)")
    return _finish(fig, show, save, dpi)


def plot_totals(
    data: RunData,
    *,
    figsize=(10, 4),
    ax=None,
    show: bool = False,
    save: Optional[PathLike] = None,
    dpi: int = 150,
):
    """People entered, arrived and on the network over time.

    Args:
        data: simulation results.
        figsize: figure size in inches.
        ax: draw into existing axes instead of a new figure.
        show: display the figure (needs a display).
        save: file to write; the type follows the extension.
        dpi: resolution of the saved file.
    """
    fig, ax = _new_axes(ax, figsize)
    steps = np.arange(data.last_step + 1)
    if data.entered is not None:
        ax.plot(steps, data.entered.sum(axis=1), label="Entered")
    if data.arrived is not None:
        ax.plot(steps, data.arrived.sum(axis=1), label="Arrived")
    ax.plot(steps, data.total_on_network(), label="On the network")
    ax.set_xlabel(f"Time step ({data.layout.unit_time:g} s)")
    ax.set_ylabel("Pedestrians")
    ax.grid(alpha=0.3)
    ax.legend()
    return _finish(fig, show, save, dpi)


def animate_network(
    data: RunData,
    metric: str = "density",
    *,
    start: int = 0,
    end: Optional[int] = None,
    every: int = 1,
    fps: float = 10,
    direction: str = "max",
    cmap: Optional[str] = None,
    vmin=None,
    vmax=None,
    nodes: str = "od",
    labels: bool = False,
    show_gates: bool = False,
    linewidth: float = 2.5,
    title: Optional[str] = None,
    colorbar: bool = True,
    legend: bool = True,
    figsize=(10, 8),
    show: bool = False,
    save: Optional[PathLike] = None,
    dpi: int = 100,
):
    """Animation of one metric over time.

    The frame rate is set by ``every`` (which steps become frames) and ``fps`` (how fast
    they play): the animation lasts ceil((end - start + 1) / every) / fps seconds. A lower
    ``fps`` plays slower; a higher ``every`` gives fewer frames, a smaller file and faster
    saving.

    Args:
        data: simulation results.
        metric: metric to animate, as in ``plot_network``.
        start: first time step.
        end: last time step; default the last simulated step.
        every: draw every n-th time step (1 = every step).
        fps: frames per second, for the window and the saved file.
        direction: combine a street's two directions, as in ``plot_network``.
        cmap: matplotlib colour map name; default per metric.
        vmin: lower end of the colour range: a number, "auto" (data), or None (metric default).
        vmax: upper end of the colour range: a number, "auto" (data), or None (metric default).
        nodes: mark "od" nodes, "all" nodes, or "none".
        labels: write node ids.
        show_gates: draw streets thinner where gates or separators narrow them.
        linewidth: line width of a fully open street.
        title: fixed title; default metric and time of each frame.
        colorbar: add a colour bar.
        legend: add a legend of the node markers.
        figsize: figure size in inches.
        show: play the animation in a window (needs a display).
        save: .gif (Pillow), .html (self-contained, also for Jupyter) or .mp4 (needs ffmpeg).
        dpi: resolution of the saved frames.

    Returns:
        The ``matplotlib.animation.FuncAnimation``; keep a reference while it is shown.
    """
    end = data.last_step if end is None else end
    if not fps > 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if int(every) != every or every < 1:
        raise ValueError(f"every must be an integer >= 1, got {every}")
    if not 0 <= start <= end <= data.last_step:
        raise ValueError(f"need 0 <= start <= end <= {data.last_step}, got start={start}, end={end}")
    if save is not None and Path(save).suffix.lower() not in (".gif", ".html", ".mp4"):
        raise ValueError(f"save must end in .gif, .html or .mp4, got {save}")
    if save is not None and Path(save).suffix.lower() == ".mp4" and not animation.writers.is_available("ffmpeg"):
        raise RuntimeError("Saving .mp4 needs ffmpeg, which is not installed. Save as .gif or .html instead.")
    frames = list(range(start, end + 1, int(every)))
    vmin, vmax = _color_range(data, metric, frames, vmin, vmax, direction)

    fig, ax = plt.subplots(figsize=figsize)
    artist = NetworkArtist(
        data.layout, ax, metric=metric, direction=direction, cmap=cmap, vmin=vmin, vmax=vmax,
        nodes=nodes, labels=labels, show_gates=show_gates, linewidth=linewidth,
        colorbar=colorbar, legend=legend,
    )
    label = metric_info(metric).label
    heading = ax.set_title("")

    def draw(time_step):
        artist.update(data.values(metric, time_step), _open(data, time_step) if show_gates else None)
        heading.set_text(title if title is not None else f"{label}, {_time_label(data, time_step)}")
        return artist.lines, heading

    anim = animation.FuncAnimation(fig, draw, frames=frames, interval=1000 / fps, blit=False, repeat=True)
    if save is not None:
        _save_animation(anim, Path(save), fps, dpi)
    if show:
        require_display()
        plt.show()
    return anim


def _save_animation(anim, path: Path, fps: float, dpi: int) -> None:
    start = time.perf_counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".gif":
        anim.save(path, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    elif suffix == ".html":
        path.write_text(anim.to_jshtml(fps=fps))
    else:  # .mp4 (ffmpeg checked before drawing)
        anim.save(path, writer=animation.FFMpegWriter(fps=fps), dpi=dpi)
    logger.info("Animation saved to %s in %.1f s", path, time.perf_counter() - start)


def frame_count(start: int, end: int, every: int) -> int:
    """Number of frames ``animate_network`` draws for these settings."""
    return math.ceil((end - start + 1) / every)
