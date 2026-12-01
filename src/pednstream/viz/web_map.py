"""Interactive web map (HTML) of one time step, on OpenStreetMap tiles.

Needs folium, an optional dependency: ``pip install "pednstream[map]"``. Node positions must
be (longitude, latitude).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from pednstream.viz.data import RunData


def _import_folium():
    try:
        import folium
    except ImportError as error:
        raise ImportError('save_web_map needs folium: pip install "pednstream[map]"') from error
    return folium


def save_web_map(
    data: RunData,
    path,
    time_step: Optional[int] = None,
    metric: str = "density",
    *,
    direction: str = "max",
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    linewidth: float = 4.0,
    tiles: str = "cartodbpositron",
) -> Path:
    """Write an HTML map: streets coloured by a metric, with a tooltip per street.

    Args:
        data: simulation results; node positions must be (longitude, latitude).
        path: HTML file to write.
        time_step: step to draw; default the last simulated step.
        metric: metric to draw, as in ``plot_network``.
        direction: combine a street's two directions, as in ``plot_network``.
        cmap: matplotlib colour map name; default per metric.
        vmin: lower end of the colour range; default per metric.
        vmax: upper end of the colour range; default per metric.
        linewidth: line width in pixels.
        tiles: folium map tiles.

    Returns:
        The path written.
    """
    folium = _import_folium()
    from matplotlib import colormaps
    from matplotlib.colors import Normalize, to_hex

    from pednstream.viz.render import combine_directions, is_geographic, metric_info, streets

    layout = data.layout
    positions = layout.position_of()
    if not positions or not is_geographic(positions):
        raise ValueError("save_web_map needs node positions as (longitude, latitude).")
    time_step = data.last_step if time_step is None else time_step
    info = metric_info(metric)
    norm = Normalize(info.vmin if vmin is None else vmin, info.vmax if vmax is None else vmax)
    colours = colormaps[cmap or info.cmap]
    forward, reverse = streets(layout)
    values = combine_directions(data.values(metric, time_step), forward, reverse, direction)

    xy = np.array(list(positions.values()))
    fmap = folium.Map(location=[xy[:, 1].mean(), xy[:, 0].mean()], tiles=tiles, zoom_start=15)
    for k, value in zip(forward.tolist(), values.tolist()):
        u, v = (int(n) for n in layout.links[k])
        (x0, y0), (x1, y1) = positions[u], positions[v]
        folium.PolyLine(
            [(y0, x0), (y1, x1)],
            color=to_hex(colours(norm(value))),
            weight=linewidth,
            opacity=0.9,
            tooltip=f"{u} – {v}: {info.label} {value:.2f} {info.unit}",
        ).add_to(fmap)
    for nodes, colour, label in ((layout.origin_nodes, "blue", "Origin"),
                                 (layout.destination_nodes, "purple", "Destination")):
        for n in nodes:
            x, y = positions[int(n)]
            folium.CircleMarker((y, x), radius=6, color=colour, fill=True, tooltip=f"{label} {n}").add_to(fmap)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(path))
    return path
