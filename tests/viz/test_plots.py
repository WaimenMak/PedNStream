"""Plots and animations: return figures, save by extension, and honour the frame rate."""

import re

import matplotlib.pyplot as plt
import pytest
from matplotlib import animation
from PIL import Image

import pednstream as ps
from pednstream.viz.plots import frame_count

# Some tests build animations only to inspect them, without rendering.
pytestmark = pytest.mark.filterwarnings("ignore:Animation was deleted without rendering")


@pytest.mark.parametrize("suffix", [".png", ".svg"])
def test_plot_network_saves(run_data, tmp_path, suffix):
    path = tmp_path / f"network{suffix}"
    fig = ps.viz.plot_network(run_data, 50, metric="speed", nodes="all", labels=True, show_gates=True, save=path)
    assert isinstance(fig, plt.Figure)
    assert path.stat().st_size > 0


def test_plot_network_options(run_data):
    fig = ps.viz.plot_network(run_data, 50, cmap="viridis", vmin=0, vmax="auto", title="Mine",
                              colorbar=False, legend=False)
    ax = fig.axes[0]
    assert ax.get_title() == "Mine"
    lines = ax.collections[0]
    assert lines.cmap.name == "viridis"
    assert lines.norm.vmax == pytest.approx(max(float(run_data.values("density", 50).max()), 1.0))


def test_plot_network_into_given_axes(run_data):
    fig, axes = plt.subplots(1, 2)
    assert ps.viz.plot_network(run_data, 10, ax=axes[1]) is fig
    assert axes[1].collections and not axes[0].collections


def test_other_plots_save(run_data, tmp_path):
    for name, function in [("od", ps.viz.plot_od_paths), ("links", ps.viz.plot_link_series),
                           ("totals", ps.viz.plot_totals)]:
        path = tmp_path / f"{name}.png"
        assert isinstance(function(run_data, save=path), plt.Figure)
        assert path.exists()


def test_plot_od_paths_unknown_pair(run_data):
    with pytest.raises(KeyError):
        ps.viz.plot_od_paths(run_data, od_pairs=[(3, 0)])


def test_plot_link_series_selected_links(run_data):
    fig = ps.viz.plot_link_series(run_data, links=[(0, 1), (1, 3)], metrics=("density",))
    assert len(fig.axes) == 1 and len(fig.axes[0].lines) == 2


def test_show_without_display_raises(run_data):
    with pytest.raises(RuntimeError, match="save="):
        ps.viz.plot_network(run_data, show=True)


def test_gif_frame_rate_and_count(run_data, tmp_path):
    path = tmp_path / "density.gif"
    ps.viz.animate_network(run_data, every=10, fps=5, save=path)
    with Image.open(path) as gif:
        assert gif.n_frames == frame_count(0, run_data.last_step, 10) == 11
        assert gif.info["duration"] == 200  # 1000 ms / 5 fps


def test_animation_interval_follows_fps(run_data):
    anim = ps.viz.animate_network(run_data, start=10, end=40, every=10, fps=4)
    assert isinstance(anim, animation.FuncAnimation)
    assert anim._interval == 250


def test_html_animation_frame_rate(run_data, tmp_path):
    path = tmp_path / "density.html"
    ps.viz.animate_network(run_data, every=25, fps=8, save=path)
    html = path.read_text()
    assert re.search(r"Animation\(frames,\s*img_id,\s*slider_id,\s*125(\.0)?,", html)  # ms per frame


def test_animation_frames_reuse_artists(run_data):
    anim = ps.viz.animate_network(run_data, every=20)
    ax = anim._fig.axes[0]
    n_children = len(ax.get_children())
    for t in range(0, run_data.last_step + 1, 20):
        anim._func(t)
    assert len(ax.get_children()) == n_children


@pytest.mark.parametrize("options, message", [
    ({"fps": 0}, "fps"), ({"fps": -1}, "fps"), ({"every": 0}, "every"), ({"every": 1.5}, "every"),
    ({"start": 50, "end": 10}, "start"), ({"save": "x.avi"}, ".gif"),
])
def test_animation_rejects_bad_settings(run_data, options, message):
    with pytest.raises(ValueError, match=message):
        ps.viz.animate_network(run_data, **options)


def test_mp4_without_ffmpeg_suggests_gif(run_data, tmp_path):
    if animation.writers.is_available("ffmpeg"):
        pytest.skip("ffmpeg is installed")
    with pytest.raises(RuntimeError, match=".gif"):
        ps.viz.animate_network(run_data, every=50, save=tmp_path / "x.mp4")


def test_web_map_needs_folium_or_geographic_positions(run_data, tmp_path):
    try:
        import folium  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pednstream\\[map\\]"):
            ps.viz.save_web_map(run_data, tmp_path / "map.html")
    else:
        with pytest.raises(ValueError, match="longitude"):
            ps.viz.save_web_map(run_data, tmp_path / "map.html")


def test_plotting_works_headless(tmp_path):
    """A process without a display (and no backend chosen) can still save plots."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "MPLBACKEND")}
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    code = (
        "import numpy as np, pednstream as ps\n"
        "from pednstream.viz.data import NetworkLayout, RunData\n"
        "layout = NetworkLayout(node_ids=np.array([0, 1]), positions=np.array([[0., 0.], [1., 0.]]),\n"
        "    links=np.array([[0, 1], [1, 0]]), reverse=np.array([1, 0]), width=np.ones(2), length=np.ones(2),\n"
        "    is_separator=np.zeros(2, bool), origin_nodes=(0,), destination_nodes=(1,))\n"
        "data = RunData(layout=layout, series={'density': np.ones((3, 2), np.float32)}, last_step=2)\n"
        f"ps.viz.plot_network(data, 1, save={str(tmp_path / 'x.png')!r})\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env, capture_output=True)
    assert (tmp_path / "x.png").exists()
