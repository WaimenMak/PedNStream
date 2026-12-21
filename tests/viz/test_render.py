"""NetworkArtist and the per-street combination of the two directions of a link."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pednstream.viz.render import (
    DIRECTION_MODES,
    METRICS,
    NetworkArtist,
    combine_directions,
    is_geographic,
    metric_info,
    streets,
)

# Links: 0 = (1, 2), 1 = (2, 1), 2 = (2, 3) one-way.
VALUES = np.array([1.0, 3.0, 5.0])
FORWARD = np.array([0, 2])
REVERSE = np.array([1, -1])


@pytest.mark.parametrize(
    "mode, expected",
    [("forward", [1, 5]), ("reverse", [3, 5]), ("max", [3, 5]), ("mean", [2, 5]), ("sum", [4, 5])],
)
def test_combine_directions(mode, expected):
    np.testing.assert_allclose(combine_directions(VALUES, FORWARD, REVERSE, mode), expected)


def test_combine_directions_rejects_unknown_mode():
    with pytest.raises(ValueError, match="direction"):
        combine_directions(VALUES, FORWARD, REVERSE, "median")


def test_streets_one_per_two_way_pair(run_data):
    forward, reverse = streets(run_data.layout)
    assert len(forward) == run_data.layout.n_links // 2  # every link of the test network is two-way
    links = run_data.layout.links
    assert all(links[f][0] < links[f][1] for f in forward)
    assert all(tuple(links[r]) == tuple(links[f][::-1]) for f, r in zip(forward, reverse))


def test_metric_defaults():
    assert METRICS["density"].vmax == 8.0
    assert METRICS["speed"].cmap == "RdYlGn"
    assert metric_info("unknown_metric").label == "Unknown metric"


def test_update_recolours_without_new_artists(run_data):
    fig, ax = plt.subplots()
    artist = NetworkArtist(run_data.layout, ax, metric="density", direction="sum", vmin=0, vmax=4)
    n_children = len(ax.get_children())
    for t in (10, 50, 100):
        values = run_data.values("density", t)
        artist.update(values)
        np.testing.assert_allclose(artist.lines.get_array(),
                                   combine_directions(values, artist.forward, artist.reverse, "sum"))
    assert len(ax.get_children()) == n_children
    assert artist.lines.norm.vmin == 0 and artist.lines.norm.vmax == 4


def test_show_gates_scales_line_width(run_data):
    fig, ax = plt.subplots()
    artist = NetworkArtist(run_data.layout, ax, show_gates=True, linewidth=2.0)
    open_fraction = np.ones(run_data.layout.n_links)
    open_fraction[artist.forward[0]] = 0.0  # one direction of the first street closed
    artist.update(run_data.values("density", 0), open_fraction)
    widths = artist.lines.get_linewidths()
    assert widths[0] == pytest.approx(2.0 * 0.3)
    assert widths[1] == pytest.approx(2.0)


def test_rejects_bad_options(run_data):
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="direction"):
        NetworkArtist(run_data.layout, ax, direction="up")
    with pytest.raises(ValueError, match="nodes"):
        NetworkArtist(run_data.layout, ax, nodes="some")


def test_geographic_positions_get_aspect_correction(run_data):
    assert not is_geographic({0: (0, 1000), 1: (10, 0)})
    assert is_geographic({0: (4.35, 52.0), 1: (4.36, 52.01)})
    fig, ax = plt.subplots()
    NetworkArtist(run_data.layout, ax, geographic=True)
    mean_lat = np.mean([p[1] for p in run_data.layout.position_of().values()])
    assert ax.get_aspect() == pytest.approx(1 / np.cos(np.radians(mean_lat)))


def test_all_direction_modes_draw(run_data):
    for mode in DIRECTION_MODES:
        fig, ax = plt.subplots()
        NetworkArtist(run_data.layout, ax, direction=mode).update(run_data.values("density", 50))
