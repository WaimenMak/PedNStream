"""Live view: observer hook, shared frame, viewer loop, and the viewer process."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

import pednstream as ps
from pednstream.viz import live
from pednstream.viz._viewer import ViewerLoop
from pednstream.viz.data import NetworkLayout
from pednstream.viz.live import LiveViewer, SharedFrame
from pednstream.viz.render import combine_directions

ARRAYS = ("density", "inflow", "outflow", "num_pedestrians", "speed", "link_flow", "travel_time")


def link_arrays(simulation):
    return {key: {name: getattr(link, name).copy() for name in ARRAYS}
            for key, link in simulation.network.links.items()}


# ---------------------------------------------------------------------- observer hook
def test_observer_called_after_every_step(make_simulation):
    simulation = make_simulation(20)
    calls = []
    simulation.add_observer(lambda sim, t: calls.append((sim, t)))
    simulation.run()
    assert [t for _, t in calls] == list(range(1, 21))
    assert all(sim is simulation for sim, _ in calls)


def test_remove_observer(make_simulation):
    simulation = make_simulation(10)
    calls = []

    def observer(sim, t):
        calls.append(t)

    simulation.add_observer(observer)
    simulation.run(until=3)
    simulation.remove_observer(observer)
    simulation.run()
    assert calls == [1, 2, 3]


def test_observer_must_be_callable(make_simulation):
    with pytest.raises(TypeError):
        make_simulation(5).add_observer("not callable")


class FakeConnection:
    """Stands in for the viewer process: accepts the layout and attaches to the shared frame."""

    def __init__(self):
        self.sent = []
        self.reader = None

    def send(self, message):
        self.sent.append(message)
        if message[0] == "layout":
            self.reader = SharedFrame(message[4], name=message[3])

    def poll(self, timeout=0):
        return True

    def recv(self):
        return ("attached",)

    def close(self):
        pass


class FakeProcess:
    def poll(self):
        return None  # still running

    def wait(self):
        return 0


def started_viewer(**options):
    viewer = LiveViewer(**options)
    viewer._process, viewer._connection = FakeProcess(), FakeConnection()
    return viewer


def test_live_viewer_publishes_frames_without_changing_results(make_simulation):
    reference = make_simulation(40)
    reference.run()
    simulation = make_simulation(40)
    viewer = started_viewer(metric="density", every=10, show_gates=True)
    connection = viewer._connection
    simulation.add_observer(viewer)
    simulation.run()

    layout_message = connection.sent[0]
    assert layout_message[0] == "layout" and isinstance(layout_message[1], NetworkLayout)
    assert layout_message[2] == 40
    assert viewer.frames == 4  # steps 10, 20, 30, 40
    _, time_step, values, gates = connection.reader.read(0)
    assert time_step == 40
    expected = [link.density[40] for link in simulation.network.links.values()]
    np.testing.assert_allclose(values, expected, rtol=1e-6)
    assert np.all((gates >= 0) & (gates <= 1))
    assert link_arrays(simulation).keys() == link_arrays(reference).keys()
    for key, arrays in link_arrays(simulation).items():  # same seed, same process: identical
        for name, values in arrays.items():
            np.testing.assert_array_equal(values, link_arrays(reference)[key][name])
    viewer.close()
    assert connection.reader.finished
    connection.reader.close()


def test_live_viewer_stops_sending_when_window_closed(make_simulation):
    simulation = make_simulation(20)
    viewer = started_viewer(every=1)
    simulation.add_observer(viewer)
    simulation.run(until=5)
    viewer._process.poll = lambda: 0  # the user closed the window
    simulation.run()
    assert viewer.frames == 5 and simulation.time_step == 20
    viewer.close()
    viewer._connection = None


def test_live_viewer_must_be_started(make_simulation):
    simulation = make_simulation(5)
    simulation.add_observer(LiveViewer())
    with pytest.raises(RuntimeError, match="with LiveViewer"):
        simulation.run()


@pytest.mark.parametrize("options, error", [
    ({"every": 0}, ValueError), ({"max_fps": 0}, ValueError), ({"cmap": object()}, TypeError),
])
def test_live_viewer_rejects_bad_settings(options, error):
    with pytest.raises(error):
        LiveViewer(**options)


# ---------------------------------------------------------------------- shared frame
def test_shared_frame_round_trip():
    writer = SharedFrame(3)
    reader = SharedFrame(3, name=writer.name)
    assert reader.read(0) is None  # nothing written yet
    writer.write(7, np.array([1, 2, 3]), np.array([1.0, 0.5, 0.0]))
    sequence, time_step, values, gates = reader.read(0)
    assert time_step == 7 and values.tolist() == [1, 2, 3] and gates.tolist() == [1.0, 0.5, 0.0]
    assert reader.read(sequence) is None  # no newer frame
    writer.write(8, np.array([4, 5, 6]))
    assert reader.read(sequence)[1] == 8
    assert not reader.finished
    writer.finish()
    assert reader.finished
    reader.close()
    writer.close()


def test_shared_frame_skips_half_written_frame():
    writer = SharedFrame(2)
    writer._header[0] = 1  # a write in progress
    assert writer.read(0) is None
    writer.close()


# ---------------------------------------------------------------------- viewer loop
def test_viewer_loop_draws_latest_frame_until_finished(run_data):
    writer = SharedFrame(run_data.layout.n_links)
    reader = SharedFrame(run_data.layout.n_links, name=writer.name)
    loop = ViewerLoop(run_data.layout, run_data.last_step, reader, "density",
                      {"direction": "sum", "title": None, "figsize": [4, 3]}, figure=plt.figure())
    assert loop.poll() and loop.shown == []
    for t in (10, 20, 30):  # the viewer only sees the latest
        writer.write(t, run_data.values("density", t))
    assert loop.poll() and loop.shown == [30]
    expected = combine_directions(run_data.values("density", 30), loop.artist.forward, loop.artist.reverse, "sum")
    np.testing.assert_allclose(loop.artist.lines.get_array(), expected, rtol=1e-6)
    writer.write(40, run_data.values("density", 40))
    writer.finish()
    assert not loop.poll()  # the last frame is drawn, then the view ends
    assert loop.shown == [30, 40] and "finished" in loop.heading.get_text()
    reader.close()
    writer.close()


def test_viewer_loop_ends_when_simulation_disconnects(run_data):
    writer = SharedFrame(run_data.layout.n_links)
    loop = ViewerLoop(run_data.layout, 10, SharedFrame(run_data.layout.n_links, name=writer.name),
                      "density", {}, figure=plt.figure())
    assert not loop.poll(disconnected=True)
    loop.shared.close()
    writer.close()


# ---------------------------------------------------------------------- viewer process
def test_no_display_raises_before_starting(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    with pytest.raises(RuntimeError, match="needs a display"):
        LiveViewer().start()


def test_viewer_process_reports_missing_display(monkeypatch):
    """Start a real viewer process; with a non-interactive backend it refuses cleanly."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr(live, "display_available", lambda: True)  # skip the early check
    viewer = LiveViewer()
    with pytest.raises(RuntimeError, match="non-interactive"):
        viewer.start()
    assert viewer._process.wait(timeout=10) == 0


def test_options_are_sent_as_json():
    viewer = LiveViewer(direction="mean", vmax=3, figsize=[5, 4], nodes="all")
    assert json.loads(json.dumps(viewer.options)) == {"direction": "mean", "vmax": 3, "figsize": [5, 4], "nodes": "all"}


def test_viz_is_lazy_and_light():
    """ps.viz is importable without loading matplotlib."""
    import subprocess
    import sys

    code = "import sys, pednstream as ps; ps.viz.RunData; ps.viz.LiveViewer; print('matplotlib' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"
    assert callable(ps.viz.plot_network)
