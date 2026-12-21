"""Viewer process of ``LiveViewer``: ``python -m pednstream.viz._viewer``.

Reads its settings (connection address, metric, options) as JSON from stdin, connects back
to the simulation, receives the layout once, and then redraws the latest frame from shared
memory at most ``max_fps`` times per second.
"""

from __future__ import annotations

import json
import sys
from multiprocessing.connection import Client

from pednstream.viz.live import NON_INTERACTIVE_BACKENDS, SharedFrame


class ViewerLoop:
    """Draws the latest shared frame; separate from the window so it can be tested.

    Args:
        layout: network layout.
        steps: number of simulation steps (for the title).
        shared: SharedFrame to read.
        metric, options: as for ``NetworkArtist``, plus title and figsize.
        figure: figure to draw into; None creates one.
    """

    def __init__(self, layout, steps: int, shared: SharedFrame, metric: str, options: dict, figure=None):
        import matplotlib.pyplot as plt

        from pednstream.viz.render import NetworkArtist, metric_info

        options = dict(options)
        self.title = options.pop("title", None)
        figsize = options.pop("figsize", (10, 8))
        self.figure = figure if figure is not None else plt.figure(figsize=figsize)
        ax = self.figure.add_subplot()
        self.artist = NetworkArtist(layout, ax, metric=metric, **options)
        self.heading = ax.set_title(self.title or "Waiting for the simulation...")
        self.label = metric_info(metric).label
        self.steps = steps
        self.shared = shared
        self.sequence = 0
        self.shown = []  # time steps drawn
        self.finished = False

    def poll(self, disconnected: bool = False) -> bool:
        """Draw the latest frame if there is a new one. Returns False once the run has ended.

        Args:
            disconnected: the simulation process is gone (ends the view).
        """
        finished = self.shared.finished or disconnected  # read before the frame: it is the last one
        frame = self.shared.read(self.sequence)
        if frame is not None:
            self.sequence, time_step, values, gates = frame
            self.artist.update(values, gates)
            self.heading.set_text(self.title or f"{self.label}, step {time_step} of {self.steps}")
            self.shown.append(time_step)
        if finished and not self.finished:
            self.finished = True
            self.heading.set_text(self.heading.get_text() + " (finished)")
        if frame is not None or self.finished:
            self.figure.canvas.draw_idle()
        return not self.finished


def _disconnected(connection) -> bool:
    """True once the simulation closed the connection (or its process ended)."""
    try:
        if connection.poll(0):
            connection.recv()
        return False
    except (EOFError, OSError):
        return True


def main() -> None:
    settings = json.loads(sys.stdin.read())
    address = settings["address"]
    connection = Client(tuple(address) if isinstance(address, list) else address,
                        authkey=bytes.fromhex(settings["authkey"]))
    try:
        import matplotlib
        import matplotlib.pyplot as plt

        backend = matplotlib.get_backend()
        if backend.lower() in NON_INTERACTIVE_BACKENDS:
            connection.send(("error", f"LiveViewer needs a display, but matplotlib uses the "
                                      f"non-interactive '{backend}' backend (headless system?). "
                                      "Save plots after the run instead."))
            return
    except Exception as error:  # report any start-up failure to the simulation process
        connection.send(("error", f"The live viewer could not start: {error!r}"))
        return
    connection.send(("ready",))

    try:
        _, layout, steps, shared_name, n_links = connection.recv()  # blocks until the first step
    except (EOFError, OSError):
        return  # closed before the simulation ran
    shared = SharedFrame(n_links, name=shared_name)
    connection.send(("attached",))

    loop = ViewerLoop(layout, steps, shared, settings["metric"], settings["options"])
    loop.figure.canvas.manager.set_window_title("PedNStream live view")
    # Drive the window ourselves (as plt.pause does) rather than with a timer inside plt.show():
    # closing the window, by the user or at the end of the run, then ends the loop at once.
    interval = 1.0 / settings["max_fps"]
    plt.show(block=False)
    running = True
    while plt.fignum_exists(loop.figure.number):
        if running and not loop.poll(disconnected=_disconnected(connection)):
            running = False
            if not settings["keep_open"]:
                plt.close(loop.figure)
                break
        loop.figure.canvas.start_event_loop(interval)
    shared.close()


if __name__ == "__main__":
    main()
