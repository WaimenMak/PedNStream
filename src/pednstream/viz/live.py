"""Live view of a running simulation, drawn by a separate process.

    with pednstream.viz.LiveViewer(metric="density", every=5) as viewer:
        simulation.add_observer(viewer)
        simulation.run()

How it stays out of the simulation's way:
- The viewer is a fresh Python process (``python -m pednstream.viz._viewer``), so scripts need
  no ``if __name__ == "__main__":`` guard and Jupyter works too.
- The network layout is sent once, at the first step. After that the simulation only copies
  the latest frame (one value per link) into shared memory every ``every`` steps: no thread,
  no queue, never waiting. The viewer redraws at most ``max_fps`` times per second from the
  latest frame, so frames it has no time for are skipped.
- No plotting library is imported in the simulation's process.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from multiprocessing import resource_tracker
from multiprocessing.connection import Listener
from multiprocessing.shared_memory import SharedMemory
from typing import Optional

import numpy as np

from pednstream.viz.data import NetworkLayout

logger = logging.getLogger(__name__)

NON_INTERACTIVE_BACKENDS = {"agg", "pdf", "ps", "svg", "pgf", "cairo", "template"}


def display_available() -> bool:
    """Best guess, without importing matplotlib, whether a window can be opened."""
    backend = os.environ.get("MPLBACKEND", "").lower()
    if backend.startswith("module://"):
        return True
    if backend in NON_INTERACTIVE_BACKENDS:
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True  # macOS and Windows always have a window system


class SharedFrame:
    """The latest frame, in shared memory: written by the simulation, read by the viewer.

    Layout of the block: int64 header (sequence number, time step, finished flag), then the
    per-link values and the per-link open fractions (float32). The sequence number is odd
    while a frame is being written, so the reader skips half-written frames.

    Args:
        n_links: number of links.
        name: name of an existing block to attach to; None creates a new block.
    """

    _HEADER = 3

    def __init__(self, n_links: int, name: Optional[str] = None):
        """Create a new block, or attach to the block called ``name``."""
        size = 8 * self._HEADER + 2 * 4 * max(n_links, 1)
        self.owner = name is None
        if self.owner:
            self.memory = SharedMemory(create=True, size=size)
        elif sys.version_info >= (3, 13):
            self.memory = SharedMemory(name=name, track=False)
        else:  # attach without letting this process's resource tracker delete the block
            self.memory = SharedMemory(name=name)
            resource_tracker.unregister(self.memory._name, "shared_memory")
        buffer = self.memory.buf
        self._header = np.ndarray((self._HEADER,), dtype=np.int64, buffer=buffer)
        self._values = np.ndarray((n_links,), dtype=np.float32, buffer=buffer, offset=8 * self._HEADER)
        self._gates = np.ndarray((n_links,), dtype=np.float32, buffer=buffer,
                                 offset=8 * self._HEADER + 4 * n_links)
        if self.owner:
            self._header[:] = 0
            self._gates[:] = 1.0

    @property
    def name(self) -> str:
        """Name of the shared memory block, to attach to it from another process."""
        return self.memory.name

    @property
    def finished(self) -> bool:
        """The simulation has ended."""
        return bool(self._header[2])

    def write(self, time_step: int, values: np.ndarray, gates: Optional[np.ndarray] = None) -> None:
        """Publish the frame of one time step."""
        self._header[0] += 1  # odd: writing
        self._header[1] = time_step
        self._values[:] = values
        if gates is not None:
            self._gates[:] = gates
        self._header[0] += 1

    def finish(self) -> None:
        """Mark the end of the simulation."""
        self._header[2] = 1

    def read(self, last_sequence: int):
        """(sequence, time step, values, open fractions) if a newer complete frame exists, else None."""
        sequence = int(self._header[0])
        if sequence == last_sequence or sequence % 2:
            return None
        time_step = int(self._header[1])
        values, gates = self._values.copy(), self._gates.copy()
        if int(self._header[0]) != sequence:  # overwritten while copying
            return None
        return sequence, time_step, values, gates

    def close(self) -> None:
        """Detach from the block; the creating process also deletes it."""
        del self._header, self._values, self._gates  # release views before closing the block
        self.memory.close()
        if self.owner:
            self.memory.unlink()


class LiveViewer:
    """Observer that shows a metric on the network while the simulation runs.

    Args:
        metric: link metric to show ("density", "link_flow", "speed", "num_pedestrians", ...).
        every: update the view every n-th time step (and always at the last step).
        max_fps: the window redraws at most this many times per second, from the latest step;
            steps in between are skipped.
        keep_open: keep the window open after the run until the user closes it; False
            closes it when the run ends.
        startup_timeout: seconds to wait for the viewer process to start.
        **options: drawing options of ``NetworkArtist`` (direction, cmap, vmin, vmax, nodes,
            labels, show_gates, linewidth), plus figsize and title. Plain values only
            (names, numbers, lists), since they are sent to the viewer process.

    Attributes:
        frames: frames written for the viewer.
    """

    def __init__(
        self,
        metric: str = "density",
        every: int = 5,
        max_fps: float = 10,
        keep_open: bool = True,
        startup_timeout: float = 60.0,
        **options,
    ):
        """Configure the viewer; it starts with ``start()`` or a ``with`` block."""
        if int(every) != every or every < 1:
            raise ValueError(f"every must be an integer >= 1, got {every}")
        if not max_fps > 0:
            raise ValueError(f"max_fps must be positive, got {max_fps}")
        try:
            json.dumps(options)
        except TypeError as error:
            raise TypeError(f"LiveViewer options must be plain values (names, numbers, lists): {error}") from None
        self.metric = metric
        self.every = int(every)
        self.max_fps = max_fps
        self.keep_open = keep_open
        self.startup_timeout = startup_timeout
        self.options = options
        self.frames = 0
        self._process = None
        self._connection = None
        self._shared: Optional[SharedFrame] = None
        self._links = None
        self._show_gates = bool(options.get("show_gates"))

    # ------------------------------------------------------------------ lifecycle
    @property
    def running(self) -> bool:
        """The viewer process is running (False once its window is closed)."""
        return self._process is not None and self._process.poll() is None

    def start(self) -> "LiveViewer":
        """Start the viewer process (``with LiveViewer(...)`` does this)."""
        if not display_available():
            raise RuntimeError(
                "LiveViewer needs a display, and none is available (headless system?). "
                "Run without it and save plots after the run, e.g. "
                "pednstream.viz.animate_network(data, save='run.gif')."
            )
        authkey = secrets.token_bytes(16)
        listener = Listener(authkey=authkey)
        settings = {
            "address": listener.address,
            "authkey": authkey.hex(),
            "metric": self.metric,
            "max_fps": self.max_fps,
            "keep_open": self.keep_open,
            "options": self.options,
        }
        # No stdout/stderr: the window may outlive this process and must not hold its pipes
        # (e.g. `python run.py | tee log` would wait for the window). Start-up errors come
        # back through the connection.
        self._process = subprocess.Popen(
            [sys.executable, "-m", "pednstream.viz._viewer"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self._process.stdin.write(json.dumps(settings).encode())
        self._process.stdin.close()

        # Wait for the viewer to connect, unless it exits first.
        accepted = []
        acceptor = threading.Thread(target=lambda: accepted.append(listener.accept()), daemon=True)
        acceptor.start()
        deadline = time.monotonic() + self.startup_timeout
        while acceptor.is_alive() and self._process.poll() is None and time.monotonic() < deadline:
            acceptor.join(0.1)
        listener.close()
        if not accepted or not accepted[0].poll(max(0.0, deadline - time.monotonic())):
            self._process.kill()
            raise RuntimeError("The live viewer process did not start.")
        self._connection = accepted[0]
        status = self._connection.recv()
        if status[0] == "error":
            self._process.wait()
            raise RuntimeError(status[1])
        return self

    def close(self, wait: bool = False) -> None:
        """Tell the viewer the run is over.

        Args:
            wait: block until the viewer window is closed.
        """
        if self._shared is not None:
            self._shared.finish()
            self._shared.close()  # the viewer keeps its own mapping
            self._shared = None
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if wait and self._process is not None:
            self._process.wait()

    def __enter__(self) -> "LiveViewer":
        """Start the viewer process."""
        return self.start()

    def __exit__(self, *exc) -> None:
        """Tell the viewer the run is over (the window stays open if ``keep_open``)."""
        self.close()

    # ------------------------------------------------------------------ observer
    def __call__(self, simulation, time_step: int) -> None:
        """Observer hook: publish the state of ``time_step`` every ``every`` steps."""
        if self._process is None:
            raise RuntimeError("Start the LiveViewer first: use it as `with LiveViewer(...) as viewer:`.")
        if self._links is None:
            self._links = list(simulation.network.links.values())
            self._send_layout(simulation)
        if self._shared is None:
            return  # the viewer is gone
        if time_step % self.every and time_step != simulation.simulation_steps:
            return
        if not self.running:
            return  # window closed; the simulation goes on
        values = np.fromiter((getattr(link, self.metric)[time_step] for link in self._links),
                             dtype=np.float32, count=len(self._links))
        gates = None
        if self._show_gates:
            gates = np.fromiter((_open_width(link, time_step) / link.width for link in self._links),
                                dtype=np.float32, count=len(self._links))
        self._shared.write(time_step, values, gates)
        self.frames += 1

    def _send_layout(self, simulation) -> None:
        """Once: send the layout, and wait until the viewer has attached to the shared frame."""
        shared = SharedFrame(len(self._links))
        try:
            self._connection.send(("layout", NetworkLayout.from_simulation(simulation),
                                   simulation.simulation_steps, shared.name, len(self._links)))
            if self._connection.poll(self.startup_timeout) and self._connection.recv() == ("attached",):
                self._shared = shared
                return
        except (OSError, EOFError):
            pass
        shared.close()
        logger.warning("The live viewer did not respond; the simulation continues without it")


def _open_width(link, time_step: int) -> float:
    width = min(link.front_gate_width_data[time_step], link.back_gate_width_data[time_step])
    separator = getattr(link, "separator_width_data", None)
    return min(width, separator[time_step]) if separator is not None else width
