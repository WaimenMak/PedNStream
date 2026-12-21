"""Plots, animations and a live view of simulation results.

Visualisation is optional and decoupled from the simulation: a run never needs this package.
Results are copied into ``RunData`` after (or during) a run, saved, and drawn from there::

    import pednstream as ps

    simulation = ps.Simulation.from_configs(ps.load_config("sim_params.yaml"))
    simulation.run()
    data = ps.viz.RunData.from_simulation(simulation)
    data.save("outputs/run.npz")                       # no plotting library needed
    ps.viz.plot_network(data, metric="density", save="outputs/density.png")
    ps.viz.animate_network(data, every=5, fps=12, save="outputs/density.gif")

Live view in a separate process (the simulation never waits for it)::

    with ps.viz.LiveViewer(metric="density", every=5, max_fps=10) as viewer:
        simulation.add_observer(viewer)
        simulation.run()

``RunData`` and ``LiveViewer`` need only NumPy in the simulation's process; matplotlib is
loaded when a plotting function is first used.
"""

import importlib
from typing import TYPE_CHECKING

from .data import NetworkLayout, RunData
from .live import LiveViewer

if TYPE_CHECKING:  # re-exported lazily (see __all__ and __getattr__)
    from .plots import animate_network, plot_link_series, plot_network, plot_od_paths, plot_totals  # noqa: F401
    from .render import DIRECTION_MODES, METRICS, NetworkArtist  # noqa: F401
    from .web_map import save_web_map  # noqa: F401

_LAZY_ATTRIBUTES = {
    "plot_network": "pednstream.viz.plots",
    "plot_od_paths": "pednstream.viz.plots",
    "plot_link_series": "pednstream.viz.plots",
    "plot_totals": "pednstream.viz.plots",
    "animate_network": "pednstream.viz.plots",
    "NetworkArtist": "pednstream.viz.render",
    "METRICS": "pednstream.viz.render",
    "DIRECTION_MODES": "pednstream.viz.render",
    "save_web_map": "pednstream.viz.web_map",
}

__all__ = ["RunData", "NetworkLayout", "LiveViewer", *_LAZY_ATTRIBUTES]


def __getattr__(name):
    module = _LAZY_ATTRIBUTES.get(name)
    if module is None:
        raise AttributeError(f"module 'pednstream.viz' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
