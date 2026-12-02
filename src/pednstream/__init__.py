"""PedNStream: pedestrian traffic simulation with the Link Transmission Model.

Everything needed to run a simulation is available from this package::

    import pednstream as ps

    simulation = ps.Simulation.from_configs(ps.load_config("sim_params.yaml"))
    simulation.run()

    data = ps.viz.RunData.from_simulation(simulation)
    data.save("outputs/my_run/run.npz")
    ps.viz.plot_network(data, metric="density", save="outputs/my_run/density.png")

Visualisation (``ps.viz``) is optional: a simulation never needs it.

Advanced building blocks (Network, Link, Node, PathFinder, ...) live in ``pednstream.ltm``
and the configuration helpers in ``pednstream.utils.config``.

The library prints nothing by itself; ``ps.configure_logging("INFO")`` shows its messages.
"""

import importlib
import logging
from typing import TYPE_CHECKING

from .__version__ import __version__
from .exceptions import InvalidConfigError, RequiredConfigError
from .log import configure_logging
from .ltm.simulation import Simulation
from .utils.config import load_config

if TYPE_CHECKING:  # visible to IDEs and type checkers; imported lazily at runtime
    from .utils.output_handler import OutputHandler
    from .utils.visualizer import NetworkVisualizer
    from . import viz

# Saving and plotting pull in pandas and matplotlib: load them on first use (PEP 562),
# so `import pednstream` stays light.
_LAZY_ATTRIBUTES = {
    "OutputHandler": "pednstream.utils.output_handler",
    "NetworkVisualizer": "pednstream.utils.visualizer",  # deprecated: use viz
}
_LAZY_MODULES = {"viz": "pednstream.viz"}

# A library adds no log output of its own (see pednstream.log for how to turn it on).
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "Simulation",
    "load_config",
    "configure_logging",
    "viz",
    "OutputHandler",
    "NetworkVisualizer",
    "InvalidConfigError",
    "RequiredConfigError",
    "__version__",
]


def __getattr__(name: str):
    if name in _LAZY_MODULES:
        value = importlib.import_module(_LAZY_MODULES[name])
        globals()[name] = value
        return value
    module = _LAZY_ATTRIBUTES.get(name)
    if module is None:
        raise AttributeError(f"module 'pednstream' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # cache: later accesses skip __getattr__
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
