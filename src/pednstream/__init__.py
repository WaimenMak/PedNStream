"""PedNStream: pedestrian traffic simulation with the Link Transmission Model.

Everything needed to run a simulation is available from this package::

    import pednstream as ps

    simulation = ps.Simulation.from_configs(ps.load_config("sim_params.yaml"))
    simulation.run()

    ps.OutputHandler(base_dir="outputs", simulation_dir="my_run").save_network_state(simulation)
    ps.NetworkVisualizer(simulation=simulation).plot_od_paths()

Advanced building blocks (Network, Link, Node, PathFinder, ...) live in ``pednstream.ltm``
and the configuration helpers in ``pednstream.utils.config``.
"""

import importlib
from typing import TYPE_CHECKING

from .__version__ import __version__
from .exceptions import InvalidConfigError, RequiredConfigError
from .ltm.simulation import Simulation
from .utils.config import load_config

if TYPE_CHECKING:  # visible to IDEs and type checkers; imported lazily at runtime
    from .utils.output_handler import OutputHandler
    from .utils.visualizer import NetworkVisualizer

# Saving and plotting pull in pandas and matplotlib: load them on first use (PEP 562),
# so `import pednstream` stays light.
_LAZY_ATTRIBUTES = {
    "OutputHandler": "pednstream.utils.output_handler",
    "NetworkVisualizer": "pednstream.utils.visualizer",
}

__all__ = [
    "Simulation",
    "load_config",
    "OutputHandler",
    "NetworkVisualizer",
    "InvalidConfigError",
    "RequiredConfigError",
    "__version__",
]


def __getattr__(name: str):
    module = _LAZY_ATTRIBUTES.get(name)
    if module is None:
        raise AttributeError(f"module 'pednstream' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # cache: later accesses skip __getattr__
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
