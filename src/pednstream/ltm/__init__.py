"""The Link Transmission Model: network, links, nodes, demand, route choice and simulation.

These are the building blocks behind ``pednstream.Simulation``, for building a network
in code or extending the model.
"""

import warnings

from .network import Network, NetworkConfig, RouteChoice
from .node import Node, NodeConfig
from .link import Link, Separator, LinkConfig
from .od_manager import ODManager, DemandGenerator
from .path_finder import PathFinder, PathFinderParams
from .solver import solve as solve_node_flows
from .simulation import Simulation


__all__ = [
    'Network',
    'NetworkConfig',
    'RouteChoice',
    'Node',
    'Link',
    'LinkConfig',
    'Separator',
    'NodeConfig',
    'ODManager',
    'PathFinder',
    'PathFinderParams',
    'solve_node_flows',
    'DemandGenerator',
    'Simulation',
]

# Old names that still work but warn on access. They are not in __all__, so that
# `from pednstream.ltm import *` does not warn.
_DEPRECATED_ALIASES = {"NodeFlowSolver": "solve_node_flows"}


def __getattr__(name: str):
    """Resolve a deprecated alias with a DeprecationWarning (PEP 562).

    The warning fires on access, not on ``import pednstream.ltm``.
    """
    new_name = _DEPRECATED_ALIASES.get(name)
    if new_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(
        f"pednstream.ltm.{name} is deprecated; use pednstream.ltm.{new_name} instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return globals()[new_name]
