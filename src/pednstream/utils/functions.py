"""Deprecated: moved to ``pednstream.ltm.fundamental_diagram``.

This module only keeps old imports working. Accessing any of its names emits a
DeprecationWarning; import them from ``pednstream.ltm.fundamental_diagram`` instead.
"""

import warnings

from pednstream.ltm import fundamental_diagram as _fundamental_diagram

# Every public name this module had before the move.
_MOVED_NAMES = (
    "UniSpeedDensityFd",
    "travel_cost",
    "cal_travel_speed",
    "cal_free_flow_speed",
    "cal_travel_time",
    "cal_link_flow_fd",
    "cal_link_flow_kv",
    "BiDirectionalFd",
)

__all__ = list(_MOVED_NAMES)


def __getattr__(name: str):
    """Return a moved name from the new module, with a DeprecationWarning (PEP 562).

    The warning fires on access, not on import, so importing ``pednstream.utils``
    alone never warns.
    """
    if name in _MOVED_NAMES:
        warnings.warn(
            f"pednstream.utils.functions.{name} is deprecated; import it from "
            "pednstream.ltm.fundamental_diagram instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(_fundamental_diagram, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """List the moved names, so they show up in dir() and autocompletion."""
    return sorted(set(globals()) | set(_MOVED_NAMES))
