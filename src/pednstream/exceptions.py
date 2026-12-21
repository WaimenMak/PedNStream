"""Exceptions defined by PedNStream.

Every exception class defined here derives from ``PedNStreamError``, so
``except pednstream.PedNStreamError`` handles all of them. The configuration errors are
raised while a scenario is loaded and validated (see ``pednstream.utils.config``).
Invalid arguments to the model classes still raise Python's built-in exceptions (such as
``ValueError`` or ``TypeError``).
"""


class PedNStreamError(Exception):
    """Base class of all PedNStream errors: catch it to handle any of them."""


class RequiredConfigError(PedNStreamError):
    """A required configuration value is missing."""


class InvalidConfigError(PedNStreamError):
    """A configuration value is invalid (e.g. an OD pair references a non-existent node)."""
