"""Exceptions raised by PedNStream for invalid or missing configuration."""


class RequiredConfigError(Exception):
    """A required configuration value is missing."""


class InvalidConfigError(Exception):
    """A configuration value is invalid (e.g. an OD pair references a non-existent node)."""
