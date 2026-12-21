"""Logging for PedNStream: one switch for the whole library.

Every module logs to its own logger, ``logging.getLogger(__name__)``, so all of them are
children of the ``pednstream`` logger and one setting on it controls everything. The library
adds no output of its own; turn it on with::

    import pednstream as ps

    ps.configure_logging("INFO")                     # console
    ps.configure_logging("DEBUG", file="run.log")    # console and file

or per simulation, with ``log_level`` in the ``simulation`` section of the YAML file.

Levels:
    WARNING: problems the run works around (no path between an OD pair, no live viewer).
    INFO: a few lines per run (set-up summary, run start and end).
    DEBUG: per-step events. Slows long runs, since a message can be written every step.

Log levels apply to the whole Python process: for simulations built one after another, the
level of the last one applies.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional, Union

LOGGER_NAME = "pednstream"
DEFAULT_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LEVELS = ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG")

Level = Union[str, int]


def level_number(level: Level) -> int:
    """Numeric value of a level given by name (any case) or number.

    Raises:
        ValueError: for an unknown level name or a non-positive number.
    """
    if isinstance(level, bool):
        raise ValueError(f"Invalid log level {level!r}")
    if isinstance(level, int):
        if level <= 0:
            raise ValueError(f"Invalid log level {level!r}; use one of {', '.join(LEVELS)}")
        return level
    name = str(level).strip().upper()
    if name not in LEVELS:
        raise ValueError(f"Invalid log level {level!r}; use one of {', '.join(LEVELS)}")
    return logging.getLevelName(name)


def set_log_level(level: Level) -> None:
    """Set the level of every PedNStream logger.

    Args:
        level: "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL" (any case), or a number.
    """
    logging.getLogger(LOGGER_NAME).setLevel(level_number(level))


def configure_logging(
    level: Level = "INFO",
    file: Optional[Union[str, Path]] = None,
    console: bool = True,
    fmt: str = DEFAULT_FORMAT,
) -> logging.Logger:
    """Show PedNStream's messages on the console and/or write them to a file.

    Calling it again replaces the handlers it added before, so lines are never duplicated.
    While its handlers are attached, messages are not passed on to the root logger.

    Args:
        level: lowest level shown, by name or number.
        file: also append the messages to this file (its folder is created).
        console: write the messages to stderr.
        fmt: ``logging.Formatter`` format of a line.

    Returns:
        The ``pednstream`` logger.
    """
    logger = logging.getLogger(LOGGER_NAME)
    set_log_level(level)
    for handler in [h for h in logger.handlers if getattr(h, "_pednstream", False)]:
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter(fmt)
    handlers = []
    if console:
        handlers.append(logging.StreamHandler(sys.stderr))
    if file is not None:
        path = Path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path))
    for handler in handlers:
        handler._pednstream = True
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = not handlers
    return logger
