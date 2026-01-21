"""Logging configuration for Inferno."""

import logging
import sys
from typing import Optional


_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False


def configure_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None,
) -> None:
    """Configure logging for the Inferno library.

    Args:
        level: Logging level (e.g., logging.DEBUG, logging.INFO).
        log_file: Optional file path to write logs to.
        format_string: Optional custom format string.
    """
    global _configured

    if _configured:
        return

    fmt = format_string or _LOG_FORMAT

    handlers: list[logging.Handler] = []

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter(fmt, datefmt=_DATE_FORMAT))
    handlers.append(console_handler)

    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(fmt, datefmt=_DATE_FORMAT))
        handlers.append(file_handler)

    # Configure root logger for inferno
    root_logger = logging.getLogger("inferno")
    root_logger.setLevel(level)
    root_logger.handlers = handlers
    root_logger.propagate = False

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Get a logger with the given name.

    Args:
        name: Logger name, typically __name__ of the module.

    Returns:
        Logger instance.
    """
    # Ensure logging is configured
    if not _configured:
        configure_logging()

    # Ensure the logger is under the inferno namespace
    if not name.startswith("inferno"):
        name = f"inferno.{name}"

    return logging.getLogger(name)


class LoggerMixin:
    """Mixin class that provides a logger property."""

    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class."""
        return get_logger(self.__class__.__module__)
