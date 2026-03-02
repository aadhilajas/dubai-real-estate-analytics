"""
pipeline/logger.py
------------------
Shared logger factory for the entire pipeline.

Usage:
    from pipeline.logger import get_logger
    log = get_logger(__name__)
    log.info("Starting ingest")
"""

import logging
import sys
from pathlib import Path

from pipeline.config import LOG_FILE


def get_logger(name: str = "pipeline") -> logging.Logger:
    """
    Return a named logger with both stdout and file handlers.
    Safe to call multiple times — handlers are added only once per logger name.

    Args:
        name: Usually pass ``__name__`` so logs show the module path.

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers on repeated imports / calls
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── Console handler (INFO and above) ──────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    # ── File handler (DEBUG and above) ────────────────────────────────────
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    # Prevent propagation to the root logger (avoids duplicate output)
    logger.propagate = False

    return logger
