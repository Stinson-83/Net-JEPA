"""Logging for the preprocessing package (kept separate from netjepa.utils so
that netjepa_prep has no dependency on the model package)."""
from __future__ import annotations

import logging
import sys

_configured = False


def get_logger(name: str = 'netjepa_prep', level: int = logging.INFO) -> logging.Logger:
    """Process-wide logger under the ``netjepa_prep`` namespace, one stdout handler."""
    global _configured
    root = logging.getLogger('netjepa_prep')
    if not _configured:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            fmt='%(asctime)s | %(levelname)-7s | %(name)s | %(message)s', datefmt='%H:%M:%S'))
        root.addHandler(handler)
        root.setLevel(level)
        root.propagate = False
        _configured = True
    if name == 'netjepa_prep' or name.startswith('netjepa_prep.'):
        return logging.getLogger(name)
    return logging.getLogger(f'netjepa_prep.{name}')
