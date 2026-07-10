"""Phloemetry: SEM sieve tube / sieve plate morphometry.

The package is organized as a headless, unit-tested analysis core
(:mod:`phloemetry.core`) with thin clients on top: a PySide6 desktop GUI
(:mod:`phloemetry.ui`) and a batch command-line interface
(:mod:`phloemetry.cli`). The GUI and CLI share the exact same core code path,
which keeps interactive and batch results identical and reproducible.
"""

from .version import __version__

__all__ = ["__version__"]
