"""Plotting interfaces for D4M associative arrays.

The package-level functions use Matplotlib. Backend-specific interfaces are
also available from their modules, leaving the namespace open to optional
plotting libraries with different return types and capabilities.
"""

from . import d4m_matplotlib
from .d4m_matplotlib import plot
from .spy import spy

__all__ = ["d4m_matplotlib", "plot", "spy"]
