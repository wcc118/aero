"""
Visualization module for panel solver.

This module provides visualization functions for aerodynamic analysis,
including pressure coefficient distributions, streamlines, and downwash.

Submodules:
    - cp: Pressure coefficient distribution visualization
    - streamlines: Streamline generation and visualization
    - downwash: Downwash calculation and visualization
"""

from . import cp
from . import streamlines
from . import downwash

__all__ = ["cp", "streamlines", "downwash"]
