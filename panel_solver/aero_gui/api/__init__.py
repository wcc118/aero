"""
API module for Aero GUI.

This module contains the API endpoints for the Aero GUI service:
    - cases: Load case management
    - visualization: 3D visualization data
    - solvers: Solver configuration and analysis
"""

from .cases import router as cases_router
from .visualization import router as visualization_router
from .solvers import router as solvers_router

__all__ = ["cases_router", "visualization_router", "solvers_router"]
