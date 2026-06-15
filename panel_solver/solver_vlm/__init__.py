"""
VLM Solver module for Vortex Lattice Method aerodynamic calculations.

This module provides base classes and infrastructure for VLM solvers
operating in both steady and unsteady modes.

Main modules:
    - base: VLM solver base class (VLMBase)
    - config: Configuration for VLM solvers
    - geometry: VLM geometry helpers and panel generation
    - steady: Steady VLM solver
    - unsteady: Unsteady VLM solver

Main classes:
    - VLMBase: Base class for VLM solvers
    - SteadyVLM: Steady-state VLM solver
    - UnsteadyVLM: Unsteady VLM solver with wake convection
    - VLMSolverConfig: Configuration for VLM solver

Usage:
    >>> from panel_solver.solver_vlm import VLMBase, SteadyVLM, UnsteadyVLM, VLMSolverConfig
    >>> from panel_solver.solver_vlm.geometry import VLMPanel, HorseshoeVortex
"""

from .config import VLMSolverConfig
from .base import VLMBase, OperatingPoint
from .steady import SteadyVLM
from .unsteady import UnsteadyVLM, create_unsteady_vlm

__all__ = [
    "VLMSolverConfig",
    "VLMBase",
    "OperatingPoint",
    "SteadyVLM",
    "UnsteadyVLM",
    "create_unsteady_vlm",
]
