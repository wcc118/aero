"""
Panel Solver - A Python package for panel method aerodynamics calculations.

This package provides tools for analyzing airfoils and wings using panel methods,
including source and vortex panel formulations.

Main modules:
    - geometry: Airfoil geometry generation and manipulation
    - geometry.wing: Parametric wing geometry builder
    - panels: Panel discretization classes
    - sources: Source panel method implementation
    - vortices: Vortex panel method implementation
    - solver: Main solver functions
    - postprocess: Pressure coefficient and force calculations
    - polar: Polar diagram generation and analysis
    - dgxport: Universal port management system
    - aero_gui: FastAPI-based web interface for visualization

Usage:
    >>> import panel_solver as ps
    >>> from panel_solver.geometry import generate_naca_airfoil
    >>> from panel_solver.solver import solve_panel
    >>> from panel_solver.polar import PolarGenerator, export_polar_csv
"""

import sys

# Import geometry module (file) for backward compatibility
# using relative import path instead of hardcoded absolute path
import importlib.util
from pathlib import Path

# Get this module's directory and find geometry.py
_module_dir = Path(__file__).parent
_geometry_path = _module_dir / "geometry.py"

spec = importlib.util.spec_from_file_location(
    "panel_solver_geometry",
    str(_geometry_path)
)
geometry_module = importlib.util.module_from_spec(spec)
sys.modules['panel_solver_geometry'] = geometry_module
spec.loader.exec_module(geometry_module)

# Import geometry package for new wing functionality
from . import geometry as geometry_pkg
from . import panels
from . import sources
from . import vortices
from . import solver
from . import postprocess

# Import visualization module
from . import visualization

# Import polar module for polar diagram analysis
from . import polar

# Import dgxport module for port management
from . import dgxport

# Import aero_gui module for web interface
from . import aero_gui

# Import wing submodule
from .geometry import wing

# Re-export geometry functions for backward compatibility
from .geometry import (
    Airfoil,
    generate_naca_airfoil,
    generate_naca_4digit,
    generate_naca_5digit,
    load_airfoil_from_file,
    load_airfoil_from_uFordA,
    load_airfoil_from_MODES,
    transform_rotate,
    transform_translate,
    transform_scale,
    discretize_airfoil,
    create_panel_distribution,
    clustering_distribution,
    plot_airfoil,
    plot_airfoil_with_panels,
)

# Import geometry package functions
from .geometry import (
    generate_naca_4digit as wing_generate_naca_4digit,
    generate_naca_4digit_symmetric,
    generate_custom_airfoil,
    WingGeometry,
)

__version__ = "0.1.0"
__author__ = "Connellwc83"

# Import key panel functions for direct access
from .panels import (
    Panel,
    PanelDistribution,
    cosine_cluster_points,
    uniform_distribution,
    create_airfoil_panels,
)

# Import wing submodule functions for direct access
from .geometry.wing import WingGeometry

# Import 3D wing module
try:
    from .geometry.wing_3d import (
        Wing3D,
        export_bdf,
        export_tecplot,
        export_vtk,
    )
except ImportError:
    pass

# Import polar exports
from .polar import (
    PolarGenerator,
    PolarData,
    generate_polar_data,
    export_polar_csv,
    plot_polar_diagram,
    plot_coefficient_sweeps,
)

__all__ = [
    "geometry",
    "panels",
    "sources",
    "vortices",
    "solver",
    "postprocess",
    "polar",
    "dgxport",
    "aero_gui",
    # Geometry exports
    "Airfoil",
    "generate_naca_airfoil",
    "generate_naca_4digit",
    "generate_naca_5digit",
    "load_airfoil_from_file",
    "load_airfoil_from_uFordA",
    "load_airfoil_from_MODES",
    "transform_rotate",
    "transform_translate",
    "transform_scale",
    "discretize_airfoil",
    "create_panel_distribution",
    "clustering_distribution",
    "plot_airfoil",
    "plot_airfoil_with_panels",
    # Panel exports
    "Panel",
    "PanelDistribution",
    "cosine_cluster_points",
    "uniform_distribution",
    "create_airfoil_panels",
    # Polar exports
    "PolarGenerator",
    "PolarData",
    "generate_polar_data",
    "export_polar_csv",
    "plot_polar_diagram",
    "plot_coefficient_sweeps",
]
