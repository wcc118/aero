"""
Geometry module for panel solver.

Submodules:
    - airfoil: Airfoil generation and handling
    - wing: Parametric wing geometry builder
    - wing_3d: 3D wing geometry with export capabilities

This module re-exports from the panel_solver.geometry module (the main geometry.py file)
for backward compatibility.
"""

import importlib.util
import sys

# Import panel_solver.geometry module (the file, not this package) for backward compatibility
spec = importlib.util.spec_from_file_location(
    "panel_solver_geometry_backup",
    "/home/connellwc83/projects/aero/panel_solver/geometry.py"
)
geometry_file = importlib.util.module_from_spec(spec)
sys.modules['panel_solver_geometry_backup'] = geometry_file
spec.loader.exec_module(geometry_file)

# Import from submodule
from .airfoil import (
    Airfoil,
    generate_naca_4digit,
    generate_naca_4digit_symmetric,
    generate_custom_airfoil,
)

from .wing import (
    WingGeometry,
)

# Import Wing3D from separate module
try:
    from .wing_3d import (
        Wing3D,
        export_bdf,
        export_tecplot,
        export_vtk,
    )
except ImportError:
    # Wing3D may not be available if dependencies are missing
    pass

# Re-export functions from panel_solver/geometry.py for backward compatibility
Airfoil = geometry_file.Airfoil
generate_naca_airfoil = geometry_file.generate_naca_airfoil
generate_naca_4digit = geometry_file.generate_naca_4digit
generate_naca_5digit = geometry_file.generate_naca_5digit
load_airfoil_from_file = geometry_file.load_airfoil_from_file
load_airfoil_from_uFordA = geometry_file.load_airfoil_from_uFordA
load_airfoil_from_MODES = geometry_file.load_airfoil_from_MODES
transform_rotate = geometry_file.transform_rotate
transform_translate = geometry_file.transform_translate
transform_scale = geometry_file.transform_scale
discretize_airfoil = geometry_file.discretize_airfoil
create_panel_distribution = geometry_file.create_panel_distribution
clustering_distribution = geometry_file.clustering_distribution
plot_airfoil = geometry_file.plot_airfoil
plot_airfoil_with_panels = geometry_file.plot_airfoil_with_panels
# Also re-export Airfoil class from file (it's the same class)
Airfoil = geometry_file.Airfoil

# Backward compatibility alias for generate_naca_airfoil
generate_naca_airfoil = generate_naca_4digit

__all__ = [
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
    "generate_naca_4digit_symmetric",
    "generate_custom_airfoil",
    "WingGeometry",
    "Wing3D",
    "export_bdf",
    "export_tecplot",
    "export_vtk",
]
