"""
3D Visualization API Endpoints.

This module provides REST endpoints for 3D visualization data in the Aero GUI.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import json
import hashlib
from datetime import datetime

import numpy as np

from panel_solver.solver_vlm.steady import SteadyVLM
from panel_solver.solver_vlm.base import OperatingPoint
from panel_solver.solver_vlm.config import VLMSolverConfig

router = APIRouter()

# Simple in-process cache for VLM solutions
# Key: (case_id, wing_config_hash)
# Value: (timestamp, solver_results)
_solver_cache: Dict[str, Tuple[datetime, dict]] = {}


def _compute_wing_config_hash(config: dict) -> str:
    """Compute a hash for wing configuration."""
    # Sort keys and serialize to ensure consistent hash
    config_str = json.dumps(config, sort_keys=True)
    return hashlib.md5(config_str.encode()).hexdigest()


# ============ Data Models ============

class Vertex(BaseModel):
    """Represents a 3D vertex."""
    x: float
    y: float
    z: float


class Face(BaseModel):
    """Represents a triangular face."""
    vertex_indices: List[int]


class Mesh(BaseModel):
    """Represents a 3D mesh."""
    vertices: List[Vertex]
    faces: List[Face]
    metadata: Dict[str, Any] = field(default_factory=dict)


class VisualizationData(BaseModel):
    """Visualization data for a wing geometry."""
    wing_geometry: Optional[Mesh] = None
    panels: Optional[Mesh] = None
    bound_vortices: Optional[Mesh] = None
    trailing_edge: Optional[Mesh] = None
    pressure_distribution: Optional[List[float]] = None
    flow_vectors: Optional[List[Dict]] = None


class WingConfig(BaseModel):
    """Configuration for generating a wing mesh."""
    span: float = 72.0
    root_chord: float = 12.0
    tip_chord: float = 6.0
    sweep: float = 15.0
    dihedral: float = 5.0
    twist: float = -5.0
    airfoil: str = "0012"
    num_spanwise: int = 10
    num_chordwise: int = 5


# ============ Helper Functions ============

def _generate_cube(size: float = 1.0) -> Mesh:
    """Generate a simple cube mesh for testing."""
    # Cube vertices
    half = size / 2
    vertices = [
        Vertex(x=-half, y=-half, z=-half),
        Vertex(x=half, y=-half, z=-half),
        Vertex(x=half, y=half, z=-half),
        Vertex(x=-half, y=half, z=-half),
        Vertex(x=-half, y=-half, z=half),
        Vertex(x=half, y=-half, z=half),
        Vertex(x=half, y=half, z=half),
        Vertex(x=-half, y=half, z=half),
    ]
    
    # Cube faces (triangles)
    faces = [
        # Front face
        Face(vertex_indices=[0, 1, 2]),
        Face(vertex_indices=[0, 2, 3]),
        # Back face
        Face(vertex_indices=[4, 6, 5]),
        Face(vertex_indices=[4, 7, 6]),
        # Left face
        Face(vertex_indices=[0, 4, 7]),
        Face(vertex_indices=[0, 7, 3]),
        # Right face
        Face(vertex_indices=[1, 5, 6]),
        Face(vertex_indices=[1, 6, 2]),
        # Top face
        Face(vertex_indices=[3, 2, 6]),
        Face(vertex_indices=[3, 6, 7]),
        # Bottom face
        Face(vertex_indices=[0, 5, 1]),
        Face(vertex_indices=[0, 4, 5]),
    ]
    
    return Mesh(vertices=vertices, faces=faces)


def _generate_trailing_edge(wing_config: WingConfig) -> Mesh:
    """Generate trailing edge mesh for a wing."""
    import numpy as np
    
    # Generate trailing edge coordinates
    n = wing_config.num_spanwise + 1
    y_normalized = np.linspace(0, 1, n)
    y = (wing_config.span / 2) * y_normalized
    
    taper_ratio = wing_config.tip_chord / wing_config.root_chord
    chords = wing_config.root_chord * (1 + (taper_ratio - 1) * y_normalized)
    
    # Handle edge cases for sweep and dihedral angles (90 degrees cause tan() blowup)
    sweep_rad = np.radians(wing_config.sweep)
    dihedral_rad = np.radians(wing_config.dihedral)
    
    # Clamp values to prevent tan() blowup near 90 degrees
    # Use np.clip with conservative threshold of np.pi/2 - 0.01 (0.57°)
    sweep_tan = np.tan(np.clip(sweep_rad, 0, np.pi/2 - 0.01))
    dihedral_tan = np.tan(np.clip(dihedral_rad, 0, np.pi/2 - 0.01))
    
    x_le = y * sweep_tan
    z_le = y * dihedral_tan
    
    x_te = x_le + chords
    
    vertices = [Vertex(x=float(x_te[i]), y=float(y[i]), z=float(z_le[i])) for i in range(n)]
    
    # Create line segments as faces (degenerate triangles)
    faces = []
    for i in range(n - 1):
        faces.append(Face(vertex_indices=[i, i + 1, i + 1]))
    
    return Mesh(vertices=vertices, faces=faces)


def _generate_panels(wing_config: WingConfig) -> Mesh:
    """Generate panel mesh for a wing based on WingGeometry."""
    import numpy as np
    
    # Generate spanwise distribution
    n = wing_config.num_spanwise + 1
    theta = np.linspace(0, np.pi / 2, n)
    y_normalized = np.sin(theta) ** 2
    y = (wing_config.span / 2) * y_normalized
    
    # Calculate chord and positions
    taper_ratio = wing_config.tip_chord / wing_config.root_chord
    chords = wing_config.root_chord * (1 + (taper_ratio - 1) * y_normalized)
    
    # Handle edge cases for sweep and dihedral angles (90 degrees cause tan() blowup)
    sweep_rad = np.radians(wing_config.sweep)
    dihedral_rad = np.radians(wing_config.dihedral)
    
    # Clamp values to prevent tan() blowup near 90 degrees
    # Use np.clip with conservative threshold of np.pi/2 - 0.01 (0.57°)
    sweep_tan = np.tan(np.clip(sweep_rad, 0, np.pi/2 - 0.01))
    dihedral_tan = np.tan(np.clip(dihedral_rad, 0, np.pi/2 - 0.01))
    
    x_le = y * sweep_tan
    z_le = y * dihedral_tan
    
    # Quarter-chord positions
    x_qc = x_le + 0.25 * chords
    
    # Generate vertices for panels
    vertices = []
    for i in range(n):
        # Leading edge
        vertices.append(Vertex(x=float(x_le[i]), y=float(y[i]), z=float(z_le[i])))
        # Trailing edge
        vertices.append(Vertex(x=float(x_le[i] + chords[i]), y=float(y[i]), z=float(z_le[i])))
    
    # Generate faces for each panel
    faces = []
    for i in range(wing_config.num_spanwise):
        # Panel connects stations i to i+1
        base_idx = i * 2
        faces.append(Face(vertex_indices=[base_idx, base_idx + 2, base_idx + 3]))
        faces.append(Face(vertex_indices=[base_idx, base_idx + 3, base_idx + 1]))
    
    return Mesh(vertices=vertices, faces=faces)


# ============ API Endpoints ============

@router.get("/cube", response_model=Mesh)
async def get_cube():
    """
    Get a simple cube mesh for testing 3D visualization.
    
    Returns:
        A cube mesh
    """
    return _generate_cube()


@router.get("/wing", response_model=VisualizationData)
async def get_wing_visualization(
    span: float = 72.0,
    root_chord: float = 12.0,
    tip_chord: float = 6.0,
    sweep: float = 15.0,
    dihedral: float = 5.0,
    twist: float = -5.0,
    airfoil: str = "0012",
    num_spanwise: int = 10,
    num_chordwise: int = 5
):
    """
    Get visualization data for a wing geometry.
    
    Args:
        span: Wing span in inches
        root_chord: Root chord length in inches
        tip_chord: Tip chord length in inches
        sweep: Quarter-chord sweep angle in degrees
        dihedral: Wing dihedral angle in degrees
        twist: Wing twist in degrees
        airfoil: Airfoil name or NACA digits
        num_spanwise: Number of spanwise panels
        num_chordwise: Number of chordwise panels
        
    Returns:
        Visualization data including wing geometry and panel mesh
    """
    wing_config = WingConfig(
        span=span,
        root_chord=root_chord,
        tip_chord=tip_chord,
        sweep=sweep,
        dihedral=dihedral,
        twist=twist,
        airfoil=airfoil,
        num_spanwise=num_spanwise,
        num_chordwise=num_chordwise
    )
    
    # Generate mesh data
    panels = _generate_panels(wing_config)
    trailing_edge = _generate_trailing_edge(wing_config)
    cube = _generate_cube()
    
    return VisualizationData(
        wing_geometry=cube,  # Replace with actual wing surface mesh
        panels=panels,
        trailing_edge=trailing_edge
    )


@router.post("/wing", response_model=VisualizationData)
async def generate_wing_visualization(wing_config: WingConfig):
    """
    Generate visualization data for a wing with specified configuration.
    
    Args:
        wing_config: Wing configuration parameters
        
    Returns:
        Visualization data including wing geometry and panel mesh
    """
    panels = _generate_panels(wing_config)
    trailing_edge = _generate_trailing_edge(wing_config)
    cube = _generate_cube()
    
    return VisualizationData(
        wing_geometry=cube,
        panels=panels,
        trailing_edge=trailing_edge
    )


@router.get("/pressure/{case_id}")
async def get_pressure_distribution(case_id: str):
    """
    Get pressure distribution for a load case.
    
    Args:
        case_id: The ID of the load case
        
    Returns:
        Pressure distribution data
        
    Raises:
        HTTPException: If load case not found
    """
    # Get the load case
    from panel_solver.aero_gui.api.cases import _load_cases
    if case_id not in _load_cases:
        raise HTTPException(status_code=404, detail=f"Load case '{case_id}' not found")
    
    load_case = _load_cases[case_id]
    
    # Default wing configuration
    wing_config = {
        "span": 72.0,
        "root_chord": 12.0,
        "tip_chord": 6.0,
        "sweep": 15.0,
        "dihedral": 5.0,
        "twist": -5.0,
        "num_spanwise_panels": 10,
        "num_chordwise_panels": 1,
    }
    
    # Compute cache key
    config_hash = _compute_wing_config_hash(wing_config)
    cache_key = f"{case_id}:{config_hash}"
    
    # Check cache
    if cache_key in _solver_cache:
        _, results = _solver_cache[cache_key]
        pressure_coefficients = results.get("cp", [])
    else:
        # Build surfaces list for VLM solver
        surfaces = [{
            'span': wing_config["span"],
            'chord_root': wing_config["root_chord"],
            'chord_tip': wing_config["tip_chord"],
            'sweep': wing_config["sweep"],
            'dihedral': wing_config["dihedral"],
            'twist': wing_config["twist"],
            'num_spanwise_panels': wing_config["num_spanwise_panels"],
            'num_chordwise_panels': wing_config["num_chordwise_panels"],
        }]
        
        # Calculate freestream velocity with AoA and sideslip rotation
        alpha_rad = np.radians(load_case.angle_of_attack)
        V_inf = load_case.velocity_magnitude
        freestream = np.array([V_inf, 0.0, 0.0])
        
        config = VLMSolverConfig(
            freestream_velocity=V_inf,
            density=load_case.density,
            num_spanwise_panels=wing_config["num_spanwise_panels"],
        )
        
        operating_point = OperatingPoint(
            angle_of_attack=load_case.angle_of_attack,
            sideslip_angle=load_case.sideslip_angle,
            velocity_magnitude=V_inf,
        )
        
        try:
            solver = SteadyVLM(surfaces, freestream, config, operating_point)
            solver.solve()
            
            # Get pressure coefficients from solver
            pressure_coefficients = solver.calculate_pressure_coefficients().tolist()
            
            # Store in cache
            _solver_cache[cache_key] = (
                datetime.now(),
                {"cp": pressure_coefficients}
            )
            
        except RuntimeError as e:
            raise HTTPException(status_code=422, detail=f"Solver failed: {str(e)}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    
    return {
        "case_id": case_id,
        "pressure_coefficients": pressure_coefficients,
        "panel_count": len(pressure_coefficients),
        "min_cp": float(min(pressure_coefficients)) if pressure_coefficients else 0.0,
        "max_cp": float(max(pressure_coefficients)) if pressure_coefficients else 0.0,
    }


@router.get("/flow-vectors/{case_id}")
async def get_flow_vectors(
    case_id: str,
    nx: int = 10,
    ny: int = 10,
    nz: int = 5,
):
    """
    Get flow vector data for visualization.
    
    Args:
        case_id: The ID of the load case
        nx: Number of probe points in x direction
        ny: Number of probe points in y direction
        nz: Number of probe points in z direction
        
    Returns:
        Flow vector data for visualization
        
    Raises:
        HTTPException: If load case not found
    """
    # Get the load case
    from panel_solver.aero_gui.api.cases import _load_cases
    if case_id not in _load_cases:
        raise HTTPException(status_code=404, detail=f"Load case '{case_id}' not found")
    
    load_case = _load_cases[case_id]
    
    # Default wing configuration
    wing_config = {
        "span": 72.0,
        "root_chord": 12.0,
        "tip_chord": 6.0,
        "sweep": 15.0,
        "dihedral": 5.0,
        "twist": -5.0,
        "num_spanwise_panels": 10,
        "num_chordwise_panels": 1,
    }
    
    # Compute cache key
    config_hash = _compute_wing_config_hash(wing_config)
    cache_key = f"{case_id}:{config_hash}"
    
    # Check cache
    if cache_key in _solver_cache:
        _, results = _solver_cache[cache_key]
        solver = results.get("solver")
    else:
        # Build surfaces list for VLM solver
        surfaces = [{
            'span': wing_config["span"],
            'chord_root': wing_config["root_chord"],
            'chord_tip': wing_config["tip_chord"],
            'sweep': wing_config["sweep"],
            'dihedral': wing_config["dihedral"],
            'twist': wing_config["twist"],
            'num_spanwise_panels': wing_config["num_spanwise_panels"],
            'num_chordwise_panels': wing_config["num_chordwise_panels"],
        }]
        
        # Calculate freestream velocity with AoA and sideslip rotation
        alpha_rad = np.radians(load_case.angle_of_attack)
        V_inf = load_case.velocity_magnitude
        freestream = np.array([V_inf, 0.0, 0.0])
        
        config = VLMSolverConfig(
            freestream_velocity=V_inf,
            density=load_case.density,
            num_spanwise_panels=wing_config["num_spanwise_panels"],
        )
        
        operating_point = OperatingPoint(
            angle_of_attack=load_case.angle_of_attack,
            sideslip_angle=load_case.sideslip_angle,
            velocity_magnitude=V_inf,
        )
        
        try:
            solver = SteadyVLM(surfaces, freestream, config, operating_point)
            solver.solve()
            
            # Store solver in cache for reuse
            _solver_cache[cache_key] = (
                datetime.now(),
                {"solver": solver}
            )
            
        except RuntimeError as e:
            raise HTTPException(status_code=422, detail=f"Solver failed: {str(e)}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    
    # Sample induced velocity at a grid of probe points
    # Use bounding box around wing
    span = wing_config["span"]
    root_chord = wing_config["root_chord"]
    tip_chord = wing_config["tip_chord"]
    avg_chord = (root_chord + tip_chord) / 2
    
    # Generate probe grid around wing
    # x: from -0.5*chord to 2*chord (upstream to downstream)
    # y: from -span/2 to span/2
    # z: from -0.5*chord to 1.5*chord (below to above wing)
    x_min = -0.5 * avg_chord
    x_max = 2.0 * avg_chord
    y_min = -span / 2
    y_max = span / 2
    z_min = -0.5 * avg_chord
    z_max = 1.5 * avg_chord
    
    # Generate grid
    xs = np.linspace(x_min, x_max, nx)
    ys = np.linspace(y_min, y_max, ny)
    zs = np.linspace(z_min, z_max, nz)
    
    # Sample at each grid point
    vectors = []
    for z in zs:
        for y in ys:
            for x in xs:
                point = np.array([x, y, z])
                
                # Get freestream velocity
                freestream_dir = load_case.velocity_magnitude
                u = freestream_dir
                v = 0.0
                w = 0.0
                
                # Add induced velocity from solver
                try:
                    induced = solver.calculate_induced_velocity(point)
                    u += induced[0]
                    v += induced[1]
                    w += induced[2]
                except Exception:
                    pass
                
                # Calculate magnitude
                magnitude = np.sqrt(u**2 + v**2 + w**2)
                
                vectors.append({
                    "x": float(x),
                    "y": float(y),
                    "z": float(z),
                    "vx": float(u),
                    "vy": float(v),
                    "vz": float(w),
                    "magnitude": float(magnitude),
                })
    
    return {
        "case_id": case_id,
        "vectors": vectors,
        "count": len(vectors),
        "grid": {"nx": nx, "ny": ny, "nz": nz},
    }
