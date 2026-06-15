"""
Solver Configuration API Endpoints.

This module provides REST endpoints for solver configuration and analysis
in the Aero GUI.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import json
import numpy as np

from panel_solver.solver_vlm.steady import SteadyVLM
from panel_solver.solver_vlm.base import OperatingPoint
from panel_solver.solver_vlm.config import VLMSolverConfig

router = APIRouter()


# ============ Data Models ============

class SolverConfig(BaseModel):
    """Configuration for the VLM solver."""
    name: str = "default"
    freestream_velocity: float = 10.0
    density: float = 1.225
    viscosity: float = 1.5e-5
    reference_length: Optional[float] = None
    reference_area: Optional[float] = None
    symmetry_axis: Optional[str] = None
    wake_iterations: int = 1


class WingConfig(BaseModel):
    """Configuration for wing geometry."""
    span: float = 72.0
    root_chord: float = 12.0
    tip_chord: float = 6.0
    sweep: float = 15.0
    dihedral: float = 5.0
    twist: float = -5.0
    num_spanwise: int = 10
    num_chordwise: int = 1


class AnalysisRequest(BaseModel):
    """Request for analysis with a specific solver configuration."""
    load_case_id: str
    wing_config: Optional[WingConfig] = None
    solver_config: Optional[SolverConfig] = None
    surface_ids: Optional[List[str]] = None


class AnalysisResult(BaseModel):
    """Result of an analysis."""
    success: bool
    load_case_id: str
    solver_config: SolverConfig
    coefficients: Dict[str, float]
    forces: Dict[str, float]
    wing_geometry: Optional[Dict] = None
    panels: Optional[List[Dict]] = None


class SolverListResponse(BaseModel):
    """Response model for listing solvers."""
    solvers: List[SolverConfig]
    total: int


# ============ In-Memory Storage ============

# In-memory storage for solver configurations
_solver_configs: Dict[str, SolverConfig] = {
    "default": SolverConfig(name="default"),
    "high_fidelity": SolverConfig(
        name="high_fidelity",
        freestream_velocity=10.0,
        wake_iterations=3
    ),
    "quick_preview": SolverConfig(
        name="quick_preview",
        freestream_velocity=10.0,
        wake_iterations=1
    )
}


# ============ API Endpoints ============

@router.get("/config", response_model=SolverListResponse)
async def list_solver_configs():
    """
    List all solver configurations.
    
    Returns:
        List of all solver configurations
    """
    return SolverListResponse(
        solvers=list(_solver_configs.values()),
        total=len(_solver_configs)
    )


@router.get("/config/{config_name}", response_model=SolverConfig)
async def get_solver_config(config_name: str):
    """
    Get a specific solver configuration.
    
    Args:
        config_name: The name of the configuration
        
    Returns:
        The requested solver configuration
        
    Raises:
        HTTPException: If configuration not found
    """
    if config_name not in _solver_configs:
        raise HTTPException(status_code=404, detail=f"Solver config '{config_name}' not found")
    
    return _solver_configs[config_name]


@router.post("/config", response_model=SolverConfig, status_code=201)
async def create_solver_config(config: SolverConfig):
    """
    Create a new solver configuration.
    
    Args:
        config: Solver configuration data
        
    Returns:
        The created solver configuration
    """
    if config.name in _solver_configs:
        raise HTTPException(status_code=409, detail=f"Solver config '{config.name}' already exists")
    
    _solver_configs[config.name] = config
    
    return config


@router.put("/config/{config_name}", response_model=SolverConfig)
async def update_solver_config(config_name: str, config: SolverConfig):
    """
    Update an existing solver configuration.
    
    Args:
        config_name: The name of the configuration to update
        config: Updated configuration data
        
    Returns:
        The updated solver configuration
        
    Raises:
        HTTPException: If configuration not found
    """
    if config_name not in _solver_configs:
        raise HTTPException(status_code=404, detail=f"Solver config '{config_name}' not found")
    
    # Update with new values
    _solver_configs[config_name] = config
    
    return config


@router.delete("/config/{config_name}", status_code=204)
async def delete_solver_config(config_name: str):
    """
    Delete a solver configuration.
    
    Args:
        config_name: The name of the configuration to delete
        
    Raises:
        HTTPException: If configuration not found
    """
    if config_name not in _solver_configs:
        raise HTTPException(status_code=404, detail=f"Solver config '{config_name}' not found")
    
    del _solver_configs[config_name]
    
    return None


# Keep in-memory storage for load cases (will be replaced with file persistence)
_load_cases_storage: Dict[str, dict] = {}


@router.post("/analyze", response_model=AnalysisResult)
async def run_analysis(request: AnalysisRequest):
    """
    Run aerodynamic analysis with the specified configuration.
    
    Args:
        request: Analysis request with load case and solver config
        
    Returns:
        Analysis results
        
    Raises:
        HTTPException: If load case or configuration not found
    """
    # Get the load case
    from panel_solver.aero_gui.api.cases import _load_cases
    if request.load_case_id not in _load_cases:
        raise HTTPException(status_code=404, detail=f"Load case '{request.load_case_id}' not found")
    
    load_case = _load_cases[request.load_case_id]
    
    # Get or create wing configuration
    wing_config = request.wing_config or WingConfig()
    
    # Validate wing geometry (avoid division by zero and extreme sweep)
    if wing_config.span <= 0:
        raise HTTPException(status_code=422, detail="Span must be positive")
    if wing_config.root_chord <= 0:
        raise HTTPException(status_code=422, detail="Root chord must be positive")
    if wing_config.tip_chord <= 0:
        raise HTTPException(status_code=422, detail="Tip chord must be positive")
    
    # Get solver config
    solver_config = request.solver_config or SolverConfig()
    
    # Build surfaces list for VLM solver
    surfaces = [{
        'span': wing_config.span,
        'chord_root': wing_config.root_chord,
        'chord_tip': wing_config.tip_chord,
        'sweep': wing_config.sweep,
        'dihedral': wing_config.dihedral,
        'twist': wing_config.twist,
        'num_spanwise_panels': wing_config.num_spanwise,
        'num_chordwise_panels': wing_config.num_chordwise,
    }]
    
    # Calculate freestream velocity with AoA and sideslip rotation
    alpha_rad = np.radians(load_case.angle_of_attack)
    beta_rad = np.radians(load_case.sideslip_angle)
    
    # Freestream along x-axis, rotated by AoA and sideslip
    V_inf = load_case.velocity_magnitude
    u = V_inf * np.cos(alpha_rad) * np.cos(beta_rad)
    v = V_inf * np.sin(beta_rad)
    w = -V_inf * np.sin(alpha_rad) * np.cos(beta_rad)
    freestream = np.array([u, v, w])
    
    # Create VLM solver
    config = VLMSolverConfig(
        freestream_velocity=V_inf,
        density=load_case.density,
        num_spanwise_panels=wing_config.num_spanwise,
        num_chordwise_panels=wing_config.num_chordwise,
    )
    
    operating_point = OperatingPoint(
        angle_of_attack=load_case.angle_of_attack,
        sideslip_angle=load_case.sideslip_angle,
        velocity_magnitude=V_inf,
    )
    
    try:
        # Create VLM solver with freestream along x-axis
        # The solver's _get_effective_freestream() handles AoA/sideslip rotation
        solver_freestream = np.array([V_inf, 0.0, 0.0])
        solver = SteadyVLM(surfaces, solver_freestream, config, operating_point)
        solver.solve()
        
        # Calculate forces and coefficients
        forces = solver.calculate_forces()
        coeffs = solver.calculate_coefficients()
        
        # Build wing geometry dict
        wing_geom = {
            "span": wing_config.span,
            "root_chord": wing_config.root_chord,
            "tip_chord": wing_config.tip_chord,
            "sweep": wing_config.sweep,
            "dihedral": wing_config.dihedral,
            "num_panels": wing_config.num_spanwise,
        }
        
        # Build panel list
        panels = []
        for panel in solver.panels:
            panels.append({
                "center": panel.center.tolist(),
                "normal": panel.normal.tolist(),
                "length": float(panel.length),
            })
        
        # Calculate moment coefficient properly using the solver's method
        ref_area = sum(s['span'] * (s['chord_root'] + s['chord_tip']) / 2 for s in surfaces)
        ref_chord = (wing_config.root_chord + wing_config.tip_chord) / 2
        q_inf = 0.5 * config.density * V_inf**2
        
        # Get moment coefficient from solver (about quarter chord by default)
        moment_coeff = coeffs['CM']
        
        # Convert coefficient to moment force: M = Cm * q * S * c
        moment_force = moment_coeff * q_inf * ref_area * ref_chord
        
        result = AnalysisResult(
            success=True,
            load_case_id=request.load_case_id,
            solver_config=solver_config,
            coefficients={
                "cl": float(coeffs['CL']),
                "cd": float(coeffs['CD']),
                "cm": float(moment_coeff),
            },
            forces={
                "lift": float(forces['total_lift']),
                "drag": float(forces['total_drag']),
                "moment": float(moment_force),
            },
            wing_geometry=wing_geom,
            panels=panels,
        )
        
        return result
        
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=f"Solver failed: {str(e)}")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"Invalid geometry: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.get("/status")
async def get_solver_status():
    """
    Get the current status of the solver.
    
    Returns:
        Solver status information
    """
    return {
        "status": "ready",
        "solver_type": "vlm",
        "version": "0.1.0",
        "available_configs": list(_solver_configs.keys())
    }
