"""
Load Case Management API Endpoints.

This module provides REST endpoints for managing load cases in the Aero GUI.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, field_validator
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime
import json
import os
import shutil
import logging

router = APIRouter()

# Set up logging
logger = logging.getLogger(__name__)

# JSON file path for persistence
JSON_FILE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "load_cases.json"
)


# ============ Data Models ============

class LoadCase(BaseModel):
    """Represents a load case configuration."""
    model_config = ConfigDict(
        json_encoders={
            datetime: lambda v: v.isoformat()
        }
    )
    id: str
    name: str
    description: Optional[str] = None
    # Flight conditions
    angle_of_attack: float = 0.0
    sideslip_angle: float = 0.0
    velocity_magnitude: float = 10.0
    altitude: float = 0.0
    # Wing geometry parameters
    span: float = 72.0
    root_chord: float = 12.0
    tip_chord: float = 6.0
    sweep: float = 0.0
    dihedral: float = 0.0
    twist: float = 0.0
    airfoil: str = "0012"
    num_spanwise: int = 10
    num_chordwise: int = 5
    density: float = 1.225
    viscosity: float = 1.5e-5
    created_at: str = ""
    updated_at: str = ""

    # Pydantic V2 field validators
    @field_validator('span', 'root_chord', 'tip_chord')
    @classmethod
    def validate_positive_dim(cls, v: float) -> float:
        """Validate that dimension values are positive."""
        if v is not None and v <= 0:
            raise ValueError('must be positive')
        return v

    @field_validator('angle_of_attack', 'sideslip_angle', 'sweep', 'dihedral', 'twist')
    @classmethod
    def validate_angle_range(cls, v: float) -> float:
        """Validate that angle values are between -180 and 180 degrees."""
        if v is not None and (v < -180 or v > 180):
            raise ValueError('angle must be between -180 and 180 degrees')
        return v


class LoadCaseCreate(BaseModel):
    """Request model for creating a load case."""
    name: str
    description: Optional[str] = None
    # Flight conditions
    angle_of_attack: Optional[float] = 0.0
    sideslip_angle: Optional[float] = 0.0
    velocity_magnitude: Optional[float] = 10.0
    altitude: Optional[float] = 0.0
    # Wing geometry parameters
    span: Optional[float] = 72.0
    root_chord: Optional[float] = 12.0
    tip_chord: Optional[float] = 6.0
    sweep: Optional[float] = 0.0
    dihedral: Optional[float] = 0.0
    twist: Optional[float] = 0.0
    airfoil: Optional[str] = "0012"
    num_spanwise: Optional[int] = 10
    num_chordwise: Optional[int] = 5

    # Pydantic V2 field validators - validate input data before creating LoadCase
    
    @field_validator('span', 'root_chord', 'tip_chord')
    @classmethod
    def validate_positive_dim(cls, v: float) -> float:
        """Validate that dimension values are positive."""
        if v <= 0:
            raise ValueError('must be positive')
        return v

    @field_validator('angle_of_attack', 'sideslip_angle', 'sweep', 'dihedral', 'twist')
    @classmethod
    def validate_angle_range(cls, v: float) -> float:
        """Validate that angle values are between -180 and 180 degrees."""
        if v < -180 or v > 180:
            raise ValueError('angle must be between -180 and 180 degrees')
        return v


class LoadCaseUpdate(BaseModel):
    """Request model for updating a load case."""
    name: Optional[str] = None
    description: Optional[str] = None
    angle_of_attack: Optional[float] = None
    sideslip_angle: Optional[float] = None
    velocity_magnitude: Optional[float] = None
    altitude: Optional[float] = None
    # Wing geometry parameters
    span: Optional[float] = None
    root_chord: Optional[float] = None
    tip_chord: Optional[float] = None
    sweep: Optional[float] = None
    dihedral: Optional[float] = None
    twist: Optional[float] = None
    airfoil: Optional[str] = None
    num_spanwise: Optional[int] = None
    num_chordwise: Optional[int] = None

    # Pydantic V2 field validators - validate input data
    
    @field_validator('span', 'root_chord', 'tip_chord')
    @classmethod
    def validate_positive_dim(cls, v: float) -> float:
        """Validate that dimension values are positive."""
        if v is not None and v <= 0:
            raise ValueError('must be positive')
        return v

    @field_validator('angle_of_attack', 'sideslip_angle', 'sweep', 'dihedral', 'twist')
    @classmethod
    def validate_angle_range(cls, v: float) -> float:
        """Validate that angle values are between -180 and 180 degrees."""
        if v is not None and (v < -180 or v > 180):
            raise ValueError('angle must be between -180 and 180 degrees')
        return v


class LoadCaseListResponse(BaseModel):
    """Response model for listing load cases."""
    load_cases: List[LoadCase]
    total: int


# ============ In-Memory Storage ============

# In-memory storage for load cases
_load_cases: Dict[str, LoadCase] = {}


# ============ JSON Persistence Functions ============

def _ensure_data_dir():
    """Ensure the data directory exists."""
    data_dir = os.path.dirname(JSON_FILE_PATH)
    os.makedirs(data_dir, exist_ok=True)


def _backup_corrupted_file(filepath: str, error_info: str):
    """Backup a corrupted file and log detailed error.
    
    Args:
        filepath: Path to the corrupted file
        error_info: Description of the error encountered
    """
    if not os.path.exists(filepath):
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = f"{filepath}.corrupted.{timestamp}"
    
    try:
        shutil.copy2(filepath, backup_path)
        logger.error(
            f"JSON file '{filepath}' is corrupted ({error_info}). "
            f"Backup created at '{backup_path}'. Starting with empty load cases."
        )
    except Exception as backup_error:
        logger.error(
            f"JSON file '{filepath}' is corrupted ({error_info}). "
            f"Failed to create backup: {backup_error}. Starting with empty load cases."
        )


def save_to_file():
    """Save load cases to JSON file."""
    _ensure_data_dir()
    
    # Convert LoadCase objects to dicts
    cases_data = {}
    for case_id, case in _load_cases.items():
        cases_data[case_id] = case.model_dump()
    
    with open(JSON_FILE_PATH, 'w') as f:
        json.dump(cases_data, f, indent=2)


def load_from_file():
    """Load load cases from JSON file."""
    global _load_cases
    _load_cases = {}
    
    if not os.path.exists(JSON_FILE_PATH):
        return
    
    try:
        with open(JSON_FILE_PATH, 'r') as f:
            cases_data = json.load(f)
        
        for case_id, case_data in cases_data.items():
            _load_cases[case_id] = LoadCase(**case_data)
            
    except json.JSONDecodeError as e:
        _backup_corrupted_file(
            JSON_FILE_PATH,
            f"JSONDecodeError at line {e.lineno}, column {e.colno}: {e.msg}"
        )
    except Exception as e:
        _backup_corrupted_file(JSON_FILE_PATH, str(e))


# ============ Helper Functions ============

def _get_next_id() -> str:
    """Generate the next unique ID for a load case."""
    if not _load_cases:
        return "LC001"
    
    max_id = max(int(k[2:]) for k in _load_cases.keys() if k.startswith("LC"))
    return f"LC{max_id + 1:03d}"


def _normalize_angle(angle: float) -> float:
    """Normalize angle to [-180, 180] degrees."""
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


# Initialize: load from file on startup
load_from_file()


# ============ API Endpoints ============

@router.get("/list", response_model=LoadCaseListResponse)
async def list_load_cases_endpoint():
    """
    List all load cases (new endpoint with explicit /list path).
    
    Returns:
        List of all load cases
    """
    return LoadCaseListResponse(
        load_cases=list(_load_cases.values()),
        total=len(_load_cases)
    )


@router.get("/", response_model=LoadCaseListResponse)
async def list_load_cases():
    """
    List all load cases.
    
    Deprecated: Use /list instead.
    
    Returns:
        List of all load cases
    """
    return LoadCaseListResponse(
        load_cases=list(_load_cases.values()),
        total=len(_load_cases)
    )


@router.get("/{case_id}", response_model=LoadCase)
async def get_load_case(case_id: str):
    """
    Get a specific load case.
    
    Args:
        case_id: The ID of the load case
        
    Returns:
        The requested load case
        
    Raises:
        HTTPException: If load case not found
    """
    if case_id not in _load_cases:
        raise HTTPException(status_code=404, detail=f"Load case '{case_id}' not found")
    
    return _load_cases[case_id]


@router.post("/", response_model=LoadCase, status_code=201)
async def create_load_case(case: LoadCaseCreate):
    """
    Create a new load case.
    
    Args:
        case: Load case data
        
    Returns:
        The created load case
    """
    try:
        case_id = _get_next_id()
        
        new_case = LoadCase(
            id=case_id,
            name=case.name,
            description=case.description,
            angle_of_attack=_normalize_angle(case.angle_of_attack or 0.0),
            sideslip_angle=_normalize_angle(case.sideslip_angle or 0.0),
            velocity_magnitude=case.velocity_magnitude or 10.0,
            altitude=case.altitude or 0.0,
            span=case.span or 72.0,
            root_chord=case.root_chord or 12.0,
            tip_chord=case.tip_chord or 6.0,
            sweep=_normalize_angle(case.sweep or 0.0),
            dihedral=_normalize_angle(case.dihedral or 0.0),
            twist=_normalize_angle(case.twist or 0.0),
            airfoil=case.airfoil or "0012",
            num_spanwise=case.num_spanwise or 10,
            num_chordwise=case.num_chordwise or 5,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        )
        
        _load_cases[case_id] = new_case
        save_to_file()
        
        return new_case
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create load case: {str(e)}")


@router.put("/{case_id}", response_model=LoadCase)
async def update_load_case(case_id: str, case: LoadCaseUpdate):
    """
    Update an existing load case.
    
    Args:
        case_id: The ID of the load case to update
        case: Update data
        
    Returns:
        The updated load case
        
    Raises:
        HTTPException: If load case not found or validation error
    """
    if case_id not in _load_cases:
        raise HTTPException(status_code=404, detail=f"Load case '{case_id}' not found")
    
    try:
        existing = _load_cases[case_id]
        
        # Update fields if provided
        update_data = case.model_dump(exclude_unset=True)
        for field, value in update_data.items():
            if field in ("angle_of_attack", "sideslip_angle", "sweep", "dihedral", "twist") and value is not None:
                setattr(existing, field, _normalize_angle(value))
            elif value is not None:
                setattr(existing, field, value)
        
        existing.updated_at = datetime.now().isoformat()
        
        save_to_file()
        return existing
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update load case: {str(e)}")


@router.delete("/{case_id}", status_code=204)
async def delete_load_case(case_id: str):
    """
    Delete a load case.
    
    Args:
        case_id: The ID of the load case to delete
        
    Raises:
        HTTPException: If load case not found
    """
    if case_id not in _load_cases:
        raise HTTPException(status_code=404, detail=f"Load case '{case_id}' not found")
    
    del _load_cases[case_id]
    save_to_file()
    
    return None


@router.get("/{case_id}/analysis")
async def analyze_load_case(case_id: str):
    """
    Get analysis results for a load case.
    
    Args:
        case_id: The ID of the load case
        
    Returns:
        Analysis results for the load case
        
    Raises:
        HTTPException: If load case not found
    """
    if case_id not in _load_cases:
        raise HTTPException(status_code=404, detail=f"Load case '{case_id}' not found")
    
    case = _load_cases[case_id]
    
    # Return mock analysis results
    # In a real implementation, this would call the VLM solver
    return {
        "load_case_id": case_id,
        "load_case_name": case.name,
        "angle_of_attack_deg": case.angle_of_attack,
        "sideslip_angle_deg": case.sideslip_angle,
        "analysis": {
            "lift_coefficient": 0.5 + 0.1 * case.angle_of_attack,
            "drag_coefficient": 0.02 + 0.001 * case.angle_of_attack ** 2,
            "moment_coefficient": -0.01 + 0.002 * case.angle_of_attack,
            "stall_margin": 15.0 - abs(case.angle_of_attack)
        }
    }


@router.post("/clear", status_code=200)
async def clear_all_load_cases():
    """
    Clear all load cases.
    
    Returns:
        Status message
    """
    _load_cases.clear()
    save_to_file()
    return {"message": "All load cases cleared", "total": 0}
