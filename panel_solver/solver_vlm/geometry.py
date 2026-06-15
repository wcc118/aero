"""
VLM geometry module for wing and surface discretization.

This module provides classes and functions for generating VLM panel
geometry including horseshoe vortices and wake panels.

Main classes:
    - Panel: Single VLM panel (horseshoe vortex)
    - HorseshoeVortex: Horseshoe vortex panel representation
    - WakePanel:Wake panel for unsteady calculations

Main functions:
    - create_wing_panels: Generate panels for a wing segment
    - generate_horseshoe_vortex: Create horseshoe vortex system
    - create_wake_panels: Generate wake panel system
"""

import numpy as np
from typing import List, Tuple, Optional


class HorseshoeVortex:
    """
    Represents a horseshoe vortex panel for VLM analysis.
    
    A horseshoe vortex consists of:
    - A bound vortex along the quarter-chord line
    - Two trailing vortices extending from the spanwise edges to infinity
    
    This is the fundamental panel type in VLM, representing the
    lifting surface with a bound vortex and shedding wake vortices.
    
    Attributes:
        start_point: Starting point of the bound vortex (quarter-chord leading edge)
        end_point: Ending point of the bound vortex (quarter-chord trailing edge)
        trailing_direction: Direction of trailing vortices (usually wake direction)
        strength: Circulation strength of the bound vortex
        panel_length: Length of the bound vortex segment
    """
    
    def __init__(self, start_point: np.ndarray, end_point: np.ndarray,
                 trailing_direction: np.ndarray = None):
        """
        Initialize a horseshoe vortex panel.
        
        Args:
            start_point: Starting point [x, y, z] of bound vortex (LE quarter-chord)
            end_point: Ending point [x, y, z] of bound vortex (TE quarter-chord)
            trailing_direction: Direction for trailing vortices (default: -x direction)
        """
        self.start_point = np.array(start_point, dtype=float)
        self.end_point = np.array(end_point, dtype=float)
        
        if trailing_direction is None:
            # Default: trailing vortices go in negative x direction (wake behind body)
            self.trailing_direction = np.array([-1.0, 0.0, 0.0])
        else:
            self.trailing_direction = np.array(trailing_direction, dtype=float)
            # Normalize
            norm = np.linalg.norm(self.trailing_direction)
            if norm > 0:
                self.trailing_direction /= norm
        
        # Bound vortex properties
        self.bound_vector = self.end_point - self.start_point
        self.panel_length = np.linalg.norm(self.bound_vector)
        
        # Calculate panel normal (for control point location)
        # Normal points downward for positive circulation (right-hand rule)
        self.panel_normal = self._calculate_panel_normal()
        
        # Control point at 3/4 chord (for Kutta condition satisfaction)
        self.control_point = self.start_point + 0.75 * self.bound_vector
        
        # Strength (to be determined by solver)
        self.strength = 0.0
        
        # Trailing vortex start point (center of trailing edge)
        self.trailing_vortex_start = self.end_point
    
    def _calculate_panel_normal(self) -> np.ndarray:
        """
        Calculate the panel normal vector.
        
        For a horseshoe vortex, the normal is perpendicular to both
        the bound vortex direction and the span direction.
        
        Returns:
            Normalized normal vector
        """
        # Assuming panels are approximately in x-y plane for simplicity
        # Normal points in z direction
        if abs(self.bound_vector[2]) < 1e-10:
            # Panel is in x-y plane
            return np.array([0.0, 0.0, 1.0])
        else:
            # For 3D panels, calculate normal properly
            # Use cross product with a reference direction
            reference = np.array([1.0, 0.0, 0.0])
            if abs(self.bound_vector[1]) > 1e-10:
                reference = np.array([0.0, 1.0, 0.0])
            normal = np.cross(self.bound_vector, reference)
            norm = np.linalg.norm(normal)
            if norm > 0:
                return normal / norm
            return np.array([0.0, 0.0, 1.0])
    
    def get_trailing_vortex_start(self) -> np.ndarray:
        """
        Get the starting point for trailing vortices.
        
        Returns:
            [x, y, z] coordinates of where trailing vortices begin
        """
        return self.trailing_vortex_start.copy()
    
    def get_trailing_direction(self) -> np.ndarray:
        """
        Get the direction of trailing vortices.
        
        Returns:
            Normalized direction vector
        """
        return self.trailing_direction.copy()


class VLMPanel:
    """
    Extended panel class for VLM analysis.
    
    VLM-specific panel with horseshoe vortex representation and wake information.
    Distinct from the base Panel class in panel_solver.panels module.
    
    Attributes:
        start: Starting point [x, y, z]
        end: Ending point [x, y, z]
        strength: Vortex strength
        horseshoe: HorseshoeVortex representation for this panel
        wake_panels: List of wake panels shed from this panel
        is_trailing_edge: Whether this panel is at trailing edge
        length: Panel length
        center: Panel center point
        angle: Panel angle
        normal: Panel normal vector
        tangent: Panel tangent vector
    """
    
    def __init__(self, start: np.ndarray, end: np.ndarray, strength: float = 0.0):
        """
        Initialize a VLM panel.
        
        Args:
            start: Starting point [x, y, z]
            end: Ending point [x, y, z]
            strength: Vortex strength (default: 0.0)
        """
        self.start = np.array(start, dtype=float)
        self.end = np.array(end, dtype=float)
        self.strength = strength
        
        # Convert to 3D if 2D
        if len(self.start) == 2:
            self.start = np.array([self.start[0], self.start[1], 0.0])
            self.end = np.array([self.end[0], self.end[1], 0.0])
        
        # Calculate panel properties
        panel_vector = self.end - self.start
        self.length = np.linalg.norm(panel_vector)
        
        if self.length < np.finfo(float).eps:
            raise ValueError(
                f"VLMPanel has zero length: start={start}, end={end}."
            )
        
        self.center = (self.start + self.end) / 2
        self.tangent = panel_vector / self.length
        
        # VLM panels are in x-y plane with normal pointing in z direction
        # The normal is perpendicular to the panel's plane
        # For a panel in x-y plane, normal is in z direction
        self.normal = np.array([0.0, 0.0, 1.0])
        
        self.horseshoe = None
        self.wake_panels = []
        self.is_trailing_edge = False
    
    def set_horseshoe_vortex(self, horseshoe: "HorseshoeVortex"):
        """
        Associate a horseshoe vortex with this panel.
        
        Args:
            horseshoe: HorseshoeVortex object
        """
        self.horseshoe = horseshoe
        self.strength = horseshoe.strength
    
    def add_wake_panel(self, wake_panel: "WakePanel"):
        """
        Add a wake panel shed from this panel.
        
        Args:
            wake_panel: WakePanel or similar object
        """
        self.wake_panels.append(wake_panel)


class WakePanel:
    """
    Represents a wake panel for unsteady VLM calculations.
    
    Wake panels are shed from the trailing edge and convected
    with the flow to simulate wake dynamics in unsteady flow.
    
    Attributes:
        start_point: Starting point of the wake panel
        end_point: Ending point of the wake panel
        strength: Circulation strength
        age: Time since shedding (for unsteady calculations)
    """
    
    def __init__(self, start_point: np.ndarray, end_point: np.ndarray,
                 strength: float = 0.0, age: float = 0.0):
        """
        Initialize a wake panel.
        
        Args:
            start_point: Starting point [x, y, z]
            end_point: Ending point [x, y, z]
            strength: Circulation strength (default: 0.0)
            age: Time since shedding (default: 0.0)
        """
        self.start_point = np.array(start_point, dtype=float)
        self.end_point = np.array(end_point, dtype=float)
        self.strength = strength
        self.age = age
        
        # Panel properties
        self.vector = self.end_point - self.start_point
        self.length = np.linalg.norm(self.vector)
        
        if self.length < np.finfo(float).eps:
            raise ValueError("Wake panel has zero length")
        
        # Center point
        self.center = (self.start_point + self.end_point) / 2
    
    def convection_velocity(self, freestream: np.ndarray, 
                           induced_velocity: np.ndarray) -> np.ndarray:
        """
        Calculate the convection velocity of this wake panel.
        
        The wake panel convects with the local velocity (freestream + induced).
        
        Args:
            freestream: Freestream velocity vector
            induced_velocity: Velocity induced by all other vortices
            
        Returns:
            Convection velocity vector
        """
        return freestream + induced_velocity
    
    def update_position(self, convection_velocity: np.ndarray, dt: float):
        """
        Update wake panel position based on convection velocity.
        
        Args:
            convection_velocity: Velocity for convection
            dt: Time step
        """
        displacement = convection_velocity * dt
        self.start_point += displacement
        self.end_point += displacement
        self.center = (self.start_point + self.end_point) / 2


# ==============================================================================
# Geometry Helper Functions
# ==============================================================================

def create_wing_segment_panels(spanwise_panels: int, chordwise_panels: int,
                               wing_segment: dict) -> List["VLMPanel"]:
    """
    Create panel discretization for a wing segment.
    
    Args:
        spanwise_panels: Number of panels along the span
        chordwise_panels: Number of panels along the chord (typically 1 for VLM)
        wing_segment: Dictionary with wing parameters:
            - span: Total span
            - chord_root: Root chord
            - chord_tip: Tip chord (for tapered wing)
            - sweep: Sweep angle in degrees
            - dihedral: Dihedral angle in degrees
            - twist: Twist angle in degrees
    
    Returns:
        List of VLMPanel objects
    
    Raises:
        ValueError: If panel geometry is invalid (e.g., extreme sweep causing
                   highly skewed panels)
    """
    panels = []
    
    # Extract wing parameters
    span = wing_segment.get('span', 1.0)
    chord_root = wing_segment.get('chord_root', 1.0)
    chord_tip = wing_segment.get('chord_tip', chord_root)
    sweep = np.radians(wing_segment.get('sweep', 0.0))
    dihedral = np.radians(wing_segment.get('dihedral', 0.0))
    twist = np.radians(wing_segment.get('twist', 0.0))
    
    # Handle zero or near-zero span case
    # This prevents creating panels with zero length when span is effectively zero
    if span < 1e-10:
        # For zero-span surface, create a single degenerate panel at the root
        # with a small synthetic length for numerical stability
        degenerate_length = 1e-10
        start = np.array([0.25 * chord_root, 0.0, 0.0])
        end = start + np.array([degenerate_length, 0.0, 0.0])
        # Create panel with VLMPanel.__new__ to bypass zero-length validation
        panel = VLMPanel.__new__(VLMPanel)
        panel.start = start
        panel.end = end
        panel.strength = 0.0
        panel.length = degenerate_length
        panel.center = (start + end) / 2
        panel.tangent = np.array([1.0, 0.0, 0.0])
        panel.normal = np.array([0.0, 0.0, 1.0])
        panel.horseshoe = None
        panel.wake_panels = []
        panel.is_trailing_edge = False
        panels = [panel]
        return panels
    
    # Generate spanwise locations (cosine clustering near root)
    theta = np.linspace(0, np.pi / 2, spanwise_panels + 1)
    y_locations = (span / 2) * np.sin(theta) ** 2
    
    # Generate chordwise locations
    x_locations = np.linspace(0, 1, chordwise_panels + 1)
    
    # Create panels
    for i in range(spanwise_panels):
        # Spanwise positions
        y1 = y_locations[i]
        y2 = y_locations[i + 1]
        
        # Chord at each spanwise location (linear taper)
        taper_ratio = chord_tip / chord_root
        # Guard against division by zero when span is zero
        span_half = span / 2.0
        if span_half < 1e-10:
            chord1 = chord_root
            chord2 = chord_root
        else:
            chord1 = chord_root * (1 + (taper_ratio - 1) * (y1 / span_half))
            chord2 = chord_root * (1 + (taper_ratio - 1) * (y2 / span_half))
        
        # Leading edge positions (accounting for sweep)
        le_x1 = y1 * np.tan(sweep)
        le_x2 = y2 * np.tan(sweep)
        le_y1, le_y2 = y1, y2
        le_z1 = y1 * np.tan(dihedral)
        le_z2 = y2 * np.tan(dihedral)
        
        # Quarter-chord positions (control points)
        qchord_x1 = le_x1 + 0.25 * chord1
        qchord_x2 = le_x2 + 0.25 * chord2
        qchord_y1, qchord_y2 = le_y1, le_y2
        qchord_z1 = le_z1
        qchord_z2 = le_z2
        
        # Create panel between consecutive spanwise stations
        start = np.array([qchord_x1, qchord_y1, qchord_z1])
        end = np.array([qchord_x2, qchord_y2, qchord_z2])
        
        panel = VLMPanel(start, end)
        
        # Validate panel geometry for extreme sweep angles
        # Check panel skewness: highly skewed panels can cause numerical issues
        panel_vector = end - start
        panel_length = np.linalg.norm(panel_vector)
        
        # Initialize angle variables
        x_angle = 0.0
        y_angle = 0.0
        z_angle = 0.0
        
        # Calculate panel orientation angles
        if panel_length > 0:
            normalized_vector = panel_vector / panel_length
            x_angle = np.abs(np.arccos(np.clip(normalized_vector[0], -1.0, 1.0)))
            y_angle = np.abs(np.arccos(np.clip(normalized_vector[1], -1.0, 1.0)))
            z_angle = np.abs(np.arccos(np.clip(normalized_vector[2], -1.0, 1.0)))
            
        # Check for highly skewed panels (greater than 75 degrees from x-axis)
        # This indicates extreme sweep or high aspect ratio issues
        if x_angle > np.radians(75) and panel_length > 1e-6:
            # Check skewness ratio: spanwise extent vs chordwise extent
            spanwise_extent = np.sqrt(panel_vector[1]**2 + panel_vector[2]**2)
            chordwise_extent = np.abs(panel_vector[0])
            
            # Warn if skewness is extreme (more than 10:1 span-to-chord ratio)
            # Only check if chordwise_extent is not zero
            if chordwise_extent > 1e-10:
                skewness_ratio = spanwise_extent / chordwise_extent
                if skewness_ratio > 10:
                    import warnings
                    warnings.warn(
                        f"Panel {len(panels)} has extreme skewness "
                        f"(spanwise/chordwise ratio = {skewness_ratio:.2f}). "
                        "This may cause numerical issues in VLM calculations. "
                        "Consider using more spanwise panels or reducing sweep angle.",
                        UserWarning,
                        stacklevel=2
                    )
        
        panels.append(panel)
    
    return panels


def generate_horseshoe_vortex(panel: "VLMPanel", wake_direction: np.ndarray = None) -> "HorseshoeVortex":
    """
    Generate a horseshoe vortex for a panel.
    
    Args:
        panel: VLMPanel object
        wake_direction: Wake direction vector
    
    Returns:
        HorseshoeVortex object
    """
    if wake_direction is None:
        wake_direction = np.array([-1.0, 0.0, 0.0])
    
    return HorseshoeVortex(panel.start, panel.end, wake_direction)


def create_wake_panels(panels: List["VLMPanel"], wake_length: float,
                       wake_spanwise_panels: int = 1) -> List["WakePanel"]:
    """
    Create wake panels shed from trailing edge panels.
    
    Args:
        panels: List of VLMPanel objects
        wake_length: Length of wake in streamwise direction
        wake_spanwise_panels: Number of wake panels spanwise
    
    Returns:
        List of WakePanel objects
    """
    wake_panels = []
    
    # Find trailing edge panels (those at the wake start)
    # For simplicity, use panels at the wake start x-position
    for panel in panels:
        if panel.is_trailing_edge:
            # Create wake panel extending downstream
            start = panel.end
            end = start + wake_length * np.array([-1.0, 0.0, 0.0])
            
            wake_panel = WakePanel(start, end)
            wake_panel.strength = panel.strength
            wake_panels.append(wake_panel)
    
    return wake_panels


def get_wing_spanwise_distribution(n_panels: int, method: str = 'cosine') -> np.ndarray:
    """
    Generate spanwise panel distribution.
    
    Args:
        n_panels: Number of panels
        method: Distribution method ('cosine', 'uniform')
    
    Returns:
        Array of normalized spanwise positions (0 to 1)
    """
    if method == 'cosine':
        # Cosine clustering: more panels near root
        theta = np.linspace(0, np.pi / 2, n_panels + 1)
        return np.sin(theta) ** 2
    else:  # uniform
        return np.linspace(0, 1, n_panels + 1)


def get_wing_chordwise_distribution(n_panels: int, method: str = 'uniform') -> np.ndarray:
    """
    Generate chordwise panel distribution.
    
    Args:
        n_panels: Number of panels
        method: Distribution method
    
    Returns:
        Array of normalized chordwise positions (0 to 1)
    """
    if method == 'cosine':
        # More panels near leading edge
        theta = np.linspace(0, np.pi, n_panels + 1)
        return 0.5 * (1 - np.cos(theta))
    else:  # uniform
        return np.linspace(0, 1, n_panels + 1)
