"""
Configuration module for VLM solvers.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class VLMSolverConfig:
    """
    Configuration parameters for VLM solver.
    
    Attributes:
        num_spanwise_panels: Number of panels along the wing span
        num_chordwise_panels: Number of panels along the chord (typically 1 for VLM)
        wake_convection_velocity: Velocity at which wake convects downstream
        time_step: Time step for unsteady calculations
        use_mitford_wake: Whether to use Mitford's wake convection model
        freestream_velocity: Freestream velocity magnitude
        density: Fluid density
        reference_length: Reference length for coefficient calculations (chord)
        reference_area: Reference area for coefficient calculations (wing area)
        moment_reference: Reference point for moment calculations (default: quarter chord)
    """
    
    # Discretization parameters
    num_spanwise_panels: int = 10
    num_chordwise_panels: int = 1
    
    # Wake parameters
    wake_convection_velocity: float = 1.0
    use_mitford_wake: bool = False
    wake_length_factor: float = 10.0  # Multiplier for wake length relative to chord
    
    # Time-stepping parameters (for unsteady)
    time_step: float = 0.01
    num_wake_panels: int = 10  # Number of wake panels to retain
    
    #Freestream and operating conditions
    freestream_velocity: float = 1.0
    density: float = 1.0
    
    # Reference quantities for coefficients
    reference_length: Optional[float] = None
    reference_area: Optional[float] = None
    
    # Moment calculation reference point (numpy array [x, y, z])
    moment_reference: Optional[np.ndarray] = field(default_factory=lambda: np.array([0.25, 0.0, 0.0]))
    
    def get_wake_length(self, chord: float) -> float:
        """
        Calculate wake length based on chord and configuration.
        
        Args:
            chord: Reference chord length
            
        Returns:
            Wake length
        """
        return self.wake_length_factor * chord
    
    @property
    def operating_velocity(self) -> float:
        """
        Get the operating velocity magnitude.
        
        Returns:
            Freestream velocity magnitude
        """
        return self.freestream_velocity
