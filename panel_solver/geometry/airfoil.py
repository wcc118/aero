"""
Airfoil module for wing geometry generation.

This module provides airfoil handling capabilities including:
- NACA 4-digit airfoil generation
- Custom airfoil loading
- Airfoil transformations (scale, rotate, translate)
- Airfoil interpolation for taper calculations

Main classes:
    - Airfoil: Base airfoil representation with transformation methods

Note: This module defines its own Airfoil class for use with WingGeometry.
For backward compatibility, it also re-exports from panel_solver.geometry.
"""

import numpy as np
from typing import Optional, Tuple, List


class Airfoil:
    """
    Represents an airfoil geometry with coordinates and transformation capabilities.
    
    This is a lightweight version of the main geometry module Airfoil class,
    specifically designed for wing geometry generation.
    
    Attributes:
        x: X-coordinates of airfoil points (leading edge at origin)
        y: Y-coordinates of airfoil points
        name: Name of the airfoil (e.g., 'NACA 0012')
    """
    
    def __init__(self, x, y, name: str = "Airfoil"):
        """
        Initialize an Airfoil object.
        
        Args:
            x: X-coordinates of airfoil points
            y: Y-coordinates of airfoil points
            name: Optional name for the airfoil
        """
        self.x = np.array(x, dtype=float)
        self.y = np.array(y, dtype=float)
        self.name = name
    
    def scale(self, factor: float, name_suffix: str = None) -> "Airfoil":
        """
        Scale the airfoil by a factor.
        
        Args:
            factor: Scaling factor
            name_suffix: Optional suffix for new airfoil name
            
        Returns:
            New Airfoil object with scaled coordinates
        """
        new_airfoil = Airfoil(
            self.x * factor,
            self.y * factor,
            name=f"{self.name} scaled {factor:.2f}x"
        )
        if name_suffix:
            new_airfoil.name = f"{self.name} {name_suffix}"
        return new_airfoil
    
    def translate(self, dx: float, dy: float, name_suffix: str = None) -> "Airfoil":
        """
        Translate the airfoil by a displacement vector.
        
        Args:
            dx: X-direction translation
            dy: Y-direction translation
            name_suffix: Optional suffix for new airfoil name
            
        Returns:
            New Airfoil object with translated coordinates
        """
        new_airfoil = Airfoil(
            self.x + dx,
            self.y + dy,
            name=f"{self.name} translated ({dx:.3f},{dy:.3f})"
        )
        if name_suffix:
            new_airfoil.name = f"{self.name} {name_suffix}"
        return new_airfoil
    
    def rotate(self, angle_deg: float, center: Optional[Tuple[float, float]] = None,
               name_suffix: str = None) -> "Airfoil":
        """
        Rotate the airfoil about a point.
        
        Args:
            angle_deg: Rotation angle in degrees (positive = counterclockwise)
            center: Rotation center (x, y). If None, use origin
            name_suffix: Optional suffix for new airfoil name
            
        Returns:
            New Airfoil object with rotated coordinates
        """
        angle_rad = np.radians(angle_deg)
        cos_theta = np.cos(angle_rad)
        sin_theta = np.sin(angle_rad)
        
        # Rotation center (default: origin)
        if center is None:
            cx, cy = 0.0, 0.0
        else:
            cx, cy = center
        
        # Translate to origin, rotate, translate back
        x_rel = self.x - cx
        y_rel = self.y - cy
        
        x_new = x_rel * cos_theta - y_rel * sin_theta + cx
        y_new = x_rel * sin_theta + y_rel * cos_theta + cy
        
        new_airfoil = Airfoil(
            x_new, y_new,
            name=f"{self.name} rotated {angle_deg:.1f}deg"
        )
        if name_suffix:
            new_airfoil.name = f"{self.name} {name_suffix}"
        return new_airfoil
    
    def coordinates(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the airfoil coordinates.
        
        Returns:
            Tuple of (x, y) coordinate arrays
        """
        return self.x.copy(), self.y.copy()
    
    def chord(self) -> float:
        """
        Calculate the chord length of the airfoil.
        
        Returns:
            Chord length (maximum x - minimum x)
        """
        return float(np.max(self.x) - np.min(self.x))
    
    def normalized_coordinates(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the airfoil coordinates normalized by chord length.
        
        Returns:
            Tuple of (x/c, y/c) coordinate arrays
        """
        chord_len = self.chord()
        if chord_len == 0:
            chord_len = 1.0  # Avoid division by zero
        return self.x / chord_len, self.y / chord_len
    
    def interpolate_to_chord(self, new_chord: float) -> "Airfoil":
        """
        Interpolate airfoil to a new chord length.
        
        Args:
            new_chord: Target chord length
            
        Returns:
            New Airfoil object with interpolated coordinates
        """
        current_chord = self.chord()
        if current_chord == 0:
            raise ValueError("Cannot interpolate airfoil with zero chord")
        
        scale_factor = new_chord / current_chord
        return self.scale(scale_factor)


# ==============================================================================
# NACA Airfoil Generation Functions
# ==============================================================================

def generate_naca_4digit(digits: str, n_points: int = 100,
                         cosine_clustering: bool = True) -> Airfoil:
    """
    Generate coordinates for a NACA 4-digit airfoil.
    
    The NACA 4-digit airfoil notation is: MPTT
    - M: Maximum camber as percentage of chord (0-10%)
    - P: Location of maximum camber as percentage of chord (0-100%)
    - TT: Thickness as percentage of chord (0-40%)
    
    Args:
        digits: 4-digit string (e.g., '0012', '2412')
        n_points: Number of points to generate
        cosine_clustering: If True, cluster more points near leading edge
        
    Returns:
        Airfoil object with generated coordinates
        
    Raises:
        ValueError: If digits is not a 4-digit string
    """
    if len(digits) != 4:
        raise ValueError("NACA digits must be a 4-digit string")
    
    m = int(digits[0]) * 0.01  # Max camber %
    p = int(digits[1]) * 0.1   # Max camber location %
    t = int(digits[2:]) * 0.01 # Thickness %
    
    # Generate x coordinates
    if cosine_clustering:
        # Cosine clustering for more points near leading edge
        theta = np.linspace(0, np.pi, n_points)
        x = 0.5 * (1 - np.cos(theta))
    else:
        # Uniform distribution
        x = np.linspace(0, 1, n_points)
    
    # Calculate thickness distribution
    yt = 5 * t * (
        0.2969 * np.sqrt(x) -
        0.1260 * x -
        0.3516 * x**2 +
        0.2843 * x**3 -
        0.1015 * x**4
    )
    
    if m == 0 and p == 0:
        # Symmetric airfoil (no camber)
        y_upper = yt
        y_lower = -yt
    else:
        # Cambered airfoil
        # Camber line and slope
        yc = np.zeros_like(x)
        dyc_dx = np.zeros_like(x)
        
        for i, xi in enumerate(x):
            if xi < p:
                yc[i] = m / p**2 * (2 * p * xi - xi**2)
                dyc_dx[i] = 2 * m / p**2 * (p - xi)
            else:
                yc[i] = m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * xi - xi**2)
                dyc_dx[i] = 2 * m / (1 - p)**2 * (p - xi)
        
        # Calculate upper and lower surface coordinates
        theta_angle = np.arctan(dyc_dx)
        y_upper = yc + yt * np.cos(theta_angle)
        y_lower = yc - yt * np.cos(theta_angle)
    
    # Create airfoil object
    # Combine upper and lower surfaces (start from trailing edge, go around)
    x_coords = np.concatenate([x[::-1], x[1:]])
    y_coords = np.concatenate([y_upper[::-1], y_lower[1:]])
    
    airfoil = Airfoil(x_coords, y_coords, name=f"NACA {digits}")
    
    return airfoil


def generate_naca_4digit_symmetric(thickness: float, n_points: int = 100,
                                   cosine_clustering: bool = True) -> Airfoil:
    """
    Generate a symmetric NACA 4-digit airfoil.
    
    Args:
        thickness: Thickness as percentage of chord (e.g., 0.12 for 12%)
        n_points: Number of points to generate
        cosine_clustering: If True, cluster more points near leading edge
        
    Returns:
        Airfoil object with symmetric airfoil coordinates
    """
    # Format thickness as 2-digit string
    thickness_int = int(thickness * 100)
    digits = f"00{thickness_int:02d}"
    return generate_naca_4digit(digits, n_points, cosine_clustering)


def generate_custom_airfoil(x, y, name: str = "Custom") -> Airfoil:
    """
    Create an airfoil from custom coordinates.
    
    Args:
        x: X-coordinates of airfoil points
        y: Y-coordinates of airfoil points
        name: Name for the airfoil
        
    Returns:
        Airfoil object with custom coordinates
    """
    return Airfoil(x, y, name=name)
