"""
Geometry module for airfoil and wing geometry generation.

This module provides functions for generating standard airfoil shapes,
loading airfoil coordinates from files, and manipulating geometry data.

Main classes:
    - Airfoil: Represents an airfoil geometry with coordinates and properties

Main functions:
    - generate_naca_airfoil: Generate NACA 4-digit airfoil coordinates
    - generate_naca_5digit_airfoil: Generate NACA 5-digit airfoil coordinates
    - load_airfoil_from_file: Load airfoil coordinates from a file (UFORDA, MODES)
    - load_airfoil_from_uFordA: Load airfoil from uFordA format
    - load_airfoil_from_MODES: Load airfoil from MODES format
    - transform_rotate: Rotate airfoil about a point
    - transform_translate: Translate airfoil
    - discretize_airfoil: Create panel discretization from airfoil
    - plot_airfoil: Plot airfoil geometry for visualization
"""

import numpy as np
from typing import Optional, Tuple, List, Union


class Airfoil:
    """
    Represents an airfoil geometry with coordinates and properties.
    
    Attributes:
        x: X-coordinates of airfoil points (leading edge at origin)
        y: Y-coordinates of airfoil points
        name: Name of the airfoil (e.g., 'NACA 0012')
        leading_edge: Coordinates of the leading edge
        trailing_edge: Coordinates of the trailing edge
    """
    
    def __init__(self, x, y, name="Airfoil"):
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
        self.leading_edge = self._compute_leading_edge()
        self.trailing_edge = self._compute_trailing_edge()
    
    def _compute_leading_edge(self) -> np.ndarray:
        """Compute the leading edge coordinates."""
        le_idx = np.argmin(self.x)
        return np.array([self.x[le_idx], self.y[le_idx]])
    
    def _compute_trailing_edge(self) -> np.ndarray:
        """Compute the trailing edge coordinates."""
        te_idx = np.argmax(self.x)
        return np.array([self.x[te_idx], self.y[te_idx]])
    
    def chord(self) -> float:
        """
        Calculate the chord length of the airfoil.
        
        Returns:
            Chord length (distance from leading to trailing edge)
        """
        le = self.leading_edge
        te = self.trailing_edge
        return float(np.linalg.norm(te - le))
    
    def thickness(self, x_c: float) -> float:
        """
        Calculate the local thickness at a given x/c position.
        
        The thickness is calculated as the difference between upper
        and lower surface y-coordinates at the specified x/c position.
        
        Args:
            x_c: X-coordinate normalized by chord (0 to 1)
            
        Returns:
            Local thickness at the given position
        """
        # Normalize x coordinates by chord
        x_normalized = self.x / self.chord()
        
        # Find closest x coordinate
        idx = np.argmin(np.abs(x_normalized - x_c))
        return float(self.y[idx] * 2)  # Full thickness (upper - lower)
    
    def camber_line(self, n_points: int = 200) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate the camber line of the airfoil.
        
        The camber line is the line equidistant between the upper and
        lower surfaces. This method separates the airfoil into upper
        and lower surfaces, interpolates to common x-points, and
        calculates the average y-coordinate.
        
        Args:
            n_points: Number of points to generate for the camber line
            
        Returns:
            Tuple of (x, y) coordinates of the camber line, normalized by chord
        """
        # Separate upper and lower surfaces
        # Find leading edge index
        le_idx = np.argmin(self.x)
        
        # Upper surface (from LE to TE) - ascending x
        x_u = self.x[le_idx:]
        y_u = self.y[le_idx:]
        
        # Lower surface (from TE to LE) - descending x
        x_l = self.x[:le_idx + 1][::-1]
        y_l = self.y[:le_idx + 1][::-1]
        
        # Interpolate to common x points (normalized by chord)
        chord_len = self.chord()
        x_common = np.linspace(self.x.min() / chord_len, self.x.max() / chord_len, n_points)
        y_u_interp = np.interp(x_common * chord_len, x_u, y_u)
        y_l_interp = np.interp(x_common * chord_len, x_l, y_l)
        
        # Camber line is average of upper and lower
        y_camber = (y_u_interp + y_l_interp) / 2
        
        return x_common, y_camber
    
    def camber_at(self, x_c: float) -> float:
        """
        Calculate the camber at a specific x/c position.
        
        Args:
            x_c: X-coordinate normalized by chord (0 to 1)
            
        Returns:
            Camber value at the given position
        """
        x_lin, y_camber = self.camber_line()
        idx = np.argmin(np.abs(x_lin - x_c))
        return float(y_camber[idx])
    
    def max_thickness(self) -> Tuple[float, float]:
        """
        Calculate the maximum thickness of the airfoil and its location.
        
        Returns:
            Tuple of (max_thickness, x_at_max_thickness) both normalized by chord
        """
        x_c, y_camber = self.camber_line()
        thicknesses = []
        
        # Calculate thickness at each camber line point
        x_scaled = x_c * self.chord()
        for i, xc in enumerate(x_scaled):
            if i < len(self.y) // 2:
                thicknesses.append(self.y[i] - self.y[-(i+1)])
            else:
                break
        
        if not thicknesses:
            return 0.0, 0.0
        
        max_idx = np.argmax(thicknesses)
        return float(thicknesses[max_idx] / self.chord()), float(x_c[max_idx])
    
    def max_camber(self) -> Tuple[float, float]:
        """
        Calculate the maximum camber of the airfoil and its location.
        
        Returns:
            Tuple of (max_camber, x_at_max_camber) both normalized by chord
        """
        x_camber, y_camber = self.camber_line()
        max_idx = np.argmax(np.abs(y_camber))
        return float(np.abs(y_camber[max_idx]) / self.chord()), float(x_camber[max_idx])
    
    def coordinates(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the airfoil coordinates.
        
        Returns:
            Tuple of (x, y) coordinate arrays
        """
        return self.x.copy(), self.y.copy()
    
    def normalized_coordinates(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the airfoil coordinates normalized by chord length.
        
        Returns:
            Tuple of (x/c, y/c) coordinate arrays
        """
        chord_len = self.chord()
        return self.x / chord_len, self.y / chord_len
    
    def surface_points(self, n_points: int = 200) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate evenly distributed points along the airfoil surface.
        
        Uses arc-length parameterization for more uniform distribution.
        
        Args:
            n_points: Number of points to generate
            
        Returns:
            Tuple of (x, y) coordinate arrays
        """
        # Combine upper and lower surfaces
        x_full = np.concatenate([self.x, self.x[::-1][1:-1]])
        y_full = np.concatenate([self.y, self.y[::-1][1:-1]])
        
        # Calculate cumulative arc length
        dx = np.diff(x_full)
        dy = np.diff(y_full)
        ds = np.sqrt(dx**2 + dy**2)
        s = np.concatenate([[0], np.cumsum(ds)])
        
        # Generate evenly spaced points
        s_new = np.linspace(0, s[-1], n_points)
        x_new = np.interp(s_new, s, x_full)
        y_new = np.interp(s_new, s, y_full)
        
        return x_new, y_new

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
        return transform_scale(self, scale_factor)


# ==============================================================================
# NACA Airfoil Generation Functions
# ==============================================================================

def generate_naca_4digit(digits: str, n_points: int = 200, 
                         cosine_clustering: bool = True) -> Airfoil:
    """
    Generate coordinates for a NACA 4-digit airfoil.
    
    The NACA 4-digit airfoil notation is: MPTT
    - M: Maximum camber as percentage of chord (0-10%)
    - P: Location of maximum camber as percentage of chord (0-100%)
    - TT: Thickness as percentage of chord (0-40%)
    
    The thickness distribution is calculated using the NACA 5-series
    formula:
        yt = 5 * t * (
            0.2969*sqrt(x) - 
            0.1260*x - 
            0.3516*x^2 + 
            0.2843*x^3 - 
            0.1015*x^4
        )
    
    For cambered airfoils, the camber line is calculated as:
    - For x < p: yc = (m/p^2) * (2*p*x - x^2)
    - For x >= p: yc = (m/(1-p)^2) * ((1-2*p) + 2*p*x - x^2)
    
    The upper and lower surfaces are then:
    - y_upper = yc + yt*cos(theta)
    - y_lower = yc - yt*cos(theta)
    
    Where theta = arctan(dyc/dx) is the camber line slope angle.
    
    Args:
        digits: 4-digit string (e.g., '0012', '2412')
        n_points: Number of points to generate (default: 200)
        cosine_clustering: If True, cluster more points near leading edge
        
    Returns:
        Airfoil object with generated coordinates
        
    Raises:
        ValueError: If digits is not a 4-digit string
        
    Example:
        >>> # Symmetric airfoil (no camber)
        >>> airfoil = generate_naca_4digit('0012', n_points=200)
        >>> print(airfoil.name)
        'NACA 0012'
        
        >>> # Cambered airfoil
        >>> airfoil = generate_naca_4digit('2412', n_points=150)
        >>> print(f"Max camber: {airfoil.max_camber()}")
        'Max camber: (0.02, 0.4)'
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
        camber = np.zeros_like(x)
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
        theta = np.arctan(dyc_dx)
        y_upper = yc + yt * np.cos(theta)
        y_lower = yc - yt * np.cos(theta)
        camber = yc
    
    # Create airfoil object
    # Combine upper and lower surfaces (start from trailing edge, go around)
    x_coords = np.concatenate([x[::-1], x[1:]])
    y_coords = np.concatenate([y_upper[::-1], y_lower[1:]])
    
    airfoil = Airfoil(x_coords, y_coords, name=f"NACA {digits}")
    
    return airfoil


def generate_naca_5digit(digits: str, n_points: int = 200,
                         cosine_clustering: bool = True) -> Airfoil:
    """
    Generate coordinates for a NACA 5-digit airfoil.
    
    The NACA 5-digit airfoil notation is: LLLTT
    - LLL: Camber line designation (3 digits)
    - TT: Thickness as percentage of chord
    
    The basic camber line types:
    - 'M': Two-arc camber line (parabolic)
    - 'R': Single-arc camber line
    
    Reference: NACA Report 824 (1945) - "TechnicalSpecifications for Standard 
    Series 5-Digit Airfoils"
    
    Args:
        digits: 5-digit string (e.g., '23012', '64015')
        n_points: Number of points to generate (default: 200)
        cosine_clustering: If True, cluster more points near leading edge
        
    Returns:
        Airfoil object with generated coordinates
        
    Raises:
        ValueError: If digits is not a 5-digit string
        
    Example:
        >>> airfoil = generate_naca_5digit('23012', n_points=200)
        >>> print(airfoil.name)
        'NACA 23012'
    """
    if len(digits) != 5:
        raise ValueError("NACA 5-digit must be a 5-digit string")
    
    # Parse the 5-digit code
    # LLLTT where LLL describes camber, TT is thickness
    camber_code = int(digits[:3])
    thickness = int(digits[3:]) * 0.01
    
    # Determine camber parameters from code
    # Standard NACA 5-series codes from NACA Report 824:
    # 230xx: M-camber, p=0.05 (5% chord), k1=361.4, m=0.0588*k1*p^2=0.02
    # 231xx: M-camber, p=0.05, k1=361.4, m=0.0588*k1*p^2=0.025 (different m_p)
    # 240xx: M-camber, p=0.10 (10% chord), k1=51.64
    # 241xx: M-camber, p=0.10, k1=51.64, different m_p
    # 250xx: M-camber, p=0.15 (15% chord), k1=15.957
    # 640xx: R-camber, p=0.10, k1=42.3
    # 641xx: R-camber, p=0.10, k1=42.3
    # 650xx: R-camber, p=0.15, k1=15.957
    
    camber_codes = {
        230: {'p': 0.05, 'k1': 361.4, 'basic': 'M', 'm_p': 0.02},
        231: {'p': 0.05, 'k1': 361.4, 'basic': 'M', 'm_p': 0.025},
        240: {'p': 0.10, 'k1': 51.64, 'basic': 'M', 'm_p': 0.0333},
        241: {'p': 0.10, 'k1': 51.64, 'basic': 'M', 'm_p': 0.0375},
        250: {'p': 0.15, 'k1': 15.957, 'basic': 'M', 'm_p': 0.0476},
        251: {'p': 0.15, 'k1': 15.957, 'basic': 'M', 'm_p': 0.0529},
        252: {'p': 0.15, 'k1': 15.957, 'basic': 'M', 'm_p': 0.0588},
        640: {'p': 0.10, 'k1': 42.3, 'basic': 'R', 'm_p': 0.0302},
        641: {'p': 0.10, 'k1': 42.3, 'basic': 'R', 'm_p': 0.0337},
        642: {'p': 0.10, 'k1': 42.3, 'basic': 'R', 'm_p': 0.0375},
        650: {'p': 0.15, 'k1': 15.957, 'basic': 'R', 'm_p': 0.0367},
        651: {'p': 0.15, 'k1': 15.957, 'basic': 'R', 'm_p': 0.0408},
        652: {'p': 0.15, 'k1': 15.957, 'basic': 'R', 'm_p': 0.0452},
    }
    
    code = camber_codes.get(camber_code, {'p': 0.10, 'k1': 51.64, 'basic': 'M', 'm_p': 0.0333})
    p = code['p']  # Location of max camber as fraction of chord
    basic = code['basic']
    
    # Generate x coordinates
    if cosine_clustering:
        theta = np.linspace(0, np.pi, n_points)
        x = 0.5 * (1 - np.cos(theta))
    else:
        x = np.linspace(0, 1, n_points)
    
    # Thickness distribution (same as 4-digit)
    yt = 5 * thickness * (
        0.2969 * np.sqrt(x) -
        0.1260 * x -
        0.3516 * x**2 +
        0.2843 * x**3 -
        0.1015 * x**4
    )
    
    # Camber line calculation based on NACA Report 824
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    
    # For standard lookup table values, use m_p directly as max camber
    # The value m_p is stored as a fraction (e.g., 0.02 = 2% camber)
    m = code.get('m_p', 0.0333)
    
    if basic == 'M':
        # M-camber line: Two-arc polynomial camber
        # Reference: NACA Report 824
        # For x <= p: yc = (m/p^2) * (2*p*x - x^2)
        # For x > p: yc = (m/(1-p)^2) * ((1-2*p) + 2*p*x - x^2)
        # OR alternatively (different formulation):
        # For x <= p: yc = (m/p^3) * (2*p*x^2 - x^3)
        # For x > p: yc = (m/p^3) * (p-x)^3
        
        # Use the two-arc formulation which is more commonly used
        for i, xi in enumerate(x):
            if xi <= p:
                yc[i] = (m / p**2) * (2 * p * xi - xi**2)
                dyc_dx[i] = (2 * m / p**2) * (p - xi)
            else:
                yc[i] = (m / (1 - p)**2) * ((1 - 2 * p) + 2 * p * xi - xi**2)
                dyc_dx[i] = (2 * m / (1 - p)**2) * (xi - 1 + p)
    
    elif basic == 'R':
        # R-camber line: Single-arc camber
        # Formula: yc = (m/p^2) * (2*p*x - x^2) for x <= p
        #          yc = m for x > p (constant camber)
        for i, xi in enumerate(x):
            if xi <= p:
                yc[i] = (m / p**2) * (2 * p * xi - xi**2)
                dyc_dx[i] = (2 * m / p**2) * (p - xi)
            else:
                yc[i] = m
                dyc_dx[i] = 0.0
    
    else:
        raise ValueError(f"Unknown camber basic type: {basic}")
    
    # Calculate upper and lower surface coordinates
    theta_angle = np.arctan(dyc_dx)
    y_upper = yc + yt * np.cos(theta_angle)
    y_lower = yc - yt * np.cos(theta_angle)
    
    # Create airfoil object
    x_coords = np.concatenate([x[::-1], x[1:]])
    y_coords = np.concatenate([y_upper[::-1], y_lower[1:]])
    
    airfoil = Airfoil(x_coords, y_coords, name=f"NACA {digits}")
    
    return airfoil


# ==============================================================================
# Airfoil File Loading Functions
# ==============================================================================

def load_airfoil_from_uFordA(filepath: str) -> Airfoil:
    """
    Load airfoil coordinates from a uFordA format file.
    
    uFordA format specification:
    - First line: optional header/comment
    - Subsequent lines: x, y coordinate pairs (space or comma separated)
    - Coordinates go from trailing edge, around airfoil, back to trailing edge
    - Trailing edge may be duplicated (closed) or open
    
    Args:
        filepath: Path to the uFordA format file
        
    Returns:
        Airfoil object with loaded coordinates
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file format is invalid
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    x_coords = []
    y_coords = []
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#') or line.startswith('!'):
            continue
        
        # Try parsing as x, y coordinates
        # Support both space and comma separators
        line = line.replace(',', ' ')
        parts = line.split()
        
        if len(parts) >= 2:
            try:
                x = float(parts[0])
                y = float(parts[1])
                x_coords.append(x)
                y_coords.append(y)
            except ValueError:
                continue
    
    if len(x_coords) < 3:
        raise ValueError("Could not parse valid airfoil coordinates from uFordA file")
    
    # Remove duplicate trailing edge point if present
    # Check if first and last points are close
    if len(x_coords) > 2:
        first_pt = np.array([x_coords[0], y_coords[0]])
        last_pt = np.array([x_coords[-1], y_coords[-1]])
        if np.linalg.norm(first_pt - last_pt) < 1e-6:
            x_coords = x_coords[:-1]
            y_coords = y_coords[:-1]
    
    # Create name from filename
    name = filepath.split('/')[-1].split('.')[0]
    
    return Airfoil(x_coords, y_coords, name=name)


def load_airfoil_from_MODES(filepath: str) -> Airfoil:
    """
    Load airfoil coordinates from a MODES format file.
    
    MODES format specification:
    - First line: format identifier and number of points
    - Format: 'MODES, nPoints' on first line
    - Subsequent lines: x, y coordinate pairs
    - Trailing edge is typically open (not duplicated)
    
    Args:
        filepath: Path to the MODES format file
        
    Returns:
        Airfoil object with loaded coordinates
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file format is invalid
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    if not lines:
        raise ValueError("MODES file is empty")
    
    # First line should be header
    first_line = lines[0].strip().upper()
    if not first_line.startswith('MODES'):
        # Try to parse anyway
        pass
    
    x_coords = []
    y_coords = []
    
    for line in lines[1:]:  # Skip first line
        line = line.strip()
        if not line or line.startswith('#') or line.startswith('!'):
            continue
        
        # Try parsing as x, y coordinates
        line = line.replace(',', ' ')
        parts = line.split()
        
        if len(parts) >= 2:
            try:
                x = float(parts[0])
                y = float(parts[1])
                x_coords.append(x)
                y_coords.append(y)
            except ValueError:
                continue
    
    if len(x_coords) < 3:
        raise ValueError("Could not parse valid airfoil coordinates from MODES file")
    
    # Create name from filename
    name = filepath.split('/')[-1].split('.')[0]
    
    return Airfoil(x_coords, y_coords, name=name)


def load_airfoil_from_file(filepath: str, auto_detect: bool = True) -> Airfoil:
    """
    Load airfoil coordinates from a file, automatically detecting the format.
    
    Supported formats:
    - uFordA format: coordinate pairs, optional header
    - MODES format: 'MODES, nPoints' header
    - Standard format: x, y coordinate pairs
    
    Args:
        filepath: Path to the airfoil coordinate file
        auto_detect: If True, automatically detect file format
        
    Returns:
        Airfoil object with loaded coordinates
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file format is unrecognized
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    if not lines:
        raise ValueError("Airfoil file is empty")
    
    first_line = lines[0].strip().upper()
    
    # Auto-detect format
    if auto_detect:
        if 'MODES' in first_line:
            return load_airfoil_from_MODES(filepath)
        elif first_line.startswith('#') or first_line.startswith('!'):
            # Header format - likely uFordA
            return load_airfoil_from_uFordA(filepath)
        else:
            # Default to uFordA format
            return load_airfoil_from_uFordA(filepath)
    else:
        return load_airfoil_from_uFordA(filepath)


# ==============================================================================
# Coordinate Transformation Functions
# ==============================================================================

def transform_rotate(airfoil: Airfoil, angle_deg: float, 
                     center: Optional[Tuple[float, float]] = None) -> Airfoil:
    """
    Rotate an airfoil about a point.
    
    The rotation matrix is:
        [x']   [cos(theta)  -sin(theta)] [x - cx]
        [y'] = [sin(theta)   cos(theta)] [y - cy]
        
    Where (cx, cy) is the rotation center and theta is the angle in radians.
    
    Args:
        airfoil: Airfoil object to rotate
        angle_deg: Rotation angle in degrees (positive = counterclockwise)
        center: Rotation center (x, y). If None, use airfoil's leading edge
        
    Returns:
        New Airfoil object with rotated coordinates
        
    Example:
        >>> airfoil = generate_naca_4digit('0012')
        >>> # Rotate 45 degrees about origin
        >>> rotated = transform_rotate(airfoil, 45)
        >>> # Rotate about trailing edge
        >>> rotated = transform_rotate(airfoil, 45, center=airfoil.trailing_edge)
    """
    angle_rad = np.radians(angle_deg)
    cos_theta = np.cos(angle_rad)
    sin_theta = np.sin(angle_rad)
    
    # Rotation center
    if center is None:
        cx, cy = airfoil.leading_edge
    else:
        cx, cy = center
    
    # Translate to origin, rotate, translate back
    x_rel = airfoil.x - cx
    y_rel = airfoil.y - cy
    
    x_new = x_rel * cos_theta - y_rel * sin_theta + cx
    y_new = x_rel * sin_theta + y_rel * cos_theta + cy
    
    return Airfoil(x_new, y_new, name=f"{airfoil.name} rotated {angle_deg}deg")


def transform_translate(airfoil: Airfoil, dx: float, dy: float) -> Airfoil:
    """
    Translate an airfoil by a displacement vector.
    
    Args:
        airfoil: Airfoil object to translate
        dx: X-direction translation
        dy: Y-direction translation
        
    Returns:
        New Airfoil object with translated coordinates
        
    Example:
        >>> airfoil = generate_naca_4digit('0012')
        >>> # Move airfoil 0.1 chord forward and 0.05 up
        >>> translated = transform_translate(airfoil, 0.1, 0.05)
    """
    x_new = airfoil.x + dx
    y_new = airfoil.y + dy
    
    return Airfoil(x_new, y_new, name=f"{airfoil.name} translated ({dx:.3f},{dy:.3f})")


def transform_scale(airfoil: Airfoil, scale: float) -> Airfoil:
    """
    Scale an airfoil by a factor.
    
    Args:
        airfoil: Airfoil object to scale
        scale: Scaling factor (multiply all coordinates)
        
    Returns:
        New Airfoil object with scaled coordinates
        
    Example:
        >>> airfoil = generate_naca_4digit('0012')
        >>> # Double the size
        >>> scaled = transform_scale(airfoil, 2.0)
        >>> # Halve the size
        >>> scaled = transform_scale(airfoil, 0.5)
    """
    x_new = airfoil.x * scale
    y_new = airfoil.y * scale
    
    return Airfoil(x_new, y_new, name=f"{airfoil.name} scaled {scale:.2f}x")


# ==============================================================================
# Panel Discretization Functions
# ==============================================================================

def discretize_airfoil(airfoil: Airfoil, n_panels: int, 
                       clustering: str = 'cosine') -> Tuple[np.ndarray, np.ndarray]:
    """
    Discretize an airfoil into panels with specified clustering.
    
    This function creates a panel distribution for the airfoil by
    generating points with optional clustering near the leading edge.
    
    Note: The function returns n_panels + 1 points to define n_panels segments.
    The first point is the trailing edge, and the points go around the airfoil
    (upper surface from TE to LE, then lower surface from LE to TE).
    
    Args:
        airfoil: Airfoil object to discretize
        n_panels: Number of panels to create
        clustering: Clustering method ('cosine', 'uniform', 'tan')
            - 'cosine': More points near leading edge (cosine clustering)
            - 'uniform': Uniform distribution
            - 'tan': Tangent clustering for high resolution at LE
            
    Returns:
        Tuple of (x, y) arrays of panel endpoints (length n_panels + 1)
        
    Example:
        >>> airfoil = generate_naca_4digit('0012', n_points=100)
        >>> x, y = discretize_airfoil(airfoil, n_panels=80, clustering='cosine')
        >>> # x and y have 81 points defining 80 panels
    """
    # Separate upper and lower surfaces
    le_idx = np.argmin(airfoil.x)
    
    # Upper surface (from LE to TE)
    x_u = airfoil.x[le_idx:]
    y_u = airfoil.y[le_idx:]
    
    # Lower surface (from TE to LE)
    x_l = airfoil.x[:le_idx + 1][::-1]
    y_l = airfoil.y[:le_idx + 1][::-1]
    
    # Generate clustered x coordinates for each surface
    # We need n_panels + 1 points for n_panels segments
    n_points_per_surface = n_panels // 2 + 1
    
    if clustering == 'cosine':
        # Cosine clustering
        theta = np.linspace(0, np.pi, n_points_per_surface)
        x_normalized = 0.5 * (1 - np.cos(theta))
    elif clustering == 'tan':
        # Tangent clustering
        x_normalized = np.tan(np.linspace(0, np.pi/2 * 0.95, n_points_per_surface))
        x_normalized = x_normalized / x_normalized[-1]  # Normalize to 1
    else:  # uniform
        x_normalized = np.linspace(0, 1, n_points_per_surface)
    
    # Scale x coordinates to airfoil chord
    chord = airfoil.chord()
    x_min = airfoil.x.min()
    x_u_clustered = x_min + x_normalized * chord
    x_l_clustered = x_min + x_normalized * chord
    
    # Interpolate y coordinates
    y_u_clustered = np.interp(x_u_clustered, x_u, y_u)
    y_l_clustered = np.interp(x_l_clustered, x_l, y_l)
    
    # Combine: start from TE, go around airfoil
    # Upper surface reversed (TE to LE), then lower surface (LE to TE)
    # Don't duplicate the LE point
    x_all = np.concatenate([x_u_clustered[::-1], x_l_clustered[1:]])
    y_all = np.concatenate([y_u_clustered[::-1], y_l_clustered[1:]])
    
    return x_all, y_all


def create_panel_distribution(airfoil: Airfoil, n_panels: int,
                               clustering: str = 'cosine') -> 'PanelDistribution':
    """
    Create a PanelDistribution from an airfoil.
    
    This is a convenience function that combines discretization
    with panel creation.
    
    Args:
        airfoil: Airfoil object
        n_panels: Number of panels
        clustering: Clustering method for panel distribution
        
    Returns:
        PanelDistribution with panels around the airfoil
        
    Example:
        >>> from panel_solver.geometry import generate_naca_airfoil, create_panel_distribution
        >>> airfoil = generate_naca_airfoil('0012')
        >>> panels = create_panel_distribution(airfoil, n_panels=80)
    """
    from panel_solver.panels import PanelDistribution
    
    x, y = discretize_airfoil(airfoil, n_panels, clustering)
    
    distribution = PanelDistribution()
    distribution.add_panels_from_coordinates(x, y, closed=True)
    
    return distribution


def clustering_distribution(n_points: int, method: str = 'cosine') -> np.ndarray:
    """
    Generate a clustering distribution for panel placement.
    
    This generates normalized x-coordinates (0 to 1) with specified
    clustering for use in panel discretization.
    
    Args:
        n_points: Number of points to generate
        method: Clustering method ('cosine', 'tan', 'uniform')
        
    Returns:
        Array of normalized x-coordinates
        
    Example:
        >>> x = clustering_distribution(50, 'cosine')
        >>> # More points will be near x=0 (leading edge)
    """
    if method == 'cosine':
        theta = np.linspace(0, np.pi, n_points)
        return 0.5 * (1 - np.cos(theta))
    elif method == 'tan':
        x = np.tan(np.linspace(0, np.pi/2 * 0.95, n_points))
        return x / x[-1]
    else:  # uniform
        return np.linspace(0, 1, n_points)


# ==============================================================================
# Airfoil Plotting Functions
# ==============================================================================

def plot_airfoil(airfoil: Airfoil, ax=None, show: bool = True,
                 **kwargs) -> 'matplotlib.axes.Axes':
    """
    Plot airfoil geometry for visualization.
    
    Args:
        airfoil: Airfoil object to plot
        ax: Matplotlib axes object. If None, creates new figure
        show: If True, displays the plot
        **kwargs: Additional arguments passed to plot (e.g., color, linewidth)
        
    Returns:
        Matplotlib axes object
        
    Example:
        >>> airfoil = generate_naca_4digit('0012')
        >>> ax = plot_airfoil(airfoil, color='blue', linewidth=2)
        >>> # Overlay multiple airfoils
        >>> airfoil2 = generate_naca_4digit('2412')
        >>> plot_airfoil(airfoil2, ax=ax, color='red', show=False)
    """
    import matplotlib.pyplot as plt
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Default styling
    if 'color' not in kwargs:
        kwargs['color'] = 'blue'
    if 'linewidth' not in kwargs:
        kwargs['linewidth'] = 1.5
    if 'label' not in kwargs:
        kwargs['label'] = airfoil.name
    
    # Plot airfoil surface
    ax.plot(airfoil.x, airfoil.y, **kwargs)
    
    # Plot camber line if cambered
    if airfoil.max_camber()[0] > 0:
        x_camber, y_camber = airfoil.camber_line()
        ax.plot(x_camber * airfoil.chord(), y_camber * airfoil.chord(), 
                'k--', linewidth=0.5, alpha=0.7, label='Camber line')
    
    # Formatting
    ax.set_xlabel('x/c')
    ax.set_ylabel('y/c')
    ax.set_title(f'Airfoil: {airfoil.name}')
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    if show:
        plt.show()
    
    return ax


def plot_airfoil_with_panels(airfoil: Airfoil, panels, ax=None, 
                              show: bool = True, **kwargs) -> 'matplotlib.axes.Axes':
    """
    Plot airfoil with panel discretization overlay.
    
    Args:
        airfoil: Airfoil object
        panels: PanelDistribution or (x, y) tuple for panel endpoints
        ax: Matplotlib axes object
        show: If True, displays the plot
        **kwargs: Additional arguments for panel lines
        
    Returns:
        Matplotlib axes object
        
    Example:
        >>> from panel_solver.geometry import generate_naca_airfoil, create_panel_distribution
        >>> airfoil = generate_naca_airfoil('0012')
        >>> panels = create_panel_distribution(airfoil, n_panels=60)
        >>> plot_airfoil_with_panels(airfoil, panels)
    """
    import matplotlib.pyplot as plt
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot airfoil
    plot_airfoil(airfoil, ax=ax, show=False, **kwargs)
    
    # Plot panel lines
    if hasattr(panels, 'panels'):
        # PanelDistribution object
        for panel in panels.panels:
            ax.plot([panel.start[0], panel.end[0]], 
                   [panel.start[1], panel.end[1]], 
                   'r-', alpha=0.3, linewidth=0.5)
            ax.plot(panel.center[0], panel.center[1], 'ro', markersize=3, alpha=0.5)
    elif isinstance(panels, (tuple, list)) and len(panels) == 2:
        # x, y coordinates
        x, y = panels
        ax.plot(x, y, 'r-', alpha=0.5, linewidth=0.5)
    
    if show:
        plt.show()
    
    return ax


# ==============================================================================
# Backward compatibility aliases
# ==============================================================================

# Alias for backward compatibility
generate_naca_airfoil = generate_naca_4digit


def get_airfoil_camber_line(airfoil: Airfoil) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get the camber line of an airfoil.
    
    Deprecated: Use airfoil.camber_line() instead.
    
    Args:
        airfoil: Airfoil object
        
    Returns:
        Tuple of (x, y) camber line coordinates
    """
    return airfoil.camber_line()


def get_airfoil_max_thickness(airfoil: Airfoil) -> float:
    """
    Get the maximum thickness of an airfoil.
    
    Deprecated: Use airfoil.max_thickness() instead.
    
    Args:
        airfoil: Airfoil object
        
    Returns:
        Maximum thickness value
    """
    return airfoil.max_thickness()[0]


def get_airfoil_max_camber(airfoil: Airfoil) -> float:
    """
    Get the maximum camber of an airfoil.
    
    Deprecated: Use airfoil.max_camber() instead.
    
    Args:
        airfoil: Airfoil object
        
    Returns:
        Maximum camber value
    """
    return airfoil.max_camber()[0]
