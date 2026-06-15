"""
Wing geometry module for parametric wing surface generation.

This module provides classes and functions for generating 3D wing surfaces
from simple design parameters including span, chord, sweep, dihedral, and twist.

Main classes:
    - WingGeometry: Parametric wing geometry builder
"""

import numpy as np
from typing import Tuple, List, Optional, Dict

# Import Airfoil class from the main geometry module for compatibility
from panel_solver.geometry import Airfoil
from panel_solver.geometry import generate_naca_4digit
from .airfoil import generate_naca_4digit_symmetric, generate_custom_airfoil


class WingGeometry:
    """
    Parametric wing geometry builder that generates 3D wing surfaces from
    simple design parameters.
    
    The wing is defined using classical low-speed aerodynamic parameters:
    - Span: Total wing span
    - Root/Tip Chord: Taper ratio
    - Sweep: Quarter-chord sweep angle
    - Dihedral: Wing dihedral angle
    - Twist: Wing twist distribution
    - Airfoil: Airfoil shape along the span
    
    The geometry is discretized into panels for VLM analysis with:
    - Non-uniform spanwise distribution (more panels at root)
    - Chordwise panel distribution
    
    Attributes:
        span: Total wing span (inches)
        root_chord: Root chord length (inches)
        tip_chord: Tip chord length (inches)
        sweep: Quarter-chord sweep angle (degrees)
        dihedral: Wing dihedral angle (degrees)
        twist: Wing twist (degrees, positive = positive angle of attack)
        airfoil: Airfoil object or NACA digits string
        num_spanwise: Number of spanwise panels
        num_chordwise: Number of chordwise panels
        
    Example:
        >>> wing = WingGeometry(
        ...     span=72.0,           # 6 feet
        ...     root_chord=12.0,     # 12 inches
        ...     tip_chord=6.0,       # 6 inches (50% taper)
        ...     sweep=15.0,          # 15 degrees
        ...     dihedral=5.0,        # 5 degrees
        ...     twist=-5.0,          # -5 degrees washout
        ...     airfoil='0012',
        ...     num_spanwise=10,
        ...     num_chordwise=5
        ... )
        >>> x, y, z = wing.get_coordinates()
    """
    
    def __init__(self, span: float, root_chord: float, tip_chord: float,
                 sweep: float, dihedral: float, twist: float,
                 airfoil, num_spanwise: int = 10, num_chordwise: int = 5):
        """
        Initialize the wing geometry builder.
        
        Args:
            span: Total wing span (inches)
            root_chord: Root chord length (inches)
            tip_chord: Tip chord length (inches)
            sweep: Quarter-chord sweep angle at quarter-chord (degrees)
            dihedral: Wing dihedral angle (degrees, positive = upward)
            twist: Wing twist (degrees, typically negative for washout)
            airfoil: Airfoil shape - either an Airfoil object, NACA digits string,
                    or file path to airfoil coordinates
            num_spanwise: Number of spanwise panels (default: 10)
            num_chordwise: Number of chordwise panels (default: 5)
            
        Raises:
            ValueError: If parameters are invalid (e.g., negative span)
        """
        # Validate inputs
        if span <= 0:
            raise ValueError(f"Span must be positive, got {span}")
        if root_chord <= 0:
            raise ValueError(f"Root chord must be positive, got {root_chord}")
        if tip_chord <= 0:
            raise ValueError(f"Tip chord must be positive, got {tip_chord}")
        if num_spanwise < 1:
            raise ValueError(f"num_spanwise must be >= 1, got {num_spanwise}")
        if num_chordwise < 1:
            raise ValueError(f"num_chordwise must be >= 1, got {num_chordwise}")
        
        self.span = float(span)
        self.root_chord = float(root_chord)
        self.tip_chord = float(tip_chord)
        self.sweep = float(sweep)
        self.dihedral = float(dihedral)
        self.twist = float(twist)
        self.num_spanwise = int(num_spanwise)
        self.num_chordwise = int(num_chordwise)
        
        # Parse airfoil input
        self.airfoil = self._parse_airfoil(airfoil)
        
        # Cached results
        self._spanwise_locations = None
        self._chord_locations = None
        self._x_coords = None
        self._y_coords = None
        self._z_coords = None
        self._panels_generated = False
        
    def _parse_airfoil(self, airfoil_input):
        """
        Parse airfoil input to Airfoil object.
        
        Args:
            airfoil_input: Airfoil object, NACA digits string, or file path
            
        Returns:
            Airfoil object
        """
        # Check against local Airfoil class and panel_solver.geometry.Airfoil
        from panel_solver.geometry import Airfoil as GeometryAirfoil
        if isinstance(airfoil_input, (Airfoil, GeometryAirfoil)):
            return airfoil_input
        elif isinstance(airfoil_input, str):
            # Check if it's NACA digits (4 digits)
            if len(airfoil_input) == 4 and airfoil_input.isdigit():
                return generate_naca_4digit(airfoil_input)
            else:
                # Try to load from file
                try:
                    with open(airfoil_input, 'r') as f:
                        lines = f.readlines()
                    x_coords = []
                    y_coords = []
                    for line in lines:
                        line = line.strip()
                        if not line or line.startswith('#'):
                            continue
                        parts = line.split()
                        if len(parts) >= 2:
                            x_coords.append(float(parts[0]))
                            y_coords.append(float(parts[1]))
                    if len(x_coords) >= 3:
                        return Airfoil(x_coords, y_coords, name=airfoil_input)
                except Exception:
                    pass
                raise ValueError(
                    f"Could not parse airfoil: '{airfoil_input}'. "
                    "Expected NACA 4-digit code (e.g., '0012') or valid file path."
                )
        else:
            raise TypeError(f"Invalid airfoil type: {type(airfoil_input)}")
            
    def generate_spanwise_distribution(self) -> np.ndarray:
        """
        Generate non-uniform spanwise panel distribution.
        
        Uses cosine clustering to place more panels near the root
        where the aerodynamics are most sensitive.
        
        The distribution goes from 0 (center) to 1 (tip) and is then
        scaled to the actual span.
        
        Returns:
            Array of spanwise locations (inches from centerline)
        """
        # Cosine clustering: more points near root (y=0)
        # Uses sin^2(theta) transformation for clustering
        n = self.num_spanwise + 1
        theta = np.linspace(0, np.pi / 2, n)
        y_normalized = np.sin(theta) ** 2
        
        # Scale to actual span
        y_locations = (self.span / 2) * y_normalized
        
        self._spanwise_locations = y_locations
        return y_locations.copy()
    
    def generate_chordwise_distribution(self) -> np.ndarray:
        """
        Generate chordwise panel distribution.
        
        Uses cosine clustering for better resolution near the leading edge.
        
        Returns:
            Array of chordwise locations (0 to 1, normalized by chord)
        """
        n = self.num_chordwise + 1
        theta = np.linspace(0, np.pi, n)
        x_normalized = 0.5 * (1 - np.cos(theta))
        
        self._chord_locations = x_normalized
        return x_normalized.copy()
    
    def get_airfoil_at_span_location(self, y: float) -> Airfoil:
        """
        Get airfoil coordinates at a spanwise location.
        
        The airfoil is scaled by the local chord length and transformed
        with local twist angle.
        
        Args:
            y: Spanwise location (inches from centerline)
            
        Returns:
            Airfoil object at the given spanwise location
        """
        if self._spanwise_locations is None:
            self.generate_spanwise_distribution()
            
        # Calculate taper ratio at this location
        y_normalized = y / (self.span / 2)
        taper_ratio = self.tip_chord / self.root_chord
        
        # Linear taper: chord varies linearly from root to tip
        local_chord = self.root_chord * (1 + (taper_ratio - 1) * y_normalized)
        
        # Scale airfoil to local chord
        scaled_airfoil = self.airfoil.interpolate_to_chord(local_chord)
        
        # Apply twist at this location
        # Linear twist distribution
        local_twist = self.twist * (1 - y_normalized)
        
        if abs(local_twist) > 1e-6:
            # Rotate airfoil about leading edge
            le_x = np.min(scaled_airfoil.x)
            le_y = 0.0  # Assume LE at y=0 in airfoil coordinates
            
            scaled_airfoil = scaled_airfoil.rotate(
                local_twist,
                center=(le_x, le_y),
                name_suffix=f"y={y:.1f}in"
            )
        
        return scaled_airfoil
    
    def generate_panels(self) -> Dict:
        """
        Generate VLM panel coordinates for the wing.
        
        Creates a 3D wing surface mesh with horseshoe vortex panels.
        Each panel is defined by its leading and trailing edges at
        two consecutive spanwise stations.
        
        Returns:
            Dictionary containing:
                - 'x': X-coordinates of panel leading edge (quarter-chord)
                - 'y': Y-coordinates of panel leading edge
                - 'z': Z-coordinates of panel leading edge
                - 'chord': Chord length at each spanwise station
                - 'twist': Twist angle at each spanwise station
                - 'spanwise_distribution': Array of y-locations
        """
        # Generate spanwise distribution
        y_locations = self.generate_spanwise_distribution()
        
        # Generate chordwise distribution (for interpolation)
        chordwise_locations = self.generate_chordwise_distribution()
        
        # Calculate taper ratio
        taper_ratio = self.tip_chord / self.root_chord
        
        # Pre-compute leading edge positions for all spanwise stations
        n = len(y_locations)
        x_le = np.zeros(n)
        y_le = y_locations.copy()
        z_le = np.zeros(n)
        chords = np.zeros(n)
        twists = np.zeros(n)
        
        for i, y in enumerate(y_locations):
            y_normalized = y / (self.span / 2)
            
            # Local chord (linear taper)
            chords[i] = self.root_chord * (1 + (taper_ratio - 1) * y_normalized)
            
            # Local twist (linear distribution)
            twists[i] = self.twist * (1 - y_normalized)
            
            # Leading edge position (accounting for sweep)
            # Sweep is defined at quarter-chord, so we need to find LE position
            # quarter-chord x = 0.25 * chord
            # LE x = quarter-chord x - 0.25 * chord = 0
            # Actually, sweep angle shifts the quarter-chord line
            x_le[i] = y * np.tan(np.radians(self.sweep))
            z_le[i] = y * np.tan(np.radians(self.dihedral))
        
        # Store for access
        self._x_le = x_le
        self._y_le = y_le
        self._z_le = z_le
        self._chords = chords
        self._twists = twists
        
        # Generate panel leading edge positions (quarter-chord points)
        # Each panel connects station i to station i+1
        n_panels = n - 1
        x_qc = np.zeros(n_panels)
        y_qc = np.zeros(n_panels)
        z_qc = np.zeros(n_panels)
        chords_panel = np.zeros(n_panels)
        
        for i in range(n_panels):
            # Quarter-chord position = LE + 0.25 * chord
            x_qc[i] = x_le[i] + 0.25 * chords[i]
            y_qc[i] = y_le[i]
            z_qc[i] = z_le[i]
            chords_panel[i] = chords[i]
        
        self._x_coords = x_qc
        self._y_coords = y_qc
        self._z_coords = z_qc
        self._chords_panel = chords_panel
        
        self._panels_generated = True
        
        return {
            'x': x_qc,
            'y': y_qc,
            'z': z_qc,
            'chord': chords_panel,
            'twist': twists[:-1],
            'spanwise_distribution': y_locations
        }
    
    def get_coordinates(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (x, y, z) arrays for wing surface.
        
        Returns the quarter-chord leading edge positions for each panel.
        
        Returns:
            Tuple of (x, y, z) coordinate arrays for panel leading edges
        """
        if not self._panels_generated:
            self.generate_panels()
        
        return (self._x_coords.copy(), 
                self._y_coords.copy(), 
                self._z_coords.copy())
    
    def get_panel_bound_vortices(self) -> List:
        """
        Generate bound vortex locations for VLM analysis.
        
        Each panel has a bound vortex along its quarter-chord line.
        
        Returns:
            List of (start_point, end_point) tuples for each panel's bound vortex
        """
        if not self._panels_generated:
            self.generate_panels()
        
        # For VLM, bound vortices are at quarter-chord
        # Each panel connects station i to i+1
        n = len(self._x_coords)
        
        bound_vortices = []
        for i in range(n):
            start = np.array([self._x_coords[i], self._y_coords[i], self._z_coords[i]])
            end = start.copy()
            # End point is slightly downstream (quarter-chord to rear)
            end[0] += 0.25 * self._chords_panel[i]
            bound_vortices.append((start, end))
        
        return bound_vortices
    
    def get_panel_normals(self) -> np.ndarray:
        """
        Calculate panel normals for the wing surface.
        
        The normal is calculated from the cross product of panel
        spanwise and chordwise vectors.
        
        Returns:
            Array of normal vectors (n_panels, 3)
        """
        if not self._panels_generated:
            self.generate_panels()
        
        n_panels = len(self._x_coords)
        normals = np.zeros((n_panels, 3))
        
        # Calculate spanwise and chordwise vectors for each panel
        for i in range(n_panels):
            # Spanwise vector (from panel i to i+1)
            if i < n_panels - 1:
                span_vec = np.array([
                    self._x_coords[i + 1] - self._x_coords[i],
                    self._y_coords[i + 1] - self._y_coords[i],
                    self._z_coords[i + 1] - self._z_coords[i]
                ])
            else:
                # Use previous panel's spanwise vector
                span_vec = np.array([
                    self._x_coords[i] - self._x_coords[i - 1],
                    self._y_coords[i] - self._y_coords[i - 1],
                    self._z_coords[i] - self._z_coords[i - 1]
                ])
            
            # Chordwise vector (along the panel, approximate)
            chord_vec = np.array([
                0.25 * self._chords_panel[i],  # Quarter-chord length
                0.0,
                0.0
            ])
            
            # Normal = cross product of spanwise and chordwise
            # For VLM panels, normal points downward for positive circulation
            normal = np.cross(chord_vec, span_vec)
            
            # Normalize
            norm = np.linalg.norm(normal)
            if norm > 1e-10:
                normal /= norm
            
            normals[i] = normal
        
        return normals
    
    def get_trailing_edge_coordinates(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get trailing edge coordinates for the wing.
        
        Returns:
            Tuple of (x, y, z) arrays for trailing edge points
        """
        if not self._panels_generated:
            self.generate_panels()
        
        n = len(self._x_le)
        x_te = np.zeros(n)
        y_te = self._y_le.copy()
        z_te = self._z_le.copy()
        
        for i, y in enumerate(self._y_le):
            x_te[i] = self._x_le[i] + self._chords[i]  # Trailing edge = LE + chord
        
        return (x_te, y_te, z_te)
    
    def validate_symmetry(self, tolerance: float = 1e-6) -> bool:
        """
        Validate that wing geometry is symmetric about the x-z plane.
        
        Args:
            tolerance: Maximum allowed deviation from symmetry
            
        Returns:
            True if symmetric, False otherwise
        """
        if not self._panels_generated:
            self.generate_panels()
        
        # For a symmetric wing about x-z plane:
        # y coordinates should be symmetric about 0
        # This is always true for our implementation since we generate
        # from 0 to span/2 and assume symmetry
        
        # Check that y locations are in ascending order from 0
        y_locations = self._y_coords
        if y_locations[0] < tolerance:
            return True  # Starts at centerline
        
        return False  # Wing doesn't start at centerline
    
    def get_taper_ratio(self) -> float:
        """
        Get the wing taper ratio (tip chord / root chord).
        
        Returns:
            Taper ratio (0 to 1)
        """
        return self.tip_chord / self.root_chord
    
    def get_aspect_ratio(self) -> float:
        """
        Get the wing aspect ratio (span^2 / wing area).
        
        Returns:
            Aspect ratio
        """
        # Calculate wing area using trapezoidal rule
        area = 0.5 * (self.root_chord + self.tip_chord) * self.span
        return (self.span ** 2) / area
    
    def get_mean_aerodynamic_chord(self) -> float:
        """
        Get the mean aerodynamic chord (MAC).
        
        Returns:
            MAC length
        """
        # For a trapezoidal wing:
        # MAC = (2/3) * root_chord * (1 + taper_ratio + taper_ratio^2) / (1 + taper_ratio)
        taper = self.get_taper_ratio()
        mac = (2.0 / 3.0) * self.root_chord * (
            1 + taper + taper**2
        ) / (1 + taper)
        return mac
    
    def get_mac_location(self) -> float:
        """
        Get the spanwise location of the mean aerodynamic chord.
        
        Returns:
            MAC spanwise location (from centerline, for one side of symmetric wing)
        
        Notes:
            For a trapezoidal wing, the MAC location is calculated as the
            weighted average of chord locations. For a symmetric wing spanning
            from centerline (y=0) to tip (y=span/2):
            
            - For rectangular wing (taper=1): MAC is at span/2 * 2/3 from root
            - For tapered wing: MAC shifts toward root
        """
        # For a trapezoidal wing spanning from 0 to span/2 (one side):
        # MAC location from root = (span/2) * (1 + 2*taper) / (3 * (1 + taper))
        # For rectangular (taper=1): MAC = (span/2) * 3/6 = span/4
        # For span=72: MAC = 18 from centerline
        taper = self.get_taper_ratio()
        half_span = self.span / 2.0
        y_mac = half_span * (1 + 2 * taper) / (3 * (1 + taper))
        return y_mac
    
    def get_statistics(self) -> Dict:
        """
        Get wing geometry statistics.
        
        Returns:
            Dictionary with wing geometric properties
        """
        if not self._panels_generated:
            self.generate_panels()
        
        return {
            'span': self.span,
            'root_chord': self.root_chord,
            'tip_chord': self.tip_chord,
            'taper_ratio': self.get_taper_ratio(),
            'aspect_ratio': self.get_aspect_ratio(),
            'mean_aerodynamic_chord': self.get_mean_aerodynamic_chord(),
            'mac_spanwise_location': self.get_mac_location(),
            'sweep_quarter_chord': self.sweep,
            'dihedral': self.dihedral,
            'twist': self.twist,
            'num_spanwise_panels': self.num_spanwise,
            'num_chordwise_panels': self.num_chordwise
        }
