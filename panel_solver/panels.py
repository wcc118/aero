"""
Panels module for panel discretization classes.

This module provides classes for discretizing airfoil and wing geometry
into panels for panel method analysis.

Main classes:
    - Panel: Represents a single panel on the surface
    - PanelDistribution: Manages a collection of panels
"""

import numpy as np


class Panel:
    """
    Represents a single panel on the surface of an airfoil or wing.
    
    A panel is a straight line segment connecting two points with
    uniform distribution of sources/vortices.
    
    Attributes:
        start: Starting point [x, y]
        end: Ending point [x, y]
        center: Center point of the panel
        length: Length of the panel
        angle: Angle of the panel with respect to x-axis
        normal: Normal vector to the panel
        tangent: Tangent vector along the panel
    """
    
    def __init__(self, start, end, strength=0.0):
        """
        Initialize a Panel object.
        
        A panel is a straight line segment connecting two points with
        uniform distribution of sources/vortices for panel method analysis.
        
        The control point (also known as the influence point) is located
        at the panel center and is used for applying boundary conditions.
        
        Args:
            start: Starting point coordinates [x, y]
            end: Ending point coordinates [x, y]
            strength: Source/vortex strength of the panel (default: 0.0)
            
        Raises:
            ValueError: If start and end points are identical (zero-length panel)
        """
        self.start = np.array(start, dtype=float)
        self.end = np.array(end, dtype=float)
        self.strength = strength
        
        # Validate that panel has non-zero length
        panel_vector = self.end - self.start
        self.length = np.linalg.norm(panel_vector)
        
        if self.length < np.finfo(float).eps:
            raise ValueError(
                f"Panel has zero length: start={start}, end={end}. "
                "Start and end points must be different."
            )
        
        # Calculate panel properties
        dx = panel_vector[0]
        dy = panel_vector[1]
        
        self.angle = np.arctan2(dy, dx)
        
        # Center point = control point for panel methods
        self.center = (self.start + self.end) / 2
        
        # Calculate tangent and normal vectors
        self.tangent = np.array([np.cos(self.angle), np.sin(self.angle)])
        self.normal = np.array([-np.sin(self.angle), np.cos(self.angle)])
    
    @property
    def control_point(self):
        """
        Get the control point of the panel.
        
        For panel methods, the control point is typically located at
        the panel center and is used for applying boundary conditions.
        
        Returns:
            Control point coordinates [x, y]
        """
        return self.center
    
    def point_on_panel(self, s):
        """
        Calculate a point on the panel at parameter s.
        
        Args:
            s: Parameter along the panel (0 to 1)
            
        Returns:
            Coordinates [x, y] at the given parameter
        """
        return self.start + s * (self.end - self.start)
    
    def distance_to_point(self, point):
        """
        Calculate the shortest distance from a point to the panel.
        
        Args:
            point: Point coordinates [x, y]
            
        Returns:
            Shortest distance from point to panel
        """
        # Vector from start to point
        sp = point - self.start
        # Vector along panel
        se = self.end - self.start
        
        # Project sp onto se
        s = np.dot(sp, se) / (self.length**2)
        s = np.clip(s, 0, 1)  # Clamp to segment
        
        # Closest point on panel
        closest = self.start + s * se
        
        return np.linalg.norm(point - closest)


class PanelDistribution:
    """
    Manages a collection of panels for airfoil or wing discretization.
    
    Attributes:
        panels: List of Panel objects
        n_panels: Number of panels
    """
    
    def __init__(self):
        """Initialize an empty panel distribution."""
        self.panels = []
    
    def __len__(self):
        """Return the number of panels."""
        return len(self.panels)
    
    def __getitem__(self, idx):
        """Get panel at index."""
        return self.panels[idx]
    
    @property
    def n_panels(self):
        """Number of panels in the distribution."""
        return len(self.panels)
    
    def add_panel(self, start, end):
        """
        Add a panel to the distribution.
        
        Args:
            start: Starting point coordinates [x, y]
            end: Ending point coordinates [x, y]
        """
        panel = Panel(start, end)
        self.panels.append(panel)
    
    def add_panels_from_coordinates(self, x, y, closed=True):
        """
        Add panels from coordinate arrays.
        
        Args:
            x: Array of x-coordinates
            y: Array of y-coordinates
            closed: If True, close the loop (connect last to first)
        """
        n_points = len(x)
        
        for i in range(n_points - 1):
            self.add_panel([x[i], y[i]], [x[i + 1], y[i + 1]])
        
        if closed and n_points >= 2:
            self.add_panel([x[-1], y[-1]], [x[0], y[0]])
    
    def get_panel_centers(self):
        """
        Get coordinates of all panel centers.
        
        Returns:
            Array of shape (n_panels, 2) with center coordinates
        """
        centers = np.array([panel.center for panel in self.panels])
        return centers
    
    def get_panel_lengths(self):
        """
        Get lengths of all panels.
        
        Returns:
            Array of panel lengths
        """
        return np.array([panel.length for panel in self.panels])
    
    def get_panel_angles(self):
        """
        Get angles of all panels.
        
        Returns:
            Array of panel angles
        """
        return np.array([panel.angle for panel in self.panels])
    
    def get_panel_normals(self):
        """
        Get normal vectors of all panels.
        
        Returns:
            Array of shape (n_panels, 2) with normal vectors
        """
        return np.array([panel.normal for panel in self.panels])
    
    def get_panel_tangents(self):
        """
        Get tangent vectors of all panels.
        
        Returns:
            Array of shape (n_panels, 2) with tangent vectors
        """
        return np.array([panel.tangent for panel in self.panels])
    
    def plot(self, ax=None, show=True, **kwargs):
        """
        Plot the panel distribution.
        
        Args:
            ax: Matplotlib axes object
            show: If True, display the plot
            **kwargs: Additional arguments for plot
            
        Returns:
            Matplotlib axes object
        """
        import matplotlib.pyplot as plt
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        
        for panel in self.panels:
            ax.plot([panel.start[0], panel.end[0]], 
                    [panel.start[1], panel.end[1]], 
                    'b-', **kwargs)
            ax.plot(panel.center[0], panel.center[1], 'ro', markersize=3)
        
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title('Panel Distribution')
        ax.axis('equal')
        ax.grid(True, alpha=0.3)
        
        if show:
            plt.show()
        
        return ax

def cosine_cluster_points(x_start, x_end, n_points):
    """
    Generate clustered points using cosine clustering.
    
    More points are placed near the leading edge (x_start) for better resolution
    of the leading edge region. The clustering is based on the identity:
    
        sin^2(theta) = 0.5 * (1 - cos(2*theta))
    
    where theta is linearly spaced from 0 to pi/2. This gives:
        - x = x_start when theta = 0 (clustering near leading edge)
        - x = x_end when theta = pi/2
    
    Args:
        x_start: Starting x-coordinate
        x_end: Ending x-coordinate
        n_points: Number of points to generate (must be >= 1)
        
    Returns:
        Array of clustered x-coordinates
        
    Example:
        >>> x = cosine_cluster_points(0.0, 1.0, 20)
        >>> # Points near x_start will be clustered (closer together)
        >>> # Points near x_end will be more spread out
    """
    # Validate input
    if n_points < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}")
    
    # Edge case: single point returns starting point
    if n_points == 1:
        return np.array([float(x_start)])
    
    # Map to angle space [0, pi/2]
    theta = np.linspace(0, np.pi / 2, n_points)
    # Use sin^2(theta) for clustering at x_start (leading edge)
    # sin^2(theta) = 0.5 * (1 - cos(2*theta))
    x_normalized = np.sin(theta) ** 2
    # Scale to actual range
    x = x_start + x_normalized * (x_end - x_start)
    
    return x


def uniform_distribution(x_start, x_end, n_points):
    """
    Generate uniformly distributed points between start and end.
    
    Args:
        x_start: Starting x-coordinate
        x_end: Ending x-coordinate
        n_points: Number of points to generate (must be >= 1)
        
    Returns:
        Array of uniformly distributed x-coordinates
        
    Example:
        >>> x = uniform_distribution(0.0, 1.0, 20)
        >>> # Points will be equally spaced
    """
    # Validate input
    if n_points < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}")
    
    # Edge case: single point returns starting point
    if n_points == 1:
        return np.array([float(x_start)])
    
    return np.linspace(x_start, x_end, n_points)


def create_airfoil_panels(airfoil, n_panels_per_surface, use_cosine_clustering=True):
    """
    Create panel distribution for an airfoil.
    
    The airfoil is discretized into panels with optional clustering
    near the leading edge. The distribution goes from trailing edge,
    around the upper surface, through the leading edge, and back along
    the lower surface to the trailing edge.
    
    For cosine clustering, more panels are placed near the leading edge
    to capture the high-gradient region accurately. The clustering is
    based on the cosine function which provides exponential refinement
    near the leading edge.
    
    Args:
        airfoil: Airfoil object
        n_panels_per_surface: Number of panels for each surface (upper/lower)
        use_cosine_clustering: If True, use cosine clustering for higher
            resolution near the leading edge
        
    Returns:
        PanelDistribution object with airfoil panels
        
    Example:
        >>> airfoil = generate_naca_4digit('0012')
        >>> panels = create_airfoil_panels(airfoil, n_panels_per_surface=50)
        >>> # 100 panels total (50 per surface)
        >>> print(f"Total panels: {len(panels)}")
    """
    distribution = PanelDistribution()
    
    # Separate upper and lower surfaces
    # Find leading edge (minimum x)
    le_idx = np.argmin(airfoil.x)
    
    # Upper surface: leading edge to trailing edge (ascending x)
    x_upper = airfoil.x[le_idx:]
    y_upper = airfoil.y[le_idx:]
    
    # Lower surface: trailing edge to leading edge (descending x)
    x_lower = airfoil.x[:le_idx + 1][::-1]
    y_lower = airfoil.y[:le_idx + 1][::-1]
    
    # Generate clustered points for upper surface
    if use_cosine_clustering:
        # Create clustered distribution for upper surface
        # Leading edge is at x_upper[0], trailing edge at x_upper[-1]
        x_u_clustered = cosine_cluster_points(x_upper[0], x_upper[-1], n_panels_per_surface + 1)
        y_u_clustered = np.interp(x_u_clustered, x_upper, y_upper)
        
        # For lower surface, also use cosine clustering (mirrored)
        x_l_clustered = cosine_cluster_points(x_lower[0], x_lower[-1], n_panels_per_surface + 1)
        y_l_clustered = np.interp(x_l_clustered, x_lower, y_lower)
    else:
        # Uniform distribution
        x_u_clustered = uniform_distribution(x_upper[0], x_upper[-1], n_panels_per_surface + 1)
        y_u_clustered = np.interp(x_u_clustered, x_upper, y_upper)
        
        x_l_clustered = uniform_distribution(x_lower[0], x_lower[-1], n_panels_per_surface + 1)
        y_l_clustered = np.interp(x_l_clustered, x_lower, y_lower)
    
    # Combine points: start from trailing edge, go around airfoil
    # Upper surface reversed (TE -> LE), then lower surface (LE -> TE)
    # Don't duplicate the leading edge point
    x_all = np.concatenate([x_u_clustered[::-1], x_l_clustered[1:]])
    y_all = np.concatenate([y_u_clustered[::-1], y_l_clustered[1:]])
    
    # Create panels from coordinate pairs
    for i in range(len(x_all) - 1):
        distribution.add_panel([x_all[i], y_all[i]], [x_all[i + 1], y_all[i + 1]])
    
    return distribution
