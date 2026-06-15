"""
Streamline Generation Module for Panel Solver.

This module provides functions for generating and visualizing streamlines
around airfoils and wings in both steady and unsteady flows.

Main functions:
    - generate_streamline: Generate a single streamline from a starting point
    - generate_streamline_grid: Generate a grid of streamlines
    - generate_airfoil_streamlines: Generate streamlines around an airfoil
    - generate_wing_streamlines: Generate streamlines around a wing
    - plot_streamlines: Plot streamlines on a matplotlib axes
    - export_streamlines_csv: Export streamline data to CSV
    - export_streamlines_svg: Export streamline plot to SVG
    - export_streamlines_png: Export streamline plot to PNG

Usage:
    >>> from panel_solver.visualization.streamlines import (
    ...     generate_airfoil_streamlines, plot_streamlines
    ... )
    >>> from panel_solver.geometry import generate_naca_4digit
    >>> from panel_solver.solver import solve_airfoil
    >>>
    >>> airfoil = generate_naca_4digit('0012')
    >>> solver = solve_airfoil(airfoil, [0.0])
    >>>
    >>> # Generate streamlines
    >>> streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=20)
    >>>
    >>> # Plot streamlines
    >>> plot_streamlines(streamlines)
"""

import os
from typing import Optional, List, Tuple, Dict, Union, Callable
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Circle
from matplotlib.path import Path
from scipy.integrate import solve_ivp


# ==============================================================================
# Streamline Generation Functions
# ==============================================================================

def _get_velocity_field(
    solver,
    airfoil=None,
    x_min: float = -1.0,
    x_max: float = 2.0,
    y_min: float = -1.0,
    y_max: float = 1.0,
    n_points: int = 100
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate velocity field over a grid.
    
    Args:
        solver:_solver instance (VortexSolver, SourceSolver, etc.)
        airfoil: Airfoil object (required for panel solvers)
        x_min, x_max: X-axis range
        y_min, y_max: Y-axis range
        n_points: Number of points in each direction
        
    Returns:
        Tuple of (X, Y, U, V) arrays where U, V are velocity components
    """
    # Create grid
    x = np.linspace(x_min, x_max, n_points)
    y = np.linspace(y_min, y_max, n_points)
    X, Y = np.meshgrid(x, y)
    
    # Initialize velocity arrays
    U = np.zeros_like(X)
    V = np.zeros_like(Y)
    
    # Calculate velocity at each grid point
    if hasattr(solver, 'calculate_velocity'):
        # VortexSolver and SourceSolver have calculate_velocity method
        for i in range(n_points):
            for j in range(n_points):
                vel = solver.calculate_velocity([X[i, j], Y[i, j]])
                U[i, j] = vel[0]
                V[i, j] = vel[1]
    elif hasattr(solver, 'vortex_strengths') and hasattr(solver, 'panels'):
        # Direct VLM solver
        for i in range(n_points):
            for j in range(n_points):
                point = np.array([X[i, j], Y[i, j], 0.0])
                vel = _calculate_vlm_velocity(solver, point)
                U[i, j] = vel[0]
                V[i, j] = vel[1]
    else:
        raise ValueError("Solver does not have velocity calculation method")
    
    return X, Y, U, V


def _calculate_vlm_velocity(solver, point: np.ndarray) -> np.ndarray:
    """
    Calculate velocity at a point from VLM solver.
    
    Args:
        solver: VLM solver instance
        point: Observation point [x, y, z]
        
    Returns:
        Velocity vector [u, v, w]
    """
    if solver.vortex_strengths is None:
        raise RuntimeError("Solver has not been run yet")
    
    induced = np.zeros(3)
    
    # Add freestream velocity
    induced += solver.freestream
    
    # Add induced velocity from vortices
    for i, horseshoe in enumerate(solver.horseshoes):
        gamma = solver.vortex_strengths[i]
        
        # Bound vortex contribution
        bound_influence = solver._vortex_influence(
            horseshoe.start_point,
            horseshoe.end_point,
            point
        )
        
        # Trailing vortices contribution
        trailing_dir = horseshoe.trailing_direction
        trailing_start = horseshoe.end_point
        
        left_influence = solver._semi_infinite_vortex_influence(
            trailing_start,
            trailing_dir,
            point
        )
        
        right_influence = solver._semi_infinite_vortex_influence(
            trailing_start,
            trailing_dir,
            point
        )
        
        total_influence = bound_influence + left_influence + right_influence
        induced += (gamma / (4 * np.pi)) * total_influence
    
    return induced


def generate_streamline(
    solver,
    start_point: np.ndarray,
    direction: str = 'forward',
    max_length: float = 5.0,
    n_points: int = 100,
    **solver_kwargs
) -> np.ndarray:
    """
    Generate a single streamline from a starting point.
    
    This function integrates the velocity field to trace a streamline.
    
    Args:
        solver: Solver instance with velocity calculation
        start_point: Starting point [x, y] or [x, y, z]
        direction: Integration direction ('forward', 'backward', or 'both')
        max_length: Maximum streamline length
        n_points: Number of points on the streamline
        **solver_kwargs: Additional arguments passed to solver
        
    Returns:
        Array of shape (n_points, 2) or (n_points, 3) with streamline coordinates
    """
    # Convert start point to 3D if needed
    start_point = np.array(start_point)
    if len(start_point) == 2:
        start_point = np.array([start_point[0], start_point[1], 0.0])
    
    def _get_velocity_from_solver(solver, point, **kwargs):
        """Get velocity from solver at a point."""
        if hasattr(solver, 'calculate_velocity'):
            vel = solver.calculate_velocity(point[:2])
            return np.array([vel[0], vel[1], 0.0])
        elif hasattr(solver, 'vortex_strengths'):
            return _calculate_vlm_velocity(solver, point)
        else:
            raise ValueError("Unknown solver type")
    
    # Define the ODE system: dy/ds = v(y)
    def ode_system(s, y):
        point = np.array([y[0], y[1], y[2]])
        vel = _get_velocity_from_solver(solver, point, **solver_kwargs)
        norm = np.linalg.norm(vel)
        if norm < 1e-10:
            return np.zeros(3)
        return vel / norm
    
    # Determine integration range
    if direction == 'forward':
        s_span = (0, max_length)
    elif direction == 'backward':
        s_span = (-max_length, 0)
    elif direction == 'both':
        s_span = (-max_length, max_length)
    else:
        raise ValueError(f"Unknown direction: {direction}")
    
    # Integrate
    try:
        sol = solve_ivp(
            ode_system,
            s_span,
            start_point,
            method='RK45',
            dense_output=True,
            max_step=max_length / n_points,
            rtol=1e-6,
            atol=1e-8
        )
        
        if not sol.success:
            warnings.warn(f"Integration failed: {sol.message}")
            # Return partial result or original point
            return np.array([start_point[:2]] * n_points)
        
        # Generate evenly spaced points
        if direction == 'both':
            s = np.linspace(-max_length, max_length, n_points)
        elif direction == 'forward':
            s = np.linspace(0, max_length, n_points)
        else:
            s = np.linspace(-max_length, 0, n_points)
        
        result = sol.sol(s)
        
        # Return as (n_points, 2) array
        return result[:2, :].T
        
    except Exception as e:
        warnings.warn(f"Streamline generation error: {e}")
        return np.array([start_point[:2]] * n_points)


def generate_streamline_grid(
    solver,
    airfoil=None,
    x_range: Tuple[float, float] = (-1.0, 2.0),
    y_range: Tuple[float, float] = (-1.0, 1.0),
    n_x: int = 20,
    n_y: int = 20,
    max_length: float = 5.0,
    direction: str = 'forward'
) -> List[np.ndarray]:
    """
    Generate a grid of streamlines.
    
    Args:
        solver: Solver instance
        airfoil: Airfoil object (for boundary conditions)
        x_range: (x_min, x_max)
        y_range: (y_min, y_max)
        n_x: Number of streamlines in x direction
        n_y: Number of streamlines in y direction
        max_length: Maximum streamline length
        direction: Integration direction
        
    Returns:
        List of streamline arrays
    """
    streamlines = []
    
    x_min, x_max = x_range
    y_min, y_max = y_range
    
    # Generate starting points
    x_start = np.linspace(x_min, x_max, n_x)
    y_start = np.linspace(y_min, y_max, n_y)
    
    for y0 in y_start:
        for x0 in x_start:
            start_point = np.array([x0, y0])
            
            # Skip points inside airfoil if provided
            if airfoil is not None and _point_inside_airfoil(start_point, airfoil):
                continue
            
            streamline = generate_streamline(
                solver, start_point,
                direction=direction,
                max_length=max_length
            )
            streamlines.append(streamline)
    
    return streamlines


def generate_airfoil_streamlines(
    solver,
    airfoil,
    num_streamlines: int = 20,
    clearance: float = 0.1,
    max_length: float = 5.0,
    direction: str = 'both'
) -> List[np.ndarray]:
    """
    Generate streamlines around an airfoil.
    
    Args:
        solver: Solver instance
        airfoil: Airfoil object
        num_streamlines: Number of streamlines to generate
        clearance: Distance from airfoil surface to start streamlines
        max_length: Maximum streamline length
        direction: Integration direction
        
    Returns:
        List of streamline arrays
    """
    streamlines = []
    chord = airfoil.chord()
    
    if chord == 0:
        chord = 1.0
    
    # Generate starting points around the airfoil
    # Use more points near the airfoil for better resolution
    
    # Lower surface starting points
    n_lower = num_streamlines // 2
    for i in range(n_lower):
        # Start below the airfoil
        y_offset = -clearance * chord * (0.5 + 0.5 * i / n_lower)
        start_point = np.array([0.0, y_offset])
        streamline = generate_streamline(
            solver, start_point,
            direction=direction,
            max_length=max_length
        )
        streamlines.append(streamline)
    
    # Upper surface starting points
    n_upper = num_streamlines - n_lower
    for i in range(n_upper):
        # Start above the airfoil
        y_offset = clearance * chord * (0.5 + 0.5 * i / n_upper)
        start_point = np.array([0.0, y_offset])
        streamline = generate_streamline(
            solver, start_point,
            direction=direction,
            max_length=max_length
        )
        streamlines.append(streamline)
    
    # Additional streamlines from left side
    n_side = num_streamlines // 4
    for i in range(n_side):
        x_offset = -clearance * chord * (1.0 + 0.5 * i / n_side)
        y_offset = 0.0
        start_point = np.array([x_offset, y_offset])
        streamline = generate_streamline(
            solver, start_point,
            direction=direction,
            max_length=max_length
        )
        streamlines.append(streamline)
    
    return streamlines


def generate_wing_streamlines(
    solver,
    wing_geometry: dict,
    num_streamlines: int = 20,
    streamlines_spanwise: int = 5,
    clearance: float = 0.1,
    max_length: float = 5.0,
    direction: str = 'both'
) -> Dict[str, List[np.ndarray]]:
    """
    Generate streamlines around a wing.
    
    Args:
        solver: Solver instance
        wing_geometry: Wing geometry dictionary with keys:
            - span: Wing span
            - root_chord: Root chord
            - tip_chord: Tip chord
            - sweep: Sweep angle
        num_streamlines: Total number of streamlines
        streamlines_spanwise: Number of spanwise stations
        clearance: Distance from wing surface
        max_length: Maximum streamline length
        direction: Integration direction
        
    Returns:
        Dictionary mapping spanwise station to list of streamlines
    """
    results = {}
    span = wing_geometry.get('span', 1.0)
    root_chord = wing_geometry.get('root_chord', 1.0)
    tip_chord = wing_geometry.get('tip_chord', root_chord)
    sweep = np.radians(wing_geometry.get('sweep', 0.0))
    
    # Generate spanwise stations
    stations = np.linspace(0, span / 2, streamlines_spanwise)
    
    for y_station in stations:
        # Chord at this station (linear taper)
        taper_ratio = tip_chord / root_chord
        chord = root_chord * (1 + (taper_ratio - 1) * (y_station / (span / 2)))
        
        station_key = f"y={y_station:.3f}"
        streamlines = []
        
        # Generate streamlines at this station
        n_streamlines = max(1, num_streamlines // streamlines_spanwise)
        
        for i in range(n_streamlines):
            # Offset from wing surface
            z_offset = clearance * chord * (0.5 + 0.5 * i / n_streamlines)
            
            # account for sweep - LE moves forward with y
            sweep_offset = y_station * np.tan(sweep)
            
            start_point = np.array([sweep_offset, y_station, z_offset])
            streamline = generate_streamline(
                solver, start_point,
                direction=direction,
                max_length=max_length
            )
            streamlines.append(streamline)
        
        results[station_key] = streamlines
    
    return results


def _point_inside_airfoil(point: np.ndarray, airfoil) -> bool:
    """
    Check if a point is inside an airfoil.
    
    Uses a simple point-in-polygon check based on winding number.
    
    Args:
        point: Point to check [x, y]
        airfoil: Airfoil object
        
    Returns:
        True if point is inside airfoil
    """
    x, y = point
    
    # Check bounding box first
    if (x < airfoil.x.min() or x > airfoil.x.max() or
        y < airfoil.y.min() or y > airfoil.y.max()):
        return False
    
    # Ray casting algorithm for point-in-polygon
    x_coords = airfoil.x
    y_coords = airfoil.y
    
    n = len(x_coords)
    inside = False
    
    j = n - 1
    for i in range(n):
        if ((y_coords[i] > y) != (y_coords[j] > y)) and \
           (x < (x_coords[j] - x_coords[i]) * (y - y_coords[i]) / 
            (y_coords[j] - y_coords[i]) + x_coords[i]):
            inside = not inside
        j = i
    
    return inside


# ==============================================================================
# Plotting Functions
# ==============================================================================

def plot_streamlines(
    streamlines: List[np.ndarray],
    airfoil=None,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
    color: str = 'blue',
    linewidth: float = 1.0,
    alpha: float = 0.7,
    **kwargs
) -> plt.Axes:
    """
    Plot streamlines.
    
    Args:
        streamlines: List of streamline arrays
        airfoil: Airfoil object to overlay
        ax: Matplotlib axes object
        show: If True, display the plot
        color: Line color
        linewidth: Line width
        alpha: Line transparency
        **kwargs: Additional arguments for plot
        
    Returns:
        Matplotlib axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot each streamline
    for streamline in streamlines:
        # Skip empty or single-point streamlines
        if len(streamline) < 2:
            continue
        
        x = streamline[:, 0]
        y = streamline[:, 1]
        
        ax.plot(x, y, color=color, linewidth=linewidth,
                alpha=alpha, **kwargs)
    
    # Overlay airfoil if provided
    if airfoil is not None:
        ax.plot(airfoil.x, airfoil.y, 'k-', linewidth=2, zorder=10)
    
    # Set equal aspect ratio
    ax.set_aspect('equal', 'box')
    
    # Set labels
    ax.set_xlabel('x (chord lengths)', fontsize=12)
    ax.set_ylabel('y (chord lengths)', fontsize=12)
    ax.set_title('Streamline Visualization', fontsize=14)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Set reasonable limits if not already set
    if ax.get_xlim()[1] <= ax.get_xlim()[0]:
        # Limits not set, use defaults
        all_x = []
        all_y = []
        for streamline in streamlines:
            if len(streamline) >= 2:
                all_x.extend(streamline[:, 0])
                all_y.extend(streamline[:, 1])
        
        if all_x:
            padding = 0.1 * (max(all_x) - min(all_x))
            ax.set_xlim(min(all_x) - padding, max(all_x) + padding)
            ax.set_ylim(min(all_y) - padding, max(all_y) + padding)
    
    if show:
        plt.show()
    
    return ax


def plot_streamline_field(
    X: np.ndarray,
    Y: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    airfoil=None,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
    **kwargs
) -> plt.Axes:
    """
    Plot streamline field from velocity grid.
    
    Uses matplotlib's streamplot for efficient visualization.
    
    Args:
        X, Y: Coordinate grids
        U, V: Velocity component grids
        airfoil: Airfoil object to overlay
        ax: Matplotlib axes object
        show: If True, display the plot
        **kwargs: Additional arguments for streamplot
        
    Returns:
        Matplotlib axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create streamline plot
    streamplot_kwargs = {
        'color': 'blue',
        'linewidth': 1.0,
        'density': 1.5,
        'arrowstyle': '-',
        'maxlength': 4.0
    }
    streamplot_kwargs.update(kwargs)
    
    strm = ax.streamplot(X, Y, U, V, **streamplot_kwargs)
    
    # Overlay airfoil if provided
    if airfoil is not None:
        ax.plot(airfoil.x, airfoil.y, 'k-', linewidth=2, zorder=10)
    
    # Set equal aspect ratio
    ax.set_aspect('equal', 'box')
    
    # Set labels
    ax.set_xlabel('x (chord lengths)', fontsize=12)
    ax.set_ylabel('y (chord lengths)', fontsize=12)
    ax.set_title('Streamline Field', fontsize=14)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    if show:
        plt.show()
    
    return ax


def plot_3d_streamlines(
    streamlines: List[np.ndarray],
    airfoil=None,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
    **kwargs
) -> plt.Axes:
    """
    Plot 3D streamlines.
    
    Args:
        streamlines: List of 3D streamline arrays
        airfoil: Airfoil object (not used in 3D)
        ax: Matplotlib axes object (3D)
        show: If True, display the plot
        **kwargs: Additional arguments for plot
        
    Returns:
        3D Matplotlib axes object
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    if ax is None:
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
    
    # Plot each streamline
    for streamline in streamlines:
        if len(streamline) < 2:
            continue
        
        x = streamline[:, 0]
        y = streamline[:, 1]
        z = streamline[:, 2] if streamline.shape[1] == 3 else np.zeros_like(x)
        
        ax.plot(x, y, z, **kwargs)
    
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_zlabel('z', fontsize=12)
    ax.set_title('3D Streamline Visualization', fontsize=14)
    
    if show:
        plt.show()
    
    return ax


# ==============================================================================
# Export Functions
# ==============================================================================

def export_streamlines_csv(
    streamlines: List[np.ndarray],
    filename: str,
    freestream_velocity: float = 1.0,
    density: float = 1.0
) -> str:
    """
    Export streamlines to CSV file.
    
    Args:
        streamlines: List of streamline arrays
        filename: Output CSV filename
        freestream_velocity: Freestream velocity for velocity calculation
        density: Fluid density
        
    Returns:
        Path to the created file
    """
    # Ensure directory exists
    dir_path = os.path.dirname(filename)
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path)
    
    with open(filename, 'w') as f:
        # Header
        f.write('# Streamline Export\n')
        f.write(f'# Freestream Velocity: {freestream_velocity:.6f}\n')
        f.write(f'# Density: {density:.6f}\n')
        f.write(f'# Number of streamlines: {len(streamlines)}\n')
        f.write('\n')
        
        # Data header
        f.write('streamline_id,x,y\n')
        
        # Data rows
        for idx, streamline in enumerate(streamlines):
            for point in streamline:
                f.write(f'{idx},{point[0]:.6f},{point[1]:.6f}\n')
            # Blank line between streamlines
            f.write('\n')
    
    return filename


def export_streamlines_svg(
    streamlines: List[np.ndarray],
    airfoil: Optional[object] = None,
    filename: str = "",
    **kwargs
) -> str:
    """
    Export streamline plot to SVG file.
    
    Args:
        streamlines: List of streamline arrays
        airfoil: Airfoil object
        filename: Output SVG filename
        **kwargs: Arguments for plot_streamlines
        
    Returns:
        Path to the created file
    """
    # Extract show from kwargs
    show = kwargs.pop('show', False)
    
    # Ensure directory exists
    dir_path = os.path.dirname(filename)
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path)
    
    # Create plot
    ax = plot_streamlines(streamlines, airfoil, show=show, **kwargs)
    
    # Save as SVG
    plt.savefig(filename, format='svg', bbox_inches='tight')
    
    # Close figure if not showing
    if not show:
        plt.close()
    
    return filename


def export_streamlines_png(
    streamlines: List[np.ndarray],
    airfoil: Optional[object] = None,
    filename: str = "",
    dpi: int = 300,
    **kwargs
) -> str:
    """
    Export streamline plot to PNG file.
    
    Args:
        streamlines: List of streamline arrays
        airfoil: Airfoil object
        filename: Output PNG filename
        dpi: Resolution in dots per inch
        **kwargs: Arguments for plot_streamlines
        
    Returns:
        Path to the created file
    """
    # Extract show from kwargs
    show = kwargs.pop('show', False)
    
    # Ensure directory exists
    dir_path = os.path.dirname(filename)
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path)
    
    # Create plot
    ax = plot_streamlines(streamlines, airfoil, show=show, **kwargs)
    
    # Save as PNG with specified DPI
    plt.savefig(filename, format='png', bbox_inches='tight', dpi=dpi)
    
    # Close figure if not showing
    if not show:
        plt.close()
    
    return filename


def export_streamlines(
    streamlines: List[np.ndarray],
    airfoil: Optional[object] = None,
    filename: str = "",
    formats: Optional[List[str]] = None,
    **kwargs
) -> Dict[str, str]:
    """
    Export streamlines to multiple file formats.
    
    Args:
        streamlines: List of streamline arrays
        airfoil: Airfoil object
        filename: Base filename (extension will be added)
        formats: List of formats ['csv', 'svg', 'png']. If None, exports all
        **kwargs: Additional arguments for each export function
        
    Returns:
        Dictionary mapping format to output file path
    """
    if formats is None:
        formats = ['csv', 'svg', 'png']
    
    # Remove extensions from filename
    base_filename = os.path.splitext(filename)[0]
    
    results = {}
    
    for fmt in formats:
        fmt_lower = fmt.lower().strip()
        
        if fmt_lower == 'csv':
            results['csv'] = export_streamlines_csv(streamlines, base_filename + '.csv', **kwargs)
        elif fmt_lower == 'svg':
            results['svg'] = export_streamlines_svg(streamlines, airfoil, base_filename + '.svg', **kwargs)
        elif fmt_lower == 'png':
            results['png'] = export_streamlines_png(streamlines, airfoil, base_filename + '.png', **kwargs)
        else:
            raise ValueError(f"Unsupported format: {fmt}. Use 'csv', 'svg', or 'png'.")
    
    return results


# ==============================================================================
# Unsteady Flow Functions
# ==============================================================================

def generate_unsteady_streamlines(
    solver,
    airfoil=None,
    time_steps: List[float] = None,
    **kwargs
) -> Dict[float, List[np.ndarray]]:
    """
    Generate streamlines for unsteady flow at multiple time steps.
    
    Args:
        solver: Unsteady solver instance
        airfoil: Airfoil object
        time_steps: List of time steps to analyze
        **kwargs: Arguments for generate_streamline_grid
        
    Returns:
        Dictionary mapping time to list of streamlines
    """
    if time_steps is None:
        time_steps = [0.0]
    
    results = {}
    
    for t in time_steps:
        # Set solver to this time step
        if hasattr(solver, 'set_time'):
            solver.set_time(t)
        
        # Generate streamlines at this time
        if airfoil is not None:
            streamlines = generate_airfoil_streamlines(solver, airfoil, **kwargs)
        else:
            streamlines = generate_streamline_grid(solver, **kwargs)
        
        results[t] = streamlines
    
    return results


def animate_streamlines(
    streamlines_history: Dict[float, List[np.ndarray]],
    airfoil=None,
    interval: int = 100,
    save_path: Optional[str] = None
):
    """
    Create an animation of streamlines over time.
    
    Args:
        streamlines_history: Dictionary mapping time to streamlines
        airfoil: Airfoil object to overlay
        interval: Animation interval in milliseconds
        save_path: If provided, save as video file
    """
    import matplotlib.animation as animation
    
    times = sorted(streamlines_history.keys())
    streamlines_list = [streamlines_history[t] for t in times]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Set up plot
    if airfoil is not None:
        airfoil_line, = ax.plot(airfoil.x, airfoil.y, 'k-', linewidth=2)
    else:
        airfoil_line = None
    
    # Create line objects for streamlines
    line_objects = []
    for i, streamline in enumerate(streamlines_list[0]):
        if len(streamline) >= 2:
            line, = ax.plot([], [], 'b-', linewidth=1, alpha=0.7)
            line_objects.append(line)
    
    ax.set_aspect('equal', 'box')
    ax.set_xlabel('x (chord lengths)')
    ax.set_ylabel('y (chord lengths)')
    ax.set_title('Unsteady Streamline Animation')
    ax.grid(True, alpha=0.3)
    
    # Determine limits from all streamlines
    all_x = []
    all_y = []
    for streamlines in streamlines_list:
        for streamline in streamlines:
            if len(streamline) >= 2:
                all_x.extend(streamline[:, 0])
                all_y.extend(streamline[:, 1])
    
    if all_x:
        padding = 0.1 * (max(all_x) - min(all_x))
        ax.set_xlim(min(all_x) - padding, max(all_x) + padding)
        ax.set_ylim(min(all_y) - padding, max(all_y) + padding)
    
    def update(frame):
        """Update animation frame."""
        time = times[frame]
        streamlines = streamlines_list[frame]
        
        ax.set_title(f'Streamlines at t = {time:.3f}')
        
        for i, (line, streamline) in enumerate(zip(line_objects, streamlines)):
            if len(streamline) >= 2:
                line.set_data(streamline[:, 0], streamline[:, 1])
        
        return line_objects
    
    anim = animation.FuncAnimation(
        fig, update, frames=len(times),
        interval=interval, blit=False, repeat=True
    )
    
    if save_path:
        # Save as video (requires ffmpeg)
        anim.save(save_path, writer='ffmpeg', fps=1000/interval)
    
    plt.show()
    
    return anim
