"""
Downwash Calculation Module for Panel Solver.

This module provides functions for calculating and visualizing downwash
induced by wing vortices in the VLM solver.

Downwash is the downward velocity component induced on the wing by its
own wake. It affects the effective angle of attack and is important for
accurate aerodynamic predictions.

Main functions:
    - calculate_downwash: Calculate downwash distribution on wing panels
    - calculate_downwash_at_point: Calculate downwash at a specific point
    - calculate_downwash_field: Calculate downwash over a field of points
    - plot_downwash: Plot downwash distribution
    - export_downwash_csv: Export downwash data to CSV
    - export_downwash_png: Export downwash plot to PNG

Usage:
    >>> from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    >>> from panel_solver.visualization.downwash import (
    ...     calculate_downwash, plot_downwash, export_downwash_csv
    ... )
    >>> 
    >>> # Create solver
    >>> surfaces = [{'span': 10.0, 'chord_root': 1.0, 'num_spanwise_panels': 8}]
    >>> freestream = np.array([10.0, 0.0, 0.0])
    >>> op = OperatingPoint(angle_of_attack=5.0)
    >>> solver = SteadyVLM(surfaces, freestream, operating_point=op)
    >>> solver.solve()
    >>> 
    >>> # Calculate downwash
    >>> downwash = calculate_downwash(solver)
    >>> 
    >>> # Plot and export
    >>> plot_downwash(solver, downwash)
    >>> export_downwash_csv(solver, downwash, 'downwash_results.csv')
"""

import os
from typing import Optional, List, Tuple, Dict
import warnings

import numpy as np
import matplotlib.pyplot as plt


def calculate_downwash(solver) -> np.ndarray:
    """
    Calculate downwash distribution on wing panels.
    
    Downwash is the downward (negative z-direction) velocity component
    induced by the wing's own wake at each panel's control point.
    
    For a steady VLM solver, the downwash is primarily from the trailing
    vortices which shed from the trailing edge panels and extend downstream.
    
    Args:
        solver: VLM solver instance (must have been solved already)
        
    Returns:
        Array of downwash velocities (w component) for each panel [ft/s or m/s]
        
    Raises:
        RuntimeError: If solver has not been solved yet
        ValueError: If solver doesn't have required attributes
        
    Example:
        >>> solver.solve()
        >>> downwash = calculate_downwash(solver)
        >>> # downwash[i] is the downwash at panel i's control point
    """
    if solver.vortex_strengths is None:
        raise RuntimeError(
            "Solver has not been run yet. Call solve() first."
        )
    
    if not hasattr(solver, 'panels') or len(solver.panels) == 0:
        raise ValueError(
            "Solver has no panels. Geometry must be discretized first."
        )
    
    n_panels = len(solver.panels)
    downwash = np.zeros(n_panels)
    
    # Calculate downwash at each panel's control point
    for i, panel in enumerate(solver.panels):
        # Calculate induced velocity at panel center
        induced = solver.calculate_induced_velocity(panel.center)
        
        # Downwash is the z-component (negative indicates downward flow)
        downwash[i] = induced[2]
    
    return downwash


def calculate_downwash_at_point(solver, point: np.ndarray) -> float:
    """
    Calculate downwash at a specific point in space.
    
    Args:
        solver: VLM solver instance (must have been solved already)
        point: Observation point [x, y, z]
        
    Returns:
        Downwash velocity (z-component) at the point
        
    Raises:
        RuntimeError: If solver has not been solved yet
        
    Example:
        >>> # Calculate downwash 10 feet behind and 5 feet below wing
        >>> point = np.array([5.0, 0.0, -5.0])
        >>> w = calculate_downwash_at_point(solver, point)
    """
    if solver.vortex_strengths is None:
        raise RuntimeError(
            "Solver has not been run yet. Call solve() first."
        )
    
    induced = solver.calculate_induced_velocity(point)
    return induced[2]  # z-component is downwash


def calculate_downwash_field(
    solver,
    x_range: Tuple[float, float] = (-1.0, 5.0),
    y_range: Tuple[float, float] = (-2.0, 2.0),
    z_range: Tuple[float, float] = (-2.0, 2.0),
    n_points: int = 50
) -> Dict[str, np.ndarray]:
    """
    Calculate downwash over a 3D field of points.
    
    Args:
        solver: VLM solver instance (must have been solved already)
        x_range: (x_min, x_max) range for calculation
        y_range: (y_min, y_max) range for calculation
        z_range: (z_min, z_max) range for calculation
        n_points: Number of points in each dimension
        
    Returns:
        Dictionary with keys:
            - 'X': X coordinate grid
            - 'Y': Y coordinate grid  
            - 'Z': Z coordinate grid
            - 'W': Downwash velocity at each point
            
    Raises:
        RuntimeError: If solver has not been solved yet
    """
    if solver.vortex_strengths is None:
        raise RuntimeError(
            "Solver has not been run yet. Call solve() first."
        )
    
    # Create sampling grid
    x = np.linspace(x_range[0], x_range[1], n_points)
    y = np.linspace(y_range[0], y_range[1], n_points)
    z = np.linspace(z_range[0], z_range[1], n_points)
    
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    
    # Calculate downwash at each grid point
    # For efficiency, calculate in batches
    W = np.zeros_like(X)
    
    n_total = n_points ** 3
    batch_size = min(1000, n_total)
    
    for i in range(0, n_total, batch_size):
        end_idx = min(i + batch_size, n_total)
        
        # Get batch of points
        points = []
        point_indices = []
        
        for idx in range(i, end_idx):
            ix = idx // (n_points * n_points)
            iy = (idx // n_points) % n_points
            iz = idx % n_points
            
            points.append([X[ix, iy, iz], Y[ix, iy, iz], Z[ix, iy, iz]])
            point_indices.append((ix, iy, iz))
        
        # Calculate induced velocities in batch
        for pt, (ix, iy, iz) in zip(points, point_indices):
            try:
                induced = solver.calculate_induced_velocity(np.array(pt))
                W[ix, iy, iz] = induced[2]
            except Exception:
                W[ix, iy, iz] = np.nan
    
    return {
        'X': X,
        'Y': Y,
        'Z': Z,
        'W': W,
        'x': x,
        'y': y,
        'z': z,
    }


def calculate_spanwise_downwash_distribution(
    solver,
    x_station: float = 0.5,
    y_range: Tuple[float, float] = None,
    n_points: int = 20
) -> Dict[str, np.ndarray]:
    """
    Calculate downwash distribution along spanwise direction at a fixed x station.
    
    Args:
        solver: VLM solver instance (must have been solved already)
        x_station: X-coordinate station to analyze
        y_range: (y_min, y_max) range. If None, uses wing span
        n_points: Number of spanwise points
        
    Returns:
        Dictionary with keys:
            - 'y': Spanwise positions
            - 'downwash': Downwash velocities at each y position
    """
    if solver.vortex_strengths is None:
        raise RuntimeError(
            "Solver has not been run yet. Call solve() first."
        )
    
    # Determine y range from wing geometry if not provided
    if y_range is None:
        y_min = float('inf')
        y_max = float('-inf')
        
        for panel in solver.panels:
            y_min = min(y_min, panel.start[1], panel.end[1])
            y_max = max(y_max, panel.start[1], panel.end[1])
        
        # Add some padding
        y_range = (y_min - 0.5, y_max + 0.5)
    
    # Generate spanwise points
    y = np.linspace(y_range[0], y_range[1], n_points)
    
    # Calculate downwash at each point
    downwash = np.zeros(n_points)
    for i, yi in enumerate(y):
        point = np.array([x_station, yi, 0.0])
        downwash[i] = calculate_downwash_at_point(solver, point)
    
    return {
        'y': y,
        'downwash': downwash,
    }


def plot_downwash(
    solver,
    downwash: np.ndarray,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
    **kwargs
) -> plt.Axes:
    """
    Plot downwash distribution along wing span.
    
    Downwash is typically displayed as a negative value (downward velocity).
    
    Args:
        solver: VLM solver instance
        downwash: Array of downwash velocities
        ax: Matplotlib axes object. If None, creates new figure
        show: If True, displays the plot
        **kwargs: Additional plotting arguments (color, linewidth, etc.)
        
    Returns:
        Matplotlib axes object
        
    Example:
        >>> solver.solve()
        >>> downwash = calculate_downwash(solver)
        >>> ax = plot_downwash(solver, downwash)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Get spanwise positions from panel centers
    y_positions = np.array([panel.center[1] for panel in solver.panels])
    
    # Get default color and other kwargs
    color = kwargs.pop('color', 'red')
    linewidth = kwargs.pop('linewidth', 2.0)
    linestyle = kwargs.pop('linestyle', '-')
    label = kwargs.pop('label', 'Downwash')
    
    # Plot downwash (convert to negative for downward direction)
    ax.plot(y_positions, downwash, color=color, linewidth=linewidth,
            linestyle=linestyle, label=label, **kwargs)
    
    # Configure plot
    ax.set_xlabel('Spanwise Position (y) [ft]', fontsize=12)
    ax.set_ylabel('Downwash (w) [ft/s]', fontsize=12)
    ax.set_title('Wing Downwash Distribution', fontsize=14)
    
    # Add zero line for reference
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3, linewidth=1)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Add legend
    ax.legend()
    
    # Fill negative area to show downward direction
    ax.fill_between(y_positions, downwash, 0, where=(downwash < 0),
                    color=color, alpha=0.2)
    
    if show:
        plt.show()
    
    return ax


def plot_downwash_field_2d(
    solver,
    downwash_field: Dict[str, np.ndarray],
    ax: Optional[plt.Axes] = None,
    show: bool = True,
    **kwargs
) -> plt.Axes:
    """
    Plot 2D downwash field (typically y-z plane at fixed x).
    
    Args:
        solver: VLM solver instance
        downwash_field: Dictionary from calculate_downwash_field()
        ax: Matplotlib axes object
        show: If True, displays the plot
        **kwargs: Additional plotting arguments
        
    Returns:
        Matplotlib axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    
    # Extract data
    Y, Z = np.meshgrid(downwash_field['y'], downwash_field['z'])
    W = downwash_field['W']
    
    # Plot downwash as contour
    # Handle NaN values
    W_plot = np.ma.masked_invalid(W)
    
    # Create contour plot
    (levels, cmap, extend) = _get_downwash_contour_params(W_plot)
    
    contour = ax.contourf(Y, Z, W_plot.T, levels=levels, cmap=cmap,
                         extend=extend, **kwargs)
    
    # Add colorbar
    cbar = plt.colorbar(contour, ax=ax, label='Downwash [ft/s]')
    
    # Overlay wing geometry if available
    # Get wing spanwise extent
    y_min = float('inf')
    y_max = float('-inf')
    for panel in solver.panels:
        y_min = min(y_min, panel.start[1], panel.end[1])
        y_max = max(y_max, panel.start[1], panel.end[1])
    
    # Draw wing as horizontal line at z=0
    wing_x = [y_min, y_max]
    ax.plot(wing_x, [0, 0], 'k-', linewidth=3, label='Wing')
    
    # Configure plot
    ax.set_xlabel('Spanwise Position (y) [ft]', fontsize=12)
    ax.set_ylabel('Vertical Position (z) [ft]', fontsize=12)
    ax.set_title('Downwash Field (y-z plane)', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', 'box')
    
    if show:
        plt.show()
    
    return ax


def _get_downwash_contour_params(data: np.ndarray) -> Tuple[List[float], str, str]:
    """
    Get contour parameters for downwash plot.
    
    Args:
        data: Downwash data array
        
    Returns:
        Tuple of (levels, colormap, extend)
    """
    # Get range of data (excluding NaN)
    vmin = np.nanmin(data)
    vmax = np.nanmax(data)
    
    # Center around zero for symmetric coloring
    abs_max = max(abs(vmin), abs(vmax))
    if abs_max < 1e-10:
        abs_max = 1.0  # Default range
    
    # Create levels from -abs_max to +abs_max
    n_levels = 20
    levels = np.linspace(-abs_max, abs_max, n_levels)
    
    # Use diverging colormap (red-blue)
    cmap = 'RdBu_r'
    extend = 'both'
    
    return levels, cmap, extend


def export_downwash_csv(
    solver,
    downwash: np.ndarray,
    filename: str,
    **kwargs
) -> str:
    """
    Export downwash data to CSV file.
    
    Args:
        solver: VLM solver instance
        downwash: Array of downwash velocities
        filename: Output CSV filename
        **kwargs: Additional arguments (not used currently)
        
    Returns:
        Path to the created file
        
    Example:
        >>> export_downwash_csv(solver, downwash, 'downwash_results.csv')
    """
    # Ensure directory exists
    dir_path = os.path.dirname(filename)
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path)
    
    # Get panel center coordinates
    x_coords = np.array([panel.center[0] for panel in solver.panels])
    y_coords = np.array([panel.center[1] for panel in solver.panels])
    z_coords = np.array([panel.center[2] for panel in solver.panels])
    
    # Write CSV file
    with open(filename, 'w') as f:
        # Header
        f.write('# Downwash Distribution Export\n')
        f.write(f'# Number of panels: {len(downwash)}\n')
        f.write(f'# Solver type: {type(solver).__name__}\n')
        f.write('\n')
        
        # Data header
        f.write('panel_id,x,y,z,downwash\n')
        
        # Data rows
        for i in range(len(downwash)):
            f.write(f'{i},{x_coords[i]:.6f},{y_coords[i]:.6f},'
                   f'{z_coords[i]:.6f},{downwash[i]:.6f}\n')
    
    return filename


def export_downwash_png(
    solver,
    downwash: np.ndarray,
    filename: str,
    dpi: int = 300,
    **kwargs
) -> str:
    """
    Export downwash plot to PNG file.
    
    Args:
        solver: VLM solver instance
        downwash: Array of downwash velocities
        filename: Output PNG filename
        dpi: Resolution in dots per inch
        **kwargs: Arguments passed to plot_downwash (excluding show)
        
    Returns:
        Path to the created file
    """
    # Extract show from kwargs if present
    show = kwargs.pop('show', False)
    
    # Ensure directory exists
    dir_path = os.path.dirname(filename)
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path)
    
    # Create plot
    ax = plot_downwash(solver, downwash, show=show, **kwargs)
    
    # Save as PNG with specified DPI
    plt.savefig(filename, format='png', bbox_inches='tight', dpi=dpi)
    
    # Close figure if not showing
    if not show:
        plt.close()
    
    return filename


def export_downwash(
    solver,
    downwash: np.ndarray,
    filename: str,
    formats: Optional[List[str]] = None,
    **kwargs
) -> Dict[str, str]:
    """
    Export downwash to multiple file formats.
    
    Args:
        solver: VLM solver instance
        downwash: Array of downwash velocities
        filename: Base filename (extension will be added)
        formats: List of formats ['csv', 'png']. If None, exports all
        **kwargs: Additional arguments for each export function
        
    Returns:
        Dictionary mapping format to output file path
        
    Example:
        >>> results = export_downwash(solver, downwash, 'downwash_results',
        ...                          formats=['csv', 'png'])
        >>> print(f"CSV: {results['csv']}")
        >>> print(f"PNG: {results['png']}")
    """
    if formats is None:
        formats = ['csv', 'png']
    
    # Remove extensions from filename
    base_filename = os.path.splitext(filename)[0]
    
    results = {}
    
    for fmt in formats:
        fmt_lower = fmt.lower().strip()
        
        if fmt_lower == 'csv':
            results['csv'] = export_downwash_csv(
                solver, downwash, base_filename + '.csv', **kwargs
            )
        elif fmt_lower == 'png':
            results['png'] = export_downwash_png(
                solver, downwash, base_filename + '.png', **kwargs
            )
        else:
            raise ValueError(
                f"Unsupported format: {fmt}. Use 'csv' or 'png'."
            )
    
    return results


def calculate_total_downwash_effect(
    solver,
    downwash: np.ndarray
) -> Dict[str, float]:
    """
    Calculate total downwash effect metrics.
    
    Args:
        solver: VLM solver instance
        downwash: Array of downwash velocities
        
    Returns:
        Dictionary with metrics:
            - 'mean_downwash': Average downwash (should be negative)
            - 'max_downwash': Maximum (least negative) downwash
            - 'min_downwash': Minimum (most negative) downwash
            - 'total_induced_drag_correlation': Correlation with lift distribution
    """
    mean_downwash = float(np.mean(downwash))
    max_downwash = float(np.max(downwash))
    min_downwash = float(np.min(downwash))
    
    # Calculate correlation with panel properties
    # Downwash should correlate with circulation strength
    if solver.vortex_strengths is not None:
        # Strength is circulation (gamma)
        strengths = np.abs(solver.vortex_strengths)
        
        # Normalize for correlation calculation
        strengths_norm = (strengths - np.mean(strengths)) / (np.std(strengths) + 1e-10)
        downwash_norm = (downwash - np.mean(downwash)) / (np.std(downwash) + 1e-10)
        
        correlation = float(np.mean(strengths_norm * downwash_norm))
    else:
        correlation = 0.0
    
    return {
        'mean_downwash': mean_downwash,
        'max_downwash': max_downwash,
        'min_downwash': min_downwash,
        'correlation_with_strength': correlation,
    }
