"""
Cp (Pressure Coefficient) Distribution Visualization Module.

This module provides functions for plotting and exporting pressure coefficient
distributions on airfoils and wings.

Main functions:
    - plot_cp_distribution: Plot Cp vs x/c for airfoils
    - plot_cp_distribution_wing: Plot Cp for wing sections
    - export_cp_csv: Export Cp data to CSV
    - export_cp_svg: Export Cp plot to SVG
    - export_cp_png: Export Cp plot to PNG
"""

import os
from typing import Optional, List, Tuple, Dict, Union

import numpy as np
import matplotlib.pyplot as plt


def plot_cp_distribution(
    airfoil,
    cp: np.ndarray,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
    **kwargs
) -> plt.Axes:
    """
    Plot pressure coefficient distribution along airfoil surface.
    
    The Cp distribution is plotted as a function of x/c (normalized chord position).
    Upper surface is plotted with positive Cp values, lower surface with negative
    Cp values for better visualization.
    
    Args:
        airfoil: Airfoil object with x, y coordinates
        cp: Array of pressure coefficients (should match number of panel points)
        ax: Matplotlib axes object. If None, creates new figure
        show: If True, displays the plot immediately
        **kwargs: Additional arguments passed to plot (e.g., color, linewidth, linestyle)
        
    Returns:
        Matplotlib axes object
        
    Example:
        >>> from panel_solver.geometry import generate_naca_4digit
        >>> from panel_solver.solver import solve_airfoil
        >>> from panel_solver.visualization.cp import plot_cp_distribution
        >>> 
        >>> airfoil = generate_naca_4digit('0012')
        >>> solver = solve_airfoil(airfoil, [0.0])
        >>> ax = plot_cp_distribution(airfoil, solver.solutions[0]['pressure_coefficients'])
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Get default color from kwargs or use blue
    color = kwargs.pop('color', 'blue')
    linewidth = kwargs.pop('linewidth', 2.0)
    linestyle = kwargs.pop('linestyle', '-')
    label = kwargs.pop('label', 'Cp distribution')
    
    # Calculate x/c normalization
    chord = airfoil.chord()
    if chord == 0:
        chord = 1.0  # Avoid division by zero
    
    # Normalize x coordinates
    x_normalized = airfoil.x / chord
    
    # Find leading edge index (minimum x coordinate)
    le_idx = np.argmin(airfoil.x)
    
    # Separate upper and lower surfaces
    # Upper surface: from LE to TE (ascending x)
    upper_len = min(le_idx + 1, len(cp))
    x_u = x_normalized[:upper_len]
    cp_u = cp[:upper_len]
    
    # Lower surface: from LE to TE (descending x in original)
    lower_start = min(le_idx, len(cp) - 1)
    lower_len = min(len(cp) - lower_start, len(x_normalized) - lower_start)
    x_l = x_normalized[lower_start:lower_start + lower_len]
    cp_l = cp[lower_start:lower_start + lower_len]
    
    # Plot upper surface (positive Cp up)
    ax.plot(x_u, cp_u, color=color, linewidth=linewidth, 
            linestyle=linestyle, label=f'{label} (upper)', **kwargs)
    
    # Plot lower surface (invert for better visualization)
    # Use same color but dashed for distinction
    ax.plot(x_l, cp_l, color=color, linewidth=linewidth,
            linestyle='--', label=f'{label} (lower)', **kwargs)
    
    # Configure plot appearance
    ax.set_xlabel('x/c', fontsize=12)
    ax.set_ylabel('Pressure Coefficient (Cp)', fontsize=12)
    ax.set_title('Pressure Coefficient Distribution', fontsize=14)
    
    # Invert y-axis so negative Cp values are upward (standard aerodynamic plotting)
    ax.invert_yaxis()
    
    # Add grid for readability
    ax.grid(True, alpha=0.3)
    
    # Add legend
    ax.legend()
    
    # Set axis limits with some padding
    ax.set_xlim(0, 1)
    
    # Handle edge case where all Cp values are NaN
    if np.all(~np.isfinite(cp)):
        # Default range for all-NaN case
        ax.set_ylim(2, -2)
    else:
        cp_range = np.nanmax(cp) - np.nanmin(cp)
        if cp_range > 0:
            ax.set_ylim(np.nanmax(cp) + 0.1 * cp_range, np.nanmin(cp) - 0.1 * cp_range)
        else:
            ax.set_ylim(np.nanmax(cp) + 0.5, np.nanmin(cp) - 0.5)
    
    if show:
        plt.show()
    
    return ax


def plot_cp_distribution_wing(
    wing_sections: List[np.ndarray],
    cp_sections: List[np.ndarray],
    chord_lengths: List[float],
    ax: Optional[plt.Axes] = None,
    show: bool = True,
    **kwargs
) -> plt.Axes:
    """
    Plot pressure coefficient distribution for wing sections.
    
    This function plots Cp distributions for multiple wing sections, allowing
    visualization of spanwise Cp variations.
    
    Args:
        wing_sections: List of x/c position arrays for each section
        cp_sections: List of Cp arrays for each section
        chord_lengths: List of chord lengths for each section (in inches)
        ax: Matplotlib axes object
        show: If True, displays the plot
        **kwargs: Additional plotting arguments (color, linewidth, etc.)
        
    Returns:
        Matplotlib axes object
        
    Example:
        >>> # For a wing with 3 sections
        >>> sections = [x_c_1, x_c_2, x_c_3]  # Each is np.ndarray of x/c positions
        >>> cps = [cp_1, cp_2, cp_3]  # Each is np.ndarray of Cp values
        >>> chords = [12.0, 10.0, 6.0]  # Chord lengths in inches
        >>> ax = plot_cp_distribution_wing(sections, cps, chords)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Get color and other kwargs
    colors = kwargs.pop('colors', None)
    linewidth = kwargs.pop('linewidth', 2.0)
    labels = kwargs.pop('labels', None)
    
    n_sections = len(wing_sections)
    
    # Generate colors if not provided
    if colors is None:
        cmap = plt.cm.tab10
        colors = [cmap(i % 10) for i in range(n_sections)]
    elif isinstance(colors, str):
        colors = [colors] * n_sections
    
    # Plot each section
    for i, (x_c, cp) in enumerate(zip(wing_sections, cp_sections)):
        color = colors[i]
        label = labels[i] if labels and i < len(labels) else f'Section {i+1}'
        
        # Plot upper surface (positive Cp up)
        le_idx = np.argmin(x_c) if len(x_c) > 0 else 0
        
        if le_idx > 0 and le_idx < len(x_c):
            # Has both upper and lower surfaces
            x_u = x_c[:le_idx + 1]
            cp_u = cp[:le_idx + 1]
            
            x_l = x_c[le_idx:]
            cp_l = cp[le_idx:]
            
            ax.plot(x_u, cp_u, color=color, linewidth=linewidth,
                    label=f'{label} (upper)', **kwargs)
            ax.plot(x_l, cp_l, color=color, linewidth=linewidth,
                    linestyle='--', **kwargs)
        else:
            # Single surface or incomplete
            ax.plot(x_c, cp, color=color, linewidth=linewidth, label=label, **kwargs)
    
    # Configure plot
    ax.set_xlabel('x/c', fontsize=12)
    ax.set_ylabel('Pressure Coefficient (Cp)', fontsize=12)
    ax.set_title('Wing Section Cp Distribution', fontsize=14)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim(0, 1)
    
    # Calculate dynamic y limits
    all_cp = np.concatenate(cp_sections) if cp_sections else [0]
    
    # Handle edge case where all Cp values are NaN
    if np.all(~np.isfinite(all_cp)):
        ax.set_ylim(2, -2)
    else:
        cp_range = np.nanmax(all_cp) - np.nanmin(all_cp)
        if cp_range > 0:
            ax.set_ylim(np.nanmax(all_cp) + 0.1 * cp_range, 
                        np.nanmin(all_cp) - 0.1 * cp_range)
    
    if show:
        plt.show()
    
    return ax


def export_cp_csv(
    airfoil,
    cp: np.ndarray,
    filename: str,
    freestream_velocity: float = 1.0,
    density: float = 1.0,
    panel_centers: Optional[np.ndarray] = None
) -> str:
    """
    Export pressure coefficient data to CSV file.
    
    The CSV contains columns for:
    - x: X coordinate in inches (panel center)
    - y: Y coordinate in inches (panel center)
    - x_c: Normalized x/c position
    - Cp: Pressure coefficient
    - V: Surface velocity (calculated from Cp)
    
    Args:
        airfoil: Airfoil object with coordinates
        cp: Array of pressure coefficients
        filename: Output CSV filename
        freestream_velocity: Freestream velocity (for velocity calculation)
        density: Fluid density (for pressure calculation)
        panel_centers: Optional array of (x, y) panel center coordinates
            If None, will attempt to use airfoil.x/y (only works if cp matches airfoil size)
        
    Returns:
        Path to the created file
        
    Example:
        >>> export_cp_csv(airfoil, cp_values, 'output.csv', 
        ...               freestream_velocity=100.0, density=0.002378)
    """
    # Ensure directory exists
    dir_path = os.path.dirname(filename)
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path)
    
    # Calculate x/c
    chord = airfoil.chord()
    if chord == 0:
        chord = 1.0
    
    # Handle case where cp doesn't match airfoil point count
    # This happens when cp is from panel centers (VLM, vortex solver)
    if panel_centers is None:
        if len(cp) == len(airfoil.x):
            # Use airfoil coordinates directly
            x_coords = airfoil.x
            y_coords = airfoil.y
            x_normalized = airfoil.x / chord
        else:
            # Can't determine panel centers from airfoil alone
            # Create simple approximation based on x/c positions
            x_normalized = np.linspace(0, 1, len(cp))
            x_coords = x_normalized * chord
            y_coords = np.zeros_like(x_coords)
    else:
        # Use provided panel centers
        x_coords = panel_centers[:, 0]
        y_coords = panel_centers[:, 1]
        x_normalized = x_coords / chord
    
    # Calculate surface velocity from Cp using Bernoulli
    # Cp = 1 - (V/V_inf)^2 => V = V_inf * sqrt(1 - Cp)
    # Handle cases where Cp >= 1 (V becomes imaginary or zero)
    velocities = np.zeros_like(cp)
    valid_mask = cp < 1.0
    with np.errstate(invalid='ignore'):
        velocities[valid_mask] = freestream_velocity * np.sqrt(1 - cp[valid_mask])
        # Set velocities for Cp >= 1 to 0 (stagnation or overpressure)
        velocities[~valid_mask & np.isfinite(cp)] = 0.0
    # Handle NaN values
    velocities[~np.isfinite(cp)] = 0.0
    
    # Write CSV file
    with open(filename, 'w') as f:
        # Header
        f.write('# Pressure Coefficient Distribution Export\n')
        f.write(f'# Airfoil: {airfoil.name}\n')
        f.write(f'# Chord: {chord:.6f} inches\n')
        f.write(f'# Freestream Velocity: {freestream_velocity:.6f}\n')
        f.write(f'# Density: {density:.6f}\n')
        f.write(f'# Number of panels/points: {len(cp)}\n')
        f.write('\n')
        
        # Data header
        f.write('x,inches,y,inches,x_c,Cp,V,inches_per_sec\n')
        
        # Data rows
        for i in range(len(cp)):
            f.write(f'{x_coords[i]:.6f},{y_coords[i]:.6f},{x_normalized[i]:.6f},'
                   f'{cp[i]:.6f},{velocities[i]:.6f}\n')
    
    return filename


def export_cp_svg(
    airfoil,
    cp: np.ndarray,
    filename: str,
    **kwargs
) -> str:
    """
    Export Cp distribution plot to SVG file.
    
    Args:
        airfoil: Airfoil object
        cp: Array of pressure coefficients
        filename: Output SVG filename
        **kwargs: Arguments passed to plot_cp_distribution (excluding show)
        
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
    ax = plot_cp_distribution(airfoil, cp, show=show, **kwargs)
    
    # Save as SVG
    plt.savefig(filename, format='svg', bbox_inches='tight')
    
    # Close figure if not showing
    if not show:
        plt.close()
    
    return filename


def export_cp_png(
    airfoil,
    cp: np.ndarray,
    filename: str,
    dpi: int = 300,
    **kwargs
) -> str:
    """
    Export Cp distribution plot to PNG file.
    
    Args:
        airfoil: Airfoil object
        cp: Array of pressure coefficients
        filename: Output PNG filename
        dpi: Resolution in dots per inch
        **kwargs: Arguments passed to plot_cp_distribution (excluding show)
        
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
    ax = plot_cp_distribution(airfoil, cp, show=show, **kwargs)
    
    # Save as PNG with specified DPI
    plt.savefig(filename, format='png', bbox_inches='tight', dpi=dpi)
    
    # Close figure if not showing
    if not show:
        plt.close()
    
    return filename


def export_cp(
    airfoil,
    cp: np.ndarray,
    filename: str,
    formats: Optional[List[str]] = None,
    **kwargs
) -> Dict[str, str]:
    """
    Export Cp distribution to multiple file formats.
    
    Args:
        airfoil: Airfoil object
        cp: Array of pressure coefficients
        filename: Base filename (extension will be added)
        formats: List of formats ['csv', 'svg', 'png']. If None, exports all
        **kwargs: Additional arguments for each export function
        
    Returns:
        Dictionary mapping format to output file path
        
    Example:
        >>> results = export_cp(airfoil, cp_values, 'airfoil_results',
        ...                     formats=['csv', 'png'])
        >>> print(f"CSV: {results['csv']}")
        >>> print(f"PNG: {results['png']}")
    """
    if formats is None:
        formats = ['csv', 'svg', 'png']
    
    # Remove extensions from filename
    base_filename = os.path.splitext(filename)[0]
    
    results = {}
    
    for fmt in formats:
        fmt_lower = fmt.lower().strip()
        
        if fmt_lower == 'csv':
            results['csv'] = export_cp_csv(airfoil, cp, base_filename + '.csv', **kwargs)
        elif fmt_lower == 'svg':
            results['svg'] = export_cp_svg(airfoil, cp, base_filename + '.svg', **kwargs)
        elif fmt_lower == 'png':
            results['png'] = export_cp_png(airfoil, cp, base_filename + '.png', **kwargs)
        else:
            raise ValueError(f"Unsupported format: {fmt}. Use 'csv', 'svg', or 'png'.")
    
    return results


def calculate_cpmx(
    cp: np.ndarray,
    x_normalized: np.ndarray
) -> Tuple[float, float]:
    """
    Calculate approximate moment coefficient from Cp distribution.
    
    Uses the formula:
    Cm = integral of (Cp * (x/c - 0.25) * d(x/c))
    
    This is a simplified trapezoidal integration.
    
    Args:
        cp: Array of pressure coefficients
        x_normalized: Array of x/c positions
        
    Returns:
        Tuple of (Cm, moment_about_quarter_chord)
    """
    # Ensure arrays are numpy arrays
    cp = np.asarray(cp)
    x_normalized = np.asarray(x_normalized)
    
    # Filter out NaN values
    valid = np.isfinite(cp) & np.isfinite(x_normalized)
    
    if not np.any(valid):
        # All values are NaN or invalid
        return 0.0, 0.0
    
    # Apply filter
    cp_valid = cp[valid]
    x_valid = x_normalized[valid]
    
    # Sort by x/c to ensure proper integration order
    sort_idx = np.argsort(x_valid)
    x_sorted = x_valid[sort_idx]
    cp_sorted = cp_valid[sort_idx]
    
    # Check if we have enough points for integration
    if len(x_sorted) < 2:
        return 0.0, 0.0
    
    # Calculate moment coefficient using trapezoidal integration
    # Cm = integral(Cp * (x/c - 0.25) * d(x/c))
    moment_arm = x_sorted - 0.25
    integrand = cp_sorted * moment_arm
    
    # Trapezoidal integration (use scipy if available, otherwise implement manually)
    # Note: np.trapz was removed in NumPy 2.0
    try:
        from scipy.integrate import trapezoid
        Cm = trapezoid(integrand, x_sorted)
    except ImportError:
        # Manual trapezoidal integration
        dx = np.diff(x_sorted)
        Cm = np.sum((integrand[:-1] + integrand[1:]) / 2 * dx)
    
    return Cm
