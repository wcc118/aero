"""
Post-processing module for pressure coefficient and force calculations.

This module provides functions for post-processing analysis results,
including pressure coefficient distribution, force coefficients,
and visualization tools.

Main functions:
    - calculate_cp: Calculate pressure coefficient
    - calculate_coefficients: Calculate force coefficients
    - integrate_surface_pressure: Integrate pressure over surface
    - plot_cp_distribution: Plot Cp vs x/c
    - plot_streamlines: Plot streamlines around airfoil
"""

import numpy as np
import matplotlib.pyplot as plt


def calculate_cp(velocity, freestream_velocity):
    """
    Calculate pressure coefficient from velocities.
    
    Uses Bernoulli's equation for incompressible flow:
    Cp = 1 - (V / V_inf)^2
    
    Args:
        velocity: Local velocity magnitude
        freestream_velocity: Freestream velocity magnitude
        
    Returns:
        Pressure coefficient Cp
    """
    if freestream_velocity < 1e-10:
        freestream_velocity = 1.0
    
    cp = 1 - (velocity / freestream_velocity)**2
    
    return cp


def calculate_coefficients(solver, airfoil, freestream_velocity, density=1.0):
    """
    Calculate force coefficients from solver results.
    
    Calculates:
    - Cl: Lift coefficient
    - Cd: Drag coefficient (zero for potential flow)
    - Cm: Moment coefficient about quarter-chord
    
    Args:
        solver: Panel solver with solved results
        airfoil: Airfoil object
        freestream_velocity: Freestream velocity magnitude
        density: Fluid density
        
    Returns:
        Dictionary with Cl, Cd, Cm
    """
    # Get面板 results
    cp = solver.calculate_pressure_coefficient()
    panels = solver.panels
    
    # Reference dimensions
    chord = airfoil.max_thickness() * 2 if airfoil.max_thickness() > 0 else 1.0
    ref_point = np.array([0.25 * chord, 0.0])  # Quarter-chord
    
    # Calculate coefficients
    # Force coefficients from pressure integration
    # dF = -p * n * dS = -0.5 * rho * V_inf^2 * Cp * n * dS
    
    cx = 0.0  # Axial force coefficient
    cz = 0.0  # Normal force coefficient
    
    for i, panel in enumerate(panels):
        dS = panel.length
        cp_i = cp[i]
        
        # Force components (negative pressure acts inward)
        dx = -cp_i * dS * panel.normal[0]
        dz = -cp_i * dS * panel.normal[1]
        
        cx += dx
        cz += dz
    
    # Convert to lift and drag (assuming flow in x-direction)
    # Lift is in z-direction, drag is in x-direction
    cl = cz  # Lift coefficient (normal force)
    cd = cx  # Drag coefficient (axial force)
    
    # Moment about quarter-chord
    cm = 0.0
    for i, panel in enumerate(panels):
        dS = panel.length
        cp_i = cp[i]
        
        # Vector from reference point to panel center
        r = panel.center - ref_point
        
        # Moment contribution: r x F
        # For 2D: M = x*Fz - z*Fx
        dx = -cp_i * dS * panel.normal[0]
        dz = -cp_i * dS * panel.normal[1]
        
        cm += r[0] * dz - r[1] * dx
    
    # Normalize coefficients
    q_inf = 0.5 * density * freestream_velocity**2
    ref_area = chord * 1.0  # Unit span
    
    # Moment coefficient
    cm = cm / (0.5 * density * freestream_velocity**2 * chord * 1.0)
    
    return {
        'lift_coefficient': cl,
        'drag_coefficient': cd,
        'moment_coefficient': cm
    }


def integrate_surface_pressure(airfoil, cp, density=1.0, freestream_velocity=1.0):
    """
    Integrate pressure distribution to get总 forces.
    
    Args:
        airfoil: Airfoil object
        cp: Array of pressure coefficients
        density: Fluid density
        freestream_velocity: Freestream velocity
        
    Returns:
        Dictionary with total force coefficients
    """
    # This function would integrate Cp to get forces
    # For now, use the calculate_coefficients function
    return calculate_coefficients(airfoil, cp, density, freestream_velocity)


def plot_cp_distribution(airfoil, cp, ax=None, show=True, **kwargs):
    """
    Plot pressure coefficient distribution along airfoil.
    
    Args:
        airfoil: Airfoil object
        cp: Array of pressure coefficients (should match panel count or airfoil points)
        ax: Matplotlib axes object
        show: If True, display the plot
        **kwargs: Additional plot arguments
        
    Returns:
        Matplotlib axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Average Cp for upper and lower surfaces
    le_idx = np.argmin(airfoil.x)
    
    # Upper surface
    x_u = airfoil.x[:le_idx + 1]
    cp_u = cp[:le_idx + 1] if len(cp) == len(airfoil.x) else cp[:len(x_u)]
    
    # Lower surface
    x_l = airfoil.x[le_idx:]
    cp_l = cp[le_idx:] if len(cp) == len(airfoil.x) else cp[len(x_u)-1:]
    
    # Plot upper surface (positive Cp up)
    ax.plot(x_u, cp_u, 'b-', label='Upper surface', **kwargs)
    
    # Plot lower surface (invert for better visualization)
    ax.plot(x_l, cp_l, 'r-', label='Lower surface', **kwargs)
    
    ax.set_xlabel('x/c')
    ax.set_ylabel('Pressure Coefficient (Cp)')
    ax.set_title('Pressure Coefficient Distribution')
    ax.invert_yaxis()  # Cp is usually plotted with negative values up
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.axis('tight')
    
    if show:
        plt.show()
    
    return ax


def plot_streamlines(solver, x_range=None, y_range=None, n_points=100, ax=None, show=True, **kwargs):
    """
    Plot streamlines around the airfoil.
    
    Args:
        solver: Solved panel solver
        x_range: X-axis range [min, max]
        y_range: Y-axis range [min, max]
        n_points: Number of points in grid
        ax: Matplotlib axes object
        show: If True, display the plot
        **kwargs: Additional plot arguments
        
    Returns:
        Matplotlib axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    
    # Default ranges based on airfoil
    if x_range is None:
        x_range = [-0.5, 1.5]
    if y_range is None:
        y_range = [-0.5, 0.5]
    
    # Create grid
    x = np.linspace(x_range[0], x_range[1], n_points)
    y = np.linspace(y_range[0], y_range[1], n_points)
    X, Y = np.meshgrid(x, y)
    
    # Calculate velocity on grid
    U = np.zeros_like(X)
    V = np.zeros_like(Y)
    
    for i in range(n_points):
        for j in range(n_points):
            vel = solver.calculate_velocity(X[i, j], Y[i, j])
            U[i, j] = vel[0]
            V[i, j] = vel[1]
    
    # Calculate stream function
    psi = np.zeros_like(X)
    for i in range(n_points):
        for j in range(n_points):
            # Integrate velocity to get stream function
            # psi(x,y) = integral of u*dy - v*dx along a path
            # Simple numerical integration
            psi[i, j] = np.sum(U[i, :j]) * (x[1] - x[0]) if j > 0 else 0
    
    # Plot streamlines
    levels = np.linspace(np.min(psi), np.max(psi), 20)
    strm = ax.streamplot(X, Y, U, V, density=2, arrowsize=1, color='b')
    
    # Plot airfoil
    le_idx = np.argmin(solver.panels[0].panel.start[0] if solver.panels else 0)
    
    if hasattr(solver, 'airfoil'):
        ax.plot(solver.airfoil.x, solver.airfoil.y, 'k-', linewidth=2, label='Airfoil')
    
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Streamlines Around Airfoil')
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    if show:
        plt.show()
    
    return ax


def export_results_to_csv(solver, airfoil, filename='cp_distribution.csv'):
    """
    Export pressure coefficient results to CSV file.
    
    Args:
        solver: Solved panel solver
        airfoil: Airfoil object
        filename: Output filename
    """
    cp = solver.calculate_pressure_coefficient()
    panels = solver.panels
    
    with open(filename, 'w') as f:
        f.write("x,y,Cp\n")
        for i, panel in enumerate(panels):
            f.write(f"{panel.center[0]},{panel.center[1]},{cp[i]}\n")
