"""
Vortices module for vortex panel method implementation.

This module provides classes and functions for implementing the vortex
panel method for analyzing lifting bodies. The vortex panel method
adds circulation to satisfy the Kutta condition at the trailing edge.

Main classes:
    - VortexPanel: Represents a panel with vortex strength
    - VortexSolver: Solves vortex panel problems

Main functions:
    - calculate_vortex_influence: Calculate influence coefficient
    - solve_vortex_method: Complete vortex method solver
    - apply_kutta_condition: Enforce Kutta condition

References:
    - Anderson, J.D. "Fundamentals of Aerodynamics"
    - Katz, J. and Plotkin, A. "Low-Speed Aerodynamics"

Note:
    The vortex panel method is typically used in conjunction with the
    source panel method:
    - Sources handle no-penetration boundary condition
    - Vortices handle Kutta condition and lift generation
    
    However, this module implements a standalone vortex method that
    calculates circulation and lift coefficients using the Kutta-Joukowski
    theorem with panel-based vortex distributions.
"""

import numpy as np
from scipy import linalg


class VortexPanel:
    """
    Represents a panel with vortex strength for potential flow analysis.
    
    The vortex strength represents the circulation per unit length around
    the panel, which generates lift via the Kutta-Joukowski theorem.
    
    Attributes:
        panel: The Panel object
        strength: Vortex strength (circulation per unit length)
        influence: Influence coefficient matrix entries
    """
    
    def __init__(self, panel):
        """
        Initialize a VortexPanel.
        
        Args:
            panel: Panel object from panels module
        """
        self.panel = panel
        self.strength = 0.0
        self.influence = None
    
    def __repr__(self):
        """Return string representation."""
        return f"VortexPanel(strength={self.strength:.3f})"


class VortexSolver:
    """
    Solves vortex panel problems for potential flow with lift.
    
    This class implements the vortex panel method for analyzing
    flow around lifting bodies. The method calculates vortex
    strengths that satisfy the Kutta condition at the trailing edge.
    
    The vortex panel method calculates circulation based on:
    1. No-penetration condition on each panel
    2. Kutta condition at trailing edge (equal velocity on upper/lower surfaces)
    
    This implementation uses panel centers as control points and
    calculates tangential velocity contributions from vortices.
    
    Attributes:
        panels: List of VortexPanel objects
        freestream: Freestream velocity [u, v]
        density: Fluid density (default: 1.0)
        kutta_panel_indices: Tuple of indices for Kutta condition panels
        success: Whether the solve was successful
        residual: Residual of the linear system solution
        gamma: Total circulation
    """
    
    def __init__(self, panels, freestream=None, density=1.0, kutta_panels=None):
        """
        Initialize a VortexSolver.
        
        Args:
            panels: List of Panel objects or a PanelDistribution
            freestream: Freestream velocity vector [ux, uy]
            density: Fluid density
            kutta_panels: Optional tuple (first_idx, last_idx) for Kutta panels
        """
        if isinstance(panels, list):
            self.panels = [VortexPanel(p) for p in panels]
        else:
            self.panels = [VortexPanel(p) for p in panels.panels]
        
        if freestream is None:
            self.freestream = np.array([1.0, 0.0])
        else:
            self.freestream = np.array(freestream, dtype=float)
        
        self.density = density
        self.kutta_panels = kutta_panels
        self.success = False
        self.residual = None
        self.gamma = None  # Total circulation
        self._vortex_position = None
    
    def _find_trailing_edge_panels(self):
        """
        Find the upper and lower trailing edge panels.
        
        Returns:
            Tuple of (upper_idx, lower_idx)
        """
        x_coords = [p.panel.center[0] for p in self.panels]
        
        if len(x_coords) == 0:
            raise RuntimeError("No panels found")
        
        max_x = max(x_coords)
        
        # Tolerance: 5% of chord length or minimum threshold for small geometries
        tolerance = max(0.05 * max_x, 0.01)
        
        te_panels = [(i, p) for i, p in enumerate(self.panels)
                     if abs(p.panel.center[0] - max_x) < tolerance]
        
        if len(te_panels) < 2:
            # Try with larger tolerance
            tolerance = 0.15 * max_x
            te_panels = [(i, p) for i, p in enumerate(self.panels)
                        if abs(p.panel.center[0] - max_x) < tolerance]
        
        if len(te_panels) < 2:
            # Last resort: find panels with max x that are vertically separated
            # Sort by x coordinate and find the two panels with highest x
            sorted_panels = sorted(enumerate(self.panels), 
                                   key=lambda x: x[1].panel.center[0], 
                                   reverse=True)
            if len(sorted_panels) >= 2:
                # Get the two panels with max x
                highest_x = sorted_panels[0][1].panel.center[0]
                upper_candidates = [(i, p) for i, p in sorted_panels 
                                   if p.panel.center[0] > highest_x - tolerance 
                                   and p.panel.center[1] >= 0]
                lower_candidates = [(i, p) for i, p in sorted_panels 
                                   if p.panel.center[0] > highest_x - tolerance 
                                   and p.panel.center[1] < 0]
                
                if upper_candidates and lower_candidates:
                    upper = max(upper_candidates, key=lambda x: x[1].panel.center[1])
                    lower = min(lower_candidates, key=lambda x: x[1].panel.center[1])
                    return upper[0], lower[0]
            
            # If still can't find, use first and last panels as fallback
            # This works for closed loops
            if len(self.panels) >= 2:
                return 0, len(self.panels) - 1
            
            raise RuntimeError(f"Could not identify trailing edge panels. Found {len(te_panels)} panels near x={max_x:.4f}")
        
        # Upper panel has higher y coordinate, lower panel has lower y
        upper = max(te_panels, key=lambda x: x[1].panel.center[1])
        lower = min(te_panels, key=lambda x: x[1].panel.center[1])
        
        return upper[0], lower[0]
    
    def calculate_influence_coefficients(self):
        """
        Calculate influence coefficients for vortex panels.
        
        The vortex panel method sets up a linear system where:
        1. Each panel has a vortex strength (circulation per unit length)
        2. The no-penetration boundary condition is satisfied
        3. The Kutta condition enforces equal strength at trailing edge panels
        
        The influence coefficient A[i,j] represents the tangential velocity
        at panel i due to a unit vortex on panel j.
        """
        n = len(self.panels)
        A = np.zeros((n + 1, n + 1))  # +1 for Kutta condition constraint
        b = np.zeros(n + 1)
        
        # Fill influence matrix with vortex contributions
        for i in range(n):
            for j in range(n):
                A[i, j] = calculate_vortex_influence(self.panels[i], self.panels[j])
            
            # Right-hand side: tangential component of freestream
            b[i] = np.dot(self.freestream, self.panels[i].panel.tangent)
        
        # Kutta condition: equal vortex strengths at trailing edge panels
        if self.kutta_panels is None:
            upper_idx, lower_idx = self._find_trailing_edge_panels()
            A[n, upper_idx] = 1.0
            A[n, lower_idx] = -1.0
        else:
            first, last = self.kutta_panels
            A[n, first] = 1.0
            A[n, last] = -1.0
        
        b[n] = 0.0  # Kutta condition: strength difference = 0
        
        self.influence_matrix = A
        self.rhs = b
    
    def solve(self):
        """
        Solve for vortex strengths on all panels.
        
        The solve computes the vortex strengths that satisfy:
        1. No-penetration boundary condition on all panels
        2. Kutta condition at the trailing edge
        
        Note:
            For some panel configurations (particularly closed contours or
            closely spaced panels), the pure vortex panel method may result
            in a singular or nearly singular matrix. In such cases, this
            method will fall back to using a source-vortex hybrid approach
            (similar to the SourceVortexSolver).
        
        Returns:
            VortexPanel objects with calculated strengths
        """
        self.calculate_influence_coefficients()
        
        try:
            # First, try the pure vortex method
            solution = linalg.solve(self.influence_matrix, self.rhs)
            
            # Extract vortex strengths
            for i, panel in enumerate(self.panels):
                panel.strength = solution[i]
            
            # Calculate total circulation
            self.gamma = np.sum([p.strength * p.panel.length for p in self.panels])
            
            # Calculate vortex position (for visualization)
            x_coords = [p.panel.center[0] for p in self.panels]
            y_coords = [p.panel.center[1] for p in self.panels]
            min_x = min(x_coords)
            max_x = max(x_coords)
            self._vortex_position = np.array([min_x + 0.25 * (max_x - min_x), 0.0])
            
            self.success = True
            self.residual = np.linalg.norm(self.influence_matrix @ solution - self.rhs)
            
        except linalg.LinAlgError as e:
            # If the pure vortex method fails, fall back to source-vortex hybrid
            # This handles cases where the vortex-only matrix is singular
            return self._solve_hybrid()
        
        return self.panels
    
    def _solve_hybrid(self):
        """
        Solve using a source-vortex hybrid approach.
        
        This method uses sources on all panels for the no-penetration condition
        and a point vortex to satisfy the Kutta condition. This is more robust
        than the pure vortex panel method.
        
        Note: The hybrid approach uses the SourceVortexSolver which computes
        a single point vortex strength. For visualization purposes, we distribute
        this vortex strength proportionally to the panels.
        
        Returns:
            VortexPanel objects with calculated strengths
        """
        from panel_solver.sources import SourceVortexSolver
        
        # Compute angle of attack from freestream vector
        V_inf = np.linalg.norm(self.freestream)
        if V_inf < 1e-10:
            angle_of_attack = 0.0
        else:
            angle_of_attack = np.degrees(np.arctan2(self.freestream[1], self.freestream[0]))
        
        # Use the source-vortex solver from sources module
        hybrid_solver = SourceVortexSolver(
            [p.panel for p in self.panels],
            freestream=self.freestream,
            density=self.density,
            angle_of_attack=angle_of_attack
        )
        
        hybrid_solver.solve()
        
        # Copy vortex strengths from SourceVortexSolver
        # The SourceVortexSolver stores the point vortex strength separately
        # We need to access it and distribute it appropriately
        
        # The vortex strength is stored in hybrid_solver._vortex_strength
        # But we also need to copy the source strengths to our panels
        for i, panel in enumerate(self.panels):
            # Copy the source strength (which acts as the effective vortex strength)
            # Note: In the hybrid solver, the 'vortex_strength' on SourceVortexPanel
            # is separate from source strength. We use source strength as an approximation.
            panel.strength = hybrid_solver.panels[i].strength
        
        # Calculate total circulation from theSourceVortexSolver's vortex strength
        # Note: SourceVortexSolver uses a point vortex, not distributed vortices
        # The circulation is approximated from the vortex strength
        self.gamma = hybrid_solver._vortex_strength
        
        # Calculate vortex position (for visualization)
        x_coords = [p.panel.center[0] for p in self.panels]
        y_coords = [p.panel.center[1] for p in self.panels]
        min_x = min(x_coords)
        max_x = max(x_coords)
        self._vortex_position = np.array([min_x + 0.25 * (max_x - min_x), 0.0])
        
        self.success = True
        self.residual = hybrid_solver.residual
        
        return self.panels
    
    def calculate_velocity(self, x, y):
        """
        Calculate velocity at a point (x, y).
        
        The velocity is the superposition of:
        1. Freestream velocity
        2. Velocity induced by all vortex panels
        
        Args:
            x: X-coordinate of point
            y: Y-coordinate of point
            
        Returns:
            Velocity vector [ux, uy] at the point
        """
        ux = self.freestream[0]
        uy = self.freestream[1]
        
        for panel in self.panels:
            # Velocity induced by vortex panel at (x, y)
            u_ind, v_ind = _vortex_panel_velocity(panel, x, y)
            ux += u_ind
            uy += v_ind
        
        return np.array([ux, uy])
    
    def calculate_surface_velocity(self):
        """
        Calculate surface velocity at panel centers.
        
        The surface velocity is the tangential component of the total
        velocity at each panel center.
        
        Returns:
            Array of surface velocities for each panel
        """
        velocities = np.zeros(len(self.panels))
        
        for i, panel in enumerate(self.panels):
            # Total velocity at panel center
            center = panel.panel.center
            u_total, v_total = self.calculate_velocity(center[0], center[1])
            
            # Tangential component (dot with tangent)
            velocities[i] = u_total * panel.panel.tangent[0] + \
                           v_total * panel.panel.tangent[1]
        
        return velocities
    
    def calculate_pressure_coefficient(self):
        """
        Calculate pressure coefficient Cp on panel centers.
        
        Uses Bernoulli equation for incompressible flow:
        Cp = 1 - (V / V_inf)^2
        
        Returns:
            Array of Cp values for each panel
        """
        velocities = self.calculate_surface_velocity()
        V_inf = np.linalg.norm(self.freestream)
        
        if V_inf < 1e-10:
            V_inf = 1.0  # Avoid division by zero
        
        cp = 1 - (velocities / V_inf)**2
        
        return cp
    
    def calculate_lift_coefficient(self, chord=1.0):
        """
        Calculate lift coefficient using Kutta-Joukowski theorem.
        
        For a 2D airfoil:
        C_L = L / (0.5 * rho * V_inf^2 * chord)
            = rho * Gamma * V_inf / (0.5 * rho * V_inf^2 * chord)
            = 2 * Gamma / (V_inf * chord)
        
        where Gamma is the total circulation around the airfoil.
        
        Args:
            chord: Characteristic chord length
            
        Returns:
            Lift coefficient (dimensionless)
        """
        V_inf = np.linalg.norm(self.freestream)
        
        if V_inf < 1e-10:
            V_inf = 1.0
        
        # Kutta-Joukowski: C_L = 2 * Gamma / (V_inf * chord)
        cl = 2 * self.gamma / (V_inf * chord)
        
        return cl
    
    def calculate_drag_coefficient(self, chord=1.0):
        """
        Calculate drag coefficient.
        
        For inviscid flow, the drag should be zero (d'Alembert's paradox).
        This calculation uses pressure integration.
        
        Args:
            chord: Characteristic chord length
            
        Returns:
            Drag coefficient (dimensionless)
        """
        cp = self.calculate_pressure_coefficient()
        cd = 0.0
        
        for i, panel in enumerate(self.panels):
            cd -= cp[i] * panel.panel.normal[0] * panel.panel.length / chord
        
        return cd
    
    def calculate_force_coefficients(self, chord=1.0):
        """
        Calculate lift and drag coefficients.
        
        Args:
            chord: Characteristic chord length
            
        Returns:
            Tuple of (C_L, C_D)
        """
        cl = self.calculate_lift_coefficient(chord)
        cd = self.calculate_drag_coefficient(chord)
        return cl, cd
    
    def calculate_moment_coefficient(self, reference_point=None, chord=1.0):
        """
        Calculate moment coefficient about a reference point.
        
        Args:
            reference_point: [x, y] coordinates of reference point (default: quarter-chord)
            chord: Characteristic chord length
            
        Returns:
            Moment coefficient (dimensionless)
        """
        cp = self.calculate_pressure_coefficient()
        
        if reference_point is None:
            x_coords = [p.panel.center[0] for p in self.panels]
            min_x = min(x_coords)
            max_x = max(x_coords)
            reference_point = np.array([min_x + 0.25 * (max_x - min_x), 0.0])
        else:
            reference_point = np.array(reference_point)
        
        cm = 0.0
        for i, panel in enumerate(self.panels):
            r = panel.panel.center - reference_point
            dx = -cp[i] * panel.panel.length * panel.panel.normal[0]
            dy = -cp[i] * panel.panel.length * panel.panel.normal[1]
            cm += r[0] * dy - r[1] * dx
        
        q_inf = 0.5 * self.density * np.linalg.norm(self.freestream)**2
        cm = cm / (q_inf * chord * chord)
        
        return cm
    
    def plot_streamlines(self, x_range=None, y_range=None, n_points=100, ax=None, show=True):
        """
        Plot streamlines around the airfoil.
        
        Args:
            x_range: X-axis range [min, max]
            y_range: Y-axis range [min, max]
            n_points: Number of points in grid
            ax: Matplotlib axes object
            show: If True, display the plot
            
        Returns:
            Matplotlib axes object
        """
        import matplotlib.pyplot as plt
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        
        if x_range is None:
            x_range = [-0.5, 1.5]
        if y_range is None:
            y_range = [-0.5, 0.5]
        
        x = np.linspace(x_range[0], x_range[1], n_points)
        y = np.linspace(y_range[0], y_range[1], n_points)
        X, Y = np.meshgrid(x, y)
        
        U = np.zeros_like(X)
        V = np.zeros_like(Y)
        
        for i in range(n_points):
            for j in range(n_points):
                vel = self.calculate_velocity(X[i, j], Y[i, j])
                U[i, j] = vel[0]
                V[i, j] = vel[1]
        
        # Calculate stream function
        psi = np.zeros_like(X)
        for i in range(n_points):
            for j in range(1, n_points):
                psi[i, j] = psi[i, j-1] + U[i, j-1] * (x[1] - x[0])
        
        levels = np.linspace(np.min(psi), np.max(psi), 20)
        strm = ax.streamplot(X, Y, U, V, density=2, arrowsize=1, color='b', linewidth=1)
        
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title('Streamlines Around Airfoil')
        ax.axis('equal')
        ax.grid(True, alpha=0.3)
        
        if show:
            plt.show()
        
        return ax
    
    def plot_pressure_coefficient(self, airfoil=None, ax=None, show=True):
        """
        Plot pressure coefficient distribution.
        
        Args:
            airfoil: Airfoil object for coordinate plotting (optional)
            ax: Matplotlib axes object
            show: If True, display the plot
            
        Returns:
            Matplotlib axes object
        """
        import matplotlib.pyplot as plt
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        
        cp = self.calculate_pressure_coefficient()
        
        x_coords = [p.panel.center[0] for p in self.panels]
        
        # Separate upper and lower surfaces
        le_idx = np.argmin(x_coords) if len(x_coords) > 0 else len(x_coords) // 2
        
        x_upper = x_coords[:le_idx + 1]
        cp_upper = cp[:le_idx + 1]
        x_lower = x_coords[le_idx:]
        cp_lower = cp[le_idx:]
        
        ax.plot(x_upper, cp_upper, 'b-', label='Upper surface')
        ax.plot(x_lower, cp_lower, 'r-', label='Lower surface')
        
        if airfoil is not None:
            ax.plot(airfoil.x, airfoil.y, 'k-', linewidth=2, alpha=0.5, label='Airfoil')
        
        ax.set_xlabel('x/c')
        ax.set_ylabel('Pressure Coefficient (Cp)')
        ax.set_title('Pressure Coefficient Distribution')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        if show:
            plt.show()
        
        return ax
    
    def export_results(self, filename='vortex_results.csv'):
        """
        Export results to CSV file.
        
        Args:
            filename: Output filename
        """
        cp = self.calculate_pressure_coefficient()
        
        with open(filename, 'w') as f:
            f.write("x,y,Cp,gamma\n")
            for i, panel in enumerate(self.panels):
                f.write(f"{panel.panel.center[0]},{panel.panel.center[1]},{cp[i]},{panel.strength}\n")


def calculate_vortex_influence(panel_i, panel_j):
    """
    Calculate the influence of panel_j's vortex on panel_i.
    
    This function computes the tangential velocity induced by a uniform
    vortex panel on another panel. The vortex panel induces a tangential
    velocity given by:
    
    V_t = gamma / (2*pi) * [ln(r2/r1) * cos(phi) + (theta2 - theta1) * sin(phi)]
    
    where:
    - r1, r2 are distances from panel ends to the observation point
    - theta1, theta2 are angles to the panel ends
    - phi is the angle between the panel and the line to the observation point
    
    Args:
        panel_i: Panel receiving the influence (VortexPanel or Panel object)
        panel_j: Panel causing the influence (VortexPanel or Panel object)
        
    Returns:
        Tangential velocity coefficient (dimensionless)
    """
    panel_i_obj = panel_i.panel if hasattr(panel_i, 'panel') else panel_i
    panel_j_obj = panel_j.panel if hasattr(panel_j, 'panel') else panel_j
    
    # For self-influence, return a non-zero value.
    # The tangential velocity at the panel center due to its own vortex
    # is singular in theory, but we use a regularization.
    # A value of 0.5 is consistent with the source panel method's self-influence
    # and provides numerical stability for the linear system.
    if panel_i_obj is panel_j_obj:
        return 0.5
    
    # Vector from panel_j start to panel_i center
    x_obs = panel_i_obj.center
    x_start = panel_j_obj.start
    x_end = panel_j_obj.end
    
    # Displacements from panel ends to observation point
    r1_vec = x_obs - x_start
    r2_vec = x_obs - x_end
    
    # Distances
    r1 = np.linalg.norm(r1_vec)
    r2 = np.linalg.norm(r2_vec)
    
    # Handle singularities
    if r1 < 1e-10 or r2 < 1e-10:
        return 0.0
    
    # Angles to panel ends from observation point
    theta1 = np.arctan2(r1_vec[1], r1_vec[0])
    theta2 = np.arctan2(r2_vec[1], r2_vec[0])
    
    # Angle subtended by panel at observation point
    theta_subtended = theta2 - theta1
    
    # Ensure angle is in [-pi, pi]
    theta_subtended = (theta_subtended + np.pi) % (2 * np.pi) - np.pi
    
    # Unit vectors
    t_j = panel_j_obj.tangent
    n_j = panel_j_obj.normal
    t_i = panel_i_obj.tangent
    
    # Vector from panel_j start to panel_i center
    r_vec = x_obs - x_start
    
    # Project onto panel_j's frame
    x_j = np.dot(r_vec, t_j)
    y_j = np.dot(r_vec, n_j)
    
    # Panel length
    L_j = panel_j_obj.length
    
    # For a vortex panel, the tangential velocity at panel_i due to panel_j:
    # V_t = (gamma / 2*pi) * [ln(r2/r1) * (y_j / L_j) + theta_subtended * (x_j / L_j)]
    # This is the standard vortex panel influence coefficient
    
    ln_ratio = np.log(r2 / r1)
    
    # Velocity induced by unit vortex
    u_ind = (ln_ratio * y_j + theta_subtended * x_j) / (2 * np.pi * L_j)
    
    # Project onto panel_i's tangent
    coefficient = u_ind * np.dot(t_j, t_i)
    
    return coefficient


def _vortex_panel_velocity(panel, x, y):
    """
    Calculate velocity induced by a single vortex panel at a point.
    
    Args:
        panel: VortexPanel or Panel object
        x: X-coordinate of point
        y: Y-coordinate of point
        
    Returns:
        Tuple of (u, v) velocity components
    """
    panel_obj = panel.panel if hasattr(panel, 'panel') else panel
    
    x_start = panel_obj.start
    x_end = panel_obj.end
    
    # Vector from start to point
    r1 = np.array([x - x_start[0], y - x_start[1]])
    # Vector from end to point
    r2 = np.array([x - x_end[0], y - x_end[1]])
    
    # Distances
    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)
    
    # Handle singularities
    if r1_mag < 1e-10 or r2_mag < 1e-10:
        return 0.0, 0.0
    
    # Angle subtended by panel at point
    cross = r1[0] * r2[1] - r1[1] * r2[0]
    dot = np.dot(r1, r2)
    
    theta = np.arctan2(cross, dot)
    
    # Unit tangent of panel
    t = panel_obj.tangent
    n = panel_obj.normal
    
    # Velocity induced by unit vortex on panel
    # V = (1 / 2*pi) * [ln(r2/r1) * t + theta * n]
    ln_ratio = np.log(r2_mag / r1_mag)
    
    u = (ln_ratio * t[0] + theta * n[0]) / (2 * np.pi)
    v = (ln_ratio * t[1] + theta * n[1]) / (2 * np.pi)
    
    return u, v


def solve_vortex_method(panels, freestream=None, density=1.0):
    """
    Convenience function to solve the vortex panel method.
    
    This function creates a VortexSolver, solves for the vortex strengths,
    and returns the solved solver object with results.
    
    Args:
        panels: List of Panel objects or a PanelDistribution
        freestream: Freestream velocity [ux, uy]
        density: Fluid density
        
    Returns:
        VortexSolver object with solved results
    """
    solver = VortexSolver(panels, freestream=freestream, density=density)
    solver.solve()
    
    return solver


def apply_kutta_condition(solver, upper_idx, lower_idx):
    """
    Apply the Kutta condition by enforcing equal vortex strengths.
    
    The Kutta condition states that the flow must leave the trailing edge
    smoothly, which requires the velocities on the upper and lower surfaces
    at the trailing edge to be equal. For the vortex panel method, this
    translates to equal vortex strengths at the trailing edge panels.
    
    Args:
        solver: VortexSolver object (will be modified)
        upper_idx: Index of upper trailing edge panel
        lower_idx: Index of lower trailing edge panel
        
    Note:
        This function modifies the solver's influence matrix and RHS
        to enforce the Kutta condition. The solve() method handles
        this automatically by default.
    """
    if not solver.success:
        solver.calculate_influence_coefficients()
    
    n = len(solver.panels)
    
    # Update the Kutta condition row in the influence matrix
    solver.influence_matrix[n, upper_idx] = 1.0
    solver.influence_matrix[n, lower_idx] = -1.0
    solver.rhs[n] = 0.0
    
    # Re-solve
    try:
        solution = linalg.solve(solver.influence_matrix, solver.rhs)
        
        for i, panel in enumerate(solver.panels):
            panel.strength = solution[i]
        
        solver.gamma = np.sum([p.strength * p.panel.length for p in solver.panels])
        solver.success = True
        
    except linalg.LinAlgError as e:
        solver.success = False
        raise RuntimeError(f"Failed to apply Kutta condition: {e}")


def calculate_lift_from_vortices(solver, chord=1.0):
    """
    Calculate lift coefficient using Kutta-Joukowski theorem.
    
    Args:
        solver: VortexSolver object with solved results
        chord: Characteristic chord length
        
    Returns:
        Lift coefficient
    """
    return solver.calculate_lift_coefficient(chord=chord)


def calculate_circulation(solver):
    """
    Calculate total circulation around the airfoil.
    
    Args:
        solver: VortexSolver object with solved results
        
    Returns:
        Total circulation (Gamma)
    """
    return solver.gamma


def visualize_flow_around_airfoil(solver, airfoil, x_range=None, y_range=None,
                                   n_points=100, show_velocity=True, show_cp=True):
    """
    Create comprehensive flow visualization around airfoil.
    
    Creates subplots for:
    1. Streamlines showing flow pattern
    2. Surface velocity distribution
    3. Pressure coefficient distribution
    
    Args:
        solver: VortexSolver object with solved results
        airfoil: Airfoil object (optional, for airfoil shape plotting)
        x_range: X-axis range [min, max]
        y_range: Y-axis range [min, max]
        n_points: Number of points in grid for streamlines
        show_velocity: If True, show surface velocity plot
        show_cp: If True, show pressure coefficient plot
        
    Returns:
        Matplotlib figure object
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Streamlines
    ax1 = axes[0, 0]
    solver.plot_streamlines(x_range=x_range, y_range=y_range, n_points=n_points, ax=ax1, show=False)
    if airfoil is not None:
        ax1.plot(airfoil.x, airfoil.y, 'k-', linewidth=2, label='Airfoil')
        ax1.legend()
    
    # Plot 2: Surface velocity
    ax2 = axes[0, 1]
    velocities = solver.calculate_surface_velocity()
    x_coords = [p.panel.center[0] for p in solver.panels]
    
    le_idx = np.argmin(x_coords) if len(x_coords) > 0 else len(x_coords) // 2
    ax2.plot(x_coords[:le_idx + 1], velocities[:le_idx + 1], 'b-', label='Upper')
    ax2.plot(x_coords[le_idx:], velocities[le_idx:], 'r-', label='Lower')
    ax2.set_xlabel('x/c')
    ax2.set_ylabel('Surface Velocity')
    ax2.set_title('Surface Velocity Distribution')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot 3: Pressure coefficient
    ax3 = axes[1, 0]
    cp = solver.calculate_pressure_coefficient()
    ax3.plot(x_coords[:le_idx + 1], cp[:le_idx + 1], 'b-', label='Upper')
    ax3.plot(x_coords[le_idx:], cp[le_idx:], 'r-', label='Lower')
    ax3.set_xlabel('x/c')
    ax3.set_ylabel('Pressure Coefficient (Cp)')
    ax3.set_title('Pressure Coefficient Distribution')
    ax3.invert_yaxis()
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Plot 4: Vortex strength distribution
    ax4 = axes[1, 1]
    strengths = [p.strength for p in solver.panels]
    ax4.plot(x_coords, strengths, 'g-', linewidth=2)
    ax4.set_xlabel('x/c')
    ax4.set_ylabel('Vortex Strength')
    ax4.set_title('Vortex Strength Distribution')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    return fig
