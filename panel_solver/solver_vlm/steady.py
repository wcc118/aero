"""
Steady VLM Solver module.

This module implements the steady-state Vortex Lattice Method solver,
which calculates aerodynamic forces on lifting surfaces at a single
angle of attack with a free-stream-aligned wake.
"""

import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass

from .base import VLMBase, OperatingPoint
from .config import VLMSolverConfig
from .geometry import VLMPanel, HorseshoeVortex, WakePanel


class SteadyVLM(VLMBase):
    """
    Steady Vortex Lattice Method (VLM) solver.
    
    This solver implements the steady-state VLM formulation where:
    - Wake panels are free-stream aligned (not convected)
    - Vortex strengths are solved via linear system: [A][γ] = [b]
    - Single operating point per solve
    
    The solver uses the Kutta-Joukowski theorem to calculate forces:
        F = ρ * V × γ
        
    Where ρ is density, V is freestream velocity, and γ is vortex strength.
    
    Attributes:
        surfaces: List of wing surface definitions
        freestream: Freestream velocity vector [u, v, w]
        config: VLMSolverConfig with solver settings
        operating_point: Current operating point (AoA, sideslip, etc.)
        panels: List of all panel objects
        horseshoes: List of horseshoe vortex objects
        wake_panels: List of wake panels (for unsteady, not used here)
        solution: Dictionary containing solution results
    """
    
    def __init__(self, surfaces: List[dict], freestream: np.ndarray,
                 config: Optional[VLMSolverConfig] = None,
                 operating_point: Optional[OperatingPoint] = None):
        """
        Initialize the steady VLM solver.
        
        Args:
            surfaces: List of wing surface definitions. Each surface is a
                dictionary with keys like 'span', 'chord_root', 'chord_tip',
                'sweep', 'dihedral', 'twist'.
            freestream: Freestream velocity vector [u, v, w]
            config: VLMSolverConfig object (uses defaults if None)
            operating_point: OperatingPoint object for current conditions
        """
        super().__init__(surfaces, freestream, config, operating_point)
    
    def _get_effective_freestream(self) -> np.ndarray:
        """
        Calculate effective freestream including AoA/sideslip rotation.
        
        The freestream is rotated based on angle of attack and sideslip
        angle before calculating panel influences.
        
        Returns:
            Rotated freestream velocity vector
        """
        # Start with freestream velocity
        effective = self.freestream.copy()
        
        # Get AoA and sideslip in radians
        alpha = np.radians(self.operating_point.angle_of_attack)
        beta = np.radians(self.operating_point.sideslip_angle)
        
        # Rotation matrix for angle of attack (pitch up is positive)
        # Positive AoA means freestream comes from below (has downward component)
        if abs(alpha) > 1e-10:
            ca = np.cos(alpha)
            sa = np.sin(alpha)
            # Rotate around y-axis: V_x -> V_x*cos(a) - V_z*sin(a)
            #                           V_z -> V_x*sin(a) + V_z*cos(a)
            # For freestream along x: V = [V, 0, 0]
            # After rotation: V = [V*cos(a), 0, -V*sin(a)]
            u = effective[0] * ca - effective[2] * sa
            w = effective[0] * sa + effective[2] * ca
            effective = np.array([u, effective[1], w])
        
        # Rotation matrix for sideslip (yaw to the right is positive)
        if abs(beta) > 1e-10:
            cb = np.cos(beta)
            sb = np.sin(beta)
            # Rotate around x-axis
            v = effective[1] * cb + effective[2] * sb
            w = -effective[1] * sb + effective[2] * cb
            effective = np.array([effective[0], v, w])
        
        # Add rotational velocity if operating point specified
        omega = self.operating_point.rotational_rates
        if omega is not None and np.any(omega != 0):
            # Rotational velocity = omega × r
            total_rotational = np.zeros(3)
            for panel in self.panels:
                r = panel.center
                rotational_vel = np.cross(omega, r)
                total_rotational += rotational_vel
            
            if len(self.panels) > 0:
                avg_rotational = total_rotational / len(self.panels)
                effective += avg_rotational
        
        return effective
    
    def solve(self) -> np.ndarray:
        """
        Solve for panel vortex strengths.
        
        This method:
        1. Discretizes surfaces into horseshoe panels
        2. Builds the influence matrix [A] where A_ij is the velocity
           induced at panel j's control point from panel i's vortex
        3. Applies Kutta condition at trailing edge (sum of circulation = 0)
        4. Solves the linear system [A][γ] = [b] where b is freestream normal velocity
        
        Returns:
            Array of vortex strengths for each panel
        """
        # Discretize surfaces into panels
        self._discretize_surfaces()
        
        # Build the influence matrix
        self._build_influence_matrix()
        
        # Build the right-hand side vector (freestream normal velocities)
        self._build_rhs()
        
        # Solve for vortex strengths using Kutta condition
        self.vortex_strengths = self._solve_system()
        
        # Store solution
        self.solution = {
            'vortex_strengths': self.vortex_strengths.copy(),
            'converged': True,
            'n_iterations': 1,  # Direct solve, no iterations needed
        }
        
        return self.vortex_strengths.copy()
    
    def _build_influence_matrix(self):
        """
        Build the aerodynamic influence coefficient matrix with Kutta condition.
        
        For steady VLM:
        - A_ij = induced velocity at panel j from panel i's vortex
        - Last row enforces Kutta condition: sum of gamma = 0 at trailing edge
        """
        n_panels = len(self.panels)
        n_horseshoes = len(self.horseshoes)
        
        # For steady VLM, we add one constraint equation for Kutta condition
        # So the matrix is (n_panels + 1) x (n_horseshoes + 1)
        n_eq = n_panels + 1
        n_unknowns = n_horseshoes + 1
        
        # Initialize augmented matrix
        self.influence_matrix = np.zeros((n_eq, n_unknowns))
        
        # Calculate influence coefficients
        for i, panel in enumerate(self.panels):
            for j, horseshoe in enumerate(self.horseshoes):
                # Influence of horseshoe j on panel i
                influence = self._horseshoe_influence(panel, horseshoe)
                self.influence_matrix[i, j] = influence
        
        # Kutta condition: sum of vortex strengths at trailing edge = 0
        # This enforces the Kutta condition which states that the flow leaves
        # the trailing edge smoothly, requiring equal circulation on upper and
        # lower surfaces at the trailing edge (gamma_upper = gamma_lower).
        # For VLM with one circulation per horseshoe, this means sum of gammas = 0.
        for j, horseshoe in enumerate(self.horseshoes):
            # Check if this horseshoe's panel is at trailing edge
            panel_idx = j  # Assuming 1:1 correspondence
            if panel_idx < len(self.panels):
                if self.panels[panel_idx].is_trailing_edge:
                    self.influence_matrix[n_panels, j] = 1.0
        
        # Last column is for constraint slack (set to zero for homogeneous constraint)
        self.influence_matrix[:, -1] = 0.0
    
    def _solve_system(self) -> np.ndarray:
        """
        Solve the linear system [A][γ] = [b] with Kutta condition.
        
        Returns:
            Array of vortex strengths
        """
        n_panels = len(self.panels)
        n_horseshoes = len(self.horseshoes)
        
        # Augment the right-hand side with Kutta condition
        b = np.zeros(n_panels + 1)
        b[:n_panels] = self.right_hand_side
        b[n_panels] = 0.0  # Kutta condition: sum of gammas = 0
        
        # Solve the system using numpy's least squares solver
        # This handles potential rank-deficiency from the Kutta constraint
        try:
            gamma, residuals, rank, s = np.linalg.lstsq(
                self.influence_matrix, b, rcond=None
            )
        except np.linalg.LinAlgError as e:
            raise RuntimeError(f"Failed to solve linear system: {e}")
        
        # Extract vortex strengths (exclude constraint slack variable)
        vortex_strengths = gamma[:n_horseshoes]
        
        return vortex_strengths
    
    def calculate_induced_velocity(self, point: np.ndarray) -> np.ndarray:
        """
        Calculate velocity induced by all panels at a point.
        
        Uses the semi-infinite vortex formula to sum contributions
        from all horseshoe vortices in the system.
        
        Args:
            point: Observation point [x, y, z]
            
        Returns:
            Induced velocity vector [u, v, w]
        """
        if self.vortex_strengths is None:
            raise RuntimeError("Solver has not been run yet. Call solve() first.")
        
        induced = np.zeros(3)
        
        for i, horseshoe in enumerate(self.horseshoes):
            gamma = self.vortex_strengths[i]
            
            # Bound vortex contribution
            bound_influence = self._vortex_influence(
                horseshoe.start_point,
                horseshoe.end_point,
                point
            )
            
            # Trailing vortices contribution (semi-infinite)
            trailing_dir = horseshoe.trailing_direction
            trailing_start = horseshoe.end_point
            
            left_influence = self._semi_infinite_vortex_influence(
                trailing_start,
                trailing_dir,
                point
            )
            
            # For VLM, both trailing vortices start from the trailing edge
            # and extend downstream in the same direction
            right_influence = self._semi_infinite_vortex_influence(
                trailing_start,
                trailing_dir,
                point
            )
            
            # Total influence from this horseshoe
            total_influence = bound_influence + left_influence + right_influence
            
            # Scale by vortex strength and 4*pi factor
            induced += (gamma / (4 * np.pi)) * total_influence
        
        return induced
    
    def calculate_forces(self) -> Dict[str, np.ndarray]:
        """
        Calculate aerodynamic forces on each panel.
        
        Uses the Kutta-Joukowski theorem:
            dF = ρ * γ * (V_inf × bound_direction)
            
        where ρ is density, γ is vortex strength, V_inf is freestream
        velocity, and bound_direction is the direction of the bound vortex.
        
        Returns:
            Dictionary containing:
                - 'panel_forces': Force on each panel [N]
                - 'total_force': Total force on all surfaces
                - 'panel_lift': Lift component on each panel
                - 'panel_drag': Drag component on each panel
                - 'total_lift': Total lift coefficient
                - 'total_drag': Total drag coefficient
        """
        if self.vortex_strengths is None:
            raise RuntimeError("Solver has not been run yet. Call solve() first.")
        
        n_panels = len(self.panels)
        forces = np.zeros((n_panels, 3))
        lift = np.zeros(n_panels)
        drag = np.zeros(n_panels)
        
        rho = self.config.density
        V_inf = np.linalg.norm(self.freestream)
        
        for i, panel in enumerate(self.panels):
            gamma = self.vortex_strengths[i]
            
            # Bound vortex direction (from start to end)
            bound_dir = panel.end - panel.start
            bound_dir_norm = np.linalg.norm(bound_dir)
            
            if bound_dir_norm < 1e-10:
                continue
                
            bound_dir = bound_dir / bound_dir_norm
            
            # Force direction from Kutta-Joukowski: F = ρ * γ * (V × bound_dir)
            force_dir = np.cross(self.freestream, bound_dir)
            force_dir_norm = np.linalg.norm(force_dir)
            
            if force_dir_norm < 1e-10:
                continue
                
            force_dir = force_dir / force_dir_norm
            
            # Magnitude from Kutta-Joukowski: |F| = ρ * γ * V * L
            force_magnitude = rho * gamma * V_inf * panel.length
            
            # Apply force
            forces[i] = force_magnitude * force_dir
            
            # Decompose into lift and drag
            # Lift is perpendicular to freestream (normal to surface)
            # Drag is parallel to freestream
            effective = self._get_effective_freestream()
            effective_norm = np.linalg.norm(effective)
            freestream_dir = effective / effective_norm if effective_norm > 1e-10 else np.array([1.0, 0.0, 0.0])
            
            lift[i] = np.dot(forces[i], panel.normal)
            drag[i] = -np.dot(forces[i], freestream_dir)
        
        return {
            'panel_forces': forces,
            'total_force': np.sum(forces, axis=0),
            'panel_lift': lift,
            'panel_drag': drag,
            'total_lift': np.sum(lift),
            'total_drag': np.sum(drag),
        }
    
    def calculate_surface_pressure(self) -> np.ndarray:
        """
        Calculate pressure coefficients on surfaces.
        
        Uses Bernoulli's equation:
            Cp = 1 - (V_surface / V_inf)^2
            
        Where V_surface is the surface velocity induced by vortices.
        
        Returns:
            Array of pressure coefficients for each panel
        """
        if self.vortex_strengths is None:
            raise RuntimeError("Solver has not been run yet. Call solve() first.")
        
        n_panels = len(self.panels)
        Cp = np.zeros(n_panels)
        
        V_inf = np.linalg.norm(self.freestream)
        
        for i, panel in enumerate(self.panels):
            # Surface velocity from vortex strengths
            # V_surface ≈ gamma / panel_length (simplified estimate)
            V_surface = self.vortex_strengths[i] / panel.length if panel.length > 1e-10 else 0.0
            
            # Pressure coefficient
            if V_inf > 1e-10:
                Cp[i] = 1.0 - (V_surface / V_inf)**2
            else:
                Cp[i] = 1.0
        
        return Cp
    
    def calculate_induced_velocity_at_panels(self) -> np.ndarray:
        """
        Calculate induced velocity at each panel's control point.
        
        Returns:
            Array of induced velocities [n_panels, 3]
        """
        if self.vortex_strengths is None:
            raise RuntimeError("Solver has not been run yet. Call solve() first.")
        
        n_panels = len(self.panels)
        induced = np.zeros((n_panels, 3))
        
        for i, panel in enumerate(self.panels):
            induced[i] = self.calculate_induced_velocity(panel.center)
        
        return induced


# Convenience function for creating steady VLM solver
def create_steady_vlm(surfaces: List[dict], freestream: np.ndarray,
                      config: Optional[VLMSolverConfig] = None,
                      operating_point: Optional[OperatingPoint] = None) -> SteadyVLM:
    """
    Create a steady VLM solver instance.
    
    Args:
        surfaces: List of wing surface definitions
        freestream: Freestream velocity vector [u, v, w]
        config: VLMSolverConfig object (uses defaults if None)
        operating_point: OperatingPoint object for current conditions
        
    Returns:
        SteadyVLM solver instance
    """
    return SteadyVLM(surfaces, freestream, config, operating_point)
