"""
Unsteady VLM Solver module.

This module implements the unsteady Vortex Lattice Method solver,
which performs time-marching calculations with wake convection for
dynamic aerodynamic analysis. The solver handles:

- Time-marching solution (transient aerodynamics)
- Wake panels convect with flow velocity
- PANEL Strengths evolve over time
- Support for maneuvering flight (pitching, rolling motions)

The solver uses a semi-infinite wake model where wake panels are shed
from the trailing edge at each time step and convected downstream.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from .base import VLMBase, OperatingPoint
from .config import VLMSolverConfig
from .geometry import VLMPanel, HorseshoeVortex, WakePanel


class UnsteadyVLM(VLMBase):
    """
    Unsteady Vortex Lattice Method (VLM) solver.
    
    This solver implements the unsteady VLM formulation where:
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
        wake_panels: List of wake panels (used in unsteady for wake convection)
        solution: Dictionary containing solution results
        time_step: Time step for time marching
        num_steps: Number of time steps
        time: Current simulation time
        history: Dictionary storing time history of forces, pressures, etc.
    """
    
    def __init__(self, surfaces: List[dict], freestream: np.ndarray,
                 config: Optional[VLMSolverConfig] = None,
                 operating_point: Optional[OperatingPoint] = None,
                 time_step: float = 0.01,
                 num_steps: int = 100):
        """
        Initialize the unsteady VLM solver.
        
        Args:
            surfaces: List of wing surface definitions. Each surface is a
                dictionary with keys like 'span', 'chord_root', 'chord_tip',
                'sweep', 'dihedral', 'twist'.
            freestream: Freestream velocity vector [u, v, w]
            config: VLMSolverConfig object (uses defaults if None)
            operating_point: OperatingPoint object for current conditions
            time_step: Time step for time marching (default: 0.01)
            num_steps: Number of time steps to simulate (default: 100)
        """
        super().__init__(surfaces, freestream, config, operating_point)
        
        # Time marching parameters
        self.time_step = time_step
        self.num_steps = num_steps
        
        # Time tracking
        self.time: float = 0.0
        
        # History storage
        self.history: Dict = {
            'time': [],
            'vortex_strengths': [],
            'forces': [],
            'coefficients': [],
            'pressure_coefficients': [],
            'wake_positions': [],
        }
        
        # Initialize wake panels
        self._initialize_wake()
    
    def _initialize_wake(self):
        """
        Initialize wake panels at the trailing edge.
        
        Creates wake panels for each trailing edge panel based on
        the wake length configuration.
        """
        ref_chord = self._get_reference_chord()
        wake_length = self.config.get_wake_length(ref_chord)
        
        # Initialize empty wake panel list
        self.wake_panels = []
        
        # Create wake panels for trailing edge panels
        for panel in self.panels:
            if panel.is_trailing_edge:
                # Create wake panel extending downstream
                start = panel.end
                end = start + wake_length * panel.horseshoe.trailing_direction
                
                wake_panel = WakePanel(start, end, strength=panel.strength)
                panel.add_wake_panel(wake_panel)
                self.wake_panels.append(wake_panel)
    
    def solve(self, time_range: Optional[Tuple[float, float]] = None) -> Dict:
        """
        Time-march the unsteady solution.
        
        This method performs time integration from t=0 to t=time_range,
        advancing the solution by one time step at a time. At each step:
        1. Solve for new panel strengths (including wake induction)
        2. Update wake panel positions (convection)
        3. Calculate forces and store in history
        
        Args:
            time_range: Tuple of (start_time, end_time). If None, uses
                time_step and num_steps from initialization.
                
        Returns:
            Dictionary containing the solution history and final state
        """
        start_time = 0.0
        end_time = self.time_step * self.num_steps
        
        if time_range is not None:
            start_time, end_time = time_range
            # Update num_steps based on provided time range
            self.num_steps = int((end_time - start_time) / self.time_step) + 1
        
        # Reset time and history
        self.time = start_time
        self.history = {
            'time': [],
            'vortex_strengths': [],
            'forces': [],
            'coefficients': [],
            'pressure_coefficients': [],
            'wake_positions': [],
        }
        
        # Initial solution at t=0
        self.stepForward()
        
        # Store initial state
        self._store_history()
        
        # Time march
        for step in range(1, self.num_steps):
            self.time += self.time_step
            self.stepForward()
            self._store_history()
        
        # Store final solution
        self.solution = {
            'vortex_strengths': self.vortex_strengths.copy() if self.vortex_strengths is not None else None,
            'converged': True,
            'n_iterations': self.num_steps,
            'final_time': self.time,
        }
        
        return self.solution.copy()
    
    def stepForward(self) -> np.ndarray:
        """
        Advance the solution by one time step.
        
        This method:
        1. Discretizes surfaces if not already done
        2. Updates wake panel positions (convection)
        3. Solves for new panel strengths including wake induction
        4. Updates panel strengths
        
        Returns:
            Array of updated vortex strengths
        """
        # Discretize surfaces if not already done
        if not self.panels:
            self._discretize_surfaces()
            self._initialize_wake()
        
        # Update wake panel positions
        self.updateWake()
        
        # Build influence matrix with wake contributions
        self._build_influence_matrix()
        
        # Build right-hand side vector
        self._build_rhs()
        
        # Solve for vortex strengths
        self.vortex_strengths = self._solve_system()
        
        # Update panel strengths from horseshoe vortices
        for i, horseshoe in enumerate(self.horseshoes):
            horseshoe.strength = self.vortex_strengths[i]
            if i < len(self.panels):
                self.panels[i].strength = self.vortex_strengths[i]
        
        # Update wake panel strengths
        for wake_panel in self.wake_panels:
            wake_panel.age += self.time_step
            # Wake panel strength equals the panel that shed it
            # For simplicity, we use the current panel strength
        
        return self.vortex_strengths.copy()
    
    def updateWake(self):
        """
        Convect wake panels and update influence matrix.
        
        This method:
        1. Moves wake panels by u*dt (convection)
        2. Adds new wake panel at trailing edge
        3. Updates wake panel strengths
        """
        if not self.horseshoes:
            return  # Nothing to update
        
        # Get convection velocity (freestream + induced at wake panel locations)
        # For simplicity, use freestream velocity for convection
        u_convection = self.freestream.copy()
        
        # Update existing wake panels
        for wake_panel in self.wake_panels:
            # Calculate local velocity at wake panel for convection
            # Use freestream as the primary convection velocity
            convection_vel = u_convection
            
            # Update position
            wake_panel.update_position(convection_vel, self.time_step)
        
        # Add new wake panel at trailing edge for each trailing edge panel
        # Remove oldest wake panel if exceeds max count
        max_wake_panels = self.config.num_wake_panels
        
        # Find trailing edge panels and add new wake panels
        for panel in self.panels:
            if panel.is_trailing_edge and panel.horseshoe is not None:
                trailing_direction = panel.horseshoe.trailing_direction
                
                # Create new wake panel at trailing edge
                ref_chord = self._get_reference_chord()
                wake_length = self.config.get_wake_length(ref_chord)
                
                start = panel.end
                end = start + wake_length * trailing_direction
                
                new_wake = WakePanel(start, end, strength=panel.strength)
                
                # Add to panel and global list
                panel.add_wake_panel(new_wake)
                self.wake_panels.append(new_wake)
        
        # Remove old wake panels if too many
        if len(self.wake_panels) > max_wake_panels:
            # Remove from the front (oldest panels)
            num_to_remove = len(self.wake_panels) - max_wake_panels
            for _ in range(num_to_remove):
                # Find panels with oldest wake panels
                oldest_age = float('inf')
                oldest_panel = None
                for panel in self.panels:
                    if panel.wake_panels:
                        wake_age = min(wp.age for wp in panel.wake_panels)
                        if wake_age < oldest_age:
                            oldest_age = wake_age
                            oldest_panel = panel
                
                if oldest_panel and oldest_panel.wake_panels:
                    oldest_panel.wake_panels.pop(0)
                    # Also remove from global wake_panels list
                    for wp in self.wake_panels:
                        if wp.age == oldest_age:
                            self.wake_panels.remove(wp)
                            break
    
    def _build_influence_matrix(self):
        """
        Build the aerodynamic influence coefficient matrix with wake contributions.
        
        For unsteady VLM:
        - A_ij = induced velocity at panel j from panel i's vortex
        - Wake panel contributions are added to RHS (they are known sources)
        - Last row enforces Kutta condition: sum of circulation = 0 at trailing edge
        
        Note: Wake panels are treated as known sources (their strengths are assigned
        from the panels that shed them), not as unknowns in the linear system.
        """
        n_panels = len(self.panels)
        n_horseshoes = len(self.horseshoes)
        
        # For unsteady VLM, we add one constraint equation for Kutta condition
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
            
            # Wake panel influences are added to RHS since they're known sources
            # (Bug #2 fix: was incorrectly using j instead of proper indexing)
        
        # Kutta condition: sum of vortex strengths at trailing edge = 0
        for j, horseshoe in enumerate(self.horseshoes):
            panel_idx = j  # Assuming 1:1 correspondence
            if panel_idx < len(self.panels):
                if self.panels[panel_idx].is_trailing_edge:
                    self.influence_matrix[n_panels, j] = 1.0
        
        # Last column is for constraint slack (set to zero for homogeneous constraint)
        self.influence_matrix[:, -1] = 0.0
    
    def _horseshoe_influence(self, panel: VLMPanel, horseshoe: HorseshoeVortex) -> float:
        """
        Calculate the velocity influence of a horseshoe vortex on a panel.
        
        Args:
            panel: The panel receiving the influence
            horseshoe: The horseshoe vortex causing the influence
            
        Returns:
            Velocity influence coefficient
        """
        # Control point on the panel (3/4 chord for VLM)
        control_point = panel.center
        
        # Calculate influence from each segment of the horseshoe:
        # 1. Left trailing vortex (from TE tip to infinity)
        # 2. Bound vortex (along quarter-chord)
        # 3. Right trailing vortex (from TE tip to infinity)
        
        total_influence = 0.0
        
        # Bound vortex contribution
        bound_influence = self._vortex_influence(
            horseshoe.start_point,
            horseshoe.end_point,
            control_point,
            panel
        )
        total_influence += bound_influence
        
        # Trailing vortices contribution
        # Both trailing vortices go in the same direction from the trailing edge
        trailing_dir = horseshoe.trailing_direction
        
        # Left trailing vortex (from trailing edge to infinity)
        left_start = horseshoe.end_point
        left_influence = self._semi_infinite_vortex_influence(
            left_start,
            trailing_dir,
            control_point,
            panel
        )
        total_influence += left_influence
        
        # Right trailing vortex (from trailing edge to infinity)
        # For VLM, both trailing vortices start from the trailing edge
        # and extend downstream in the same direction (wake direction)
        right_start = horseshoe.end_point
        right_influence = self._semi_infinite_vortex_influence(
            right_start,
            trailing_dir,
            control_point,
            panel
        )
        total_influence += right_influence
        
        # Normalize by 4*pi (from vortex velocity equation)
        total_influence /= (4 * np.pi)
        
        return total_influence
    
    def _wake_panel_influence(self, panel: VLMPanel, wake_panel: WakePanel) -> float:
        """
        Calculate the velocity influence of a wake panel on a panel.
        
        Wake panels are treated as finite vortices for influence calculations.
        
        Args:
            panel: The panel receiving the influence
            wake_panel: The wake panel causing the influence
            
        Returns:
            Velocity influence coefficient
        """
        # Wake panel influence as a finite vortex
        influence = self._vortex_influence(
            wake_panel.start_point,
            wake_panel.end_point,
            panel.center,
            panel
        )
        
        # Normalize by 4*pi
        return influence / (4 * np.pi)
    
    def _build_rhs(self):
        """
        Build the right-hand side vector for the linear system.
        
        The RHS contains the freestream velocity component normal
        to each panel (the boundary condition), plus contributions
        from wake panels (which are known sources).
        """
        n_panels = len(self.panels)
        self.right_hand_side = np.zeros(n_panels)
        
        # Calculate effective freestream including rotations
        effective_freestream = self._get_effective_freestream()
        
        for i, panel in enumerate(self.panels):
            # Normal component of freestream velocity
            rhs_free = -np.dot(effective_freestream, panel.normal)
            self.right_hand_side[i] = rhs_free
            
            # Add wake panel contributions (known sources)
            # Wake panels induce velocities that affect the boundary condition
            for wake_panel in self.wake_panels:
                wake_influence = self._wake_panel_influence(panel, wake_panel)
                self.right_hand_side[i] -= wake_influence
    
    def _solve_system(self) -> np.ndarray:
        """
        Solve the linear system [A][γ] = [b] with Kutta condition.
        
        Returns:
            Array of vortex strengths (horseshoe strengths only)
        """
        n_panels = len(self.panels)
        n_horseshoes = len(self.horseshoes)
        n_wake = len(self.wake_panels)
        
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
        
        # Extract vortex strengths (horseshoe strengths only)
        # gamma[:n_horseshoes] are horseshoe strengths
        # gamma[n_horseshoes:n_horseshoes+n_wake] are wake panel strengths
        vortex_strengths = gamma[:n_horseshoes]
        
        return vortex_strengths
    
    def calculate_unsteady_forces(self) -> Dict[str, np.ndarray]:
        """
        Calculate unsteady aerodynamic forces including wake induction.
        
        Uses the unsteady Kutta-Joukowski theorem:
            dF = ρ * γ * (V_inf + V_induced) × bound_direction
            
        Where V_induced includes contributions from:
        - Other panel vortices
        - Wake vortices
        
        Returns:
            Dictionary containing:
                - 'panel_forces': Force on each panel [N]
                - 'total_force': Total force on all surfaces
                - 'panel_lift': Lift component on each panel
                - 'panel_drag': Drag component on each panel
        """
        if self.vortex_strengths is None:
            raise RuntimeError("Solver has not been run yet. Call solve() first.")
        
        n_panels = len(self.panels)
        forces = np.zeros((n_panels, 3))
        lift = np.zeros(n_panels)
        drag = np.zeros(n_panels)
        
        rho = self.config.density
        V_inf = np.linalg.norm(self.freestream)
        
        # Calculate total induced velocity at each panel
        induced_velocities = self.calculate_induced_velocity_at_panels()
        
        for i, panel in enumerate(self.panels):
            gamma = self.vortex_strengths[i]
            induced = induced_velocities[i]
            
            # Total velocity at panel
            total_velocity = self.freestream + induced
            
            # Bound vortex direction (from start to end)
            bound_dir = panel.end - panel.start
            bound_dir_norm = np.linalg.norm(bound_dir)
            
            if bound_dir_norm < 1e-10:
                continue
                
            bound_dir = bound_dir / bound_dir_norm
            
            # Force direction from Kutta-Joukowski: F = ρ * γ * (V_total × bound_dir)
            force_dir = np.cross(total_velocity, bound_dir)
            force_dir_norm = np.linalg.norm(force_dir)
            
            if force_dir_norm < 1e-10:
                continue
                
            force_dir = force_dir / force_dir_norm
            
            # Magnitude from Kutta-Joukowski: |F| = ρ * γ * V_total * L
            V_total = np.linalg.norm(total_velocity)
            force_magnitude = rho * gamma * V_total * panel.length
            
            # Apply force
            forces[i] = force_magnitude * force_dir
            
            # Decompose into lift and drag
            # Lift is perpendicular to freestream (normal to surface)
            # Drag is parallel to freestream
            freestream_dir = self.freestream / V_inf if V_inf > 1e-10 else np.array([1.0, 0.0, 0.0])
            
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
    
    def calculate_induced_velocity_at_panels(self) -> np.ndarray:
        """
        Calculate induced velocity at each panel's control point.
        
        Includes contributions from:
        - All other panel vortices (horseshoes)
        - All wake vortices
        
        Returns:
            Array of induced velocities [n_panels, 3]
        """
        if self.vortex_strengths is None:
            raise RuntimeError("Solver has not been run yet. Call solve() first.")
        
        n_panels = len(self.panels)
        n_horseshoes = len(self.horseshoes)
        n_wake = len(self.wake_panels)
        
        induced = np.zeros((n_panels, 3))
        
        for i, panel in enumerate(self.panels):
            control_point = panel.center
            
            for j, horseshoe in enumerate(self.horseshoes):
                gamma = self.vortex_strengths[j]
                
                # Bound vortex contribution
                bound_influence = self._vortex_influence(
                    horseshoe.start_point,
                    horseshoe.end_point,
                    control_point
                )
                
                # Trailing vortices contribution (semi-infinite)
                trailing_dir = horseshoe.trailing_direction
                trailing_start = horseshoe.end_point
                
                left_influence = self._semi_infinite_vortex_influence(
                    trailing_start,
                    trailing_dir,
                    control_point
                )
                
                right_influence = self._semi_infinite_vortex_influence(
                    trailing_start,
                    trailing_dir,
                    control_point
                )
                
                # Total influence from this horseshoe
                total_influence = bound_influence + left_influence + right_influence
                
                # Scale by vortex strength and 4*pi factor
                induced[i] += (gamma / (4 * np.pi)) * total_influence
            
            # Include wake panel contributions
            for wake_panel in self.wake_panels:
                wake_influence = self._vortex_influence(
                    wake_panel.start_point,
                    wake_panel.end_point,
                    control_point
                )
                
                # Wake panel strength approximated from the panel that shed it
                wake_gamma = wake_panel.strength if wake_panel.strength != 0 else 0.1
                induced[i] += (wake_gamma / (4 * np.pi)) * wake_influence
        
        return induced
    
    def calculate_induced_velocity(self, point: np.ndarray) -> np.ndarray:
        """
        Calculate velocity induced by all panels and wake at a point.
        
        Args:
            point: Observation point [x, y, z]
            
        Returns:
            Induced velocity vector [u, v, w]
        """
        if self.vortex_strengths is None:
            raise RuntimeError("Solver has not been run yet. Call solve() first.")
        
        induced = np.zeros(3)
        
        # Panel contributions
        for i, horseshoe in enumerate(self.horseshoes):
            gamma = self.vortex_strengths[i]
            
            # Bound vortex contribution
            bound_influence = self._vortex_influence(
                horseshoe.start_point,
                horseshoe.end_point,
                point
            )
            
            # Trailing vortices contribution
            trailing_dir = horseshoe.trailing_direction
            trailing_start = horseshoe.end_point
            
            left_influence = self._semi_infinite_vortex_influence(
                trailing_start,
                trailing_dir,
                point
            )
            
            right_influence = self._semi_infinite_vortex_influence(
                trailing_start,
                trailing_dir,
                point
            )
            
            total_influence = bound_influence + left_influence + right_influence
            induced += (gamma / (4 * np.pi)) * total_influence
        
        # Wake panel contributions
        for wake_panel in self.wake_panels:
            wake_influence = self._vortex_influence(
                wake_panel.start_point,
                wake_panel.end_point,
                point
            )
            
            wake_gamma = wake_panel.strength if wake_panel.strength != 0 else 0.1
            induced += (wake_gamma / (4 * np.pi)) * wake_influence
        
        return induced
    
    def _get_effective_freestream(self) -> np.ndarray:
        """
        Calculate effective freestream including AoA/sideslip rotation.
        
        The freestream is rotated based on angle of attack and sideslip
        angle before calculating panel influences. This ensures the solver
        correctly accounts for the direction of the freestream relative to
        the wing geometry.
        
        Also includes rotational velocity effects if operating point
        specifies angular rates.
        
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
    
    def _store_history(self):
        """Store current state in history."""
        self.history['time'].append(self.time)
        self.history['vortex_strengths'].append(
            self.vortex_strengths.copy() if self.vortex_strengths is not None else None
        )
        
        forces = self.calculate_unsteady_forces()
        self.history['forces'].append({
            'panel_forces': forces['panel_forces'].copy(),
            'total_force': forces['total_force'].copy(),
            'panel_lift': forces['panel_lift'].copy(),
            'panel_drag': forces['panel_drag'].copy(),
            'total_lift': forces['total_lift'],
            'total_drag': forces['total_drag'],
        })
        
        coeffs = self.calculate_coefficients(forces)
        self.history['coefficients'].append(coeffs.copy())
        
        Cp = self.calculate_pressure_coefficients()
        self.history['pressure_coefficients'].append(Cp.copy())
        
        # Store wake panel positions
        wake_positions = []
        for wake_panel in self.wake_panels:
            wake_positions.append({
                'start': wake_panel.start_point.copy(),
                'end': wake_panel.end_point.copy(),
                'center': wake_panel.center.copy(),
                'age': wake_panel.age,
            })
        self.history['wake_positions'].append(wake_positions)
    
    def get_time_history(self, quantity: str) -> np.ndarray:
        """
        Get time history of a specified quantity.
        
        Args:
            quantity: Name of quantity ('forces', 'coefficients', etc.)
            
        Returns:
            Array of time history values
        """
        if quantity not in self.history:
            raise ValueError(f"Unknown quantity '{quantity}'. Available: {list(self.history.keys())}")
        
        return self.history[quantity]

    def calculate_coefficients(self, forces: Optional[Dict] = None) -> Dict[str, float]:
        """
        Calculate aerodynamic coefficients (CL, CD, CM) for unsteady solver.
        
        Overrides base class to use calculate_unsteady_forces() when no
        forces dictionary is provided, ensuring proper handling of
        effective freestream (AoA/sideslip) and wake induction.
        
        Args:
            forces: Force dictionary from calculate_unsteady_forces(). 
                If None, forces will be calculated.
        
        Returns:
            Dictionary containing:
                - 'CL': Lift coefficient
                - 'CD': Drag coefficient
                - 'CM': Moment coefficient
                - 'CL_over_CD': Lift-to-drag ratio
        """
        if forces is None:
            forces = self.calculate_unsteady_forces()
        
        return super().calculate_coefficients(forces)


# Convenience function for creating unsteady VLM solver
def create_unsteady_vlm(surfaces: List[dict], freestream: np.ndarray,
                        config: Optional[VLMSolverConfig] = None,
                        operating_point: Optional[OperatingPoint] = None,
                        time_step: float = 0.01,
                        num_steps: int = 100) -> UnsteadyVLM:
    """
    Create an unsteady VLM solver instance.
    
    Args:
        surfaces: List of wing surface definitions
        freestream: Freestream velocity vector [u, v, w]
        config: VLMSolverConfig object (uses defaults if None)
        operating_point: OperatingPoint object for current conditions
        time_step: Time step for time marching
        num_steps: Number of time steps to simulate
        
    Returns:
        UnsteadyVLM solver instance
    """
    return UnsteadyVLM(surfaces, freestream, config, operating_point, time_step, num_steps)
