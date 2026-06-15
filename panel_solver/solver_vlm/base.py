"""
VLM Base Solver module.

This module provides the base class for Vortex Lattice Method solvers,
supporting both steady and unsteady modes.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple, Union
from dataclasses import dataclass

from .config import VLMSolverConfig
from .geometry import VLMPanel, HorseshoeVortex, WakePanel


@dataclass
class OperatingPoint:
    """
    Represents the operating point (flight condition) for the solver.
    
    Attributes:
        angle_of_attack: Angle of attack in degrees
        sideslip_angle: Sideslip angle in degrees
        rotational_rates: Angular rates [p, q, r] (roll, pitch, yaw rates)
        velocity_magnitude: Freestream velocity magnitude
    """
    
    angle_of_attack: float = 0.0
    sideslip_angle: float = 0.0
    rotational_rates: Optional[np.ndarray] = None
    velocity_magnitude: float = 1.0
    
    def __post_init__(self):
        """Convert rotational rates to numpy array if needed."""
        if self.rotational_rates is not None:
            self.rotational_rates = np.array(self.rotational_rates, dtype=float)
        else:
            self.rotational_rates = np.array([0.0, 0.0, 0.0])


class VLMBase:
    """
    Base class for Vortex Lattice Method (VLM) solvers.
    
    This class provides the core infrastructure for VLM analysis,
    including:
    - Geometry discretization using horseshoe vortex panels
    - Influence matrix calculation
    - Force and coefficient calculations
    
    Subclasses should implement the specific solver algorithms
    (steady, unsteady, etc.) by overriding the solve() method.
    
    Attributes:
        surfaces: List of wing surfaces to analyze
        freestream: Freestream velocity vector
        operating_point: Current operating point (AoA, sideslip, etc.)
        panels: List of all panel objects
        horseshoes: List of horseshoe vortex objects
        wake_panels: List of wake panels (for unsteady)
        influence_matrix: Aerodynamic influence coefficient matrix
        solution: Solution results dictionary
    """
    
    def __init__(self, surfaces: List[dict], freestream: np.ndarray,
                 config: Optional[VLMSolverConfig] = None,
                 operating_point: Optional[OperatingPoint] = None):
        """
        Initialize the VLM solver.
        
        Args:
            surfaces: List of wing surface definitions. Each surface is a
                dictionary with keys like 'span', 'chord_root', 'chord_tip',
                'sweep', 'dihedral', 'twist'.
            freestream: Freestream velocity vector [u, v, w]
            config: VLMSolverConfig object (uses defaults if None)
            operating_point: OperatingPoint object for current conditions
        """
        self.surfaces = surfaces
        self.freestream = np.array(freestream, dtype=float)
        self.config = config if config is not None else VLMSolverConfig()
        self.operating_point = operating_point if operating_point is not None else OperatingPoint()
        
        # Solver state
        self.panels: List[VLMPanel] = []
        self.horseshoes: List[HorseshoeVortex] = []
        self.wake_panels: List[WakePanel] = []
        
        # Solution results
        self.influence_matrix: Optional[np.ndarray] = None
        self.solve_matrix: Optional[np.ndarray] = None
        self.right_hand_side: Optional[np.ndarray] = None
        self.vortex_strengths: Optional[np.ndarray] = None
        self.solution: Dict = {}
        
        # Set freestream velocity in config if not set
        if self.config.freestream_velocity == 1.0:
            self.config.freestream_velocity = np.linalg.norm(self.freestream)
    
    def _discretize_surfaces(self):
        """
        Discretize wing surfaces into VLM panels.
        
        Creates horseshoe vortex panels for each surface based on
        the configuration parameters (num_spanwise_panels, etc.).
        """
        self.panels = []
        self.horseshoes = []
        
        # Reference chord for wake length calculation
        ref_chord = self._get_reference_chord()
        wake_length = self.config.get_wake_length(ref_chord)
        
        for surface_idx, surface in enumerate(self.surfaces):
            # Get panel counts for this surface
            n_span = surface.get('num_spanwise_panels', self.config.num_spanwise_panels)
            n_chord = surface.get('num_chordwise_panels', self.config.num_chordwise_panels)
            
            # Create panels for this surface
            surface_panels = self._create_surface_panels(surface, n_span, n_chord)
            self.panels.extend(surface_panels)
            
            # Create horseshoe vortices for each panel
            for panel in surface_panels:
                horseshoe = HorseshoeVortex(
                    panel.start,
                    panel.end,
                    trailing_direction=np.array([-1.0, 0.0, 0.0])
                )
                panel.set_horseshoe_vortex(horseshoe)
                self.horseshoes.append(horseshoe)
            
            # Mark trailing edge panels
            self._mark_trailing_edge_panels(surface_panels, wake_length)
    
    def _create_surface_panels(self, surface: dict, n_span: int, n_chord: int) -> List[VLMPanel]:
        """
        Create panels for a single surface.
        
        Args:
            surface: Surface definition dictionary
            n_span: Number of spanwise panels
            n_chord: Number of chordwise panels (typically 1)
            
        Returns:
            List of Panel objects
        """
        from .geometry import create_wing_segment_panels
        
        # Create spanwise panels
        panels = create_wing_segment_panels(n_span, n_chord, surface)
        
        return panels
    
    def _mark_trailing_edge_panels(self, panels: List[VLMPanel], wake_length: float):
        """
        Mark panels that are at the trailing edge.
        
        Args:
            panels: List of panels to check
            wake_length: Length of the wake
        """
        # Find the trailing edge panels (last spanwise station)
        if len(panels) > 0:
            # Determine TE panels by checking x-coordinate range
            x_positions = [p.center[0] for p in panels]
            max_x = max(x_positions)
            min_x = min(x_positions)
            
            # Panels near max_x are at trailing edge
            te_threshold = max_x - 0.01 * (max_x - min_x)
            
            for panel in panels:
                if panel.center[0] >= te_threshold:
                    panel.is_trailing_edge = True
                    panel.add_wake_panel(
                        WakePanel(panel.end, panel.end + wake_length * np.array([-1.0, 0.0, 0.0]))
                    )
    
    def _get_reference_chord(self) -> float:
        """
        Get reference chord for coefficient calculations.
        
        Returns:
            Reference chord length
        """
        if self.config.reference_length is not None:
            return self.config.reference_length
        
        # Default: use average chord from first surface
        if self.surfaces:
            surface = self.surfaces[0]
            chord_root = surface.get('chord_root', 1.0)
            chord_tip = surface.get('chord_tip', chord_root)
            return (chord_root + chord_tip) / 2
        
        return 1.0
    
    def _get_reference_area(self) -> float:
        """
        Get reference area for coefficient calculations.
        
        Returns:
            Reference wing area
        """
        if self.config.reference_area is not None:
            return self.config.reference_area
        
        # Default: calculate from surfaces
        total_area = 0.0
        for surface in self.surfaces:
            span = surface.get('span', 1.0)
            chord_root = surface.get('chord_root', 1.0)
            chord_tip = surface.get('chord_tip', chord_root)
            # Trapezoidal area approximation
            total_area += span * (chord_root + chord_tip) / 2
        
        return total_area
    
    def _build_influence_matrix(self):
        """
        Build the aerodynamic influence coefficient matrix.
        
        Calculates the velocity influence of each horseshoe vortex
        on each panel's control point.
        """
        n_panels = len(self.panels)
        n_horseshoes = len(self.horseshoes)
        
        # Initialize influence matrix
        self.influence_matrix = np.zeros((n_panels, n_horseshoes))
        
        # Calculate influence coefficients
        for i, panel in enumerate(self.panels):
            for j, horseshoe in enumerate(self.horseshoes):
                # Influence of horseshoe j on panel i
                influence = self._horseshoe_influence(panel, horseshoe)
                self.influence_matrix[i, j] = influence
    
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
    
    def _vortex_influence(self, start: np.ndarray, end: np.ndarray,
                          point: np.ndarray, panel: VLMPanel = None) -> float:
        """
        Calculate velocity influence from a finite vortex segment.
        
        Uses the Biot-Savart law to calculate the velocity induced
        by a vortex segment at a point in space.
        
        Args:
            start: Start point of vortex segment
            end: End point of vortex segment
            point: Observation point
            panel: Optional panel for normal vector (uses default if None)
            
        Returns:
            Velocity magnitude at the observation point
        """
        # Vector from start to end (vortex direction)
        r12 = end - start
        r12_norm = np.linalg.norm(r12)
        
        if r12_norm < 1e-10:
            return 0.0
        
        # Vector from start to point
        r1p = point - start
        # Vector from end to point
        r2p = point - end
        
        # Distance from point to vortex line
        r1p_norm = np.linalg.norm(r1p)
        r2p_norm = np.linalg.norm(r2p)
        
        # Check if point is on the vortex line (singular)
        if r1p_norm < 1e-10 or r2p_norm < 1e-10:
            return 0.0
        
        # Cross product for Biot-Savart
        cross1 = np.cross(r12, r1p)
        cross2 = np.cross(r12, r2p)
        
        # Biot-Savart law
        # dV = (gamma / 4π) * (r12 × r1p) / |r12 × r1p|^3 * (cos(theta1) - cos(theta2))
        # Simplified for normal velocity component
        
        # Normal component of velocity
        sin_theta1 = np.linalg.norm(cross1) / (r12_norm * r1p_norm)
        sin_theta2 = np.linalg.norm(cross2) / (r12_norm * r2p_norm)
        
        # Distance from point to line
        distance = np.linalg.norm(cross1) / r12_norm
        
        if distance < 1e-10:
            return 0.0
        
        # Velocity magnitude (normal to plane of vortex and point)
        velocity = (sin_theta1 + sin_theta2) / (2 * np.pi * distance)
        
        # Dot with panel normal to get perpendicular component
        # Get unit normal to vortex line
        vortex_dir = r12 / r12_norm
        
        # Vector from point to line
        # Projection of r1p onto plane perpendicular to vortex
        proj_r1p = r1p - np.dot(r1p, vortex_dir) * vortex_dir
        proj_r1p_norm = np.linalg.norm(proj_r1p)
        
        if proj_r1p_norm < 1e-10:
            return 0.0
        
        # Unit vector from vortex to point (perpendicular)
        unit_normal = proj_r1p / proj_r1p_norm
        
        # Panel normal (use provided panel's normal or default)
        if panel is not None:
            panel_normal = panel.normal
        else:
            panel_normal = np.array([0.0, 0.0, 1.0])
        
        # Projection of velocity onto panel normal
        # Velocity is circumferential around vortex
        velocity_dir = np.cross(vortex_dir, unit_normal)
        
        return np.dot(velocity_dir, panel_normal) * velocity
    
    def _semi_infinite_vortex_influence(self, start: np.ndarray,
                                        direction: np.ndarray,
                                        point: np.ndarray,
                                        panel: VLMPanel = None) -> float:
        """
        Calculate influence from a semi-infinite vortex.
        
        Args:
            start: Starting point of the vortex
            direction: Direction vector (should be normalized)
            point: Observation point
            panel: Optional panel for normal vector (uses default if None)
            
        Returns:
            Velocity influence
        """
        # Vector from start to point
        r = point - start
        r_norm = np.linalg.norm(r)
        
        if r_norm < 1e-10:
            return 0.0
        
        # Component of r perpendicular to vortex direction
        r_perp = r - np.dot(r, direction) * direction
        r_perp_norm = np.linalg.norm(r_perp)
        
        if r_perp_norm < 1e-10:
            return 0.0
        
        # Unit vector perpendicular to vortex
        u_perp = r_perp / r_perp_norm
        
        # Unit normal to plane containing vortex and point
        u_normal = np.cross(direction, u_perp)
        
        # Panel normal - use provided panel's normal or default
        if panel is not None:
            panel_normal = panel.normal
        else:
            panel_normal = np.array([0.0, 0.0, 1.0])  # Default for out-of-plane panels
        
        # Velocity direction (circumferential)
        velocity_dir = np.cross(direction, u_perp)
        
        # Velocity magnitude for semi-infinite vortex
        # V = gamma / (4 * pi * r_perp) * (1 - cos(theta))
        # For semi-infinite: cos(theta) = -1 (infinitely far)
        # V = gamma / (2 * pi * r_perp)
        
        velocity_magnitude = 1.0 / (2 * np.pi * r_perp_norm)
        
        # Project onto panel normal
        return np.dot(velocity_dir, panel_normal) * velocity_magnitude
    
    def _build_rhs(self):
        """
        Build the right-hand side vector for the linear system.
        
        The RHS contains the freestream velocity component normal
        to each panel (the boundary condition).
        """
        n_panels = len(self.panels)
        self.right_hand_side = np.zeros(n_panels)
        
        # Calculate effective freestream including rotations
        effective_freestream = self._get_effective_freestream()
        
        for i, panel in enumerate(self.panels):
            # Normal component of freestream velocity
            self.right_hand_side[i] = -np.dot(effective_freestream, panel.normal)
    
    def _get_effective_freestream(self) -> np.ndarray:
        """
        Calculate effective freestream including rotational effects.
        
        The effective freestream includes contributions from:
        - Freestream velocity
        - Rotational velocities (omega × r) for each panel
        
        Returns:
            Effective freestream velocity vector (average of panel contributions)
        """
        # Start with freestream velocity
        effective = self.freestream.copy()
        
        # Add rotational velocity if operating point specified
        omega = self.operating_point.rotational_rates
        if omega is not None and np.any(omega != 0):
            # Rotational velocity = omega × r
            # Calculate average rotational velocity across all panels
            total_rotational = np.zeros(3)
            for panel in self.panels:
                r = panel.center
                rotational_vel = np.cross(omega, r)
                total_rotational += rotational_vel
            
            # Average rotational velocity
            if len(self.panels) > 0:
                avg_rotational = total_rotational / len(self.panels)
                effective += avg_rotational
        
        return effective
    
    def solve(self):
        """
        Solve the VLM system.
        
        This is the main solver method that should be implemented
        by subclasses. It builds and solves the linear system:
            [A][gamma] = [b]
        
        where [A] is the influence matrix, [gamma] is the vortex
        strength vector, and [b] is the right-hand side vector.
        
        Raises:
            NotImplementedError: Subclasses must implement this method
        """
        raise NotImplementedError(
            "Subclasses must implement solve() method"
        )
    
    def calculate_forces(self) -> Dict[str, np.ndarray]:
        """
        Calculate aerodynamic forces on each panel.
        
        Uses the Kutta-Joukowski theorem to calculate forces:
            dL = rho * gamma * V_inf
        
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
        
        for i, panel in enumerate(self.panels):
            gamma = self.vortex_strengths[i]
            
            # Kutta-Joukowski: F = rho * gamma * (V_inf × direction)
            # Direction is along the bound vortex
            bound_dir = panel.end - panel.start
            bound_dir = bound_dir / np.linalg.norm(bound_dir)
            
            # Force perpendicular to both vortex and freestream
            force_dir = np.cross(bound_dir, self.freestream)
            force_dir = force_dir / np.linalg.norm(force_dir)
            
            # Magnitude from Kutta-Joukowski
            force_magnitude = rho * gamma * V_inf * panel.length
            
            # Apply force
            forces[i] = force_magnitude * force_dir
            
            # Decompose into lift and drag
            # Lift is perpendicular to freestream
            # Drag is parallel to freestream
            freestream_dir = self.freestream / V_inf
            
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
    
    def calculate_coefficients(self, forces: Optional[Dict] = None) -> Dict[str, float]:
        """
        Calculate aerodynamic coefficients (CL, CD, CM).
        
        Args:
            forces: Force dictionary from calculate_forces(). If None,
                forces will be calculated.
            
        Returns:
            Dictionary containing:
                - 'CL': Lift coefficient
                - 'CD': Drag coefficient
                - 'CM': Moment coefficient (about reference point)
                - 'C_L_alpha': Lift coefficient derivative (if operating point available)
        """
        if forces is None:
            forces = self.calculate_forces()
        
        rho = self.config.density
        V_inf = np.linalg.norm(self.freestream)
        S_ref = self._get_reference_area()
        ref_chord = self._get_reference_chord()
        
        # Dynamic pressure
        q_inf = 0.5 * rho * V_inf**2
        
        # Force coefficients
        CL = forces['total_lift'] / (q_inf * S_ref)
        CD = forces['total_drag'] / (q_inf * S_ref)
        
        # Moment coefficient (about quarter-chord by default)
        CM = self._calculate_moment_coefficient(forces, q_inf, S_ref, ref_chord)
        
        return {
            'CL': CL,
            'CD': CD,
            'CM': CM,
            'CL_over_CD': CL / CD if CD > 1e-10 else float('inf'),
        }
    
    def _calculate_moment_coefficient(self, forces: Dict, q_inf: float,
                                      S_ref: float, ref_chord: float) -> float:
        """
        Calculate moment coefficient.
        
        Args:
            forces: Force dictionary
            q_inf: Dynamic pressure
            S_ref: Reference area
            ref_chord: Reference chord
            
        Returns:
            Moment coefficient
        """
        # Moment about configurable reference point
        # M = sum(r × F) where r is from reference point to force application
        moment = 0.0
        
        # Get moment reference point from config (default is quarter chord)
        moment_ref = self.config.moment_reference
        if moment_ref is None:
            moment_ref = np.array([0.25 * ref_chord, 0.0, 0.0])
        else:
            # Scale x-component by reference chord if needed
            moment_ref = np.array([moment_ref[0] * ref_chord if moment_ref[0] < 1 else moment_ref[0],
                                   moment_ref[1], moment_ref[2]])
        
        for i, panel in enumerate(self.panels):
            # Panel center as force location
            r = panel.center - moment_ref
            
            # Moment arm cross force
            M = np.cross(r, forces['panel_forces'][i])
            moment += M[2]  # Z-component (pitching moment)
        
        # Normalize
        q_S_c = q_inf * S_ref * ref_chord
        return moment / q_S_c if q_S_c > 1e-10 else 0.0
    
    def calculate_pressure_coefficients(self) -> np.ndarray:
        """
        Calculate pressure coefficients on each panel.
        
        Uses Bernoulli's equation:
            Cp = 1 - (V_surface / V_inf)^2
        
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
            # Simplified: V_surface ≈ gamma / panel_length
            V_surface = self.vortex_strengths[i] / panel.length
            
            # Pressure coefficient
            if V_inf > 1e-10:
                Cp[i] = 1.0 - (V_surface / V_inf)**2
            else:
                Cp[i] = 1.0
        
        return Cp
    
    def get_solution_summary(self) -> Dict:
        """
        Get a summary of the current solution.
        
        Returns:
            Dictionary with solution information
        """
        summary = {
            'n_panels': len(self.panels),
            'n_horseshoes': len(self.horseshoes),
            'freestream': self.freestream,
            'operating_point': {
                'angle_of_attack': self.operating_point.angle_of_attack,
                'sideslip_angle': self.operating_point.sideslip_angle,
            },
            'solved': self.vortex_strengths is not None,
        }
        
        if self.vortex_strengths is not None:
            summary['vortex_strengths'] = self.vortex_strengths
            summary['forces'] = self.calculate_forces()
            summary['coefficients'] = self.calculate_coefficients()
            summary['pressure_coefficients'] = self.calculate_pressure_coefficients()
        
        return summary
