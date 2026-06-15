"""
Solver Runner module for VLM solver execution.

This module provides a convenient interface for running VLM solvers
and managing solver configurations and execution.

Main classes:
    - SolverRunner: Main class for running VLM solvers
    - SolverOutput: Container for solver output data

Usage:
    >>> from panel_solver.solver_runner import SolverRunner, SolverParameters
    >>> from panel_solver.geometry import generate_naca_airfoil
    >>>
    # Create solver parameters
    >>> params = SolverParameters(
    ...     mode='steady',
    ...     angle_of_attack=5.0,
    ...     freestream_velocity=10.0,
    ...     num_spanwise_panels=10,
    ... )
    >>>
    # Create and run solver
    >>> runner = SolverRunner(params)
    >>> results = runner.run()
    >>> print(f"CL: {results.lift_coefficient:.4f}")
"""

import numpy as np
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field

from .solver_vlm import SteadyVLM, UnsteadyVLM, VLMSolverConfig, OperatingPoint
from .solver_vlm.geometry import create_wing_segment_panels


@dataclass
class SolverParameters:
    """
    Parameters for solver configuration.
    
    Attributes:
        mode: Solver mode ('steady' or 'unsteady')
        angle_of_attack: Angle of attack in degrees
        sideslip_angle: Sideslip angle in degrees
        freestream_velocity: Freestream velocity magnitude (ft/s)
        density: Fluid density (slugs/ft^3)
        num_spanwise_panels: Number of panels along span
        num_chordwise_panels: Number of panels along chord
        time_step: Time step for unsteady (seconds)
        num_steps: Number of time steps for unsteady
        wing_span: Wing span (ft)
        root_chord: Wing root chord (ft)
        tip_chord: Wing tip chord (ft)
        sweep_angle: Sweep angle at quarter chord (degrees)
        dihedral_angle: Dihedral angle (degrees)
    """
    
    # Solver mode
    mode: str = "steady"
    
    # Aerodynamic conditions (imperial units)
    angle_of_attack: float = 0.0  # degrees
    sideslip_angle: float = 0.0  # degrees
    freestream_velocity: float = 10.0  # ft/s
    density: float = 0.002377  # slugs/ft^3 (sea level air)
    
    # Wing geometry
    wing_span: float = 4.0  # ft
    root_chord: float = 1.0  # ft
    tip_chord: float = 1.0  # ft
    sweep_angle: float = 0.0  # degrees
    dihedral_angle: float = 0.0  # degrees
    
    # Discretization
    num_spanwise_panels: int = 10
    num_chordwise_panels: int = 1
    
    # Unsteady parameters
    time_step: float = 0.01  # seconds
    num_steps: int = 100
    
    def to_vlm_config(self) -> VLMSolverConfig:
        """
        Convert to VLMSolverConfig for VLM solver.
        
        Returns:
            VLMSolverConfig instance
        """
        return VLMSolverConfig(
            num_spanwise_panels=self.num_spanwise_panels,
            num_chordwise_panels=self.num_chordwise_panels,
            density=self.density,
            freestream_velocity=self.freestream_velocity,
            time_step=self.time_step,
            num_wake_panels=min(self.num_spanwise_panels, 10)
        )
    
    def to_operating_point(self) -> OperatingPoint:
        """
        Convert to OperatingPoint for VLM solver.
        
        Returns:
            OperatingPoint instance
        """
        return OperatingPoint(
            angle_of_attack=self.angle_of_attack,
            sideslip_angle=self.sideslip_angle,
            velocity_magnitude=self.freestream_velocity
        )
    
    def to_wing_surface(self) -> dict:
        """
        Convert to wing surface definition for VLM solver.
        
        Returns:
            Dictionary representing wing surface
        """
        return {
            'span': self.wing_span,
            'chord_root': self.root_chord,
            'chord_tip': self.tip_chord,
            'sweep': self.sweep_angle,
            'dihedral': self.dihedral_angle,
            'num_spanwise_panels': self.num_spanwise_panels,
            'num_chordwise_panels': self.num_chordwise_panels,
        }
    
    def get_freestream_velocity_vector(self) -> np.ndarray:
        """
        Calculate freestream velocity vector based on AoA and sideslip.
        
        Returns:
            ndarray with [u, v, w] velocity components (ft/s)
        """
        alpha = np.radians(self.angle_of_attack)
        beta = np.radians(self.sideslip_angle)
        
        # Freestream along x-axis, rotated by AoA and sideslip
        u = self.freestream_velocity * np.cos(alpha) * np.cos(beta)
        v = self.freestream_velocity * np.sin(beta)
        w = self.freestream_velocity * np.sin(alpha) * np.cos(beta)
        
        return np.array([u, v, w])


@dataclass
class SolverOutput:
    """
    Container for solver output data.
    
    Attributes:
        success: Whether the solver converged
        solver_type: Type of solver ('steady' or 'unsteady')
        lift_coefficient: Total lift coefficient (CL)
        drag_coefficient: Total drag coefficient (CD)
        moment_coefficient: Moment coefficient about quarter chord (CM)
        forces: Total forces [FX, FY, FZ] in pounds
        panel_forces: Forces on each panel
        pressure_coefficients: Pressure coefficients on panels
        vortex_strengths: Vortex strengths for each panel
        num_panels: Number of panels in the solution
        time_step: Time step for unsteady (seconds)
        num_steps: Number of time steps for unsteady
        history: Time history for unsteady solver
        wing_span: Wing span (ft)
        root_chord: Wing root chord (ft)
    """
    
    success: bool = False
    solver_type: str = "unknown"
    lift_coefficient: float = 0.0
    drag_coefficient: float = 0.0
    moment_coefficient: float = 0.0
    forces: Optional[np.ndarray] = None
    panel_forces: Optional[np.ndarray] = None
    pressure_coefficients: Optional[np.ndarray] = None
    vortex_strengths: Optional[np.ndarray] = None
    num_panels: int = 0
    time_step: Optional[float] = None
    num_steps: Optional[int] = None
    history: Dict = field(default_factory=dict)
    wing_span: float = 0.0
    root_chord: float = 0.0
    parameters: Optional[SolverParameters] = None
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the results.
        
        Returns:
            Dictionary with key result values
        """
        summary = {
            'success': self.success,
            'solver_type': self.solver_type,
            'num_panels': self.num_panels,
            'CL': self.lift_coefficient,
            'CD': self.drag_coefficient,
            'CM': self.moment_coefficient,
        }
        
        if self.forces is not None:
            summary['forces'] = self.forces.tolist()
        
        if self.time_step is not None:
            summary['time_step'] = self.time_step
        if self.num_steps is not None:
            summary['num_steps'] = self.num_steps
        
        return summary
    
    def __repr__(self) -> str:
        """String representation of results."""
        summary = self.get_summary()
        return f"SolverOutput(success={summary['success']}, CL={summary['CL']:.4f}, CD={summary['CD']:.4f})"


class SolverRunner:
    """
    Runner for VLM solvers with configurable options.
    
    This class provides a convenient interface for running VLM solvers
    with both steady and unsteady modes, managing solver configuration,
    and organizing solver output.
    
    Attributes:
        parameters: SolverParameters with solver configuration
        solver: The configured VLM solver instance (after configuration)
        output: SolverOutput from the last run
    """
    
    def __init__(self, parameters: Optional[SolverParameters] = None):
        """
        Initialize the solver runner.
        
        Args:
            parameters: SolverParameters with configuration values
        """
        self.parameters = parameters if parameters is not None else SolverParameters()
        self.solver: Optional[Union[SteadyVLM, UnsteadyVLM]] = None
        self.output = SolverOutput()
    
    def configure_solver(self) -> Optional[Exception]:
        """
        Configure the VLM solver based on current parameters.
        
        Returns:
            None if successful, Exception if configuration fails
        """
        try:
            # Get wing surface configuration
            surface = self.parameters.to_wing_surface()
            surfaces = [surface]
            
            # Get freestream velocity vector
            freestream = self.parameters.get_freestream_velocity_vector()
            
            # Get solver config and operating point
            config = self.parameters.to_vlm_config()
            op = self.parameters.to_operating_point()
            
            # Create appropriate solver based on mode
            if self.parameters.mode == "steady":
                self.solver = SteadyVLM(
                    surfaces, freestream, config, op
                )
            elif self.parameters.mode == "unsteady":
                self.solver = UnsteadyVLM(
                    surfaces, freestream, config, op,
                    time_step=self.parameters.time_step,
                    num_steps=self.parameters.num_steps
                )
            else:
                return ValueError(f"Unknown solver mode: {self.parameters.mode}")
                
        except Exception as e:
            return e
        
        return None
    
    def run(self) -> SolverOutput:
        """
        Run the configured solver and return results.
        
        Returns:
            SolverOutput with all solver results
        """
        # Configure solver if not already configured
        if self.solver is None:
            error = self.configure_solver()
            if error is not None:
                self.output.success = False
                self.output.solver_type = "error"
                raise error
        
        try:
            # Run the solver
            if self.parameters.mode == "steady":
                self.solver.solve()
                self._process_steady_results()
            else:
                # Unsteady solver
                self.solver.solve()
                self._process_unsteady_results()
                
        except Exception as e:
            self.output.success = False
            self.output.solver_type = "error"
            raise RuntimeError(f"Solver error: {e}")
        
        return self.output
    
    def _process_steady_results(self):
        """Process results from steady solver."""
        forces = self.solver.calculate_forces()
        coeffs = self.solver.calculate_coefficients()
        
        self.output.success = True
        self.output.solver_type = "steady"
        self.output.num_panels = len(self.solver.panels)
        self.output.wing_span = self.parameters.wing_span
        self.output.root_chord = self.parameters.root_chord
        self.output.parameters = self.parameters
        
        # Store vortex strengths
        self.output.vortex_strengths = self.solver.vortex_strengths.copy()
        
        # Store panel forces
        self.output.panel_forces = forces.get('panel_forces')
        
        # Store pressure coefficients
        self.output.pressure_coefficients = self.solver.calculate_surface_pressure()
        
        # Extract coefficients
        self.output.lift_coefficient = coeffs.get('CL', 0.0)
        self.output.drag_coefficient = coeffs.get('CD', 0.0)
        self.output.moment_coefficient = coeffs.get('CM', 0.0)
        
        # Store total forces (convert from N to lbf if needed)
        self.output.forces = forces.get('total_force')
    
    def _process_unsteady_results(self):
        """Process results from unsteady solver."""
        history = self.solver.history
        
        self.output.success = True
        self.output.solver_type = "unsteady"
        self.output.num_panels = len(self.solver.panels)
        self.output.wing_span = self.parameters.wing_span
        self.output.root_chord = self.parameters.root_chord
        self.output.time_step = self.parameters.time_step
        self.output.num_steps = self.parameters.num_steps
        self.output.parameters = self.parameters
        
        # Store vortex strengths from final step
        if history.get('vortex_strengths'):
            self.output.vortex_strengths = history['vortex_strengths'][-1].copy()
        
        # Store history for time-series analysis
        self.output.history = {
            'time': history.get('time', []),
            'forces': history.get('forces', []),
            'coefficients': history.get('coefficients', []),
        }
        
        # Get final coefficients
        if history.get('coefficients'):
            final_coeffs = history['coefficients'][-1]
            self.output.lift_coefficient = final_coeffs.get('CL', 0.0)
            self.output.drag_coefficient = final_coeffs.get('CD', 0.0)
            self.output.moment_coefficient = final_coeffs.get('CM', 0.0)
        
        # Get final forces
        if history.get('forces'):
            final_forces = history['forces'][-1]
            self.output.forces = final_forces.get('total_force')
    
    def get_results(self) -> SolverOutput:
        """
        Get the results from the last solver run.
        
        Returns:
            SolverOutput instance
        """
        return self.output
    
    def update_parameters(self, **kwargs):
        """
        Update solver parameters and reset solver/output.
        
        Args:
            **kwargs: Parameters to update
        """
        for key, value in kwargs.items():
            if hasattr(self.parameters, key):
                setattr(self.parameters, key, value)
            else:
                raise AttributeError(f"SolverParameters has no attribute '{key}'")
        
        # Reset solver and output
        self.solver = None
        self.output = SolverOutput()


# Convenience functions for common use cases
def run_steady_solver(
    angle_of_attack: float = 0.0,
    freestream_velocity: float = 10.0,
    wing_span: float = 4.0,
    root_chord: float = 1.0,
    tip_chord: float = 1.0,
    sweep_angle: float = 0.0,
    num_panels: int = 10,
) -> SolverOutput:
    """
    Run a steady solver with the given parameters.
    
    Args:
        angle_of_attack: Angle of attack in degrees
        freestream_velocity: Freestream velocity in ft/s
        wing_span: Wing span in ft
        root_chord: Wing root chord in ft
        tip_chord: Wing tip chord in ft
        sweep_angle: Sweep angle in degrees
        num_panels: Number of spanwise panels
        
    Returns:
        SolverOutput with solver results
    """
    params = SolverParameters(
        mode='steady',
        angle_of_attack=angle_of_attack,
        freestream_velocity=freestream_velocity,
        wing_span=wing_span,
        root_chord=root_chord,
        tip_chord=tip_chord,
        sweep_angle=sweep_angle,
        num_spanwise_panels=num_panels,
    )
    runner = SolverRunner(params)
    return runner.run()


def run_unsteady_solver(
    angle_of_attack: float = 0.0,
    freestream_velocity: float = 10.0,
    wing_span: float = 4.0,
    root_chord: float = 1.0,
    tip_chord: float = 1.0,
    sweep_angle: float = 0.0,
    time_step: float = 0.01,
    num_steps: int = 100,
    num_panels: int = 10,
) -> SolverOutput:
    """
    Run an unsteady solver with the given parameters.
    
    Args:
        angle_of_attack: Angle of attack in degrees
        freestream_velocity: Freestream velocity in ft/s
        wing_span: Wing span in ft
        root_chord: Wing root chord in ft
        tip_chord: Wing tip chord in ft
        sweep_angle: Sweep angle in degrees
        time_step: Time step in seconds
        num_steps: Number of time steps
        num_panels: Number of spanwise panels
        
    Returns:
        SolverOutput with solver results
    """
    params = SolverParameters(
        mode='unsteady',
        angle_of_attack=angle_of_attack,
        freestream_velocity=freestream_velocity,
        wing_span=wing_span,
        root_chord=root_chord,
        tip_chord=tip_chord,
        sweep_angle=sweep_angle,
        time_step=time_step,
        num_steps=num_steps,
        num_spanwise_panels=num_panels,
    )
    runner = SolverRunner(params)
    return runner.run()
