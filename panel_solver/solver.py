"""
Solver module for main solver functions.

This module provides the main solver functions that combine sources
and vortices for full aerodynamic analysis.

Main classes:
    - PanelSolver: Main solver for 2D panel problems
    - AnalysisCase: Represents an analysis condition

Main functions:
    - solve_airfoil: Solve for flow around an airfoil
    - run_analysis: Run a complete analysis case
"""

import numpy as np
from .geometry import Airfoil
from .panels import PanelDistribution, create_airfoil_panels
from .sources import SourceSolver
from .vortices import VortexSolver


class AnalysisCase:
    """
    Represents an analysis condition for aerodynamic calculation.
    
    Attributes:
        airfoil: Airfoil object
        panels: Panel distribution
        angle_of_attack: Angle of attack in degrees
        freestream_velocity: Freestream velocity magnitude
        Reynolds_number: Reynolds number
        Mach_number: Mach number
        density: Fluid density
        viscosity: Fluid viscosity
    """
    
    def __init__(self, airfoil, angle_of_attack=0.0, freestream_velocity=1.0,
                 n_panels=100, density=1.0, viscosity=None):
        """
        Initialize an AnalysisCase.
        
        Args:
            airfoil: Airfoil object
            angle_of_attack: Angle of attack in degrees (default: 0)
            freestream_velocity: Freestream velocity magnitude (default: 1)
            n_panels: Number of panels for discretization (default: 100)
            density: Fluid density (default: 1)
            viscosity: Fluid viscosity (for Reynolds number calculation)
        """
        self.airfoil = airfoil
        self.angle_of_attack = angle_of_attack
        self.freestream_velocity = freestream_velocity
        self.n_panels = n_panels
        self.density = density
        self.viscosity = viscosity
        
        # Compute Reynolds number if viscosity provided
        # Use chord as the length scale for Reynolds number
        if viscosity is not None:
            self.Reynolds_number = freestream_velocity * airfoil.chord() / viscosity
        else:
            self.Reynolds_number = None
        
        # Create panel distribution
        panels_per_surface = n_panels // 2
        self.panels = create_airfoil_panels(airfoil, panels_per_surface)
        
        # Calculate freestream velocity components based on AoA
        alpha_rad = np.radians(angle_of_attack)
        self.freestream = np.array([
            np.cos(alpha_rad),
            np.sin(alpha_rad)
        ]) * freestream_velocity
    
    def copy(self):
        """Create a copy of the analysis case."""
        case = AnalysisCase(
            airfoil=self.airfoil,
            angle_of_attack=self.angle_of_attack,
            freestream_velocity=self.freestream_velocity,
            n_panels=self.n_panels,
            density=self.density,
            viscosity=self.viscosity
        )
        return case


class PanelSolver:
    """
    Main solver for 2D panel method problems.
    
    Combines source and vortexpanel methods to solve for flow
    around airfoils at various angles of attack.
    
    Attributes:
        cases: List of AnalysisCase objects
        solutions: List of solution dictionaries
    """
    
    def __init__(self):
        """Initialize an empty PanelSolver."""
        self.cases = []
        self.solutions = []
    
    def add_case(self, case):
        """
        Add an analysis case to the solver.
        
        Args:
            case: AnalysisCase object
        """
        self.cases.append(case)
    
    def solve_case(self, case, include_vortex=True):
        """
        Solve a single analysis case.
        
        Args:
            case: AnalysisCase object
            include_vortex: If True, include vortex panel method (lifting case)
            
        Returns:
            Dictionary with solution results
        """
        if include_vortex:
            # Use vortex solver for lifting case
            solver = VortexSolver(case.panels, freestream=case.freestream, density=case.density)
        else:
            # Use source solver for non-lifting case
            solver = SourceSolver(case.panels, freestream=case.freestream, density=case.density)
        
        solver.solve()
        
        # Calculate results
        cp = solver.calculate_pressure_coefficient()
        
        result = {
            'case': case,
            'solver': solver,
            'panels': case.panels,
            'pressure_coefficients': cp,
            'surface_velocity': solver.calculate_surface_velocity(),
            'success': solver.success,
            'residual': solver.residual
        }
        
        # Calculate forces if vortex was included
        if include_vortex:
            result['lift_coefficient'] = solver.calculate_lift_coefficient(
                chord=case.airfoil.chord()
            )
            result['total_circulation'] = solver.gamma
        
        return result
    
    def solve_all(self, include_vortex=True):
        """
        Solve all added analysis cases.
        
        Args:
            include_vortex: If True, use vortex panel method
            
        Returns:
            List of solution dictionaries
        """
        self.solutions = []
        
        for case in self.cases:
            result = self.solve_case(case, include_vortex=include_vortex)
            self.solutions.append(result)
        
        return self.solutions
    
    def get_solution(self, index=0):
        """
        Get a specific solution.
        
        Args:
            index: Solution index
            
        Returns:
            Solution dictionary
        """
        if index < 0 or index >= len(self.solutions):
            raise IndexError(f"Solution index {index} out of range")
        
        return self.solutions[index]
    
    def get_lift_coefficient(self, index=0):
        """
        Get lift coefficient for a solution.
        
        Args:
            index: Solution index
            
        Returns:
            Lift coefficient
        """
        return self.solutions[index].get('lift_coefficient', None)


def solve_airfoil(airfoil, angles_of_attack, n_panels=100, freestream_velocity=1.0,
                  density=1.0, viscosity=None):
    """
    Solve for flow around an airfoil at multiple angles of attack.
    
    This is a convenience function that creates and solves analysis cases.
    
    Args:
        airfoil: Airfoil object
        angles_of_attack: List or array of angles of attack in degrees
        n_panels: Number of panels (default: 100)
        freestream_velocity: Freestream velocity (default: 1)
        density: Fluid density (default: 1)
        viscosity: Fluid viscosity (for Reynolds number)
        
    Returns:
        PanelSolver with solutions
    """
    solver = PanelSolver()
    
    for alpha in angles_of_attack:
        case = AnalysisCase(
            airfoil=airfoil,
            angle_of_attack=alpha,
            freestream_velocity=freestream_velocity,
            n_panels=n_panels,
            density=density,
            viscosity=viscosity
        )
        solver.add_case(case)
    
    solver.solve_all(include_vortex=True)
    
    return solver
