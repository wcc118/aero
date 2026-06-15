"""
Polar Diagram module for aerodynamic performance analysis.

This module provides functionality for generating and analyzing polar diagrams
(CL vs CD plots) for lifting surfaces across a range of angles of attack.

Main functions:
    - generate_polar_data: Generate CL vs CD data across AoA range
    - plot_polar_diagram: Plot CL vs CD polar curve
    - export_polar_csv: Export polar data to CSV
    - PolarGenerator: Class for polar diagram generation and analysis

Usage:
    >>> from panel_solver.polar import PolarGenerator, export_polar_csv
    >>> from panel_solver.solver_runner import SolverParameters
    >>>
    # Create polar generator
    >>> generator = PolarGenerator()
    >>>
    # Generate polar data for a wing
    >>> polar_data = generator.generate_polar(
    ...     wing_span=4.0,
    ...     root_chord=1.0,
    ...     aoa_range=[-5, 0, 5, 10, 15],
    ...     num_panels=16
    ... )
    >>>
    # Export to CSV
    >>> export_polar_csv(polar_data, 'wing_polar.csv')
    >>>
    # Visualize
    >>> generator.plot_polar(polar_data)

Notes:
    - All units are imperial (ft, lbf, slugs/ft^3)
    - Uses VLM solver for aerodynamic calculations
    - Supports multiple wing geometries
"""

import numpy as np
import matplotlib.pyplot as plt
import csv
import os
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from pathlib import Path

from panel_solver.solver_runner import SolverRunner, SolverParameters
from panel_solver.solver_vlm import SteadyVLM


@dataclass
class PolarData:
    """
    Container for polar diagram data.
    
    Attributes:
        aoa_values: List of angle of attack values (degrees)
        cl_values: List of lift coefficients
        cd_values: List of drag coefficients
        cm_values: List of moment coefficients (optional)
        wing_geometry: Dictionary with wing geometry information
        solver_parameters: SolverParameters used for generation
    """
    
    aoa_values: List[float] = field(default_factory=list)
    cl_values: List[float] = field(default_factory=list)
    cd_values: List[float] = field(default_factory=list)
    cm_values: List[float] = field(default_factory=list)
    wing_geometry: Dict[str, Any] = field(default_factory=dict)
    solver_parameters: Optional[Dict[str, Any]] = None
    
    def __len__(self) -> int:
        """Return number of data points."""
        return len(self.aoa_values)
    
    def get_numpy_arrays(self) -> Dict[str, np.ndarray]:
        """
        Get data as numpy arrays.
        
        Returns:
            Dictionary with numpy arrays for each data series
        """
        return {
            'aoa': np.array(self.aoa_values),
            'cl': np.array(self.cl_values),
            'cd': np.array(self.cd_values),
            'cm': np.array(self.cm_values) if self.cm_values else None,
        }
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics.
        
        Returns:
            Dictionary with min/max/ slope values
        """
        aoa = np.array(self.aoa_values)
        cl = np.array(self.cl_values)
        cd = np.array(self.cd_values)
        
        # Linear fit for CL vs AoA (stall detection)
        if len(aoa) >= 2:
            # Use only low AoA data for linear fit (pre-stall)
            mask = aoa < 10  # Approximate stall boundary
            if np.sum(mask) >= 2:
                coeffs = np.polyfit(aoa[mask], cl[mask], 1)
                cl_slope = coeffs[0]  # dCL/dAlpha
            else:
                cl_slope = 0.0
        else:
            cl_slope = 0.0
        
        # Handle empty arrays
        if len(aoa) == 0:
            return {
                'aoa_min': 0.0,
                'aoa_max': 0.0,
                'cl_min': 0.0,
                'cl_max': 0.0,
                'cd_min': 0.0,
                'cd_max': 0.0,
                'cl_slope': cl_slope,
                'num_points': 0,
            }
        
        # Minimum and maximum values
        return {
            'aoa_min': float(np.min(aoa)),
            'aoa_max': float(np.max(aoa)),
            'cl_min': float(np.min(cl)),
            'cl_max': float(np.max(cl)),
            'cd_min': float(np.min(cd)),
            'cd_max': float(np.max(cd)),
            'cl_slope': cl_slope,  # dCL/dAlpha per degree
            'num_points': len(self),
        }


class PolarGenerator:
    """
    Generator for polar diagrams (CL vs CD plots).
    
    This class provides methods for generating aerodynamic polar data
    by running the VLM solver at multiple angles of attack and
    collecting CL, CD, and CM coefficients.
    
    Attributes:
        solver_parameters: Base SolverParameters for configuration
        wing_geometry: Dictionary with wing geometry defaults
    """
    
    def __init__(self, solver_parameters: Optional[SolverParameters] = None):
        """
        Initialize the polar generator.
        
        Args:
            solver_parameters: Base SolverParameters for solver configuration
        """
        self.solver_parameters = solver_parameters if solver_parameters is not None else SolverParameters()
        self.wing_geometry: Dict[str, Any] = {}
    
    def _create_runner_for_aoa(
        self,
        angle_of_attack: float,
        wing_span: Optional[float] = None,
        root_chord: Optional[float] = None,
        tip_chord: Optional[float] = None,
        sweep_angle: Optional[float] = None,
        dihedral_angle: Optional[float] = None,
        num_panels: Optional[int] = None,
    ) -> SolverRunner:
        """
        Create a SolverRunner configured for a specific AoA.
        
        Args:
            angle_of_attack: Angle of attack in degrees
            wing_span: Wing span (ft)
            root_chord: Wing root chord (ft)
            tip_chord: Wing tip chord (ft)
            sweep_angle: Sweep angle (degrees)
            dihedral_angle: Dihedral angle (degrees)
            num_panels: Number of spanwise panels
            
        Returns:
            Configured SolverRunner instance
        """
        # Use provided values or defaults from solver_parameters
        params = SolverParameters(
            mode='steady',
            angle_of_attack=angle_of_attack,
            freestream_velocity=self.solver_parameters.freestream_velocity,
            wing_span=wing_span if wing_span is not None else self.solver_parameters.wing_span,
            root_chord=root_chord if root_chord is not None else self.solver_parameters.root_chord,
            tip_chord=tip_chord if tip_chord is not None else self.solver_parameters.tip_chord,
            sweep_angle=sweep_angle if sweep_angle is not None else self.solver_parameters.sweep_angle,
            dihedral_angle=dihedral_angle if dihedral_angle is not None else self.solver_parameters.dihedral_angle,
            num_spanwise_panels=num_panels if num_panels is not None else self.solver_parameters.num_spanwise_panels,
        )
        
        return SolverRunner(params)
    
    def generate_polar(
        self,
        aoa_range: List[float],
        wing_span: Optional[float] = None,
        root_chord: Optional[float] = None,
        tip_chord: Optional[float] = None,
        sweep_angle: Optional[float] = None,
        dihedral_angle: Optional[float] = None,
        num_panels: Optional[int] = None,
    ) -> PolarData:
        """
        Generate polar data by running solver at multiple AoA values.
        
        Args:
            aoa_range: List of angle of attack values (degrees)
            wing_span: Wing span (ft)
            root_chord: Wing root chord (ft)
            tip_chord: Wing tip chord (ft)
            sweep_angle: Sweep angle (degrees)
            dihedral_angle: Dihedral angle (degrees)
            num_panels: Number of spanwise panels
            
        Returns:
            PolarData object with CL vs CD data
        """
        aoa_values = []
        cl_values = []
        cd_values = []
        cm_values = []
        
        # Create runner with wing geometry
        runner = self._create_runner_for_aoa(
            0.0,  # Initial value, will be updated
            wing_span=wing_span,
            root_chord=root_chord,
            tip_chord=tip_chord,
            sweep_angle=sweep_angle,
            dihedral_angle=dihedral_angle,
            num_panels=num_panels,
        )
        
        # Store wing geometry
        self.wing_geometry = {
            'wing_span': runner.parameters.wing_span,
            'root_chord': runner.parameters.root_chord,
            'tip_chord': runner.parameters.tip_chord,
            'sweep_angle': runner.parameters.sweep_angle,
            'dihedral_angle': runner.parameters.dihedral_angle,
            'num_panels': runner.parameters.num_spanwise_panels,
        }
        
        # Run solver at each AoA
        for aoa in aoa_range:
            # Only update parameters that were explicitly provided (not None)
            update_kwargs = {'angle_of_attack': aoa}
            if wing_span is not None:
                update_kwargs['wing_span'] = wing_span
            if root_chord is not None:
                update_kwargs['root_chord'] = root_chord
            if tip_chord is not None:
                update_kwargs['tip_chord'] = tip_chord
            if sweep_angle is not None:
                update_kwargs['sweep_angle'] = sweep_angle
            if dihedral_angle is not None:
                update_kwargs['dihedral_angle'] = dihedral_angle
            if num_panels is not None:
                update_kwargs['num_spanwise_panels'] = num_panels
            
            runner.update_parameters(**update_kwargs)
            
            try:
                output = runner.run()
                
                if output.success:
                    aoa_values.append(aoa)
                    cl_values.append(output.lift_coefficient)
                    cd_values.append(output.drag_coefficient)
                    cm_values.append(output.moment_coefficient)
                else:
                    # Solver didn't converge - skip this point
                    print(f"Warning: Solver failed at AoA={aoa}°, skipping point")
                    
            except Exception as e:
                # Handle solver errors gracefully
                print(f"Warning: Error at AoA={aoa}°: {e}, skipping point")
        
        return PolarData(
            aoa_values=aoa_values,
            cl_values=cl_values,
            cd_values=cd_values,
            cm_values=cm_values,
            wing_geometry=self.wing_geometry.copy(),
            solver_parameters={
                'freestream_velocity': runner.parameters.freestream_velocity,
                'density': runner.parameters.density,
            }
        )
    
    def plot_polar(
        self,
        polar_data: PolarData,
        show: bool = True,
        ax: Optional[plt.Axes] = None,
        **kwargs
    ) -> plt.Axes:
        """
        Plot CL vs CD polar diagram.
        
        Args:
            polar_data: PolarData object with CL vs CD data
            show: Whether to display the plot
            ax: Matplotlib axes (creates new if None)
            **kwargs: Additional plot arguments
            
        Returns:
            Matplotlib axes object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 8))
        
        aoa = np.array(polar_data.aoa_values)
        cl = np.array(polar_data.cl_values)
        cd = np.array(polar_data.cd_values)
        
        # Get summary for title
        summary = polar_data.get_summary()
        
        # Plot CL vs CD
        color = kwargs.pop('color', 'b')
        linewidth = kwargs.pop('linewidth', 2)
        markersize = kwargs.pop('markersize', 8)
        marker = kwargs.pop('marker', 'o')
        
        ax.plot(cd, cl, color=color, linewidth=linewidth, 
                marker=marker, markersize=markersize, **kwargs)
        
        # Add AoA annotations
        for i, (cd_i, cl_i, aoa_i) in enumerate(zip(cd, cl, aoa)):
            ax.annotate(f'{aoa_i:.0f}°', (cd_i, cl_i), 
                       textcoords="offset points", xytext=(5, 5),
                       fontsize=9, alpha=0.7)
        
        # Add stall indication ifAoA range suggests stall
        if aoa[-1] > 10:
            # Find approximate stall point (where CL stops increasing)
            if len(cl) >= 3:
                for i in range(1, len(cl) - 1):
                    if cl[i] < cl[i-1] and cl[i] > cl[i+1]:
                        ax.axvline(cd[i], color='r', linestyle='--', 
                                  alpha=0.5, label='Stall region')
                        break
        
        ax.set_xlabel('Drag Coefficient (CD)')
        ax.set_ylabel('Lift Coefficient (CL)')
        ax.set_title(f'Polar Diagram (CL vs CD)\n'
                    f'Wing Span: {summary["aoa_min"]:.0f}° to {summary["aoa_max"]:.0f}°')
        ax.grid(True, alpha=0.3)
        
        # Add legend
        ax.legend(['CL vs CD'] + ([f'CL slope: {summary["cl_slope"]:.3f}/°'] 
                                  if summary['cl_slope'] > 0 else []))
        
        if show:
            plt.tight_layout()
            plt.show()
        
        return ax
    
    def plot_coefficient_sweeps(
        self,
        polar_data: PolarData,
        show: bool = True,
    ) -> Tuple[plt.Figure, List[plt.Axes]]:
        """
        Plot coefficient sweeps (CL vs AoA, CD vs AoA, CM vs AoA).
        
        Args:
            polar_data: PolarData object
            show: Whether to display the plot
            
        Returns:
            Tuple of (figure, list of axes)
        """
        aoa = np.array(polar_data.aoa_values)
        cl = np.array(polar_data.cl_values)
        cd = np.array(polar_data.cd_values)
        cm = np.array(polar_data.cm_values) if polar_data.cm_values else None
        
        fig, axes = plt.subplots(3, 1, figsize=(10, 12))
        
        # Plot CL vs AoA
        axes[0].plot(aoa, cl, 'b-', linewidth=2, marker='o', markersize=6)
        axes[0].set_xlabel('Angle of Attack (degrees)')
        axes[0].set_ylabel('Lift Coefficient (CL)')
        axes[0].set_title('Lift Coefficient vs Angle of Attack')
        axes[0].grid(True, alpha=0.3)
        
        # Plot CD vs AoA
        axes[1].plot(aoa, cd, 'r-', linewidth=2, marker='s', markersize=6)
        axes[1].set_xlabel('Angle of Attack (degrees)')
        axes[1].set_ylabel('Drag Coefficient (CD)')
        axes[1].set_title('Drag Coefficient vs Angle of Attack')
        axes[1].grid(True, alpha=0.3)
        
        # Plot CM vs AoA (if available)
        if cm is not None:
            axes[2].plot(aoa, cm, 'g-', linewidth=2, marker='^', markersize=6)
            axes[2].set_xlabel('Angle of Attack (degrees)')
            axes[2].set_ylabel('Moment Coefficient (CM)')
            axes[2].set_title('Moment Coefficient vs Angle of Attack')
            axes[2].grid(True, alpha=0.3)
        else:
            axes[2].text(0.5, 0.5, 'Moment coefficients not available',
                        ha='center', va='center', transform=axes[2].transAxes)
            axes[2].set_title('Moment Coefficient vs Angle of Attack')
        
        plt.tight_layout()
        
        if show:
            plt.show()
        
        return fig, axes
    
    def calculate_performance_metrics(
        self,
        polar_data: PolarData
    ) -> Dict[str, Any]:
        """
        Calculate aerodynamic performance metrics from polar data.
        
        Args:
            polar_data: PolarData object
            
        Returns:
            Dictionary with performance metrics
        """
        aoa = np.array(polar_data.aoa_values)
        cl = np.array(polar_data.cl_values)
        cd = np.array(polar_data.cd_values)
        
        metrics = {}
        
        # Find maximum CL/CD ratio
        # Handle edge case where CD values might be slightly negative (VLM numerical artifact)
        cd_safe = np.maximum(cd, 1e-6)  # Clamp minimum CD to avoid division issues
        cl_cd_ratios = cl / cd_safe
        max_efficiency_idx = np.argmax(cl_cd_ratios)
        max_efficiency = float(cl_cd_ratios[max_efficiency_idx])
        # Ensure max efficiency is non-negative (numerical artifact handling)
        metrics['max_lift_to_drag'] = max(0.0, max_efficiency)
        metrics['aoa_at_max_efficiency'] = float(aoa[max_efficiency_idx])
        metrics['cl_at_max_efficiency'] = float(cl[max_efficiency_idx])
        metrics['cd_at_max_efficiency'] = float(cd[max_efficiency_idx])
        
        # Find stall point (where CL starts decreasing)
        stall_aoa = None
        for i in range(1, len(cl)):
            if cl[i] < cl[i-1]:
                stall_aoa = float(aoa[i])
                break
        metrics['stall_angle_of_attack'] = stall_aoa
        
        # Linear region fit (low AoA)
        mask = (aoa >= -5) & (aoa <= 10)
        if np.sum(mask) >= 2:
            coeffs = np.polyfit(aoa[mask], cl[mask], 1)
            metrics['cl_slope_linear_region'] = float(coeffs[0])  # dCL/dAlpha per degree
            metrics['cl_intercept'] = float(coeffs[1])
        else:
            metrics['cl_slope_linear_region'] = 0.0
            metrics['cl_intercept'] = 0.0
        
        # Zero lift angle of attack (where CL=0)
        if len(cl) >= 2:
            # Find where CL crosses zero
            for i in range(len(cl) - 1):
                if (cl[i] <= 0 and cl[i+1] > 0) or (cl[i] >= 0 and cl[i+1] < 0):
                    # Linear interpolation
                    alpha_zl = aoa[i] + (0 - cl[i]) * (aoa[i+1] - aoa[i]) / (cl[i+1] - cl[i])
                    metrics['zero_lift_angle'] = float(alpha_zl)
                    break
            else:
                metrics['zero_lift_angle'] = None
        else:
            metrics['zero_lift_angle'] = None
        
        # Minimum drag
        min_cd_idx = np.argmin(cd)
        metrics['min_drag_coefficient'] = float(cd[min_cd_idx])
        metrics['aoa_at_min_drag'] = float(aoa[min_cd_idx])
        
        return metrics


def generate_polar_data(
    aoa_range: List[float],
    wing_span: float = 4.0,
    root_chord: float = 1.0,
    tip_chord: float = 1.0,
    sweep_angle: float = 0.0,
    dihedral_angle: float = 0.0,
    num_panels: int = 16,
    freestream_velocity: float = 10.0,
    density: float = 0.002377,
) -> PolarData:
    """
    Convenience function to generate polar data.
    
    Args:
        aoa_range: List of angle of attack values (degrees)
        wing_span: Wing span (ft)
        root_chord: Wing root chord (ft)
        tip_chord: Wing tip chord (ft)
        sweep_angle: Sweep angle (degrees)
        dihedral_angle: Dihedral angle (degrees)
        num_panels: Number of spanwise panels
        freestream_velocity: Freestream velocity (ft/s)
        density: Fluid density (slugs/ft^3)
        
    Returns:
        PolarData object with CL vs CD data
    """
    params = SolverParameters(
        mode='steady',
        angle_of_attack=0.0,
        freestream_velocity=freestream_velocity,
        density=density,
        wing_span=wing_span,
        root_chord=root_chord,
        tip_chord=tip_chord,
        sweep_angle=sweep_angle,
        dihedral_angle=dihedral_angle,
        num_spanwise_panels=num_panels,
    )
    
    generator = PolarGenerator(params)
    return generator.generate_polar(
        aoa_range=aoa_range,
        wing_span=wing_span,
        root_chord=root_chord,
        tip_chord=tip_chord,
        sweep_angle=sweep_angle,
        dihedral_angle=dihedral_angle,
        num_panels=num_panels,
    )


def export_polar_csv(
    polar_data: PolarData,
    filename: str,
    include_metrics: bool = True,
) -> str:
    """
    Export polar data to CSV file.
    
    Args:
        polar_data: PolarData object
        filename: Output filename
        include_metrics: Whether to include performance metrics
        
    Returns:
        Path to saved file
    """
    # Ensure directory exists
    filepath = Path(filename)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow(['Polar Diagram Export'])
        writer.writerow(['Generated by panel_solver.polar module'])
        writer.writerow([])
        
        # Wing geometry
        if polar_data.wing_geometry:
            writer.writerow(['WING GEOMETRY'])
            for key, value in polar_data.wing_geometry.items():
                writer.writerow([key, value])
            writer.writerow([])
        
        # Solver parameters
        if polar_data.solver_parameters:
            writer.writerow(['SOLVER PARAMETERS'])
            for key, value in polar_data.solver_parameters.items():
                writer.writerow([key, value])
            writer.writerow([])
        
        # Main data
        writer.writerow(['POLAR DATA'])
        writer.writerow(['Angle of Attack (deg)', 'Lift Coefficient (CL)', 
                        'Drag Coefficient (CD)', 'Moment Coefficient (CM)'])
        
        aoa = polar_data.aoa_values
        cl = polar_data.cl_values
        cd = polar_data.cd_values
        cm = polar_data.cm_values if polar_data.cm_values else [0.0] * len(aoa)
        
        for a, c_l, c_d, c_m in zip(aoa, cl, cd, cm):
            writer.writerow([f'{a:.4f}', f'{c_l:.6f}', f'{c_d:.6f}', f'{c_m:.6f}'])
        
        writer.writerow([])
        
        # Performance metrics if requested
        if include_metrics:
            writer.writerow(['PERFORMANCE METRICS'])
            generator = PolarGenerator()
            metrics = generator.calculate_performance_metrics(polar_data)
            
            for key, value in metrics.items():
                writer.writerow([key, value])
    
    return str(filepath)


def plot_polar_diagram(
    polar_data: PolarData,
    show: bool = True,
    ax: Optional[plt.Axes] = None,
    **kwargs
) -> plt.Axes:
    """
    Convenience function to plot polar diagram.
    
    Args:
        polar_data: PolarData object
        show: Whether to display the plot
        ax: Matplotlib axes (creates new if None)
        **kwargs: Additional plot arguments
        
    Returns:
        Matplotlib axes object
    """
    generator = PolarGenerator()
    return generator.plot_polar(polar_data, show=show, ax=ax, **kwargs)


def plot_coefficient_sweeps(
    polar_data: PolarData,
    show: bool = True,
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """
    Convenience function to plot coefficient sweeps.
    
    Args:
        polar_data: PolarData object
        show: Whether to display the plot
        
    Returns:
        Tuple of (figure, list of axes)
    """
    generator = PolarGenerator()
    return generator.plot_coefficient_sweeps(polar_data, show=show)
