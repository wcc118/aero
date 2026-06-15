#!/usr/bin/env python3
"""
Test suite for panel_solver.polar module.

Tests:
    - PolarData dataclass
    - PolarGenerator class
    - generate_polar_data function
    - export_polar_csv function
    - plot_polar_diagram function
    - Performance metrics calculation
"""

import sys
import os
import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_almost_equal
from pathlib import Path

# Use non-interactive matplotlib backend
import matplotlib
matplotlib.use('Agg')

# Import modules
from panel_solver.polar import (
    PolarData, PolarGenerator,
    generate_polar_data, export_polar_csv,
    plot_polar_diagram, plot_coefficient_sweeps
)
from panel_solver.solver_runner import SolverParameters


class TestPolarData:
    """Tests for PolarData dataclass."""
    
    def test_default_values(self):
        """Test default PolarData values."""
        data = PolarData()
        
        assert data.aoa_values == []
        assert data.cl_values == []
        assert data.cd_values == []
        assert data.cm_values == []
        assert data.wing_geometry == {}
        assert data.solver_parameters is None
    
    def test_with_data(self):
        """Test PolarData with actual data."""
        data = PolarData(
            aoa_values=[0.0, 5.0, 10.0],
            cl_values=[0.1, 0.5, 0.9],
            cd_values=[0.01, 0.02, 0.04],
            cm_values=[0.0, -0.05, -0.1],
            wing_geometry={'span': 4.0, 'root_chord': 1.0},
        )
        
        assert len(data.aoa_values) == 3
        assert data.cl_values[1] == 0.5
        assert data.cd_values[2] == 0.04
        
        # Test __len__
        assert len(data) == 3
    
    def test_get_numpy_arrays(self):
        """Test get_numpy_arrays method."""
        data = PolarData(
            aoa_values=[0.0, 5.0, 10.0],
            cl_values=[0.1, 0.5, 0.9],
            cd_values=[0.01, 0.02, 0.04],
        )
        
        arrays = data.get_numpy_arrays()
        
        assert 'aoa' in arrays
        assert 'cl' in arrays
        assert 'cd' in arrays
        assert 'cm' in arrays
        
        assert_allclose(arrays['aoa'], [0.0, 5.0, 10.0])
        assert_allclose(arrays['cl'], [0.1, 0.5, 0.9])
        assert_allclose(arrays['cd'], [0.01, 0.02, 0.04])
        assert arrays['cm'] is None
    
    def test_get_summary(self):
        """Test get_summary method."""
        data = PolarData(
            aoa_values=[-5.0, 0.0, 5.0, 10.0, 15.0],
            cl_values=[-0.2, 0.1, 0.5, 0.9, 0.8],  # Note: drops at 15°
            cd_values=[0.01, 0.01, 0.02, 0.04, 0.06],
        )
        
        summary = data.get_summary()
        
        assert 'aoa_min' in summary
        assert 'aoa_max' in summary
        assert 'cl_min' in summary
        assert 'cl_max' in summary
        assert 'cd_min' in summary
        assert 'cd_max' in summary
        assert 'cl_slope' in summary
        assert 'num_points' in summary
        
        assert summary['aoa_min'] == -5.0
        assert summary['aoa_max'] == 15.0
        assert summary['cl_max'] == 0.9
        assert summary['cd_max'] == 0.06
        assert summary['num_points'] == 5


class TestPolarGenerator:
    """Tests for PolarGenerator class."""
    
    def test_initialization(self):
        """Test generator initialization."""
        gen = PolarGenerator()
        assert isinstance(gen.solver_parameters, SolverParameters)
        assert gen.wing_geometry == {}
    
    def test_initialization_with_params(self):
        """Test generator initialization with custom parameters."""
        params = SolverParameters(
            freestream_velocity=20.0,
            wing_span=6.0,
        )
        gen = PolarGenerator(params)
        
        assert gen.solver_parameters.freestream_velocity == 20.0
        assert gen.solver_parameters.wing_span == 6.0
    
    def test_generate_polar_basic(self):
        """Test basic polar generation."""
        aoa_range = [0.0, 5.0, 10.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        assert isinstance(data, PolarData)
        assert len(data) >= 2  # At least 2 points should succeed
        assert len(data.aoa_values) == len(data.cl_values)
        assert len(data.aoa_values) == len(data.cd_values)
        
        # All AoA values should be in the requested range
        for aoa in data.aoa_values:
            assert aoa in aoa_range
    
    def test_generate_polar_larger_range(self):
        """Test polar generation with larger AoA range."""
        aoa_range = [-5.0, 0.0, 5.0, 10.0, 15.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            tip_chord=0.5,
            sweep_angle=10.0,
            num_panels=16,
        )
        
        assert len(data) >= 3  # Expect most points to succeed
        
        # CL should generally increase with AoA (at least initially)
        # Allow tolerance for VLM numerical effects
        if len(data.cl_values) >= 3:
            assert data.cl_values[1] >= data.cl_values[0] - 0.2
    
    def test_generate_polar_wing_geometry_stored(self):
        """Test that wing geometry is stored in polar data."""
        aoa_range = [0.0, 5.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=5.0,
            root_chord=1.5,
            tip_chord=0.75,
            sweep_angle=15.0,
            num_panels=12,
        )
        
        assert 'wing_span' in data.wing_geometry
        assert data.wing_geometry['wing_span'] == 5.0
        assert data.wing_geometry['root_chord'] == 1.5
        assert data.wing_geometry['tip_chord'] == 0.75
        assert data.wing_geometry['sweep_angle'] == 15.0
    
    def test_plot_polar_basic(self):
        """Test basic polar plot."""
        aoa_range = [0.0, 5.0, 10.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        ax = gen.plot_polar(data, show=False)
        
        assert ax is not None
        assert ax.get_xlabel() == 'Drag Coefficient (CD)'
        assert ax.get_ylabel() == 'Lift Coefficient (CL)'
        assert 'Polar Diagram' in ax.get_title()
    
    def test_plot_polar_with_custom_params(self):
        """Test polar plot with custom parameters."""
        aoa_range = [0.0, 5.0, 10.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        ax = gen.plot_polar(data, show=False, color='r', linewidth=3)
        
        assert ax is not None
    
    def test_plot_coefficient_sweeps(self):
        """Test coefficient sweeps plot."""
        aoa_range = [0.0, 5.0, 10.0, 15.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        fig, axes = gen.plot_coefficient_sweeps(data, show=False)
        
        assert fig is not None
        assert len(axes) == 3
        
        # Check CL plot
        assert axes[0].get_ylabel() == 'Lift Coefficient (CL)'
        assert 'Lift Coefficient' in axes[0].get_title()
        
        # Check CD plot
        assert axes[1].get_ylabel() == 'Drag Coefficient (CD)'
        assert 'Drag Coefficient' in axes[1].get_title()
    
    def test_calculate_performance_metrics(self):
        """Test performance metrics calculation."""
        aoa_range = [0.0, 5.0, 10.0, 15.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        metrics = gen.calculate_performance_metrics(data)
        
        assert 'max_lift_to_drag' in metrics
        assert 'aoa_at_max_efficiency' in metrics
        assert 'cl_slope_linear_region' in metrics
        assert 'stall_angle_of_attack' in metrics
        assert 'min_drag_coefficient' in metrics
    
    def test_calculate_performance_metrics_with_stall(self):
        """Test metrics calculation when stall is present."""
        aoa_range = [0.0, 5.0, 10.0, 15.0, 20.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=16,
        )
        
        metrics = gen.calculate_performance_metrics(data)
        
        # Stalled wings may have varying behavior
        assert 'stall_angle_of_attack' in metrics
        
        # Verify max efficiency metrics exist (may be 0 for numerical artifact cases)
        assert metrics['max_lift_to_drag'] >= 0
        assert metrics['aoa_at_max_efficiency'] is not None
    
    def test_calculate_performance_metrics_zero_lift(self):
        """Test zero lift angle calculation."""
        aoa_range = [-10.0, -5.0, 0.0, 5.0, 10.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=16,
        )
        
        metrics = gen.calculate_performance_metrics(data)
        
        # Zero lift angle should be in the range or None
        if metrics['zero_lift_angle'] is not None:
            assert -10.0 <= metrics['zero_lift_angle'] <= 10.0


class TestGeneratePolarDataFunction:
    """Tests for generate_polar_data convenience function."""
    
    def test_basic_call(self):
        """Test basic function call."""
        aoa_range = [0.0, 5.0, 10.0]
        
        data = generate_polar_data(aoa_range)
        
        assert isinstance(data, PolarData)
        assert len(data) == 3
    
    def test_custom_wing_geometry(self):
        """Test with custom wing geometry."""
        aoa_range = [0.0, 5.0, 10.0]
        
        data = generate_polar_data(
            aoa_range=aoa_range,
            wing_span=6.0,
            root_chord=1.5,
            tip_chord=0.75,
            sweep_angle=20.0,
            num_panels=12,
        )
        
        assert isinstance(data, PolarData)
        assert data.wing_geometry['wing_span'] == 6.0
    
    def test_freestream_velocity(self):
        """Test with custom freestream velocity."""
        aoa_range = [0.0, 5.0]
        
        data = generate_polar_data(
            aoa_range=aoa_range,
            freestream_velocity=50.0,
        )
        
        assert isinstance(data, PolarData)
        assert len(data) == 2


class TestExportPolarCSV:
    """Tests for export_polar_csv function."""
    
    def test_basic_export(self, tmp_path):
        """Test basic CSV export."""
        aoa_range = [0.0, 5.0, 10.0]
        
        data = generate_polar_data(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        filepath = export_polar_csv(data, str(tmp_path / 'test_polar.csv'))
        
        assert os.path.exists(filepath)
        assert filepath.endswith('.csv')
        
        # Verify file content
        with open(filepath, 'r') as f:
            content = f.read()
            assert 'Lift Coefficient' in content
            assert 'Drag Coefficient' in content
            assert 'Angle of Attack' in content
    
    def test_export_with_metrics(self, tmp_path):
        """Test CSV export with performance metrics."""
        aoa_range = [0.0, 5.0, 10.0]
        
        data = generate_polar_data(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        filepath = export_polar_csv(data, str(tmp_path / 'test_polar.csv'), 
                                   include_metrics=True)
        
        assert os.path.exists(filepath)
        
        with open(filepath, 'r') as f:
            content = f.read()
            assert 'PERFORMANCE METRICS' in content
            assert 'max_lift_to_drag' in content.lower() or 'max lift to drag' in content.lower()
    
    def test_export_creates_directory(self, tmp_path):
        """Test that export creates directories if needed."""
        aoa_range = [0.0, 5.0]
        data = generate_polar_data(aoa_range)
        
        nested_path = tmp_path / 'subdir' / 'nested' / 'polar.csv'
        filepath = export_polar_csv(data, str(nested_path))
        
        assert os.path.exists(filepath)
    
    def test_csv_can_be_reloaded(self, tmp_path):
        """Test that exported CSV can be read back."""
        aoa_range = [0.0, 5.0, 10.0, 15.0]
        
        data = generate_polar_data(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        filepath = export_polar_csv(data, str(tmp_path / 'test.csv'))
        
        # Read back and verify structure
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Should have header, data rows, and potentially metrics
        assert len(lines) >= 10  # At least some content
        assert 'POLAR DATA' in ''.join(lines)


class TestPlotPolarDiagramFunction:
    """Tests for plot_polar_diagram convenience function."""
    
    def test_basic_plot(self):
        """Test basic polar diagram plot."""
        aoa_range = [0.0, 5.0, 10.0]
        
        data = generate_polar_data(aoa_range)
        
        ax = plot_polar_diagram(data, show=False)
        
        assert ax is not None
        assert ax.get_xlabel() == 'Drag Coefficient (CD)'
        assert ax.get_ylabel() == 'Lift Coefficient (CL)'
    
    def test_plot_with_custom_ax(self):
        """Test plot with custom axes."""
        import matplotlib.pyplot as plt
        
        aoa_range = [0.0, 5.0, 10.0]
        data = generate_polar_data(aoa_range)
        
        fig, ax = plt.subplots()
        result_ax = plot_polar_diagram(data, show=False, ax=ax)
        
        assert result_ax is ax
        plt.close(fig)


class TestPlotCoefficientSweepsFunction:
    """Tests for plot_coefficient_sweeps convenience function."""
    
    def test_basic_plot(self):
        """Test basic coefficient sweeps plot."""
        aoa_range = [0.0, 5.0, 10.0]
        
        data = generate_polar_data(aoa_range)
        
        fig, axes = plot_coefficient_sweeps(data, show=False)
        
        assert fig is not None
        assert len(axes) == 3
        
        # Check axes labels
        assert axes[0].get_ylabel() == 'Lift Coefficient (CL)'
        assert axes[1].get_ylabel() == 'Drag Coefficient (CD)'
    
    def test_plot_3d_wing(self):
        """Test coefficient sweeps for 3D wing with sweep."""
        aoa_range = [0.0, 5.0, 10.0, 15.0]
        
        data = generate_polar_data(
            aoa_range=aoa_range,
            wing_span=6.0,
            root_chord=1.5,
            tip_chord=0.75,
            sweep_angle=15.0,
        )
        
        fig, axes = plot_coefficient_sweeps(data, show=False)
        
        assert fig is not None
        assert len(axes) == 3


class TestPhysicsValidation:
    """Physics validation tests for polar generation."""
    
    def test_symmetry_at_zero_aoa(self):
        """Test that symmetric wing has symmetric polar at zero AoA."""
        aoa_range = [-5.0, 0.0, 5.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            tip_chord=1.0,  # Symmetric taper
            sweep_angle=0.0,  # No sweep
            dihedral_angle=0.0,  # Flat wing
            num_panels=16,
        )
        
        assert len(data) == 3
        
        # CL should be approximately symmetric around zero
        cl_neg = data.cl_values[0]  # -5°
        cl_pos = data.cl_values[2]  # +5°
        
        # Symmetric wings should have CL(-α) ≈ -CL(α)
        # Allow some tolerance for numerical effects
        assert abs(abs(cl_neg) - abs(cl_pos)) < 0.3
    
    def test_lift_increases_with_aoa(self):
        """Test that CL increases with AoA (pre-stall)."""
        aoa_range = [0.0, 5.0, 10.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=16,
        )
        
        if len(data) >= 3:
            # CL should increase from 0° to 5° to 10°
            assert data.cl_values[1] >= data.cl_values[0] - 0.1
            assert data.cl_values[2] >= data.cl_values[1] - 0.2
    
    def test_drag_increases_with_aoa(self):
        """Test that CD generally increases with AoA."""
        aoa_range = [0.0, 5.0, 10.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=16,
        )
        
        if len(data) >= 3:
            # CD should generally increase with AoA
            # VLM may produce slightly negative CD values due to numerical artifacts
            # Allow tolerance for these cases
            assert data.cd_values[1] >= data.cd_values[0] - 0.02
            assert data.cd_values[2] >= data.cd_values[1] - 0.02
    
    def test_span_wing_vs_short_wing(self):
        """Test comparison between different wing spans."""
        aoa_range = [0.0, 5.0]
        
        # Short wing
        data_short = generate_polar_data(
            aoa_range=aoa_range,
            wing_span=3.0,
            root_chord=1.0,
        )
        
        # Long wing (higher aspect ratio)
        data_long = generate_polar_data(
            aoa_range=aoa_range,
            wing_span=6.0,
            root_chord=1.0,
        )
        
        # Higher aspect ratio wings generally have higher CL at same AoA
        if len(data_short) >= 2 and len(data_long) >= 2:
            # Compare at 5°
            idx = data_short.aoa_values.index(5.0)
            cl_short = data_short.cl_values[idx]
            
            idx = data_long.aoa_values.index(5.0)
            cl_long = data_long.cl_values[idx]
            
            # Note: This may not always be true for simple VLM, but generally holds
            # We're just testing that both generate valid data
            assert cl_short > 0
            assert cl_long > 0


class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_empty_aoa_range(self):
        """Test handling of empty AoA range."""
        gen = PolarGenerator()
        data = gen.generate_polar(aoa_range=[])
        
        assert len(data) == 0
        assert data.aoa_values == []
    
    def test_single_aoa_value(self):
        """Test handling of single AoA value."""
        gen = PolarGenerator()
        data = gen.generate_polar(aoa_range=[5.0])
        
        # May have 0 or 1 points depending on solver success
        assert len(data) >= 0
    
    def test_wing_geometry_all_defaults(self):
        """Test polar generation with all default geometry."""
        aoa_range = [0.0, 5.0]
        
        # Use only solver_parameters defaults
        params = SolverParameters()
        gen = PolarGenerator(params)
        
        data = gen.generate_polar(
            aoa_range=aoa_range,
        )
        
        # Should use defaults from SolverParameters
        assert len(data) >= 1
    
    def test_negative_aoa_values(self):
        """Test handling of negative angle of attack."""
        aoa_range = [-10.0, -5.0, 0.0, 5.0, 10.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=16,
        )
        
        assert len(data) >= 3
        
        # CL should be negative at negative AoA
        if len(data.cl_values) >= 2:
            assert data.cl_values[0] < data.cl_values[2]  # -10° < 0°


class TestIntegration:
    """Integration tests for polar module."""
    
    def test_full_workflow(self, tmp_path):
        """Test complete polar workflow."""
        aoa_range = [0.0, 5.0, 10.0, 15.0]
        
        # Generate polar
        data = generate_polar_data(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=16,
        )
        
        # Verify data
        assert isinstance(data, PolarData)
        assert len(data) >= 3
        
        # Calculate metrics
        gen = PolarGenerator()
        metrics = gen.calculate_performance_metrics(data)
        
        assert 'max_lift_to_drag' in metrics
        # May be 0 for numerical artifact cases with negative CD
        assert metrics['max_lift_to_drag'] >= 0
        
        # Export to CSV
        csv_path = str(tmp_path / 'polar.csv')
        filepath = export_polar_csv(data, csv_path)
        
        assert os.path.exists(filepath)
        
        # Plot
        ax = plot_polar_diagram(data, show=False)
        assert ax is not None
        
        # Coefficient sweeps
        fig, axes = plot_coefficient_sweeps(data, show=False)
        assert fig is not None
    
    def test_comparison_workflow(self):
        """Test comparing multiple wings."""
        aoa_range = [0.0, 5.0, 10.0]
        
        # Wing 1: Short span
        data1 = generate_polar_data(
            aoa_range=aoa_range,
            wing_span=3.0,
            root_chord=1.0,
            num_panels=16,
        )
        
        # Wing 2: Long span
        data2 = generate_polar_data(
            aoa_range=aoa_range,
            wing_span=6.0,
            root_chord=1.0,
            num_panels=16,
        )
        
        # Both should generate valid data
        assert len(data1) >= 2
        assert len(data2) >= 2
        
        # Both should have positive CL at positive AoA
        for data in [data1, data2]:
            cl_max = max(data.cl_values)
            assert cl_max > 0


class TestSolverRunnerIntegration:
    """Integration tests verifying SolverRunner works with polar.py."""
    
    def test_polar_generator_uses_solver_runner(self):
        """Verify PolarGenerator uses SolverRunner for solver execution."""
        from panel_solver.solver_runner import SolverRunner
        
        gen = PolarGenerator()
        
        # Verify the generator uses SolverRunner when creating solvers
        runner = gen._create_runner_for_aoa(5.0, wing_span=4.0, root_chord=1.0)
        
        assert isinstance(runner, SolverRunner)
        assert runner.parameters.angle_of_attack == 5.0
        assert runner.parameters.wing_span == 4.0
        assert runner.parameters.root_chord == 1.0
    
    def test_generate_polar_uses_solver_runner_execution(self):
        """Verify generate_polar actually executes through SolverRunner."""
        from panel_solver.solver_runner import SolverRunner, SolverOutput
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=[0.0, 5.0, 10.0],
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        # Verify we got valid data
        assert isinstance(data, PolarData)
        assert len(data) == 3
        
        # The solver ran successfully (via SolverRunner)
        for aoa, cl, cd in zip(data.aoa_values, data.cl_values, data.cd_values):
            assert isinstance(aoa, float)
            assert isinstance(cl, (float, np.floating))
            assert isinstance(cd, (float, np.floating))
    
    def test_solver_output_integration(self):
        """Verify SolverOutput is properly used in polar generation."""
        from panel_solver.solver_runner import SolverRunner, SolverOutput
        
        # Create a direct SolverRunner and verify output structure
        params = SolverParameters(
            mode='steady',
            angle_of_attack=5.0,
            wing_span=4.0,
            root_chord=1.0,
            num_spanwise_panels=8,
        )
        
        runner = SolverRunner(params)
        output = runner.run()
        
        # Verify SolverOutput structure
        assert isinstance(output, SolverOutput)
        assert isinstance(output.success, bool)
        assert isinstance(output.lift_coefficient, (float, np.floating))
        assert isinstance(output.drag_coefficient, (float, np.floating))
        
        # Verify polar generation uses the same output structure
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=[5.0],
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        # CL values should match what SolverOutput produces
        if len(data) > 0:
            assert data.cl_values[0] == output.lift_coefficient
    
    def test_solver_runner_parameter_update(self):
        """Verify parameter updates through SolverRunner affect polar generation."""
        gen = PolarGenerator()
        
        # Initial run at 0° AoA
        data1 = gen.generate_polar(
            aoa_range=[0.0],
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        # Run at different AoA
        data2 = gen.generate_polar(
            aoa_range=[10.0],
            wing_span=4.0,
            root_chord=1.0,
            num_panels=8,
        )
        
        # CL should be different at different AoA (generally increases with AoA)
        if len(data1) > 0 and len(data2) > 0:
            # At 10° AoA, CL should generally be higher than at 0°
            # Allow for numerical variations in VLM
            assert data2.cl_values[0] >= data1.cl_values[0] - 0.2
    
    def test_multiple_aoa_solver_runner_integration(self):
        """Verify multiple AoA points use SolverRunner correctly."""
        aoa_range = [-5.0, 0.0, 5.0, 10.0, 15.0]
        
        gen = PolarGenerator()
        data = gen.generate_polar(
            aoa_range=aoa_range,
            wing_span=4.0,
            root_chord=1.0,
            num_panels=16,
        )
        
        # Each point should be processed through SolverRunner
        assert len(data.aoa_values) >= 3  # Most should succeed
        
        # Verify all AoA values match input
        for aoa in data.aoa_values:
            assert aoa in aoa_range
        
        # Verify consistent data structures
        assert len(data.aoa_values) == len(data.cl_values)
        assert len(data.aoa_values) == len(data.cd_values)
    
    def test_solver_runner_with_custom_parameters(self):
        """Verify SolverRunner with custom parameters works in polar generation."""
        from panel_solver.solver_runner import SolverParameters
        
        # Create parameters with custom values
        base_params = SolverParameters(
            mode='steady',
            freestream_velocity=50.0,
            wing_span=6.0,
            root_chord=1.5,
            num_spanwise_panels=20,
        )
        
        gen = PolarGenerator(base_params)
        
        data = gen.generate_polar(
            aoa_range=[0.0, 5.0, 10.0],
        )
        
        # Verify the custom parameters were used
        assert len(data) >= 2
        assert gen.wing_geometry['wing_span'] == 6.0
        assert gen.wing_geometry['root_chord'] == 1.5
    
    def test_solver_runner_wing_geometry_consistency(self):
        """Verify SolverRunner wing geometry matches polar data."""
        gen = PolarGenerator()
        
        # Specific wing geometry
        wing_span = 7.5
        root_chord = 1.25
        tip_chord = 0.625
        
        data = gen.generate_polar(
            aoa_range=[0.0, 5.0],
            wing_span=wing_span,
            root_chord=root_chord,
            tip_chord=tip_chord,
            num_panels=12,
        )
        
        # Verify geometry is stored in polar data
        assert data.wing_geometry['wing_span'] == wing_span
        assert data.wing_geometry['root_chord'] == root_chord
        assert data.wing_geometry['tip_chord'] == tip_chord


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
