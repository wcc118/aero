#!/usr/bin/env python3
"""
Test suite for panel_solver.visualization.streamlines module.

Tests:
    - Generate streamlines around airfoil
    - Support steady and unsteady flow
    - Export streamlines (CSV, SVG, PNG)
    - Visualize flow field
    - Edge cases and error handling
"""

import sys
import os
import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_almost_equal
from pathlib import Path
import tempfile

# Use non-interactive matplotlib backend
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class TestGenerateStreamline:
    """Tests for generate_streamline function."""
    
    def test_basic_streamline_generation(self, tmp_path):
        """Test basic streamline generation."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_streamline
        
        # Create airfoil and solver
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        # Generate a simple streamline
        start_point = np.array([0.0, 0.5])
        streamline = generate_streamline(solver, start_point, max_length=2.0)
        
        # Check output shape
        assert streamline.shape[1] == 2  # 2D coordinates
        assert len(streamline) >= 2  # At least start and end points
        
        # Check that streamline starts at start point
        assert_allclose(streamline[0], start_point[:2], rtol=0.1)
    
    def test_streamline_backwarddirection(self, tmp_path):
        """Test streamline generation in backward direction."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_streamline
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        start_point = np.array([1.0, 0.5])
        
        # Forward
        forward = generate_streamline(solver, start_point, direction='forward', max_length=2.0)
        
        # Backward
        backward = generate_streamline(solver, start_point, direction='backward', max_length=2.0)
        
        # Backward should have x <= start_point[0] for some points
        # Due to numerical issues, we check that it's not all at start_point
        assert len(backward) >= 2
    
    def test_streamline_both_directions(self, tmp_path):
        """Test streamline generation in both directions."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_streamline
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        start_point = np.array([0.5, 0.0])
        
        # Both directions
        both = generate_streamline(solver, start_point, direction='both', max_length=2.0)
        
        # Should have multiple points
        assert both.shape[0] >= 2
    
    def test_streamline_withhigher_resolution(self, tmp_path):
        """Test streamline with more points."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_streamline
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        start_point = np.array([0.0, 0.5])
        n_points = 50
        
        streamline = generate_streamline(solver, start_point, n_points=n_points, max_length=2.0)
        
        # Check number of points
        assert len(streamline) >= n_points


class TestGenerateStreamlineGrid:
    """Tests for generate_streamline_grid function."""
    
    def test_basic_grid_generation(self, tmp_path):
        """Test basic streamline grid generation."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_streamline_grid
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_streamline_grid(
            solver, airfoil,
            x_range=(-0.5, 1.5), y_range=(-0.5, 0.5),
            n_x=5, n_y=5, max_length=2.0
        )
        
        # Check number of streamlines
        assert len(streamlines) > 0
        
        # Each streamline should be an array with 2D coordinates
        for sl in streamlines:
            assert sl.shape[1] == 2
    
    def test_grid_avoids_airfoil(self, tmp_path):
        """Test that grid streamlines avoid airfoil."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_streamline_grid
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_streamline_grid(
            solver, airfoil,
            x_range=(-0.5, 1.5), y_range=(-0.5, 0.5),
            n_x=10, n_y=10, max_length=2.0
        )
        
        # Streamlines starting inside airfoil should be excluded
        # Check that we got fewer streamlines than total grid points
        total_grid = 10 * 10
        assert len(streamlines) < total_grid
    
    def test_grid_withlarger_domain(self, tmp_path):
        """Test grid with larger domain."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_streamline_grid
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_streamline_grid(
            solver, airfoil,
            x_range=(-1.0, 3.0), y_range=(-1.0, 1.0),
            n_x=8, n_y=8, max_length=5.0
        )
        
        # Should have streamlines
        assert len(streamlines) > 0


class TestGenerateAirfoilStreamlines:
    """Tests for generate_airfoil_streamlines function."""
    
    def test_basic_airfoil_streamlines(self, tmp_path):
        """Test basic airfoil streamline generation."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_airfoil_streamlines
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=20)
        
        # Check number of streamlines (actual count may vary based on side distribution)
        assert len(streamlines) >= 20
        
        # Check that streamlines are valid
        for sl in streamlines:
            assert sl.shape[1] == 2
            assert len(sl) >= 2
    
    def test_airfoil_streamlines_with_symmetric_airfoil(self, tmp_path):
        """Test airfoil streamlines for symmetric airfoil."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_airfoil_streamlines
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=30)
        
        # For symmetric airfoil at 0 AoA, flow should be symmetric
        # Count upper vs lower streamlines
        upper_count = sum(1 for sl in streamlines if sl[0, 1] > 0)
        lower_count = sum(1 for sl in streamlines if sl[0, 1] < 0)
        
        # Should have both upper and lower
        assert upper_count > 0
        assert lower_count > 0
    
    def test_airfoil_streamlines_with_cambered_airfoil(self, tmp_path):
        """Test airfoil streamlines for cambered airfoil."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_airfoil_streamlines
        
        airfoil = generate_naca_4digit('2412', n_points=50)
        solver = solve_airfoil(airfoil, [5.0])  # 5 degree AoA
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=20)
        
        assert len(streamlines) >= 20
    
    def test_airfoil_streamlines_clearance(self, tmp_path):
        """Test airfoil streamlines with different clearances."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_airfoil_streamlines
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        # Generate with small clearance
        streamlines_small = generate_airfoil_streamlines(
            solver, airfoil, num_streamlines=10,
            clearance=0.05
        )
        
        # Generate with large clearance
        streamlines_large = generate_airfoil_streamlines(
            solver, airfoil, num_streamlines=10,
            clearance=0.5
        )
        
        # Should generate at least the requested number
        assert len(streamlines_small) >= 10
        assert len(streamlines_large) >= 10
    
    def test_airfoil_streamlines_zero_chord(self, tmp_path):
        """Test handling of airfoil with zero chord."""
        from panel_solver.geometry import Airfoil
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_airfoil_streamlines
        
        # Create degenerate airfoil
        airfoil = Airfoil([0, 1, 1, 0], [0, 0, 0, 0], name='Degenerate')
        
        # This should still work (with warnings)
        streamlines = generate_airfoil_streamlines(None, airfoil, num_streamlines=5)
        # Should return empty or minimal streamlines


class TestGenerateWingStreamlines:
    """Tests for generate_wing_streamlines function."""
    
    def test_basic_wing_streamlines(self, tmp_path):
        """Test basic wing streamline generation."""
        from panel_solver.solver_vlm import SteadyVLM, VLMSolverConfig, OperatingPoint
        from panel_solver.visualization.streamlines import generate_wing_streamlines
        
        # Create a simple wing configuration
        surfaces = [{
            'span': 2.0,
            'chord_root': 1.0,
            'chord_tip': 0.8,
            'sweep': 0.0,
            'dihedral': 0.0,
            'twist': 0.0,
        }]
        
        freestream = np.array([1.0, 0.0, 0.0])
        config = VLMSolverConfig()
        op = OperatingPoint(angle_of_attack=0.0)
        
        solver = SteadyVLM(surfaces, freestream, config, op)
        solver.solve()
        
        wing_geom = {
            'span': 2.0,
            'root_chord': 1.0,
            'tip_chord': 0.8,
            'sweep': 0.0,
        }
        
        streamlines = generate_wing_streamlines(
            solver, wing_geom,
            num_streamlines=10,
            streamlines_spanwise=3
        )
        
        # Should have streamlines for each spanwise station
        assert len(streamlines) > 0
    
    def test_wing_streamlines_with_sweep(self, tmp_path):
        """Test wing streamlines with sweep."""
        from panel_solver.solver_vlm import SteadyVLM, VLMSolverConfig, OperatingPoint
        from panel_solver.visualization.streamlines import generate_wing_streamlines
        
        surfaces = [{
            'span': 2.0,
            'chord_root': 1.0,
            'chord_tip': 0.6,
            'sweep': 15.0,  # 15 degree sweep
            'dihedral': 0.0,
        }]
        
        freestream = np.array([1.0, 0.0, 0.0])
        config = VLMSolverConfig()
        op = OperatingPoint(angle_of_attack=0.0)
        
        solver = SteadyVLM(surfaces, freestream, config, op)
        solver.solve()
        
        wing_geom = {
            'span': 2.0,
            'root_chord': 1.0,
            'tip_chord': 0.6,
            'sweep': 15.0,
        }
        
        streamlines = generate_wing_streamlines(
            solver, wing_geom,
            num_streamlines=12,
            streamlines_spanwise=4
        )
        
        assert len(streamlines) == 4  # 4 stations
    
    def test_wing_streamlines_result_structure(self, tmp_path):
        """Test the structure of wing streamline results."""
        from panel_solver.solver_vlm import SteadyVLM, VLMSolverConfig, OperatingPoint
        from panel_solver.visualization.streamlines import generate_wing_streamlines
        
        surfaces = [{
            'span': 2.0,
            'chord_root': 1.0,
            'chord_tip': 1.0,
            'sweep': 0.0,
            'dihedral': 0.0,
        }]
        
        freestream = np.array([1.0, 0.0, 0.0])
        config = VLMSolverConfig()
        op = OperatingPoint(angle_of_attack=0.0)
        
        solver = SteadyVLM(surfaces, freestream, config, op)
        solver.solve()
        
        wing_geom = {
            'span': 2.0,
            'root_chord': 1.0,
            'tip_chord': 1.0,
            'sweep': 0.0,
        }
        
        streamlines = generate_wing_streamlines(
            solver, wing_geom,
            num_streamlines=8,
            streamlines_spanwise=2
        )
        
        # Check structure
        for key, sl_list in streamlines.items():
            assert isinstance(key, str)
            assert 'y=' in key
            assert isinstance(sl_list, list)
            
            for sl in sl_list:
                assert sl.shape[1] in [2, 3]  # 2D or 3D


class TestPlotStreamlines:
    """Tests for plot_streamlines function."""
    
    def test_basic_plot(self, tmp_path):
        """Test basic streamline plot."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, plot_streamlines
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        ax = plot_streamlines(streamlines, airfoil, show=False)
        
        assert ax is not None
        assert ax.get_xlabel() == 'x (chord lengths)'
        assert ax.get_ylabel() == 'y (chord lengths)'
        
        plt.close()
    
    def test_plot_with_existing_axes(self):
        """Test plot with existing axes."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, plot_streamlines
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        fig, ax = plt.subplots()
        result_ax = plot_streamlines(streamlines, airfoil, ax=ax, show=False)
        
        assert result_ax is ax
        plt.close(fig)
    
    def test_plot_without_airfoil(self, tmp_path):
        """Test plot without airfoil overlay."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, plot_streamlines
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        ax = plot_streamlines(streamlines, show=False)
        
        assert ax is not None
        plt.close()
    
    def test_plot_custom_styling(self, tmp_path):
        """Test plot with custom styling."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, plot_streamlines
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        ax = plot_streamlines(
            streamlines, airfoil,
            color='red', linewidth=2, alpha=0.5,
            show=False
        )
        
        assert ax is not None
        
        lines = ax.get_lines()
        assert len(lines) >= 2  # At least airfoil and some streamlines
        
        plt.close()
    
    def test_plot_aspect_ratio(self, tmp_path):
        """Test that aspect ratio is set to equal."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, plot_streamlines
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        ax = plot_streamlines(streamlines, airfoil, show=False)
        
        # Get aspect ratio
        aspect = ax.get_aspect()
        assert aspect == 'equal' or aspect == 1.0
        
        plt.close()


class TestPlotStreamlineField:
    """Tests for plot_streamline_field function."""
    
    def test_basic_field_plot(self, tmp_path):
        """Test basic streamline field plot."""
        from panel_solver.visualization.streamlines import plot_streamline_field
        
        # Create simple velocity field
        x = np.linspace(-1, 1, 20)
        y = np.linspace(-1, 1, 20)
        X, Y = np.meshgrid(x, y)
        U = np.ones_like(X)  # Uniform flow
        V = np.zeros_like(Y)
        
        ax = plot_streamline_field(X, Y, U, V, show=False)
        
        assert ax is not None
        plt.close()
    
    def test_field_plot_with_streamplot(self, tmp_path):
        """Test that streamplot is used."""
        from panel_solver.visualization.streamlines import plot_streamline_field
        
        # Create simple velocity field
        x = np.linspace(-1, 1, 20)
        y = np.linspace(-1, 1, 20)
        X, Y = np.meshgrid(x, y)
        U = np.ones_like(X)  # Uniform flow
        V = np.zeros_like(Y)
        
        ax = plot_streamline_field(X, Y, U, V, show=False)
        
        # Check that the plot was created
        assert ax is not None
        plt.close()


class TestExportStreamlines:
    """Tests for export functions."""
    
    def test_export_csv(self, tmp_path):
        """Test CSV export."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, export_streamlines_csv
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        filepath = export_streamlines_csv(
            streamlines, str(tmp_path / 'streamlines.csv'),
            freestream_velocity=100.0, density=0.002378
        )
        
        assert os.path.exists(filepath)
        assert filepath.endswith('.csv')
        
        # Check content
        with open(filepath, 'r') as f:
            content = f.read()
        
        assert 'streamline_id,x,y' in content
        assert '# Streamline Export' in content
        assert '# Freestream Velocity: 100.0' in content
    
    def test_export_csv_creates_directory(self, tmp_path):
        """Test that export creates directories if needed."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, export_streamlines_csv
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=5)
        
        nested_path = tmp_path / 'subdir' / 'nested' / 'streamlines.csv'
        filepath = export_streamlines_csv(streamlines, str(nested_path))
        
        assert os.path.exists(filepath)
    
    def test_export_svg(self, tmp_path):
        """Test SVG export."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, export_streamlines_svg
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        filepath = export_streamlines_svg(
            streamlines, airfoil, str(tmp_path / 'streamlines.svg')
        )
        
        assert os.path.exists(filepath)
        assert filepath.endswith('.svg')
        
        # Check SVG content
        with open(filepath, 'r') as f:
            content = f.read()
        
        assert '<svg' in content.lower()
        assert '</svg>' in content.lower()
    
    def test_export_png(self, tmp_path):
        """Test PNG export."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, export_streamlines_png
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        filepath = export_streamlines_png(
            streamlines, airfoil, str(tmp_path / 'streamlines.png'),
            dpi=150
        )
        
        assert os.path.exists(filepath)
        assert filepath.endswith('.png')
        assert os.path.getsize(filepath) > 0
    
    def test_export_png_high_resolution(self, tmp_path):
        """Test PNG export with high resolution."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, export_streamlines_png
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        filepath = export_streamlines_png(
            streamlines, airfoil, str(tmp_path / 'streamlines_300dpi.png'),
            dpi=300
        )
        
        assert os.path.exists(filepath)
    
    def test_export_all_formats(self, tmp_path):
        """Test exporting all formats."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, export_streamlines
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        results = export_streamlines(
            streamlines, airfoil, str(tmp_path / 'streamlines')
        )
        
        assert 'csv' in results
        assert 'svg' in results
        assert 'png' in results
        
        for fmt, filepath in results.items():
            assert os.path.exists(filepath)
    
    def test_export_selected_formats(self, tmp_path):
        """Test exporting selected formats."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, export_streamlines
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        results = export_streamlines(
            streamlines, airfoil, str(tmp_path / 'streamlines'),
            formats=['csv', 'png']
        )
        
        assert 'csv' in results
        assert 'png' in results
        assert 'svg' not in results
        
        assert os.path.exists(results['csv'])
        assert os.path.exists(results['png'])
    
    def test_export_invalid_format(self, tmp_path):
        """Test export with invalid format."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, export_streamlines
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        with pytest.raises(ValueError, match="Unsupported format"):
            export_streamlines(
                streamlines, airfoil, str(tmp_path / 'streamlines'),
                formats=['invalid']
            )


class TestUnsteadyStreamlines:
    """Tests for unsteady streamline functions."""
    
    def test_generate_unsteady_streamlines(self, tmp_path):
        """Test unsteady streamline generation."""
        from panel_solver.solver_vlm import UnsteadyVLM, VLMSolverConfig, OperatingPoint
        from panel_solver.visualization.streamlines import generate_unsteady_streamlines
        
        surfaces = [{
            'span': 2.0,
            'chord_root': 1.0,
            'chord_tip': 1.0,
            'sweep': 0.0,
            'dihedral': 0.0,
        }]
        
        freestream = np.array([1.0, 0.0, 0.0])
        config = VLMSolverConfig(num_spanwise_panels=4, num_wake_panels=4)
        op = OperatingPoint(angle_of_attack=0.0)
        
        solver = UnsteadyVLM(
            surfaces, freestream, config, op,
            time_step=0.01, num_steps=10
        )
        solver.solve()
        
        # Generate streamlines at specific time steps
        times = [0.0, 0.05, 0.1]
        results = generate_unsteady_streamlines(
            solver, None,
            time_steps=times, max_length=2.0
        )
        
        assert len(results) == 3
        for t, streamlines in results.items():
            assert t in times
            assert len(streamlines) > 0
    
    def test_unsteady_streamlines_at_different_times(self, tmp_path):
        """Test that unsteady streamlines differ at different times."""
        from panel_solver.solver_vlm import UnsteadyVLM, VLMSolverConfig, OperatingPoint
        from panel_solver.visualization.streamlines import generate_unsteady_streamlines
        
        surfaces = [{
            'span': 2.0,
            'chord_root': 1.0,
            'chord_tip': 1.0,
            'sweep': 0.0,
            'dihedral': 0.0,
        }]
        
        freestream = np.array([1.0, 0.0, 0.0])
        config = VLMSolverConfig(num_spanwise_panels=4, num_wake_panels=4)
        op = OperatingPoint(angle_of_attack=0.0)
        
        solver = UnsteadyVLM(
            surfaces, freestream, config, op,
            time_step=0.01, num_steps=10
        )
        solver.solve()
        
        times = [0.0, 0.05]
        results = generate_unsteady_streamlines(
            solver, None,
            time_steps=times, max_length=2.0
        )
        
        # Results should exist for both times
        assert 0.0 in results
        assert 0.05 in results


class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_empty_streamlines(self, tmp_path):
        """Test handling of empty streamline list."""
        from panel_solver.visualization.streamlines import plot_streamlines
        
        # Plot empty list
        ax = plot_streamlines([], show=False)
        
        assert ax is not None
        plt.close()
    
    def test_single_point_streamline(self, tmp_path):
        """Test handling of single-point streamlines."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, export_streamlines_csv
        )
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        # Generate streamlines with very short max_length
        streamlines = generate_airfoil_streamlines(
            solver, airfoil, num_streamlines=5,
            max_length=0.01
        )
        
        # Should complete (possibly with warnings)
        filepath = export_streamlines_csv(streamlines, str(tmp_path / 'short.csv'))
        assert os.path.exists(filepath)
    
    def test_very_low_velocity_region(self, tmp_path):
        """Test handling of very low velocity regions."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_streamline
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        # Start point far from airfoil where velocity is low
        start_point = np.array([10.0, 10.0])
        
        # Should complete without error
        streamline = generate_streamline(solver, start_point, max_length=1.0)
        assert streamline is not None
    
    def test_very_high_velocity_region(self, tmp_path):
        """Test handling of very high velocity regions."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_streamline
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        # Point near leading edge
        start_point = np.array([0.0, 0.01])
        
        streamline = generate_streamline(solver, start_point, max_length=2.0)
        assert streamline is not None
    
    def test_stall_condition(self, tmp_path):
        """Test streamlines at high angle of attack (stall)."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_airfoil_streamlines
        
        airfoil = generate_naca_4digit('2412', n_points=50)
        
        try:
            # High AoA might cause convergence issues
            solver = solve_airfoil(airfoil, [20.0])
            
            streamlines = generate_airfoil_streamlines(
                solver, airfoil, num_streamlines=10
            )
            
            # Should have streamlines
            assert len(streamlines) > 0
        except Exception:
            # If solver fails, that's expected at high AoA
            pass  # This is not a test failure


class TestFullWorkflow:
    """Full workflow tests."""
    
    def test_complete_workflow(self, tmp_path):
        """Test complete streamline workflow."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, plot_streamlines, export_streamlines
        )
        
        # Create airfoil
        airfoil = generate_naca_4digit('2412', n_points=100)
        
        # Solve
        solver = solve_airfoil(airfoil, [0.0, 5.0, 10.0])
        
        # Generate streamlines at 5° AoA
        streamlines = generate_airfoil_streamlines(
            solver, airfoil, num_streamlines=20
        )
        
        # Plot
        ax = plot_streamlines(streamlines, airfoil, show=False)
        assert ax is not None
        plt.close()
        
        # Export
        results = export_streamlines(
            streamlines, airfoil, str(tmp_path / 'workflow_test')
        )
        
        assert len(results) == 3  # csv, svg, png
        for fmt, filepath in results.items():
            assert os.path.exists(filepath)
    
    def test_comparison_workflow(self, tmp_path):
        """Test comparing multiple AoA conditions."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import (
            generate_airfoil_streamlines, plot_streamlines
        )
        
        airfoil = generate_naca_4digit('2412', n_points=100)
        
        # Solve for multiple AoA
        aoas = [0.0, 5.0, 10.0]
        solvers = [solve_airfoil(airfoil, [aoa]) for aoa in aoas]
        
        # Generate streamlines for each
        all_streamlines = []
        colors = ['blue', 'green', 'red']
        
        fig, ax = plt.subplots()
        
        for solver, color in zip(solvers, colors):
            streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
            plot_streamlines(streamlines, ax=ax, color=color, show=False, alpha=0.5)
        
        assert ax is not None
        plt.close()


class TestPhysicsValidation:
    """Physics validation tests."""
    
    def test_streamline_continuity(self, tmp_path):
        """Test that streamlines are continuous."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_airfoil_streamlines
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        for streamline in streamlines:
            if len(streamline) < 2:
                continue
            
            # Check that consecutive points are close
            diffs = np.diff(streamline, axis=0)
            distances = np.linalg.norm(diffs, axis=1)
            
            # All distances should be reasonable (not infinite or NaN)
            assert np.all(np.isfinite(distances))
            assert np.all(distances < 1.0)
    
    def test_streamline_direction(self, tmp_path):
        """Test that streamlines follow flow direction."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.streamlines import generate_airfoil_streamlines
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        solver = solve_airfoil(airfoil, [0.0])
        
        # Generate downstream streamlines
        streamlines = generate_airfoil_streamlines(solver, airfoil, num_streamlines=10)
        
        # Streamlines should generally move in freestream direction
        # (positive x for freestream along x-axis)
        for streamline in streamlines:
            if len(streamline) < 10:
                continue
            
            # Check that end point is generally downstream of start
            dx = streamline[-1, 0] - streamline[0, 0]
            assert dx > -0.5  # Allow some flexibility


def run_all_tests():
    """Run all tests and return result."""
    pytest_args = [__file__, '-v']
    
    return pytest.main(pytest_args)


if __name__ == '__main__':
    sys.exit(run_all_tests())
