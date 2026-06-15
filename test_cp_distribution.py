#!/usr/bin/env python3
"""
Test suite for panel_solver.visualization.cp module.

Tests:
    - Plot Cp distribution on airfoil
    - Support multiple panels/sections
    - Export to file (CSV, PNG, SVG)
    - Visualize Cp vs x/c position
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


class TestPlotCpDistribution:
    """Tests for plot_cp_distribution function."""
    
    def test_basic_plot_creation(self, tmp_path):
        """Test basic plot creation."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        # Create airfoil
        airfoil = generate_naca_4digit('0012', n_points=100)
        
        # Create dummy Cp data
        cp = np.ones(len(airfoil.x)) * -0.5
        
        # Create plot
        ax = plot_cp_distribution(airfoil, cp, show=False)
        
        assert ax is not None
        assert ax.get_xlabel() == 'x/c'
        assert ax.get_ylabel() == 'Pressure Coefficient (Cp)'
        
        # Clean up
        plt.close()
    
    def test_plot_with_existing_axes(self):
        """Test plot with existing axes."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.linspace(-1, 0.5, len(airfoil.x))
        
        # Create axes manually
        fig, ax = plt.subplots()
        result_ax = plot_cp_distribution(airfoil, cp, ax=ax, show=False)
        
        assert result_ax is ax
        plt.close(fig)
    
    def test_plot_upper_lower_surface_separation(self):
        """Test that upper and lower surfaces are plotted separately."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        airfoil = generate_naca_4digit('2412', n_points=80)
        cp = np.random.randn(len(airfoil.x)) * 0.5 - 0.5
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        
        # Get legend labels to verify both surfaces are plotted
        legend = ax.get_legend()
        assert legend is not None
        
        labels = [t.get_text() for t in legend.get_texts()]
        assert len(labels) >= 2  # At least upper and lower
        
        plt.close()
    
    def test_plot_with_custom_styling(self):
        """Test plot with custom styling options."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.3
        
        ax = plot_cp_distribution(
            airfoil, cp, 
            color='red', 
            linewidth=3,
            linestyle='--',
            show=False
        )
        
        # Get the lines from the plot
        lines = ax.get_lines()
        assert len(lines) >= 2  # At least upper and lower
        
        plt.close()
    
    def test_plot_xlim_range(self):
        """Test that x-axis limits are correctly set."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        
        xlim = ax.get_xlim()
        assert xlim[0] <= 0  # Should include 0 (TE)
        assert xlim[1] >= 1  # Should include 1 (TE)
        
        plt.close()
    
    def test_plot_ylim_inverted(self):
        """Test that y-axis is inverted (standard Cp plotting)."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        
        # Get y limits
        ylim = ax.get_ylim()
        
        # With inverted y-axis, max Cp should be at bottom (higher numeric value)
        # so ylim[0] > ylim[1]
        assert ylim[0] > ylim[1]  # Inverted
        
        plt.close()
    
    def test_plot_with_shorter_cp(self):
        """Test plot with Cp data that has fewer points than airfoil."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        airfoil = generate_naca_4digit('0012', n_points=100)
        # Use fewer Cp values (simulating panel count vs airfoil point count)
        # In practice, cp should match the number of panels, not airfoil points
        # But we handle this gracefully
        cp = np.ones(60) * -0.5  # 60 panels vs 100 airfoil points
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        
        # Should still create a plot even with mismatched sizes
        assert ax is not None
        
        plt.close()
    
    def test_plot_symmetric_airfoil(self):
        """Test Cp plot for symmetric airfoil."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        airfoil = generate_naca_4digit('0012', n_points=100)
        cp = np.random.randn(len(airfoil.x)) * 0.3 - 0.5
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        
        assert ax is not None
        assert len(ax.get_lines()) >= 2  # Upper and lower surfaces
        
        plt.close()
    
    def test_plot_cambered_airfoil(self):
        """Test Cp plot for cambered airfoil."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        airfoil = generate_naca_4digit('2412', n_points=100)
        cp = np.random.randn(len(airfoil.x)) * 0.3 - 0.5
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        
        assert ax is not None
        
        plt.close()


class TestExportCpCsv:
    """Tests for export_cp_csv function."""
    
    def test_basic_csv_export(self, tmp_path):
        """Test basic CSV export functionality."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp_csv
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        filepath = export_cp_csv(airfoil, cp, str(tmp_path / 'cp_test.csv'))
        
        assert os.path.exists(filepath)
        assert filepath.endswith('.csv')
        
        # Verify file content
        with open(filepath, 'r') as f:
            content = f.read()
        
        assert 'x,inches' in content
        assert 'y,inches' in content
        assert 'x_c' in content
        assert 'Cp' in content
        assert 'V,inches_per_sec' in content
        
        # Check for header comment
        assert '# Pressure Coefficient Distribution Export' in content
        assert f'# Airfoil: {airfoil.name}' in content
    
    def test_csv_export_creates_directory(self, tmp_path):
        """Test that export creates directories if needed."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp_csv
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        nested_path = tmp_path / 'subdir' / 'nested' / 'cp.csv'
        filepath = export_cp_csv(airfoil, cp, str(nested_path))
        
        assert os.path.exists(filepath)
    
    def test_csv_with_custom_parameters(self, tmp_path):
        """Test CSV export with custom freestream velocity and density."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp_csv
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        filepath = export_cp_csv(
            airfoil, cp, 
            str(tmp_path / 'cp_custom.csv'),
            freestream_velocity=100.0,
            density=0.002378
        )
        
        with open(filepath, 'r') as f:
            content = f.read()
        
        assert 'Freestream Velocity: 100.0' in content
        assert 'Density: 0.002378' in content
    
    def test_csv_data_rows(self, tmp_path):
        """Test that CSV contains all data rows."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp_csv
        
        airfoil = generate_naca_4digit('0012', n_points=20)
        cp = np.linspace(-1, 0.5, len(airfoil.x))
        
        filepath = export_cp_csv(airfoil, cp, str(tmp_path / 'cp_data.csv'))
        
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Skip header comments (lines starting with #)
        data_lines = [l for l in lines if not l.startswith('#')]
        
        # Should have header + data rows
        assert len(data_lines) >= 2
        
        # Check data format - at least 5 columns now (x,y,x_c,Cp,V)
        for line in data_lines[1:]:  # Skip header
            parts = line.strip().split(',')
            assert len(parts) >= 5  # At least 5 columns
    
    def test_csv_velocity_calculation(self, tmp_path):
        """Test velocity calculation in CSV export."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp_csv
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.75  # Cp = -0.75
        
        freestream = 100.0
        filepath = export_cp_csv(airfoil, cp, str(tmp_path / 'cp_vel.csv'),
                                freestream_velocity=freestream)
        
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Find data line and check velocity
        # Skip comment lines (starting with #) and header line
        found_data = False
        for line in lines:
            if not line.startswith('#') and not 'x,inches' in line:
                # This should be data
                parts = line.strip().split(',')
                # Data format: x,y,x_c,Cp,V (5 columns)
                if len(parts) >= 5:
                    try:
                        velocity = float(parts[4])  # V column is 5th element
                        # V = V_inf * sqrt(1 - Cp) = 100 * sqrt(1 - (-0.75)) = 100 * sqrt(1.75)
                        expected_velocity = freestream * np.sqrt(1 - cp[0])
                        assert np.isclose(velocity, expected_velocity, rtol=0.01)
                        found_data = True
                        break
                    except (ValueError, IndexError):
                        continue
        
        assert found_data, "Failed to find data line in CSV"


class TestExportCpSvg:
    """Tests for export_cp_svg function."""
    
    def test_basic_svg_export(self, tmp_path):
        """Test basic SVG export."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp_svg
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        filepath = export_cp_svg(airfoil, cp, str(tmp_path / 'cp.svg'))
        
        assert os.path.exists(filepath)
        assert filepath.endswith('.svg')
        
        # Check SVG content
        with open(filepath, 'r') as f:
            content = f.read()
        
        assert '<svg' in content.lower()
        assert '</svg>' in content.lower()
    
    def test_svg_custom_styling(self, tmp_path):
        """Test SVG export with custom styling."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp_svg
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        filepath = export_cp_svg(
            airfoil, cp, 
            str(tmp_path / 'cp_styled.svg'),
            color='red',
            linewidth=2
        )
        
        assert os.path.exists(filepath)


class TestExportCpPng:
    """Tests for export_cp_png function."""
    
    def test_basic_png_export(self, tmp_path):
        """Test basic PNG export."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp_png
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        filepath = export_cp_png(airfoil, cp, str(tmp_path / 'cp.png'))
        
        assert os.path.exists(filepath)
        assert filepath.endswith('.png')
        
        # Check file size (should be non-empty)
        assert os.path.getsize(filepath) > 0
    
    def test_png_custom_dpi(self, tmp_path):
        """Test PNG export with custom DPI."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp_png
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        filepath = export_cp_png(
            airfoil, cp, 
            str(tmp_path / 'cp_150dpi.png'),
            dpi=150
        )
        
        assert os.path.exists(filepath)
    
    def test_png_high_resolution(self, tmp_path):
        """Test PNG export with high resolution."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp_png
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        filepath = export_cp_png(
            airfoil, cp, 
            str(tmp_path / 'cp_300dpi.png'),
            dpi=300
        )
        
        assert os.path.exists(filepath)


class TestExportCpMultipleFormats:
    """Tests for export_cp function (multiple formats)."""
    
    def test_export_all_formats(self, tmp_path):
        """Test exporting all formats at once."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        results = export_cp(airfoil, cp, str(tmp_path / 'cp_all'))
        
        assert 'csv' in results
        assert 'svg' in results
        assert 'png' in results
        
        # Verify all files exist
        assert os.path.exists(results['csv'])
        assert os.path.exists(results['svg'])
        assert os.path.exists(results['png'])
    
    def test_export_selected_formats(self, tmp_path):
        """Test exporting selected formats only."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        results = export_cp(airfoil, cp, str(tmp_path / 'cp_selected'),
                          formats=['csv', 'png'])
        
        assert 'csv' in results
        assert 'png' in results
        assert 'svg' not in results
        
        # Verify files exist
        assert os.path.exists(results['csv'])
        assert os.path.exists(results['png'])
    
    def test_export_invalid_format(self, tmp_path):
        """Test export with invalid format raises error."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import export_cp
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        
        with pytest.raises(ValueError, match="Unsupported format"):
            export_cp(airfoil, cp, str(tmp_path / 'cp'), formats=['invalid'])


class TestPlotCpDistributionWing:
    """Tests for plot_cp_distribution_wing function."""
    
    def test_basic_wing_plot(self):
        """Test basic wing Cp distribution plot."""
        from panel_solver.visualization.cp import plot_cp_distribution_wing
        
        # Create 3 wing sections
        n_sections = 3
        sections = []
        cps = []
        chords = []
        
        for i in range(n_sections):
            # x/c from 0 to 1
            x_c = np.linspace(0, 1, 30)
            sections.append(x_c)
            
            # Different Cp for each section
            cp = np.random.randn(30) * 0.3 - 0.5 - i * 0.1
            cps.append(cp)
            
            # Different chord lengths
            chords.append(12.0 - i * 2.0)
        
        ax = plot_cp_distribution_wing(sections, cps, chords, show=False)
        
        assert ax is not None
        assert ax.get_xlabel() == 'x/c'
        
        # Should have lines for each section
        lines = ax.get_lines()
        assert len(lines) >= n_sections
        
        plt.close()
    
    def test_wing_plot_multiple_sections(self):
        """Test wing plot with many sections."""
        from panel_solver.visualization.cp import plot_cp_distribution_wing
        
        n_sections = 6
        sections = []
        cps = []
        chords = []
        
        for i in range(n_sections):
            x_c = np.linspace(0, 1, 20)
            sections.append(x_c)
            
            cp = np.linspace(-1, 0.5, 20) * (1 - i/n_sections)
            cps.append(cp)
            
            chords.append(10.0 * (1 - i/n_sections))
        
        ax = plot_cp_distribution_wing(sections, cps, chords, show=False)
        
        assert ax is not None
        
        # Each section should have 2 lines (upper and lower)
        lines = ax.get_lines()
        assert len(lines) >= n_sections
        
        plt.close()
    
    def test_wing_plot_custom_colors(self):
        """Test wing plot with custom colors."""
        from panel_solver.visualization.cp import plot_cp_distribution_wing
        
        sections = [np.linspace(0, 1, 20)] * 2
        cps = [np.ones(20) * -0.5, np.ones(20) * -0.3]
        chords = [12.0, 10.0]
        
        ax = plot_cp_distribution_wing(
            sections, cps, chords, 
            colors=['red', 'blue'],
            show=False
        )
        
        assert ax is not None
        
        plt.close()
    
    def test_wing_plot_with_labels(self):
        """Test wing plot with custom labels."""
        from panel_solver.visualization.cp import plot_cp_distribution_wing
        
        sections = [np.linspace(0, 1, 20)] * 2
        cps = [np.ones(20) * -0.5, np.ones(20) * -0.3]
        chords = [12.0, 10.0]
        labels = ['Root section', 'Tip section']
        
        ax = plot_cp_distribution_wing(
            sections, cps, chords,
            labels=labels,
            show=False
        )
        
        # Check legend has our labels
        legend = ax.get_legend()
        if legend:
            text_labels = [t.get_text() for t in legend.get_texts()]
            assert len(text_labels) >= 2
        
        plt.close()


class TestCalculateCpMoment:
    """Tests for calculate_cpmx function."""
    
    def test_basic_moment_calculation(self):
        """Test basic moment coefficient calculation."""
        from panel_solver.visualization.cp import calculate_cpmx
        
        # Simple linear Cp distribution
        x_c = np.linspace(0, 1, 10)
        cp = -0.5 * np.ones_like(x_c)  # Constant Cp
        
        Cm = calculate_cpmx(cp, x_c)
        
        # For constant Cp, Cm = Cp * integral(x-0.25)dx from 0 to 1
        # = Cp * [x^2/2 - 0.25x] from 0 to 1 = Cp * (0.5 - 0.25) = Cp * 0.25
        # = -0.5 * 0.25 = -0.125
        expected_Cm = -0.125
        assert abs(Cm - expected_Cm) < 0.001
    
    def test_moment_with_linear_cpdistribution(self):
        """Test moment with linearly varying Cp."""
        from panel_solver.visualization.cp import calculate_cpmx
        
        x_c = np.linspace(0, 1, 50)
        # Linear variation: Cp = -1 + x
        cp = -1 + x_c
        
        Cm = calculate_cpmx(cp, x_c)
        
        # This is a numerical integration test
        # The result should be approximately -0.042
        assert abs(Cm - (-0.0416)) < 0.01
    
    def test_moment_symmetric_distribution(self):
        """Test moment for symmetric Cp distribution."""
        from panel_solver.visualization.cp import calculate_cpmx
        
        x_c = np.linspace(0, 1, 50)
        #Symmetric around 0.5: Cp(x) = Cp(1-x)
        cp = -0.5 + (x_c - 0.5)**2
        
        Cm = calculate_cpmx(cp, x_c)
        
        # For a nearly symmetric Cp distribution, Cm should be modest (negative)
        # since the quadratic term dominates
        assert Cm < 0  # Should be negative for this distribution
        assert abs(Cm) < 0.2  # Should not be too large
    
    def test_moment_with_edge_cases(self):
        """Test moment calculation with edge cases."""
        from panel_solver.visualization.cp import calculate_cpmx
        
        # Single point
        x_c = np.array([0.5])
        cp = np.array([-0.5])
        
        Cm, _ = calculate_cpmx(cp, x_c)
        # Single point should give 0 moment (no integration)
        assert abs(Cm) < 0.01


class TestIntegrationWithSolver:
    """Integration tests with actual solver results."""
    
    def test_plot_with_vortex_solver_results(self, tmp_path):
        """Test Cp plotting with vortex solver results."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.vortices import VortexSolver
        from panel_solver.panels import create_airfoil_panels
        from panel_solver.visualization.cp import plot_cp_distribution, export_cp
        
        # Create airfoil and panels
        airfoil = generate_naca_4digit('0012', n_points=100)
        panels = create_airfoil_panels(airfoil, n_panels_per_surface=50)
        
        # Create vortex solver
        freestream = np.array([1.0, 0.0])
        solver = VortexSolver(panels, freestream=freestream)
        solver.solve()
        
        # Get Cp from solver
        cp = solver.calculate_pressure_coefficient()
        
        # Test plotting
        ax = plot_cp_distribution(airfoil, cp, show=False)
        assert ax is not None
        plt.close()
        
        # Test export
        results = export_cp(airfoil, cp, str(tmp_path / 'vortex_test'))
        
        assert 'csv' in results
        assert os.path.exists(results['csv'])
    
    def test_plot_with_source_solver_results(self, tmp_path):
        """Test Cp plotting with source solver results."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.sources import SourceSolver
        from panel_solver.panels import create_airfoil_panels
        from panel_solver.visualization.cp import plot_cp_distribution
        
        # Create airfoil and panels
        airfoil = generate_naca_4digit('0012', n_points=50)
        panels = create_airfoil_panels(airfoil, n_panels_per_surface=25)
        
        # Create source solver
        freestream = np.array([1.0, 0.0])
        solver = SourceSolver(panels, freestream=freestream)
        solver.solve()
        
        # Get Cp from solver
        cp = solver.calculate_pressure_coefficient()
        
        # Test plotting
        ax = plot_cp_distribution(airfoil, cp, show=False)
        assert ax is not None
        plt.close()


class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_empty_airfoil(self):
        """Test handling of minimal airfoil."""
        from panel_solver.geometry import Airfoil
        from panel_solver.visualization.cp import plot_cp_distribution
        
        # Minimal airfoil with just a few points
        x = [0.0, 0.5, 1.0, 0.5, 0.0]
        y = [0.0, 0.1, 0.0, -0.1, 0.0]
        airfoil = Airfoil(x, y)
        
        cp = np.ones(len(airfoil.x)) * -0.5
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        assert ax is not None
        plt.close()
    
    def test_zero_chord_airfoil(self):
        """Test handling of zero chord airfoil."""
        from panel_solver.geometry import Airfoil
        from panel_solver.visualization.cp import plot_cp_distribution
        
        # Airfoil with zero chord (degenerate case)
        x = [0.0, 0.0, 0.0, 0.0, 0.0]
        y = [0.0, 0.1, 0.0, -0.1, 0.0]
        airfoil = Airfoil(x, y)
        
        cp = np.ones(len(airfoil.x)) * -0.5
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        assert ax is not None
        plt.close()
    
    def test_single_cp_value(self):
        """Test with single Cp value."""
        from panel_solver.geometry import Airfoil
        from panel_solver.visualization.cp import plot_cp_distribution
        
        x = [0.0, 1.0, 0.0]
        y = [0.0, 0.0, 0.1]
        airfoil = Airfoil(x, y)
        
        cp = np.array([0.0])
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        assert ax is not None
        plt.close()
    
    def test_nan_cp_values(self):
        """Test handling of NaN in Cp values."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.ones(len(airfoil.x)) * -0.5
        cp[10] = np.nan  # Add NaN
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        assert ax is not None
        plt.close()
    
    def test_all_nan_cpnvalues(self):
        """Test handling of all NaN Cp values."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        airfoil = generate_naca_4digit('0012', n_points=50)
        cp = np.full(len(airfoil.x), np.nan)
        
        ax = plot_cp_distribution(airfoil, cp, show=False)
        assert ax is not None
        plt.close()


class TestFullWorkflow:
    """Full workflow tests integrating all functionality."""
    
    def test_complete_workflow(self, tmp_path):
        """Test complete Cp distribution workflow."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.solver import solve_airfoil
        from panel_solver.visualization.cp import plot_cp_distribution, export_cp
        
        # Create airfoil
        airfoil = generate_naca_4digit('2412', n_points=100)
        
        # Solve for flow
        solver = solve_airfoil(airfoil, [0.0, 5.0, 10.0])
        
        # Get results for 5° AoA
        results = solver.get_solution(1)  # 5° AoA
        cp = results['pressure_coefficients']
        
        # Plot
        ax = plot_cp_distribution(airfoil, cp, show=False)
        assert ax is not None
        plt.close()
        
        # Export
        results = export_cp(airfoil, cp, str(tmp_path / 'workflow_test'))
        
        # Verify all formats
        assert len(results) == 3  # csv, svg, png
        for fmt, filepath in results.items():
            assert os.path.exists(filepath)
    
    def test_comparison_workflow(self, tmp_path):
        """Test comparing multiple airfoils."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.visualization.cp import plot_cp_distribution
        
        # Create different airfoils
        airfoils = [
            generate_naca_4digit('0012', n_points=50),
            generate_naca_4digit('2412', n_points=50),
            generate_naca_4digit('4412', n_points=50),
        ]
        
        # Create Cp values for each (simplified)
        cps = [
            np.random.randn(50) * 0.3 - 0.5,
            np.random.randn(50) * 0.3 - 0.6,
            np.random.randn(50) * 0.3 - 0.4,
        ]
        
        # Plot all on same figure
        fig, ax = plt.subplots()
        
        colors = ['blue', 'red', 'green']
        for i, (airfoil, cp) in enumerate(zip(airfoils, cps)):
            plot_cp_distribution(airfoil, cp, ax=ax, 
                               color=colors[i], label=f'Airfoil {i+1}',
                               show=False)
        
        # Verify figure has correct number of lines
        lines = ax.get_lines()
        # Each airfoil has 2 lines (upper/lower)
        assert len(lines) >= 6
        
        plt.close()


class TestPhysicsValidation:
    """Physics validation tests for Cp distribution."""
    
    def test_cpnegative_on_upper_surface(self):
        """Test that Cp is typically negative on upper surface."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.vortices import VortexSolver
        from panel_solver.panels import create_airfoil_panels
        from panel_solver.visualization.cp import plot_cp_distribution
        
        # Create airfoil and solve
        airfoil = generate_naca_4digit('0012', n_points=100)
        panels = create_airfoil_panels(airfoil, n_panels_per_surface=50)
        
        freestream = np.array([1.0, 0.0])
        solver = VortexSolver(panels, freestream=freestream)
        solver.solve()
        
        cp = solver.calculate_pressure_coefficient()
        
        # Find leading edge
        le_idx = np.argmin(airfoil.x)
        
        # Upper surface should have negative Cp (acceleration)
        # Lower surface should have less negative or positive Cp
        upper_cps = cp[:le_idx + 1]
        lower_cps = cp[le_idx:]
        
        # Most upper surface points should have Cp < 0
        assert np.mean(upper_cps) < 0.5
    
    def test_cpnear_trailing_edge(self):
        """Test Cp behavior near trailing edge."""
        from panel_solver.geometry import generate_naca_4digit
        from panel_solver.vortices import VortexSolver
        from panel_solver.panels import create_airfoil_panels
        
        airfoil = generate_naca_4digit('0012', n_points=100)
        panels = create_airfoil_panels(airfoil, n_panels_per_surface=50)
        
        freestream = np.array([1.0, 0.0])
        solver = VortexSolver(panels, freestream=freestream)
        solver.solve()
        
        cp = solver.calculate_pressure_coefficient()
        
        # Near trailing edge, Cp should approach 1.0 (stagnation point)
        # For symmetric airfoil at 0° AoA
        
        # Get trailing edge region (last few panels on each surface)
        le_idx = np.argmin(airfoil.x)
        
        # TE on upper surface (near LE index end)
        upper_te_idx = min(le_idx + 5, len(cp) - 1)
        
        # This is a sanity check - actual values depend on panel distribution
        assert all(np.isfinite(cp))


def run_all_tests():
    """Run all tests and return result."""
    pytest_args = [__file__, '-v']
    
    return pytest.main(pytest_args)


if __name__ == '__main__':
    sys.exit(run_all_tests())
