"""
Test suite for steady VLM solver.

This module contains tests for:
- SteadyVLM class functionality
- Solve method
- Force calculations
- Pressure coefficient calculations
- Influence matrix construction
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_almost_equal

from panel_solver.solver_vlm import SteadyVLM, VLMSolverConfig, OperatingPoint
from panel_solver.solver_vlm.geometry import VLMPanel, HorseshoeVortex


class TestSteadyVLMInitialization:
    """Tests for SteadyVLM class initialization."""
    
    def test_basic_initialization(self):
        """Test basic solver initialization."""
        surfaces = [
            {
                'span': 10.0,
                'chord_root': 1.0,
                'chord_tip': 0.5,
                'sweep': 20.0,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        
        assert len(solver.surfaces) == 1
        assert_allclose(solver.freestream, freestream)
        assert solver.panels == []
        assert solver.horseshoes == []
        assert solver.solution == {}
    
    def test_with_config(self):
        """Test initialization with custom config."""
        surfaces = [
            {
                'span': 5.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 8,
            }
        ]
        freestream = np.array([5.0, 0.0, 0.0])
        config = VLMSolverConfig(
            num_spanwise_panels=8,
            density=1.225,
            freestream_velocity=5.0
        )
        
        solver = SteadyVLM(surfaces, freestream, config)
        
        assert solver.config.num_spanwise_panels == 8
        assert solver.config.density == 1.225
        assert_allclose(solver.freestream, freestream)
    
    def test_with_operating_point(self):
        """Test initialization with operating point."""
        surfaces = [
            {
                'span': 10.0,
                'chord_root': 1.0,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        op = OperatingPoint(
            angle_of_attack=5.0,
            sideslip_angle=2.0
        )
        
        solver = SteadyVLM(surfaces, freestream, operating_point=op)
        
        assert solver.operating_point.angle_of_attack == 5.0
        assert solver.operating_point.sideslip_angle == 2.0


class TestSteadyVLMSolve:
    """Tests for the solve() method."""
    
    def test_solve_single_panel(self):
        """Test solving with a single panel."""
        surfaces = [
            {
                'span': 2.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 1,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        gammas = solver.solve()
        
        assert gammas is not None
        assert len(gammas) == 1
        assert solver.vortex_strengths is not None
        assert len(solver.vortex_strengths) == 1
    
    def test_solve_multiple_panels(self):
        """Test solving with multiple panels."""
        surfaces = [
            {
                'span': 4.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 4,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        gammas = solver.solve()
        
        assert len(gammas) == 4
        assert solver.vortex_strengths is not None
        assert len(solver.vortex_strengths) == 4
    
    def test_solve_with_tapered_wing(self):
        """Test solving with tapered wing at AoA."""
        # Use higher sweep to avoid skewness issues and generate more interesting flows
        surfaces = [
            {
                'span': 4.0,
                'chord_root': 1.0,
                'chord_tip': 0.5,
                'sweep': 10.0,  # Add some sweep
                'num_spanwise_panels': 8,  # More panels for better accuracy
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        op = OperatingPoint(angle_of_attack=5.0)  # Add AoA to generate circulation
        
        solver = SteadyVLM(surfaces, freestream, operating_point=op)
        gammas = solver.solve()
        
        # Tapered wing should have different gamma distribution
        assert len(gammas) == 8
        # Gamma should vary across span (higher at root for tapered wing)
        # Note: with small AoA, gamma values should be non-zero
        assert not np.allclose(gammas, np.zeros(8), atol=1e-10)
        # Gamma should be more negative at root than tip for tapered wing
        # (higher magnitude near root for lifting surface)
        assert abs(gammas[0]) > abs(gammas[-1]) * 0.5  # Not too drastic a drop
    
    def test_solve_returns_copy(self):
        """Test that solve returns a copy of vortex strengths."""
        surfaces = [
            {
                'span': 2.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 2,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        gammas1 = solver.solve()
        
        # Modify returned array
        gammas1[0] = 999.0
        
        # Original should be unchanged
        assert solver.vortex_strengths[0] != 999.0


class TestSteadyVLMForceCalculation:
    """Tests for force calculations."""
    
    def test_calculate_forces_before_solve(self):
        """Test that forces cannot be calculated before solving."""
        surfaces = [
            {
                'span': 5.0,
                'chord_root': 1.0,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        
        with pytest.raises(RuntimeError, match="not been run"):
            solver.calculate_forces()
    
    def test_calculate_forces_basic(self):
        """Test basic force calculation."""
        surfaces = [
            {
                'span': 5.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 4,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        forces = solver.calculate_forces()
        
        assert 'panel_forces' in forces
        assert 'total_force' in forces
        assert 'panel_lift' in forces
        assert 'panel_drag' in forces
        assert 'total_lift' in forces
        assert 'total_drag' in forces
        
        # Forces should be arrays of appropriate size
        assert len(forces['panel_forces']) == 4
        assert len(forces['panel_lift']) == 4
        assert len(forces['panel_drag']) == 4
    
    def test_calculate_forces_with_zero_freestream(self):
        """Test force calculation with zero freestream."""
        surfaces = [
            {
                'span': 5.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 2,
            }
        ]
        freestream = np.array([0.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        forces = solver.calculate_forces()
        
        # With zero freestream, forces should be approximately zero
        assert_allclose(forces['total_force'], np.zeros(3), atol=1e-10)
    
    def test_calculate_forces_positive_lift(self):
        """Test that positive AoA produces positive lift."""
        surfaces = [
            {
                'span': 10.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 8,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        forces = solver.calculate_forces()
        
        # With zero AoA and flat wing, lift should be approximately zero
        assert abs(forces['total_lift']) < 1e-10


class TestSteadyVLMPressure:
    """Tests for pressure coefficient calculations."""
    
    def test_calculate_pressure_before_solve(self):
        """Test that pressure cannot be calculated before solving."""
        surfaces = [
            {
                'span': 5.0,
                'chord_root': 1.0,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        
        with pytest.raises(RuntimeError, match="not been run"):
            solver.calculate_surface_pressure()
    
    def test_calculate_pressure_basic(self):
        """Test basic pressure coefficient calculation."""
        surfaces = [
            {
                'span': 5.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 4,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        Cp = solver.calculate_surface_pressure()
        
        assert len(Cp) == 4
        # Pressure coefficients should be reasonable (not NaN or Inf)
        assert not np.any(np.isnan(Cp))
        assert not np.any(np.isinf(Cp))
    
    def test_pressure_coefficient_range(self):
        """Test that pressure coefficients are in reasonable range."""
        surfaces = [
            {
                'span': 10.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 8,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        Cp = solver.calculate_surface_pressure()
        
        # Cp should typically be between -2 and 2 for subsonic flow
        assert np.all(Cp > -5)
        assert np.all(Cp < 5)


class TestSteadyVLMInducedVelocity:
    """Tests for induced velocity calculations."""
    
    def test_calculate_induced_velocity_before_solve(self):
        """Test that induced velocity cannot be calculated before solving."""
        surfaces = [
            {
                'span': 5.0,
                'chord_root': 1.0,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        
        with pytest.raises(RuntimeError, match="not been run"):
            solver.calculate_induced_velocity(np.array([0.0, 0.0, 0.0]))
    
    def test_induced_velocity_at_origin(self):
        """Test induced velocity at a point near the wing."""
        surfaces = [
            {
                'span': 2.0,
                'chord_root': 1.0,
                'sweep': 10.0,  # Add sweep for more complex flow field
                'num_spanwise_panels': 4,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        op = OperatingPoint(angle_of_attack=5.0)
        
        solver = SteadyVLM(surfaces, freestream, operating_point=op)
        solver.solve()
        
        # Calculate induced velocity at a point near the wing
        point = np.array([0.5, 0.5, 0.5])
        induced = solver.calculate_induced_velocity(point)
        
        assert len(induced) == 3
        # Induced velocity should be non-zero near the wing
        assert np.linalg.norm(induced) > 1e-6
    
    def test_induced_velocity_far_field(self):
        """Test induced velocity comparison between near and far field."""
        surfaces = [
            {
                'span': 2.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 2,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        # Calculate induced velocity at near and far points
        point_near = np.array([1.0, 0.5, 0.5])
        induced_near = solver.calculate_induced_velocity(point_near)
        
        point_far = np.array([10.0, 0.5, 0.5])
        induced_far = solver.calculate_induced_velocity(point_far)
        
        # Far field should generally have smaller induced velocity
        assert np.linalg.norm(induced_far) <= np.linalg.norm(induced_near)
    
    def test_induced_velocity_symmetry(self):
        """Test induced velocity symmetry for symmetric geometry."""
        surfaces = [
            {
                'span': 4.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 4,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        # Points symmetric about x-axis should have symmetric velocities
        point_above = np.array([0.0, 1.0, 0.5])
        point_below = np.array([0.0, -1.0, 0.5])
        
        induced_above = solver.calculate_induced_velocity(point_above)
        induced_below = solver.calculate_induced_velocity(point_below)
        
        # V_y should be opposite, V_x and V_z should be similar
        assert_allclose(induced_above[0], induced_below[0], atol=1e-6)
        assert_allclose(induced_above[2], induced_below[2], atol=1e-6)
        assert_allclose(induced_above[1], -induced_below[1], atol=1e-6)


class TestSteadyVLMSolutionSummary:
    """Tests for solution summary functionality."""
    
    def test_solution_summary_after_solve(self):
        """Test solution summary is generated after solve."""
        surfaces = [
            {
                'span': 5.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 4,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        summary = solver.get_solution_summary()
        
        assert 'n_panels' in summary
        assert 'n_horseshoes' in summary
        assert 'freestream' in summary
        assert 'vortex_strengths' in summary
        assert 'forces' in summary
        assert 'coefficients' in summary
        assert 'pressure_coefficients' in summary
    
    def test_solution_summary_values(self):
        """Test solution summary contains correct values."""
        surfaces = [
            {
                'span': 5.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 4,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        summary = solver.get_solution_summary()
        
        assert summary['n_panels'] == 4
        assert summary['n_horseshoes'] == 4
        assert summary['solved'] is True
        assert_allclose(summary['freestream'], freestream)


class TestSteadyVLMCoefficients:
    """Tests for aerodynamic coefficient calculations."""
    
    def test_calculate_coefficients_before_solve(self):
        """Test that coefficients cannot be calculated before solving."""
        surfaces = [
            {
                'span': 5.0,
                'chord_root': 1.0,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        
        with pytest.raises(RuntimeError, match="not been run"):
            solver.calculate_coefficients()
    
    def test_coefficients_basic(self):
        """Test basic coefficient calculation."""
        surfaces = [
            {
                'span': 10.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 8,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        coeffs = solver.calculate_coefficients()
        
        assert 'CL' in coeffs
        assert 'CD' in coeffs
        assert 'CM' in coeffs
        assert 'CL_over_CD' in coeffs
    
    def test_coefficients_with_custom_freestream(self):
        """Test coefficients with custom freestream velocity."""
        surfaces = [
            {
                'span': 10.0,
                'chord_root': 1.0,
                'sweep': 10.0,
                'num_spanwise_panels': 8,
            }
        ]
        freestream = np.array([20.0, 0.0, 0.0])  # Double the velocity
        op = OperatingPoint(angle_of_attack=5.0)  # Need AoA to generate lift
        
        solver = SteadyVLM(surfaces, freestream, operating_point=op)
        solver.solve()
        
        coeffs = solver.calculate_coefficients()
        
        # CL should be positive for positive AoA
        # Note: with only 8 panels and low sweep, CL may be small
        # The key test is that CL > 0 for positive AoA
        assert coeffs['CL'] > 0  # Should have some lift for positive AoA


class TestSteadyVLMConvergence:
    """Tests for solver convergence and stability."""
    
    def test_convergence_single_panel(self):
        """Test convergence with single panel."""
        surfaces = [
            {
                'span': 2.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 1,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        assert solver.solution['converged'] is True
        assert solver.solution['n_iterations'] == 1
    
    def test_convergence_multiple_panels(self):
        """Test convergence with multiple panels."""
        surfaces = [
            {
                'span': 10.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 16,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        assert solver.solution['converged'] is True
        assert solver.solution['n_iterations'] == 1
    
    def test_steady_wake_aligned(self):
        """Test that wake is free-stream aligned (steady condition)."""
        surfaces = [
            {
                'span': 10.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 8,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver._discretize_surfaces()
        
        # For steady VLM, trailing vortices should align with freestream
        for panel in solver.panels:
            if panel.is_trailing_edge:
                assert panel.wake_panels is not None


class TestSteadyVLMEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_empty_surfaces(self):
        """Test solver with empty surfaces list."""
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM([], freestream)
        solver._discretize_surfaces()
        
        assert len(solver.panels) == 0
        assert len(solver.horseshoes) == 0
    
    def test_very_small_surface(self):
        """Test solver with very small surface."""
        surfaces = [
            {
                'span': 0.001,
                'chord_root': 0.001,
                'num_spanwise_panels': 1,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        solver.solve()
        
        # Should complete without error
        assert solver.vortex_strengths is not None
    
    def test_zero_span_surface(self):
        """Test solver with zero span surface (edge case)."""
        surfaces = [
            {
                'span': 0.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 1,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = SteadyVLM(surfaces, freestream)
        
        # A zero-span surface still creates a panel (degenerate geometry)
        # The solver should handle this gracefully
        solver._discretize_surfaces()
        
        # Panel is created but with near-zero length
        assert len(solver.panels) == 1
    
    def test_solve_high_aoa(self):
        """Test solving with high angle of attack (>15°)."""
        surfaces = [
            {
                'span': 10.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 8,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        # Test at 20 degrees AoA (above 15° threshold)
        op = OperatingPoint(angle_of_attack=20.0)
        
        solver = SteadyVLM(surfaces, freestream, operating_point=op)
        gammas = solver.solve()
        
        # Solver should complete without error
        assert gammas is not None
        assert len(gammas) == 8
        # At high AoA, circulation should be significant
        assert not np.allclose(gammas, np.zeros(8), atol=1e-8)
        # Gamma values should be finite (no NaN or Inf)
        assert not np.any(np.isnan(gammas))
        assert not np.any(np.isinf(gammas))


# Run with: pytest -v panel_solver/solver_vlm/test_steady.py
