"""
Test suite for VLM base solver infrastructure.

This module contains tests for:
- VLMBase class functionality
- Configuration handling
- Geometry helpers
- Influence matrix calculations
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_almost_equal

from panel_solver.solver_vlm import VLMBase, VLMSolverConfig, OperatingPoint
from panel_solver.solver_vlm.geometry import VLMPanel, HorseshoeVortex, WakePanel


class TestVLMSolverConfig:
    """Tests for VLMSolverConfig class."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = VLMSolverConfig()
        
        assert config.num_spanwise_panels == 10
        assert config.num_chordwise_panels == 1
        assert config.wake_convection_velocity == 1.0
        assert config.time_step == 0.01
        assert config.use_mitford_wake is False
        assert config.freestream_velocity == 1.0
        assert config.density == 1.0
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = VLMSolverConfig(
            num_spanwise_panels=16,
            num_chordwise_panels=2,
            time_step=0.005,
            density=1.225,
            freestream_velocity=50.0
        )
        
        assert config.num_spanwise_panels == 16
        assert config.num_chordwise_panels == 2
        assert config.time_step == 0.005
        assert config.density == 1.225
        assert config.freestream_velocity == 50.0
    
    def test_get_wake_length(self):
        """Test wake length calculation."""
        config = VLMSolverConfig()
        
        chord = 1.0
        expected_length = 10.0 * chord  # wake_length_factor * chord
        assert config.get_wake_length(chord) == expected_length
        
        chord = 2.0
        assert config.get_wake_length(chord) == 20.0
    
    def test_operating_velocity(self):
        """Test operating velocity property."""
        config = VLMSolverConfig(freestream_velocity=75.0)
        
        assert config.operating_velocity == 75.0
    
    def test_reference_length_override(self):
        """Test reference length override."""
        config = VLMSolverConfig(reference_length=1.5)
        
        assert config.reference_length == 1.5
        assert config.get_wake_length(1.0) == 10.0  # Uses factor, not ref_length


class TestPanel:
    """Tests for VLM Panel class."""
    
    def test_panel_initialization_3d(self):
        """TestPanel initialization with 3D points."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 0.0, 0.0])
        panel = VLMPanel(start, end)
        
        assert_allclose(panel.start, start)
        assert_allclose(panel.end, end)
        assert panel.length == 1.0
        assert_allclose(panel.center, np.array([0.5, 0.0, 0.0]))
    
    def test_panel_initialization_2d(self):
        """Test Panel converts 2D points to 3D."""
        start = np.array([0.0, 0.0])
        end = np.array([1.0, 0.0])
        panel = VLMPanel(start, end)
        
        assert len(panel.start) == 3
        assert panel.start[2] == 0.0
        assert len(panel.end) == 3
        assert panel.end[2] == 0.0
    
    def test_panel_zero_length_raises(self):
        """Test that zero-length panels raise an error."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([0.0, 0.0, 0.0])
        
        with pytest.raises(ValueError, match="VLMPanel has zero length"):
            VLMPanel(start, end)
    
    def test_panel_properties(self):
        """Test panel geometric properties."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 0.0, 0.0])
        panel = VLMPanel(start, end)
        
        # For VLM, panels are in x-y plane with normal pointing in z direction
        assert_allclose(panel.tangent, np.array([1.0, 0.0, 0.0]))
        assert_allclose(panel.normal, np.array([0.0, 0.0, 1.0]))  # Changed from [0, 1, 0] to [0, 0, 1]
    
    def test_panel_horseshoe_connection(self):
        """Test connecting horseshoe vortex to panel."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 0.0, 0.0])
        panel = VLMPanel(start, end)
        
        horseshoe = HorseshoeVortex(start, end)
        horseshoe.strength = 1.0
        
        panel.set_horseshoe_vortex(horseshoe)
        
        assert panel.horseshoe is horseshoe
        assert panel.strength == 1.0
    
    def test_panel_wake_connection(self):
        """Test connecting wake panels to panel."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 0.0, 0.0])
        panel = VLMPanel(start, end)
        
        wake_start = np.array([1.0, 0.0, 0.0])
        wake_end = np.array([2.0, 0.0, 0.0])
        wake_panel = WakePanel(wake_start, wake_end)
        
        panel.add_wake_panel(wake_panel)
        
        assert len(panel.wake_panels) == 1
        assert panel.wake_panels[0] is wake_panel


class TestHorseshoeVortex:
    """Tests for HorseshoeVortex class."""
    
    def test_horseshoe_initialization(self):
        """Test horseshoe vortex initialization."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 0.0, 0.0])
        horseshoe = HorseshoeVortex(start, end)
        
        assert_allclose(horseshoe.start_point, start)
        assert_allclose(horseshoe.end_point, end)
        assert_allclose(horseshoe.bound_vector, np.array([1.0, 0.0, 0.0]))
        assert horseshoe.panel_length == 1.0
    
    def test_horseshoe_default_trailing_direction(self):
        """Test default trailing vortex direction."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 0.0, 0.0])
        horseshoe = HorseshoeVortex(start, end)
        
        assert_allclose(horseshoe.trailing_direction, np.array([-1.0, 0.0, 0.0]))
    
    def test_horseshoe_custom_trailing_direction(self):
        """Test custom trailing vortex direction."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 0.0, 0.0])
        direction = np.array([0.0, -1.0, 0.0])
        horseshoe = HorseshoeVortex(start, end, trailing_direction=direction)
        
        # Direction should be normalized
        assert_allclose(horseshoe.trailing_direction, np.array([0.0, -1.0, 0.0]))
    
    def test_horseshoe_control_point(self):
        """Test horseshoe control point location."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 0.0, 0.0])
        horseshoe = HorseshoeVortex(start, end)
        
        # Control point at 75% chord (from start)
        expected = start + 0.75 * (end - start)
        assert_allclose(horseshoe.control_point, expected)
    
    def test_horseshoe_normal_vector(self):
        """Test horseshoe normal vector calculation."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 0.0, 0.0])
        horseshoe = HorseshoeVortex(start, end)
        
        # Normal should be in z direction for x-aligned panel
        assert_allclose(horseshoe.panel_normal, np.array([0.0, 0.0, 1.0]))


class TestWakePanel:
    """Tests for WakePanel class."""
    
    def test_wake_panel_initialization(self):
        """Test wake panel initialization."""
        start = np.array([1.0, 0.0, 0.0])
        end = np.array([2.0, 0.0, 0.0])
        wake = WakePanel(start, end, strength=0.5, age=0.01)
        
        assert_allclose(wake.start_point, start)
        assert_allclose(wake.end_point, end)
        assert wake.strength == 0.5
        assert wake.age == 0.01
        assert wake.length == 1.0
    
    def test_wake_panel_zero_length(self):
        """Test zero-length wake panel raises error."""
        start = np.array([1.0, 0.0, 0.0])
        end = np.array([1.0, 0.0, 0.0])
        
        with pytest.raises(ValueError, match="zero length"):
            WakePanel(start, end)
    
    def test_wake_panel_center(self):
        """Test wake panel center calculation."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([2.0, 0.0, 0.0])
        wake = WakePanel(start, end)
        
        assert_allclose(wake.center, np.array([1.0, 0.0, 0.0]))
    
    def test_wake_convection_velocity(self):
        """Test wake panel convection velocity."""
        start = np.array([1.0, 0.0, 0.0])
        end = np.array([2.0, 0.0, 0.0])
        wake = WakePanel(start, end)
        
        freestream = np.array([10.0, 0.0, 0.0])
        induced = np.array([0.5, 0.0, 0.0])
        
        vel = wake.convection_velocity(freestream, induced)
        assert_allclose(vel, np.array([10.5, 0.0, 0.0]))
    
    def test_wake_position_update(self):
        """Test wake panel position update."""
        start = np.array([1.0, 0.0, 0.0])
        end = np.array([2.0, 0.0, 0.0])
        wake = WakePanel(start, end)
        
        original_start = wake.start_point.copy()
        convection_vel = np.array([-5.0, 0.0, 0.0])
        dt = 0.01
        
        wake.update_position(convection_vel, dt)
        
        expected = original_start + convection_vel * dt
        assert_allclose(wake.start_point, expected, atol=1e-10)


class TestVLMBaseInitialization:
    """Tests for VLMBase class initialization."""
    
    def test_empty_surfaces(self):
        """Test VLMBase with empty surfaces list."""
        config = VLMSolverConfig()
        freestream = np.array([1.0, 0.0, 0.0])
        
        solver = VLMBase([], freestream, config)
        
        assert len(solver.surfaces) == 0
        assert_allclose(solver.freestream, freestream)
        assert solver.config is config
        assert solver.panels == []
        assert solver.horseshoes == []
    
    def test_single_surface(self):
        """Test VLMBase with single surface."""
        surfaces = [
            {
                'span': 10.0,
                'chord_root': 1.0,
                'chord_tip': 0.5,
                'sweep': 20.0,
            }
        ]
        freestream = np.array([10.0, 0.0, 0.0])
        
        solver = VLMBase(surfaces, freestream)
        
        assert len(solver.surfaces) == 1
        assert len(solver.panels) == 0  # Not yet discretized
        assert solver.config.freestream_velocity == 10.0
    
    def test_operating_point(self):
        """Test VLMBase with operating point."""
        surfaces = [{'span': 5.0, 'chord_root': 1.0}]
        freestream = np.array([1.0, 0.0, 0.0])
        op = OperatingPoint(angle_of_attack=5.0, sideslip_angle=2.0)
        
        solver = VLMBase(surfaces, freestream, operating_point=op)
        
        assert solver.operating_point.angle_of_attack == 5.0
        assert solver.operating_point.sideslip_angle == 2.0
        assert_allclose(solver.operating_point.rotational_rates, np.array([0, 0, 0]))
    
    def test_custom_reference_length(self):
        """Test VLMBase with custom reference length."""
        surfaces = [{'span': 10.0, 'chord_root': 1.0}]
        freestream = np.array([1.0, 0.0, 0.0])
        config = VLMSolverConfig(reference_length=2.0)
        
        solver = VLMBase(surfaces, freestream, config)
        
        assert solver._get_reference_chord() == 2.0
    
    def test_influence_matrix_not_built(self):
        """Test that influence matrix is None initially."""
        surfaces = [{'span': 5.0, 'chord_root': 1.0}]
        freestream = np.array([1.0, 0.0, 0.0])
        
        solver = VLMBase(surfaces, freestream)
        
        assert solver.influence_matrix is None
        assert solver.solve_matrix is None
        assert solver.right_hand_side is None
        assert solver.vortex_strengths is None


class TestVLMSurfaceDiscretization:
    """Tests for surface discretization."""

    def test_single_panel_surface(self):
        """Test discretization of single spanwise panel."""
        surfaces = [
            {
                'span': 2.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 1,
            }
        ]
        freestream = np.array([1.0, 0.0, 0.0])
        
        solver = VLMBase(surfaces, freestream)
        solver._discretize_surfaces()
        
        assert len(solver.panels) == 1
        assert len(solver.horseshoes) == 1
        assert solver.panels[0].is_trailing_edge is True
    
    def test_multi_panel_surface(self):
        """Test discretization of multiple spanwise panels."""
        surfaces = [
            {
                'span': 4.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 4,
            }
        ]
        freestream = np.array([1.0, 0.0, 0.0])
        
        solver = VLMBase(surfaces, freestream)
        solver._discretize_surfaces()
        
        assert len(solver.panels) == 4
        assert len(solver.horseshoes) == 4
        
        # Last panel should be trailing edge
        assert solver.panels[-1].is_trailing_edge is True
    
    def test_tapered_surface(self):
        """Test discretization of tapered wing."""
        surfaces = [
            {
                'span': 2.0,
                'chord_root': 1.0,
                'chord_tip': 0.5,
                'num_spanwise_panels': 2,
            }
        ]
        freestream = np.array([1.0, 0.0, 0.0])
        
        solver = VLMBase(surfaces, freestream)
        solver._discretize_surfaces()
        
        # Panels should have varying lengths due to taper
        panel_lengths = [p.length for p in solver.panels]
        
        # All panels should have non-zero length
        assert all(l > 0 for l in panel_lengths)


class TestVLMForceCalculation:
    """Tests for force calculations."""
    
    def test_calculate_forces_before_solve(self):
        """Test that forces cannot be calculated before solving."""
        surfaces = [{'span': 5.0, 'chord_root': 1.0}]
        freestream = np.array([1.0, 0.0, 0.0])
        
        solver = VLMBase(surfaces, freestream)
        
        with pytest.raises(RuntimeError, match="not been run"):
            solver.calculate_forces()
    
    def test_calculate_coefficients_before_solve(self):
        """Test that coefficients cannot be calculated before solving."""
        surfaces = [{'span': 5.0, 'chord_root': 1.0}]
        freestream = np.array([1.0, 0.0, 0.0])
        
        solver = VLMBase(surfaces, freestream)
        
        with pytest.raises(RuntimeError, match="not been run"):
            solver.calculate_coefficients()


class TestOperatingPoint:
    """Tests for OperatingPoint class."""
    
    def test_default_operating_point(self):
        """Test default operating point values."""
        op = OperatingPoint()
        
        assert op.angle_of_attack == 0.0
        assert op.sideslip_angle == 0.0
        assert_allclose(op.rotational_rates, np.array([0.0, 0.0, 0.0]))
        assert op.velocity_magnitude == 1.0
    
    def test_custom_operating_point(self):
        """Test custom operating point values."""
        op = OperatingPoint(
            angle_of_attack=10.0,
            sideslip_angle=5.0,
            rotational_rates=[0.1, 0.2, 0.3],
            velocity_magnitude=100.0
        )
        
        assert op.angle_of_attack == 10.0
        assert op.sideslip_angle == 5.0
        assert_allclose(op.rotational_rates, np.array([0.1, 0.2, 0.3]))
        assert op.velocity_magnitude == 100.0
    
    def test_rotational_rates_conversion(self):
        """Test that rotational rates are converted to array."""
        op = OperatingPoint(rotational_rates=[1, 2, 3])
        
        assert isinstance(op.rotational_rates, np.ndarray)
        assert_allclose(op.rotational_rates, np.array([1.0, 2.0, 3.0]))


class TestVLMBaseInfluenceMatrix:
    """Tests for influence matrix calculation."""
    
    def test_build_influence_matrix(self):
        """Test building the influence matrix."""
        surfaces = [
            {
                'span': 2.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 2,
            }
        ]
        freestream = np.array([1.0, 0.0, 0.0])
        
        solver = VLMBase(surfaces, freestream)
        solver._discretize_surfaces()
        solver._build_influence_matrix()
        
        n = len(solver.panels)
        assert solver.influence_matrix.shape == (n, n)
    
    def test_right_hand_side(self):
        """Test building the right-hand side vector."""
        surfaces = [
            {
                'span': 2.0,
                'chord_root': 1.0,
                'num_spanwise_panels': 2,
            }
        ]
        freestream = np.array([1.0, 0.0, 0.0])
        
        solver = VLMBase(surfaces, freestream)
        solver._discretize_surfaces()
        solver._build_rhs()
        
        assert len(solver.right_hand_side) == len(solver.panels)


# Run with: pytest -v test_vlm_base.py
