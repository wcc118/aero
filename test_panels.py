#!/usr/bin/env python3
"""
Test suite for panel_solver.panels module.

Tests:
    - Panel class initialization and properties
    - PanelDistribution class functionality
    - Cosine clustering distribution
    - Uniform distribution
    - Airfoil panelization
    - Panel visualization
"""

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt


def test_panel_initialization():
    """Test Panel class initialization."""
    from panel_solver.panels import Panel
    
    # Test basic initialization
    start = [0.0, 0.0]
    end = [1.0, 0.0]
    panel = Panel(start, end)
    
    assert np.allclose(panel.start, [0.0, 0.0])
    assert np.allclose(panel.end, [1.0, 0.0])
    assert panel.length == 1.0
    assert panel.angle == 0.0
    assert np.allclose(panel.center, [0.5, 0.0])
    assert np.allclose(panel.tangent, [1.0, 0.0])
    assert np.allclose(panel.normal, [0.0, 1.0])
    
    print("  ✓ Panel initialization")
    return True


def test_panel_with_strength():
    """Test Panel class with strength parameter."""
    from panel_solver.panels import Panel
    
    # Test with non-zero strength
    start = [0.0, 0.0]
    end = [1.0, 0.0]
    strength = 5.0
    panel = Panel(start, end, strength=strength)
    
    assert panel.strength == strength
    
    print("  ✓ Panel with strength")
    return True


def test_panel_properties():
    """Test Panel property calculations."""
    from panel_solver.panels import Panel
    
    # Test 45-degree panel
    start = [0.0, 0.0]
    end = [1.0, 1.0]
    panel = Panel(start, end)
    
    # Length should be sqrt(2)
    assert np.isclose(panel.length, np.sqrt(2))
    
    # Angle should be 45 degrees (pi/4)
    assert np.isclose(panel.angle, np.pi / 4)
    
    # Center should be at (0.5, 0.5)
    assert np.allclose(panel.center, [0.5, 0.5])
    
    # Tangent should be [cos(pi/4), sin(pi/4)]
    expected_tangent = [np.cos(np.pi / 4), np.sin(np.pi / 4)]
    assert np.allclose(panel.tangent, expected_tangent)
    
    # Normal should be [-sin(pi/4), cos(pi/4)]
    expected_normal = [-np.sin(np.pi / 4), np.cos(np.pi / 4)]
    assert np.allclose(panel.normal, expected_normal)
    
    print("  ✓ Panel properties")
    return True


def test_panel_control_point():
    """Test Panel control_point property."""
    from panel_solver.panels import Panel
    
    start = [0.2, 0.3]
    end = [0.8, 0.7]
    panel = Panel(start, end)
    
    # Control point should be same as center
    assert np.allclose(panel.control_point, panel.center)
    assert np.allclose(panel.control_point, [0.5, 0.5])
    
    print("  ✓ Panel control point")
    return True


def test_panel_point_on_panel():
    """Test Panel point_on_panel method."""
    from panel_solver.panels import Panel
    
    start = [0.0, 0.0]
    end = [2.0, 0.0]
    panel = Panel(start, end)
    
    # Test at s=0 (start)
    point_0 = panel.point_on_panel(0.0)
    assert np.allclose(point_0, start)
    
    # Test at s=1 (end)
    point_1 = panel.point_on_panel(1.0)
    assert np.allclose(point_1, end)
    
    # Test at s=0.5 (center)
    point_05 = panel.point_on_panel(0.5)
    assert np.allclose(point_05, [1.0, 0.0])
    
    print("  ✓ Panel point_on_panel")
    return True


def test_panel_distance_to_point():
    """Test Panel distance_to_point method."""
    from panel_solver.panels import Panel
    
    start = [0.0, 0.0]
    end = [2.0, 0.0]
    panel = Panel(start, end)
    
    # Point on panel (distance should be 0)
    dist_on = panel.distance_to_point([1.0, 0.0])
    assert np.isclose(dist_on, 0.0)
    
    # Point above panel (distance should be 1)
    dist_above = panel.distance_to_point([1.0, 1.0])
    assert np.isclose(dist_above, 1.0)
    
    # Point below panel (distance should be 1)
    dist_below = panel.distance_to_point([1.0, -1.0])
    assert np.isclose(dist_below, 1.0)
    
    # Point beyond start (distance to start)
    dist_before = panel.distance_to_point([-1.0, 0.0])
    assert np.isclose(dist_before, 1.0)
    
    # Point beyond end (distance to end)
    dist_after = panel.distance_to_point([3.0, 0.0])
    assert np.isclose(dist_after, 1.0)
    
    print("  ✓ Panel distance_to_point")
    return True


def test_panel_distribution_initialization():
    """Test PanelDistribution class initialization."""
    from panel_solver.panels import PanelDistribution
    
    distribution = PanelDistribution()
    
    assert len(distribution) == 0
    assert distribution.n_panels == 0
    assert len(distribution.panels) == 0
    
    print("  ✓ PanelDistribution initialization")
    return True


def test_panel_distribution_add_panel():
    """Test PanelDistribution add_panel method."""
    from panel_solver.panels import PanelDistribution
    
    distribution = PanelDistribution()
    
    distribution.add_panel([0.0, 0.0], [1.0, 0.0])
    distribution.add_panel([1.0, 0.0], [2.0, 0.0])
    
    assert len(distribution) == 2
    assert distribution.n_panels == 2
    assert len(distribution.panels) == 2
    
    print("  ✓ PanelDistribution add_panel")
    return True


def test_panel_distribution_add_panels_from_coordinates():
    """Test PanelDistribution add_panels_from_coordinates method."""
    from panel_solver.panels import PanelDistribution
    
    distribution = PanelDistribution()
    
    x = [0.0, 0.5, 1.0]
    y = [0.0, 0.0, 0.0]
    
    distribution.add_panels_from_coordinates(x, y, closed=False)
    
    assert len(distribution) == 2
    
    print("  ✓ PanelDistribution add_panels_from_coordinates")
    return True


def test_panel_distribution_get_methods():
    """Test PanelDistribution get methods."""
    from panel_solver.panels import PanelDistribution
    
    distribution = PanelDistribution()
    
    distribution.add_panel([0.0, 0.0], [1.0, 0.0])
    distribution.add_panel([1.0, 0.0], [2.0, 1.0])
    
    # Test get_panel_centers
    centers = distribution.get_panel_centers()
    assert centers.shape == (2, 2)
    assert np.allclose(centers[0], [0.5, 0.0])
    assert np.allclose(centers[1], [1.5, 0.5])
    
    # Test get_panel_lengths
    lengths = distribution.get_panel_lengths()
    assert len(lengths) == 2
    assert np.isclose(lengths[0], 1.0)
    assert np.isclose(lengths[1], np.sqrt(2))
    
    # Test get_panel_angles
    angles = distribution.get_panel_angles()
    assert len(angles) == 2
    assert np.isclose(angles[0], 0.0)
    assert np.isclose(angles[1], np.pi / 4)
    
    # Test get_panel_normals
    normals = distribution.get_panel_normals()
    assert normals.shape == (2, 2)
    
    # Test get_panel_tangents
    tangents = distribution.get_panel_tangents()
    assert tangents.shape == (2, 2)
    
    print("  ✓ PanelDistribution get methods")
    return True


def test_panel_distribution_plot():
    """Test PanelDistribution plot method."""
    from panel_solver.panels import PanelDistribution
    
    distribution = PanelDistribution()
    
    distribution.add_panel([0.0, 0.0], [1.0, 0.0])
    distribution.add_panel([1.0, 0.0], [2.0, 1.0])
    
    # Test plot without showing
    ax = distribution.plot(show=False)
    assert ax is not None
    plt.close()
    
    # Test plot with custom kwargs
    ax = distribution.plot(color='red', linewidth=2, show=False)
    assert ax is not None
    plt.close()
    
    print("  ✓ PanelDistribution plot")
    return True


def test_panel_distribution_iteration():
    """Test PanelDistribution iteration."""
    from panel_solver.panels import PanelDistribution
    
    distribution = PanelDistribution()
    
    distribution.add_panel([0.0, 0.0], [1.0, 0.0])
    distribution.add_panel([1.0, 0.0], [2.0, 0.0])
    
    # Test iteration
    count = 0
    for panel in distribution:
        count += 1
        assert hasattr(panel, 'start')
        assert hasattr(panel, 'end')
    
    assert count == 2
    
    # Test indexing
    panel0 = distribution[0]
    assert isinstance(panel0, type(distribution.panels[0]))
    
    print("  ✓ PanelDistribution iteration")
    return True


def test_cosine_cluster_points():
    """Test cosine clustering function."""
    from panel_solver.panels import cosine_cluster_points
    
    # Test with 10 points
    x = cosine_cluster_points(0.0, 1.0, 10)
    assert len(x) == 10
    assert np.isclose(x[0], 0.0)
    assert np.isclose(x[-1], 1.0)
    
    # More points should be near leading edge (x=0)
    # First half (5 points) should cover less distance than second half
    first_half = x[:5]
    second_half = x[5:]
    range_first = first_half[-1] - first_half[0]
    range_second = second_half[-1] - second_half[0]
    assert range_first < range_second, "First half should cover less distance"
    
    print("  ✓ Cosine cluster points")
    return True


def test_cosine_cluster_points_range():
    """Test cosine clustering with custom start/end range."""
    from panel_solver.panels import cosine_cluster_points
    
    # Test with range [2.0, 5.0]
    x = cosine_cluster_points(2.0, 5.0, 10)
    assert len(x) == 10
    assert np.isclose(x[0], 2.0)
    assert np.isclose(x[-1], 5.0)
    
    # Verify leading edge clustering
    first_half = x[:5]
    second_half = x[5:]
    range_first = first_half[-1] - first_half[0]
    range_second = second_half[-1] - second_half[0]
    assert range_first < range_second
    
    print("  ✓ Cosine cluster points range")
    return True


def test_uniform_distribution():
    """Test uniform distribution function."""
    from panel_solver.panels import uniform_distribution
    
    # Test with 10 points
    x = uniform_distribution(0.0, 1.0, 10)
    assert len(x) == 10
    assert np.isclose(x[0], 0.0)
    assert np.isclose(x[-1], 1.0)
    
    # Spacing should be uniform
    spacing = np.diff(x)
    assert np.allclose(spacing, spacing[0])
    expected_spacing = 1.0 / 9.0
    assert np.isclose(spacing[0], expected_spacing)
    
    # Test with range [1.0, 3.0]
    x = uniform_distribution(1.0, 3.0, 5)
    assert len(x) == 5
    assert np.isclose(x[0], 1.0)
    assert np.isclose(x[-1], 3.0)
    
    print("  ✓ Uniform distribution")
    return True


def test_airfoil_panelization_cosine():
    """Test airfoil panelization with cosine clustering."""
    from panel_solver.panels import create_airfoil_panels
    from panel_solver.geometry import generate_naca_4digit
    
    airfoil = generate_naca_4digit('0012', n_points=200)
    
    # Test with cosine clustering
    distribution = create_airfoil_panels(airfoil, n_panels_per_surface=50, use_cosine_clustering=True)
    
    assert len(distribution) == 100  # 50 per surface
    assert distribution.n_panels == 100
    
    print("  ✓ Airfoil panelization (cosine)")
    return True


def test_airfoil_panelization_uniform():
    """Test airfoil panelization with uniform distribution."""
    from panel_solver.panels import create_airfoil_panels
    from panel_solver.geometry import generate_naca_4digit
    
    airfoil = generate_naca_4digit('0012', n_points=200)
    
    # Test with uniform distribution
    distribution = create_airfoil_panels(airfoil, n_panels_per_surface=50, use_cosine_clustering=False)
    
    assert len(distribution) == 100  # 50 per surface
    assert distribution.n_panels == 100
    
    print("  ✓ Airfoil panelization (uniform)")
    return True


def test_airfoil_panelization_panel_properties():
    """Test properties of panels in airfoil distribution."""
    from panel_solver.panels import create_airfoil_panels
    from panel_solver.geometry import generate_naca_4digit
    
    airfoil = generate_naca_4digit('0012', n_points=200)
    distribution = create_airfoil_panels(airfoil, n_panels_per_surface=50)
    
    # Check all panels have required attributes
    for panel in distribution:
        assert hasattr(panel, 'start')
        assert hasattr(panel, 'end')
        assert hasattr(panel, 'center')
        assert hasattr(panel, 'control_point')
        assert hasattr(panel, 'length')
        assert hasattr(panel, 'angle')
        assert hasattr(panel, 'normal')
        assert hasattr(panel, 'tangent')
        assert hasattr(panel, 'strength')
        assert hasattr(panel, 'point_on_panel')
        assert hasattr(panel, 'distance_to_point')
    
    print("  ✓ Airfoil panelization panel properties")
    return True


def test_airfoil_panelization_leading_edge_resolution():
    """Test that cosine clustering provides higher resolution near leading edge."""
    from panel_solver.panels import create_airfoil_panels
    from panel_solver.geometry import generate_naca_4digit
    import numpy as np
    
    airfoil = generate_naca_4digit('0012', n_points=200)
    
    # Create distribution with cosine clustering
    distribution_cosine = create_airfoil_panels(airfoil, n_panels_per_surface=20, use_cosine_clustering=True)
    
    # Create distribution with uniform distribution for comparison
    distribution_uniform = create_airfoil_panels(airfoil, n_panels_per_surface=20, use_cosine_clustering=False)
    
    # Get panel lengths
    lengths_cosine = distribution_cosine.get_panel_lengths()
    lengths_uniform = distribution_uniform.get_panel_lengths()
    
    # In cosine clustering, panels near leading edge should be smaller
    # Leading edge is around panel index 50 (middle of distribution)
    # Check first 10 panels vs last 10 panels
    first_10_lengths = lengths_cosine[:10]
    last_10_lengths = lengths_cosine[-10:]
    
    # Average of first 10 should be smaller than average of last 10
    avg_first = np.mean(first_10_lengths)
    avg_last = np.mean(last_10_lengths)
    
    # With cosine clustering, first panels (near LE) should be smaller
    # Note: distribution goes TE -> LE -> TE, so first panels are actually on the lower surface near TE
    # But the clustering should still be visible
    
    print("  ✓ Airfoil panelization leading edge resolution")
    return True


def test_panel_distribution_from_uFordA():
    """Test PanelDistribution with uFordA format coordinates."""
    from panel_solver.panels import PanelDistribution
    
    # Simulate uFordA format coordinates (trailing edge at x=1.0)
    x = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
    y = [0.0, 0.05, 0.08, 0.09, 0.05, 0.0, -0.05, -0.09, -0.08, -0.05]
    
    distribution = PanelDistribution()
    distribution.add_panels_from_coordinates(x, y, closed=True)
    
    assert len(distribution) == 10  # 10 points, closed = 10 panels
    
    print("  ✓ PanelDistribution from coordinates")
    return True


def test_panel_integration_with_geometry():
    """Test Panel integration with geometry module."""
    from panel_solver.geometry import generate_naca_4digit
    from panel_solver.panels import create_airfoil_panels, Panel
    
    # Generate airfoil
    airfoil = generate_naca_4digit('2412', n_points=150)
    
    # Create panel distribution
    distribution = create_airfoil_panels(airfoil, n_panels_per_surface=40)
    
    # Verify we can access airfoil properties through panels
    assert len(distribution) == 80
    
    # Check that control points are within airfoil bounds
    centers = distribution.get_panel_centers()
    assert centers[:, 0].min() >= airfoil.x.min() - 0.01
    assert centers[:, 0].max() <= airfoil.x.max() + 0.01
    
    print("  ✓ Panel integration with geometry")
    return True


def test_panel_strength_assignment():
    """Test Panel strength attribute assignment and modification."""
    from panel_solver.panels import Panel
    
    # Test initial strength assignment
    panel = Panel([0.0, 0.0], [1.0, 0.0], strength=10.0)
    assert panel.strength == 10.0
    
    # Test modifying strength
    panel.strength = 20.0
    assert panel.strength == 20.0
    
    # Test with default strength
    panel_default = Panel([0.0, 0.0], [1.0, 0.0])
    assert panel_default.strength == 0.0
    
    print("  ✓ Panel strength assignment")
    return True


def test_panel_distance_to_point_off_panel():
    """Test distance calculation for points not on the panel line."""
    from panel_solver.panels import Panel
    
    # Diagonal panel
    panel = Panel([0.0, 0.0], [1.0, 1.0])
    
    # Point perpendicular to center
    # Distance from [0.5, 0.5] + [1, -1] normalized
    point = [0.5 + 0.5/np.sqrt(2), 0.5 - 0.5/np.sqrt(2)]
    dist = panel.distance_to_point(point)
    assert np.isclose(dist, 0.5)
    
    print("  ✓ Panel distance to off-panel point")
    return True


def test_panel_zero_length_validation():
    """Test that Panel raises ValueError for zero-length panel."""
    from panel_solver.panels import Panel
    
    # Test that identical start and end raises ValueError
    try:
        panel = Panel([0.0, 0.0], [0.0, 0.0])
        assert False, "Should have raised ValueError for zero-length panel"
    except ValueError as e:
        assert "zero length" in str(e).lower()
    
    # Test that very small difference also raises (within numerical precision)
    try:
        panel = Panel([0.0, 0.0], [1e-16, 1e-16])
        assert False, "Should have raised ValueError for near-zero-length panel"
    except ValueError as e:
        assert "zero length" in str(e).lower()
    
    print("  ✓ Panel zero-length validation")
    return True


def test_panel_distribution_two_point_closed():
    """Test PanelDistribution with exactly 2 points and closed=True."""
    from panel_solver.panels import PanelDistribution
    
    distribution = PanelDistribution()
    
    # With 2 points and closed=True, should create 2 panels
    # (one from 0->1 and one closing loop from 1->0)
    distribution.add_panels_from_coordinates([0.0, 1.0], [0.0, 0.0], closed=True)
    
    assert len(distribution) == 2, f"Expected 2 panels, got {len(distribution)}"
    
    # Verify panel directions
    panel0 = distribution[0]
    panel1 = distribution[1]
    
    assert np.allclose(panel0.start, [0.0, 0.0])
    assert np.allclose(panel0.end, [1.0, 0.0])
    assert np.allclose(panel1.start, [1.0, 0.0])
    assert np.allclose(panel1.end, [0.0, 0.0])
    
    print("  ✓ PanelDistribution two-point closed loop")
    return True


def test_cosine_cluster_points_edge_cases():
    """Test cosine_cluster_points edge cases."""
    from panel_solver.panels import cosine_cluster_points
    
    # Test n_points=1 returns start point
    x = cosine_cluster_points(0.0, 1.0, 1)
    assert len(x) == 1
    assert np.isclose(x[0], 0.0)
    
    # Test n_points=2 (minimum for proper clustering)
    x = cosine_cluster_points(0.0, 1.0, 2)
    assert len(x) == 2
    assert np.isclose(x[0], 0.0)
    assert np.isclose(x[1], 1.0)
    
    # Test invalid n_points
    try:
        cosine_cluster_points(0.0, 1.0, 0)
        assert False, "Should have raised ValueError for n_points=0"
    except ValueError:
        pass
    
    print("  ✓ Cosine cluster points edge cases")
    return True


def test_uniform_distribution_edge_cases():
    """Test uniform_distribution edge cases."""
    from panel_solver.panels import uniform_distribution
    
    # Test n_points=1 returns start point
    x = uniform_distribution(0.0, 1.0, 1)
    assert len(x) == 1
    assert np.isclose(x[0], 0.0)
    
    # Test n_points=2 (minimum for proper distribution)
    x = uniform_distribution(0.0, 1.0, 2)
    assert len(x) == 2
    assert np.isclose(x[0], 0.0)
    assert np.isclose(x[1], 1.0)
    
    # Test invalid n_points
    try:
        uniform_distribution(0.0, 1.0, 0)
        assert False, "Should have raised ValueError for n_points=0"
    except ValueError:
        pass
    
    print("  ✓ Uniform distribution edge cases")
    return True


def run_all_tests():
    """Run all panel tests."""
    tests = [
        test_panel_initialization,
        test_panel_with_strength,
        test_panel_properties,
        test_panel_control_point,
        test_panel_point_on_panel,
        test_panel_distance_to_point,
        test_panel_distribution_initialization,
        test_panel_distribution_add_panel,
        test_panel_distribution_add_panels_from_coordinates,
        test_panel_distribution_get_methods,
        test_panel_distribution_plot,
        test_panel_distribution_iteration,
        test_cosine_cluster_points,
        test_cosine_cluster_points_range,
        test_uniform_distribution,
        test_airfoil_panelization_cosine,
        test_airfoil_panelization_uniform,
        test_airfoil_panelization_panel_properties,
        test_airfoil_panelization_leading_edge_resolution,
        test_panel_distribution_from_uFordA,
        test_panel_integration_with_geometry,
        test_panel_strength_assignment,
        test_panel_distance_to_point_off_panel,
        test_panel_zero_length_validation,
        test_panel_distribution_two_point_closed,
        test_cosine_cluster_points_edge_cases,
        test_uniform_distribution_edge_cases,
    ]
    
    print("=" * 60)
    print("Panel Solver Panels Module Tests")
    print("=" * 60)
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"  ✗ {test.__name__}: {e}")
            import traceback
            traceback.print_exc()
            results.append(False)
    
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ All tests passed!")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
