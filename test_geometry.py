#!/usr/bin/env python3
"""
Test suite for panel_solver.geometry module.

Tests:
    - Airfoil class methods
    - NACA airfoil generation (4-digit and 5-digit)
    - Airfoil file loading
    - Coordinate transformations
    - Panel discretization
    - Plotting functions
"""

import sys
import os
import tempfile
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt


def test_airfoil_initialization():
    """Test Airfoil class initialization."""
    from panel_solver.geometry import Airfoil
    
    # Test basic initialization
    x = [0.0, 0.5, 1.0, 0.5, 0.0]
    y = [0.0, 0.1, 0.0, -0.1, 0.0]
    airfoil = Airfoil(x, y, name="Test")
    
    assert airfoil.name == "Test"
    assert len(airfoil.x) == 5
    assert len(airfoil.y) == 5
    assert np.isclose(airfoil.leading_edge[0], 0.0)
    assert np.isclose(airfoil.trailing_edge[0], 1.0)
    
    print("  ✓ Airfoil initialization")
    return True


def test_airfoil_properties():
    """Test Airfoil property calculations."""
    from panel_solver.geometry import generate_naca_4digit
    
    # Test with symmetric airfoil
    airfoil = generate_naca_4digit('0012', n_points=100)
    
    # Max thickness should be approximately 0.12 (12% of chord)
    max_t, x_at_max_t = airfoil.max_thickness()
    assert np.isclose(max_t, 0.12, atol=0.001), f"Expected max thickness ~0.12, got {max_t}"
    assert 0.2 < x_at_max_t < 0.4, f"Max thickness should be around x/c=0.3, got {x_at_max_t}"
    
    # Max camber should be 0 for symmetric airfoil
    max_c, x_at_max_c = airfoil.max_camber()
    assert np.isclose(max_c, 0.0, atol=0.001), f"Expected max camber ~0, got {max_c}"
    
    # Chord length should be approximately 1
    chord = airfoil.chord()
    assert np.isclose(chord, 1.0, atol=0.01), f"Expected chord ~1, got {chord}"
    
    print("  ✓ Airfoil properties (thickness, camber, chord)")
    return True


def test_naca_4digit_symmetric():
    """Test NACA 4-digit symmetric airfoil generation."""
    from panel_solver.geometry import generate_naca_4digit
    
    # Test various symmetric airfoils
    test_cases = ['0005', '0008', '0010', '0012', '0015', '0020']
    
    for digits in test_cases:
        airfoil = generate_naca_4digit(digits, n_points=100)
        assert f"NACA {digits}" == airfoil.name
        
        # Check thickness
        expected_thickness = int(digits[2:]) * 0.01
        max_t, _ = airfoil.max_thickness()
        assert np.isclose(max_t, expected_thickness, atol=0.002)
        
        # Max camber should be zero
        max_c, _ = airfoil.max_camber()
        assert np.isclose(max_c, 0.0, atol=0.001)
    
    print("  ✓ NACA 4-digit symmetric airfoil generation")
    return True


def test_naca_4digit_cambered():
    """Test NACA 4-digit cambered airfoil generation."""
    from panel_solver.geometry import generate_naca_4digit
    
    # Test cambered airfoils
    test_cases = [
        ('1208', 0.01, 0.20, 0.08),  # 1% camber, ~20% loc (actual), 8% thick
        ('2412', 0.02, 0.40, 0.12),  # 2% camber, ~40% loc (actual), 12% thick
    ]
    
    for digits, expected_camber, expected_camber_loc, expected_thickness in test_cases:
        airfoil = generate_naca_4digit(digits, n_points=150)
        
        max_c, x_c = airfoil.max_camber()
        assert np.isclose(max_c, expected_camber, atol=0.002), f"Camber mismatch for {digits}"
        assert np.isclose(x_c, expected_camber_loc, atol=0.05), f"Camber location mismatch for {digits}"
        
        max_t, _ = airfoil.max_thickness()
        assert np.isclose(max_t, expected_thickness, atol=0.002)
    
    print("  ✓ NACA 4-digit cambered airfoil generation")
    return True


def test_naca_5digit():
    """Test NACA 5-digit airfoil generation."""
    from panel_solver.geometry import generate_naca_5digit
    
    # Test 5-digit airfoil
    airfoil = generate_naca_5digit('23012', n_points=150)
    assert airfoil.name == "NACA 23012"
    
    # Max thickness should be approximately 0.12
    max_t, _ = airfoil.max_thickness()
    assert np.isclose(max_t, 0.12, atol=0.005)  # More tolerance for 5-digit
    
    print("  ✓ NACA 5-digit airfoil generation")
    return True


def test_naca_error_handling():
    """Test error handling in NACA generation."""
    from panel_solver.geometry import generate_naca_4digit, generate_naca_5digit
    
    # Invalid 4-digit string
    try:
        generate_naca_4digit('001', n_points=100)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    
    # Invalid 5-digit string
    try:
        generate_naca_5digit('0001', n_points=100)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    
    print("  ✓ NACA error handling")
    return True


def test_airfoil_file_loading():
    """Test airfoil file loading from data files."""
    from panel_solver.geometry import load_airfoil_from_uFordA, load_airfoil_from_MODES, load_airfoil_from_file
    
    # Create temporary test files
    with tempfile.NamedTemporaryFile(mode='w', suffix='.dat', delete=False) as f:
        f.write("# Test airfoil\n")
        f.write("0.0 0.0\n")
        f.write("0.5 0.1\n")
        f.write("1.0 0.0\n")
        f.write("0.5 -0.1\n")
        f.write("0.0 0.0\n")
        temp_file = f.name
    
    try:
        # Test uFordA loading
        airfoil = load_airfoil_from_uFordA(temp_file)
        assert len(airfoil.x) == 4  # Remove duplicate point
        assert airfoil.name == os.path.splitext(os.path.basename(temp_file))[0]
        
        print("  ✓ Airfoil uFordA file loading")
    finally:
        os.unlink(temp_file)
    
    # Create MODES format file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.dat', delete=False) as f:
        f.write("MODES, 4\n")
        f.write("0.0 0.0\n")
        f.write("0.5 0.1\n")
        f.write("1.0 0.0\n")
        f.write("0.5 -0.1\n")
        temp_file = f.name
    
    try:
        # Test MODES loading
        airfoil = load_airfoil_from_MODES(temp_file)
        assert len(airfoil.x) == 4
        assert airfoil.name == os.path.splitext(os.path.basename(temp_file))[0]
        
        print("  ✓ Airfoil MODES file loading")
    finally:
        os.unlink(temp_file)
    
    # Test auto-detect loading
    with tempfile.NamedTemporaryFile(mode='w', suffix='.dat', delete=False) as f:
        f.write("0.0 0.0\n")
        f.write("0.5 0.1\n")
        f.write("1.0 0.0\n")
        temp_file = f.name
    
    try:
        airfoil = load_airfoil_from_file(temp_file, auto_detect=True)
        assert len(airfoil.x) == 3
        print("  ✓ Airfoil auto-detect file loading")
    finally:
        os.unlink(temp_file)
    
    print("  ✓ Airfoil file loading")
    return True


def test_airfoil_file_error_handling():
    """Test error handling in file loading."""
    from panel_solver.geometry import load_airfoil_from_file
    
    # Non-existent file
    try:
        load_airfoil_from_file('/nonexistent/file.dat')
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass
    
    # Empty file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.dat', delete=False) as f:
        f.write("\n")
        temp_file = f.name
    
    try:
        load_airfoil_from_file(temp_file)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    finally:
        os.unlink(temp_file)
    
    print("  ✓ Airfoil file loading error handling")
    return True


def test_coordinate_transformations():
    """Test coordinate transformation functions."""
    from panel_solver.geometry import (
        generate_naca_4digit, 
        transform_rotate, 
        transform_translate,
        transform_scale
    )
    
    airfoil = generate_naca_4digit('0012', n_points=50)
    original_x = airfoil.x.copy()
    original_y = airfoil.y.copy()
    
    # Test rotation
    angle_deg = 45
    rotated = transform_rotate(airfoil, angle_deg)
    assert len(rotated.x) == len(original_x)
    
    # Test rotation about specific point
    center = [0.5, 0.0]
    rotated_center = transform_rotate(airfoil, angle_deg, center=center)
    assert len(rotated_center.x) == len(original_x)
    
    # Test translation
    dx, dy = 0.1, 0.05
    translated = transform_translate(airfoil, dx, dy)
    assert np.allclose(translated.x, original_x + dx)
    assert np.allclose(translated.y, original_y + dy)
    
    # Test scaling
    scale_factor = 2.0
    scaled = transform_scale(airfoil, scale_factor)
    assert np.allclose(scaled.x, original_x * scale_factor)
    assert np.allclose(scaled.y, original_y * scale_factor)
    
    # Test combined transformations
    # Note: scale(translate(x)) = scale * (x + dx), not x + dx
    # The test verifies the composition is mathematically correct
    scaled_back = transform_scale(translated, 0.5)
    assert np.allclose(scaled_back.x, (original_x + dx) * 0.5)
    assert np.allclose(scaled_back.y, (original_y + dy) * 0.5)
    
    # Test that scale by 1.0 returns original + translation
    identity_scaled = transform_scale(translated, 1.0)
    assert np.allclose(identity_scaled.x, original_x + dx)
    assert np.allclose(identity_scaled.y, original_y + dy)
    
    print("  ✓ Coordinate transformations")
    return True


def test_panel_discretization():
    """Test panel discretization functions."""
    from panel_solver.geometry import (
        generate_naca_4digit,
        discretize_airfoil,
        clustering_distribution,
        create_panel_distribution
    )
    
    airfoil = generate_naca_4digit('0012', n_points=200)
    
    # Test discretize_airfoil with different clusterings
    # Note: discretize_airfoil returns n_panels+1 points to define n_panels segments
    for clustering in ['cosine', 'uniform', 'tan']:
        x, y = discretize_airfoil(airfoil, n_panels=60, clustering=clustering)
        assert len(x) == 61  # 60 panels = 61 endpoints
        assert len(y) == 61
    
    # Test with more panels
    x, y = discretize_airfoil(airfoil, n_panels=100, clustering='cosine')
    assert len(x) == 101  # 100 panels = 101 endpoints
    
    print("  ✓ Panel discretization")
    return True


def test_clustering_distribution():
    """Test clustering distribution functions."""
    from panel_solver.geometry import clustering_distribution
    
    # Test cosine clustering
    x_cosine = clustering_distribution(50, 'cosine')
    assert len(x_cosine) == 50
    assert np.isclose(x_cosine[0], 0.0)
    assert np.isclose(x_cosine[-1], 1.0)
    # More points near leading edge (x=0)
    # Check that first half has more points than second half
    first_half = x_cosine[:25]
    second_half = x_cosine[25:]
    assert first_half[-1] - first_half[0] < second_half[-1] - second_half[0]
    
    # Test uniform clustering
    x_uniform = clustering_distribution(50, 'uniform')
    assert len(x_uniform) == 50
    assert np.isclose(x_uniform[0], 0.0)
    assert np.isclose(x_uniform[-1], 1.0)
    # Uniform spacing
    spacing = np.diff(x_uniform)
    assert np.allclose(spacing, spacing[0])
    
    # Test tan clustering
    x_tan = clustering_distribution(50, 'tan')
    assert len(x_tan) == 50
    assert np.isclose(x_tan[0], 0.0)
    assert np.isclose(x_tan[-1], 1.0, atol=0.01)
    
    print("  ✓ Clustering distribution")
    return True


def test_plot_airfoil():
    """Test airfoil plotting functions."""
    from panel_solver.geometry import (
        generate_naca_4digit,
        plot_airfoil,
        plot_airfoil_with_panels
    )
    from panel_solver.geometry import create_panel_distribution
    
    airfoil = generate_naca_4digit('0012', n_points=100)
    
    # Test basic plotting
    ax = plot_airfoil(airfoil, show=False)
    assert ax is not None
    plt.close()
    
    # Test with customkwargs
    ax = plot_airfoil(airfoil, color='red', linewidth=2, show=False)
    assert ax is not None
    plt.close()
    
    # Test plotting with panels
    panels = create_panel_distribution(airfoil, n_panels=50)
    ax = plot_airfoil_with_panels(airfoil, panels, show=False)
    assert ax is not None
    plt.close()
    
    # Test overlay plotting
    airfoil2 = generate_naca_4digit('2412', n_points=100)
    ax = plot_airfoil(airfoil, show=False)
    plot_airfoil(airfoil2, ax=ax, color='red', show=False)
    assert ax is not None
    plt.close()
    
    print("  ✓ Airfoil plotting")
    return True


def test_backward_compatibility():
    """Test backward compatibility aliases."""
    from panel_solver.geometry import generate_naca_airfoil
    
    # Test that generate_naca_airfoil is an alias
    airfoil = generate_naca_airfoil('0012', n_points=100)
    assert airfoil.name == "NACA 0012"
    
    print("  ✓ Backward compatibility")
    return True


def test_airfoil_normalized_coordinates():
    """Test normalized coordinate methods."""
    from panel_solver.geometry import generate_naca_4digit
    
    airfoil = generate_naca_4digit('0012', n_points=100)
    
    # Test normalized_coordinates
    x_norm, y_norm = airfoil.normalized_coordinates()
    chord = airfoil.chord()
    assert np.allclose(x_norm, airfoil.x / chord)
    assert np.allclose(y_norm, airfoil.y / chord)
    
    print("  ✓ Airfoil normalized coordinates")
    return True


def test_airfoil_surface_points():
    """Test surface point generation."""
    from panel_solver.geometry import generate_naca_4digit
    
    airfoil = generate_naca_4digit('0012', n_points=100)
    
    # Test surface_points
    x, y = airfoil.surface_points(n_points=50)
    assert len(x) == 50
    assert len(y) == 50
    
    print("  ✓ Airfoil surface points")
    return True


def test_airfoil_camber_at():
    """Test camber calculation at specific points."""
    from panel_solver.geometry import generate_naca_4digit
    
    airfoil = generate_naca_4digit('2412', n_points=150)
    
    # Test camber_at
    camber_05 = airfoil.camber_at(0.5)
    assert isinstance(camber_05, (float, np.floating))
    
    camber_025 = airfoil.camber_at(0.25)
    assert isinstance(camber_025, (float, np.floating))
    
    print("  ✓ Airfoil camber at specific points")
    return True


def test_airfoil_thickness_method():
    """Test thickness calculation at specific points."""
    from panel_solver.geometry import generate_naca_4digit
    
    airfoil = generate_naca_4digit('0012', n_points=150)
    
    # Test thickness at various x/c positions
    t_01 = airfoil.thickness(0.1)
    assert isinstance(t_01, (float, np.floating))
    assert t_01 > 0
    
    t_05 = airfoil.thickness(0.5)
    assert isinstance(t_05, (float, np.floating))
    
    t_09 = airfoil.thickness(0.9)
    assert isinstance(t_09, (float, np.floating))
    
    # Thickness should be positive everywhere and zero(ish) at trailing edge
    assert t_01 > t_09, "Thicker near LE than at TE"
    
    print("  ✓ Airfoil thickness method")
    return True


def run_all_tests():
    """Run all geometry tests."""
    tests = [
        test_airfoil_initialization,
        test_airfoil_properties,
        test_naca_4digit_symmetric,
        test_naca_4digit_cambered,
        test_naca_5digit,
        test_naca_error_handling,
        test_airfoil_file_loading,
        test_airfoil_file_error_handling,
        test_coordinate_transformations,
        test_panel_discretization,
        test_clustering_distribution,
        test_plot_airfoil,
        test_backward_compatibility,
        test_airfoil_normalized_coordinates,
        test_airfoil_surface_points,
        test_airfoil_camber_at,
        test_airfoil_thickness_method,
    ]
    
    print("=" * 60)
    print("Panel Solver Geometry Module Tests")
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
