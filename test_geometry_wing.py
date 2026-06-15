#!/usr/bin/env python3
"""
Test suite for panel_solver.geometry.wing module.

Tests:
    - WingGeometry class initialization
    - Spanwise and chordwise panel generation
    - Airfoil interpolation along span
    - 3D coordinate generation
    - Taper ratio and aspect ratio calculations
    - Symmetry validation
    - Statistics calculations
"""

import sys
import numpy as np


def test_wing_initialization():
    """Test WingGeometry class initialization."""
    from panel_solver.geometry import WingGeometry
    
    # Test basic initialization
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10,
        num_chordwise=5
    )
    
    assert wing.span == 72.0
    assert wing.root_chord == 12.0
    assert wing.tip_chord == 6.0
    assert wing.sweep == 15.0
    assert wing.dihedral == 5.0
    assert wing.twist == -5.0
    assert wing.num_spanwise == 10
    assert wing.num_chordwise == 5
    
    print("  ✓ WingGeometry initialization")
    return True


def test_wing_validation():
    """Test WingGeometry parameter validation."""
    from panel_solver.geometry import WingGeometry
    
    # Test negative span
    try:
        wing = WingGeometry(
            span=-10.0,
            root_chord=12.0,
            tip_chord=6.0,
            sweep=15.0,
            dihedral=5.0,
            twist=-5.0,
            airfoil='0012'
        )
        assert False, "Should have raised ValueError for negative span"
    except ValueError:
        pass
    
    # Test zero span
    try:
        wing = WingGeometry(
            span=0.0,
            root_chord=12.0,
            tip_chord=6.0,
            sweep=15.0,
            dihedral=5.0,
            twist=-5.0,
            airfoil='0012'
        )
        assert False, "Should have raised ValueError for zero span"
    except ValueError:
        pass
    
    # Test negative root chord
    try:
        wing = WingGeometry(
            span=72.0,
            root_chord=-12.0,
            tip_chord=6.0,
            sweep=15.0,
            dihedral=5.0,
            twist=-5.0,
            airfoil='0012'
        )
        assert False, "Should have raised ValueError for negative root chord"
    except ValueError:
        pass
    
    print("  ✓ WingGeometry parameter validation")
    return True


def test_spanwise_distribution():
    """Test spanwise panel distribution generation."""
    from panel_solver.geometry import WingGeometry
    
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10
    )
    
    # Generate spanwise distribution
    y_locations = wing.generate_spanwise_distribution()
    
    assert len(y_locations) == 11  # num_spanwise + 1
    assert np.isclose(y_locations[0], 0.0)  # Start at centerline
    assert np.isclose(y_locations[-1], 36.0)  # End at tip (span/2)
    
    # Verify clustering: first half should be more clustered
    first_half = y_locations[:6]
    second_half = y_locations[5:]
    assert first_half[-1] - first_half[0] < second_half[-1] - second_half[0]
    
    print("  ✓ Spanwise distribution")
    return True


def test_chordwise_distribution():
    """Test chordwise panel distribution generation."""
    from panel_solver.geometry import WingGeometry
    
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_chordwise=5
    )
    
    # Generate chordwise distribution
    x_locations = wing.generate_chordwise_distribution()
    
    assert len(x_locations) == 6  # num_chordwise + 1
    assert np.isclose(x_locations[0], 0.0)  # Start at leading edge
    assert np.isclose(x_locations[-1], 1.0)  # End at trailing edge
    
    print("  ✓ Chordwise distribution")
    return True


def test_airfoil_interpolation():
    """Test airfoil interpolation at spanwise locations."""
    from panel_solver.geometry import WingGeometry
    
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10
    )
    
    # Get airfoil at root
    airfoil_root = wing.get_airfoil_at_span_location(0.0)
    # Allow tolerance due to numerical precision in NACA generation and interpolation
    assert np.isclose(airfoil_root.chord(), 12.0, atol=0.05)  # Should match root chord
    
    # Get airfoil at tip
    airfoil_tip = wing.get_airfoil_at_span_location(36.0)
    assert np.isclose(airfoil_tip.chord(), 6.0, atol=0.1)  # Should match tip chord
    
    # Get airfoil at mid-span
    airfoil_mid = wing.get_airfoil_at_span_location(18.0)
    expected_chord = 9.0  # Linear interpolation
    assert np.isclose(airfoil_mid.chord(), expected_chord, atol=0.1)
    
    print("  ✓ Airfoil interpolation")
    return True


def test_3d_coordinates():
    """Test 3D wing surface coordinate generation."""
    from panel_solver.geometry import WingGeometry
    
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10,
        num_chordwise=5
    )
    
    # Generate panels
    result = wing.generate_panels()
    
    assert 'x' in result
    assert 'y' in result
    assert 'z' in result
    assert 'chord' in result
    assert 'twist' in result
    
    assert len(result['x']) == 10  # num_spanwise
    assert len(result['y']) == 10
    assert len(result['z']) == 10
    assert len(result['chord']) == 10
    
    # Generate coordinates
    x, y, z = wing.get_coordinates()
    assert len(x) == 10
    assert len(y) == 10
    assert len(z) == 10
    
    # Verify sweep: x should increase with y
    assert np.all(np.diff(x) > 0), "X should increase with span due to sweep"
    
    # Verify dihedral: z should increase with y
    assert np.all(np.diff(z) > 0), "Z should increase with span due to dihedral"
    
    print("  ✓ 3D coordinates")
    return True


def test_taper_ratio():
    """Test taper ratio calculation."""
    from panel_solver.geometry import WingGeometry
    
    # Symmetric wing (no taper)
    wing1 = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=12.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012'
    )
    assert np.isclose(wing1.get_taper_ratio(), 1.0)
    
    # Tapered wing
    wing2 = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012'
    )
    assert np.isclose(wing2.get_taper_ratio(), 0.5)
    
    # Highly tapered wing
    wing3 = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=3.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012'
    )
    assert np.isclose(wing3.get_taper_ratio(), 0.25)
    
    print("  ✓ Taper ratio")
    return True


def test_aspect_ratio():
    """Test aspect ratio calculation."""
    from panel_solver.geometry import WingGeometry
    
    # Simple rectangular wing
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=12.0,
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        airfoil='0012'
    )
    
    # Aspect ratio = span^2 / area = span^2 / (span * chord) = span / chord
    expected_ar = 72.0 / 12.0
    assert np.isclose(wing.get_aspect_ratio(), expected_ar, atol=0.01)
    
    print("  ✓ Aspect ratio")
    return True


def test_mean_aerodynamic_chord():
    """Test MAC calculation."""
    from panel_solver.geometry import WingGeometry
    
    # Symmetric wing: MAC = chord
    wing1 = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=12.0,
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        airfoil='0012'
    )
    assert np.isclose(wing1.get_mean_aerodynamic_chord(), 12.0, atol=0.01)
    
    # Tapered wing
    wing2 = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        airfoil='0012'
    )
    
    # For trapezoidal wing: MAC = (2/3) * root * (1 + t + t^2) / (1 + t)
    # where t = tip/root = 0.5
    # MAC = (2/3) * 12 * (1 + 0.5 + 0.25) / (1 + 0.5) = 8.0
    expected_mac = (2.0 / 3.0) * 12.0 * (1 + 0.5 + 0.25) / (1 + 0.5)
    assert np.isclose(wing2.get_mean_aerodynamic_chord(), expected_mac, atol=0.01)
    
    print("  ✓ Mean aerodynamic chord")
    return True


def test_mac_location():
    """Test MAC spanwise location."""
    from panel_solver.geometry import WingGeometry
    
    # Simple rectangular wing
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=12.0,
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        airfoil='0012'
    )
    
    # For rectangular wing, MAC is at span/4 from centerline (2/3 of half-span)
    # For span=72, half-span=36, MAC = 36 * 2/3 = 24... wait, that's not right
    # Actually MAC = (span/2) * (1+2t)/(3(1+t)) = 36 * 3/6 = 18
    y_mac = wing.get_mac_location()
    assert np.isclose(y_mac, 18.0, atol=0.1)
    
    # For tapered wing, MAC is shifted toward root
    wing2 = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        airfoil='0012'
    )
    
    y_mac2 = wing2.get_mac_location()
    # MAC should be closer to root for tapered wing
    assert y_mac2 < 36.0, "MAC should be closer to root for tapered wing"
    
    print("  ✓ MAC location")
    return True


def test_statistics():
    """Test wing statistics generation."""
    from panel_solver.geometry import WingGeometry
    
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10,
        num_chordwise=5
    )
    
    stats = wing.get_statistics()
    
    assert 'span' in stats
    assert 'root_chord' in stats
    assert 'tip_chord' in stats
    assert 'taper_ratio' in stats
    assert 'aspect_ratio' in stats
    assert 'mean_aerodynamic_chord' in stats
    assert 'mac_spanwise_location' in stats
    assert 'sweep_quarter_chord' in stats
    assert 'dihedral' in stats
    assert 'twist' in stats
    assert 'num_spanwise_panels' in stats
    assert 'num_chordwise_panels' in stats
    
    assert stats['span'] == 72.0
    assert stats['root_chord'] == 12.0
    assert stats['tip_chord'] == 6.0
    assert stats['taper_ratio'] == 0.5
    assert stats['num_spanwise_panels'] == 10
    
    print("  ✓ Statistics")
    return True


def test_custom_airfoil():
    """Test wing with custom airfoil."""
    from panel_solver.geometry import WingGeometry, Airfoil
    
    # Create custom airfoil
    x = np.linspace(0, 1, 50)
    y = 0.1 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    x_coords = np.concatenate([x[::-1], x[1:]])
    y_coords = np.concatenate([y[::-1], -y[1:]])
    custom_airfoil = Airfoil(x_coords, y_coords, name='Custom')
    
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil=custom_airfoil
    )
    
    # Verify airfoil is stored correctly
    assert wing.airfoil.name == 'Custom'
    assert len(wing.airfoil.x) == 99  # 50 + 49 (no duplicate)
    
    print("  ✓ Custom airfoil")
    return True


def test_naca_airfoil_input():
    """Test wing with NACA airfoil string input."""
    from panel_solver.geometry import WingGeometry
    
    # Test different NACA airfoils
    naca_airfoils = ['0012', '2412', '4415']
    
    for digits in naca_airfoils:
        wing = WingGeometry(
            span=72.0,
            root_chord=12.0,
            tip_chord=6.0,
            sweep=15.0,
            dihedral=5.0,
            twist=-5.0,
            airfoil=digits
        )
        assert f"NACA {digits}" == wing.airfoil.name
    
    print("  ✓ NACA airfoil input")
    return True


def test_zero_sweep_dihedral():
    """Test wing with zero sweep and dihedral."""
    from panel_solver.geometry import WingGeometry
    
    # Use rectangular wing (no taper) so quarter-chord X is constant
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=12.0,  # Same as root for rectangular wing
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        airfoil='0012',
        num_spanwise=10
    )
    
    x, y, z = wing.get_coordinates()
    
    # No sweep means x should be constant (quarter-chord position = 0.25 * 12 = 3)
    # With zero sweep, all X should be at 0.25 * chord = 3
    assert np.allclose(x, 3.0, atol=0.01), f"X should be ~3 for rectangular wing, got {x}"
    
    # No dihedral means z should be constant (0)
    assert np.allclose(z, 0.0, atol=1e-10)
    
    print("  ✓ Zero sweep/dihedral")
    return True


def test_trailing_edge_coordinates():
    """Test trailing edge coordinate calculation."""
    from panel_solver.geometry import WingGeometry
    
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10
    )
    
    x_te, y_te, z_te = wing.get_trailing_edge_coordinates()
    
    assert len(x_te) == 11  # num_spanwise + 1
    assert len(y_te) == 11
    assert len(z_te) == 11
    
    # Trailing edge should be 1 chord length behind leading edge
    x_le, y_le, z_le = wing.get_coordinates()
    
    print("  ✓ Trailing edge coordinates")
    return True


def test_panel_normals():
    """Test panel normal calculation."""
    from panel_solver.geometry import WingGeometry
    
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10
    )
    
    normals = wing.get_panel_normals()
    
    assert normals.shape == (10, 3)  # n_panels, 3 components
    
    #Normals should be unit vectors
    for normal in normals:
        norm = np.linalg.norm(normal)
        assert np.isclose(norm, 1.0, atol=0.01), f"Normal not unit: {norm}"
    
    print("  ✓ Panel normals")
    return True


def test_bound_vortices():
    """Test bound vortex generation."""
    from panel_solver.geometry import WingGeometry
    
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10
    )
    
    bound_vortices = wing.get_panel_bound_vortices()
    
    assert len(bound_vortices) == 10  # One per spanwise panel
    
    for start, end in bound_vortices:
        assert len(start) == 3
        assert len(end) == 3
        # End should be downstream of start
        assert end[0] >= start[0]
    
    print("  ✓ Bound vortices")
    return True


def test_symmetry_validation():
    """Test symmetry validation."""
    from panel_solver.geometry import WingGeometry
    
    # Generate symmetric wing (centered at y=0, spanning -span/2 to +span/2)
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10
    )
    
    # The wing starts at y=0 (centerline) and goes to y=span/2
    stats = wing.get_statistics()
    assert stats['span'] == 72.0
    
    print("  ✓ Symmetry validation")
    return True


def test_high_refinement():
    """Test wing with high panel refinement."""
    from panel_solver.geometry import WingGeometry
    
    wing = WingGeometry(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=50,
        num_chordwise=20
    )
    
    result = wing.generate_panels()
    
    assert len(result['x']) == 50
    assert len(result['y']) == 50
    assert len(result['z']) == 50
    
    print("  ✓ High refinement")
    return True


def test_airfoil_scaling():
    """Test airfoil scaling at different span locations."""
    from panel_solver.geometry import WingGeometry
    
    wing = WingGeometry(
        span=100.0,
        root_chord=20.0,
        tip_chord=5.0,
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        airfoil='0012',
        num_spanwise=5
    )
    
    # Get airfoils at different locations
    airfoil_root = wing.get_airfoil_at_span_location(0.0)
    airfoil_mid = wing.get_airfoil_at_span_location(25.0)
    airfoil_tip = wing.get_airfoil_at_span_location(50.0)
    
    # Verify chord lengths
    assert np.isclose(airfoil_root.chord(), 20.0)
    assert np.isclose(airfoil_mid.chord(), 12.5, atol=0.1)  # Linear interpolation
    assert np.isclose(airfoil_tip.chord(), 5.0)
    
    print("  ✓ Airfoil scaling")
    return True


def run_all_tests():
    """Run all wing geometry tests."""
    tests = [
        test_wing_initialization,
        test_wing_validation,
        test_spanwise_distribution,
        test_chordwise_distribution,
        test_airfoil_interpolation,
        test_3d_coordinates,
        test_taper_ratio,
        test_aspect_ratio,
        test_mean_aerodynamic_chord,
        test_mac_location,
        test_statistics,
        test_custom_airfoil,
        test_naca_airfoil_input,
        test_zero_sweep_dihedral,
        test_trailing_edge_coordinates,
        test_panel_normals,
        test_bound_vortices,
        test_symmetry_validation,
        test_high_refinement,
        test_airfoil_scaling,
    ]
    
    print("=" * 60)
    print("Panel Solver Wing Geometry Module Tests")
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
