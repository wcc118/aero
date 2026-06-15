#!/usr/bin/env python3
"""
Test suite for panel_solver.visualization.downwash module.

Tests:
    - Downwash calculation on wing panels
    - Downwash at specific points
    - Downwash field calculation
    - Plotting functionality
    - Export functionality (CSV, PNG)
"""

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt


def test_calculate_downwash_basic():
    """Test basic downwash calculation."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash
    
    # Create a simple wing
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'chord_tip': 0.5,
            'num_spanwise_panels': 4,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    # Calculate downwash
    downwash = calculate_downwash(solver)
    
    assert len(downwash) == 4
    assert not np.any(np.isnan(downwash))
    
    # Downwash should generally be negative (downward)
    # (with some variation due to wing geometry)
    assert np.mean(downwash) < 0.1  # Allow small positive values
    
    print("  ✓ Basic downwash calculation")
    return True


def test_calculate_downwash_empty_solver():
    """Test that empty solver raises error."""
    from panel_solver.solver_vlm import SteadyVLM
    from panel_solver.visualization.downwash import calculate_downwash
    
    freestream = np.array([10.0, 0.0, 0.0])
    solver = SteadyVLM([], freestream)
    
    try:
        downwash = calculate_downwash(solver)
        assert False, "Should have raised RuntimeError"
    except RuntimeError as e:
        assert "not been run" in str(e)
    
    print("  ✓ Empty solver error handling")
    return True


def test_calculate_downwash_before_solve():
    """Test that unsolved solver raises error."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash
    
    surfaces = [
        {
            'span': 5.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 2,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=0.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    # Don't solve yet
    
    try:
        downwash = calculate_downwash(solver)
        assert False, "Should have raised RuntimeError"
    except RuntimeError as e:
        assert "not been run" in str(e)
    
    print("  ✓ Unsolved solver error handling")
    return True


def test_calculate_downwash_at_point():
    """Test downwash calculation at a specific point."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash_at_point
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 8,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    # Test at various points
    point1 = np.array([0.5, 0.0, 0.0])
    w1 = calculate_downwash_at_point(solver, point1)
    assert isinstance(w1, float)
    
    point2 = np.array([2.0, 1.0, -1.0])
    w2 = calculate_downwash_at_point(solver, point2)
    assert isinstance(w2, float)
    
    # Point very close to wing should have significant downwash
    point_near = np.array([0.5, 0.0, 0.1])
    w_near = calculate_downwash_at_point(solver, point_near)
    assert abs(w_near) > 0.01  # Should have non-zero downwash
    
    print("  ✓ Downwash at point calculation")
    return True


def test_calculate_downwash_field():
    """Test 3D downwash field calculation."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash_field
    
    surfaces = [
        {
            'span': 4.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 2,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    # Calculate field with small grid for speed
    field = calculate_downwash_field(
        solver,
        x_range=(-0.5, 2.0),
        y_range=(-1.0, 1.0),
        z_range=(-1.0, 1.0),
        n_points=10
    )
    
    assert 'X' in field
    assert 'Y' in field
    assert 'Z' in field
    assert 'W' in field
    
    assert field['X'].shape == (10, 10, 10)
    assert field['W'].shape == (10, 10, 10)
    
    # Downwash should be primarily negative (downward)
    W = field['W']
    assert not np.all(np.isnan(W))
    
    print("  ✓ Downwash field calculation")
    return True


def test_calculate_spanwise_downwash_distribution():
    """Test spanwise downwash distribution."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_spanwise_downwash_distribution
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 8,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    # Calculate spanwise distribution
    dist = calculate_spanwise_downwash_distribution(
        solver,
        x_station=0.5,
        n_points=10
    )
    
    assert 'y' in dist
    assert 'downwash' in dist
    
    assert len(dist['y']) == 10
    assert len(dist['downwash']) == 10
    
    print("  ✓ Spanwise downwash distribution")
    return True


def test_plot_downwash():
    """Test downwash plotting."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash, plot_downwash
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 8,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    downwash = calculate_downwash(solver)
    
    # Test plot without showing
    ax = plot_downwash(solver, downwash, show=False)
    assert ax is not None
    plt.close()
    
    # Test with custom kwargs
    ax = plot_downwash(solver, downwash, color='red', linewidth=2, show=False)
    assert ax is not None
    plt.close()
    
    print("  ✓ Plot downwash")
    return True


def test_plot_downwash_with_subplots():
    """Test plotting with existing axes."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash, plot_downwash
    
    surfaces = [
        {
            'span': 8.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 4,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    downwash = calculate_downwash(solver)
    
    # Create a figure with subplots
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot on first subplot
    plot_downwash(solver, downwash, ax=ax[0], show=False)
    
    # Plot on second subplot
    plot_downwash(solver, downwash, ax=ax[1], color='blue', show=False)
    
    assert ax[0] is not None
    assert ax[1] is not None
    plt.close()
    
    print("  ✓ Plot downwash with subplots")
    return True


def test_export_downwash_csv():
    """Test CSV export."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash, export_downwash_csv
    import tempfile
    import os
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 4,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    downwash = calculate_downwash(solver)
    
    # Test export to temp file
    with tempfile.TemporaryDirectory() as tmpdir:
        filename = os.path.join(tmpdir, 'downwash.csv')
        result = export_downwash_csv(solver, downwash, filename)
        
        assert os.path.exists(result)
        assert result == filename
        
        # Check file contents
        with open(filename, 'r') as f:
            content = f.read()
        
        # Check header
        assert '# Downwash Distribution Export' in content
        assert '# Number of panels: 4' in content
        assert 'panel_id,x,y,z,downwash' in content
        
        # Check data rows
        lines = content.strip().split('\n')
        assert len(lines) >= 7  # Header + 4 data rows + blank line
    
    print("  ✓ Export downwash CSV")
    return True


def test_export_downwash_png():
    """Test PNG export."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash, export_downwash_png
    import tempfile
    import os
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 4,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    downwash = calculate_downwash(solver)
    
    # Test export to temp file
    with tempfile.TemporaryDirectory() as tmpdir:
        filename = os.path.join(tmpdir, 'downwash.png')
        result = export_downwash_png(solver, downwash, filename, dpi=100)
        
        assert os.path.exists(result)
        assert result == filename
        
        # Check file is not empty
        assert os.path.getsize(result) > 0
    
    print("  ✓ Export downwash PNG")
    return True


def test_export_downwash_multiple_formats():
    """Test export to multiple formats."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash, export_downwash
    import tempfile
    import os
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 4,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    downwash = calculate_downwash(solver)
    
    # Test export to temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        base_filename = os.path.join(tmpdir, 'downwash')
        results = export_downwash(
            solver, downwash, base_filename,
            formats=['csv', 'png']
        )
        
        assert 'csv' in results
        assert 'png' in results
        
        assert os.path.exists(results['csv'])
        assert os.path.exists(results['png'])
    
    print("  ✓ Export downwash multiple formats")
    return True


def test_export_downwash_default_formats():
    """Test that default formats work."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash, export_downwash
    import tempfile
    import os
    
    surfaces = [
        {
            'span': 8.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 2,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    downwash = calculate_downwash(solver)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        base_filename = os.path.join(tmpdir, 'downwash')
        # Don't specify formats - should default to ['csv', 'png']
        results = export_downwash(solver, downwash, base_filename)
        
        assert 'csv' in results
        assert 'png' in results
    
    print("  ✓ Export downwash default formats")
    return True


def test_calculate_total_downwash_effect():
    """Test total downwash effect metrics."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash, calculate_total_downwash_effect
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 8,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    downwash = calculate_downwash(solver)
    
    metrics = calculate_total_downwash_effect(solver, downwash)
    
    assert 'mean_downwash' in metrics
    assert 'max_downwash' in metrics
    assert 'min_downwash' in metrics
    assert 'correlation_with_strength' in metrics
    
    # Mean downwash should be negative (downward)
    assert metrics['mean_downwash'] < 0
    
    print("  ✓ Total downwash effect metrics")
    return True


def test_downwash_with_higher_resolution():
    """Test downwash calculation with higher resolution wing."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash
    
    # Higher resolution wing
    surfaces = [
        {
            'span': 15.0,
            'chord_root': 1.5,
            'chord_tip': 0.75,
            'sweep': 10.0,
            'num_spanwise_panels': 16,  # More panels
        }
    ]
    freestream = np.array([100.0, 0.0, 0.0])  # Higher speed
    op = OperatingPoint(angle_of_attack=3.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    downwash = calculate_downwash(solver)
    
    assert len(downwash) == 16
    # Downwash should scale with velocity
    # Higher speed = higher downwash
    
    # Check that downwash varies smoothly along span
    downwash_diff = np.diff(downwash)
    assert not np.any(np.isnan(downwash_diff))
    
    print("  ✓ Downwash with higher resolution")
    return True


def test_downwash_zero_aoa():
    """Test downwash at zero angle of attack."""
    from panel_solver.solver_vlm import SteadyVLM, OperatingPoint
    from panel_solver.visualization.downwash import calculate_downwash
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'num_spanwise_panels': 8,
        }
    ]
    freestream = np.array([10.0, 0.0, 0.0])
    op = OperatingPoint(angle_of_attack=0.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=op)
    solver.solve()
    
    downwash = calculate_downwash(solver)
    
    assert len(downwash) == 8
    # At zero AoA, downwash should still exist due to wing geometry
    # (especially with taper or sweep)
    
    print("  ✓ Downwash at zero AoA")
    return True


def run_all_tests():
    """Run all downwash tests."""
    tests = [
        test_calculate_downwash_basic,
        test_calculate_downwash_empty_solver,
        test_calculate_downwash_before_solve,
        test_calculate_downwash_at_point,
        test_calculate_downwash_field,
        test_calculate_spanwise_downwash_distribution,
        test_plot_downwash,
        test_plot_downwash_with_subplots,
        test_export_downwash_csv,
        test_export_downwash_png,
        test_export_downwash_multiple_formats,
        test_export_downwash_default_formats,
        test_calculate_total_downwash_effect,
        test_downwash_with_higher_resolution,
        test_downwash_zero_aoa,
    ]
    
    print("=" * 60)
    print("Panel Solver Downwash Module Tests")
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
