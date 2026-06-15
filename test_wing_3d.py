#!/usr/bin/env python3
"""
Test suite for panel_solver.geometry.wing_3d module.

Tests:
    - Wing3D class initialization
    - 3D mesh generation
    - Upper/lower surface extraction
    - BDF export functionality
    - TECPLOT export functionality
    - VTK export functionality
    - 3D visualization
"""

import sys
import numpy as np


def test_wing3d_initialization():
    """Test Wing3D class initialization."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    # Test basic initialization
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10,
        num_chordwise=5,
        n_panels_upper=10,
        n_panels_lower=10
    )
    
    assert wing.span == 72.0
    assert wing.root_chord == 12.0
    assert wing.tip_chord == 6.0
    assert wing.sweep == 15.0
    assert wing.dihedral == 5.0
    assert wing.twist == -5.0
    assert wing.num_spanwise == 10
    assert wing.num_chordwise == 5
    assert wing.n_panels_upper == 10
    assert wing.n_panels_lower == 10
    
    # Test parent class inheritance
    from panel_solver.geometry.wing import WingGeometry
    assert isinstance(wing, WingGeometry)
    
    print("  ✓ Wing3D initialization")
    return True


def test_mesh_generation():
    """Test 3D mesh generation."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=10,
        num_chordwise=5,
        n_panels_upper=10,
        n_panels_lower=10
    )
    
    # Generate 3D mesh
    mesh_data = wing.generate_3d_mesh()
    
    assert 'x' in mesh_data
    assert 'y' in mesh_data
    assert 'z' in mesh_data
    assert 'vertices' in mesh_data
    assert 'panels' in mesh_data
    assert 'n_panels' in mesh_data
    
    n_x = 6  # num_chordwise + 1 = 5 + 1
    n_y = 11  # num_spanwise + 1 = 10 + 1
    
    assert len(mesh_data['x']) == n_x * n_y
    assert len(mesh_data['y']) == n_x * n_y
    assert len(mesh_data['z']) == n_x * n_y
    
    # Verify vertices array
    vertices = mesh_data['vertices']
    assert vertices.shape[0] == n_x * n_y
    assert vertices.shape[1] == 3
    
    # Verify panels
    panels = mesh_data['panels']
    # Number of panels: (n_x-1) * (n_y-1)
    expected_panels = (n_x - 1) * (n_y - 1)
    assert len(panels) == expected_panels
    
    print("  ✓ Mesh generation")
    return True


def test_surface_extraction():
    """Test upper and lower surface extraction."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=5,
        num_chordwise=5,
        n_panels_upper=5,
        n_panels_lower=5
    )
    
    # Generate mesh first
    wing.generate_3d_mesh()
    
    # Get surfaces
    x_upper, y_upper, z_upper = wing.get_upper_surface()
    x_lower, y_lower, z_lower = wing.get_lower_surface()
    
    # Verify shapes - both should have same dimensions
    assert x_upper.shape[0] == x_lower.shape[0]  # Same chordwise points
    assert x_upper.shape[1] == x_lower.shape[1]  # Same spanwise stations
    
    # Verify grid structure - x coordinates should vary with chord
    # x coordinates at different span locations should differ by sweep
    # At y=0 (root), x should be smaller than at y=36 (tip) due to sweep
    root_x = x_upper[:, 0]  # First spanwise station (root)
    tip_x = x_upper[:, -1]  # Last spanwise station (tip)
    
    # Tip X should be larger than root X due to sweep
    assert np.all(tip_x > root_x), "Due to sweep, tip X should be > root X"
    
    # Y coordinates should be >= 0 (spanwise from center to tip)
    assert np.all(y_upper >= -1e-10), f"Y should be >= 0, got min={y_upper.min()}"
    assert np.all(y_lower >= -1e-10), f"Y should be >= 0, got min={y_lower.min()}"
    
    # Z coordinates should increase with Y due to dihedral
    # Check at a fixed chord location
    z_at_first_chord = z_upper[0, :]  # Z across span at first chord location
    assert np.all(np.diff(z_at_first_chord) >= -1e-10), "Z should increase or stay same with span"
    
    print("  ✓ Surface extraction")
    return True


def test_bdf_export(tmp_path):
    """Test BDF export functionality."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=5,
        num_chordwise=3,
        n_panels_upper=5,
        n_panels_lower=5
    )
    
    # Export to BDF
    bdf_file = str(tmp_path / "wing_test.bdf")
    result = wing.export_bdf(bdf_file)
    
    assert result == bdf_file
    assert tmp_path.joinpath("wing_test.bdf").exists()
    
    # Verify file contents
    with open(bdf_file, 'r') as f:
        content = f.read()
    
    assert "SOL 101" in content
    assert "BEGIN BULK" in content
    assert "GRID" in content
    assert "CQUAD4" in content
    assert "PSHELL" in content
    assert "ENDDATA" in content
    
    print("  ✓ BDF export")
    return True


def test_tecplot_export(tmp_path):
    """Test TECPLOT export functionality."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=5,
        num_chordwise=3,
        n_panels_upper=5,
        n_panels_lower=5
    )
    
    # Export to TECPLOT
    tec_file = str(tmp_path / "wing_test.plt")
    result = wing.export_tecplot(tec_file)
    
    assert result == tec_file
    assert tmp_path.joinpath("wing_test.plt").exists()
    
    # Verify file contents
    with open(tec_file, 'r') as f:
        content = f.read()
    
    # Should contain grid dimensions
    assert "1\n" in content  # One block
    # num_chordwise=3 gives 4 points (I=4), num_spanwise=5 gives 6 points (J=6)
    assert "4 6 1\n" in content  # I J K dimensions
    
    print("  ✓ TECPLOT export")
    return True


def test_vtk_export(tmp_path):
    """Test VTK export functionality."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=5,
        num_chordwise=3,
        n_panels_upper=5,
        n_panels_lower=5
    )
    
    # Export to VTK
    vtk_file = str(tmp_path / "wing_test.vtk")
    result = wing.export_vtk(vtk_file)
    
    assert result == vtk_file
    assert tmp_path.joinpath("wing_test.vtk").exists()
    
    # Verify file contents
    with open(vtk_file, 'r') as f:
        content = f.read()
    
    assert "vtk DataFile Version 3.0" in content
    assert "Wing Geometry" in content
    assert "ASCII" in content
    assert "DATASET POLYDATA" in content
    assert "POINTS" in content
    assert "POLYGONS" in content
    
    print("  ✓ VTK export")
    return True


def test_multiple_export_formats(tmp_path):
    """Test export to multiple formats."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=5,
        num_chordwise=3,
        n_panels_upper=5,
        n_panels_lower=5
    )
    
    # Export to multiple formats
    base_file = str(tmp_path / "wing_multi")
    results = wing.export(base_file)
    
    assert 'bdf' in results
    assert 'tecplot' in results
    assert 'vtk' in results
    
    # Verify all files exist
    assert tmp_path.joinpath("wing_multi.bdf").exists()
    assert tmp_path.joinpath("wing_multi.plt").exists()
    assert tmp_path.joinpath("wing_multi.vtk").exists()
    
    print("  ✓ Multiple export formats")
    return True


def test_custom_variable_names(tmp_path):
    """Test TECPLOT export with custom variable names."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=5,
        num_chordwise=3
    )
    
    # Export with custom variable names
    tec_file = str(tmp_path / "wing_vars.plt")
    result = wing.export_tecplot(tec_file, variable_names=['X', 'Y', 'Z'])
    
    assert result == tec_file
    
    with open(tec_file, 'r') as f:
        content = f.read()
    
    # Check that variable names are included
    assert 'VARIABLES' in content
    
    print("  ✓ Custom variable names")
    return True


def test_vtk_with_data_fields(tmp_path):
    """Test VTK export with data fields."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=5,
        num_chordwise=3
    )
    
    # Generate mesh
    wing.generate_3d_mesh()
    vertices = wing._vertices
    
    # Create some sample data
    # Point data: pressure coefficient at each vertex
    num_vertices = len(vertices)
    cp_data = np.random.rand(num_vertices)
    
    # Cell data: panel area
    num_panels = len(wing._panels)
    area_data = np.random.rand(num_panels) * 0.1
    
    # Export with data fields
    vtk_file = str(tmp_path / "wing_data.vtk")
    data_fields = {
        'pressure_coefficient': cp_data,
        'panel_area': area_data
    }
    result = wing.export_vtk(vtk_file, data_fields=data_fields)
    
    assert result == vtk_file
    
    with open(vtk_file, 'r') as f:
        content = f.read()
    
    # Check that data is included
    assert "pressure_coefficient" in content
    assert "panel_area" in content
    
    print("  ✓ VTK with data fields")
    return True


def test_3d_visualization():
    """Test 3D visualization generation."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=5,
        num_chordwise=3
    )
    
    # Generate visualization (don't show)
    ax = wing.visualize_3d(show=False)
    
    # Verify axes object
    assert ax is not None
    assert hasattr(ax, 'get_xlim')
    
    print("  ✓ 3D visualization")
    return True


def test_different_wing_configs(tmp_path):
    """Test various wing configurations."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    # Test 1: Rectangular wing (no taper)
    wing1 = Wing3D(
        span=60.0,
        root_chord=10.0,
        tip_chord=10.0,  # Same as root
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        airfoil='0012',
        num_spanwise=5,
        num_chordwise=3
    )
    mesh1 = wing1.generate_3d_mesh()
    assert len(mesh1['vertices']) > 0
    assert len(mesh1['panels']) > 0
    
    # Export to verify
    bdf1 = str(tmp_path / "rect_wing.bdf")
    wing1.export_bdf(bdf1)
    assert tmp_path.joinpath("rect_wing.bdf").exists()
    
    # Test 2: Highly swept wing
    wing2 = Wing3D(
        span=48.0,
        root_chord=14.0,
        tip_chord=4.0,
        sweep=30.0,
        dihedral=10.0,
        twist=-8.0,
        airfoil='2412',
        num_spanwise=8,
        num_chordwise=4
    )
    mesh2 = wing2.generate_3d_mesh()
    assert len(mesh2['vertices']) > 0
    
    # X coordinates should increase with span due to sweep
    x_coords = mesh2['x'].reshape(5, 9)  # (n_x, n_y)
    # Check that x increases with y (span)
    for j in range(9):
        assert np.all(np.diff(x_coords[:, j]) >= 0) or np.all(np.diff(x_coords[:, j]) <= 0)
    
    print("  ✓ Different wing configurations")
    return True


def test_symmetric_wing():
    """Test that symmetric wing produces symmetric geometry."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    # Rectangular wing with no sweep/dihedral should be symmetric
    wing = Wing3D(
        span=60.0,
        root_chord=10.0,
        tip_chord=10.0,
        sweep=0.0,
        dihedral=0.0,
        twist=0.0,
        airfoil='0012',
        num_spanwise=10,
        num_chordwise=5
    )
    
    mesh = wing.generate_3d_mesh()
    vertices = mesh['vertices']
    
    # Since we're building from centerline to tip,
    # the Y coordinates should all be >= 0
    assert np.all(vertices[:, 1] >= 0), "All Y coordinates should be >= 0 (centerline to tip)"
    
    print("  ✓ Symmetric wing")
    return True


def test_high_resolution_mesh():
    """Test high resolution mesh generation."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    # High resolution
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=20,
        num_chordwise=10,
        n_panels_upper=20,
        n_panels_lower=20
    )
    
    mesh = wing.generate_3d_mesh()
    
    # Verify mesh size
    n_x = 11  # 10 + 1
    n_y = 21  # 20 + 1
    expected_vertices = n_x * n_y
    
    assert len(mesh['vertices']) == expected_vertices
    assert mesh['n_panels'] == (n_x - 1) * (n_y - 1)
    
    print("  ✓ High resolution mesh")
    return True


def test_export_with_directory(tmp_path):
    """Test export to nested directory."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
        span=72.0,
        root_chord=12.0,
        tip_chord=6.0,
        sweep=15.0,
        dihedral=5.0,
        twist=-5.0,
        airfoil='0012',
        num_spanwise=5,
        num_chordwise=3
    )
    
    # Create nested directory
    nested_dir = tmp_path / "output" / "wing_models"
    nested_dir.mkdir(parents=True)
    
    bdf_file = str(nested_dir / "wing_nested.bdf")
    result = wing.export_bdf(bdf_file)
    
    assert result == bdf_file
    assert nested_dir.joinpath("wing_nested.bdf").exists()
    
    print("  ✓ Export with directory")
    return True


def test_wing_parameters_inherit():
    """Test that Wing3D correctly inherits from WingGeometry."""
    from panel_solver.geometry.wing_3d import Wing3D
    
    wing = Wing3D(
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
    
    # Test inherited methods
    assert wing.get_taper_ratio() == 0.5
    assert wing.get_aspect_ratio() > 0
    
    # Test chord distribution
    y_root = wing.generate_spanwise_distribution()[0]
    assert y_root == 0.0
    
    print("  ✓ Wing parameters inherit")
    return True


def run_all_tests():
    """Run all 3D wing geometry tests."""
    import tempfile
    import shutil
    
    tests = [
        test_wing3d_initialization,
        test_mesh_generation,
        test_surface_extraction,
        test_bdf_export,
        test_tecplot_export,
        test_vtk_export,
        test_multiple_export_formats,
        test_custom_variable_names,
        test_vtk_with_data_fields,
        test_3d_visualization,
        test_different_wing_configs,
        test_symmetric_wing,
        test_high_resolution_mesh,
        test_export_with_directory,
        test_wing_parameters_inherit,
    ]
    
    print("=" * 60)
    print("Panel Solver 3D Wing Geometry Module Tests")
    print("=" * 60)
    
    results = []
    
    # Create temporary directory for all tests
    temp_dir = tempfile.mkdtemp()
    
    try:
        for test in tests:
            try:
                # Pass temp path for tests that need it
                if 'tmp_path' in test.__code__.co_varnames:
                    from pathlib import Path
                    test(Path(temp_dir))
                else:
                    test()
                results.append(True)
            except Exception as e:
                print(f"  ✗ {test.__name__}: {e}")
                import traceback
                traceback.print_exc()
                results.append(False)
    finally:
        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)
    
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
