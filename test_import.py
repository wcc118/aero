#!/usr/bin/env python3
"""
Test script to verify panel_solver package imports and basic functionality.
"""

import sys
import traceback

def test_imports():
    """Test that all package modules can be imported."""
    print("Testing package imports...")
    
    try:
        import panel_solver
        print("  ✓ import panel_solver")
    except ImportError as e:
        print(f"  ✗ Failed to import panel_solver: {e}")
        return False
    
    try:
        from panel_solver import geometry
        print("  ✓ from panel_solver import geometry")
    except ImportError as e:
        print(f"  ✗ Failed to import geometry: {e}")
        return False
    
    try:
        from panel_solver import panels
        print("  ✓ from panel_solver import panels")
    except ImportError as e:
        print(f"  ✗ Failed to import panels: {e}")
        return False
    
    try:
        from panel_solver import sources
        print("  ✓ from panel_solver import sources")
    except ImportError as e:
        print(f"  ✗ Failed to import sources: {e}")
        return False
    
    try:
        from panel_solver import vortices
        print("  ✓ from panel_solver import vortices")
    except ImportError as e:
        print(f"  ✗ Failed to import vortices: {e}")
        return False
    
    try:
        from panel_solver import solver
        print("  ✓ from panel_solver import solver")
    except ImportError as e:
        print(f"  ✗ Failed to import solver: {e}")
        return False
    
    try:
        from panel_solver import postprocess
        print("  ✓ from panel_solver import postprocess")
    except ImportError as e:
        print(f"  ✗ Failed to import postprocess: {e}")
        return False
    
    return True


def test_airfoil_generation():
    """Test airfoil generation functionality."""
    print("\nTesting airfoil generation...")
    
    try:
        from panel_solver.geometry import generate_naca_airfoil
        airfoil = generate_naca_airfoil('0012', n_points=100)
        print(f"  ✓ Generated NACA 0012 airfoil with {len(airfoil.x)} points")
        print(f"    Name: {airfoil.name}")
        thickness, x_pos = airfoil.max_thickness()
        print(f"    Max thickness: {thickness:.4f} at x/c = {x_pos:.4f}")
        return True
    except Exception as e:
        print(f"  ✗ Failed to generate airfoil: {e}")
        traceback.print_exc()
        return False


def test_panel_discretization():
    """Test panel discretization."""
    print("\nTesting panel discretization...")
    
    try:
        from panel_solver.geometry import generate_naca_airfoil
        from panel_solver.panels import create_airfoil_panels
        
        airfoil = generate_naca_airfoil('0012', n_points=100)
        panels = create_airfoil_panels(airfoil, n_panels_per_surface=50)
        
        print(f"  ✓ Created panel distribution with {len(panels)} panels")
        print(f"    Total panels: {panels.n_panels}")
        return True
    except Exception as e:
        print(f"  ✗ Failed to create panels: {e}")
        traceback.print_exc()
        return False


def test_source_solver():
    """Test source panel solver."""
    print("\nTesting source panel solver...")
    
    try:
        from panel_solver.geometry import generate_naca_airfoil
        from panel_solver.panels import create_airfoil_panels
        from panel_solver.sources import SourceSolver
        
        airfoil = generate_naca_airfoil('0012', n_points=100)
        panels = create_airfoil_panels(airfoil, n_panels_per_surface=50)
        
        solver = SourceSolver(panels, freestream=[1.0, 0.0])
        solver.solve()
        
        cp = solver.calculate_pressure_coefficient()
        
        print(f"  ✓ Source solver executed successfully")
        print(f"    Success: {solver.success}")
        print(f"    Residual: {solver.residual:.2e}")
        print(f"    Cp range: [{cp.min():.4f}, {cp.max():.4f}]")
        return True
    except Exception as e:
        print(f"  ✗ Failed source solver test: {e}")
        traceback.print_exc()
        return False


def test_vortex_solver():
    """Test vortex panel solver."""
    print("\nTesting vortex panel solver...")
    
    try:
        from panel_solver.geometry import generate_naca_airfoil
        from panel_solver.panels import create_airfoil_panels
        from panel_solver.vortices import VortexSolver
        
        airfoil = generate_naca_airfoil('0012', n_points=100)
        panels = create_airfoil_panels(airfoil, n_panels_per_surface=50)
        
        solver = VortexSolver(panels, freestream=[1.0, 0.0])
        solver.solve()
        
        cp = solver.calculate_pressure_coefficient()
        cl = solver.calculate_lift_coefficient()
        
        print(f"  ✓ Vortex solver executed successfully")
        print(f"    Success: {solver.success}")
        print(f"    Circulation: {solver.gamma:.4f}")
        print(f"    Lift coefficient: {cl:.4f}")
        return True
    except Exception as e:
        print(f"  ✗ Failed vortex solver test: {e}")
        traceback.print_exc()
        return False


def test_full_solver():
    """Test the full solver interface."""
    print("\nTesting full solver interface...")
    
    try:
        from panel_solver.geometry import generate_naca_airfoil
        from panel_solver.solver import solve_airfoil
        
        airfoil = generate_naca_airfoil('0012', n_points=100)
        angles = [0, 5, 10]
        solver = solve_airfoil(airfoil, angles, n_panels=100)
        
        print(f"  ✓ Full solver interface works")
        print(f"    Solved {len(solver.solutions)} cases")
        
        for i, sol in enumerate(solver.solutions):
            cl = sol.get('lift_coefficient')
            print(f"    AoA {angles[i]}°: Cl = {cl:.4f}")
        
        return True
    except Exception as e:
        print(f"  ✗ Failed full solver test: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("Panel Solver Package Test")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_airfoil_generation,
        test_panel_discretization,
        test_source_solver,
        test_vortex_solver,
        test_full_solver,
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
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
    sys.exit(main())
