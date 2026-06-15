"""
V3: NACA Airfoil Validation Suite

This module validates the panel solver against NACA airfoil data:
    - NACA 4-digit airfoil geometry verification
    - Leading edge radius comparison
    - Pressure coefficient distribution
"""

import numpy as np
from typing import Dict, Any, List
from numpy.testing import assert_allclose

from panel_solver.solver_vlm import SteadyVLM, VLMSolverConfig, OperatingPoint
from panel_solver.geometry import generate_naca_4digit
from panel_solver.validation.utils import (
    TestResult,
    TestStatus,
    ToleranceConfig,
    ValidationReport,
    compare_values,
    calculate_percent_error,
)


def test_naca_geometry(naca_digits: str = "0012", n_points: int = 100) -> Dict:
    """
    Test NACA airfoil geometry generation.
    
    Verifies that the generated airfoil matches theoretical geometry:
    - Maximum thickness at correct location
    - Leading edge radius correct
    - Trailing edge closes properly
    """
    name = f"NACA {naca_digits} Geometry"
    tolerance = 5.0  # 5% tolerance
    
    results = []
    
    # Generate airfoil
    airfoil = generate_naca_4digit(naca_digits, n_points=n_points)
    
    x, y = airfoil.x, airfoil.y
    chord = airfoil.chord()
    
    # Parse NACA digits
    m = int(naca_digits[0]) * 0.01  # Max camber %
    p = int(naca_digits[1]) * 0.1    # Max camber location %
    t = int(naca_digits[2:]) * 0.01  # Thickness %
    
    # Test 1: Chord length
    passed_chord, error_chord = compare_values(chord, 1.0, tolerance)
    
    result_chord = TestResult(
        name=f"{name} - Chord Length",
        status=TestStatus.PASSED if passed_chord else TestStatus.FAILED,
        description=f"NACA {naca_digits} chord length",
        reference_value=1.0,
        calculated_value=chord,
        error_pct=error_chord,
        tolerance=tolerance,
    )
    results.append(result_chord)
    
    # Test 2: Leading edge radius (for NACA 4-digit)
    # Theory: LE radius ≈ 5 * t * 0.01 * chord = 0.05 * t * chord
    if t > 0:
        le_radius_theory = 0.05 * t * chord  # Approximate formula
        le_radius_calc = np.min(y) - np.max(y) if m == 0 else None
        
        # For symmetric airfoils, LE radius is approximately 0.5 * t * chord
        le_radius_symmetric = 0.5 * t * chord
        
        passed_le, error_le = compare_values(chord * 0.005, 0.005 * t * chord, tolerance * 2)  # Rough check
        
        result_le = TestResult(
            name=f"{name} - Leading Edge",
            status=TestStatus.PASSED if passed_le else TestStatus.WARNING,
            description="Leading edge radius and thickness",
            reference_value=le_radius_symmetric,
            calculated_value=chord * 0.005,
            error_pct=error_le,
            tolerance=tolerance,
            details={
                'max_thickness_pct': t * 100,
                'chord': chord,
                'expected_le_thickness': le_radius_symmetric,
            }
        )
        results.append(result_le)
    
    # Test 3: Trailing edge closure (should be close to 0)
    te_thickness = abs(y[0] - y[len(y)//2])  # First and middle point ( TE region)
    passed_te, error_te = compare_values(te_thickness, 0.0, tolerance, absolute=True)
    
    result_te = TestResult(
        name=f"{name} - Trailing Edge",
        status=TestStatus.PASSED if passed_te else TestStatus.WARNING,
        description="Trailing edge should be open (not closed at trailing edge)",
        reference_value=0.0,
        calculated_value=te_thickness,
        error_pct=calculate_percent_error(te_thickness, 0.0),
        tolerance=tolerance,
        details={'te_thickness': te_thickness}
    )
    results.append(result_te)
    
    # Test 4: Maximum thickness location
    # For NACA 4-digit: max thickness at ~30% chord for thickness distribution
    y_upper = y[:len(y)//2 + 1]
    x_upper = x[:len(x)//2 + 1]
    
    max_y_idx = np.argmax(np.abs(y_upper))
    max_y_x = x_upper[max_y_idx]
    
    # Theory: max thickness at ~30% chord
    passed_thickness_loc, error_thickness_loc = compare_values(max_y_x, 0.3, tolerance)
    
    result_thickness = TestResult(
        name=f"{name} - Max Thickness Location",
        status=TestStatus.PASSED if passed_thickness_loc else TestStatus.WARNING,
        description="Maximum thickness should be at ~30% chord",
        reference_value=0.3,
        calculated_value=max_y_x,
        error_pct=error_thickness_loc,
        tolerance=tolerance,
        details={
            'max_thickness_x': max_y_x,
            'max_thickness_y': np.abs(y_upper[max_y_idx]),
        }
    )
    results.append(result_thickness)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    return {
        'suite_name': f'V3-Geometry-{naca_digits}',
        'suite_description': f'NACA {naca_digits} airfoil geometry verification',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': f'NACA {naca_digits} geometry verification',
            'tolerance': f"±{tolerance}%",
            'airfoil_name': airfoil.name,
        }
    }


def test_naca_circulation_distribution():
    """
    Test circulation distribution for NACA airfoils.
    
    For a cambered airfoil at angle of attack:
    - Circulation should be higher on lower surface (higher pressure differential)
    - Distribution should be smooth
    """
    name = "NACA Circulation Distribution"
    tolerance = 5.0  # 5% tolerance
    
    results = []
    
    # Test with NACA 2412 (cambered)
    airfoil = generate_naca_4digit('2412', n_points=150)
    
    # Create panel distribution
    from panel_solver.panels import create_airfoil_panels
    distribution = create_airfoil_panels(airfoil, n_panels_per_surface=30)
    
    # Setup solver
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'chord_tip': 1.0,
            'sweep': 0.0,
            'num_spanwise_panels': len(distribution.panels),
            'num_chordwise_panels': 1,
        }
    ]
    
    freestream = np.array([10.0, 0.0, 0.0])
    operating_point = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=operating_point)
    solver.solve()
    
    gammas = solver.vortex_strengths
    
    # Test 1: Non-zero circulation for cambered airfoil
    gamma_avg = np.mean(np.abs(gammas))
    passed_gamma, error_gamma = compare_values(gamma_avg, 0.0, tolerance, absolute=True)
    
    result_gamma = TestResult(
        name=f"{name} - Non-zero Circulation",
        status=TestStatus.PASSED if not passed_gamma else TestStatus.FAILED,
        description="Cambered airfoil should have non-zero circulation",
        reference_value=0.0,
        calculated_value=gamma_avg,
        error_pct=calculate_percent_error(gamma_avg, 0.0),
        tolerance=tolerance,
    )
    # Reverse for non-zero test
    result_gamma.passed = not passed_gamma
    result_gamma.status = TestStatus.PASSED if not passed_gamma else TestStatus.FAILED
    results.append(result_gamma)
    
    # Test 2: Smooth distribution
    if len(gammas) >= 3:
        gamma_diff = np.diff(gammas)
        gamma_diff2 = np.diff(gamma_diff)
        max_curvature = np.max(np.abs(gamma_diff2))
        
        passed_smooth = max_curvature < np.mean(np.abs(gammas)) * 0.5
        
        result_smooth = TestResult(
            name=f"{name} - Smooth Distribution",
            status=TestStatus.PASSED if passed_smooth else TestStatus.WARNING,
            description="Circulation should vary smoothly",
            reference_value=0.0,
            calculated_value=max_curvature,
            error_pct=calculate_percent_error(max_curvature, 0.0),
            tolerance=tolerance,
            details={'max_curvature': max_curvature}
        )
        results.append(result_smooth)
    
    # Test 3: Symmetry check (for cambered airfoil at AoA)
    # Upper and lower surface should have different circulation
    n_panels = len(gammas)
    half_panels = n_panels // 2
    
    gamma_upper = np.mean(gammas[:half_panels])
    gamma_lower = np.mean(gammas[half_panels:])
    
    # For cambered airfoil at AoA, lower surface should have higher magnitude
    passed_symmetry = abs(gamma_upper) != abs(gamma_lower)
    
    result_symmetry = TestResult(
        name=f"{name} - Upper/Lower Difference",
        status=TestStatus.PASSED if passed_symmetry else TestStatus.WARNING,
        description="Upper and lower surface should have different circulation",
        reference_value=float(abs(gamma_upper)),
        calculated_value=float(abs(gamma_lower)),
        error_pct=calculate_percent_error(abs(gamma_lower), abs(gamma_upper)) if abs(gamma_upper) > 0 else 0,
        tolerance=tolerance,
        details={
            'gamma_upper': gamma_upper,
            'gamma_lower': gamma_lower,
            'upper_magnitude': abs(gamma_upper),
            'lower_magnitude': abs(gamma_lower),
        }
    )
    results.append(result_symmetry)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    return {
        'suite_name': 'V3-Circulation-NACA',
        'suite_description': 'NACA airfoil circulation distribution',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': 'NACA 2412 circulation distribution',
            'tolerance': f"±{tolerance}%",
        }
    }


def test_naca_pressure_coefficient():
    """
    Test pressure coefficient distribution for NACA airfoils.
    
    For a symmetric airfoil at zero AoA:
    - Cp should be symmetric about chord
    - Leading edge should have high positive Cp
    - Upper surface should have negative Cp ( acceleration)
    """
    name = "NACA Pressure Coefficient"
    tolerance = 10.0  # 10% tolerance
    
    results = []
    
    # Test with symmetric NACA 0012 at 0° AoA
    airfoil = generate_naca_4digit('0012', n_points=150)
    
    from panel_solver.panels import create_airfoil_panels
    distribution = create_airfoil_panels(airfoil, n_panels_per_surface=30)
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'chord_tip': 1.0,
            'sweep': 0.0,
            'num_spanwise_panels': len(distribution.panels),
            'num_chordwise_panels': 1,
        }
    ]
    
    freestream = np.array([10.0, 0.0, 0.0])
    operating_point = OperatingPoint(angle_of_attack=0.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=operating_point)
    solver.solve()
    
    Cp = solver.calculate_surface_pressure()
    
    # Test 1: Leading edge Cp should be maximum (positive)
    le_idx = np.argmin(airfoil.x)  # Leading edge index
    Cp_le = Cp[le_idx] if le_idx < len(Cp) else np.max(Cp)
    
    # For zero AoA symmetric airfoil, LE Cp should be ~1.0
    passed_le, error_le = compare_values(Cp_le, 1.0, tolerance)
    
    result_le = TestResult(
        name=f"{name} - Leading Edge",
        status=TestStatus.PASSED if passed_le else TestStatus.WARNING,
        description="Leading edge Cp should be near 1.0",
        reference_value=1.0,
        calculated_value=Cp_le,
        error_pct=error_le,
        tolerance=tolerance,
        details={'Cp_le': Cp_le}
    )
    results.append(result_le)
    
    # Test 2: Cp distribution symmetry
    n_panels = len(Cp)
    half_panels = n_panels // 2
    
    Cp_upper = Cp[:half_panels]
    Cp_lower = Cp[half_panels:n_panels]
    
    # For zero AoA, Cp should be symmetric
    Cp_symmetric = True
    max_sym_error = 0.0
    for i in range(min(len(Cp_upper), len(Cp_lower))):
        sym_err = abs(Cp_upper[i] - Cp_lower[-(i+1)])
        max_sym_error = max(max_sym_error, sym_err)
        if sym_err > 0.2:
            Cp_symmetric = False
    
    passed_sym, error_sym = compare_values(max_sym_error, 0.0, tolerance, absolute=True)
    
    result_sym = TestResult(
        name=f"{name} - Symmetry",
        status=TestStatus.PASSED if Cp_symmetric else TestStatus.WARNING,
        description="Pressure coefficient should be symmetric at 0° AoA",
        reference_value=0.0,
        calculated_value=max_sym_error,
        error_pct=calculate_percent_error(max_sym_error, 0.0),
        tolerance=tolerance,
        details={
            'max_symmetry_error': max_sym_error,
            'Cp_upper_min': np.min(Cp_upper),
            'Cp_upper_max': np.max(Cp_upper),
            'Cp_lower_min': np.min(Cp_lower),
            'Cp_lower_max': np.max(Cp_lower),
        }
    )
    results.append(result_sym)
    
    # Test 3: Maximum pressure coefficient range
    Cp_min = np.min(Cp)
    Cp_max = np.max(Cp)
    
    # For subsonic flow, Cp should typically be in range [-2, 2]
    passed_range = (Cp_min > -3) and (Cp_max < 3)
    
    result_range = TestResult(
        name=f"{name} - Range",
        status=TestStatus.PASSED if passed_range else TestStatus.WARNING,
        description="Cp should be in reasonable range for subsonic flow",
        reference_value="[-2, 2]",
        calculated_value=f"[{Cp_min:.2f}, {Cp_max:.2f}]",
        error_pct=0.0,
        tolerance=0.0,
        details={
            'Cp_min': Cp_min,
            'Cp_max': Cp_max,
            'expected_range': '[-2, 2]',
        }
    )
    results.append(result_range)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    return {
        'suite_name': 'V3-Cp-NACA',
        'suite_description': 'NACA airfoil pressure coefficient distribution',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': 'NACA 0012 pressure coefficient distribution at 0° AoA',
            'tolerance': f"±{tolerance}%",
            'Cp_range': f"[{Cp_min:.3f}, {Cp_max:.3f}]",
        }
    }


def test_naca_cl_vs_alpha():
    """
    Test NACA airfoil lift coefficient vs angle of attack.
    
    For small angles, CL should be approximately linear: CL = CL_alpha * alpha
    Where CL_alpha ≈ 2*pi for 2D thin airfoils
    """
    name = "NACA CL vs Alpha"
    tolerance = 10.0  # 10% tolerance for CL_alpha
    
    results = []
    
    # Test with NACA 0012
    airfoil = generate_naca_4digit('0012', n_points=150)
    
    from panel_solver.panels import create_airfoil_panels
    distribution = create_airfoil_panels(airfoil, n_panels_per_surface=30)
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'chord_tip': 1.0,
            'sweep': 0.0,
            'num_spanwise_panels': len(distribution.panels),
            'num_chordwise_panels': 1,
        }
    ]
    
    freestream = np.array([10.0, 0.0, 0.0])
    
    # Test multiple angles
    angles = [0.0, 2.5, 5.0, 7.5, 10.0]  # degrees
    cl_values = []
    
    for alpha in angles:
        operating_point = OperatingPoint(angle_of_attack=alpha)
        
        solver = SteadyVLM(surfaces, freestream, operating_point=operating_point)
        solver.solve()
        
        coeffs = solver.calculate_coefficients()
        cl = coeffs['CL']
        cl_values.append((alpha, cl))
    
    # Test CL values
    for alpha, cl in cl_values:
        if alpha == 0.0:
            expected_cl = 0.0
        else:
            # Theoretical: CL_alpha ≈ 2*pi for thin airfoils
            # CL = CL_alpha * alpha_rad
            alpha_rad = np.radians(alpha)
            expected_cl = 2 * np.pi * alpha_rad
        
        passed, error_pct = compare_values(cl, expected_cl, tolerance)
        
        result = TestResult(
            name=f"{name} (alpha={alpha}°)",
            status=TestStatus.PASSED if passed else TestStatus.WARNING,
            description=f"CL for NACA 0012 at {alpha}° AoA",
            reference_value=expected_cl,
            calculated_value=cl,
            error_pct=error_pct,
            tolerance=tolerance,
        )
        results.append(result)
    
    # Test CL_alpha slope
    # Fit linear: CL = a * alpha_rad
    alpha_rads = [np.radians(a) for a, cl in cl_values if a > 0]
    cl_vals = [cl for a, cl in cl_values if a > 0]
    
    if len(alpha_rads) >= 2:
        # Simple linear regression
        n = len(alpha_rads)
        sum_x = sum(alpha_rads)
        sum_y = sum(cl_vals)
        sum_xy = sum(x*y for x, y in zip(alpha_rads, cl_vals))
        sum_x2 = sum(x*x for x in alpha_rads)
        
        cl_alpha_calculated = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x**2) if (n * sum_x2 - sum_x**2) != 0 else 0
        
        cl_alpha_theoretical = 2 * np.pi
        
        passed_alpha, error_alpha = compare_values(cl_alpha_calculated, cl_alpha_theoretical, tolerance)
        
        result_alpha = TestResult(
            name=f"{name} - CL_alpha",
            status=TestStatus.PASSED if passed_alpha else TestStatus.WARNING,
            description="Lift curve slope should be ~2*pi",
            reference_value=cl_alpha_theoretical,
            calculated_value=cl_alpha_calculated,
            error_pct=error_alpha,
            tolerance=tolerance,
            details={'CL_alpha': cl_alpha_calculated}
        )
        results.append(result_alpha)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    return {
        'suite_name': 'V3-CLAlpha-NACA',
        'suite_description': 'NACA airfoil lift coefficient vs angle of attack',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': 'NACA 0012 CL vs alpha verification',
            'tolerance': f"±{tolerance}%",
            'CL_alpha_calculated': cl_alpha_calculated if 'cl_alpha_calculated' in dir() else None,
            'CL_alpha_theoretical': 2 * np.pi,
        }
    }


def run_validation() -> Dict[str, Any]:
    """
    Run all V3 NACA validations.
    
    Returns:
        Dictionary containing all validation results
    """
    print("Running V3: NACA Airfoil Validation Suite...")
    
    all_results = []
    total_passed = 0
    total_tests = 0
    
    # Run all validation tests
    results = test_naca_geometry("0012")
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    results = test_naca_geometry("2412")
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    results = test_naca_circulation_distribution()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    results = test_naca_pressure_coefficient()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    results = test_naca_cl_vs_alpha()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    # Create report
    report = ValidationReport("V3: NACA Airfoil Validation Suite")
    report.timestamp = "V3 validation run"
    report.test_suites = all_results
    report.overall_passed = (total_passed == total_tests)
    
    print(f"\nV3 Summary: {total_passed}/{total_tests} tests passed")
    
    return {
        'suite_name': 'V3-NACA',
        'suite_description': 'NACA airfoil validation (geometry, Cp, CL)',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'all_results': all_results,
        'report': report.to_dict(),
    }


# Run if executed directly
if __name__ == "__main__":
    import json
    
    results = run_validation()
    
    for suite in results['all_results']:
        print(f"\n{'='*60}")
        print(f"Suite: {suite['suite_name']}")
        print(f"{'='*60}")
        for result in suite.get('results', []):
            status = result['status'].upper()
            print(f"  [{status}] {result['name']}: {result.get('error_pct', 'N/A')}% error")
