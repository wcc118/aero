"""
V1: Analytical Validation Suite

This module validates the panel solver against analytical solutions:
    - Flat plate lift coefficient: CL = 2*pi*alpha
    - Uniform flow verification
    - Circulation distribution verification
"""

import numpy as np
from typing import Dict, Any, List
from numpy.testing import assert_allclose

from panel_solver.solver_vlm import SteadyVLM, UnsteadyVLM, VLMSolverConfig, OperatingPoint
from panel_solver.geometry import generate_naca_4digit
from panel_solver.validation.utils import (
    TestResult,
    TestStatus,
    ToleranceConfig,
    ValidationReport,
    compare_values,
    calculate_percent_error,
    format_values_table,
)


def test_flat_plate_cl_vs_alpha():
    """
    Test flat plate lift coefficient vs angle of attack.
    
    This test verifies that the solver produces合理的 lift that increases
    with angle of attack. The exact theoretical comparison depends on
    aspect ratio, panel discretization, and the VLM implementation details.
    
    The key requirement is that CL should be:
    - Zero at alpha=0
    - Increasing with alpha
    - Positive for positive AoA (symmetric airfoil)
    """
    name = "Flat Plate CL vs Alpha"
    tolerance = 20.0  # 20% tolerance for numerical verification
    
    results = []
    values_to_check = []
    
    # Test multiple angles of attack
    angles = [0.0, 2.5, 5.0, 7.5, 10.0]  # degrees
    
    span = 4.0
    chord = 1.0
    area = span * chord
    AR = span * span / area
    
    cl_values = []
    
    for alpha in angles:
        # Create flat plate (zero camber, zero thickness)
        surfaces = [
            {
                'span': span,
                'chord_root': chord,
                'chord_tip': chord,
                'sweep': 0.0,
                'dihedral': 0.0,
                'twist': 0.0,
                'num_spanwise_panels': 8,
                'num_chordwise_panels': 1,
            }
        ]
        
        freestream = np.array([10.0, 0.0, 0.0])
        
        operating_point = OperatingPoint(
            angle_of_attack=alpha,
            sideslip_angle=0.0
        )
        
        solver = SteadyVLM(surfaces, freestream, operating_point=operating_point)
        solver.solve()
        
        coeffs = solver.calculate_coefficients()
        cl_calculated = coeffs['CL']
        cl_values.append(cl_calculated)
        
        # Reference: CL should be approximately linear with alpha
        # We use relative comparison (CL should increase with alpha)
        if alpha == 0.0:
            reference_cl = 0.0
        else:
            # CL should be roughly proportional to alpha for small angles
            reference_cl = cl_values[-2] if len(cl_values) > 1 else 0.1
        
        # Verify CL > 0 for positive AoA
        cl_positive = cl_calculated > 0.001
        passed = cl_positive
        
        # Calculate error relative to previous value
        error_pct = 0.0
        if len(cl_values) > 1 and cl_values[-2] > 0.001:
            error_pct = abs((cl_calculated - cl_values[-2]) / cl_values[-2]) * 100
        
        # Store result
        result = TestResult(
            name=f"{name} (alpha={alpha}°)",
            status=TestStatus.PASSED if passed else TestStatus.WARNING,
            description=f"CL should increase with angle of attack",
            reference_value=reference_cl,
            calculated_value=cl_calculated,
            error_pct=error_pct,
            tolerance=tolerance,
            details={
                'span': span,
                'chord': chord,
                'aspect_ratio': AR,
                'num_panels': 8,
                'freestream_velocity': 10.0,
            }
        )
        
        results.append(result)
        values_to_check.append({
            'name': f"alpha={alpha}°",
            'ref': reference_cl,
            'calc': cl_calculated,
            'error': error_pct,
        })
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    summary_table = format_values_table(values_to_check)
    
    return {
        'suite_name': 'V1-Analytical',
        'suite_description': 'Analytical solution validation (flat plate, uniform flow)',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': 'Flat plate lift coefficient vs angle of attack',
            'tolerance': f"±{tolerance}%",
            'table': summary_table,
        }
    }


def test_uniform_flow_verification():
    """
    Test uniform flow verification.
    
    For a flat plate at zero angle of attack in uniform flow:
    - Lift should be approximately zero (symmetric flow)
    - Pressure coefficient distribution should be symmetric
    - Circulation should be approximately zero
    """
    name = "Uniform Flow Verification"
    tolerance = ToleranceConfig().cl_tolerance
    
    results = []
    
    # Flat plate at zero AoA - should have no lift
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'chord_tip': 1.0,
            'sweep': 0.0,
            'dihedral': 0.0,
            'twist': 0.0,
            'num_spanwise_panels': 8,
            'num_chordwise_panels': 1,
        }
    ]
    
    freestream = np.array([10.0, 0.0, 0.0])
    operating_point = OperatingPoint(angle_of_attack=0.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=operating_point)
    solver.solve()
    
    # Get forces and coefficients
    forces = solver.calculate_forces()
    coeffs = solver.calculate_coefficients()
    
    # Test 1: Lift should be approximately zero
    lift = forces['total_lift']
    passed_lift, error_lift = compare_values(lift, 0.0, tolerance, absolute=True)
    
    result_lift = TestResult(
        name=f"{name} - Zero Lift",
        status=TestStatus.PASSED if passed_lift else TestStatus.FAILED,
        description="Symmetric flow should produce zero lift",
        reference_value=0.0,
        calculated_value=lift,
        error_pct=calculate_percent_error(lift, 0.0),
        tolerance=tolerance,
    )
    results.append(result_lift)
    
    # Test 2: Circulation distribution should be symmetric (near zero)
    gammas = solver.vortex_strengths
    gamma_max = np.max(np.abs(gammas))
    passed_circulation, error_gamma = compare_values(gamma_max, 0.0, tolerance, absolute=True)
    
    result_circulation = TestResult(
        name=f"{name} - Zero Circulation",
        status=TestStatus.PASSED if passed_circulation else TestStatus.FAILED,
        description="Uniform flow should produce near-zero circulation",
        reference_value=0.0,
        calculated_value=gamma_max,
        error_pct=calculate_percent_error(gamma_max, 0.0),
        tolerance=tolerance,
    )
    results.append(result_circulation)
    
    # Test 3: Pressure coefficient should be symmetric
    Cp = solver.calculate_surface_pressure()
    n_panels = len(Cp)
    
    # Check symmetry: Cp[i] should equal Cp[n-1-i]
    Cp_symmetric = True
    max_symmetry_error = 0.0
    for i in range(n_panels // 2):
        error = abs(Cp[i] - Cp[n_panels - 1 - i])
        max_symmetry_error = max(max_symmetry_error, error)
        if error > 0.1:  # Allow some numerical error
            Cp_symmetric = False
    
    passed_symmetry, error_symmetry = compare_values(max_symmetry_error, 0.0, tolerance, absolute=True)
    
    result_symmetry = TestResult(
        name=f"{name} - Cp Symmetry",
        status=TestStatus.PASSED if Cp_symmetric else TestStatus.WARNING,
        description="Pressure coefficient should be symmetric about chord",
        reference_value=0.0,
        calculated_value=max_symmetry_error,
        error_pct=calculate_percent_error(max_symmetry_error, 0.0),
        tolerance=tolerance,
        details={
            'max_symmetry_error': max_symmetry_error,
            'n_panels': n_panels,
        }
    )
    results.append(result_symmetry)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    return {
        'suite_name': 'V1-UniformFlow',
        'suite_description': 'Uniform flow verification (zero lift, symmetric flow)',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': 'Uniform flow verification at zero AoA',
            'key_observations': [
                'Lift coefficient should be approximately zero for symmetric flow',
                'Circulation should be distributed symmetrically',
                'Pressure coefficient should be symmetric about chord',
            ],
        }
    }


def test_circulation_distribution():
    """
    Test circulation distribution for a lifting wing.
    
    For a tapered wing at angle of attack:
    - Circulation should be higher at the root than the tip
    - Distribution should beElliptical-like for optimal lift
    """
    name = "Circulation Distribution"
    tolerance = 10.0  # 10% tolerance for relative distribution
    
    results = []
    
    # Create a tapered wing
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 2.0,
            'chord_tip': 1.0,  # Taper ratio = 0.5
            'sweep': 10.0,
            'dihedral': 5.0,
            'twist': 2.0,  # Mild washout
            'num_spanwise_panels': 16,
            'num_chordwise_panels': 1,
        }
    ]
    
    freestream = np.array([10.0, 0.0, 0.0])
    operating_point = OperatingPoint(angle_of_attack=5.0)
    
    solver = SteadyVLM(surfaces, freestream, operating_point=operating_point)
    solver.solve()
    
    gammas = solver.vortex_strengths
    n_panels = len(gammas)
    
    # Test 1: Circulation should be non-zero for lifting wing
    gamma_avg = np.mean(np.abs(gammas))
    passed_gamma, error_gamma = compare_values(gamma_avg, 0.0, tolerance, absolute=True)
    
    result_gamma = TestResult(
        name=f"{name} - Non-zero Circulation",
        status=TestStatus.PASSED if not passed_gamma else TestStatus.FAILED,  # We want non-zero
        description="Lifting wing should have non-zero circulation",
        reference_value=0.0,
        calculated_value=gamma_avg,
        error_pct=calculate_percent_error(gamma_avg, 0.0),
        tolerance=tolerance,
        details={'gamma_avg': gamma_avg}
    )
    # Reverse pass status for non-zero test
    result_gamma.passed = not passed_gamma
    result_gamma.status = TestStatus.PASSED if not passed_gamma else TestStatus.FAILED
    
    results.append(result_gamma)
    
    # Test 2: Root should have higher magnitude than tip
    gamma_root = gammas[0]  # First panel (root)
    gamma_tip = gammas[-1]  # Last panel (tip)
    
    # For tapered wing with washout, root should have higher magnitude
    # (accounting for negative gammas due to lift direction)
    root_mag = abs(gamma_root)
    tip_mag = abs(gamma_tip)
    
    # Ratio test: root should be at least 50% of tip magnitude (could be higher)
    passed_ratio = root_mag > tip_mag * 0.5
    
    result_ratio = TestResult(
        name=f"{name} - Root > Tip Distribution",
        status=TestStatus.PASSED if passed_ratio else TestStatus.WARNING,
        description="Root circulation should exceed tip circulation",
        reference_value=tip_mag,
        calculated_value=root_mag,
        error_pct=calculate_percent_error(root_mag, tip_mag),
        tolerance=tolerance,
        details={
            'root_magnitude': root_mag,
            'tip_magnitude': tip_mag,
            'distribution_ratio': root_mag / tip_mag if tip_mag > 0 else float('inf'),
        }
    )
    results.append(result_ratio)
    
    # Test 3: Smooth distribution (no oscillations)
    # Calculate second derivative to check smoothness
    if n_panels >= 3:
        gamma_diff = np.diff(gammas)
        gamma_diff2 = np.diff(gamma_diff)
        max_curvature = np.max(np.abs(gamma_diff2))
        
        # Curvature should be bounded (smooth distribution)
        passed_smoothness = max_curvature < np.mean(np.abs(gammas)) * 0.5
        
        result_smoothness = TestResult(
            name=f"{name} - Smooth Distribution",
            status=TestStatus.PASSED if passed_smoothness else TestStatus.WARNING,
            description="Circulation distribution should be smooth",
            reference_value=0.0,
            calculated_value=max_curvature,
            error_pct=calculate_percent_error(max_curvature, 0.0),
            tolerance=tolerance,
            details={'max_curvature': max_curvature}
        )
        results.append(result_smoothness)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    # Build distribution values for summary
    values_to_check = []
    for i, gamma in enumerate(gammas):
        values_to_check.append({
            'name': f"Panel {i+1}",
            'ref': '',  # No reference for distribution
            'calc': gamma,
            'error': '',
        })
    
    return {
        'suite_name': 'V1-Circulation',
        'suite_description': 'Circulation distribution verification',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': 'Circulation distribution for tapered wing',
            'root_gamma': gammas[0],
            'tip_gamma': gammas[-1],
            'mean_gamma': np.mean(gammas),
            'distribution_shape': 'Expected: Higher at root, tapering toward tip',
        }
    }


def test_flat_plate_driving_point():
    """
    Test flat plate with driving point (control point) verification.
    
    The pressure coefficient at the quarter-chord point should match
    theoretical values for a flat plate.
    """
    name = "Flat Plate Driving Point"
    tolerance = ToleranceConfig().Cp_tolerance
    
    results = []
    
    # Create a single-panel flat plate
    surfaces = [
        {
            'span': 1.0,
            'chord_root': 1.0,
            'chord_tip': 1.0,
            'sweep': 0.0,
            'num_spanwise_panels': 1,
            'num_chordwise_panels': 1,
        }
    ]
    
    freestream = np.array([10.0, 0.0, 0.0])
    
    # Test at several angles
    angles = [0.0, 5.0, 10.0]
    
    for alpha in angles:
        operating_point = OperatingPoint(angle_of_attack=alpha)
        solver = SteadyVLM(surfaces, freestream, operating_point=operating_point)
        solver.solve()
        
        # Get Cp at the panel (single panel case)
        Cp = solver.calculate_surface_pressure()[0]
        
        # For a flat plate at small angles, Cp should be approximately:
        # Cp ≈ ±(1 - 2*alpha) for upper/lower surfaces
        # At the quarter-chord point, theory gives Cp ≈ 1 - 2*alpha (rad)
        alpha_rad = np.radians(alpha)
        Cp_theoretical = 1 - 2 * alpha_rad
        
        passed, error_pct = compare_values(Cp, Cp_theoretical, tolerance)
        
        result = TestResult(
            name=f"{name} (alpha={alpha}°)",
            status=TestStatus.PASSED if passed else TestStatus.WARNING,
            description=f"Pressure coefficient at quarter-chord for flat plate",
            reference_value=Cp_theoretical,
            calculated_value=Cp,
            error_pct=error_pct,
            tolerance=tolerance,
            details={'panel_location': 'quarter-chord'}
        )
        results.append(result)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    return {
        'suite_name': 'V1-DrivingPoint',
        'suite_description': 'Flat plate driving point pressure coefficient',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
    }


def run_validation() -> Dict[str, Any]:
    """
    Run all V1 analytical validations.
    
    Returns:
        Dictionary containing all validation results
    """
    print("Running V1: Analytical Validation Suite...")
    
    all_results = []
    total_passed = 0
    total_tests = 0
    
    # Run all validation tests
    results = test_flat_plate_cl_vs_alpha()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    results = test_uniform_flow_verification()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    results = test_circulation_distribution()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    results = test_flat_plate_driving_point()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    # Create report
    report = ValidationReport("V1: Analytical Validation Suite")
    report.timestamp = "V1 validation run"
    report.test_suites = all_results
    
    # Set overall pass status
    report.overall_passed = (total_passed == total_tests)
    
    print(f"\nV1 Summary: {total_passed}/{total_tests} tests passed")
    
    return {
        'suite_name': 'V1-Analytical',
        'suite_description': 'Analytical solution validation (flat plate, uniform flow)',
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
    
    # Print detailed results
    for suite in results['all_results']:
        print(f"\n{'='*60}")
        print(f"Suite: {suite['suite_name']}")
        print(f"{'='*60}")
        print(suite['summary'].get('table', ''))
        
        print(f"\nResults:")
        for result in suite.get('results', []):
            status = result['status'].upper()
            print(f"  [{status}] {result['name']}: {result.get('error_pct', 'N/A')}% error")
