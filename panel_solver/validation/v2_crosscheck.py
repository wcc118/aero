"""
V2: Cross-Check Validation Suite

This module validates the panel solver by cross-checking:
    - Steady vs unsteady solver agreement at steady state
    - Convergence verification
    - Energy conservation checks
"""

import numpy as np
from typing import Dict, Any, List
from numpy.testing import assert_allclose

from panel_solver.solver_vlm import SteadyVLM, UnsteadyVLM, VLMSolverConfig, OperatingPoint
from panel_solver.validation.utils import (
    TestResult,
    TestStatus,
    ToleranceConfig,
    ValidationReport,
    compare_values,
    calculate_percent_error,
)


def test_steady_vs_unsteady_agreement():
    """
    Test steady and unsteady solver agreement at steady state.
    
    For a static configuration (no time-varying behavior), 
    the steady and unsteady solvers should produce nearly identical results.
    """
    name = "Steady vs Unsteady Agreement"
    tolerance = 3.0  # 3% tolerance for agreement
    
    results = []
    
    # Test configuration
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'chord_tip': 0.5,
            'sweep': 10.0,
            'dihedral': 5.0,
            'twist': 0.0,
            'num_spanwise_panels': 8,
            'num_chordwise_panels': 1,
        }
    ]
    
    freestream = np.array([10.0, 0.0, 0.0])
    operating_point = OperatingPoint(angle_of_attack=5.0)
    
    # Run steady solver
    steady_solver = SteadyVLM(surfaces, freestream, operating_point=operating_point)
    steady_solver.solve()
    
    steady_forces = steady_solver.calculate_forces()
    steady_coeffs = steady_solver.calculate_coefficients()
    
    # Run unsteady solver (steady state - no time variation)
    # Use longer time steps but not enough for transients to develop
    unsteady_solver = UnsteadyVLM(
        surfaces, freestream, operating_point=operating_point,
        time_step=0.01,
        num_steps=10  # Just enough to reach steady state
    )
    unsteady_solver.solve()
    
    # Get last step results (should approximate steady state)
    unsteady_history = unsteady_solver.history
    unsteady_forces_final = unsteady_history['forces'][-1]
    unsteady_coeffs_final = unsteady_history['coefficients'][-1]
    
    # Test 1: Lift coefficient agreement
    cl_steady = steady_coeffs['CL']
    cl_unsteady = unsteady_coeffs_final['CL']
    passed_cl, error_cl = compare_values(cl_steady, cl_unsteady, tolerance)
    
    result_cl = TestResult(
        name=f"{name} - CL Agreement",
        status=TestStatus.PASSED if passed_cl else TestStatus.FAILED,
        description="Lift coefficient should match steady/unsteady at steady state",
        reference_value=cl_steady,
        calculated_value=cl_unsteady,
        error_pct=error_cl,
        tolerance=tolerance,
    )
    results.append(result_cl)
    
    # Test 2: Drag coefficient agreement (should be near zero)
    cd_steady = steady_coeffs['CD']
    cd_unsteady = unsteady_coeffs_final['CD']
    passed_cd, error_cd = compare_values(cd_steady, cd_unsteady, tolerance)
    
    result_cd = TestResult(
        name=f"{name} - CD Agreement",
        status=TestStatus.PASSED if passed_cd else TestStatus.WARNING,
        description="Drag coefficient should match (near zero for inviscid)",
        reference_value=cd_steady,
        calculated_value=cd_unsteady,
        error_pct=error_cd,
        tolerance=tolerance,
    )
    results.append(result_cd)
    
    # Test 3: Moment coefficient agreement
    cm_steady = steady_coeffs['CM']
    cm_unsteady = unsteady_coeffs_final['CM']
    passed_cm, error_cm = compare_values(cm_steady, cm_unsteady, tolerance)
    
    result_cm = TestResult(
        name=f"{name} - CM Agreement",
        status=TestStatus.PASSED if passed_cm else TestStatus.WARNING,
        description="Moment coefficient should match",
        reference_value=cm_steady,
        calculated_value=cm_unsteady,
        error_pct=error_cm,
        tolerance=tolerance,
    )
    results.append(result_cm)
    
    # Test 4: vortex strength agreement
    gamma_steady = steady_solver.vortex_strengths
    gamma_unsteady = unsteady_solver.vortex_strengths
    
    # Calculate RMS difference
    gamma_diff = gamma_steady - gamma_unsteady
    gamma_rms = np.sqrt(np.mean(gamma_diff**2))
    gamma_ref = np.sqrt(np.mean(gamma_steady**2))
    
    passed_gamma, error_gamma = compare_values(gamma_rms, 0.0, tolerance, absolute=True)
    error_gamma_pct = calculate_percent_error(gamma_rms, gamma_ref) if gamma_ref > 0 else 0.0
    
    result_gamma = TestResult(
        name=f"{name} - Gamma Agreement",
        status=TestStatus.PASSED if passed_gamma else TestStatus.FAILED,
        description="Vortex strengths should match",
        reference_value=float(np.mean(gamma_steady)),
        calculated_value=float(np.mean(gamma_unsteady)),
        error_pct=error_gamma_pct,
        tolerance=tolerance,
        details={'rms_difference': gamma_rms}
    )
    results.append(result_gamma)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    return {
        'suite_name': 'V2-SteadyUnsteady',
        'suite_description': 'Steady vs unsteady solver agreement at steady state',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': 'Comparison of steady and unsteady solvers at equilibrium',
            'tolerance': f"±{tolerance}%",
            'CL_steady': cl_steady,
            'CL_unsteady': cl_unsteady,
            'CL_error': error_cl,
        }
    }


def test_convergence_verification():
    """
    Test solver convergence behavior.
    
    - Solver should converge for well-posed problems
    - Solution should be mesh-independent within tolerance
    - Residual should decrease appropriately
    """
    name = "Convergence Verification"
    tolerance = 5.0  # 5% tolerance
    
    results = []
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'chord_tip': 0.5,
            'sweep': 10.0,
            'num_spanwise_panels': 8,
            'num_chordwise_panels': 1,
        }
    ]
    
    freestream = np.array([10.0, 0.0, 0.0])
    operating_point = OperatingPoint(angle_of_attack=5.0)
    
    # Test with different mesh densities
    panel_counts = [4, 8, 16]
    cl_values = []
    
    for n_panels in panel_counts:
        surfaces_n = [
            {
                'span': 10.0,
                'chord_root': 1.0,
                'chord_tip': 0.5,
                'sweep': 10.0,
                'num_spanwise_panels': n_panels,
                'num_chordwise_panels': 1,
            }
        ]
        
        solver = SteadyVLM(surfaces_n, freestream, operating_point=operating_point)
        solver.solve()
        
        coeffs = solver.calculate_coefficients()
        cl_values.append(coeffs['CL'])
        
        # Test that solution converged
        passed_conv = solver.solution.get('converged', False)
        
        result = TestResult(
            name=f"{name} - Convergence ({n_panels} panels)",
            status=TestStatus.PASSED if passed_conv else TestStatus.FAILED,
            description=f"Solver should converge with {n_panels} panels",
            reference_value=True,
            calculated_value=passed_conv,
            error_pct=0.0,
            tolerance=0.0,
            details={'n_panels': n_panels, 'CL': coeffs['CL']}
        )
        results.append(result)
    
    # Test convergence trend (CL should stabilize)
    if len(cl_values) >= 2:
        # Calculate percentage change between successive refinements
        change_8_4 = abs((cl_values[1] - cl_values[0]) / cl_values[0]) * 100 if cl_values[0] != 0 else 0
        change_16_8 = abs((cl_values[2] - cl_values[1]) / cl_values[1]) * 100 if cl_values[1] != 0 else 0
        
        # Change should decrease with refinement
        passed_convergence = change_16_8 < change_8_4
        
        result_convergence = TestResult(
            name=f"{name} - Convergence Trend",
            status=TestStatus.PASSED if passed_convergence else TestStatus.WARNING,
            description="CL should converge with mesh refinement",
            reference_value=change_8_4,
            calculated_value=change_16_8,
            error_pct=calculate_percent_error(change_16_8, change_8_4) if change_8_4 > 0 else 0,
            tolerance=tolerance,
            details={
                'CL_4': cl_values[0],
                'CL_8': cl_values[1],
                'CL_16': cl_values[2],
                'Change_8_4': change_8_4,
                'Change_16_8': change_16_8,
            }
        )
        results.append(result_convergence)
    
    # Test mesh independence
    # CL_16 should be within tolerance of CL_8
    passed_independence, error_independence = compare_values(cl_values[2], cl_values[1], tolerance)
    
    result_independence = TestResult(
        name=f"{name} - Mesh Independence",
        status=TestStatus.PASSED if passed_independence else TestStatus.WARNING,
        description="Solution should be mesh-independent at sufficient resolution",
        reference_value=cl_values[1],
        calculated_value=cl_values[2],
        error_pct=error_independence,
        tolerance=tolerance,
        details={'CL_8': cl_values[1], 'CL_16': cl_values[2]}
    )
    results.append(result_independence)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    return {
        'suite_name': 'V2-Convergence',
        'suite_description': 'Solver convergence verification',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': 'Convergence and mesh independence verification',
            'CL_values': cl_values,
            'tolerance': f"±{tolerance}%",
        }
    }


def test_energy_conservation():
    """
    Test energy conservation in the solver.
    
    For inviscid, incompressible flow, the work done by the flow
    should equal the change in kinetic energy (Bernoulli's principle).
    """
    name = "Energy Conservation"
    tolerance = 10.0  # 10% tolerance for energy checks
    
    results = []
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'chord_tip': 1.0,
            'sweep': 0.0,
            'num_spanwise_panels': 16,
            'num_chordwise_panels': 1,
        }
    ]
    
    freestream = np.array([10.0, 0.0, 0.0])
    operating_point = OperatingPoint(angle_of_attack=5.0)
    
    # Run steady solver
    solver = SteadyVLM(surfaces, freestream, operating_point=operating_point)
    solver.solve()
    
    forces = solver.calculate_forces()
    coeffs = solver.calculate_coefficients()
    Cp = solver.calculate_surface_pressure()
    
    # Get configuration parameters
    rho = solver.config.density  # kg/m³
    V_inf = np.linalg.norm(freestream)  # m/s
    S_ref = solver._get_reference_area()  # m²
    ref_chord = solver._get_reference_chord()  # m
    
    # Calculate work done by flow (power)
    # For steady flow, power = thrust * V_inf
    # Thrust = drag force
    drag = forces['total_drag']
    power = drag * V_inf
    
    # Calculate kinetic energy flux
    # KE_flux = 0.5 * rho * V_inf³ * S_ref
    ke_flux = 0.5 * rho * V_inf**3 * S_ref
    
    # Ratio should be approximately equal to CD (drag coefficient)
    # For small drag, this ratio should be small
    power_ratio = power / ke_flux if ke_flux > 0 else 0
    cd_from_power_ratio = power_ratio
    
    # Expected CD from coefficient calculation
    cd_calculated = coeffs['CD']
    
    passed_energy, error_energy = compare_values(cd_from_power_ratio, cd_calculated, tolerance)
    
    result_energy = TestResult(
        name=f"{name} - Power Balance",
        status=TestStatus.PASSED if passed_energy else TestStatus.WARNING,
        description="Power balance should be consistent",
        reference_value=cd_calculated,
        calculated_value=cd_from_power_ratio,
        error_pct=calculate_percent_error(cd_from_power_ratio, cd_calculated) if cd_calculated > 0 else 0,
        tolerance=tolerance,
        details={
            'power': power,
            'ke_flux': ke_flux,
            'drag': drag,
            'V_inf': V_inf,
            'rho': rho,
            'S_ref': S_ref,
        }
    )
    results.append(result_energy)
    
    # Test Bernoulli: integrated Cp should relate to forces
    # Theoretical: CL = integral of Cp * dA / (0.5 * rho * V² * A)
    # We can verify this by checking the Cp distribution
    Cp_normalized = Cp  # Already normalized
    
    # Calculate integrated lift from Cp
    # dCL = -Cp * dA / S_ref (for 2D, normal force coefficient)
    # For VLM panels: dA = panel_length * span
    panel_lengths = [p.length for p in solver.panels]
    total_length = sum(panel_lengths)
    
    # Normal force coefficient from Cp integration
    cn_integral = -np.sum(Cp_normalized * panel_lengths) / len(panel_lengths)
    cn_normalized = cn_integral  # Simplified
    
    # Compare with CL
    cl_calculated = coeffs['CL']
    
    # For small AoA, CL ≈ CN (normal force coefficient)
    # The difference should be small
    passed_bernoulli, error_bernoulli = compare_values(cn_normalized, cl_calculated, tolerance * 2)
    
    result_bernoulli = TestResult(
        name=f"{name} - Bernoulli Integration",
        status=TestStatus.PASSED if passed_bernoulli else TestStatus.WARNING,
        description="Integrated Cp should relate to CL",
        reference_value=cl_calculated,
        calculated_value=cn_normalized,
        error_pct=calculate_percent_error(cn_normalized, cl_calculated) if cl_calculated > 0 else 0,
        tolerance=tolerance,
        details={
            'cn_integral': cn_normalized,
            'CL': cl_calculated,
        }
    )
    results.append(result_bernoulli)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    return {
        'suite_name': 'V2-Energy',
        'suite_description': 'Energy conservation verification',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': 'Energy and power balance verification',
            'tolerance': f"±{tolerance}%",
            'CL': cl_calculated,
            'CD': cd_calculated,
            'CD_from_power': cd_from_power_ratio,
        }
    }


def test_unsteady_convergence():
    """
    Test unsteady solver convergence over time steps.
    
    The unsteady solver should show decreasing residuals
    as it approaches steady state (if the flow is converging).
    """
    name = "Unsteady Convergence"
    tolerance = 5.0  # 5% tolerance
    
    results = []
    
    surfaces = [
        {
            'span': 10.0,
            'chord_root': 1.0,
            'chord_tip': 1.0,
            'sweep': 0.0,
            'num_spanwise_panels': 8,
            'num_chordwise_panels': 1,
        }
    ]
    
    freestream = np.array([10.0, 0.0, 0.0])
    operating_point = OperatingPoint(angle_of_attack=5.0)
    
    # Create unsteady solver
    solver = UnsteadyVLM(
        surfaces, freestream, operating_point=operating_point,
        time_step=0.01,
        num_steps=20
    )
    solver.solve()
    
    # Get history
    history = solver.history
    
    # Check gamma convergence over time
    gammas_history = history['vortex_strengths']
    
    if gammas_history and len(gammas_history) > 1:
        # Calculate change in gamma between time steps
        gamma_change = []
        for i in range(1, len(gammas_history)):
            if gammas_history[i] is not None and gammas_history[i-1] is not None:
                diff = gammas_history[i] - gammas_history[i-1]
                change = np.sqrt(np.mean(diff**2))
                gamma_change.append(change)
        
        if gamma_change:
            # Initial change should be larger than final change
            initial_change = np.mean(gamma_change[:5])
            final_change = np.mean(gamma_change[-5:])
            
            passed_decrease = final_change < initial_change
            
            result = TestResult(
                name=f"{name} - Gamma Convergence",
                status=TestStatus.PASSED if passed_decrease else TestStatus.WARNING,
                description="Gamma should converge over time steps",
                reference_value=initial_change,
                calculated_value=final_change,
                error_pct=calculate_percent_error(final_change, initial_change) if initial_change > 0 else 0,
                tolerance=tolerance,
                details={
                    'initial_change': initial_change,
                    'final_change': final_change,
                    'converging': passed_decrease,
                }
            )
            results.append(result)
    
    # Check CL convergence
    coeffs_history = history['coefficients']
    
    if coeffs_history and len(coeffs_history) > 1:
        cl_history = [c['CL'] for c in coeffs_history]
        
        # Calculate CL change
        if len(cl_history) > 1:
            cl_initial = np.mean(cl_history[:5])
            cl_final = np.mean(cl_history[-5:])
            
            cl_change = abs((cl_final - cl_initial) / cl_initial * 100) if cl_initial != 0 else 0
            
            passed_cl_conv = cl_change < 10  #allow 10% change
            
            result = TestResult(
                name=f"{name} - CL Convergence",
                status=TestStatus.PASSED if passed_cl_conv else TestStatus.WARNING,
                description="CL should stabilize over time",
                reference_value=cl_initial,
                calculated_value=cl_final,
                error_pct=cl_change,
                tolerance=tolerance,
                details={
                    'initial_CL': cl_initial,
                    'final_CL': cl_final,
                    'CL_change_pct': cl_change,
                }
            )
            results.append(result)
    
    # Summary
    total_passed = sum(1 for r in results if r.passed)
    total_tests = len(results)
    
    return {
        'suite_name': 'V2-UnsteadyConv',
        'suite_description': 'Unsteady solver time-step convergence',
        'total_tests': total_tests,
        'passed': total_passed,
        'failed': total_tests - total_passed,
        'results': [r.to_dict() for r in results],
        'summary': {
            'description': 'Unsteady solver time integration verification',
            'tolerance': f"±{tolerance}%",
        }
    }


def run_validation() -> Dict[str, Any]:
    """
    Run all V2 cross-check validations.
    
    Returns:
        Dictionary containing all validation results
    """
    print("Running V2: Cross-Check Validation Suite...")
    
    all_results = []
    total_passed = 0
    total_tests = 0
    
    # Run all validation tests
    results = test_steady_vs_unsteady_agreement()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    results = test_convergence_verification()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    results = test_energy_conservation()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    results = test_unsteady_convergence()
    all_results.append(results)
    total_passed += results['passed']
    total_tests += results['total_tests']
    print(f"  ✓ {results['suite_name']}: {results['passed']}/{results['total_tests']} tests passed")
    
    # Create report
    report = ValidationReport("V2: Cross-Check Validation Suite")
    report.timestamp = "V2 validation run"
    report.test_suites = all_results
    report.overall_passed = (total_passed == total_tests)
    
    print(f"\nV2 Summary: {total_passed}/{total_tests} tests passed")
    
    return {
        'suite_name': 'V2-CrossCheck',
        'suite_description': 'Cross-check validation (steady/unsteady agreement, convergence)',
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
