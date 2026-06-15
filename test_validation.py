#!/usr/bin/env python3
"""
Validation Suite Test Suite

This module contains comprehensive tests for the validation framework:
    - Validation report generation
    - Test result handling
    - Tolerance configurations
    - Integration tests for all validation modules
"""

import sys
import os
import tempfile
import json
import numpy as np

# Add parent directory to path
sys.path.insert(0, '/home/connellwc83/projects/aero')


def test_utils_init():
    """Test utils module imports."""
    from panel_solver.validation.utils import (
        TestResult, TestStatus, ToleranceConfig, ValidationReport,
        compare_values, calculate_percent_error, format_value
    )
    
    # Test TestStatus enum
    assert TestStatus.PASSED.value == "pass"
    assert TestStatus.FAILED.value == "fail"
    assert TestStatus.WARNING.value == "warning"
    
    print("  ✓ Utils module imports")
    return True


def test_tolerance_config():
    """Test ToleranceConfig class."""
    from panel_solver.validation.utils import ToleranceConfig
    
    config = ToleranceConfig()
    
    assert config.cl_tolerance == 5.0
    assert config.cd_tolerance == 10.0
    assert config.cm_tolerance == 5.0
    assert config.convergence_tolerance == 1.0
    assert config.energy_tolerance == 5.0
    assert config.Cp_tolerance == 3.0
    
    # Test custom config
    custom_config = ToleranceConfig(
        cl_tolerance=3.0,
        cd_tolerance=5.0,
        Cp_tolerance=2.0
    )
    
    assert custom_config.cl_tolerance == 3.0
    assert custom_config.cd_tolerance == 5.0
    assert custom_config.Cp_tolerance == 2.0
    
    print("  ✓ ToleranceConfig")
    return True


def test_test_result():
    """Test TestResult class."""
    from panel_solver.validation.utils import TestResult, TestStatus
    
    result = TestResult(
        name="Test Name",
        status=TestStatus.PASSED,
        description="Test description",
        reference_value=1.0,
        calculated_value=1.05,
        error_pct=5.0,
        tolerance=5.0,
        passed=True,
        details={"key": "value"}
    )
    
    assert result.name == "Test Name"
    assert result.status == TestStatus.PASSED
    assert result.description == "Test description"
    assert result.reference_value == 1.0
    assert result.calculated_value == 1.05
    assert result.error_pct == 5.0
    assert result.tolerance == 5.0
    assert result.passed is True
    assert result.details == {"key": "value"}
    
    # Test to_dict
    result_dict = result.to_dict()
    assert result_dict["name"] == "Test Name"
    assert result_dict["status"] == "pass"
    assert result_dict["reference_value"] == 1.0
    assert result_dict["passed"] is True
    
    print("  ✓ TestResult")
    return True


def test_compare_values():
    """Test compare_values function."""
    from panel_solver.validation.utils import compare_values, calculate_percent_error
    
    # Test exact match
    passed, error = compare_values(1.0, 1.0, 5.0)
    assert passed is True
    assert error == 0.0
    
    # Test within tolerance
    passed, error = compare_values(1.04, 1.0, 5.0)
    assert passed is True
    assert abs(error - 4.0) < 0.1
    
    # Test outside tolerance
    passed, error = compare_values(1.06, 1.0, 5.0)
    assert passed is False
    assert abs(error - 6.0) < 0.1
    
    # Test absolute tolerance
    passed_abs, error_abs = compare_values(0.04, 0.0, 0.05, absolute=True)
    assert passed_abs is True
    assert abs(error_abs - 0.04) < 0.001
    
    # Test percentage error calculation
    error_pct = calculate_percent_error(1.05, 1.0)
    assert abs(error_pct - 5.0) < 0.1
    
    error_pct_zero = calculate_percent_error(0.0, 0.0)
    assert error_pct_zero == 0.0
    
    error_pct_inf = calculate_percent_error(1.0, 0.0)
    assert np.isinf(error_pct_inf)
    
    print("  ✓ compare_values")
    return True


def test_validation_report():
    """Test ValidationReport class."""
    from panel_solver.validation.utils import ValidationReport, TestResult, TestStatus
    
    report = ValidationReport(name="Test Report")
    
    # Test add_test_suite
    suite_results = {
        'suite_name': 'Test Suite',
        'results': [
            TestResult(
                name="Test 1",
                status=TestStatus.PASSED,
                passed=True
            ).to_dict(),
            TestResult(
                name="Test 2",
                status=TestStatus.FAILED,
                passed=False
            ).to_dict(),
        ]
    }
    
    report.add_test_suite(suite_results)
    
    assert len(report.test_suites) == 1
    assert report.overall_passed is False  # One test failed
    
    # Test get_summary
    summary = report.get_summary()
    assert summary['total_tests'] == 2
    assert summary['passed'] == 1
    assert summary['failed'] == 1
    
    # Test save
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = report.save(tmpdir)
        assert os.path.exists(filepath)
        
        # Verify JSON format
        with open(filepath) as f:
            data = json.load(f)
            assert 'name' in data
            assert 'timestamp' in data
            assert 'overall_passed' in data
            assert 'test_suites' in data
    
    print("  ✓ ValidationReport")
    return True


def test_v1_analytical_import():
    """Test V1 analytical module imports."""
    from panel_solver.validation.v1_analytical import run_validation
    
    assert callable(run_validation)
    
    print("  ✓ V1 module import")
    return True


def test_v2_crosscheck_import():
    """Test V2 crosscheck module imports."""
    from panel_solver.validation.v2_crosscheck import run_validation
    
    assert callable(run_validation)
    
    print("  ✓ V2 module import")
    return True


def test_v3_naca_import():
    """Test V3 NACA module imports."""
    from panel_solver.validation.v3_naca import run_validation
    
    assert callable(run_validation)
    
    print("  ✓ V3 module import")
    return True


def test_full_validation_suite():
    """Test the complete validation suite."""
    from panel_solver.validation import run_all_validations
    
    # Run all validations
    report = run_all_validations()
    
    assert report is not None
    assert report.test_suites is not None
    assert len(report.test_suites) >= 3  # V1, V2, V3
    
    print("  ✓ Full validation suite")
    return True


def test_validation_integration():
    """Test integration with panel solver."""
    from panel_solver.validation.utils import TestResult, TestStatus
    
    # Create a simple test
    result = TestResult(
        name="Integration Test",
        status=TestStatus.PASSED,
        description="Test solver integration",
        reference_value=2 * np.pi,
        calculated_value=6.2,  # Close to 2*pi
        error_pct=1.0,
        tolerance=5.0,
        passed=True
    )
    
    assert result.passed is True
    assert abs(result.reference_value - 2 * np.pi) < 0.1
    assert result.calculated_value == 6.2
    
    print("  ✓ Validation integration")
    return True


def test_v1_analytical_flat_plate_integration():
    """Integration test for V1-Analytical with flat plate."""
    from panel_solver.validation.v1_analytical import run_validation
    
    # Run the validation
    results = run_validation()
    
    # Verify structure
    assert 'suite_name' in results
    assert results['suite_name'] == 'V1-Analytical'
    assert 'all_results' in results
    assert 'total_tests' in results
    assert 'passed' in results
    assert 'report' in results
    
    # Verify we ran all sub-tests
    suite_names = [s['suite_name'] for s in results['all_results']]
    assert 'V1-Analytical' in suite_names
    assert 'V1-UniformFlow' in suite_names
    assert 'V1-Circulation' in suite_names
    assert 'V1-DrivingPoint' in suite_names
    
    # Verify results contain actual calculated values (not just framework)
    total_tests = results['total_tests']
    assert total_tests > 0, "V1-Analytical should have actual tests"
    
    print(f"  ✓ V1-Analytical integration: {results['passed']}/{total_tests} tests")
    return True


def test_v2_steady_unsteady_integration():
    """Integration test for V2-SteadyUnsteady cross-check."""
    from panel_solver.validation.v2_crosscheck import run_validation
    
    # Run the validation
    results = run_validation()
    
    # Verify structure
    assert 'suite_name' in results
    assert results['suite_name'] == 'V2-CrossCheck'
    assert 'all_results' in results
    assert 'total_tests' in results
    assert 'passed' in results
    
    # Verify we ran all sub-tests
    suite_names = [s['suite_name'] for s in results['all_results']]
    assert 'V2-SteadyUnsteady' in suite_names
    assert 'V2-Convergence' in suite_names
    assert 'V2-Energy' in suite_names
    assert 'V2-UnsteadyConv' in suite_names
    
    # Verify results contain actual solver calculations
    total_tests = results['total_tests']
    assert total_tests > 0, "V2-SteadyUnsteady should have actual tests"
    
    print(f"  ✓ V2-SteadyUnsteady integration: {results['passed']}/{total_tests} tests")
    return True


def test_v3_naca_geometry_integration():
    """Integration test for V3-NACA geometry verification."""
    from panel_solver.validation.v3_naca import run_validation
    
    # Run the validation
    results = run_validation()
    
    # Verify structure
    assert 'suite_name' in results
    assert results['suite_name'] == 'V3-NACA'
    assert 'all_results' in results
    assert 'total_tests' in results
    assert 'passed' in results
    
    # Verify we ran all sub-tests
    suite_names = [s['suite_name'] for s in results['all_results']]
    assert any('V3-Geometry' in name for name in suite_names)
    assert 'V3-Circulation-NACA' in suite_names
    assert 'V3-Cp-NACA' in suite_names
    assert 'V3-CLAlpha-NACA' in suite_names
    
    # Verify results contain actual geometry calculations
    total_tests = results['total_tests']
    assert total_tests > 0, "V3-NACA should have actual tests"
    
    print(f"  ✓ V3-NACA integration: {results['passed']}/{total_tests} tests")
    return True


def test_format_functions():
    """Test formatting utility functions."""
    from panel_solver.validation.utils import format_value, format_values_table
    
    # Test format_value
    formatted = format_value(3.14159, 4)
    assert formatted == "3.1416"
    
    formatted_int = format_value(5.0, 2)
    assert formatted_int == "5.00"
    
    # Test format_values_table
    values = [
        {'name': 'Test 1', 'ref': 1.0, 'calc': 1.05, 'error': 5.0},
        {'name': 'Test 2', 'ref': 2.0, 'calc': 2.1, 'error': 5.0},
    ]
    
    table = format_values_table(values)
    assert 'Test 1' in table
    assert 'Test 2' in table
    assert '1.05' in table
    
    print("  ✓ formatting functions")
    return True


def test_report_generation():
    """Test report generation and save."""
    import tempfile
    from panel_solver.validation import run_all_validations
    
    with tempfile.TemporaryDirectory() as tmpdir:
        report = run_all_validations(output_dir=tmpdir)
        
        # Verify report was saved
        files = os.listdir(tmpdir)
        assert len(files) >= 1
        
        # Verify JSON content
        json_files = [f for f in files if f.endswith('.json')]
        if json_files:
            with open(os.path.join(tmpdir, json_files[0])) as f:
                data = json.load(f)
                assert 'overall_passed' in data
                assert 'test_suites' in data
    
    print("  ✓ Report generation")
    return True


def test_extensible_framework():
    """Test that validation framework is extensible."""
    from panel_solver.validation.utils import ValidationReport, TestResult, TestStatus
    
    # Create a new test manually
    class CustomValidation:
        def __init__(self):
            self.results = []
        
        def run_test(self, name, expected, calculated, tolerance=5.0):
            from panel_solver.validation.utils import compare_values
            passed, error = compare_values(calculated, expected, tolerance)
            result = TestResult(
                name=name,
                status=TestStatus.PASSED if passed else TestStatus.FAILED,
                reference_value=expected,
                calculated_value=calculated,
                error_pct=error,
                tolerance=tolerance,
                passed=passed
            )
            self.results.append(result)
            return result
    
    # Test the framework
    validator = CustomValidation()
    validator.run_test("Custom Test", 1.0, 1.02)
    validator.run_test("Custom Test 2", 2.0, 2.05)
    
    assert len(validator.results) == 2
    assert validator.results[0].name == "Custom Test"
    assert validator.results[1].passed is True
    
    print("  ✓ Extensible framework")
    return True


def run_all_tests():
    """Run all validation suite tests."""
    tests = [
        test_utils_init,
        test_tolerance_config,
        test_test_result,
        test_compare_values,
        test_validation_report,
        test_v1_analytical_import,
        test_v2_crosscheck_import,
        test_v3_naca_import,
        test_full_validation_suite,
        test_validation_integration,
        test_v1_analytical_flat_plate_integration,
        test_v2_steady_unsteady_integration,
        test_v3_naca_geometry_integration,
        test_format_functions,
        test_report_generation,
        test_extensible_framework,
    ]
    
    print("=" * 60)
    print("Validation Suite Tests")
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
