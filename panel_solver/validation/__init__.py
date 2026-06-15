"""
Validation Suite Module for Panel Solver.

This module provides comprehensive validation tests for the panel solver,
including analytical validation, cross-checks between steady/unsteady solvers,
and NACA airfoil verification.

Available validation modules:
    - v1_analytical: Analytical solution validation (flat plate, uniform flow)
    - v2_crosscheck: Steady/unsteady solver cross-check
    - v3_naca: NACA airfoil verification
    - utils: Common utilities for validation

Usage:
    >>> from panel_solver.validation import v1_analytical, v2_crosscheck, v3_naca
    >>> from panel_solver.validation.utils import ValidationReport, TestResult
    >>>
    >>> # Run validation suite
    >>> report = v1_analytical.run_validation()
"""

from .v1_analytical import run_validation as run_v1_validation
from .v2_crosscheck import run_validation as run_v2_validation
from .v3_naca import run_validation as run_v3_validation
from .utils import ValidationReport, TestResult, ToleranceConfig

__all__ = [
    'run_v1_validation',
    'run_v2_validation', 
    'run_v3_validation',
    'ValidationReport',
    'TestResult',
    'ToleranceConfig',
]


def run_all_validations(output_dir: str = None) -> ValidationReport:
    """
    Run all validation suites and collect results.
    
    Args:
        output_dir: Directory to save JSON reports (optional)
        
    Returns:
        ValidationReport containing all results
    """
    from datetime import datetime
    
    report = ValidationReport()
    report.name = "Full Validation Suite"
    report.timestamp = datetime.now().isoformat()
    
    # Run V1: Analytical validation
    v1_report = run_v1_validation()
    report.add_test_suite(v1_report)
    
    # Run V2: Cross-check validation
    v2_report = run_v2_validation()
    report.add_test_suite(v2_report)
    
    # Run V3: NACA validation
    v3_report = run_v3_validation()
    report.add_test_suite(v3_report)
    
    # Save to file if output_dir specified
    if output_dir is not None:
        report.save(output_dir)
    
    return report
