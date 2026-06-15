"""
Validation utilities for panel solver validation suite.

This module provides common utilities for validation testing:
    - ToleranceConfig: Configuration for test tolerances
    - TestResult: Individual test result container
    - ValidationReport: Collection of test results with report generation
"""

import json
import os
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum
from panel_solver.panels import Panel, PanelDistribution


class TestStatus(Enum):
    """Test status enumeration."""
    PASSED = "pass"
    FAILED = "fail"
    WARNING = "warning"


class TestResult:
    """
    Represents the result of a single validation test.
    
    Attributes:
        name: Test name
        status: Test status (pass/fail/warning)
        description: Test description
        reference_value: Reference (expected) value
        calculated_value: Calculated value from solver
        error_pct: Percentage error
        tolerance: Tolerance used for comparison
        passed: Whether test passed
        timestamp: When test was run
        details: Additional test-specific details
    """
    
    def __init__(
        self,
        name: str,
        status: TestStatus,
        description: str = "",
        reference_value: float = None,
        calculated_value: float = None,
        error_pct: float = None,
        tolerance: float = None,
        passed: bool = None,
        details: Dict = None
    ):
        """
        Initialize a TestResult.
        
        Args:
            name: Test name
            status: Test status
            description: Test description
            reference_value: Reference value
            calculated_value: Calculated value
            error_pct: Percentage error
            tolerance: Tolerance for pass/fail
            passed: Whether test passed
            details: Additional details dictionary
        """
        self.name = name
        self.status = status
        self.description = description
        self.reference_value = reference_value
        self.calculated_value = calculated_value
        self.error_pct = error_pct
        self.tolerance = tolerance
        self.passed = passed if passed is not None else (status == TestStatus.PASSED)
        self.timestamp = datetime.now().isoformat()
        self.details = details or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "name": self.name,
            "status": self.status.value,
            "description": self.description,
            "reference_value": self.reference_value,
            "calculated_value": self.calculated_value,
            "error_pct": self.error_pct,
            "tolerance": self.tolerance,
            "passed": self.passed,
            "timestamp": self.timestamp,
            "details": self.details,
        }
    
    def __repr__(self):
        return f"TestResult({self.name}: {self.status.value})"


class ToleranceConfig:
    """
    Configuration for validation test tolerances.
    
    Tolerances are specified as percentages for most validations,
    with absolute tolerances where appropriate.
    
    Attributes:
        cl_tolerance: CL tolerance in percentage (default: 5%)
        cd_tolerance: CD tolerance in percentage (default: 10%)
        cm_tolerance: CM tolerance in percentage (default: 5%)
        convergence_tolerance: Convergence tolerance (default: 1%)
        energy_tolerance: Energy conservation tolerance (default: 5%)
        Cp_tolerance: Pressure coefficient tolerance (default: 3%)
        geometry_tolerance: Geometry tolerances
    """
    
    def __init__(
        self,
        cl_tolerance: float = 5.0,  # 5% error allowed for CL
        cd_tolerance: float = 10.0,  # 10% error allowed for CD
        cm_tolerance: float = 5.0,  # 5% error allowed for CM
        convergence_tolerance: float = 1.0,  # 1% change allowed
        energy_tolerance: float = 5.0,  # 5% energy error allowed
        Cp_tolerance: float = 3.0,  # 3% Cp error allowed
    ):
        """
        Initialize tolerance configuration.
        
        Args:
            cl_tolerance: CL tolerance percentage
            cd_tolerance: CD tolerance percentage
            cm_tolerance: CM tolerance percentage
            convergence_tolerance: Convergence tolerance
            energy_tolerance: Energy conservation tolerance
            Cp_tolerance: Pressure coefficient tolerance
        """
        self.cl_tolerance = cl_tolerance
        self.cd_tolerance = cd_tolerance
        self.cm_tolerance = cm_tolerance
        self.convergence_tolerance = convergence_tolerance
        self.energy_tolerance = energy_tolerance
        self.Cp_tolerance = Cp_tolerance


class ValidationReport:
    """
    Container for validation results and report generation.
    
    Attributes:
        name: Report name
        timestamp: Report generation timestamp
        test_suites: List of test suite results
        overall_passed: Whether all tests passed
    """
    
    def __init__(self, name: str = "Validation Report"):
        """
        Initialize validation report.
        
        Args:
            name: Report name
        """
        self.name = name
        self.timestamp = datetime.now().isoformat()
        self.test_suites: List[Dict] = []
        self.overall_passed = True
    
    def add_test_suite(self, suite_results: Dict[str, Any]):
        """
        Add test suite results to report.
        
        Args:
            suite_results: Dictionary with suite name and results
        """
        self.test_suites.append(suite_results)
        
        # Update overall pass status
        for result in suite_results.get('results', []):
            if not result.get('passed', True):
                self.overall_passed = False
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary of all validation results.
        
        Returns:
            Dictionary with summary statistics
        """
        total_tests = 0
        passed_tests = 0
        failed_tests = 0
        warning_tests = 0
        
        for suite in self.test_suites:
            # Try both 'results' and 'all_results' keys
            results = suite.get('results', suite.get('all_results', []))
            
            for result in results:
                # Each entry in results/all_results can be a nested dict with its own 'results' key
                if isinstance(result, dict) and 'results' in result:
                    for sub_result in result['results']:
                        total_tests += 1
                        status = sub_result.get('status', '').lower()
                        if status == 'pass':
                            passed_tests += 1
                        elif status == 'fail':
                            failed_tests += 1
                        elif status == 'warning':
                            warning_tests += 1
                elif isinstance(result, dict):
                    total_tests += 1
                    status = result.get('status', '').lower()
                    if status == 'pass':
                        passed_tests += 1
                    elif status == 'fail':
                        failed_tests += 1
                    elif status == 'warning':
                        warning_tests += 1
        
        return {
            'report_name': self.name,
            'timestamp': self.timestamp,
            'overall_passed': self.overall_passed,
            'total_tests': total_tests,
            'passed': passed_tests,
            'failed': failed_tests,
            'warnings': warning_tests,
            'pass_rate': passed_tests / total_tests * 100 if total_tests > 0 else 0,
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'name': self.name,
            'timestamp': self.timestamp,
            'overall_passed': self.overall_passed,
            'test_suites': self.test_suites,
            'summary': self.get_summary(),
        }
    
    def save(self, output_dir: str, filename: str = None):
        """
        Save report to JSON file.
        
        Args:
            output_dir: Directory to save file
            filename: Output filename (optional, auto-generated if None)
        """
        os.makedirs(output_dir, exist_ok=True)
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"validation_report_{timestamp}.json"
        
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        
        return filepath


def compare_values(
    calculated: float,
    reference: float,
    tolerance_pct: float,
    absolute: bool = False
) -> Tuple[bool, float]:
    """
    Compare calculated value against reference with tolerance.
    
    Args:
        calculated: Calculated value
        reference: Reference value
        tolerance_pct: Tolerance percentage (or absolute if absolute=True)
        absolute: If True, use absolute tolerance; else percentage
        
    Returns:
        Tuple of (passed, error_pct)
    """
    if reference == 0.0:
        # Handle zero reference
        error = abs(calculated)
        if error <= tolerance_pct:
            return True, error
        return False, error
    
    if absolute:
        # Use absolute tolerance with epsilon for floating-point precision
        error = abs(calculated - reference)
        passed = error <= tolerance_pct + 1e-9
        return passed, error
    else:
        # Use percentage tolerance with epsilon for floating-point precision
        error_pct = abs((calculated - reference) / reference) * 100
        passed = error_pct <= tolerance_pct + 1e-9
        return passed, error_pct


def calculate_percent_error(calculated: float, reference: float) -> float:
    """
    Calculate percentage error between calculated and reference values.
    
    Args:
        calculated: Calculated value
        reference: Reference value
        
    Returns:
        Percentage error (always positive)
    """
    if reference == 0.0:
        if calculated == 0.0:
            return 0.0
        return float('inf')
    
    return abs((calculated - reference) / reference) * 100


def format_value(value: float, precision: int = 4) -> str:
    """
    Format a numeric value for display.
    
    Args:
        value: Numeric value
        precision: Number of decimal places
        
    Returns:
        Formatted string
    """
    if np.isnan(value) or np.isinf(value):
        return str(value)
    return f"{value:.{precision}f}"


def format_values_table(values: List[Dict]) -> str:
    """
    Format a table of values for display.
    
    Args:
        values: List of dictionaries with 'name', 'ref', 'calc', 'error' keys
        
    Returns:
        Formatted table string
    """
    if not values:
        return "No values to display"
    
    # Determine column widths
    name_width = max(len(v.get('name', '')) for v in values)
    name_width = max(name_width, len('Name'))
    
    # Build table header
    header = f"{'Name':<{name_width}} | {'Reference':>12} | {'Calculated':>12} | {'Error (%)':>10}"
    separator = "-" * (name_width + 50)
    
    lines = [header, separator]
    
    for v in values:
        name = v.get('name', '')
        ref = format_value(v.get('ref', 0))
        calc = format_value(v.get('calc', 0))
        error = format_value(v.get('error', 0))
        lines.append(f"{name:<{name_width}} | {ref:>12} | {calc:>12} | {error:>10}%")
    
    return "\n".join(lines)
