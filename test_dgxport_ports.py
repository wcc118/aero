#!/usr/bin/env python3
"""
Test suite for panel_solver.dgxport.ports module.

Tests:
    - PortRegistry class functionality
    - PortManager class functionality
    - PortRange class functionality
    - Port allocation and release
    - Port conflict detection
    - Registry persistence to file
"""

import sys
import os
import tempfile
import yaml
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_port_range_initialization():
    """Test PortRange class initialization."""
    from panel_solver.dgxport.ports import PortRange
    
    # Test basic initialization
    port_range = PortRange(name='test', start=9000, end=9099)
    
    assert port_range.name == 'test'
    assert port_range.start == 9000
    assert port_range.end == 9099
    assert port_range.size == 100
    assert port_range.available_count == 100
    assert len(port_range.used) == 0
    
    print("  ✓ PortRange initialization")


def test_port_range_allocation():
    """Test port allocation from range."""
    from panel_solver.dgxport.ports import PortRange
    
    port_range = PortRange(name='test', start=9000, end=9004)
    
    # Test auto-allocation
    port = port_range.allocate_port()
    assert port == 9000
    assert len(port_range.used) == 1
    
    # Allocate more ports
    port2 = port_range.allocate_port()
    assert port2 == 9001
    
    port3 = port_range.allocate_port()
    assert port3 == 9002
    
    assert port_range.available_count == 2
    
    # Test allocation of specific port
    port_range.release_port(9001)
    port4 = port_range.allocate_port(9001)
    assert port4 == 9001
    
    print("  ✓ PortRange allocation")


def test_port_range_release():
    """Test port release from range."""
    from panel_solver.dgxport.ports import PortRange
    
    port_range = PortRange(name='test', start=9000, end=9004)
    
    # Allocate some ports
    port_range.allocate_port(9000)
    port_range.allocate_port(9001)
    
    assert len(port_range.used) == 2
    
    # Release a port
    released = port_range.release_port(9000)
    assert released is True
    assert len(port_range.used) == 1
    
    # Try to release non-existent port - idempotent behavior
    released = port_range.release_port(9005)
    assert released is True
    
    print("  ✓ PortRange release")


def test_port_range_availability():
    """Test port availability checking."""
    from panel_solver.dgxport.ports import PortRange
    
    port_range = PortRange(name='test', start=9000, end=9004)
    
    # All ports should be available initially
    assert port_range.is_port_available(9000) is True
    assert port_range.is_port_available(9004) is True
    
    # Allocate a port
    port_range.allocate_port(9002)
    
    # Should not be available anymore
    assert port_range.is_port_available(9002) is False
    assert port_range.is_port_available(9000) is True
    
    # Check ports outside range
    assert port_range.is_port_in_range(8999) is False
    assert port_range.is_port_in_range(9005) is False
    assert port_range.is_port_in_range(9002) is True
    
    print("  ✓ PortRange availability")


def test_port_range_edge_cases():
    """Test PortRange edge cases."""
    from panel_solver.dgxport.ports import PortRange
    
    # Test empty range
    port_range = PortRange(name='empty', start=9000, end=9000)
    assert port_range.size == 1
    assert port_range.available_count == 1
    
    # Test allocation when range is full
    port_range.allocate_port(9000)
    assert port_range.available_count == 0
    assert port_range.allocate_port() is None
    
    # Test release from empty set - idempotent behavior
    port_range2 = PortRange(name='test', start=9000, end=9000)
    assert port_range2.release_port(9001) is True
    
    print("  ✓ PortRange edge cases")


def test_port_registry_initialization():
    """Test PortRegistry initialization."""
    from panel_solver.dgxport.ports import PortRegistry
    
    # Use in-memory registry (no file)
    registry = PortRegistry()
    
    # Should have port ranges loaded
    assert len(registry.port_ranges) > 0
    
    # Check default ranges exist
    assert 'dgxport_system' in registry.port_ranges
    assert 'aero_gui' in registry.port_ranges
    assert 'validation_server' in registry.port_ranges
    assert 'documentation_server' in registry.port_ranges
    
    print("  ✓ PortRegistry initialization")


def test_port_registry_allocation():
    """Test PortRegistry port allocation."""
    from panel_solver.dgxport.ports import PortRegistry
    
    registry = PortRegistry()
    
    # Allocate a port
    port = registry.allocate_port('aero_gui')
    assert port is not None
    assert 9100 <= port <= 9199
    
    # Port should not be available
    assert registry.is_port_available(port) is False
    
    # Check allocation info
    info = registry.get_port_info(port)
    assert info is not None
    assert 'service' in info
    assert 'component' in info
    
    print("  ✓ PortRegistry allocation")


def test_port_registry_release():
    """Test PortRegistry port release."""
    from panel_solver.dgxport.ports import PortRegistry
    
    registry = PortRegistry()
    
    # Allocate and release a port
    port = registry.allocate_port('aero_gui')
    assert port is not None
    
    released = registry.release_port(port)
    assert released is True
    
    # Port should be available again
    assert registry.is_port_available(port) is True
    
    # Release non-existent port - idempotent behavior
    assert registry.release_port(9999) is True
    
    print("  ✓ PortRegistry release")


def test_port_registry_persistence():
    """Test PortRegistry persistence to file."""
    from panel_solver.dgxport.ports import PortRegistry
    
    # Create temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        registry_file = f.name
    
    try:
        registry = PortRegistry(registry_file=Path(registry_file))
        
        # Allocate some ports
        port1 = registry.allocate_port('aero_gui')
        port2 = registry.allocate_port('validation_server')
        port3 = registry.allocate_port('documentation_server')
        
        # Save to file
        saved = registry.save()
        assert saved is True
        
        # Verify file exists
        assert Path(registry_file).exists()
        
        # Load from file
        new_registry = PortRegistry(registry_file=Path(registry_file))
        
        # Check ports are still allocated
        assert port1 not in new_registry.get_available_ports('aero_gui')
        assert port2 not in new_registry.get_available_ports('validation_server')
        assert port3 not in new_registry.get_available_ports('documentation_server')
        
        print("  ✓ PortRegistry persistence")
        
    finally:
        # Cleanup
        if Path(registry_file).exists():
            Path(registry_file).unlink()


def test_port_registry_conflict_detection():
    """Test PortRegistry conflict detection."""
    from panel_solver.dgxport.ports import PortRegistry
    
    registry = PortRegistry()
    
    # Allocate a port
    port = registry.allocate_port('aero_gui')
    assert port is not None
    
    # Should detect conflict
    assert registry.check_port_conflict(port) is True
    
    # Release and check again
    registry.release_port(port)
    assert registry.check_port_conflict(port) is False
    
    # Check non-existent port
    assert registry.check_port_conflict(9999) is False
    
    print("  ✓ PortRegistry conflict detection")


def test_port_manager_initialization():
    """Test PortManager initialization."""
    from panel_solver.dgxport.ports import PortManager
    
    manager = PortManager()
    
    # Should have registry and settings
    assert manager.registry is not None
    assert 'auto_assign' in manager.allocation_settings
    assert 'check_conflicts' in manager.allocation_settings
    assert 'conflict_retry' in manager.allocation_settings
    
    print("  ✓ PortManager initialization")


def test_port_manager_allocation_with_retry():
    """Test PortManager allocation with retry policy."""
    from panel_solver.dgxport.ports import PortManager
    
    manager = PortManager()
    
    # Test basic allocation
    port = manager.allocate_port('aero_gui')
    assert port is not None
    
    # Release for next test
    manager.release_port(port)
    
    print("  ✓ PortManager allocation")


def test_port_manager_availability_check():
    """Test PortManager availability checking."""
    from panel_solver.dgxport.ports import PortManager
    
    manager = PortManager()
    
    # Allocate a port
    port = manager.allocate_port('aero_gui')
    assert port is not None
    
    # Should not be available
    assert manager.is_port_available(port) is False
    
    # Release
    manager.release_port(port)
    
    # Should be available now
    assert manager.is_port_available(port) is True
    
    print("  ✓ PortManager availability check")


def test_registry_file_persistence():
    """Test full registry file persistence flow."""
    from panel_solver.dgxport.ports import PortRegistry, PortManager
    
    # Create temporary registry file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        registry_file = f.name
    
    try:
        # Create and populate registry
        registry = PortRegistry(registry_file=Path(registry_file))
        
        # Allocate multiple ports from different ranges
        ports = {}
        for component in ['aero_gui', 'validation_server', 'documentation_server']:
            port = registry.allocate_port(component)
            if port:
                ports[component] = port
        
        # Save registry
        assert registry.save() is True
        
        # Verify file contents
        with open(registry_file, 'r') as f:
            data = yaml.safe_load(f)
        
        assert 'allocated_ports' in data
        assert 'port_ranges' in data
        
        # Create new registry from file
        new_registry = PortRegistry(registry_file=Path(registry_file))
        
        # Verify allocations persisted
        for component, port in ports.items():
            info = new_registry.get_port_info(port)
            assert info is not None, f"Port {port} not found after reload"
            assert info['component'] == component
        
        print("  ✓ Registry file persistence flow")
        
    finally:
        # Cleanup
        if Path(registry_file).exists():
            Path(registry_file).unlink()


def test_port_range_methods():
    """Test PortRange utility methods."""
    from panel_solver.dgxport.ports import PortRange
    
    port_range = PortRange(name='test', start=9000, end=9009)
    
    # Test get_used_ports
    port_range.allocate_port(9002)
    port_range.allocate_port(9005)
    
    used = port_range.get_used_ports()
    assert 9002 in used
    assert 9005 in used
    assert len(used) == 2
    
    # Test get_available_ports
    available = port_range.get_available_ports()
    assert 9000 in available
    assert 9002 not in available
    assert len(available) == 8
    
    print("  ✓ PortRange methods")


def run_all_tests():
    """Run all port registry tests."""
    tests = [
        test_port_range_initialization,
        test_port_range_allocation,
        test_port_range_release,
        test_port_range_availability,
        test_port_range_edge_cases,
        test_port_registry_initialization,
        test_port_registry_allocation,
        test_port_registry_release,
        test_port_registry_persistence,
        test_port_registry_conflict_detection,
        test_port_manager_initialization,
        test_port_manager_allocation_with_retry,
        test_port_manager_availability_check,
        test_registry_file_persistence,
        test_port_range_methods,
    ]
    
    print("=" * 60)
    print("DGXport Port Registry Module Tests")
    print("=" * 60)
    
    results = []
    for test in tests:
        try:
            test()
            results.append(True)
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
