"""
DGXport - Universal Port Management System.

This module provides comprehensive port management capabilities for the Aero project,
including port allocation, conflict detection, and registry persistence.

Main components:
    - PortRegistry: Manages port allocation and registry state
    - PortManager: Handles port lifecycle and allocation policies
    - PortRange: Represents a range of ports with allocation tracking

Port ranges:
    - 9000-9099: DGXport system ports
    - 9100-9199: Aero GUI service
    - 9200-9299: Validation server
    - 9300-9399: Documentation server

Example usage:
    >>> from panel_solver.dgxport import PortRegistry, PortManager
    >>> 
    >>> # Create a registry
    >>> registry = PortRegistry()
    >>> 
    >>> # Allocate a port
    >>> port = registry.allocate_port('aero_gui')
    >>> print(f"Allocated: {port}")
    >>> 
    >>> # Release when done
    >>> registry.release_port(port)
    >>> 
    >>> # Save state
    >>> registry.save()

Version: 0.1.0
"""

from .ports import PortRegistry, PortManager, PortRange

__all__ = [
    'PortRegistry',
    'PortManager',
    'PortRange',
]

__version__ = "0.1.0"
