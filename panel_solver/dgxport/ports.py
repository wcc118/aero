"""
DGXport Port Registry Module.

This module provides a port registry system for managing ports across the Aero project.
It supports port allocation, release, conflict detection, and file-based persistence.

Core classes:
    - PortRegistry: Manages port allocation and registry state
    - PortManager: Handles port lifecycle and allocation policies

Port ranges:
    - 9000-9099: DGXport system ports
    - 9100-9199: Aero GUI service
    - 9200-9299: Validation server
    - 9300-9399: Documentation server

Example:
    >>> from panel_solver.dgxport.ports import PortRegistry, PortManager
    >>> 
    >>> # Create a port registry
    >>> registry = PortRegistry()
    >>> 
    >>> # Allocate a port from a specific range
    >>> port = registry.allocate_port('aero_gui')
    >>> print(f"Allocated port: {port}")
    >>> 
    >>> # Release a port when done
    >>> registry.release_port(port)
    >>> 
    >>> # Check if a port is available
    >>> if registry.is_port_available(9100):
    ...     print("Port 9100 is available")
    >>> 
    >>> # Save registry state to file
    >>> registry.save()

Command line usage:
    python3 -m panel_solver.dgxport.ports --reset
    python3 -m panel_solver.dgxport.ports --release-port 9101
    python3 -m panel_solver.dgxport.ports --show-allocated
    python3 -m panel_solver.dgxport.ports --show-available
"""

import logging
import os
import threading
from pathlib import Path
from typing import Optional, Dict, Any, Set
from dataclasses import dataclass, field

import yaml


# Configure logger for this module
logger = logging.getLogger(__name__)


# Default registry file path - use module-relative path for portability
MODULE_DIR = Path(__file__).parent
DEFAULT_REGISTRY_FILE = Path(os.environ.get("AERO_REGISTRY_FILE", MODULE_DIR / "ports.yaml"))
DEFAULT_CONFIG_FILE = MODULE_DIR / "config" / "ports.yaml"


@dataclass
class PortRange:
    """Represents a range of ports with start, end, and used ports."""
    name: str
    start: int
    end: int
    used: Set[int] = field(default_factory=set)
    
    def __post_init__(self):
        """Ensure used is a set and ports are within range."""
        if isinstance(self.used, list):
            self.used = set(self.used)
        self.used = set(p for p in self.used if self.start <= p <= self.end)
    
    @property
    def size(self) -> int:
        """Return the total number of ports in this range."""
        return self.end - self.start + 1
    
    @property
    def available_count(self) -> int:
        """Return the number of available ports."""
        return self.size - len(self.used)
    
    def is_port_in_range(self, port: int) -> bool:
        """Check if a port is within this range."""
        return self.start <= port <= self.end
    
    def is_port_available(self, port: int) -> bool:
        """Check if a port is available in this range."""
        return self.is_port_in_range(port) and port not in self.used
    
    def allocate_port(self, port: Optional[int] = None) -> Optional[int]:
        """
        Allocate a port from this range.
        
        Args:
            port: Specific port to allocate, or None to auto-assign from available ports.
            
        Returns:
            The allocated port number, or None if no port is available.
        """
        if port is not None:
            # Try to allocate specific port
            if self.is_port_available(port):
                self.used.add(port)
                return port
            return None
        
        # Auto-assign: find the first available port
        for p in range(self.start, self.end + 1):
            if p not in self.used:
                self.used.add(p)
                return p
        
        return None
    
    def release_port(self, port: int) -> bool:
        """
        Release a port back to the available pool.
        This method is idempotent - calling it multiple times on the same port is safe.
        
        Args:
            port: The port to release.
            
        Returns:
            True if the port was released (or was not in use), False otherwise.
        """
        if port in self.used:
            self.used.remove(port)
            return True
        # Port not in used - idempotent behavior
        return True
    
    def get_used_ports(self) -> Set[int]:
        """Return a copy of used ports."""
        return self.used.copy()
    
    def get_available_ports(self) -> Set[int]:
        """Return a set of available ports."""
        all_ports = set(range(self.start, self.end + 1))
        return all_ports - self.used


@dataclass
class RegistryEntry:
    """Represents a registry entry for a port assignment."""
    port: int
    service: str
    component: str
    timestamp: str = ""
    note: str = ""


class PortRegistry:
    """
    Manages port allocation and registry state for the Aero project.
    
    The PortRegistry provides methods for:
    - Allocating ports from configured ranges
    - Releasing ports back to the pool
    - Checking port availability
    - Persisting registry state to file
    
    Thread-safe operations are supported via internal locking.
    
    Attributes:
        config: Configuration dictionary for port ranges
        port_ranges: Dict mapping category names to PortRange objects
        registry_file: Path to the registry state file
        allocated_ports: Dict mapping port numbers to service names
    """
    
    def __init__(self, config_file: Optional[Path] = None, registry_file: Optional[Path] = None):
        """
        Initialize the port registry.
        
        Args:
            config_file: Path to the configuration YAML file. Defaults to config/ports.yaml
            registry_file: Path to the registry state file. Defaults to DEFAULT_REGISTRY_FILE
        """
        self.config_file = Path(config_file) if config_file else DEFAULT_CONFIG_FILE
        self.registry_file = Path(registry_file) if registry_file else DEFAULT_REGISTRY_FILE
        
        self._lock = threading.RLock()
        self.config: Dict[str, Any] = {}
        self.port_ranges: Dict[str, PortRange] = {}
        self.allocated_ports: Dict[int, Dict[str, Any]] = {}
        
        # Load configuration first (source of truth for ranges)
        self._load_config()
        
        # Initialize port ranges from config
        self._initialize_port_ranges()
        
        # Load existing registry state if file exists (merge with config ranges)
        if self.registry_file.exists():
            self._load_registry()
    
    def _load_config(self) -> None:
        """Load port configuration from YAML file."""
        try:
            with open(self.config_file, 'r') as f:
                self.config = yaml.safe_load(f) or {}
            logger.debug(f"Loaded configuration from {self.config_file}")
        except Exception as e:
            logger.warning(f"Failed to load config from {self.config_file}: {e}")
            self.config = {}
    
    def _initialize_port_ranges(self) -> None:
        """Initialize port ranges from configuration."""
        ranges_config = self.config.get('port_ranges', {})
        
        for name, range_config in ranges_config.items():
            start = range_config.get('start', 0)
            end = range_config.get('end', 0)
            
            # Validate range
            if not (0 < start <= 65535 and 0 < end <= 65535):
                logger.warning(f"Invalid port range for {name}: {start}-{end}")
                continue
            
            if start > end:
                logger.warning(f"Start port greater than end port for {name}: {start}-{end}")
                continue
            
            self.port_ranges[name] = PortRange(
                name=name,
                start=start,
                end=end
            )
        
        logger.debug(f"Initialized {len(self.port_ranges)} port ranges")
    
    def save(self) -> bool:
        """
        Save the current registry state to file.
        
        Saves both allocated ports and the current state of port ranges.
        The port_ranges in the file are for persistence, but the source of truth
        for available ranges is always the config file.
        
        Returns:
            True if save was successful, False otherwise.
        """
        try:
            # Ensure parent directory exists
            self.registry_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Prepare registry data
            registry_data = {
                'registry_file': str(self.registry_file),
                'allocated_ports': {
                    str(port): data for port, data in self.allocated_ports.items()
                },
                'port_ranges': {
                    name: {
                        'name': pr.name,
                        'start': pr.start,
                        'end': pr.end,
                        'used': list(pr.used)
                    }
                    for name, pr in self.port_ranges.items()
                }
            }
            
            # Write to file
            with open(self.registry_file, 'w') as f:
                yaml.dump(registry_data, f, default_flow_style=False, allow_unicode=True)
            
            logger.info(f"Registry saved to {self.registry_file}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save registry: {e}")
            return False
    
    def _load_registry(self) -> bool:
        """
        Load registry state from file and merge with config ranges.
        
        This method loads persisted port allocations and merges them with
        the port ranges defined in config. It does NOT replace config ranges.
        It only updates the 'used' ports in existing config ranges.
        
        Returns:
            True if load was successful, False otherwise.
        """
        if not self.registry_file.exists():
            logger.debug(f"Registry file not found: {self.registry_file} (first run)")
            return False
        
        try:
            with open(self.registry_file, 'r') as f:
                data = yaml.safe_load(f) or {}
            
            # Load allocated ports
            allocated = data.get('allocated_ports', {})
            self.allocated_ports = {
                int(port): info for port, info in allocated.items()
            }
            
            # Merge persisted 'used' ports with config-defined ranges
            # This ensures we don't lose config ranges but preserve allocations
            file_ranges = data.get('port_ranges', {})
            
            for name, range_data in file_ranges.items():
                # Only merge if this range exists in config
                if name in self.port_ranges:
                    used = set(range_data.get('used', []))
                    # Keep only ports that are in the config range
                    valid_used = set(p for p in used if self.port_ranges[name].is_port_in_range(p))
                    # Update existing range with valid used ports
                    self.port_ranges[name].used = valid_used
            
            logger.debug(f"Registry merged from {self.registry_file}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load registry: {e}")
            return False

    def load(self) -> bool:
        """
        Load registry state from file.
        
        This is an alias for _load_registry() for backward compatibility.
        
        Returns:
            True if load was successful, False otherwise.
        """
        return self._load_registry()
    
    def allocate_port(self, component: str, port: Optional[int] = None) -> Optional[int]:
        """
        Allocate a port for a component.
        
        Args:
            component: The component name (e.g., 'aero_gui', 'validation_server')
            port: Specific port to allocate, or None to auto-assign.
            
        Returns:
            The allocated port number, or None if allocation failed.
        """
        with self._lock:
            # Find the port range for this component
            if component not in self.port_ranges:
                # Try to find by partial match
                matched = None
                for name in self.port_ranges:
                    if component in name:
                        matched = name
                        break
                
                if matched is None:
                    # Could not find range even with partial match
                    return None
                
                component = matched
            
            port_range = self.port_ranges[component]
            
            # Try to allocate the port
            allocated_port = port_range.allocate_port(port)
            
            if allocated_port is None:
                logger.warning(f"No available ports in range {component}")
                return None
            
            # Record the allocation
            import datetime
            self.allocated_ports[allocated_port] = {
                'service': component,
                'component': component,
                'timestamp': datetime.datetime.now().isoformat()
            }
            
            logger.info(f"Allocated port {allocated_port} to {component}")
            return allocated_port
    
    def release_port(self, port: int) -> bool:
        """
        Release a port back to the available pool.
        This method is idempotent - calling it multiple times on the same port is safe.
        
        Args:
            port: The port to release.
            
        Returns:
            True if the port was released (or was not allocated), False otherwise.
        """
        with self._lock:
            # Check if port is in allocated_ports before trying to release
            if port not in self.allocated_ports:
                # Port is not allocated, return True (idempotent)
                return True
            
            # Release from port range
            service = self.allocated_ports[port]['service']
            
            released = False
            if service in self.port_ranges:
                released = self.port_ranges[service].release_port(port)
            else:
                # Try to find by partial match
                for name, pr in self.port_ranges.items():
                    if service in name:
                        released = pr.release_port(port)
                        break
            
            # Remove from allocated ports
            del self.allocated_ports[port]
            
            if released:
                logger.info(f"Released port {port}")
            else:
                logger.debug(f"Port {port} released (was already released)")
            
            return True
    
    def is_port_available(self, port: int) -> bool:
        """
        Check if a port is available.
        
        Args:
            port: The port number to check.
            
        Returns:
            True if the port is available, False otherwise.
        """
        with self._lock:
            # Check if port is already allocated
            if port in self.allocated_ports:
                return False
            
            # Check if port is in any range
            for name, port_range in self.port_ranges.items():
                if port_range.is_port_available(port):
                    return True
            
            return False
    
    def get_port_range(self, component: str) -> Optional[PortRange]:
        """
        Get the port range for a component.
        
        Args:
            component: The component name.
            
        Returns:
            The PortRange object, or None if not found.
        """
        with self._lock:
            if component in self.port_ranges:
                return self.port_ranges[component]
            
            # Try partial match
            for name, port_range in self.port_ranges.items():
                if component in name:
                    # Debug log only if not found by exact match
                    return port_range
            
            return None
    
    def get_allocated_ports(self) -> Dict[int, Dict[str, Any]]:
        """
        Get all allocated ports.
        
        Returns:
            Dict mapping port numbers to allocation info.
        """
        with self._lock:
            return self.allocated_ports.copy()
    
    def get_available_ports(self, component: Optional[str] = None) -> Set[int]:
        """
        Get available ports, optionally filtered by component.
        
        Args:
            component: Optional component name to filter by.
            
        Returns:
            Set of available port numbers.
        """
        with self._lock:
            if component:
                port_range = self.get_port_range(component)
                if port_range:
                    return port_range.get_available_ports()
                return set()
            
            # Return all available ports across all ranges
            available = set()
            for port_range in self.port_ranges.values():
                available.update(port_range.get_available_ports())
            
            return available
    
    def get_port_info(self, port: int) -> Optional[Dict[str, Any]]:
        """
        Get information about an allocated port.
        
        Args:
            port: The port number.
            
        Returns:
            Dict with port info, or None if not allocated.
        """
        with self._lock:
            return self.allocated_ports.get(port)
    
    def check_port_conflict(self, port: int) -> bool:
        """
        Check if a port is already in use.
        
        Args:
            port: The port number to check.
            
        Returns:
            True if there's a conflict, False otherwise.
        """
        with self._lock:
            # Check registry
            if port in self.allocated_ports:
                return True
            
            # Check if port is in any range (port exists but not allocated)
            for port_range in self.port_ranges.values():
                if port_range.is_port_in_range(port):
                    return False  # Port exists in range but not allocated
            
            # Port is not in any range, so no conflict in our system
            return False
    
    def get_config(self) -> Dict[str, Any]:
        """
        Get the current configuration.
        
        Returns:
            Configuration dictionary.
        """
        with self._lock:
            return self.config.copy()


class PortManager:
    """
    Handles port lifecycle and allocation policies.
    
    This class wraps PortRegistry with additional functionality:
    - Automatic retry on port conflicts
    - Port verification (checking if port is in use)
    - Policy-based allocation
    
    Attributes:
        registry: The underlying PortRegistry instance
        allocation_settings: Configuration for allocation behavior
    """
    
    def __init__(self, registry_file: Optional[Path] = None, config_file: Optional[Path] = None):
        """
        Initialize the port manager.
        
        Args:
            registry_file: Path to the registry state file
            config_file: Path to the configuration file
        """
        self.registry = PortRegistry(registry_file=registry_file, config_file=config_file)
        
        # Load allocation settings
        self.allocation_settings = self.registry.config.get('allocation', {})
        
        # Set defaults
        self.allocation_settings.setdefault('auto_assign', True)
        self.allocation_settings.setdefault('check_conflicts', True)
        self.allocation_settings.setdefault('conflict_retry', True)
        self.allocation_settings.setdefault('max_retry_attempts', 5)
        self.allocation_settings.setdefault('log_conflicts', True)
    
    def allocate_port(
        self,
        component: str,
        port: Optional[int] = None,
        auto_assign: Optional[bool] = None,
        conflict_retry: Optional[bool] = None,
        max_retry_attempts: Optional[int] = None
    ) -> Optional[int]:
        """
        Allocate a port with policy-based retry.
        
        Args:
            component: The component name
            port: Specific port to allocate, or None to auto-assign
            auto_assign: Override auto_assign setting
            conflict_retry: Override conflict_retry setting
            max_retry_attempts: Override max_retry_attempts setting
            
        Returns:
            The allocated port, or None if allocation failed.
        """
        # Use settings or overrides
        auto_assign = auto_assign if auto_assign is not None else self.allocation_settings['auto_assign']
        conflict_retry = conflict_retry if conflict_retry is not None else self.allocation_settings['conflict_retry']
        max_retry = max_retry_attempts if max_retry_attempts is not None else self.allocation_settings['max_retry_attempts']
        
        # If no specific port requested, let auto-assign work
        if port is None:
            if auto_assign:
                return self.registry.allocate_port(component)
            return None
        
        # Try to allocate the specific port
        allocated = self.registry.allocate_port(component, port)
        
        if allocated is not None:
            return allocated
        
        # Port not available - handle retry if configured
        if not conflict_retry:
            if self.allocation_settings['log_conflicts']:
                logger.warning(f"Port {port} not available for {component}")
            return None
        
        # Retry: try to find any available port in the range
        port_range = self.registry.get_port_range(component)
        if port_range is None:
            if self.allocation_settings['log_conflicts']:
                logger.error(f"No port range found for {component}")
            return None
        
        # Try to allocate any available port
        return self.registry.allocate_port(component)
    
    def release_port(self, port: int) -> bool:
        """
        Release a port.
        
        Args:
            port: The port to release.
            
        Returns:
            True if successful, False otherwise.
        """
        return self.registry.release_port(port)
    
    def is_port_available(self, port: int) -> bool:
        """
        Check if a port is available.
        
        Args:
            port: The port number to check.
            
        Returns:
            True if available, False otherwise.
        """
        return self.registry.is_port_available(port)
    
    def get_port_info(self, port: int) -> Optional[Dict[str, Any]]:
        """
        Get information about an allocated port.
        
        Args:
            port: The port number.
            
        Returns:
            Dict with port info, or None if not allocated.
        """
        return self.registry.get_port_info(port)
    
    def save_registry(self) -> bool:
        """
        Save the registry state to file.
        
        Returns:
            True if successful, False otherwise.
        """
        return self.registry.save()
    
    def load_registry(self) -> bool:
        """
        Load the registry state from file.
        
        Returns:
            True if successful, False otherwise.
        """
        return self.registry.load()


# ==============================================================================
# Command line interface
# ==============================================================================

def main():
    """
    Command line interface for the port registry.
    
    Usage:
        python3 -m panel_solver.dgxport.ports --reset
        python3 -m panel_solver.dgxport.ports --release-port 9101
        python3 -m panel_solver.dgxport.ports --show-allocated
        python3 -m panel_solver.dgxport.ports --show-available
    """
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(
        description="Port registry management tool for Aero project"
    )
    
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset the registry by clearing all allocated ports"
    )
    
    parser.add_argument(
        "--release-port",
        type=int,
        metavar="PORT",
        help="Release a specific port"
    )
    
    parser.add_argument(
        "--show-allocated",
        action="store_true",
        help="Show all allocated ports"
    )
    
    parser.add_argument(
        "--show-available",
        action="store_true",
        help="Show all available ports"
    )
    
    parser.add_argument(
        "--registry-file",
        type=str,
        default=str(DEFAULT_REGISTRY_FILE),
        help=f"Path to registry file (default: {DEFAULT_REGISTRY_FILE})"
    )
    
    parser.add_argument(
        "--config-file",
        type=str,
        default=str(DEFAULT_CONFIG_FILE),
        help=f"Path to config file (default: {DEFAULT_CONFIG_FILE})"
    )
    
    args = parser.parse_args()
    
    # Create port manager
    registry = PortRegistry(
        config_file=Path(args.config_file),
        registry_file=Path(args.registry_file)
    )
    
    if args.reset:
        # Reset registry - clear all allocations
        print("Resetting port registry...")
        registry.allocated_ports.clear()
        
        # Reset all port ranges
        for name, port_range in registry.port_ranges.items():
            port_range.used.clear()
        
        # Save registry state
        if registry.save():
            print("Registry reset successful. All allocations cleared.")
        else:
            print("Failed to save registry.", file=sys.stderr)
            sys.exit(1)
    
    elif args.release_port is not None:
        # Release a specific port
        print(f"Releasing port {args.release_port}...")
        if registry.release_port(args.release_port):
            registry.save()
            print(f"Port {args.release_port} released successfully.")
        else:
            print(f"Port {args.release_port} was not allocated.")
            sys.exit(1)
    
    elif args.show_allocated:
        # Show allocated ports
        allocated = registry.get_allocated_ports()
        if allocated:
            print("Allocated ports:")
            for port, info in sorted(allocated.items()):
                print(f"  Port {port}: {info['component']} ({info['timestamp']})")
        else:
            print("No ports currently allocated.")
    
    elif args.show_available:
        # Show available ports
        print("Available ports by range:")
        for name, port_range in sorted(registry.port_ranges.items()):
            available = port_range.get_available_ports()
            print(f"  {name} ({port_range.start}-{port_range.end}): {len(available)} available")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
