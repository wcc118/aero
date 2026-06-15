"""
Aero GUI FastAPI Application.

This module creates the main FastAPI application for the Aero GUI service.
"""

import os
import signal
import sys
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from typing import Optional

# Get the module directory
MODULE_DIR = Path(__file__).parent

# DGXport port registry integration
_port_manager: Optional[object] = None


def get_port_manager() -> object:
    """
    Get the default port manager for the Aero GUI.
    
    Returns:
        PortManager configured for Aero GUI on port 9101
    """
    from panel_solver.dgxport.ports import PortManager
    return PortManager()


def allocate_gui_port() -> int:
    """
    Allocate port 9101 for the Aero GUI backend using DGXport.
    This function is called during app startup via on_startup event.
    
    Returns:
        The allocated port number
    """
    global _port_manager
    
    # Create port manager
    _port_manager = get_port_manager()
    
    # Try to allocate port 9101 for gui_backend
    port = _port_manager.allocate_port('aero_gui', port=9101)
    
    # If port 9101 is not available (might be in use), try any available port
    if port is None:
        port = _port_manager.allocate_port('aero_gui')
    
    # If we still don't have a port, this is an error condition
    if port is not None:
        # Save registry state
        _port_manager.save_registry()
    
    return port


def release_gui_port() -> bool:
    """
    Release the GUI port back to the registry.
    This function is called during app shutdown via on_shutdown event.
    
    Returns:
        True if successfully released, False otherwise
    """
    global _port_manager
    
    if _port_manager is None:
        return False
    
    # Release both 9101 and any other GUI port that might be allocated
    # This handles the case where the actual port differs from 9101
    released = False
    
    # Try to release port 9101 first
    if _port_manager.release_port(9101):
        released = True
    
    # Save registry state
    _port_manager.save_registry()
    
    return released


def get_port_manager_instance() -> Optional[object]:
    """
    Get the current port manager instance.
    This is useful for testing and inspection.
    
    Returns:
        The current PortManager instance or None
    """
    return _port_manager


def _signal_handler(signum, frame):
    """
    Signal handler for graceful shutdown.
    Releases the GUI port and exits cleanly.
    
    Args:
        signum: Signal number
        frame: Current stack frame
    """
    print(f"\nReceived signal {signum}, shutting down gracefully...")
    
    # Release GUI port
    if release_gui_port():
        print("GUI port released successfully")
    else:
        print("Warning: Failed to release GUI port")
    
    # Exit with appropriate code
    if signum == signal.SIGINT:
        sys.exit(0)
    else:
        sys.exit(0)


def create_app():
    """
    Create and configure the FastAPI application.
    
    Returns:
        Configured FastAPI app instance
    """
    # Register signal handlers for graceful shutdown
    # This ensures ports are released even if process is killed with SIGTERM/SIGINT
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)
    
    # Create FastAPI application with startup/shutdown events
    app = FastAPI(
        title="Aero GUI",
        description="FastAPI-based GUI for panel-solver aerodynamic analysis",
        version="0.1.0",
        on_startup=[allocate_gui_port],
        on_shutdown=[release_gui_port]
    )
    
    # Add CORS middleware for frontend communication
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Allow all origins for development
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Mount static files directory (relative path)
    static_dir = MODULE_DIR / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    
    # Set up Jinja2 templates (relative path)
    templates_dir = MODULE_DIR / "templates"
    templates = Jinja2Templates(directory=str(templates_dir))
    
    return app, templates


# Create the app and templates
app, templates = create_app()


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """
    Serve the main HTML page.
    
    Args:
        request: The HTTP request object
        
    Returns:
        Rendered index.html template
    """
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.get("/api/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Status dictionary with service info
    """
    return {
        "status": "healthy",
        "service": "aero_gui",
        "version": "0.1.0"
    }


# Import and include API routers
from panel_solver.aero_gui.api import cases, visualization, solvers

app.include_router(cases.router, prefix="/api/cases", tags=["load-cases"])
app.include_router(visualization.router, prefix="/api/visualization", tags=["visualization"])
app.include_router(solvers.router, prefix="/api/solvers", tags=["solvers"])


@app.get("/api/port-info")
async def get_port_info():
    """
    Get port allocation information.
    
    Returns:
        Port information including allocated port for this service
    """
    # Use the global port manager if available, otherwise create new one
    from panel_solver.dgxport.ports import PortManager
    
    if _port_manager is not None:
        port_manager = _port_manager
    else:
        port_manager = PortManager()
    
    allocated = port_manager.registry.get_allocated_ports()
    
    return {
        "service": "aero_gui",
        "allocated_ports": {str(k): v for k, v in allocated.items()},
        "port_range": "9100-9199",
        "registry_file": str(port_manager.registry.registry_file)
    }
