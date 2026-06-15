"""
Aero GUI Module - FastAPI interface for panel-solver visualization.

This module provides a web-based GUI for aerodynamic analysis using:
- FastAPI backend for REST API
- Three.js for 3D visualization
- DGXport for port management
- WingGeometry and VLM solvers for analysis

Main components:
    - main: FastAPI application
    - api: REST endpoints for GUI functionality
    - templates: HTML templates for web interface
    - static: Static files (JavaScript, CSS, images)
"""

from .main import app

__all__ = ["app"]
