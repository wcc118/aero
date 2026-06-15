"""
3D Wing Geometry Module for Panel Solver.

This module provides classes and functions for creating detailed 3D wing geometry
from parametric definitions and exporting to various formats including BDF (Nastran)
and TECPLOT.

Main classes:
    - Wing3D: 3D wing geometry builder with parametric support

Main functions:
    - export_bdf: Export wing geometry to Nastran BDF format
    - export_tecplot: Export wing geometry to TECPLOT format
    - export_vtk: Export wing geometry to VTK format for visualization

The Wing3D class extends WingGeometry with:
    - Full panel mesh generation for both upper and lower surfaces
    - Export capabilities for CAE and visualization tools
    - Detailed coordinate generation for all panel points
"""

import numpy as np
from typing import Tuple, List, Dict, Optional, Union
import os

from panel_solver.geometry import Airfoil, generate_naca_4digit
from panel_solver.geometry.wing import WingGeometry


class Wing3D(WingGeometry):
    """
    3D wing geometry builder that extends WingGeometry with detailed mesh generation
    and export capabilities.
    
    This class generates a complete 3D surface mesh for a wing with:
    - Separate upper and lower surface panel discretization
    - Export to BDF (Nastran), TECPLOT, and VTK formats
    - Full 3D visualization support
    
    Attributes:
        span: Total wing span (inches)
        root_chord: Root chord length (inches)
        tip_chord: Tip chord length (inches)
        sweep: Quarter-chord sweep angle (degrees)
        dihedral: Wing dihedral angle (degrees)
        twist: Wing twist (degrees)
        airfoil: Airfoil object
        num_spanwise: Number of spanwise panels
        num_chordwise: Number of chordwise panels
        n_panels_upper: Number of upper surface panels per spanwise station
        n_panels_lower: Number of lower surface panels per spanwise station
        
    Example:
        >>> wing = Wing3D(
        ...     span=72.0,
        ...     root_chord=12.0,
        ...     tip_chord=6.0,
        ...     sweep=15.0,
        ...     dihedral=5.0,
        ...     twist=-5.0,
        ...     airfoil='0012',
        ...     num_spanwise=10,
        ...     num_chordwise=5
        ... )
        >>> # Export to BDF format
        >>> wing.export_bdf('wing.bdf')
        >>> # Export to TECPLOT format
        >>> wing.export_tecplot('wing.plt')
    """
    
    def __init__(self, span: float, root_chord: float, tip_chord: float,
                 sweep: float, dihedral: float, twist: float,
                 airfoil, num_spanwise: int = 10, num_chordwise: int = 5,
                 n_panels_upper: int = 10, n_panels_lower: int = 10):
        """
        Initialize the 3D wing geometry builder.
        
        Args:
            span: Total wing span (inches)
            root_chord: Root chord length (inches)
            tip_chord: Tip chord length (inches)
            sweep: Quarter-chord sweep angle at quarter-chord (degrees)
            dihedral: Wing dihedral angle (degrees, positive = upward)
            twist: Wing twist (degrees, typically negative for washout)
            airfoil: Airfoil shape - either an Airfoil object, NACA digits string,
                    or file path to airfoil coordinates
            num_spanwise: Number of spanwise panels (default: 10)
            num_chordwise: Number of chordwise panels (default: 5)
            n_panels_upper: Number of panels on upper surface per station (default: 10)
            n_panels_lower: Number of panels on lower surface per station (default: 10)
            
        Raises:
            ValueError: If parameters are invalid
        """
        # Initialize parent WingGeometry
        super().__init__(
            span=span,
            root_chord=root_chord,
            tip_chord=tip_chord,
            sweep=sweep,
            dihedral=dihedral,
            twist=twist,
            airfoil=airfoil,
            num_spanwise=num_spanwise,
            num_chordwise=num_chordwise
        )
        
        self.n_panels_upper = int(n_panels_upper)
        self.n_panels_lower = int(n_panels_lower)
        
        # Cached 3D mesh data
        self._upper_surface_mesh = None
        self._lower_surface_mesh = None
        self._vertices = None
        self._panels = None
        self._mesh_generated = False
        
    def generate_3d_mesh(self) -> Dict:
        """
        Generate complete 3D surface mesh for the wing.
        
        Creates a structured grid with panels covering both upper and lower
        surfaces of the wing.
        
        Returns:
            Dictionary containing mesh data:
                - 'x': X coordinates (flattened)
                - 'y': Y coordinates (flattened)
                - 'z': Z coordinates (flattened)
                - 'vertices': (n_vertices, 3) array
                - 'panels': List of quad panels defined by vertex indices
                - 'n_panels': Total number of panels
        """
        # Generate spanwise distribution from parent
        y_locations = self.generate_spanwise_distribution()
        n_stations = len(y_locations)
        
        # Generate chordwise distribution
        x_normalized = self.generate_chordwise_distribution()
        n_chordwise = len(x_normalized)
        
        # Calculate taper ratio
        taper_ratio = self.tip_chord / self.root_chord
        
        # Number of panels per spanwise segment
        n_panels_per_station = self.n_panels_upper + self.n_panels_lower
        
        # Total grid size (points)
        n_x = n_chordwise
        n_y = n_stations
        
        # Initialize coordinate arrays
        x_grid = np.zeros((n_x, n_y))
        y_grid = np.zeros((n_x, n_y))
        z_grid = np.zeros((n_x, n_y))
        
        # Generate grid for each spanwise station
        for j, y in enumerate(y_locations):
            # Get airfoil at this span location
            airfoil = self.get_airfoil_at_span_location(y)
            
            # Get normalized coordinates
            x_airfoil, y_airfoil = airfoil.normalized_coordinates()
            
            # Scale to local chord
            y_normalized = y / (self.span / 2)
            local_chord = self.root_chord * (1 + (taper_ratio - 1) * y_normalized)
            x_airfoil = x_airfoil * local_chord
            y_airfoil = y_airfoil * local_chord
            
            # Apply sweep and dihedral to get 3D coordinates
            x_3d = y * np.tan(np.radians(self.sweep))
            z_3d = y * np.tan(np.radians(self.dihedral))
            
            # Store in grid (shifted by sweep/dihedral leading edge position)
            # Airfoil is in X-Z plane (thickness in Z), not X-Y
            for i, x_c in enumerate(x_normalized):
                # Find corresponding airfoil point
                idx = np.argmin(np.abs(x_airfoil - x_c * local_chord))
                
                x_grid[i, j] = x_3d + x_airfoil[idx]
                y_grid[i, j] = y  # Spanwise coordinate (no thickness in Y)
                z_grid[i, j] = z_3d + y_airfoil[idx]  # Thickness goes in Z
        
        # Store mesh data
        self._x_grid = x_grid
        self._y_grid = y_grid
        self._z_grid = z_grid
        self._n_x = n_x
        self._n_y = n_y
        
        # Flatten coordinates for vertex array
        n_vertices = n_x * n_y
        vertices = np.zeros((n_vertices, 3))
        for i in range(n_x):
            for j in range(n_y):
                idx = i * n_y + j
                vertices[idx, 0] = x_grid[i, j]
                vertices[idx, 1] = y_grid[i, j]
                vertices[idx, 2] = z_grid[i, j]
        
        self._vertices = vertices
        
        # Generate panels (quadrilaterals connecting adjacent vertices)
        panels = []
        for i in range(n_x - 1):
            for j in range(n_y - 1):
                # Four corners of quad panel
                v0 = i * n_y + j
                v1 = (i + 1) * n_y + j
                v2 = (i + 1) * n_y + (j + 1)
                v3 = i * n_y + (j + 1)
                panels.append([v0, v1, v2, v3])
        
        self._panels = panels
        self._mesh_generated = True
        
        return {
            'x': x_grid.flatten(),
            'y': y_grid.flatten(),
            'z': z_grid.flatten(),
            'vertices': vertices,
            'panels': panels,
            'n_panels': len(panels)
        }
    
    def get_upper_surface(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get upper surface coordinates.
        
        Returns:
            Tuple of (x, y, z) arrays for upper surface points
        """
        if not self._mesh_generated:
            self.generate_3d_mesh()
        
        n_chordwise = self._n_x
        n_stations = self._n_y
        
        # Upper surface is first half of chordwise points (leading edge to trailing edge)
        # In our grid, x_normalized goes from 0 to 1 (LE to TE)
        upper_idx = n_chordwise // 2
        
        x_upper = self._x_grid[:upper_idx, :]
        y_upper = self._y_grid[:upper_idx, :]
        z_upper = self._z_grid[:upper_idx, :]
        
        return x_upper, y_upper, z_upper
    
    def get_lower_surface(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get lower surface coordinates.
        
        Returns:
            Tuple of (x, y, z) arrays for lower surface points
        """
        if not self._mesh_generated:
            self.generate_3d_mesh()
        
        n_chordwise = self._n_x
        n_stations = self._n_y
        
        # Lower surface is second half of chordwise points
        lower_idx = n_chordwise // 2
        
        x_lower = self._x_grid[lower_idx:, :]
        y_lower = self._y_grid[lower_idx:, :]
        z_lower = self._z_grid[lower_idx:, :]
        
        return x_lower, y_lower, z_lower
    
    def export_bdf(self, filename: str, title: str = "Wing Geometry") -> str:
        """
        Export wing geometry to Nastran BDF (Bulk Data Format) file.
        
        The BDF file contains:
        - GRID cards for each vertex
        - CQUAD4 cards for each quadrilateral panel
        - PSHELL card for shell property
        
        Args:
            filename: Output BDF filename
            title: Title for the Nastran model
            
        Returns:
            Path to the created file
        """
        # Ensure directory exists
        dir_path = os.path.dirname(filename)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path)
        
        if not self._mesh_generated:
            self.generate_3d_mesh()
        
        vertices = self._vertices
        panels = self._panels
        
        with open(filename, 'w') as f:
            # Header
            f.write("$ Nastran BDF File - Wing Geometry\n")
            f.write(f"$ Title: {title}\n")
            f.write("$ Generated by panel_solver.geometry.wing_3d\n")
            f.write("SOL 101\n")
            f.write("CEND\n")
            f.write("BEGIN BULK\n")
            
            # Write GRID cards (geometry points)
            # GRID, SID, CP, X1, X2, X3, CD, SPID, alpha
            for i, vertex in enumerate(vertices):
                grid_id = i + 1  # 1-indexed
                f.write(f"GRID,{grid_id},,,{vertex[0]:.6f},{vertex[1]:.6f},{vertex[2]:.6f}\n")
            
            # Write PSHELL card (shell property)
            # PSHELL, PID, MID, T, PC, MC
            f.write("PSHELL,1,1,0.05,,,\n")
            
            # Write MAT1 card (material)
            # MAT1, MID, E, G, NU, RHO
            f.write("MAT1,1,30000000,,0.33,0.002378\n")
            
            # Write CQUAD4 cards (quadrilateral panels)
            # CQUAD4, EID, PID, N1, N2, N3, N4, T1, T2, T3, T4
            for i, panel in enumerate(panels):
                element_id = i + 1  # 1-indexed
                f.write(f"CQUAD4,{element_id},1,{panel[0]+1},{panel[1]+1},"
                       f"{panel[2]+1},{panel[3]+1}\n")
            
            # End
            f.write("ENDDATA\n")
        
        return filename
    
    def export_tecplot(self, filename: str, 
                       variable_names: Optional[List[str]] = None) -> str:
        """
        Export wing geometry to TECPLOT format.
        
        Uses PLOT3D format which is widely supported by TECPLOT:
        - Header with grid dimensions
        - Structured grid coordinates
        
        Args:
            filename: Output TECPLOT filename
            variable_names: List of variable names for visualization
            
        Returns:
            Path to the created file
        """
        # Ensure directory exists
        dir_path = os.path.dirname(filename)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path)
        
        if not self._mesh_generated:
            self.generate_3d_mesh()
        
        x_grid = self._x_grid
        y_grid = self._y_grid
        z_grid = self._z_grid
        
        with open(filename, 'w') as f:
            # TECPLOT header format for PLOT3D
            # First line: number of blocks (1 for single wing)
            # Then dimensions for each block: I, J, K
            # For a wing surface: I=chordwise, J=spanwise, K=1 (surface)
            f.write(f"1\n")
            f.write(f"{x_grid.shape[0]} {x_grid.shape[1]} 1\n")
            
            # Coordinates - TECPLOT/PLOT3D format
            # Write X, Y, Z coordinates as separate blocks
            # Or interleaved: X Y Z for each point
            
            # Write X coordinates
            for j in range(x_grid.shape[1]):
                for i in range(x_grid.shape[0]):
                    f.write(f"{x_grid[i, j]:.6f}\n")
            
            # Write Y coordinates
            for j in range(y_grid.shape[1]):
                for i in range(y_grid.shape[0]):
                    f.write(f"{y_grid[i, j]:.6f}\n")
            
            # Write Z coordinates
            for j in range(z_grid.shape[1]):
                for i in range(z_grid.shape[0]):
                    f.write(f"{z_grid[i, j]:.6f}\n")
            
            # Optional: Add variable names for visualization
            if variable_names:
                f.write(f"\nVARIABLES = ")
                f.write(", ".join(f'"{name}"' for name in variable_names))
                f.write("\n")
        
        return filename
    
    def export_vtk(self, filename: str, 
                   data_fields: Optional[Dict[str, np.ndarray]] = None) -> str:
        """
        Export wing geometry to VTK format for visualization.
        
        Uses legacy VTK format with PolyData:
        - Vertex coordinates
        - Quadrilateral cells
        - Optional scalar/vector data
        
        Args:
            filename: Output VTK filename
            data_fields: Dictionary of data arrays to include
                Keys: field names, Values: numpy arrays
                        
        Returns:
            Path to the created file
        """
        # Ensure directory exists
        dir_path = os.path.dirname(filename)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path)
        
        if not self._mesh_generated:
            self.generate_3d_mesh()
        
        vertices = self._vertices
        panels = self._panels
        
        with open(filename, 'w') as f:
            # VTK header
            f.write("# vtk DataFile Version 3.0\n")
            f.write("Wing Geometry\n")
            f.write("ASCII\n")
            f.write("DATASET POLYDATA\n")
            
            # Write points
            f.write(f"POINTS {len(vertices)} float\n")
            for vertex in vertices:
                f.write(f"{vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")
            
            # Write cells (quadrilaterals)
            f.write(f"POLYGONS {len(panels)} {len(panels) * 5}\n")
            for panel in panels:
                f.write(f"4 {panel[0]} {panel[1]} {panel[2]} {panel[3]}\n")
            
            # Write optional data fields
            if data_fields:
                # Determine point data or cell data
                for name, data in data_fields.items():
                    if len(data) == len(vertices):
                        # Point data
                        f.write(f"POINT_DATA {len(vertices)}\n")
                    elif len(data) == len(panels):
                        # Cell data
                        f.write(f"CELL_DATA {len(panels)}\n")
                    else:
                        continue
                    
                    # Check if scalar or vector data
                    if isinstance(data, np.ndarray):
                        if data.ndim == 1:
                            # Scalar data
                            f.write(f"SCALARS {name} float\n")
                            f.write("LOOKUP_TABLE default\n")
                            for value in data:
                                f.write(f"{value:.6f}\n")
                        elif data.ndim == 2 and data.shape[1] == 3:
                            # Vector data
                            f.write(f"VECTORS {name} float\n")
                            for value in data:
                                f.write(f"{value[0]:.6f} {value[1]:.6f} {value[2]:.6f}\n")
        
        return filename
    
    def visualize_3d(self, show: bool = True, **kwargs):
        """
        Create a 3D visualization of the wing geometry.
        
        Args:
            show: If True, display the plot immediately
            **kwargs: Additional arguments for plotting
            
        Returns:
            Matplotlib 3D axes object
        """
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
        except ImportError:
            raise ImportError(
                "matplotlib is required for 3D visualization. "
                "Install with: pip install matplotlib"
            )
        
        if not self._mesh_generated:
            self.generate_3d_mesh()
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Get mesh data
        vertices = self._vertices
        panels = self._panels
        
        # Create surface plot using quadrilaterals
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        
        # Create polygon collection
        poly_verts = []
        for panel in panels:
            verts = [vertices[i] for i in panel]
            poly_verts.append(verts)
        
        collection = Poly3DCollection(poly_verts, alpha=0.7)
        
        # Set default color based on kwargs
        if 'color' in kwargs:
            collection.set_color(kwargs['color'])
        else:
            collection.set_color('lightblue')
        
        ax.add_collection3d(collection)
        
        # Set axis limits
        ax.set_xlim(self._vertices[:, 0].min(), self._vertices[:, 0].max())
        ax.set_ylim(self._vertices[:, 1].min(), self._vertices[:, 1].max())
        ax.set_zlim(self._vertices[:, 2].min(), self._vertices[:, 2].max())
        
        # Labels
        ax.set_xlabel('X (inches)')
        ax.set_ylabel('Y (inches)')
        ax.set_zlabel('Z (inches)')
        ax.set_title(f'3D Wing Geometry: {self.name if hasattr(self, "name") else "Wing"}')
        
        # Equal aspect ratio
        max_range = np.array([
            self._vertices[:, 0].max() - self._vertices[:, 0].min(),
            self._vertices[:, 1].max() - self._vertices[:, 1].min(),
            self._vertices[:, 2].max() - self._vertices[:, 2].min()
        ]).max() / 2.0
        
        mid_x = (self._vertices[:, 0].max() + self._vertices[:, 0].min()) / 2.0
        mid_y = (self._vertices[:, 1].max() + self._vertices[:, 1].min()) / 2.0
        mid_z = (self._vertices[:, 2].max() + self._vertices[:, 2].min()) / 2.0
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        if show:
            plt.show()
        
        return ax
    
    def export(self, filename: str, 
               formats: Optional[List[str]] = None,
               **kwargs) -> Dict[str, str]:
        """
        Export wing geometry to multiple file formats.
        
        Args:
            filename: Base filename (extension will be added)
            formats: List of formats. Supported: 'bdf', 'tecplot', 'vtk'
            **kwargs: Additional arguments for each export function
            
        Returns:
            Dictionary mapping format to output file path
        """
        if formats is None:
            formats = ['bdf', 'tecplot', 'vtk']
        
        # Remove extensions from filename
        base_filename = os.path.splitext(filename)[0]
        
        results = {}
        
        for fmt in formats:
            fmt_lower = fmt.lower().strip()
            
            if fmt_lower == 'bdf':
                results['bdf'] = self.export_bdf(base_filename + '.bdf', **kwargs)
            elif fmt_lower == 'tecplot':
                results['tecplot'] = self.export_tecplot(base_filename + '.plt', **kwargs)
            elif fmt_lower == 'vtk':
                results['vtk'] = self.export_vtk(base_filename + '.vtk', **kwargs)
            else:
                raise ValueError(
                    f"Unsupported format: {fmt}. "
                    f"Use 'bdf', 'tecplot', or 'vtk'."
                )
        
        return results


def export_bdf(
    wing: Wing3D,
    filename: str,
    title: str = "Wing Geometry"
) -> str:
    """
    Export wing geometry to Nastran BDF format.
    
    convenience wrapper for Wing3D.export_bdf()
    
    Args:
        wing: Wing3D object
        filename: Output BDF filename
        title: Title for the Nastran model
        
    Returns:
        Path to the created file
    """
    return wing.export_bdf(filename, title)


def export_tecplot(
    wing: Wing3D,
    filename: str,
    variable_names: Optional[List[str]] = None
) -> str:
    """
    Export wing geometry to TECPLOT format.
    
    convenience wrapper for Wing3D.export_tecplot()
    
    Args:
        wing: Wing3D object
        filename: Output TECPLOT filename
        variable_names: List of variable names
        
    Returns:
        Path to the created file
    """
    return wing.export_tecplot(filename, variable_names)


def export_vtk(
    wing: Wing3D,
    filename: str,
    data_fields: Optional[Dict[str, np.ndarray]] = None
) -> str:
    """
    Export wing geometry to VTK format.
    
    convenience wrapper for Wing3D.export_vtk()
    
    Args:
        wing: Wing3D object
        filename: Output VTK filename
        data_fields: Optional data fields to include
        
    Returns:
        Path to the created file
    """
    return wing.export_vtk(filename, data_fields)
