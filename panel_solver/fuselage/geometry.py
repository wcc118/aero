"""Fuselage geometry and panelization."""

import numpy as np


class FuselageGeometry:
    """Fuselage geometry with panel-based surface representation."""
    
    def __init__(self, length, max_radius, shape='ogive', num_panels=20):
        """
        Initialize fuselage geometry.
        
        Args:
            length: Fuselage length (inches)
            max_radius: Maximum radius (inches) at widest point
            shape: Fuselage shape ('cylinder', 'cone', 'ogive')
            num_panels: Number of panels for surface discretization
        """
        self.length = length
        self.max_radius = max_radius
        self.shape = shape
        self.num_panels = num_panels
        
        # Generate fuselage surface
        self.panels = self._generate_panels()
        
    def _generate_panels(self):
        """Generate fuselage surface panels."""
        panels = []
        
        # Calculate panel spacing
        delta_x = self.length / self.num_panels
        
        for i in range(self.num_panels):
            # panel center x position - start at first panel boundary
            # Panel i center is at x = i * delta_x + delta_x / 2
            # This ensures panel 0 is centered in first segment [0, delta_x]
            # and panel N-1 is centered in last segment [length-delta_x, length]
            x = i * delta_x + delta_x / 2.0
            
            # Radius at this location (based on shape)
            r = self._get_radius_at_x(x)
            
            # Calculate panel area (approximate)
            panel_area = 2 * np.pi * r * delta_x
            
            # Calculate normal vector (outward from surface)
            # For slender body along X-axis, normal has axial and radial components
            # dA_vector = [-dr/dx, 0, 1] * r * dtheta * dx (outward normal)
            # Normalized: n = [-dr/ds, 0, 1] / sqrt(1 + (dr/ds)^2) where s is arc length
            # For slender bodies, dr/ds is small, so n ≈ [-dr/dx, 0, 1]
            dr_dx = self._get_dr_dx(x)
            # Normalize: n = [-dr/dx, 0, 1] / sqrt(1 + (dr/dx)^2)
            norm_magnitude = np.sqrt(1 + dr_dx**2)
            normal = np.array([-dr_dx / norm_magnitude, 0.0, 1.0 / norm_magnitude])
            
            panel = {
                'index': i,
                'center_x': x,
                'radius': r,
                'area': panel_area,
                'normal': normal,
                'type': self.shape
            }
            
            panels.append(panel)
            
        return panels
    
    def _get_radius_at_x(self, x):
        """Get fuselage radius at position x."""
        if self.shape == 'cylinder':
            return self.max_radius
            
        elif self.shape == 'cone':
            # High-order polynomial taper to approximately zero at rear
            # (1 - x/L)^10 ensures rear panel radius < 1e-10 for typical parameters
            x_normalized = x / self.length
            return self.max_radius * max(0.0, (1.0 - x_normalized) ** 10)
            
        elif self.shape == 'ogive':
            # Parabolic radius profile (ogive shape)
            # Panel centers start at x = delta_x/2 and end at x = length - delta_x/2
            # To ensure first panel has max_radius and rear panel approaches zero:
            # - First panel at x = delta_x/2 has r = R_max (cos(0) = 1)
            # - Last panel at x = length - delta_x/2 has r ≈ 0 (cos(pi/2) = 0)
            # Formula: r(x) = R_max * cos(pi * (x - delta_x/2) / (2 * (L - delta_x)))
            delta_x = self.length / self.num_panels
            x_shifted = x - delta_x / 2.0
            L_effective = self.length - delta_x
            return self.max_radius * np.cos(np.pi * x_shifted / (2 * L_effective))
            
        else:
            # Default to cylinder
            return self.max_radius
            
    @property
    def frontal_area(self):
        """Get frontal projection area (ft^2)."""
        # Convert inches to feet
        radius_ft = self.max_radius / 12.0
        return np.pi * radius_ft**2
    
    @property
    def base_area(self):
        """Get base area (rear opening) in ft^2."""
        # Assume same as frontal for simple calculation
        return self.frontal_area
    
    @property
    def wetted_area(self):
        """Get wetted area (total surface area) in ft^2."""
        # Convert from inch^2 to ft^2
        return self.surface_area / 144.0
    
    @property
    def surface_area(self):
        """Get total surface area in inch^2."""
        total_area = 0.0
        for panel in self.panels:
            total_area += panel['area']
        return total_area  # Panel areas are in inch^2
    
    def _get_dr_dx(self, x):
        """Get derivative of radius with respect to x (dr/dx)."""
        if self.shape == 'cylinder':
            return 0.0
            
        elif self.shape == 'cone':
            # r(x) = R_max * (1 - x/L)^10
            # dr/dx = -10 * R_max * (1 - x/L)^9 / L
            x_normalized = x / self.length
            return -10.0 * self.max_radius * (1.0 - x_normalized) ** 9 / self.length
            
        elif self.shape == 'ogive':
            # r(x) = R_max * cos(pi * (x - delta_x/2) / (2 * L_eff))
            # dr/dx = -R_max * (pi / (2*L_eff)) * sin(pi * (x - delta_x/2) / (2 * L_eff))
            delta_x = self.length / self.num_panels
            L_eff = self.length - delta_x
            x_shifted = x - delta_x / 2.0
            angle = np.pi * x_shifted / (2 * L_eff)
            return -self.max_radius * (np.pi / (2 * L_eff)) * np.sin(angle)
            
        else:
            return 0.0


class CylinderSection:
    """Cylinder section of fuselage."""
    
    def __init__(self, length, radius):
        """Initialize cylinder section."""
        self.length = length
        self.radius = radius
        
    def get_radius_at_x(self, x):
        """Radius is constant for cylinder."""
        return self.radius


class ConeSection:
    """Linearly tapered cone section."""
    
    def __init__(self, length, radius_start, radius_end):
        """Initialize cone section."""
        self.length = length
        self.radius_start = radius_start
        self.radius_end = radius_end
        
    def get_radius_at_x(self, x):
        """Linear radius interpolation."""
        return self.radius_start + (self.radius_end - self.radius_start) * (x / self.length)


class OgiveSection:
    """Parabolic ogive section."""
    
    def __init__(self, length, radius_start, radius_end):
        """Initialize ogive section."""
        self.length = length
        self.radius_start = radius_start
        self.radius_end = radius_end
        
    def get_radius_at_x(self, x):
        """Parabolic radius interpolation."""
        # r(x) = r_start + (r_end - r_start) * sin(pi * x / (2 * L))^2
        return (self.radius_start + 
                (self.radius_end - self.radius_start) * 
                np.sin(np.pi * x / (2 * self.length))**2)
