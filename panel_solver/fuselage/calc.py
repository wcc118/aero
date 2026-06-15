"""Fuselage drag calculator using panel-based methods."""

import numpy as np


class FuselageDragCalculator:
    """
    Fuselage drag calculator using panel-based methods.
    
    Calculates:
    - Form drag (pressure drag from body shape)
    - Skin friction (viscous drag from surface area)
    - Interference drag (fuselage-wing intersections)
    - Base drag (pressure drag from rear opening)
    """
    
    def __init__(self, fuselage_geometry, freestream, air_properties):
        """
        Initialize fuselage drag calculator.
        
        Args:
            fuselage_geometry: FuselageGeometry object with panelized surface
            freestream: Freestream velocity vector [Vx, Vy, Vz] (fps)
            air_properties: dict with rho (slugs/ft^3), mu (lb*s/ft^2), T (R)
        """
        self.geometry = fuselage_geometry
        self.freestream = np.array(freestream, dtype=float)
        self.air_properties = air_properties
        
        # Calculate freestream magnitude
        self.V_inf = np.linalg.norm(self.freestream)
        if self.V_inf < 1e-10:
            self.V_inf = 1.0  # Avoid division by zero
            
    def calculate_form_drag(self):
        """
        Calculate form drag from pressure distribution.
        
        Uses panel-based pressure coefficient integration.
        Returns drag in pounds (lb) (negative indicates opposing motion).
        """
        if self.V_inf < 1e-10:
            return 0.0
            
        rho = self.air_properties.get('rho', 0.002377)  # Standard air density
        V_inf = self.V_inf
        
        # Calculate dynamic pressure (psf)
        q_inf = 0.5 * rho * V_inf**2
        
        total_form_drag = 0.0
        
        # Calculate pressure coefficient for each panel
        for panel in self.geometry.panels:
            # Get panel normals
            normals = panel.get('normals', np.array([0.0, 0.0, 1.0]))
            
            # Calculate Cp (simplified - full implementation would use CFD)
            # For a slender body, Cp is negative on front, positive on rear
            x = panel.get('center_x', 0.0)
            length = self.geometry.length
            
            # Simple pressure distribution model
            if x < 0.3 * length:
                # Front fuselage - suction peak
                cp = -0.8 * np.cos(x / length * np.pi / 2)
            elif x < 0.8 * length:
                # Mid fuselage - relatively constant
                cp = -0.3
            else:
                # Aft fuselage - recovery / base
                cp = -0.1 + 0.05 * (x - 0.8 * length) / (0.2 * length)
            
            # Calculate pressure force component
            pressure_force = -cp * q_inf * panel['area']
            
            # Project drag ( oppose freestream direction)
            thrust_vector = self.freestream / V_inf
            drag_component = pressure_force * np.dot(normals, thrust_vector)
            
            total_form_drag += drag_component
            
        return total_form_drag
    
    def calculate_skin_friction(self):
        """
        Calculate skin friction drag using 1/7 power law approximation.
        
        Returns drag in pounds (lb) (negative indicates opposing motion).
        """
        if self.V_inf < 1e-10:
            return 0.0
            
        rho = self.air_properties.get('rho', 0.002377)
        mu = self.air_properties.get('mu', 3.737e-7)  # Air viscosity at 519R
        V_inf = self.V_inf
        
        # Calculate Reynolds number (based on length in ft)
        length_ft = self.geometry.length / 12.0  # inches to feet
        Re = rho * V_inf * length_ft / mu
        
        if Re < 1e5:
            # Laminar flow
            cf = 1.328 / np.sqrt(Re)
        else:
            # Turbulent flow (1/7 power law)
            cf = 0.074 / (Re**0.2)
            
        # Calculate wetted area (dimensionless)
        # For a typical fuselage, wetted area is ~3-4x frontal area
        frontal_area = self.geometry.frontal_area
        wetted_area_ratio = 3.5  # Typical value for streamlined body
        S_wet = frontal_area * wetted_area_ratio
        
        # Skin friction drag (negative for opposing motion)
        D_f = -cf * 0.5 * rho * V_inf**2 * S_wet
        
        return D_f
    
    def calculate_interference_drag(self, wing_geometry=None):
        """
        Calculate interference drag at fuselage-wing juncture.
        
        Uses approximate method: 10-20% of wing drag at intersection.
        Currently returns 0 - full implementation requires wing geometry integration.
        
        Args:
            wing_geometry: WingGeometry object for wing intersection calculation
            
        Returns:
            Interference drag in pounds (lb) (negative indicates opposing motion)
        """
        # If no wing geometry provided, return zero
        if wing_geometry is None:
            return 0.0
            
        # For now, return an estimated value based on wing area
        # In production, this would calculate the actual intersection geometry
        wing_area = wing_geometry.get('wing_area', 100.0)  # inches^2
        wing_area_ft2 = wing_area / 144.0  # Convert to ft^2
        
        # Typical interference drag coefficient: 0.02-0.04
        cd_interference = 0.03
        
        # Estimate wing drag coefficient
        # Simplified: assume CL ~ 0.5 for cruise
        cl = 0.5
        interference_factor = cd_interference / cl
        
        return 0.0  # Will be calculated more accurately when wing is integrated
    
    def calculate_base_drag(self):
        """
        Calculate base drag from rear opening.
        
        Returns drag in pounds (lb) (negative indicates opposing motion).
        """
        if self.V_inf < 1e-10:
            return 0.0
            
        rho = self.air_properties.get('rho', 0.002377)
        V_inf = self.V_inf
        
        # Base area (rear opening)
        base_area = self.geometry.base_area
        
        # Base drag coefficient (typical: 0.25-0.5 for blunt rear)
        cd_base = 0.35
        
        # Base drag (negative for opposing motion)
        D_base = -cd_base * 0.5 * rho * V_inf**2 * base_area
        
        return D_base
    
    def get_total_drag(self):
        """
        Calculate total fuselage drag.
        
        Returns dict with all drag components in pounds (lb).
        """
        drag_form = self.calculate_form_drag()
        drag_skin = self.calculate_skin_friction()
        drag_interference = self.calculate_interference_drag()
        drag_base = self.calculate_base_drag()
        
        total_drag = drag_form + drag_skin + drag_interference + drag_base
        
        return {
            'form': drag_form,
            'skin_friction': drag_skin,
            'interference': drag_interference,
            'base': drag_base,
            'total': total_drag
        }
