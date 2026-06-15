"""Test suite for fuselage drag calculator."""

import pytest
import numpy as np

from panel_solver.fuselage.calc import FuselageDragCalculator
from panel_solver.fuselage.geometry import FuselageGeometry, CylinderSection, ConeSection, OgiveSection


class TestFuselageGeometry:
    """Test fuselage geometry generation."""
    
    def test_cylinder_geometry(self):
        """Test cylinder fuselage geometry."""
        length = 100.0  # inches
        radius = 10.0   # inches
        
        geometry = FuselageGeometry(length, radius, shape='cylinder', num_panels=10)
        
        assert geometry.length == length
        assert geometry.max_radius == radius
        assert len(geometry.panels) == 10
        assert geometry.shape == 'cylinder'
        
    def test_cone_geometry(self):
        """Test cone fuselage geometry."""
        length = 100.0
        radius = 10.0
        
        geometry = FuselageGeometry(length, radius, shape='cone', num_panels=10)
        
        assert geometry.length == length
        
        # Radius at rear should be zero
        rear_panel = geometry.panels[-1]
        assert rear_panel['radius'] < 1e-10
        
    def test_ogive_geometry(self):
        """Test ogive fuselage geometry."""
        length = 100.0
        radius = 10.0
        
        geometry = FuselageGeometry(length, radius, shape='ogive', num_panels=10)
        
        assert geometry.length == length
        assert geometry.max_radius == radius
        
        # Max radius should be at front
        front_panel = geometry.panels[0]
        assert front_panel['radius'] == pytest.approx(radius)
        
    def test_panel_area_calculation(self):
        """Test panel area calculations."""
        length = 60.0
        radius = 8.0
        
        geometry = FuselageGeometry(length, radius, shape='cylinder', num_panels=6)
        
        # For cylinder, area should be approximately 2*pi*r*dx
        expected_area = 2 * np.pi * radius * (length / 6)
        
        for panel in geometry.panels:
            assert panel['area'] == pytest.approx(expected_area, rel=0.01)
            
    def test_frontal_area(self):
        """Test frontal area calculation."""
        radius = 10.0  # inches
        
        geometry = FuselageGeometry(100, radius, shape='cylinder')
        
        # Expected in ft^2
        expected = np.pi * (radius/12)**2
        assert geometry.frontal_area == pytest.approx(expected)
        
    def test_surface_area(self):
        """Test total surface area."""
        length = 60.0
        radius = 8.0
        
        geometry = FuselageGeometry(length, radius, shape='cylinder', num_panels=6)
        
        # Expected: 2*pi*r*L
        expected = 2 * np.pi * radius * length
        
        assert geometry.surface_area == pytest.approx(expected)


class TestFuselageDragCalculator:
    """Test fuselage drag calculations."""
    
    @pytest.fixture
    def fuselage_geometry(self):
        """Create test fuselage geometry."""
        return FuselageGeometry(100, 10, shape='cylinder', num_panels=10)
        
    @pytest.fixture
    def air_properties(self):
        """Standard air properties at sea level."""
        return {
            'rho': 0.002377,  # slugs/ft^3
            'mu': 3.737e-7,   # lb*s/ft^2
            'T': 519.0        # Rankine
        }
        
    def test_init(self, fuselage_geometry, air_properties):
        """Test calculator initialization."""
        freestream = [100, 0, 0]  # fps
        
        calculator = FuselageDragCalculator(fuselage_geometry, freestream, air_properties)
        
        assert calculator.geometry is fuselage_geometry
        assert calculator.V_inf == pytest.approx(100.0)
        
    def test_zero_velocity_handling(self, fuselage_geometry, air_properties):
        """Test handling of zero freestream velocity."""
        freestream = [0, 0, 0]
        
        calculator = FuselageDragCalculator(fuselage_geometry, freestream, air_properties)
        
        # Should not crash
        assert calculator.V_inf == pytest.approx(1.0)  # Fallback
        
    def test_form_drag_calculation(self, fuselage_geometry, air_properties):
        """Test form drag calculation."""
        freestream = [100, 0, 0]
        calculator = FuselageDragCalculator(fuselage_geometry, freestream, air_properties)
        
        form_drag = calculator.calculate_form_drag()
        
        # Form drag should be negative (opposing motion)
        assert form_drag <= 0
        
    def test_skin_friction_calculation(self, fuselage_geometry, air_properties):
        """Test skin friction drag calculation."""
        freestream = [100, 0, 0]
        calculator = FuselageDragCalculator(fuselage_geometry, freestream, air_properties)
        
        skin_drag = calculator.calculate_skin_friction()
        
        # Skin friction should be negative
        assert skin_drag <= 0
        
    def test_base_drag_calculation(self, fuselage_geometry, air_properties):
        """Test base drag calculation."""
        freestream = [100, 0, 0]
        calculator = FuselageDragCalculator(fuselage_geometry, freestream, air_properties)
        
        base_drag = calculator.calculate_base_drag()
        
        # Base drag should be negative
        assert base_drag <= 0
        
    def test_total_drag(self, fuselage_geometry, air_properties):
        """Test total drag calculation."""
        freestream = [100, 0, 0]
        calculator = FuselageDragCalculator(fuselage_geometry, freestream, air_properties)
        
        drag_dict = calculator.get_total_drag()
        
        # All components should be in dict
        assert 'form' in drag_dict
        assert 'skin_friction' in drag_dict
        assert 'base' in drag_dict
        assert 'total' in drag_dict
        assert 'interference' in drag_dict
        
        # Total should equal sum of components
        expected_total = (drag_dict['form'] + drag_dict['skin_friction'] + 
                         drag_dict['base'] + drag_dict['interference'])
        assert drag_dict['total'] == pytest.approx(expected_total)
        
    def test_drag_magnitude_scaling(self, fuselage_geometry, air_properties):
        """Test that drag scales with velocity squared."""
        freestream_1 = [50, 0, 0]
        freestream_2 = [100, 0, 0]
        
        calc_1 = FuselageDragCalculator(fuselage_geometry, freestream_1, air_properties)
        calc_2 = FuselageDragCalculator(fuselage_geometry, freestream_2, air_properties)
        
        drag_1 = calc_1.get_total_drag()['total']
        drag_2 = calc_2.get_total_drag()['total']
        
        # Drag should scale with V^2
        expected_ratio = (100/50)**2
        assert drag_2 / drag_1 == pytest.approx(expected_ratio, rel=0.1)


class TestSectionGeometry:
    """Test section-specific geometry classes."""
    
    def test_cylinder_section(self):
        """Test cylinder section radius."""
        section = CylinderSection(50, 10)
        
        assert section.get_radius_at_x(0) == 10
        assert section.get_radius_at_x(25) == 10
        assert section.get_radius_at_x(50) == 10
        
    def test_cone_section(self):
        """Test cone section radius."""
        section = ConeSection(50, 10, 0)
        
        assert section.get_radius_at_x(0) == 10
        assert section.get_radius_at_x(25) == 5
        assert section.get_radius_at_x(50) == 0
        
    def test_ogive_section(self):
        """Test ogive section radius."""
        section = OgiveSection(50, 10, 0)
        
        assert section.get_radius_at_x(0) == 10
        assert section.get_radius_at_x(25) < 10
        assert section.get_radius_at_x(50) == 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
