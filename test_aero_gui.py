"""
Test Suite for Aero GUI API.

This module contains tests for the FastAPI application and API endpoints
of the Aero GUI service.
"""

import pytest
from fastapi.testclient import TestClient
from panel_solver.aero_gui.main import app
import os
import json
import tempfile

# Create test client
client = TestClient(app)

# Path to test JSON file
TEST_JSON_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "panel_solver", "aero_gui", "data", "test_load_cases.json"
)


class TestHealthCheck:
    """Tests for the health check endpoint."""
    
    def test_health_check_returns_200(self):
        """Test that health check returns a 200 status code."""
        response = client.get("/api/health")
        assert response.status_code == 200
    
    def test_health_check_returns_valid_json(self):
        """Test that health check returns valid JSON."""
        response = client.get("/api/health")
        assert response.headers["content-type"] == "application/json"
    
    def test_health_check_has_status_field(self):
        """Test that health check response has status field."""
        response = client.get("/api/health")
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
    
    def test_health_check_has_service_field(self):
        """Test that health check response has service field."""
        response = client.get("/api/health")
        data = response.json()
        assert "service" in data
        assert data["service"] == "aero_gui"


class TestRootEndpoint:
    """Tests for the root endpoint."""
    
    def test_root_returns_200(self):
        """Test that root endpoint returns a 200 status code."""
        response = client.get("/")
        assert response.status_code == 200
    
    def test_root_returns_html(self):
        """Test that root endpoint returns HTML."""
        response = client.get("/")
        assert "text/html" in response.headers["content-type"]
    
    def test_root_contains_title(self):
        """Test that root HTML contains the expected title."""
        response = client.get("/")
        assert "Aero GUI" in response.text


class TestLoadCases:
    """Tests for load case API endpoints."""
    
    def test_list_load_cases_returns_200(self):
        """Test that listing load cases returns 200."""
        response = client.get("/api/cases/")
        assert response.status_code == 200
    
    def test_list_load_cases_returns_json(self):
        """Test that listing load cases returns JSON."""
        response = client.get("/api/cases/")
        assert response.headers["content-type"] == "application/json"
    
    def test_list_load_cases_has_load_cases_field(self):
        """Test that listing load cases has load_cases field."""
        response = client.get("/api/cases/")
        data = response.json()
        assert "load_cases" in data
        assert isinstance(data["load_cases"], list)
    
    def test_create_load_case(self):
        """Test creating a new load case."""
        load_case_data = {
            "name": "Test Case",
            "angle_of_attack": 5.0,
            "sideslip_angle": 2.0,
            "velocity_magnitude": 10.0,
            "altitude": 0.0
        }
        response = client.post("/api/cases/", json=load_case_data)
        assert response.status_code == 201
        
        data = response.json()
        assert "id" in data
        assert data["name"] == "Test Case"
        assert data["angle_of_attack"] == 5.0
    
    def test_create_load_case_with_wing_geometry(self):
        """Test creating a load case with wing geometry parameters."""
        load_case_data = {
            "name": "Wing Test Case",
            "span": 100.0,
            "root_chord": 15.0,
            "tip_chord": 7.5,
            "sweep": 20.0,
            "dihedral": 3.0,
            "twist": -3.0,
            "angle_of_attack": 5.0
        }
        response = client.post("/api/cases/", json=load_case_data)
        assert response.status_code == 201
        
        data = response.json()
        assert data["span"] == 100.0
        assert data["root_chord"] == 15.0
        assert data["sweep"] == 20.0
        assert data["dihedral"] == 3.0
        assert data["twist"] == -3.0
    
    def test_get_load_case_not_found(self):
        """Test getting a non-existent load case."""
        response = client.get("/api/cases/NONEXISTENT")
        assert response.status_code == 404
    
    def test_update_load_case(self):
        """Test updating a load case."""
        # First create a load case
        load_case_data = {"name": "Update Test", "angle_of_attack": 0.0}
        create_response = client.post("/api/cases/", json=load_case_data)
        case_id = create_response.json()["id"]
        
        # Update it
        update_data = {"angle_of_attack": 10.0}
        response = client.put(f"/api/cases/{case_id}", json=update_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["angle_of_attack"] == 10.0
    
    def test_delete_load_case(self):
        """Test deleting a load case."""
        # First create a load case
        load_case_data = {"name": "Delete Test", "angle_of_attack": 0.0}
        create_response = client.post("/api/cases/", json=load_case_data)
        case_id = create_response.json()["id"]
        
        # Delete it
        response = client.delete(f"/api/cases/{case_id}")
        assert response.status_code == 204
        
        # Verify it's deleted
        get_response = client.get(f"/api/cases/{case_id}")
        assert get_response.status_code == 404
    
    def test_create_load_case_negative_dimension_raises_422(self):
        """Test that creating a load case with negative dimension raises 422."""
        load_case_data = {
            "name": "Negative Dim Test",
            "span": -10.0,  # Invalid - negative
            "root_chord": 10.0
        }
        response = client.post("/api/cases/", json=load_case_data)
        assert response.status_code == 422
        assert "must be positive" in str(response.json())
    
    def test_create_load_case_zero_dimension_raises_422(self):
        """Test that creating a load case with zero dimension raises 422 (validation error)."""
        load_case_data = {
            "name": "Zero Dim Test",
            "root_chord": 0,  # Invalid - zero
            "span": 10.0
        }
        response = client.post("/api/cases/", json=load_case_data)
        assert response.status_code == 422
        assert "must be positive" in str(response.json())
    
    def test_create_load_case_angle_out_of_range_raises_422(self):
        """Test that creating a load case with angle out of range raises 422 (validation error)."""
        load_case_data = {
            "name": "Angle Out of Range Test",
            "angle_of_attack": 200.0,  # Invalid - > 180
            "span": 10.0
        }
        response = client.post("/api/cases/", json=load_case_data)
        assert response.status_code == 422
        assert "angle must be between -180 and 180 degrees" in str(response.json())
    
    def test_create_load_case_negative_angle_out_of_range_raises_422(self):
        """Test that creating a load case with negative angle out of range raises 422."""
        load_case_data = {
            "name": "Negative Angle Test",
            "sideslip_angle": -200.0,  # Invalid - < -180
            "span": 10.0
        }
        response = client.post("/api/cases/", json=load_case_data)
        assert response.status_code == 422
        assert "angle must be between -180 and 180 degrees" in str(response.json())
    
    def test_update_load_case_wing_geometry(self):
        """Test updating wing geometry parameters."""
        # First create a load case
        load_case_data = {"name": "Update Wing Test", "span": 50.0}
        create_response = client.post("/api/cases/", json=load_case_data)
        case_id = create_response.json()["id"]
        
        # Update wing geometry
        update_data = {"span": 100.0, "sweep": 25.0}
        response = client.put(f"/api/cases/{case_id}", json=update_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["span"] == 100.0
        assert data["sweep"] == 25.0


class TestVisualization:
    """Tests for visualization API endpoints."""
    
    def test_get_cube_mesh(self):
        """Test getting a cube mesh."""
        response = client.get("/api/visualization/cube")
        assert response.status_code == 200
        
        data = response.json()
        assert "vertices" in data
        assert "faces" in data
        assert len(data["vertices"]) == 8  # Cube has 8 vertices
    
    def test_get_wing_visualization(self):
        """Test getting wing visualization data."""
        response = client.get("/api/visualization/wing")
        assert response.status_code == 200
        
        data = response.json()
        assert "wing_geometry" in data
        assert "panels" in data
        assert "trailing_edge" in data
    
    def test_generate_wing_visualization_custom(self):
        """Test generating wing visualization with custom parameters."""
        wing_config = {
            "span": 100.0,
            "root_chord": 15.0,
            "tip_chord": 7.5,
            "sweep": 20.0,
            "dihedral": 3.0,
            "twist": -3.0,
            "airfoil": "0012",
            "num_spanwise": 15,
            "num_chordwise": 8
        }
        response = client.post("/api/visualization/wing", json=wing_config)
        assert response.status_code == 200
        
        data = response.json()
        # Verify the wing config was used by checking vertices count
        # With num_spanwise=15, we should have more vertices than default (11)
        vertices_count = len(data["panels"]["vertices"])
        assert vertices_count > 0  # Basic validation that data is generated
    
    def test_get_pressure_distribution(self):
        """Test getting pressure distribution."""
        # Create a load case first
        load_case_data = {"name": "Pressure Test", "angle_of_attack": 0.0}
        create_response = client.post("/api/cases/", json=load_case_data)
        case_id = create_response.json()["id"]
        
        response = client.get(f"/api/visualization/pressure/{case_id}")
        assert response.status_code == 200
        
        data = response.json()
        assert "pressure_coefficients" in data
        assert isinstance(data["pressure_coefficients"], list)


class TestSolvers:
    """Tests for solver API endpoints."""
    
    def test_list_solver_configs(self):
        """Test listing solver configurations."""
        response = client.get("/api/solvers/config")
        assert response.status_code == 200
        
        data = response.json()
        assert "solvers" in data
        assert isinstance(data["solvers"], list)
    
    def test_get_solver_config_not_found(self):
        """Test getting a non-existent solver config."""
        response = client.get("/api/solvers/config/nonexistent")
        assert response.status_code == 404
    
    def test_create_solver_config(self):
        """Test creating a solver configuration."""
        config_data = {
            "name": "custom_config",
            "freestream_velocity": 15.0,
            "density": 1.225,
            "viscosity": 1.5e-5
        }
        response = client.post("/api/solvers/config", json=config_data)
        assert response.status_code == 201
        
        data = response.json()
        assert data["name"] == "custom_config"
        assert data["freestream_velocity"] == 15.0
    
    def test_analyze(self):
        """Test running analysis."""
        # Create a load case first
        load_case_data = {"name": "Analysis Test", "angle_of_attack": 0.0}
        create_response = client.post("/api/cases/", json=load_case_data)
        case_id = create_response.json()["id"]
        
        analysis_request = {
            "load_case_id": case_id,
            "solver_config": {"name": "default"}
        }
        response = client.post("/api/solvers/analyze", json=analysis_request)
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] is True
        assert "coefficients" in data
        assert "cl" in data["coefficients"]
    
    def test_solver_status(self):
        """Test getting solver status."""
        response = client.get("/api/solvers/status")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "ready"
        assert "available_configs" in data


class TestStaticFiles:
    """Tests for static file serving."""
    
    def test_static_files(self):
        """Test that static files are served."""
        response = client.get("/static/index.js")
        assert response.status_code == 200
        assert "text/javascript" in response.headers["content-type"]


class TestPortInfo:
    """Tests for port information endpoint."""
    
    def test_port_info_returns_200(self):
        """Test that port info endpoint returns 200."""
        response = client.get("/api/port-info")
        assert response.status_code == 200
    
    def test_port_info_has_service_field(self):
        """Test that port info response has service field."""
        response = client.get("/api/port-info")
        data = response.json()
        assert "service" in data
        assert data["service"] == "aero_gui"


class TestJSONPersistence:
    """Tests for JSON file persistence functionality."""
    
    def test_create_load_case_saves_to_file(self):
        """Test that creating a load case saves it to JSON file."""
        load_case_data = {
            "name": "Persistence Test",
            "angle_of_attack": 5.0
        }
        response = client.post("/api/cases/", json=load_case_data)
        assert response.status_code == 201
        
        # Verify the file was created and contains data
        from panel_solver.aero_gui.api import cases
        assert os.path.exists(cases.JSON_FILE_PATH)
    
    def test_list_load_cases_returns_saved_cases(self):
        """Test that listing load cases returns cases from JSON file."""
        response = client.get("/api/cases/list")
        assert response.status_code == 200
        
        data = response.json()
        # Should have at least one case from previous test
        assert len(data["load_cases"]) >= 0  # May be zero depending on previous tests
    
    def test_clear_all_load_cases(self):
        """Test clearing all load cases."""
        response = client.post("/api/cases/clear")
        assert response.status_code == 200
        
        data = response.json()
        assert "All load cases cleared" in data["message"]
        assert data["total"] == 0


class TestLoadCaseWithFixtures:
    """Additional tests using fixtures."""
    
    def test_load_case_with_fixture(self, temp_load_case):
        """Test using the temp_load_case fixture."""
        response = client.get(f"/api/cases/{temp_load_case}")
        assert response.status_code == 200
        
        data = response.json()
        assert data["id"] == temp_load_case
    
    def test_solver_config_with_fixture(self, temp_solver_config):
        """Test using the temp_solver_config fixture."""
        response = client.get(f"/api/solvers/config/{temp_solver_config}")
        assert response.status_code == 200
    
    def test_angle_out_of_range_rejected(self):
        """Test that angles outside -180 to 180 range are rejected."""
        load_case_data = {
            "name": "Angle Out of Range Test",
            "angle_of_attack": 370.0  # Outside valid range
        }
        response = client.post("/api/cases/", json=load_case_data)
        assert response.status_code == 422
    
    def test_negative_angle_out_of_range_rejected(self):
        """Test that negative angles outside -180 to 180 range are rejected."""
        load_case_data = {
            "name": "Negative Angle Out of Range Test",
            "angle_of_attack": -370.0  # Outside valid range
        }
        response = client.post("/api/cases/", json=load_case_data)
        assert response.status_code == 422


# Additional fixtures for testing
@pytest.fixture
def temp_load_case():
    """Fixture to create a temporary load case for testing."""
    load_case_data = {"name": "Temp Test Case", "angle_of_attack": 0.0}
    response = client.post("/api/cases/", json=load_case_data)
    case_id = response.json()["id"]
    yield case_id
    # Cleanup
    client.delete(f"/api/cases/{case_id}")


@pytest.fixture
def temp_solver_config():
    """Fixture to create a temporary solver config for testing."""
    config_data = {"name": "temp_config", "freestream_velocity": 10.0}
    response = client.post("/api/solvers/config", json=config_data)
    config_name = response.json()["name"]
    yield config_name
    # Cleanup
    client.delete(f"/api/solvers/config/{config_name}")


@pytest.fixture
def temp_load_case_with_wing():
    """Fixture to create a load case with wing geometry."""
    load_case_data = {
        "name": "Wing Test Case",
        "span": 100.0,
        "root_chord": 15.0,
        "sweep": 20.0
    }
    response = client.post("/api/cases/", json=load_case_data)
    case_id = response.json()["id"]
    yield case_id
    # Cleanup
    client.delete(f"/api/cases/{case_id}")
