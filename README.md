# panel-solver

Panel Method Aerodynamics Solver

A Python package for analyzing airfoils and wings using panel methods,
including source and vortex panel formulations for potential flow analysis.

## Features

- 2D airfoil analysis using source and vortex panel methods
- NACA 4-digit airfoil generation
- Pressure coefficient (Cp) calculation
- Lift coefficient calculation via Kutta-Joukowski theorem
- Flow visualization and streamlines

## Installation

```bash
pip install -r requirements.txt
```

Or install directly:
```bash
pip install numpy matplotlib scipy
```

## Usage

```python
import panel_solver as ps
from panel_solver.geometry import generate_naca_airfoil
from panel_solver.solver import solve_airfoil

# Generate an airfoil
airfoil = generate_naca_airfoil('0012', n_points=200)

# Solve at multiple angles of attack
angles = [0, 5, 10]  # degrees
solver = solve_airfoil(airfoil, angles, n_panels=100)

# Get results
for i, solution in enumerate(solver.solutions):
    alpha = angles[i]
    cl = solution['lift_coefficient']
    cp = solution['pressure_coefficients']
    print(f"At {alpha}° AoA: Cl = {cl:.4f}")
```

## Package Structure

```
panel_solver/
├── __init__.py          # Package initialization
├── geometry.py          # Airfoil geometry generation
├── panels.py            # Panel discretization classes
├── sources.py           # Source panel method
├── vortices.py          # Vortex panel method
├── solver.py            # Main solver functions
├── postprocess.py       # Cp calculation and visualization
└── requirements.txt     # Dependencies
```

## Requirements

- Python 3.8+
- numpy
- matplotlib
- scipy

## License

MIT License
