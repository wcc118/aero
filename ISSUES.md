# Panel Method Solver - Issues

This document tracks issues for the panel method solver project. Issues should be migrated to Gitea for proper workflow management.

## Phase 1: Core Infrastructure (type/core, priority/high)

### Issue 1: Setup repository structure
**Labels:** status/backlog, type/core, priority/high

**Description:** Create the Python package structure for the panel solver project.

**Files to create:**
- `panel_solver/__init__.py`
- `panel_solver/geometry.py`
- `panel_solver/panels.py`
- `panel_solver/sources.py`
- `panel_solver/vortices.py`
- `panel_solver/solver.py`
- `panel_solver/postprocess.py`
- `requirements.txt`
- `README.md`

**Acceptance criteria:**
- Package can be imported as `import panel_solver`
- Each module file exists with basic structure
- `requirements.txt` lists numpy, matplotlib, scipy

---

### Issue 2: Geometry generation module
**Labels:** status/backlog, type/core, priority/high

**Description:** Implement geometry generation for airfoils and wings.

**Acceptance criteria:**
- NACA 4-digit airfoil generation (e.g., NACA 0012, NACA 2412)
- Load airfoil coordinates from file
- Plot airfoil geometry for verification
- Support custom point distributions

---

### Issue 3: Panel discretization
**Labels:** status/backlog, type/core, priority/high

**Description:** Implement panel discretization algorithms.

**Acceptance criteria:**
- Uniform panel spacing
- Cosine clustering for airfoil panels (more panels near leading edge)
- Panel geometry calculations (center, length, angle)
- Plot panel discretization

---

## Phase 2: 2D Solver (type/panel, priority/high)

### Issue 4: Source panel method
**Labels:** status/backlog, type/panel, priority/high

**Description:** Implement 2D source panel solver for non-lifting bodies.

**Acceptance criteria:**
- Source panel contributions computed
- Boundary condition satisfaction (normal velocity = 0)
- Pressure coefficient calculation via Bernoulli
- Validation against known airfoil data

---

### Issue 5: Vortex panel method
**Labels:** status/backlog, type/panel, priority/high

**Description:** Implement 2D vortex panel solver for lifting bodies.

**Acceptance criteria:**
- Vortex panel contributions computed
- Kutta condition applied
- Lift coefficient calculation
- Flow visualization around airfoil

---

### Issue 6: Combined source+vortex solver
**Labels:** status/backlog, type/panel, priority/high

**Description:** Implement full 2D airfoil solver combining source and vortex panels.

**Acceptance criteria:**
- Solves for both source and vortex strengths
- Computes Cp distribution
- Computes Cl, Cm about quarter-chord
- Validated against NACA 0012 data

---

## Phase 3: 3D Solver (type/3d, priority/medium)

### Issue 7: Horseshoe vortex panels
**Labels:** status/backlog, type/3d, priority/medium

**Description:** Implement horseshoe vortex panels for wing analysis.

**Acceptance criteria:**
- Horseshoe vortex panel geometry
- Spanwise discretization (cosine clustering)
- Ground plane effects (optional)

---

### Issue 8: Downwash calculation
**Labels:** status/backlog, type/3d, priority/medium

**Description:** Compute induced velocities from vortex filaments.

**Acceptance criteria:**
- Biot-Savart law implementation
- Spanwise loading computation
- Validation against theoretical results

---

## Phase 4: Analysis & Visualization (type/visualization, priority/medium)

### Issue 9: Cp distribution plotting
**Labels:** status/backlog, type/visualization, priority/medium

**Description:** Create visualization tools for pressure coefficient distribution.

**Acceptance criteria:**
- Cp vs x/c plots
- Multiple AoA comparison
- Export plots as PNG/PDF

---

### Issue 10: Streamline generation
**Labels:** status/backlog, type/visualization, priority/medium

**Description:** Generate flow field visualization.

**Acceptance criteria:**
- Streamline plotting around airfoil
- Velocity field visualization
- Animation support

---

### Issue 11: Polar diagrams
**Labels:** status/backlog, type/visualization, priority/medium

**Description:** Create Cl vs AoA polar curves.

**Acceptance criteria:**
- Cl, Cm vs AoA plots
- Stall region visualization
- Export polar data

---

## Documentation (type/documentation, priority/low)

### Issue 12: Example cases and validation
**Labels:** status/backlog, type/documentation, priority/low

**Description:** Create example scripts and validation cases.

**Acceptance criteria:**
- Example: NACA 0012 at 0° AoA
- Example: NACA 2412 at various AoA
- Validation against experimental data

---

*Note: Issues are created via curl API due to Gitea MCP token issues. Once MCP tools work, issues should be created using gitea_gitea_issue_create.*
---

## GUI and Model Building (type/gui, priority/medium)

### Issue 13: GUI framework selection and setup
**Labels:** status/backlog, type/gui, priority/high

**Description:** Select and integrate a GUI framework for interactive panel modeling.

**Requirements:**
- Cross-platform (Windows, macOS, Linux)
- Python-based
- Lightweight with minimal dependencies
- Good for technical/scientific applications

**Options to evaluate:**
- **Streamlit** - Simple, web-based, rapid development
- **tkinter** - Built-in, no dependencies, basic UI
- **PyQt6/PySide6** - Full-featured, professional, larger dependency
- **Dear PyGui** - Modern, ImGUI style, good performance
- **customtkinter** - Modern tkinter with better styling

**Acceptance criteria:**
- [ ] Evaluate at least 3 GUI frameworks
- [ ] Document pros/cons comparison
- [ ] Create test UI with basic layout
- [ ] Select preferred framework
- [ ] Update requirements.txt with chosen framework

---

### Issue 14: Interactive airfoil drawing
**Labels:** status/backlog, type/gui, priority/high

**Description:** Create interactive airfoil geometry builder in the GUI.

**Features:**
- Click-to-add airfoil points
- Drag-to-move control points
- Smooth curve interpolation
- NACA 4-digit parameter inputs
- Import airfoil coordinate files (UFORDA, MODES formats)
- Real-time preview of airfoil shape
- Airfoil labeling (leading edge, trailing edge, max thickness location)

**Acceptance criteria:**
- [ ] Create airfoil canvas with coordinate system
- [ ] Implement point addition/removal
- [ ] Implement point movement
- [ ] Add NACA 4-digit input controls
- [ ] Support file import/export
- [ ] Display key airfoil parameters in real-time

---

### Issue 15: 3D wing geometry builder
**Labels:** status/backlog, type/gui, priority/high

**Description:** Create interactive 3D wing geometry builder in the GUI.

**Features:**
- Create wing planform (rectangular, trapezoidal, elliptical)
- Control surface definitions (flaps, ailerons)
- Dihedral angle specification
- Sweep angle control
- Spanwise station control
- Airfoil stacking at each spanwise station
- 3D view of wing geometry
- Mirror symmetry option

**Acceptance criteria:**
- [ ] Create wing planform editor
- [ ] Implement spanwise airfoil stacking
- [ ] Add dihedral and sweep controls
- [ ] 3D visualization of wing
- [ ] Export to 3D panel mesh format

---

### Issue 16: Case file save/load
**Labels:** status/backlog, type/gui, priority/high

**Description:** Implement case file management system.

**File format:**
- YAML-based configuration files
- Store airfoil coordinates, panel discretization, solver settings
- Store wing geometry, panel breakdown
- Store analysis settings (AoA range, Reynolds number)

**Features:**
- Save current case to file
- Load case from file
- Case template library
- Case versioning
- Recent cases history

**Acceptance criteria:**
- [ ] Design case file YAML schema
- [ ] Implement save functionality
- [ ] Implement load functionality
- [ ] Create template library (NACA 0012, NACA 2412, etc.)
- [ ] Recent cases menu
- [ ] Validate loaded cases for completeness

---

### Issue 17: Solver configuration UI
**Labels:** status/backlog, type/gui, priority/high

**Description:** Create solver settings interface in the GUI.

**Settings:**
- Panel count (total and per airfoil)
- Panel distribution (uniform, cosine clustering)
- Angle of attack input
- Reynolds number
- Mach number
- Freestream velocity
- Reference dimensions (chord, span, area)
- Reference point (for moment calculation)

**Acceptance criteria:**
- [ ] Solver settings panel in GUI
- [ ] Real-time parameter updates
- [ ] Validation of input values
- [ ] Store settings with case file

---

### Issue 18: Run solver and results display
**Labels:** status/backlog, type/gui, priority/high

**Description:** Integrate solver execution and result visualization in GUI.

**Features:**
- Run solver (2D and 3D) from GUI
- Progress indicator during solve
- Display convergence status
- Show solution values (Cl, Cm, Cp min/max)
- Plot Cp distribution on airfoil from GUI
- Export results to file

**Acceptance criteria:**
- [ ] Run solver button in GUI
- [ ] Progress indicator
- [ ] Display summary results
- [ ] Plot Cp distribution from GUI
- [ ] Export results (CSV, PNG)

