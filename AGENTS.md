# AGENTS.md

Instructions for AI agents working on the `panel-solver` aerodynamics project. Read this before touching code.

## Environment

- Host: DGX Spark, headless, hostname `spark-c5c3`, IP `10.0.0.98`. User SSHes in from a separate PC.
- Working dir: `/home/connellwc83/projects/aero/`. Repo is owned by user `connellwc83`.
- Python 3.12, no virtualenv. Install with `pip install -r requirements.txt`.
- No `pyproject.toml`, no `setup.py`, no `pytest.ini`, no `.gitignore`. The package is run in-place from the repo root via `PYTHONPATH=.` (which is implicit when running from the repo root).

## Repo layout

- `panel_solver/geometry.py` and `panel_solver/geometry/` coexist. The `panel_solver/__init__.py` uses a relative import path that computed from the module's location, making the package portable across machines.
- `panel_solver/visualization/` has `__init__.py` that exports `cp`, `streamlines`, and `downwash` submodules.

- `__pycache__/` is committed everywhere because there is no `.gitignore`. Expect noisy `git status`. Don't bother trying to scrub them in unrelated PRs; the user will have you create a `.gitignore` if/when they want it cleaned up.
- Root contains ~50 status/review markdown files (`FINAL_*.md`, `REVIEW_*.md`, `PR_*.md`, `MERGED.md`, etc.) left over from prior sessions. Ignore them. Do not create more.
- Tests live in **two** places: `test_*.py` in the repo root (17 files) and `panel_solver/solver_vlm/test_*.py` (3 files). 522 tests collected total.

## Running things

- Run tests: `python3 -m pytest` from repo root. Single file: `python3 -m pytest test_aero_gui.py -q`.
- Launch the GUI (foreground): `python3 -m uvicorn panel_solver.aero_gui.main:app --host 0.0.0.0 --port 9101`
- Launch detached so it survives shell abort: `setsid nohup python3 -m uvicorn panel_solver.aero_gui.main:app --host 0.0.0.0 --port 9101 > /tmp/aero-logs/gui.log 2>&1 < /dev/null & disown`. Plain `nohup ... &` is **not** enough — bash abort still kills the child. `setsid` + `disown` + redirected stdin is required.
- Verification suite: `bash verify/run_all.sh`.
- Docker (`deploy/run.sh`, `docker-compose.yml`) exposes port **8000**, but local non-Docker runs use **9101**. The two paths are inconsistent; ask before assuming which the user wants.

## DGXport (port registry)

- Registry file: `panel_solver/dgxport/ports.yaml`. The `aero_gui` range is `9100–9199`, GUI wants `9101`.
- The registry is persisted to disk. **If a uvicorn process is killed without running its `on_shutdown` hook (Ctrl+C in some shells, SIGKILL, parent shell exit without `disown`), the port is automatically released via signal handlers in `panel_solver/aero_gui/main.py`.**
- CLI tool available: `python3 -m panel_solver.dgxport.ports --reset` clears all allocations. Also supports `--release-port PORT`, `--show-allocated`, `--show-available`.
- `panel_solver/aero_gui/main.py` has fallback logic that allocates *any* free port if 9101 is taken.

## GUI architecture (status: scaffold, not functional)

- `panel_solver/aero_gui/main.py` mounts three routers: `/api/cases`, `/api/visualization`, `/api/solvers`.
- **All three return mock/stub data.** The endpoint comments literally say "In a real implementation, this would call the VLM solver." Solver analysis, pressure distribution, flow vectors are hardcoded responses. The VLM solvers in `panel_solver/solver_vlm/` exist but are not wired to the API.
- Load case storage is a module-level `_load_cases: Dict[str, LoadCase] = {}` in `cases.py`. **In-memory only, lost on restart, no persistence.** There is no DB and no file-backed store despite `case_files.py` work referenced in commit history.
- `panel_solver/aero_gui/static/index.js` and `styles.css` are 2-line placeholder files. All real frontend code (Three.js scene, fetch calls, event handlers) is inlined in `templates/index.html`.
- Known HTML bugs in `templates/index.html`:
  - The "Create Load Case" form (`#loadCaseForm`) is `display: none` with no JS that ever shows it. Users cannot create cases through the UI.
  - "Update Wing" button calls `/api/visualization/wing` with no params, ignoring all the wing geometry inputs in the sidebar.
  - Three.js is loaded from CDN; `OrbitControls.js` is loaded as a non-module script from `examples/js/` which **no longer exists in three@0.160**. Controls will fail silently.

## Access pattern (headless DGX)

The user works from a PC SSHed into the DGX. To reach the GUI in a browser they need port forwarding **set up from their PC side**:

```
ssh -L 9101:localhost:9101 connellwc83@spark-c5c3
```

Then `http://localhost:9101` in their PC browser. You cannot establish this tunnel from inside the DGX shell. If they report "connection refused", the tunnel is not up — don't restart the server.

## Workflow conventions

- Gitea is local at `http://localhost:3000`. Token + project config in `.gitea-mcp.json`. Repo: `connellwc83/panel-solver`.
- Branch naming used in history: `issue-{N}-{slug}` (e.g. `issue-39-deploy-verify`).
- Commit message style is inconsistent; recent commits use `Issue #N: <title>` or `#N: <description>`.
- The user runs three roles: orchestrator (issue mgmt only), coder (writes code, opens PRs), reviewer (approves PRs). Orchestrator must not write code itself.
- Existing instruction files: `PORTS.md` (port registry doc, partially stale — claims port 9100 for GUI but code uses 9101), `PERFORMANCE.md`, `ISSUES.md`, `docs/deployment.md`.

## What is actually working vs. claimed

Verified working: pytest suite (522 tests collect, `test_aero_gui.py` 30/30 pass), GUI serves HTML on port 9101, health endpoint returns 200, port registry library with CLI tools, signal handlers for graceful shutdown, VLM solver modules import cleanly, relative path imports for portability.

Verified broken or stubbed: load case creation UI flow, wing parameter pass-through to backend, all `/api/solvers/analyze` results (hardcoded mock), pressure/flow visualization endpoints (mock), load case persistence (memory only), Three.js OrbitControls (wrong CDN path).

When the user asks "is X done", default to skepticism and grep for `# In a real implementation` or `# mock` before answering yes.
