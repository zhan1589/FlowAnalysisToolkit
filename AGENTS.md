# Repository Guidelines

## Project Structure & Module Organization

FlowAnalysisToolkit is a Python/NumPy/SciPy toolkit for flow analysis and pressure reconstruction on masked structured grids.

- `src/utilities/`: grid geometry, finite differences, sparse solvers, pressure reconstruction, and error metrics.
- `src/datahandler/`: `FlowSeries` containers and RACLETTE dataset loaders.
- `src/visualization/`: PyVista volume viewing and overlays.
- `tests/`: pytest tests and synthetic fixtures; `test_utils.py` provides shared field generators.
- `notebooks/`: numbered pressure-reconstruction tutorials. `scripts/` contains installation helpers.
- `examples/view_raclette.py`: command-line pressure reconstruction and comparison viewer.

## Build, Test, and Development Commands

Run from the repository root, preferably in an activated virtual environment:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m pytest -q tests
PYTHONPATH=src python -m pytest -q tests/test_grid.py
PYTHONPATH=src jupyter lab
python examples/view_raclette.py --root /path/to/7p_2Venc --subject 1
```

These install dependencies, run the full suite or one module, open tutorials, and launch the dataset viewer. `bash scripts/install.sh` is an installation shortcut; Windows alternatives are documented in `INSTALL.md`. In PowerShell, set `$env:PYTHONPATH="src"` before running tests. There is no build step or packaging configuration; import `utilities`, `datahandler`, and `visualization` directly, without a `src.` prefix.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` for modules/functions/variables, `PascalCase` for classes, and uppercase constants. Follow nearby code; no formatter or linter is configured. Document array shapes, units, and numerical assumptions in docstrings. Validate public inputs with explicit exceptions such as `ValueError`.

Preserve spatial ordering `(ny, nx, nz)`, series ordering `(nt, ny, nx, nz)`, and index tuples `(j, i, k)`. Canonical 2D arrays retain a trailing singleton axis. Keep grid geometry separate from masks.

## Testing Guidelines

Name modules `test_<module>.py` and functions `test_<behavior>`. Add regression tests for fixes using synthetic fields and explicit numerical tolerances. Cover relevant 2D/3D cases, masks, boundaries, and solver variants. Optional-dependency tests use `pytest.importorskip`; review skips before reporting validation. No coverage threshold is configured.

## Commit & Pull Request Guidelines

Use concise imperative subjects matching history, such as `Accept bare 2D shapes in the series functions`. Reference review items or issues when applicable. PRs should explain the behavior change, numerical implications, and validation commands/results. Include screenshots for viewer changes and update affected tutorials or docstrings. Keep downloaded RACLETTE data out of commits; use synthetic fixtures.
