# FlowAnalysisToolkit

FlowAnalysisToolkit is a Python toolkit for reconstructing relative pressure from measured velocities on masked 2D and 3D grids. It uses the flow momentum equation directly and requires no model training or pretrained weights. It estimates the pressure gradient with finite differences and integrates it using least squares or a pressure Poisson equation. You can use the numerical operators independently or weight the reconstruction by measurement reliability.

The tutorial notebooks show how to check the reconstruction against analytic solutions and CFD ground truth, and how measurement noise and spatial resolution affect pressure estimates.

![MRI speed, ordinary and weighted least-squares pressure on an aortic slice, and pressure-drop curves over one cardiac cycle](assets/raclette-pressure-cycle.gif)

The maps show MRI speed and inlet-relative pressure on one slice through the 3D reconstruction. Ordinary least squares (OLS) and weighted least squares (WLS) share a pressure scale. The moving dots compare their pressure drops with CFD ground truth. [Chapter 3](notebooks/03_wls_pressure.ipynb) shows how weighting by squared distance from the wall changes the result. Animation derived from the [RACLETTE dataset](https://doi.org/10.3929/ethz-c-000799752) by Pietro Dirix, Stefano Buoso, and Sebastian Kozerke ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).

## Tutorial notebooks

The three chapters follow one question from a flow with a known solution to an aortic MRI dataset: how accurately can we recover pressure from velocity, and when does weighting the measurements help?

1. **[Pressure reconstruction from velocity](notebooks/01_pressure_reconstruction.ipynb).** Compute the pressure gradient from the momentum equation, then integrate it using least squares or the pressure Poisson equation. Check both steps against analytic solutions for a pulsatile Womersley pipe flow and a decaying Taylor–Green vortex.
2. **[Pressure reconstruction on RACLETTE synthetic aortic 4D Flow MRI](notebooks/02_raclette_pressure.ipynb).** Reconstruct aortic pressure from MRI velocity and compare the pressure maps and inlet-to-outlet pressure drop with CFD ground truth over a cardiac cycle. Explore how near-wall partial-volume effects and spatial and temporal resolution affect the result.
3. **[Weighted least-squares (WLS) pressure reconstruction](notebooks/03_wls_pressure.ipynb).** Compare ordinary and weighted least squares on a vortex ring with more noise in one half than the other. Use velocity divergence to estimate which pressure gradients are reliable. Then revisit the Chapter 2 aorta and test a different weighting rule based on distance from the vessel wall.

Chapter 1 and Part 1 of Chapter 3 generate their own data. For Chapter 2 and Part 2 of Chapter 3, download the [RACLETTE dataset](https://doi.org/10.3929/ethz-c-000799752) and set `RACLETTE_ROOT` in each notebook to the `7p_2Venc` directory.

## Quickstart

From the repository root on macOS or Linux, run the following commands. For Windows setup, see [INSTALL.md](INSTALL.md). The numerical examples were tested with Python 3.14.6.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab notebooks/01_pressure_reconstruction.ipynb
```

Select the Python kernel for the environment you just created and choose **Run → Run All Cells**. In the pipe example, look at the inlet-to-outlet pressure drop over one cycle. At the first frame the analytic difference is −14.40 Pa and the reconstructed difference is about −14.34 Pa. The negative sign means the outlet pressure is higher at that instant.

## Use the solver in Python

For a small numerical check, reconstruct steady flow in a 4 cm pipe. The analytic inlet-to-outlet pressure drop is **1.60 Pa**. From the repository root, start Python with `PYTHONPATH=src python` (in PowerShell, set `$env:PYTHONPATH = "src"` before starting Python).

```python
import numpy as np

from utilities.pressure_solver import solve_pressure_field
from utilities.reference_point import ReferencePoint
from utilities.synthetic_flow_field import poiseuille_pipe_flow_3d

grid, mask, u, v, w, exact, rho, mu = poiseuille_pipe_flow_3d(nx=21, ny=21, nz=11)
U, V, W = (np.stack([component, component]) for component in (u, v, w))
j, i = grid.ny // 2, grid.nx // 2
pressure = solve_pressure_field(
    grid, U, V, W=W, mask=mask, nu=mu / rho, rho=rho, dt=1.0,
    reference=ReferencePoint((j, i, 0), 0.0), solver_method="splu",
)
drop = pressure[0, j, i, 0] - pressure[0, j, i, -1]
print(f"Reconstructed: {drop:.3f} Pa; analytic: {exact[j, i, 0] - exact[j, i, -1]:.3f} Pa")
```

Expected output: `Reconstructed: 1.596 Pa; analytic: 1.600 Pa`. The two identical velocity frames represent steady flow. The reference sets the inlet center to 0 Pa. For your own data, supply velocity components in m/s with shape `(nt, ny, nx, nz)`, grid spacing in meters, frame spacing in seconds, and a reference pressure in Pa.

## Interactive RACLETTE viewer

The [interactive volume viewer example](examples/view_raclette.py) shows the MRI, reconstruction, ground truth, and pressure error. Run `python examples/view_raclette.py --root /path/to/7p_2Venc --subject 1`, pointing `--root` at the directory containing `VirtualSubject_n001`.

## Citing the methods

If you use the velocity-error-based weighted least-squares pressure reconstruction method demonstrated in Chapter 3, please cite the original paper:

Zhang J, Brindise MC, Rothenberger S, Schnell S, Markl M, Saloner D, Rayz VL, Vlachos PP. [4D Flow MRI Pressure Estimation Using Velocity Measurement-Error-Based Weighted Least-Squares](https://doi.org/10.1109/TMI.2019.2954697). *IEEE Transactions on Medical Imaging*. 2020;39(5):1668–1680.

## License and data credits

Original toolkit code is available under the [MIT License](LICENSE). The [RACLETTE dataset](https://doi.org/10.3929/ethz-c-000799752) by Pietro Dirix, Stefano Buoso, and Sebastian Kozerke (ETH Zurich) is distributed separately under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Tutorials 02 and 03 identify the figures derived from it and describe their processing. If you use those data, cite the dataset and the [RACLETTE paper](https://doi.org/10.1007/978-3-031-73281-2_15).
