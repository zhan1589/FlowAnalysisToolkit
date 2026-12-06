from utilities.grid import Grid
import numpy as np


def create_linear_field(grid: Grid, cx, cy, cz):
    x = np.arange(grid.nx) * grid.dx
    y = np.arange(grid.ny) * grid.dy
    z = np.arange(grid.nz) * grid.dz
    X, Y, Z = np.meshgrid(x, y, z, indexing="xy")
    return cx * X + cy * Y + cz * Z


def create_quadratic_field(grid: Grid, cx, cy, cz):
    x = np.arange(grid.nx) * grid.dx
    y = np.arange(grid.ny) * grid.dy
    z = np.arange(grid.nz) * grid.dz
    X, Y, Z = np.meshgrid(x, y, z, indexing="xy")
    return cx * X**2 + cy * Y**2 + cz * Z**2
