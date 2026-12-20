import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from mpl_toolkits.axes_grid1 import make_axes_locatable

from pynoodle import System


def plot_1d(
    system: System,
    *,
    include_fields: bool = False,
    monomers: list[int] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot 1D concentrations, optionally overlaying fields as matching dashed lines.

    Pass monomer IDs in the desired legend order. By default, plot all IDs in sorted order.
    """
    mesh = system.mesh
    if mesh.ndim != 1:
        raise ValueError("plot_1d requires a 1D system.")

    concentrations = system.get_concentrations()
    ids = sorted(concentrations) if monomers is None else list(dict.fromkeys(monomers))
    if not ids:
        raise ValueError("Select at least one monomer.")
    for mid in ids:
        if mid not in concentrations:
            raise ValueError(f"Unknown monomer ID {mid}.")

    fields = system.get_fields() if include_fields else None
    if ax is None:
        _, ax = plt.subplots(layout="constrained")

    length = system.cell.parameters[0]
    x = np.linspace(0, length, mesh.size, endpoint=False)

    for mid in ids:
        (line,) = ax.plot(x, concentrations[mid], "-", label=f"Monomer {mid}", linewidth=2)
        if fields is not None:
            ax.plot(x, fields[mid], "--", color=line.get_color(), linewidth=2)

    ax.set(xlabel="x", ylabel="Concentration / Field" if include_fields else "Concentration")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    return ax


def plot_2d(
    system: System,
    monomer: int,
    *,
    field: bool = False,
    cmap: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot one monomer's concentration or, with field=True, its field on Cartesian axes."""
    if system.mesh.ndim != 2:
        raise ValueError("plot_2d requires a 2D system.")

    profiles = system.get_fields() if field else system.get_concentrations()
    if monomer not in profiles:
        raise ValueError(f"Unknown monomer ID {monomer}.")

    # Close the periodic mesh at fractional coordinate 1 along each lattice vector.
    values = np.pad(profiles[monomer], ((0, 1), (0, 1)), mode="wrap")
    u, v = (np.linspace(0, 1, n) for n in values.shape)
    a, b = system.cell.shape.T
    x = a[0] * u[:, None] + b[0] * v[None, :]
    y = a[1] * u[:, None] + b[1] * v[None, :]

    if ax is None:
        _, ax = plt.subplots(layout="constrained")

    if cmap is None:
        cmap = "coolwarm" if field else "viridis"
    image = ax.pcolormesh(x, y, values, shading="gouraud", cmap=cmap)

    ax.set(xlabel="x", ylabel="y", aspect="equal", title=f"Monomer {monomer}")
    colorbar_ax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.15)
    ax.figure.colorbar(image, cax=colorbar_ax, label="Field" if field else "Concentration")
    return ax
