import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure

from pynoodle import (
    Domain,
    Hexagonal2DCell,
    Mesh,
    Mixture,
    Monomer,
    ObliqueCell,
    Point,
    RectangularCell,
    Species,
    SquareCell,
    System,
)
from pynoodle.visualization import plot_1d, plot_2d


@pytest.fixture
def ax() -> Axes:
    return Figure().subplots()


@pytest.fixture
def system_1d(mesh_1d, lamellar_cell) -> System:
    species: list[Species] = [Point(Monomer(mid, 1.0), phi=0.5) for mid in (2, 7)]
    system = System(Domain(mesh_1d, lamellar_cell), Mixture(species))
    system.sample_fields(seed=4)
    system.update()
    return system


def test_plot_1d_defaults_to_solid_concentrations(system_1d, ax: Axes):
    concentrations = system_1d.get_concentrations()
    mesh = system_1d.mesh
    x = np.arange(mesh.size) * system_1d.cell.parameters[0] / mesh.size

    plot_1d(system_1d, ax=ax)
    for line, mid in zip(ax.lines, [2, 7], strict=True):
        assert line.get_xdata() == pytest.approx(x)
        assert line.get_ydata() == pytest.approx(concentrations[mid])
        assert line.get_linestyle() == "-"
        assert line.get_label() == f"Monomer {mid}"


def test_plot_1d_overlays_only_selected_fields(system_1d, ax: Axes):
    assert plot_1d(system_1d, include_fields=True, monomers=[7], ax=ax) is ax
    concentration, field = ax.lines
    assert concentration.get_ydata() == pytest.approx(system_1d.get_concentrations()[7])
    assert field.get_ydata() == pytest.approx(system_1d.get_fields()[7])
    assert concentration.get_linestyle() == "-"
    assert field.get_linestyle() == "--"
    assert field.get_color() == concentration.get_color()
    assert ax.get_legend_handles_labels()[1] == ["Monomer 7"]


@pytest.mark.parametrize("monomers", [[], [2, 99]])
def test_plot_1d_rejects_invalid_selection(system_1d, monomers):
    with pytest.raises(ValueError, match="monomer"):
        plot_1d(system_1d, monomers=monomers)


def test_plot_1d_rejects_2d_system(mesh_2d, diblock_polymer):
    system = System(Domain(mesh_2d, SquareCell(4.0)), Mixture([diblock_polymer]))
    with pytest.raises(ValueError, match="1D"):
        plot_1d(system)


@pytest.mark.parametrize(
    ("cell", "a", "b"),
    [
        (SquareCell(2), [2, 0], [0, 2]),
        (RectangularCell(3, 2), [3, 0], [0, 2]),
        (Hexagonal2DCell(2), [2, 0], [1, np.sqrt(3)]),
        (ObliqueCell(3, 2, 2 * np.pi / 3), [3, 0], [-1, np.sqrt(3)]),
    ],
)
def test_plot_2d_cartesian_geometry_and_periodic_edges(cell, a, b, ax: Axes):
    system = System(Domain(Mesh(8, 12), cell), Mixture([Point(Monomer(7, 1), 1)]))
    values = np.arange(96, dtype=float).reshape(8, 12) / 96
    system.set_concentration(7, values)
    plot_2d(system, 7, ax=ax)
    (image,) = ax.collections
    assert isinstance(image, QuadMesh)
    xy = np.asarray(image.get_coordinates())
    np.testing.assert_allclose(xy[1, 0], np.array(a) / 8)
    np.testing.assert_allclose(xy[0, 1], np.array(b) / 12)
    corners = [[0, 0], a, np.add(a, b), b]
    np.testing.assert_allclose(xy[[0, -1, -1, 0], [0, 0, -1, -1]], corners)
    data = image.get_array()
    assert data is not None
    np.testing.assert_allclose(data[:-1, :-1], values)
    np.testing.assert_allclose(data[-1, :-1], values[0])
    np.testing.assert_allclose(data[:, -1], data[:, 0])
    assert ax.get_aspect() == 1


def test_plot_2d_selects_one_field(mesh_2d, diblock_polymer, ax: Axes):
    system = System(Domain(mesh_2d, SquareCell(2)), Mixture([diblock_polymer]))
    system.sample_fields(seed=4)
    assert plot_2d(system, 1, field=True, ax=ax) is ax
    (image,) = ax.collections
    data = image.get_array()
    assert data is not None
    np.testing.assert_allclose(data[:-1, :-1], system.get_fields()[1])
    assert not ax.lines
    with pytest.raises(ValueError, match="monomer"):
        plot_2d(system, 99)


def test_plot_2d_rejects_1d_system(system_1d):
    with pytest.raises(ValueError, match="2D"):
        plot_2d(system_1d, 7)
