import numpy as np
from numpy.typing import NDArray

class Monomer:
    """A monomer type with an ID and volume per repeat unit."""

    def __init__(self, id: int, volume: float) -> None: ...
    @property
    def id(self) -> int:
        """Unique identifier for this monomer type."""
        ...
    @property
    def volume(self) -> float:
        """Volume occupied by one repeat unit."""
        ...

class Block:
    """A polymer block composed of repeated monomer units."""

    def __init__(self, monomer: Monomer, repeat_units: int, segment_length: float) -> None: ...
    @property
    def monomer(self) -> Monomer:
        """The monomer type for this block."""
        ...
    @property
    def repeat_units(self) -> int:
        """Number of monomer repeat units."""
        ...
    @property
    def segment_length(self) -> float:
        """Statistical segment length per repeat unit."""
        ...

class Species:
    """Base class for molecular species (Point or Polymer)."""

    @property
    def phi(self) -> float:
        """Volume fraction of this species."""
        ...
    @property
    def volume(self) -> float:
        """Total volume of one molecule of this species."""
        ...
    @property
    def monomers(self) -> list[Monomer]:
        """Return a list of monomers in this species."""
        ...
    def monomer_fraction(self, id: int) -> float:
        """Fraction of the molecular volume occupied by the given monomer ID."""
        ...

class Point(Species):
    """A point-like species (non-polymeric)."""

    def __init__(self, monomer: Monomer, phi: float) -> None: ...

class Polymer(Species):
    """A polymeric species composed of one or more blocks."""

    def __init__(self, blocks: list[Block], contour_steps: int, phi: float) -> None: ...
    @property
    def blocks(self) -> list[Block]:
        """List of polymer blocks."""
        ...

class Mesh:
    """Spatial discretization mesh."""

    def __init__(self, *dimensions: int) -> None: ...
    @property
    def ndim(self) -> int:
        """Number of spatial dimensions."""
        ...
    @property
    def size(self) -> int:
        """Total number of grid points."""
        ...
    @property
    def dimensions(self) -> list[int]:
        """Grid dimensions in each direction."""
        ...

class UnitCell:
    """Base class for unit cell geometries."""

    @property
    def ndim(self) -> int:
        """Number of spatial dimensions."""
        ...
    @property
    def volume(self) -> float:
        """Unit cell volume."""
        ...
    @property
    def parameters(self) -> NDArray[np.float64]:
        """Cell parameters (lattice constants)."""
        ...
    @property
    def shape(self) -> NDArray[np.float64]:
        """Shape matrix defining unit cell geometry."""
        ...
    @property
    def metric(self) -> NDArray[np.float64]:
        """Metric tensor."""
        ...

class LamellarCell(UnitCell):
    """1D lamellar unit cell."""

    def __init__(self, a: float) -> None: ...

class SquareCell(UnitCell):
    """2D square unit cell."""

    def __init__(self, a: float) -> None: ...

class RectangularCell(UnitCell):
    """2D rectangular unit cell."""

    def __init__(self, a: float, b: float) -> None: ...

class Hexagonal2DCell(UnitCell):
    """2D hexagonal unit cell."""

    def __init__(self, a: float) -> None: ...

class ObliqueCell(UnitCell):
    """2D oblique unit cell."""

    def __init__(self, a: float, b: float, gamma: float) -> None: ...

class CubicCell(UnitCell):
    """3D cubic unit cell."""

    def __init__(self, a: float) -> None: ...

class TetragonalCell(UnitCell):
    """3D tetragonal unit cell."""

    def __init__(self, a: float, c: float) -> None: ...

class OrthorhombicCell(UnitCell):
    """3D orthorhombic unit cell."""

    def __init__(self, a: float, b: float, c: float) -> None: ...

class RhombohedralCell(UnitCell):
    """3D rhombohedral unit cell."""

    def __init__(self, a: float, alpha: float) -> None: ...

class Hexagonal3DCell(UnitCell):
    """3D hexagonal unit cell."""

    def __init__(self, a: float, c: float) -> None: ...

class MonoclinicCell(UnitCell):
    """3D monoclinic unit cell."""

    def __init__(self, a: float, b: float, c: float, beta: float) -> None: ...

class TriclinicCell(UnitCell):
    """3D triclinic unit cell."""

    def __init__(
        self,
        a: float,
        b: float,
        c: float,
        alpha: float,
        beta: float,
        gamma: float,
    ) -> None: ...

class Domain:
    """A mesh and a unit cell with matching dimensions."""

    def __init__(self, mesh: Mesh, cell: UnitCell) -> None: ...
    @property
    def mesh(self) -> Mesh: ...
    @property
    def cell(self) -> UnitCell: ...
    @property
    def ndim(self) -> int: ...

class Interaction:
    """Symmetric Flory-Huggins interactions indexed by monomer ID."""

    def __init__(self) -> None: ...
    def set_chi(self, i: int, j: int, chi: float) -> None: ...
    @property
    def pairs(self) -> dict[tuple[int, int], float]:
        """Copy of the interaction parameters in both pair orders."""
        ...

class Mixture:
    """Species and a copy of their optional pair interactions."""

    def __init__(self, species: list[Species], interaction: Interaction | None = None) -> None: ...
    def set_interaction(self, i: int, j: int, chi: float) -> None:
        """Set the Flory-Huggins parameter for both pair orders."""
        ...
    @property
    def species(self) -> list[Species]: ...
    @property
    def monomers(self) -> dict[int, Monomer]: ...
    @property
    def monomer_fractions(self) -> dict[int, float]: ...
    @property
    def pairs(self) -> dict[tuple[int, int], float]: ...

class System:
    """A simulation with independent copies of its domain and mixture."""

    def __init__(self, domain: Domain, mixture: Mixture) -> None: ...
    @property
    def domain(self) -> Domain:
        """Snapshot of the current mesh and cell."""
        ...
    @property
    def mixture(self) -> Mixture:
        """Copy of the configured mixture."""
        ...
    @property
    def nmonomer(self) -> int:
        """Number of distinct monomer types."""
        ...
    @property
    def nspecies(self) -> int:
        """Number of molecular species."""
        ...
    @property
    def mesh(self) -> Mesh:
        """Spatial discretization mesh."""
        ...
    @property
    def cell(self) -> UnitCell:
        """Unit cell geometry."""
        ...
    def free_energy(self) -> float:
        """Calculate total free energy."""
        ...
    def free_energy_bulk(self) -> float:
        """Calculate bulk free energy."""
        ...
    def field_error(self) -> float:
        """Calculate field error (L2 norm of field residuals)."""
        ...
    def stress_error(self) -> float:
        """Calculate the Frobenius norm of the stress tensor."""
        ...
    def fields(self) -> dict[int, NDArray[np.float64]]:
        """Return copies of the fields indexed by monomer ID."""
        ...
    def concentrations(self) -> dict[int, NDArray[np.float64]]:
        """Return copies of the concentrations indexed by monomer ID."""
        ...
    def stress(self) -> NDArray[np.float64]:
        """Return a copy of the stress tensor."""
        ...
    def update(self) -> None:
        """Refresh concentrations, residuals, and stress after assigning fields."""
        ...
    def update_fields(self) -> None:
        """Refresh concentrations and residuals without recomputing stress."""
        ...
    def update_stress(self) -> None:
        """Recompute stress from the most recent propagators."""
        ...
    def set_field(self, id: int, field: NDArray[np.float64]) -> None:
        """Set field for a specific monomer."""
        ...
    def set_concentration(self, id: int, concentration: NDArray[np.float64]) -> None:
        """Set concentration field for a specific monomer."""
        ...
    def sample_fields(self, *, scale: float = 0.01, seed: int | None = None) -> None:
        """Sample fields from normal distribution."""
        ...

class EulerFieldUpdater:
    """Updates SCFT fields using explicit Euler."""

    def __init__(self, step_size: float) -> None: ...
    @property
    def step_size(self) -> float:
        """Step size for field updates."""
        ...
    def step(self, system: System) -> None:
        """Advance the fields by explicit Euler, then refresh residuals and stress."""
        ...

class CellUpdater:
    """Updates unit cell parameters based on stress."""

    def __init__(self, step_size: float) -> None: ...
    @property
    def step_size(self) -> float:
        """Step size for cell parameter updates."""
        ...
    def step(self, system: System) -> None:
        """Compute stress, move the cell, then refresh residuals and stress."""
        ...
