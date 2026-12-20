from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from tqdm import tqdm

from pynoodle import CellUpdater, EulerFieldUpdater, System


@dataclass
class SCFTOptions:
    """Configuration options for SCFT solver.

    Attributes:
        field_step_size: Step size for field updates (default: 0.1)
        cell_step_size: Step size for cell parameter updates (default: 0.01)
        cell_update_interval: Number of iterations between cell updates (default: 1)
        variable_cell: Whether to enable variable cell optimization (default: False)
        field_tolerance: Convergence tolerance for field error (default: 1e-4)
        stress_tolerance: Convergence tolerance for stress error (default: 1e-3)
        max_iterations: Maximum number of SCFT iterations (default: 1000)
    """

    field_step_size: float = 0.1
    cell_step_size: float = 0.01
    cell_update_interval: int = 1
    variable_cell: bool = False
    field_tolerance: float = 1e-4
    stress_tolerance: float = 1e-3
    max_iterations: int = 1000


@dataclass
class SCFTState:
    """State information from SCFT iteration.

    Attributes:
        step: Current iteration number
        elapsed: Time elapsed since start
        options: Solver options used to evaluate convergence
        field_error: Current field error
        stress_error: Frobenius norm of the stress tensor
        free_energy: Current free energy
        free_energy_bulk: Current bulk free energy
    """

    step: int
    elapsed: timedelta
    options: SCFTOptions
    field_error: float
    stress_error: float
    free_energy: float
    free_energy_bulk: float

    @property
    def is_nan(self) -> bool:
        """Check if any state values are NaN."""
        return bool(
            np.any(
                np.isnan(
                    [self.field_error, self.stress_error, self.free_energy, self.free_energy_bulk]
                )
            )
        )

    @property
    def fields_converged(self) -> bool:
        """Check if the fields have converged based on the field error and tolerance."""
        return self.field_error < self.options.field_tolerance

    @property
    def stress_converged(self) -> bool:
        """Check if the stress has converged based on the stress error and tolerance."""
        return self.stress_error < self.options.stress_tolerance

    @property
    def is_converged(self) -> bool:
        """Check if both fields and stress have converged."""
        return self.fields_converged and self.stress_converged


class SCFT:
    """Self-consistent field theory (SCFT) solver.

    This class manages the SCFT iteration process, including field updates
    and optional variable cell optimization. It creates and manages the
    necessary updaters internally based on the provided options.

    Each field step refreshes the full system. Variable-cell runs
    also refresh the system after moving the cell.

    Args:
        system: The polymer system to solve
        options: Configuration options (uses defaults if not provided)

    Example:
        >>> from pynoodle import Domain, Mixture
        >>> mixture = Mixture(species)
        >>> mixture.set_interaction(0, 1, 0.25)
        >>> system = System(Domain(mesh, cell), mixture)
        >>> options = SCFTOptions(
        ...     field_step_size=0.1,
        ...     cell_step_size=0.1,
        ...     variable_cell=True,
        ...     max_iterations=500
        ... )
        >>> solver = SCFT(system, options)
        >>> result = solver.run()
    """

    def __init__(
        self,
        system: System,
        *,
        options: SCFTOptions | None = None,
    ) -> None:
        """Initialize SCFT solver.

        Args:
            system: The polymer system to solve
            options: Configuration options (uses defaults if not provided)
        """
        self.system: System = system
        self.options: SCFTOptions = options or SCFTOptions()

        # Create field updater
        self.field_updater = EulerFieldUpdater(self.options.field_step_size)

        # Create cell updater if enabled
        self.cell_updater: CellUpdater | None = (
            CellUpdater(self.options.cell_step_size) if self.options.variable_cell else None
        )

    def run(self, *, show_progress: bool = True) -> SCFTState:
        """Run SCFT iterations until convergence or maximum iterations.

        Args:
            show_progress: Whether to display progress bar (default: True)

        Returns:
            SCFTState containing final iteration information

        Raises:
            RuntimeError: If system state contains NaN values during iteration
        """
        start = datetime.now()
        iterator = range(self.options.max_iterations)
        pbar = tqdm(iterator, desc="SCFT") if show_progress else iterator

        self.system.update_fields()
        for step in pbar:
            state = self._get_state(start, step)

            if show_progress:
                postfix = {"f": state.free_energy, "field_err": state.field_error}
                if self.options.variable_cell:
                    postfix["stress_err"] = state.stress_error
                pbar.set_postfix(postfix)  # type: ignore

            if state.is_nan:
                raise RuntimeError("System state contains NaN values -- breaking.")

            if state.is_converged:
                return state

            self.field_updater.step(self.system)
            if (
                self.cell_updater is not None
                and step % self.options.cell_update_interval == 0
                and not state.stress_converged
            ):
                self.cell_updater.step(self.system)

        return self._get_state(start, self.options.max_iterations)

    def _get_state(self, start: datetime, step: int) -> SCFTState:
        """Get current state of the SCFT iteration."""
        elapsed = datetime.now() - start
        field_error = self.system.get_field_error()
        stress_error = self.system.get_stress_error()
        return SCFTState(
            step=step,
            elapsed=elapsed,
            options=self.options,
            field_error=field_error,
            stress_error=stress_error,
            free_energy=self.system.get_free_energy(),
            free_energy_bulk=self.system.get_free_energy_bulk(),
        )
