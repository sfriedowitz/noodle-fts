from datetime import timedelta

import numpy as np
import pytest

from pynoodle import CellUpdater, Domain, EulerFieldUpdater, Mixture, System
from pynoodle.simulation import SCFT, SCFTOptions, SCFTState


class TestSCFTOptions:
    def test_defaults(self):
        options = SCFTOptions()
        assert options.field_step_size == 0.1
        assert options.cell_step_size == 0.01
        assert options.variable_cell is False
        assert options.field_tolerance == 1e-4
        assert options.max_iterations == 1000

    def test_custom_options(self):
        options = SCFTOptions(
            field_step_size=0.05,
            variable_cell=True,
            max_iterations=500,
        )
        assert options.field_step_size == 0.05
        assert options.variable_cell is True
        assert options.max_iterations == 500


class TestSCFTState:
    def test_is_nan_detection(self):
        state = SCFTState(
            step=0,
            elapsed=timedelta(seconds=0),
            options=SCFTOptions(),
            field_error=float("nan"),
            stress_error=0.0,
            free_energy=0.0,
            free_energy_bulk=0.0,
        )
        assert state.is_nan is True

        state_valid = SCFTState(
            step=0,
            elapsed=timedelta(seconds=0),
            options=SCFTOptions(),
            field_error=1.0,
            stress_error=0.0,
            free_energy=0.0,
            free_energy_bulk=0.0,
        )
        assert state_valid.is_nan is False


class TestSCFT:
    @pytest.fixture
    def simple_system(self, mesh_1d, lamellar_cell, diblock_polymer):
        mixture = Mixture([diblock_polymer])
        mixture.set_interaction(0, 1, 0.5)
        system = System(Domain(mesh_1d, lamellar_cell), mixture)
        system.sample_fields(scale=0.01, seed=42)
        return system

    def test_initialization(self, simple_system):
        solver = SCFT(simple_system)
        assert solver.system is simple_system
        assert solver.options.field_step_size == 0.1
        assert isinstance(solver.field_updater, EulerFieldUpdater)
        assert solver.cell_updater is None

    def test_initialization_with_variable_cell(self, simple_system):
        options = SCFTOptions(variable_cell=True)
        solver = SCFT(simple_system, options=options)
        assert solver.cell_updater is not None

    def test_run_few_iterations(self, simple_system):
        options = SCFTOptions(max_iterations=5)
        solver = SCFT(simple_system, options=options)
        state = solver.run(show_progress=False)

        assert isinstance(state, SCFTState)
        assert state.step <= 5
        assert not state.is_nan

    def test_convergence_detection(self, simple_system):
        options = SCFTOptions(field_tolerance=1e-2, max_iterations=100)
        solver = SCFT(simple_system, options=options)
        state = solver.run(show_progress=False)

        if state.is_converged:
            assert state.field_error <= options.field_tolerance

    @pytest.mark.parametrize("variable_cell", [False, True])
    def test_final_stress_matches_full_update(self, simple_system, variable_cell):
        options = SCFTOptions(variable_cell=variable_cell, max_iterations=3, field_tolerance=0.0)
        state = SCFT(simple_system, options=options).run(show_progress=False)
        stress = simple_system.get_stress()
        assert state.stress_error == pytest.approx(np.linalg.norm(stress), abs=1e-12)
        simple_system.update()
        assert state.stress_error == pytest.approx(simple_system.get_stress_error(), abs=1e-12)
        assert stress == pytest.approx(simple_system.get_stress(), abs=1e-12)

    def test_split_field_and_stress_updates(self, simple_system):
        system = simple_system
        original = system.get_stress()
        for i, field in system.get_fields().items():
            system.set_field(i, 2.0 * field)
        system.update_fields()
        assert system.get_stress() == pytest.approx(original)
        system.update_stress()
        refreshed = system.get_stress()
        assert refreshed != pytest.approx(original)
        system.update()
        assert system.get_stress() == pytest.approx(refreshed)

    def test_euler_step_uses_initial_diblock_residuals(self, simple_system):
        system = simple_system
        system.update()
        fields = system.get_fields()
        concentrations = system.get_concentrations()
        potentials = {0: 0.5 * concentrations[1], 1: 0.5 * concentrations[0]}
        pressure = (
            sum(concentrations.values()) - 1 + sum(fields.values()) - sum(potentials.values())
        ) / 2

        updater = EulerFieldUpdater(0.05)
        updater.step(system)
        for i, field in system.get_fields().items():
            residual = pressure + potentials[i] - fields[i]
            expected = fields[i] + updater.step_size * residual
            np.testing.assert_allclose(field, expected - expected.mean(), atol=1e-14)

    @pytest.mark.parametrize("updater", [EulerFieldUpdater(0.05), CellUpdater(1.0)])
    def test_updaters_refresh_residuals_and_stress(self, simple_system, updater):
        updater.step(simple_system)
        error = simple_system.get_field_error()
        stress = simple_system.get_stress()
        simple_system.update()
        assert error == pytest.approx(simple_system.get_field_error(), abs=1e-12)
        assert stress == pytest.approx(simple_system.get_stress(), abs=1e-12)
