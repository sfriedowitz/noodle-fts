use ndarray_rand::rand_distr::Normal;
use numpy::{PyReadonlyArrayDyn, ToPyArray};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use rand::{SeedableRng, rngs::SmallRng};

use super::{
    domain::{PyMesh, PyUnitCell},
    model::PySpecies,
};
use crate::{impl_py_conversions, system::System};

#[pyclass(name = "System", module = "pynoodle._core")]
pub struct PySystem(pub(super) System);

impl_py_conversions!(System, PySystem);

#[pymethods]
impl PySystem {
    #[new]
    fn __new__(mesh: PyMesh, cell: PyUnitCell, species: Vec<PySpecies>) -> PyResult<Self> {
        let system = System::new(
            mesh.into(),
            cell.into(),
            species.into_iter().map(|s| s.into()).collect(),
        )?;
        Ok(Self(system))
    }

    fn __repr__(&self) -> String {
        let nmonomer = self.0.nmonomer();
        let nspecies = self.0.nspecies();
        format!("System(monomers={nmonomer}, species={nspecies})")
    }

    #[getter]
    fn nmonomer(&self) -> usize {
        self.0.nmonomer()
    }

    #[getter]
    fn nspecies(&self) -> usize {
        self.0.nspecies()
    }

    #[getter]
    fn mesh(&self) -> PyMesh {
        self.0.domain().mesh().into()
    }

    #[getter]
    fn cell(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let py_cell: PyUnitCell = self.0.domain().cell().clone().into();
        py_cell.into_subclass(py)
    }

    fn get_free_energy(&self) -> f64 {
        self.0.free_energy()
    }

    fn get_free_energy_bulk(&self) -> f64 {
        self.0.free_energy_bulk()
    }

    fn get_field_error(&self) -> f64 {
        self.0.field_error()
    }

    fn get_stress_error(&self) -> f64 {
        self.0.stress_error()
    }

    fn set_interaction(&mut self, i: usize, j: usize, chi: f64) {
        self.0.interaction_mut().set_chi(i, j, chi)
    }

    fn get_fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (id, field) in self.0.fields().iter() {
            dict.set_item(id, field.to_pyarray(py))?;
        }
        Ok(dict)
    }

    fn get_concentrations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (id, conc) in self.0.concentrations().iter() {
            dict.set_item(id, conc.to_pyarray(py))?;
        }
        Ok(dict)
    }

    fn get_stress<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.0.stress().to_pyarray(py)
    }

    /// Refresh concentrations, residuals, and stress after assigning fields.
    fn update(&mut self) {
        self.0.update();
    }

    /// Refresh concentrations and residuals without recomputing stress.
    fn update_fields(&mut self) {
        self.0.update_fields();
    }

    /// Recompute stress from the most recent propagators.
    fn update_stress(&mut self) {
        self.0.update_stress();
    }

    fn set_field(&mut self, id: usize, field: PyReadonlyArrayDyn<'_, f64>) -> PyResult<()> {
        let fview = field.as_array();
        self.0.assign_field(id, fview)?;
        Ok(())
    }

    fn set_concentration(&mut self, id: usize, concentration: PyReadonlyArrayDyn<'_, f64>) -> PyResult<()> {
        let cview = concentration.as_array();
        self.0.assign_concentration(id, cview)?;
        Ok(())
    }

    #[pyo3(signature = (*, scale=0.01, seed=None))]
    fn sample_fields(&mut self, scale: f64, seed: Option<u64>) -> PyResult<()> {
        if let Ok(distr) = Normal::new(0.0, scale) {
            let mut rng = seed
                .map(SmallRng::seed_from_u64)
                .unwrap_or_else(SmallRng::from_os_rng);
            self.0.sample_fields(&distr, &mut rng);
            Ok(())
        } else {
            Err(PyValueError::new_err(format!("invalid scale parameter: {scale}")))
        }
    }
}
