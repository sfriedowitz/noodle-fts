use ndarray_rand::rand_distr::Normal;
use numpy::{PyReadonlyArrayDyn, ToPyArray};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use rand::{SeedableRng, rngs::SmallRng};

use super::{
    chem::PySpecies,
    domain::{PyMesh, PyUnitCell},
    error::ToPyResult,
};
use crate::{
    impl_py_conversions,
    system::{CellUpdater, FieldUpdater, System, SystemUpdater},
};

#[pyclass(name = "System", module = "pynoodle._core")]
pub struct PySystem(System);

impl_py_conversions!(System, PySystem);

#[pymethods]
impl PySystem {
    #[new]
    fn __new__(mesh: PyMesh, cell: PyUnitCell, species: Vec<PySpecies>) -> PyResult<Self> {
        let system = System::new(
            mesh.into(),
            cell.into(),
            species.into_iter().map(|s| s.into()).collect(),
        );
        let system = ToPyResult(system).into_py()?;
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

    fn set_field(&mut self, id: usize, field: PyReadonlyArrayDyn<'_, f64>) -> PyResult<()> {
        let fview = field.as_array();
        ToPyResult(self.0.assign_field(id, fview)).into_py()
    }

    fn set_concentration(&mut self, id: usize, concentration: PyReadonlyArrayDyn<'_, f64>) -> PyResult<()> {
        let cview = concentration.as_array();
        ToPyResult(self.0.assign_concentration(id, cview)).into_py()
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

#[pyclass(name = "FieldUpdater", module = "pynoodle._core")]
pub struct PyFieldUpdater(FieldUpdater);

impl_py_conversions!(FieldUpdater, PyFieldUpdater);

#[pymethods]
impl PyFieldUpdater {
    #[new]
    fn __new__(system: PyRef<'_, PySystem>, step_size: f64) -> Self {
        let updater = FieldUpdater::new(&system.0, step_size);
        Self(updater)
    }

    fn __repr__(&self) -> String {
        let step_size = self.0.step_size();
        format!("FieldUpdater(step_size={step_size:.3})")
    }

    #[getter]
    fn step_size(&self) -> f64 {
        self.0.step_size()
    }

    fn step(&mut self, system: &Bound<'_, PySystem>) -> PyResult<()> {
        let system = &mut system.borrow_mut().0;
        ToPyResult(self.0.step(system)).into_py()
    }
}

#[pyclass(name = "CellUpdater", module = "pynoodle._core")]
pub struct PyCellUpdater(CellUpdater);

impl_py_conversions!(CellUpdater, PyCellUpdater);

#[pymethods]
impl PyCellUpdater {
    #[new]
    fn __new__(step_size: f64) -> Self {
        let updater = CellUpdater::new(step_size);
        Self(updater)
    }

    fn __repr__(&self) -> String {
        let step_size = self.0.step_size();
        format!("CellUpdater(step_size={step_size:.3})")
    }

    #[getter]
    fn step_size(&self) -> f64 {
        self.0.step_size()
    }

    fn step(&mut self, system: &Bound<'_, PySystem>) -> PyResult<()> {
        let system = &mut system.borrow_mut().0;
        ToPyResult(self.0.step(system)).into_py()
    }
}
