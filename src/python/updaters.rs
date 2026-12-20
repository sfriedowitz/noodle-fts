use pyo3::prelude::*;

use super::system::PySystem;
use crate::{
    impl_py_conversions,
    updaters::{CellUpdater, EulerFieldUpdater, SystemUpdater},
};

#[pyclass(name = "EulerFieldUpdater", module = "pynoodle._core")]
pub struct PyEulerFieldUpdater(EulerFieldUpdater);

impl_py_conversions!(EulerFieldUpdater, PyEulerFieldUpdater);

#[pymethods]
impl PyEulerFieldUpdater {
    #[new]
    fn __new__(step_size: f64) -> Self {
        let updater = EulerFieldUpdater::new(step_size);
        Self(updater)
    }

    fn __repr__(&self) -> String {
        let step_size = self.0.step_size;
        format!("EulerFieldUpdater(step_size={step_size:.3})")
    }

    #[getter]
    fn step_size(&self) -> f64 {
        self.0.step_size
    }

    /// Advance the fields by explicit Euler, then refresh residuals and stress.
    fn step(&mut self, system: &Bound<'_, PySystem>) -> PyResult<()> {
        let system = &mut system.borrow_mut().0;
        self.0.step(system)?;
        Ok(())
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

    /// Compute stress, move the cell, then refresh residuals and stress.
    fn step(&mut self, system: &Bound<'_, PySystem>) -> PyResult<()> {
        let system = &mut system.borrow_mut().0;
        self.0.step(system)?;
        Ok(())
    }
}
