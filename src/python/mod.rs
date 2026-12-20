mod domain;
mod error;
mod model;
mod system;
mod updaters;
mod utils;

use pyo3::prelude::*;

#[pymodule]
pub fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Model
    m.add_class::<model::PyMonomer>()?;
    m.add_class::<model::PyBlock>()?;
    m.add_class::<model::PySpecies>()?;
    m.add_class::<model::PyPoint>()?;
    m.add_class::<model::PyPolymer>()?;
    m.add_class::<model::PyInteraction>()?;
    m.add_class::<model::PyMixture>()?;
    // Domain
    m.add_class::<domain::PyMesh>()?;
    m.add_class::<domain::PyUnitCell>()?;
    m.add_class::<domain::PyLamellarCell>()?;
    m.add_class::<domain::PySquareCell>()?;
    m.add_class::<domain::PyRectangularCell>()?;
    m.add_class::<domain::PyHexagonal2DCell>()?;
    m.add_class::<domain::PyObliqueCell>()?;
    m.add_class::<domain::PyCubicCell>()?;
    m.add_class::<domain::PyTetragonalCell>()?;
    m.add_class::<domain::PyOrthorhombicCell>()?;
    m.add_class::<domain::PyRhombohedralCell>()?;
    m.add_class::<domain::PyHexagonal3DCell>()?;
    m.add_class::<domain::PyMonoclinicCell>()?;
    m.add_class::<domain::PyTriclinicCell>()?;
    m.add_class::<domain::PyDomain>()?;
    // System
    m.add_class::<system::PySystem>()?;
    m.add_class::<updaters::PyEulerFieldUpdater>()?;
    m.add_class::<updaters::PyCellUpdater>()?;
    Ok(())
}
