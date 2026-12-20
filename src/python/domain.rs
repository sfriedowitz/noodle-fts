use numpy::{PyArray1, PyArray2, ToPyArray};
use pyo3::{PyClass, exceptions::PyValueError, prelude::*, types::PyTuple};

use crate::{
    domain::{CellLattice, Domain, Mesh, UnitCell},
    impl_py_conversions,
};

#[pyclass(name = "Mesh", module = "pynoodle._core", frozen)]
#[derive(Clone, Copy)]
pub struct PyMesh(Mesh);

impl_py_conversions!(Mesh, PyMesh);

#[pymethods]
impl PyMesh {
    #[new]
    #[pyo3(signature = (*dimensions))]
    fn __new__(dimensions: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let err = PyValueError::new_err("invalid number of dimensions");
        let dimensions: Vec<usize> = dimensions.extract()?;
        let mesh = match dimensions[..] {
            [] => Err(err),
            [nx] => Ok(Mesh::One(nx)),
            [nx, ny] => Ok(Mesh::Two(nx, ny)),
            [nx, ny, nz] => Ok(Mesh::Three(nx, ny, nz)),
            _ => Err(err),
        };
        mesh.map(Self::from)
    }

    fn __repr__(&self) -> String {
        match self.0 {
            Mesh::One(nx) => format!("Mesh({nx})"),
            Mesh::Two(nx, ny) => format!("Mesh({nx}, {ny})"),
            Mesh::Three(nx, ny, nz) => format!("Mesh({nx}, {ny}, {nz})"),
        }
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.0.ndim()
    }

    #[getter]
    fn size(&self) -> usize {
        self.0.size()
    }

    #[getter]
    fn dimensions(&self) -> Vec<usize> {
        self.0.dimensions()
    }
}

#[pyclass(name = "UnitCell", module = "pynoodle._core", subclass)]
#[derive(Clone)]
pub struct PyUnitCell(UnitCell);

impl_py_conversions!(UnitCell, PyUnitCell);

impl PyUnitCell {
    pub fn into_subclass(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let lattice = self.0.lattice();
        let base = PyClassInitializer::from(self);
        match lattice {
            CellLattice::Lamellar => Self::add_subclass(py, base, PyLamellarCell {}),
            CellLattice::Square => Self::add_subclass(py, base, PySquareCell {}),
            CellLattice::Rectangular => Self::add_subclass(py, base, PyRectangularCell {}),
            CellLattice::Hexagonal2D => Self::add_subclass(py, base, PyHexagonal2DCell {}),
            CellLattice::Oblique => Self::add_subclass(py, base, PyObliqueCell {}),
            CellLattice::Cubic => Self::add_subclass(py, base, PyCubicCell {}),
            CellLattice::Tetragonal => Self::add_subclass(py, base, PyTetragonalCell {}),
            CellLattice::Orthorhombic => Self::add_subclass(py, base, PyOrthorhombicCell {}),
            CellLattice::Rhombohedral => Self::add_subclass(py, base, PyRhombohedralCell {}),
            CellLattice::Hexagonal3D => Self::add_subclass(py, base, PyHexagonal3DCell {}),
            CellLattice::Monoclinic => Self::add_subclass(py, base, PyMonoclinicCell {}),
            CellLattice::Triclinic => Self::add_subclass(py, base, PyTriclinicCell {}),
        }
    }

    fn add_subclass<S: PyClass<BaseType = Self>>(
        py: Python<'_>,
        base: PyClassInitializer<Self>,
        sub: S,
    ) -> PyResult<Py<PyAny>> {
        let init = base.add_subclass(sub);
        let obj = Py::new(py, init)?;
        Ok(obj.into_any())
    }
}

#[pymethods]
impl PyUnitCell {
    fn __repr__(&self) -> String {
        // TODO: No idea how to get the name of the subclass at runtime
        format!("{:?}({:?})", self.0.lattice(), self.0.parameters().to_vec())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.0.ndim()
    }

    #[getter]
    fn volume(&self) -> f64 {
        self.0.volume()
    }

    #[getter]
    fn parameters<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.parameters().to_pyarray(py)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.shape().to_pyarray(py)
    }

    #[getter]
    fn metric<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.metric().to_pyarray(py)
    }
}

#[pyclass(name = "LamellarCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyLamellarCell {}

#[pymethods]
impl PyLamellarCell {
    #[new]
    fn __new__(a: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::lamellar(a)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "SquareCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PySquareCell {}

#[pymethods]
impl PySquareCell {
    #[new]
    fn __new__(a: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::square(a)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "Hexagonal2DCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyHexagonal2DCell {}

#[pymethods]
impl PyHexagonal2DCell {
    #[new]
    fn __new__(a: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::hexagonal_2d(a)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "CubicCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyCubicCell {}

#[pymethods]
impl PyCubicCell {
    #[new]
    fn __new__(a: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::cubic(a)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "RectangularCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyRectangularCell {}

#[pymethods]
impl PyRectangularCell {
    #[new]
    fn __new__(a: f64, b: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::rectangular(a, b)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "ObliqueCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyObliqueCell {}

#[pymethods]
impl PyObliqueCell {
    #[new]
    fn __new__(a: f64, b: f64, gamma: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::oblique(a, b, gamma)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "TetragonalCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyTetragonalCell {}

#[pymethods]
impl PyTetragonalCell {
    #[new]
    fn __new__(a: f64, c: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::tetragonal(a, c)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "OrthorhombicCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyOrthorhombicCell {}

#[pymethods]
impl PyOrthorhombicCell {
    #[new]
    fn __new__(a: f64, b: f64, c: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::orthorhombic(a, b, c)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "RhombohedralCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyRhombohedralCell {}

#[pymethods]
impl PyRhombohedralCell {
    #[new]
    fn __new__(a: f64, alpha: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::rhombohedral(a, alpha)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "Hexagonal3DCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyHexagonal3DCell {}

#[pymethods]
impl PyHexagonal3DCell {
    #[new]
    fn __new__(a: f64, c: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::hexagonal_3d(a, c)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "MonoclinicCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyMonoclinicCell {}

#[pymethods]
impl PyMonoclinicCell {
    #[new]
    fn __new__(a: f64, b: f64, c: f64, beta: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::monoclinic(a, b, c, beta)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "TriclinicCell", module = "pynoodle._core", extends=PyUnitCell)]
pub struct PyTriclinicCell {}

#[pymethods]
impl PyTriclinicCell {
    #[new]
    fn __new__(a: f64, b: f64, c: f64, alpha: f64, beta: f64, gamma: f64) -> PyResult<(Self, PyUnitCell)> {
        let cell = UnitCell::triclinic(a, b, c, alpha, beta, gamma)?;
        let base: PyUnitCell = cell.into();
        Ok((Self {}, base))
    }
}

#[pyclass(name = "Domain", module = "pynoodle._core", frozen)]
#[derive(Clone)]
pub struct PyDomain(Domain);

impl_py_conversions!(Domain, PyDomain);

#[pymethods]
impl PyDomain {
    #[new]
    fn __new__(mesh: PyMesh, cell: PyUnitCell) -> PyResult<Self> {
        Ok(Self(Domain::new(mesh.into(), cell.into())?))
    }

    #[getter]
    fn mesh(&self) -> PyMesh {
        self.0.mesh().into()
    }

    #[getter]
    fn cell(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        PyUnitCell::from(self.0.cell().clone()).into_subclass(py)
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.0.ndim()
    }
}
