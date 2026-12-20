use pyo3::{PyErr, exceptions::PyRuntimeError};

use crate::Error;

impl From<Error> for PyErr {
    fn from(err: Error) -> PyErr {
        PyRuntimeError::new_err(format!("{}", err))
    }
}
