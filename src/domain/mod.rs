//! Spatial discretization and unit cell geometry.
mod cell;
mod jacobian;
mod mesh;

pub use cell::{CellLattice, UnitCell};
pub use jacobian::CellJacobian;
pub use mesh::Mesh;
use ndarray::{Array2, Axis};

use crate::numerics::RField;
use crate::numerics::fourier::{kvecs_1d, kvecs_2d, kvecs_3d};

#[derive(Debug, Clone)]
pub struct Domain {
    mesh: Mesh,
    cell: UnitCell,
}

impl Domain {
    pub fn new(mesh: Mesh, cell: UnitCell) -> crate::Result<Self> {
        if mesh.ndim() != cell.ndim() {
            return Err(crate::Error::Dimension(mesh.ndim(), cell.ndim()));
        }
        Ok(Self { mesh, cell })
    }

    pub fn ndim(&self) -> usize {
        self.mesh.ndim()
    }

    pub fn mesh(&self) -> Mesh {
        self.mesh
    }

    pub fn cell(&self) -> &UnitCell {
        &self.cell
    }

    pub fn set_cell(&mut self, cell: UnitCell) {
        self.cell = cell;
    }

    /// Get the wave vectors in the reciprocal lattice.
    ///
    /// Returns an Array2<f64> where each row is a k-vector [kx, ky, kz].
    /// The k-vectors are in fractional coordinates (2π/L units).
    pub fn kvecs(&self) -> Array2<f64> {
        match self.mesh {
            Mesh::One(nx) => kvecs_1d(nx),
            Mesh::Two(nx, ny) => kvecs_2d(nx, ny),
            Mesh::Three(nx, ny, nz) => kvecs_3d(nx, ny, nz),
        }
    }

    pub fn ksq(&self) -> RField {
        // TODO: Do we care that this is allocating?
        let kvecs = self.kvecs();
        let kvecs_scaled = kvecs.dot(&self.cell.metric_inv());
        (kvecs * kvecs_scaled)
            .sum_axis(Axis(1))
            .into_shape_with_order(self.mesh.kmesh())
            .expect("kvecs size should match ksq field")
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn test_dimension_mismatch() {
        let mesh = Mesh::One(32);
        let cell = UnitCell::cubic(10.0).unwrap();
        let domain = Domain::new(mesh, cell);
        assert!(domain.is_err())
    }
}
