use ndarray::{Array1, Array2, Array3};

use super::UnitCell;

/// Computes Jacobian for cell parameter updates using finite differences.
///
/// The Jacobian relates changes in the shape tensor to changes in cell parameters:
/// J[i,j,k] = ∂h[i,j]/∂param[k]
///
/// This is computed using forward finite differences:
/// J[i,j,k] ≈ (h(params + δe_k) - h(params)) / δ
///
/// The Jacobian is then used to project stress gradients to parameter space via:
/// grad_params[k] = Σ_{i,j} J[i,j,k] * (σ h^-T)[i,j]
#[derive(Debug, Clone)]
pub struct CellJacobian {
    epsilon: f64,
}

impl CellJacobian {
    /// Create a new Jacobian computer with the specified finite difference step.
    ///
    /// # Parameters
    /// - `epsilon`: Finite difference step size (typical: 1e-6)
    pub fn new(epsilon: f64) -> Self {
        Self { epsilon }
    }

    /// Compute the Jacobian ∂h/∂params using finite differences.
    ///
    /// Returns Array3<f64> of shape (ndim, ndim, nparams) where:
    /// - result[[i, j, k]] = ∂h[i,j]/∂param[k]
    ///
    /// # Parameters
    /// - `cell`: The unit cell at which to compute the Jacobian
    pub fn compute(&self, cell: &UnitCell) -> crate::Result<Array3<f64>> {
        let ndim = cell.ndim();
        let nparams = cell.nparams();
        let h0 = cell.shape();

        let mut jacobian = Array3::zeros((ndim, ndim, nparams));

        for k in 0..nparams {
            // Perturb parameter k
            let cell_perturbed = cell.perturb(k, self.epsilon)?;
            let h_perturbed = cell_perturbed.shape();

            // Compute finite difference: (h_perturbed - h0) / epsilon
            for i in 0..ndim {
                for j in 0..ndim {
                    jacobian[[i, j, k]] = (h_perturbed[[i, j]] - h0[[i, j]]) / self.epsilon;
                }
            }
        }

        Ok(jacobian)
    }

    /// Project strain stress onto the independent parameters of this cell.
    pub fn gradient(&self, cell: &UnitCell, stress: &Array2<f64>) -> crate::Result<Array1<f64>> {
        // Strain is dh h^-1, so df/dh = stress h^-T.
        let dh = stress.dot(&cell.shape_inv().t());
        Ok(self.project_stress(&self.compute(cell)?, &dh))
    }

    /// Project stress tensor to parameter gradient via tensor contraction.
    ///
    /// Computes: grad_params[k] = Σ_{i,j} J[i,j,k] * stress[i,j]
    ///
    /// # Parameters
    /// - `jacobian`: The Jacobian from compute()
    /// - `stress`: The stress tensor (ndim × ndim)
    ///
    /// # Returns
    /// Array1<f64> of length nparams containing the gradient in parameter space
    pub fn project_stress(&self, jacobian: &Array3<f64>, stress: &Array2<f64>) -> Array1<f64> {
        let shape = jacobian.shape();
        let ndim = shape[0];
        let nparams = shape[2];

        let mut grad_params = Array1::zeros(nparams);

        for k in 0..nparams {
            let mut sum = 0.0;
            for i in 0..ndim {
                for j in 0..ndim {
                    sum += jacobian[[i, j, k]] * stress[[i, j]];
                }
            }
            grad_params[k] = sum;
        }

        grad_params
    }
}

impl Default for CellJacobian {
    fn default() -> Self {
        Self::new(1e-6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use float_cmp::assert_approx_eq;
    use ndarray::array;

    #[test]
    fn test_jacobian_lamellar() {
        let jacobian = CellJacobian::new(1e-6);
        let cell = UnitCell::lamellar(10.0).unwrap();

        let j = jacobian.compute(&cell).unwrap();

        // Lamellar has 1 parameter (a), shape is [[a]]
        // So J should have shape (1, 1, 1) with J[0,0,0] = ∂h[0,0]/∂a = 1
        assert_eq!(j.shape(), &[1, 1, 1]);
        assert_approx_eq!(f64, j[[0, 0, 0]], 1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_jacobian_rectangular() {
        let jacobian = CellJacobian::new(1e-6);
        let cell = UnitCell::rectangular(10.0, 8.0).unwrap();

        let j = jacobian.compute(&cell).unwrap();

        // Rectangular has 2 parameters (a, b)
        // Shape is [[a, 0], [0, b]]
        // J[0,0,0] = ∂h[0,0]/∂a = 1
        // J[1,1,1] = ∂h[1,1]/∂b = 1
        // All others should be 0
        assert_eq!(j.shape(), &[2, 2, 2]);
        assert_approx_eq!(f64, j[[0, 0, 0]], 1.0, epsilon = 1e-5); // ∂h[0,0]/∂a
        assert_approx_eq!(f64, j[[1, 1, 1]], 1.0, epsilon = 1e-5); // ∂h[1,1]/∂b
        assert_approx_eq!(f64, j[[0, 1, 0]], 0.0, epsilon = 1e-5); // ∂h[0,1]/∂a
        assert_approx_eq!(f64, j[[0, 1, 1]], 0.0, epsilon = 1e-5); // ∂h[0,1]/∂b
    }

    #[test]
    fn test_jacobian_cubic() {
        let jacobian = CellJacobian::new(1e-6);
        let cell = UnitCell::cubic(10.0).unwrap();

        let j = jacobian.compute(&cell).unwrap();

        // Cubic has 1 parameter (a), shape is [[a, 0, 0], [0, a, 0], [0, 0, a]]
        // J[0,0,0] = J[1,1,0] = J[2,2,0] = 1 (diagonal elements)
        assert_eq!(j.shape(), &[3, 3, 1]);
        assert_approx_eq!(f64, j[[0, 0, 0]], 1.0, epsilon = 1e-5);
        assert_approx_eq!(f64, j[[1, 1, 0]], 1.0, epsilon = 1e-5);
        assert_approx_eq!(f64, j[[2, 2, 0]], 1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_project_stress_lamellar() {
        let jacobian = CellJacobian::new(1e-6);
        let cell = UnitCell::lamellar(10.0).unwrap();

        let j = jacobian.compute(&cell).unwrap();
        let stress = array![[2.0]];

        let grad = jacobian.project_stress(&j, &stress);

        // grad[0] = Σ_{i,j} J[i,j,0] * stress[i,j] = J[0,0,0] * stress[0,0] = 1.0 * 2.0 = 2.0
        assert_eq!(grad.len(), 1);
        assert_approx_eq!(f64, grad[0], 2.0, epsilon = 1e-5);
    }

    #[test]
    fn test_project_stress_rectangular() {
        let jacobian = CellJacobian::new(1e-6);
        let cell = UnitCell::rectangular(10.0, 8.0).unwrap();

        let j = jacobian.compute(&cell).unwrap();
        let stress = array![[1.0, 0.0], [0.0, 2.0]];

        let grad = jacobian.project_stress(&j, &stress);

        // grad[0] = J[0,0,0] * stress[0,0] = 1.0 * 1.0 = 1.0
        // grad[1] = J[1,1,1] * stress[1,1] = 1.0 * 2.0 = 2.0
        assert_eq!(grad.len(), 2);
        assert_approx_eq!(f64, grad[0], 1.0, epsilon = 1e-5);
        assert_approx_eq!(f64, grad[1], 2.0, epsilon = 1e-5);
    }
}
