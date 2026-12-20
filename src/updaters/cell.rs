use ndarray::{Array1, Array2};

use crate::{
    domain::{CellJacobian, CellLattice, UnitCell},
    system::System,
};

/// Cell parameter updater using stress-based gradient descent.
///
/// This updater implements a damped gradient descent algorithm (Parrinello-Rahman style)
/// to optimize unit cell parameters based on the stress tensor. The equilibrium condition
/// is zero gradient along each allowed cell parameter.
///
/// The update rule uses finite difference Jacobian projection:
/// 1. Compute J = ∂h/∂params using finite differences
/// 2. Project stress: grad = J^T · (σ h^-T)
/// 3. Update: params_new = params_old - step_size * params_old² * grad
#[derive(Debug, Clone)]
pub struct CellUpdater {
    step_size: f64,
    jacobian: CellJacobian,
}

impl CellUpdater {
    pub fn new(step_size: f64) -> Self {
        Self {
            step_size,
            jacobian: CellJacobian::default(),
        }
    }

    pub fn step_size(&self) -> f64 {
        self.step_size
    }

    /// Compute a new cell from a supplied stress without mutating the system.
    pub fn update_cell(&self, cell: &UnitCell, stress: &Array2<f64>) -> crate::Result<UnitCell> {
        let grad_params = self.jacobian.gradient(cell, stress)?;

        // Update parameters (vectorized)
        let mut new_parameters =
            cell.parameters() - self.step_size * cell.parameters().mapv(|p| p * p) * grad_params;

        // Enforce bounds
        Self::clamp_parameters(&mut new_parameters, cell.lattice());

        // Construct new cell
        UnitCell::new(cell.lattice(), new_parameters)
    }

    /// Clamp parameters to physically valid ranges.
    ///
    /// - Lengths must be > 0.1 (prevents collapse)
    /// - Angles must be in (0.1, π - 0.1) (prevents degenerate cells)
    fn clamp_parameters(parameters: &mut Array1<f64>, lattice: CellLattice) {
        match lattice {
            // Length-only cells
            CellLattice::Lamellar | CellLattice::Square | CellLattice::Hexagonal2D | CellLattice::Cubic => {
                for p in parameters.iter_mut() {
                    *p = p.max(0.1);
                }
            }
            // Length-only cells (multiple lengths)
            CellLattice::Rectangular | CellLattice::Tetragonal | CellLattice::Orthorhombic => {
                for p in parameters.iter_mut() {
                    *p = p.max(0.1);
                }
            }
            // Oblique: [a, b, gamma]
            CellLattice::Oblique => {
                parameters[0] = parameters[0].max(0.1);
                parameters[1] = parameters[1].max(0.1);
                parameters[2] = parameters[2].clamp(0.1, std::f64::consts::PI - 0.1);
            }
            // Rhombohedral: [a, alpha]
            CellLattice::Rhombohedral => {
                parameters[0] = parameters[0].max(0.1);
                parameters[1] = parameters[1].clamp(0.1, std::f64::consts::PI - 0.1);
            }
            // Monoclinic: [a, b, c, beta]
            CellLattice::Monoclinic => {
                parameters[0] = parameters[0].max(0.1);
                parameters[1] = parameters[1].max(0.1);
                parameters[2] = parameters[2].max(0.1);
                parameters[3] = parameters[3].clamp(0.1, std::f64::consts::PI - 0.1);
            }
            // Triclinic: [a, b, c, alpha, beta, gamma]
            CellLattice::Triclinic => {
                parameters[0] = parameters[0].max(0.1);
                parameters[1] = parameters[1].max(0.1);
                parameters[2] = parameters[2].max(0.1);
                parameters[3] = parameters[3].clamp(0.1, std::f64::consts::PI - 0.1);
                parameters[4] = parameters[4].clamp(0.1, std::f64::consts::PI - 0.1);
                parameters[5] = parameters[5].clamp(0.1, std::f64::consts::PI - 0.1);
            }
            // Hexagonal3D: [a, c]
            CellLattice::Hexagonal3D => {
                parameters[0] = parameters[0].max(0.1);
                parameters[1] = parameters[1].max(0.1);
            }
        }
    }
}

impl super::SystemUpdater for CellUpdater {
    fn step(&mut self, system: &mut System) -> crate::Result<()> {
        // Get current stress and cell
        system.update_stress();
        let stress = system.stress();
        let cell = system.domain().cell();

        // Update cell based on stress
        let new_cell = self.update_cell(cell, stress)?;

        // Assign new cell to system
        system.domain_mut().set_cell(new_cell);

        // Refresh system on the new geometry
        system.update();

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use float_cmp::assert_approx_eq;
    use ndarray::array;

    use super::*;
    use crate::{
        domain::{CellLattice, Domain, Mesh},
        model::{Block, Mixture, Monomer, Polymer},
        updaters::SystemUpdater,
    };

    fn create_test_system() -> System {
        let mesh = Mesh::One(32);
        let cell = UnitCell::lamellar(10.0).unwrap();

        let monomer_a = Monomer::new(0, 1.0);
        let monomer_b = Monomer::new(1, 1.0);

        let block_a = Block::new(monomer_a, 50, 1.0);
        let block_b = Block::new(monomer_b, 50, 1.0);

        let polymer = Polymer::new(vec![block_a, block_b], 100, 1.0);

        let domain = Domain::new(mesh, cell).unwrap();
        System::new(domain, Mixture::new(vec![polymer.into()]))
    }

    #[test]
    fn test_cell_updater_step() {
        let mut system = create_test_system();
        system.update();

        let mut updater = CellUpdater::new(0.1);

        // Should be able to call step without error
        let result = updater.step(&mut system);
        assert!(result.is_ok());
    }

    #[test]
    fn test_cell_updater_maintains_positive_params() {
        let mut system = create_test_system();
        system.update();

        let mut updater = CellUpdater::new(1.0);

        // Run several steps
        for _ in 0..10 {
            system.update_stress();
            updater.step(&mut system).unwrap();
        }

        // Check that cell parameter is still positive
        let cell = system.domain().cell();
        let a = cell.parameters()[0];
        assert!(a > 0.0, "Cell parameter should remain positive");
    }

    #[test]
    fn test_update_cell_lamellar() {
        let updater = CellUpdater::new(0.01);
        let cell = UnitCell::lamellar(10.0).unwrap();
        let stress = array![[2.0]]; // Positive stress → decrease a

        let new_cell = updater.update_cell(&cell, &stress).unwrap();

        assert_eq!(new_cell.lattice(), CellLattice::Lamellar);
        let a = new_cell.parameters()[0];
        assert!(a < 10.0, "Parameter should decrease with positive stress");
        assert!(a > 0.0, "Parameter should remain positive");
    }

    #[test]
    fn test_update_cell_square() {
        let updater = CellUpdater::new(0.01);
        let cell = UnitCell::square(10.0).unwrap();
        let stress = array![[1.0, 0.0], [0.0, 1.0]]; // Equal diagonal stress

        let new_cell = updater.update_cell(&cell, &stress).unwrap();

        assert_eq!(new_cell.lattice(), CellLattice::Square);
        let a = new_cell.parameters()[0];
        // Jacobian: both diagonal elements contribute to 'a' parameter
        assert_approx_eq!(f64, a, 9.8, epsilon = 1e-5);
    }

    #[test]
    fn test_update_cell_rectangular() {
        let updater = CellUpdater::new(0.01);
        let cell = UnitCell::rectangular(10.0, 8.0).unwrap();
        let stress = array![[2.0, 0.0], [0.0, 1.0]]; // Different diagonal stresses

        let new_cell = updater.update_cell(&cell, &stress).unwrap();

        assert_eq!(new_cell.lattice(), CellLattice::Rectangular);
        let values = new_cell.parameters();
        // Relaxed epsilon to account for finite difference numerical error
        assert_approx_eq!(f64, values[0], 9.8, epsilon = 1e-5);
        assert_approx_eq!(f64, values[1], 7.92, epsilon = 1e-5);
    }

    #[test]
    fn test_update_cell_cubic() {
        let updater = CellUpdater::new(0.01);
        let cell = UnitCell::cubic(10.0).unwrap();
        let stress = array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];

        let new_cell = updater.update_cell(&cell, &stress).unwrap();

        assert_eq!(new_cell.lattice(), CellLattice::Cubic);
        let a = new_cell.parameters()[0];
        // Jacobian: all three diagonal elements contribute to 'a' parameter
        assert_approx_eq!(f64, a, 9.4, epsilon = 1e-5);
    }

    #[test]
    fn test_update_cell_orthorhombic() {
        let updater = CellUpdater::new(0.01);
        let cell = UnitCell::orthorhombic(10.0, 8.0, 6.0).unwrap();
        let stress = array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];

        let new_cell = updater.update_cell(&cell, &stress).unwrap();

        assert_eq!(new_cell.lattice(), CellLattice::Orthorhombic);
        let values = new_cell.parameters();
        // Relaxed epsilon to account for finite difference numerical error
        assert_approx_eq!(f64, values[0], 9.9, epsilon = 1e-5);
        assert_approx_eq!(f64, values[1], 7.84, epsilon = 1e-5);
        assert_approx_eq!(f64, values[2], 5.82, epsilon = 1e-5);
    }

    #[test]
    fn test_hexagonal_cell_supported() {
        let updater = CellUpdater::new(0.01);
        let cell = UnitCell::hexagonal_2d(10.0).unwrap();
        let stress = array![[1.0, 0.0], [0.0, 1.0]];

        let result = updater.update_cell(&cell, &stress);
        assert!(result.is_ok(), "Hexagonal2D should now be supported");

        let new_cell = result.unwrap();
        assert_eq!(new_cell.lattice(), CellLattice::Hexagonal2D);
        let a = new_cell.parameters()[0];
        // Should average diagonal stress
        assert!(a < 10.0);
    }
}
