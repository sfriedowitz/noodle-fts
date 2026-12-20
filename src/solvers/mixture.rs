use std::collections::HashMap;

use ndarray::Array2;

use super::{SolverOps, SpeciesSolver};
use crate::{
    domain::{Domain, Mesh},
    model::Mixture,
    numerics::{RField, RFieldView},
};

/// Workspace for evaluating all species in prescribed monomer fields.
#[derive(Debug)]
pub struct MixtureSolver {
    solvers: Vec<SpeciesSolver>,
    concentrations: HashMap<usize, RField>,
    total_concentration: RField,
    stress: Array2<f64>,
}

impl MixtureSolver {
    pub fn new(mesh: Mesh, mixture: &Mixture) -> Self {
        let solvers = mixture
            .species
            .iter()
            .cloned()
            .map(|s| SpeciesSolver::new(mesh, s))
            .collect();
        let concentrations = mixture
            .monomers
            .keys()
            .map(|&id| (id, RField::zeros(mesh)))
            .collect();
        Self {
            solvers,
            concentrations,
            total_concentration: RField::zeros(mesh),
            stress: Array2::zeros((mesh.ndim(), mesh.ndim())),
        }
    }

    /// Partition functions in mixture species order.
    pub fn partitions(&self) -> impl Iterator<Item = f64> + '_ {
        self.solvers.iter().map(|s| s.partition())
    }

    pub fn concentrations(&self) -> &HashMap<usize, RField> {
        &self.concentrations
    }

    pub fn stress(&self) -> &Array2<f64> {
        &self.stress
    }

    pub fn total_concentration(&self) -> &RField {
        &self.total_concentration
    }

    pub fn assign_concentration(&mut self, id: usize, new: RFieldView<'_>) -> crate::Result<()> {
        let current = self
            .concentrations
            .get_mut(&id)
            .ok_or(crate::Error::UnknownId(id))?;
        if new.shape() != current.shape() {
            Err(crate::Error::Shape(
                current.shape().to_owned(),
                new.shape().to_owned(),
            ))
        } else {
            current.assign(&new);
            Ok(())
        }
    }

    pub fn solve_concentration(&mut self, fields: &HashMap<usize, RField>, domain: &Domain) {
        // Reset concentration fields
        self.total_concentration.fill(0.0);
        for conc in self.concentrations.values_mut() {
            conc.fill(0.0);
        }
        // Solve the species given current fields/domain
        for solver in self.solvers.iter_mut() {
            solver.solve_concentration(fields, domain);
            for (id, conc) in solver.concentrations().iter() {
                self.total_concentration += conc;
                *self.concentrations.get_mut(id).unwrap() += conc;
            }
        }
    }

    pub fn solve_stress(&mut self, domain: &Domain) {
        // Initialize stress tensor
        self.stress.fill(0.0);

        // Sum contributions from all species
        for solver in self.solvers.iter_mut() {
            solver.solve_stress(domain);
            self.stress += solver.stress();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        domain::UnitCell,
        model::{Monomer, Point},
    };

    #[test]
    fn mixture_preserves_species_order_and_sums_shared_monomers() {
        let mesh = Mesh::One(8);
        let domain = Domain::new(mesh, UnitCell::lamellar(4.0).unwrap()).unwrap();
        let a = Monomer::new(0, 1.0);
        let b = Monomer::new(1, 2.0);
        let mixture = Mixture::new(vec![
            Point::new(b, 0.25).into(),
            Point::new(a, 0.5).into(),
            Point::new(b, 0.25).into(),
        ]);
        let fields = HashMap::from([(0, RField::zeros(mesh)), (1, RField::from_elem(mesh, 0.5))]);
        let mut solver = MixtureSolver::new(mesh, &mixture);
        for _ in 0..2 {
            solver.solve_concentration(&fields, &domain);
            let q: Vec<_> = solver.partitions().collect();
            assert!((q[0] - (-1.0_f64).exp()).abs() < 1e-12);
            assert_eq!(q[1], 1.0);
            assert_eq!(q[2], q[0]);
            assert!(
                solver.concentrations()[&1]
                    .iter()
                    .all(|x| (x - 0.5).abs() < 1e-12)
            );
            assert!(
                solver
                    .total_concentration()
                    .iter()
                    .all(|x| (x - 1.0).abs() < 1e-12)
            );
        }
    }
}
