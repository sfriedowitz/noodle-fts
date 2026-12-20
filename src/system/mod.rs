//! Instantaneous fields, species responses and derived quantities.

use std::collections::HashMap;

use ndarray::Array2;
use rand::{Rng, distr::Distribution};

use crate::{
    domain::Domain,
    model::{AnySpecies, Interaction, Mixture, Monomer, Species},
    numerics::{FieldOps, RField, RFieldView},
    solvers::MixtureSolver,
};

#[derive(Debug)]
pub struct System {
    // Components
    domain: Domain,
    mixture: Mixture,
    solver: MixtureSolver,
    // State
    fields: HashMap<usize, RField>,
    residuals: HashMap<usize, RField>,
    potentials: HashMap<usize, RField>,
    incompressibility: RField,
}

impl System {
    pub fn new(domain: Domain, mixture: Mixture) -> Self {
        let mesh = domain.mesh();
        let solver = MixtureSolver::new(mesh, &mixture);
        let fields = solver.concentrations().clone();
        Self {
            domain,
            mixture,
            solver,
            residuals: fields.clone(),
            potentials: fields.clone(),
            fields,
            incompressibility: RField::zeros(mesh),
        }
    }

    pub fn nmonomer(&self) -> usize {
        self.mixture.monomers.len()
    }

    pub fn nspecies(&self) -> usize {
        self.mixture.species.len()
    }

    pub fn monomers(&self) -> &HashMap<usize, Monomer> {
        &self.mixture.monomers
    }

    pub fn species(&self) -> Vec<AnySpecies> {
        self.mixture.species.to_vec()
    }

    pub fn domain(&self) -> &Domain {
        &self.domain
    }

    pub fn domain_mut(&mut self) -> &mut Domain {
        &mut self.domain
    }

    pub fn mixture(&self) -> &Mixture {
        &self.mixture
    }

    pub fn fields(&self) -> &HashMap<usize, RField> {
        &self.fields
    }

    pub fn concentrations(&self) -> &HashMap<usize, RField> {
        self.solver.concentrations()
    }

    pub fn stress(&self) -> &Array2<f64> {
        self.solver.stress()
    }

    pub fn total_concentration(&self) -> &RField {
        self.solver.total_concentration()
    }

    pub fn monomer_fractions(&self) -> HashMap<usize, f64> {
        self.mixture.monomer_fractions()
    }

    pub fn iter<'a>(&'a self) -> impl Iterator<Item = MonomerState<'a>> {
        self.fields.iter().map(|(id, field)| MonomerState {
            id: *id,
            field,
            concentration: &self.solver.concentrations()[id],
            residual: &self.residuals[id],
        })
    }

    pub fn iter_mut<'a>(&'a mut self) -> impl Iterator<Item = MonomerStateMut<'a>> {
        self.fields.iter_mut().map(|(id, field)| MonomerStateMut {
            id: *id,
            field,
            concentration: &self.solver.concentrations()[id],
            residual: &self.residuals[id],
        })
    }

    pub fn assign_field(&mut self, id: usize, new: RFieldView<'_>) -> crate::Result<()> {
        let current = self.fields.get_mut(&id).ok_or(crate::Error::UnknownId(id))?;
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

    pub fn assign_concentration(&mut self, id: usize, new: RFieldView<'_>) -> crate::Result<()> {
        self.solver.assign_concentration(id, new)
    }

    pub fn sample_fields<D, R>(&mut self, distr: &D, rng: &mut R)
    where
        D: Distribution<f64>,
        R: Rng,
    {
        for field in self.fields.values_mut() {
            field.mapv_inplace(|_| distr.sample(rng));
        }
        self.update();
    }

    pub fn guess_fields(&mut self) {
        for field in self.fields.values_mut() {
            field.fill(0.0);
        }
        Self::add_interaction_gradients(
            &self.mixture.interaction,
            self.solver.concentrations(),
            &mut self.fields,
        );
        self.update()
    }

    /// Evaluate the prescribed fields as supplied, without centering or relaxation.
    pub fn update_concentrations(&mut self) {
        self.solver.solve_concentration(&self.fields, &self.domain);
    }

    /// Compute stress from the most recent propagators.
    pub fn update_stress(&mut self) {
        self.solver.solve_stress(&self.domain);
    }

    /// Frobenius norm of the stress tensor.
    pub fn stress_error(&self) -> f64 {
        self.solver.stress().fold(0.0, |acc, &s| acc + s * s).sqrt()
    }
}

// Interaction contributions for prescribed concentration fields.
impl System {
    fn interaction_energy(&self) -> f64 {
        let concentrations = self.concentrations();
        let mut energy = 0.0;
        for ((i, j), chi_ij) in self.mixture.interaction.pairs() {
            if let Some(conc_i) = concentrations.get(i)
                && let Some(conc_j) = concentrations.get(j)
            {
                let prod = conc_i.fold_with(conc_j, 0.0, |acc, ci, cj| acc + 0.5 * chi_ij * ci * cj);
                energy += prod / conc_i.len() as f64
            }
        }
        energy
    }

    fn interaction_energy_bulk(&self) -> f64 {
        let concentrations = self.monomer_fractions();
        let mut energy = 0.0;
        for ((i, j), chi_ij) in self.mixture.interaction.pairs() {
            if let Some(conc_i) = concentrations.get(i)
                && let Some(conc_j) = concentrations.get(j)
            {
                energy += 0.5 * chi_ij * conc_i * conc_j;
            }
        }
        energy
    }

    fn add_interaction_gradients(
        interaction: &Interaction,
        concentrations: &HashMap<usize, RField>,
        fields: &mut HashMap<usize, RField>,
    ) {
        for ((i, j), chi_ij) in interaction.pairs() {
            if let Some(omega_i) = fields.get_mut(i)
                && let Some(conc_j) = concentrations.get(j)
            {
                omega_i.zip_mut_with(conc_j, |wi, cj| *wi += chi_ij * cj);
            }
        }
    }

    fn update_potentials(&mut self) {
        for potential in self.potentials.values_mut() {
            potential.fill(0.0);
        }
        Self::add_interaction_gradients(
            &self.mixture.interaction,
            self.solver.concentrations(),
            &mut self.potentials,
        )
    }
}

// Incompressibility, residuals and thermodynamics for the current SCFT formulation.
impl System {
    /// Refresh the complete SCFT state after changing fields or cell geometry.
    pub fn update(&mut self) {
        self.update_fields();
        self.update_stress();
    }

    /// Refresh concentrations and residuals without the stress FFTs.
    pub fn update_fields(&mut self) {
        // Center fields before evaluating the partition functions.
        for field in self.fields.values_mut() {
            *field -= field.mean().unwrap();
        }
        self.update_concentrations();
        self.update_residuals();
    }

    /// Evaluate the SCFT residuals from the current concentrations and fields.
    fn update_residuals(&mut self) {
        self.update_potentials();
        self.update_incompressibility();
        self.compute_residuals();
    }

    fn update_incompressibility(&mut self) {
        // Initial incompressibility set to ctot - 1.0
        self.incompressibility
            .zip_mut_with(self.solver.total_concentration(), |z, ctot| *z = ctot - 1.0);

        // Add w - p for all fields
        for id in self.mixture.monomers.keys() {
            let field = &self.fields[id];
            let potential = &self.potentials[id];
            self.incompressibility
                .zip_mut_with_two(field, potential, |z, w, p| *z += w - p);
        }

        // Average over nmonomer
        self.incompressibility /= self.nmonomer() as f64;
    }

    fn compute_residuals(&mut self) {
        // Residuals set to r = z + p - w
        for (id, residual) in self.residuals.iter_mut() {
            let field = &self.fields[id];
            let potential = &self.potentials[id];

            residual.assign(&self.incompressibility);
            *residual += potential;
            *residual -= field;
        }

        for residual in self.residuals.values_mut() {
            *residual -= residual.mean().unwrap();
        }
    }

    /// Return the Helmholtz free energy based on the current system state.
    pub fn free_energy(&self) -> f64 {
        // Translational
        let f_trans: f64 = self
            .mixture
            .species
            .iter()
            .zip(self.solver.partitions())
            .map(|(species, partition)| {
                let mu = (species.phi() / partition).ln();
                (species.phi() / species.volume()) * (mu - 1.0)
            })
            .sum();

        // Exchange
        let f_exchange: f64 = self.iter().fold(0.0, |f, state| {
            let exchange_sum = state
                .field
                .fold_with(state.concentration, 0.0, |acc, w, c| acc - w * c);
            f + exchange_sum / self.domain.mesh().size() as f64
        });

        // Interaction
        let f_inter = self.interaction_energy();

        f_trans + f_exchange + f_inter
    }

    /// Return the Helmholtz free energy for the homogenous mixture.
    pub fn free_energy_bulk(&self) -> f64 {
        // Translational
        let f_trans: f64 = self
            .mixture
            .species
            .iter()
            .map(|species| {
                let mu = species.phi().ln();
                (species.phi() / species.volume()) * (mu - 1.0)
            })
            .sum();

        // Interaction
        let f_inter = self.interaction_energy_bulk();

        f_trans + f_inter
    }

    /// Return the weighted error based on the current field residuals.
    ///
    /// Reference: https://link.springer.com/article/10.1140/epje/i2009-10534-3
    pub fn field_error(&self) -> f64 {
        let mut rsum = 0.0;
        let mut wsum = 0.0;
        for state in self.iter() {
            rsum += state.residual.fold(0.0, |acc, r| acc + r * r);
            wsum += state.field.fold(0.0, |acc, w| acc + w * w);
        }
        if rsum == 0.0 { 0.0 } else { (rsum / wsum).sqrt() }
    }
}

#[derive(Debug)]
pub struct MonomerState<'a> {
    pub id: usize,
    pub field: &'a RField,
    pub concentration: &'a RField,
    pub residual: &'a RField,
}

#[derive(Debug)]
pub struct MonomerStateMut<'a> {
    pub id: usize,
    pub field: &'a mut RField,
    pub concentration: &'a RField,
    pub residual: &'a RField,
}

#[cfg(test)]
mod tests {

    use float_cmp::assert_approx_eq;

    use super::*;
    use crate::{
        domain::{Mesh, UnitCell},
        model::{Block, Point, Polymer},
    };

    #[test]
    fn test_interaction_energy_and_gradients() {
        let a = Point::new(Monomer::new(3, 1.0), 0.75);
        let b = Point::new(Monomer::new(9, 1.0), 0.25);
        let cell = UnitCell::lamellar(10.0).unwrap();
        let domain = Domain::new(Mesh::One(10), cell).unwrap();
        let mut mixture = Mixture::new(vec![a.into(), b.into()]);
        mixture.interaction.set_chi(3, 9, 2.0);
        let mut system = System::new(domain, mixture);
        system.update();

        assert_approx_eq!(f64, system.interaction_energy(), 0.375);
        assert_approx_eq!(f64, system.interaction_energy_bulk(), 0.375);
        assert_approx_eq!(f64, system.potentials[&3][[0]], 0.5);
        assert_approx_eq!(f64, system.potentials[&9][[0]], 1.5);
    }

    #[test]
    fn test_free_energy() {
        let mesh = Mesh::Two(32, 32);
        let cell = UnitCell::square(10.0).unwrap();

        let monomer_a = Monomer::new(0, 1.0);
        let monomer_b = Monomer::new(1, 1.0);

        let block = Block::new(monomer_a, 100, 1.0);
        let polymer = Polymer::new(vec![block], 100, 0.5);
        let point = Point::new(monomer_b, 0.5);
        let species: Vec<AnySpecies> = vec![polymer.into(), point.into()];

        // When: System initialized with zero fields (concentration is equal to bulk values)
        let domain = Domain::new(mesh, cell).unwrap();
        let mut mixture = Mixture::new(species);
        mixture.interaction.set_chi(0, 1, 0.25);
        let mut system = System::new(domain, mixture);
        system.update();

        // Then: Free energy should be equal to its bulk value
        let f = system.free_energy();
        let f_bulk = system.free_energy_bulk();
        assert_approx_eq!(f64, f, f_bulk);
    }

    #[test]
    fn test_bulk_free_energy_unequal_block_volumes() {
        let a = Block::new(Monomer::new(0, 2.0), 10, 1.0);
        let b = Block::new(Monomer::new(1, 1.0), 5, 1.0);
        let polymer = Polymer::new(vec![a, b], 50, 0.6);
        let solvent = Point::new(Monomer::new(2, 0.5), 0.4);
        let cell = UnitCell::lamellar(8.0).unwrap();
        let domain = Domain::new(Mesh::One(32), cell).unwrap();
        let mut mixture = Mixture::new(vec![polymer.into(), solvent.into()]);
        mixture.interaction.set_chi(0, 1, 1.0);
        let mut system = System::new(domain, mixture);
        system.update();

        assert_approx_eq!(
            f64,
            system.free_energy_bulk(),
            system.free_energy(),
            epsilon = 1e-12
        );
    }

    #[test]
    fn test_stress_homogeneous() {
        let mesh = Mesh::One(32);
        let cell = UnitCell::lamellar(10.0).unwrap();

        let monomer_a = Monomer::new(0, 1.0);
        let monomer_b = Monomer::new(1, 1.0);

        let block = Block::new(monomer_a, 100, 1.0);
        let polymer = Polymer::new(vec![block], 100, 0.5);
        let point = Point::new(monomer_b, 0.5);
        let species: Vec<AnySpecies> = vec![polymer.into(), point.into()];

        // When: System initialized with zero fields (homogeneous state)
        let domain = Domain::new(mesh, cell).unwrap();
        let mut mixture = Mixture::new(species);
        mixture.interaction.set_chi(0, 1, 0.25);
        let mut system = System::new(domain, mixture);
        system.update();

        // Then: Stress should be computable
        let stress = system.stress();
        assert_eq!(stress.shape(), &[1, 1]); // Lamellar has 1x1 stress tensor

        // Stress magnitude should be small for homogeneous system
        assert!(stress[[0, 0]].abs() < 1.0, "Stress = {:?}", stress);
    }

    #[test]
    fn test_stress_1d_polymer() {
        let mesh = Mesh::One(32);
        let cell = UnitCell::lamellar(10.0).unwrap();

        let monomer_a = Monomer::new(0, 1.0);
        let block = Block::new(monomer_a, 100, 1.0);
        let polymer = Polymer::new(vec![block], 100, 1.0);
        let species: Vec<AnySpecies> = vec![polymer.into()];

        // When: System initialized and solved
        let domain = Domain::new(mesh, cell).unwrap();
        let mut system = System::new(domain, Mixture::new(species));
        system.update();

        // Then: Should compute stress
        let stress = system.stress();
        assert_eq!(stress.shape(), &[1, 1]); // Lamellar 1D has 1x1 stress tensor
    }

    #[test]
    fn test_stress_2d_symmetry() {
        let mesh = Mesh::Two(16, 16);
        let cell = UnitCell::square(10.0).unwrap();

        let monomer_a = Monomer::new(0, 1.0);
        let block = Block::new(monomer_a, 100, 1.0);
        let polymer = Polymer::new(vec![block], 100, 1.0);
        let species: Vec<AnySpecies> = vec![polymer.into()];

        // When: 2D system
        let domain = Domain::new(mesh, cell).unwrap();
        let mut system = System::new(domain, Mixture::new(species));
        system.update();

        // Then: Should return 2x2 stress tensor
        let stress = system.stress();
        assert_eq!(stress.shape(), &[2, 2]);

        // For square cell with isotropic polymer, σ_xx should equal σ_yy
        assert_approx_eq!(f64, stress[[0, 0]], stress[[1, 1]], epsilon = 1e-6);

        // σ_xy should be zero by symmetry
        assert!(stress[[0, 1]].abs() < 1e-10, "σ_xy = {}", stress[[0, 1]]);
    }

    #[test]
    fn test_stress_point_particle() {
        let mesh = Mesh::One(32);
        let cell = UnitCell::lamellar(10.0).unwrap();

        let monomer = Monomer::new(0, 1.0);
        let point = Point::new(monomer, 0.5);
        let species: Vec<AnySpecies> = vec![point.into()];

        // When: System with only point particles
        let domain = Domain::new(mesh, cell).unwrap();
        let mut system = System::new(domain, Mixture::new(species));
        system.update();

        assert_eq!(system.stress()[[0, 0]], 0.0);
    }
}
