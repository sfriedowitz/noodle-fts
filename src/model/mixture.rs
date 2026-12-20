use std::collections::HashMap;

use crate::model::species::Species;

use super::{AnySpecies, Interaction, Monomer};

/// Composition and interactions shared by simulations of the same mixture.
#[derive(Debug, Clone)]
pub struct Mixture {
    pub species: Vec<AnySpecies>,
    pub monomers: HashMap<usize, Monomer>,
    pub interaction: Interaction,
}

impl Mixture {
    pub fn new(species: Vec<AnySpecies>) -> Self {
        let monomers = species
            .iter()
            .flat_map(|s| s.monomers())
            .map(|m| (m.id, m))
            .collect();
        Self {
            species,
            monomers,
            interaction: Interaction::new(),
        }
    }

    pub fn monomer_fractions(&self) -> HashMap<usize, f64> {
        self.monomers
            .keys()
            .map(|&id| {
                let fraction = self
                    .species
                    .iter()
                    .map(|s| s.phi() * s.monomer_fraction(id))
                    .sum();
                (id, fraction)
            })
            .collect()
    }
}
