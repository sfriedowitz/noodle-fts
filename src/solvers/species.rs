use std::collections::HashMap;

use enum_dispatch::enum_dispatch;
use ndarray::Array2;

use super::{PointSolver, PolymerSolver};
use crate::{
    domain::{Domain, Mesh},
    model::AnySpecies,
    numerics::RField,
};

#[enum_dispatch]
pub trait SolverOps {
    fn species(&self) -> AnySpecies;

    fn partition(&self) -> f64;

    fn concentrations(&self) -> &HashMap<usize, RField>;

    fn stress(&self) -> &Array2<f64>;

    fn solve_concentration(&mut self, fields: &HashMap<usize, RField>, domain: &Domain);

    fn solve_stress(&mut self, domain: &Domain);
}

#[enum_dispatch(SolverOps)]
#[derive(Debug)]
pub enum SpeciesSolver {
    PointSolver,
    PolymerSolver,
}

impl SpeciesSolver {
    pub fn new(mesh: Mesh, species: impl Into<AnySpecies>) -> Self {
        match species.into() {
            AnySpecies::Point(point) => PointSolver::new(mesh, point).into(),
            AnySpecies::Polymer(polymer) => PolymerSolver::new(mesh, polymer).into(),
        }
    }
}
