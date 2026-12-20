use pyo3::prelude::*;

use crate::{
    impl_py_conversions,
    model::{AnySpecies, Block, Interaction, Mixture, Monomer, Point, Polymer, Species},
};

#[pyclass(name = "Monomer", module = "pynoodle._core", frozen)]
#[derive(Clone, Copy)]
pub struct PyMonomer(Monomer);

impl_py_conversions!(Monomer, PyMonomer);

#[pymethods]
impl PyMonomer {
    #[new]
    fn __new__(id: usize, volume: f64) -> Self {
        Monomer::new(id, volume).into()
    }

    fn __repr__(&self) -> String {
        let id = self.0.id;
        let volume = self.0.volume;
        format!("Monomer(id={id}, volume={volume:.2})")
    }

    #[getter]
    fn id(&self) -> usize {
        self.0.id
    }

    #[getter]
    fn volume(&self) -> f64 {
        self.0.volume
    }
}

#[pyclass(name = "Block", module = "pynoodle._core", frozen)]
#[derive(Clone, Copy)]
pub struct PyBlock(Block);

impl_py_conversions!(Block, PyBlock);

#[pymethods]
impl PyBlock {
    #[new]
    fn __new__(monomer: PyMonomer, repeat_units: usize, segment_length: f64) -> Self {
        Block::new(monomer.into(), repeat_units, segment_length).into()
    }

    fn __repr__(&self) -> String {
        let id = self.0.monomer.id;
        let repeat_units = self.0.repeat_units;
        let segment_length = self.0.segment_length;
        format!("Block(monomer={id}, repeat_units={repeat_units}, segment_length={segment_length})")
    }

    #[getter]
    fn monomer(&self) -> PyMonomer {
        self.0.monomer.into()
    }

    #[getter]
    fn repeat_units(&self) -> usize {
        self.0.repeat_units
    }

    #[getter]
    fn segment_length(&self) -> f64 {
        self.0.segment_length
    }
}

#[pyclass(name = "Species", module = "pynoodle._core", subclass, frozen)]
#[derive(Clone)]
pub struct PySpecies(AnySpecies);

impl_py_conversions!(AnySpecies, PySpecies);

#[pymethods]
impl PySpecies {
    fn __repr__(&self) -> String {
        let phi = self.0.phi();
        let volume = self.0.volume();
        match &self.0 {
            AnySpecies::Point(point) => {
                let monomer_id = point.monomer.id;
                format!("Point(monomer={monomer_id}, phi={phi:.2})")
            }
            AnySpecies::Polymer(polymer) => {
                let nblocks = polymer.blocks.len();
                format!("Polymer(blocks={nblocks}, phi={phi:.2}, volume={volume:.2})")
            }
        }
    }

    #[getter]
    fn phi(&self) -> f64 {
        self.0.phi()
    }

    #[getter]
    fn volume(&self) -> f64 {
        self.0.volume()
    }

    #[getter]
    fn monomers(&self) -> Vec<PyMonomer> {
        self.0.monomers().iter().copied().map(|m| m.into()).collect()
    }

    fn monomer_fraction(&self, id: usize) -> f64 {
        self.0.monomer_fraction(id)
    }
}

#[pyclass(name = "Point", module = "pynoodle._core", extends=PySpecies, frozen)]
pub struct PyPoint {}

#[pymethods]
impl PyPoint {
    #[new]
    fn __new__(monomer: PyMonomer, phi: f64) -> (Self, PySpecies) {
        let point: AnySpecies = Point::new(monomer.0, phi).into();
        let base: PySpecies = point.into();
        (PyPoint {}, base)
    }
}

#[pyclass(name = "Polymer", module = "pynoodle._core", extends=PySpecies, frozen)]
pub struct PyPolymer {}

#[pymethods]
impl PyPolymer {
    #[new]
    fn __new__(blocks: Vec<PyBlock>, contour_steps: usize, phi: f64) -> (Self, PySpecies) {
        let blocks = blocks.into_iter().map(|b| b.into()).collect();
        let polymer: AnySpecies = Polymer::new(blocks, contour_steps, phi).into();
        let base: PySpecies = polymer.into();
        (PyPolymer {}, base)
    }

    #[getter]
    fn blocks(self_: PyRef<'_, Self>) -> Vec<PyBlock> {
        let super_ = self_.as_ref();
        match &super_.0 {
            AnySpecies::Polymer(polymer) => polymer.blocks.iter().cloned().map(|b| b.into()).collect(),
            // Should not be reachable
            _ => panic!("PyPolymer does not contain a Polymer species"),
        }
    }
}

#[pyclass(name = "Interaction", module = "pynoodle._core")]
#[derive(Clone)]
pub struct PyInteraction(Interaction);

impl_py_conversions!(Interaction, PyInteraction);

#[pymethods]
impl PyInteraction {
    #[new]
    fn __new__() -> Self {
        Self(Interaction::new())
    }

    fn set_chi(&mut self, i: usize, j: usize, chi: f64) {
        self.0.set_chi(i, j, chi);
    }

    #[getter]
    fn pairs(&self) -> std::collections::HashMap<(usize, usize), f64> {
        self.0.pairs().clone()
    }
}

#[pyclass(name = "Mixture", module = "pynoodle._core")]
#[derive(Clone)]
pub struct PyMixture(Mixture);

impl_py_conversions!(Mixture, PyMixture);

#[pymethods]
impl PyMixture {
    #[new]
    #[pyo3(signature = (species, interaction=None))]
    fn __new__(species: Vec<PySpecies>, interaction: Option<PyInteraction>) -> Self {
        let mut mixture = Mixture::new(species.into_iter().map(Into::into).collect());
        if let Some(interaction) = interaction {
            mixture.interaction = interaction.into();
        }
        Self(mixture)
    }

    fn set_interaction(&mut self, i: usize, j: usize, chi: f64) {
        self.0.interaction.set_chi(i, j, chi);
    }

    #[getter]
    fn species(&self) -> Vec<PySpecies> {
        self.0.species.iter().cloned().map(Into::into).collect()
    }

    #[getter]
    fn monomers(&self) -> std::collections::HashMap<usize, PyMonomer> {
        self.0.monomers.iter().map(|(&id, &m)| (id, m.into())).collect()
    }

    #[getter]
    fn monomer_fractions(&self) -> std::collections::HashMap<usize, f64> {
        self.0.monomer_fractions()
    }

    #[getter]
    fn pairs(&self) -> std::collections::HashMap<(usize, usize), f64> {
        self.0.interaction.pairs().clone()
    }
}
