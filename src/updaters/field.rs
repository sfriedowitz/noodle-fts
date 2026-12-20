use std::collections::HashMap;

use ndarray::Zip;

use crate::{numerics::RField, system::System};

/// Deterministic predictor-corrector with one reusable buffer per field.
#[derive(Debug, Clone)]
pub struct FieldUpdater {
    pub step_size: f64,
    buffers: HashMap<usize, RField>,
}

impl FieldUpdater {
    pub fn new(system: &System, step_size: f64) -> Self {
        Self {
            step_size,
            buffers: system.fields().clone(),
        }
    }

    fn predict(field: &mut RField, residual: &RField, buffer: &mut RField, dt: f64) {
        Zip::from(field).and(buffer).and(residual).for_each(|w, b, r| {
            *b = *w + 0.5 * dt * r;
            *w += dt * r;
        });
    }

    fn correct(field: &mut RField, residual: &RField, buffer: &RField, dt: f64) {
        Zip::from(field).and(buffer).and(residual).for_each(|w, b, r| {
            *w = b + 0.5 * dt * r;
        });
    }

    fn get_buffer(&mut self, id: usize) -> crate::Result<&mut RField> {
        self.buffers.get_mut(&id).ok_or(crate::Error::UnknownId(id))
    }
}

impl super::SystemUpdater for FieldUpdater {
    fn step(&mut self, system: &mut System) -> crate::Result<()> {
        let step_size = self.step_size;

        for state in system.iter_mut() {
            Self::predict(state.field, state.residual, self.get_buffer(state.id)?, step_size);
        }
        system.update_fields();

        for state in system.iter_mut() {
            Self::correct(state.field, state.residual, self.get_buffer(state.id)?, step_size);
        }
        system.update_fields();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn corrector_averages_both_residuals_from_the_initial_field() {
        let mut field = array![1.0, -1.0].into_dyn();
        let mut buffer = RField::zeros(field.raw_dim());
        FieldUpdater::predict(&mut field, &array![2.0, -2.0].into_dyn(), &mut buffer, 0.5);
        assert_eq!(field, array![2.0, -2.0].into_dyn());

        FieldUpdater::correct(&mut field, &array![-1.0, 1.0].into_dyn(), &buffer, 0.5);
        assert_eq!(field, array![1.25, -1.25].into_dyn());
    }
}
