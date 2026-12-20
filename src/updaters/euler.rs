use crate::system::System;

/// Advance all fields by explicit Euler using the current SCFT residuals.
#[derive(Debug, Clone)]
pub struct EulerFieldUpdater {
    pub step_size: f64,
}

impl EulerFieldUpdater {
    pub fn new(step_size: f64) -> Self {
        Self { step_size }
    }
}

impl super::SystemUpdater for EulerFieldUpdater {
    fn step(&mut self, system: &mut System) -> crate::Result<()> {
        for state in system.iter_mut() {
            state.field.scaled_add(self.step_size, state.residual);
        }
        system.update();
        Ok(())
    }
}
