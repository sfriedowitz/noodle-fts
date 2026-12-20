//! Individual numerical steps. The caller chooses the order and number of steps.
mod cell;
mod euler;

pub use cell::CellUpdater;
pub use euler::EulerFieldUpdater;

use crate::system::System;

pub trait SystemUpdater {
    /// Perform a single update step on the system.
    fn step(&mut self, system: &mut System) -> crate::Result<()>;
}
