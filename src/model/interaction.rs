use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
pub struct Interaction {
    pairs: HashMap<(usize, usize), f64>,
}

impl Interaction {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_chi(&mut self, i: usize, j: usize, chi: f64) {
        if i != j {
            self.pairs.insert((i, j), chi);
            self.pairs.insert((j, i), chi);
        }
    }

    pub fn pairs(&self) -> &HashMap<(usize, usize), f64> {
        &self.pairs
    }
}
