//! MAP-Elites with a fixed, paired panel. No wall-clock noise in selection.
use crate::policy::Genome;
use rand::{seq::SliceRandom, Rng};
use serde::Serialize;
use std::collections::BTreeMap;

pub const CONTROL: Genome = Genome {
    plateau: 128,
    slack: 4,
    probes: 16,
    period_mask: 0,
    copies: 0,
    min_gain: 1,
    ceiling: 40,
};

impl Genome {
    // All values are representable in the existing F2 walker. Keep
    // disabled policies canonical so unused parameters do not buy a slot.
    pub fn breed(a: Self, b: Self, rng: &mut impl Rng) -> Self {
        let mut g = Self {
            plateau: a.plateau,
            probes: a.probes,
            slack: a.slack,
            ..b
        };
        match rng.gen_range(0..7) {
            0 => g.plateau = *[32, 64, 128, 256, 512].choose(rng).unwrap(),
            1 => g.probes = *[4, 8, 16, 32].choose(rng).unwrap(),
            2 => g.slack = rng.gen_range(2..=8),
            3 => g.copies = rng.gen_range(0..=2),
            4 => g.period_mask = *[0, 1, 3].choose(rng).unwrap(),
            5 => g.min_gain = rng.gen_range(1..=3),
            _ => g.ceiling = *[33, 34, 35, 36, 37, 40].choose(rng).unwrap(),
        }
        if g.copies == 0 {
            g = Self {
                plateau: g.plateau,
                probes: g.probes,
                slack: g.slack,
                ..CONTROL
            };
        }
        g
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Outcome {
    // Counts for length <=31, <=32, <=33, ... <=37.
    pub reached: [u32; 7],
    pub drops: u32,
    pub groups: u32,
    pub best_by_group: Vec<usize>,
    pub steps: u64,
    pub flips: u64,
    // FMM's groups counter counts group reductions, separate from panel groups.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_reductions: Option<u64>,
    pub plus: u64,
    pub copies: u64,
}

impl Outcome {
    pub fn cell(&self) -> (u8, u8) {
        // Measured exploratory excursions per 1024 iterations and actual
        // transfers per group. No-copy strategies have their own column.
        let moves = match self.plus * 1024 / self.steps {
            0..=2 => 0,
            3..=9 => 1,
            _ => 2,
        };
        let copies = if self.copies == 0 {
            0
        } else if self.copies <= self.groups as u64 {
            1
        } else {
            2
        };
        (moves, copies)
    }
    pub fn quality(&self) -> ([u32; 7], u32) {
        (self.reached, self.drops)
    }
}

#[derive(Default)]
pub struct Archive(pub BTreeMap<(u8, u8), (Genome, Outcome)>);

impl Archive {
    pub fn insert(&mut self, g: Genome, o: Outcome) {
        let key = o.cell();
        if self
            .0
            .get(&key)
            .is_none_or(|(_, old)| o.quality() > old.quality())
        {
            self.0.insert(key, (g, o));
        }
    }

    pub fn best(&self) -> Genome {
        self.0.values().max_by_key(|(_, o)| o.quality()).unwrap().0
    }

    pub fn parents(&self, rng: &mut impl Rng) -> [Genome; 2] {
        let n = self.0.len();
        let a = rng.gen_range(0..n);
        let b = if n > 1 {
            (a + rng.gen_range(1..n)) % n
        } else {
            a
        };
        [a, b].map(|i| self.0.values().nth(i).unwrap().0)
    }
}
