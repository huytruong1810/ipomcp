//! The numbers of a domain. Its rewards, its discount and its probabilities are fractions with small denominators, and the program gets them as doubles. So a
//! number that was read can be held against the fractions: a reward, a probability of a start or of a next state has to be the double next to a multiple of
//! 1/PARTS, a probability of an observation may be a few units of its last place away from it, since the domains work some of them out (1 - 0.9, 0.1 * 0.1).
//! Every law has to add up to 1. Whole numbers cover nothing else (`one_search/cells/exact.rs`).
//!
//! Other doubles are a law too if they add up to 1 but for their rounding. What is meant then is the law that is in proportion with them, and what the sum
//! misses is an error of agent i's numbers like any other (`Minds::part`).
//!
//! What is no law is kept, and then no search is taken for a proof (`one_search/guards.rs`). A wrong number that leaves a law one is not found here.

use crate::num::{fsum, max};
use crate::physics::Trans;

/// Every probability and every reward is a multiple of 1 / PARTS.
pub const PARTS: i64 = 256 * 9 * 625 * 7;

/// By so many units of its last place a probability of an observation may be off.
pub const UNITS: u64 = 4;

/// The number of parts of 1 / PARTS that a double stands for: it is at most so many units of its last place away from the double next to them.
pub fn parts(x: f64, units: u64) -> Option<i64> {
    let near = (x * PARTS as f64).round();
    (near.abs() <= 1e15 && (near / PARTS as f64).to_bits().abs_diff(x.to_bits()) <= units).then_some(near as i64)
}

/// What was read for some tables.
#[derive(Default)]
pub struct Inputs {
    pub read: u64,
    /// The first thing that is no law: a number below 0, a sum that is not 1, an observation that comes twice, a reward that is no number.
    pub wrong: Option<String>,
    /// The first law or reward of doubles that stand for no fractions, and by how much the sum of such a law is not 1 at most.
    pub other: Option<String>,
    pub off: f64,
}

impl Inputs {
    /// By how much the sum of these probabilities is not 1, rounded up. None for fractions that add up to 1. Without a bound if they are no law.
    fn law(&mut self, chances: impl Iterator<Item = f64> + Clone, units: u64) -> Option<f64> {
        let n = chances.clone().count();
        self.read += n as u64;
        if chances.clone().try_fold(0, |sum, p| parts(p, units).filter(|&p| p >= 0).map(|p| sum + p)) == Some(PARTS) {
            return None;
        }
        if !chances.clone().all(|p| (0.0..=1.0).contains(&p)) {
            return Some(f64::INFINITY);
        }
        // `fsum` rounds the exact sum once. Numbers that were divided by their sum miss a rounding for each of them.
        let off = fsum(chances.chain([-1.0])).abs();
        Some(if off <= (n + 2) as f64 * f64::EPSILON { off.next_up() } else { f64::INFINITY })
    }

    fn note(&mut self, off: Option<f64>, what: impl Fn() -> String) {
        let Some(off) = off else { return };
        self.other.get_or_insert_with(&what);
        if off < f64::INFINITY {
            self.off = max(self.off, off);
        } else {
            self.wrong.get_or_insert_with(what);
        }
    }

    /// The probabilities of the states at the start of a game.
    pub fn start(&mut self, chances: impl Iterator<Item = f64> + Clone) {
        let off = self.law(chances.clone(), 0);
        self.note(off, || format!("the states at the start with {:?}", chances.clone().collect::<Vec<_>>()));
    }

    /// The outcomes of a joint action, with what they pay for this agent.
    pub fn moves(&mut self, law: &[Trans], agent: usize) {
        self.read += law.len() as u64;
        let pays = |t: &Trans| if parts(t.r[agent], 0).is_some() { None } else { Some(if t.r[agent].is_finite() { 0.0 } else { f64::INFINITY }) };
        let off = law.iter().filter_map(pays).chain(self.law(law.iter().map(|t| t.p), 0)).reduce(max);
        self.note(off, || format!("the outcomes and rewards {:?}", law.iter().map(|t| (t.p, t.r[agent])).collect::<Vec<_>>()));
    }

    /// What an agent observes at a state, each observation once.
    pub fn signals(&mut self, law: &[(u32, f64)]) {
        let once = (1..law.len()).all(|k| law[..k].iter().all(|x| x.0 != law[k].0));
        let off = self.law(law.iter().map(|x| x.1), UNITS);
        self.note(if once { off } else { Some(f64::INFINITY) }, || format!("the observations {law:?}"));
    }
}
