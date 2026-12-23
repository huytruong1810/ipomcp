//! What follows from the own action and from the physical states and actions of the other agent that a belief holds possible, whatever their masses are.
//! It is found once for each such list.
//!
//! - Own observations that tell the same. If the probabilities of two observations have one ratio wherever a belief can lead, the beliefs after them are
//!   equal; so the two are taken for one, the first of them, with their probabilities added up. Every law of observations gets one in which the ones that
//!   tell the same are one.
//! - The pairs of state and action that pay or cost anything. The others have no part in an expected reward.

use rustc_hash::FxHashMap;

use super::minds::{Run, Steps, MOST, NONE};
use crate::num::max;

/// Two ratios are one if they differ by rounding only.
const RATIO: f64 = 1e-13;

/// What is known for one agent.
#[derive(Default)]
pub struct Alike {
    lists: FxHashMap<Box<[(u32, u32)]>, u32>,
    /// By list and own action what the observations tell (`after`), or `NONE`.
    after: Vec<[u32; MOST]>,
    /// By list and own action a stretch of `places`: which of the list pay or cost anything.
    paying: Vec<[Run; MOST]>,
    places: Vec<u32>,
    /// The same by the laws of observations that can be met, whatever leads to them.
    sets: FxHashMap<Box<[u32]>, u32>,
    found: Vec<Found>,
    /// One for every law read off a transition, every probability compared and every one that is added to another, and one for every pair of a list that
    /// is looked at for its reward. All of it follows from the physics.
    pub made: u64,
}

struct Found {
    /// By observation the first one that tells the same.
    first: Box<[u32]>,
    /// By the place of a law the one with these first observations.
    laws: FxHashMap<u32, Run>,
}

impl Alike {
    /// The number of the list of physical states and actions of the other agent in `pairs`; `known` keeps it. For every pair `compared` takes one.
    pub fn list(&mut self, known: &mut u32, pairs: &[(u32, u32, f64)], compared: &mut u64) -> u32 {
        if *known == NONE {
            *compared += pairs.len() as u64;
            let new = self.after.len() as u32;
            *known = *self.lists.entry(pairs.iter().map(|x| (x.0, x.1)).collect()).or_insert(new);
            if *known == new {
                self.after.push([NONE; MOST]);
                self.paying.push([Run::NONE; MOST]);
            }
        }
        *known
    }

    /// The places in the list of those with a reward other than zero after the own action `a`, rising. Every pair is looked at once.
    pub fn paying(&mut self, list: u32, a: usize, pairs: &[(u32, u32, f64)], steps: &mut Steps) -> &[u32] {
        let known = &mut self.paying[list as usize][a];
        if !known.known() {
            self.made += pairs.len() as u64;
            let from = self.places.len();
            self.places.extend((0..pairs.len()).filter(|&k| !steps.pays(pairs[k].0, a, pairs[k].1 as usize).is_empty()).map(|k| k as u32));
            *known = Run::new(from, self.places.len());
        }
        &self.places[known.range()]
    }

    /// What the observations tell after the own action `a`: 0 if no two tell the same, else the number of a `Found`, counted from 1.
    pub fn after(&mut self, list: u32, a: usize, pairs: &[(u32, u32, f64)], steps: &mut Steps, observations: usize) -> u32 {
        let known = self.after[list as usize][a];
        if known != NONE {
            return known;
        }
        let mut laws: Vec<Run> = Vec::new();
        for &(state, b, _) in pairs {
            let after = steps.after(state, a, b as usize).range();
            self.made += after.len() as u64;
            laws.extend(steps.steps[after].iter().map(|x| x.own));
        }
        laws.sort_unstable_by_key(|x| x.range().start);
        laws.dedup_by_key(|x| x.range().start);
        let key: Box<[u32]> = laws.iter().map(|x| x.range().start as u32).collect();
        let told = self.sets.get(&key).copied().unwrap_or_else(|| {
            let told = self.tell(&laws, steps, observations);
            self.sets.insert(key, told);
            told
        });
        self.after[list as usize][a] = told;
        told
    }

    /// Compares the observations under a set of laws.
    fn tell(&mut self, laws: &[Run], steps: &mut Steps, observations: usize) -> u32 {
        let mut by = vec![0.0; observations * laws.len()];
        for (k, law) in laws.iter().enumerate() {
            steps.seen[law.range()].iter().for_each(|&(o, p)| by[o as usize * laws.len() + k] = p);
        }
        let under = |o: usize| &by[o * laws.len()..(o + 1) * laws.len()];
        let (mut first, mut ones): (Vec<u32>, Vec<usize>) = ((0..observations as u32).collect(), Vec::new());
        for o in (0..observations).filter(|&o| under(o).iter().any(|&p| p > 0.0)) {
            match ones.iter().find(|&&one| proportional(under(one), under(o), &mut self.made)) {
                Some(&one) => first[o] = one as u32,
                None => ones.push(o),
            }
        }
        if first.iter().enumerate().all(|(o, &one)| o as u32 == one) {
            return 0;
        }
        let mut merged = FxHashMap::default();
        for law in laws {
            // (first observation, probability, how many it is made of)
            let mut out: Vec<(u32, f64, u64)> = Vec::new();
            for &(o, p) in steps.seen[law.range()].iter().filter(|x| x.1 > 0.0) {
                match out.iter_mut().find(|x| x.0 == first[o as usize]) {
                    Some(x) => (x.1, x.2) = (x.1 + p, x.2 + 1),
                    None => out.push((first[o as usize], p, 1)),
                }
            }
            self.made += out.iter().map(|x| x.2).filter(|&n| n > 1).sum::<u64>();
            merged.insert(law.range().start as u32, steps.keep(out.iter().map(|x| (x.0, x.1))));
        }
        self.found.push(Found { first: first.into(), laws: merged });
        self.found.len() as u32
    }

    /// The first observation that tells the same as `o`.
    pub fn first(&self, told: u32, o: u32) -> u32 {
        if told == 0 { o } else { self.found[told as usize - 1].first[o as usize] }
    }

    /// A law of observations with those that tell the same as one.
    pub fn law(&self, told: u32, law: Run) -> Run {
        if told == 0 { law } else { self.found[told as usize - 1].laws[&(law.range().start as u32)] }
    }
}

/// Whether two observations have one ratio under all laws; `compared` counts the laws looked at.
fn proportional(x: &[f64], y: &[f64], compared: &mut u64) -> bool {
    let mut base = None;
    for (&x, &y) in x.iter().zip(y) {
        *compared += 1;
        let (u, v) = *base.get_or_insert((x, y));
        if (x > 0.0) != (y > 0.0) || (x * v - y * u).abs() > RATIO * max(x * v, y * u) {
            return false;
        }
        if u == 0.0 {
            base = None;
        }
    }
    true
}
