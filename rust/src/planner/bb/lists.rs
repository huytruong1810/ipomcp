//! What the lowest level of beliefs has in common. The other agent acts at random there. So the products of an update, the next states behind each
//! observation and their order depend on the belief's list of physical states and on the own action alone, not on the probabilities. They are laid out
//! once for each such pair, and for every further belief only the numbers are worked out. The same holds for expected rewards and for the lines of the
//! tables over physical states.
//!
//! Every number is that of `minds.rs`, bit for bit. Products that are equal whatever the belief is, because actions of the other agent make no
//! difference, are worked out once and added as often as they occur: the sums are exact, and so is a term times a power of two. Such a product counts
//! once for each power of two in the number of times. Of the fixed sequences of own actions those are left out that another one beats at every state of
//! the list (`published.rs`).

use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::super::state_tables::Side;
use super::minds::{sum, Atom, Run, Steps, MOST};
use super::published::{not_beaten, Lines, Published};
use crate::num::max;

/// So many beliefs must have a list before anything is laid out for it: where they seldom share one, the layouts would take more room than the beliefs.
/// A test wants to see them used.
const OFTEN: u32 = if cfg!(test) { 2 } else { 16 };

/// The lists of states met so far.
#[derive(Default)]
pub struct Lists {
    all: Vec<List>,
    places: FxHashMap<Rc<[u32]>, u32>,
    asked: Vec<u32>,
    /// One for every value of a sequence that is read to see whether another one beats it. It follows from the physics, as the tables do.
    pub made: u64,
    /// How many rewards, updates and bounds went by a list, and how many bounds by the sequences that are left.
    #[cfg(test)]
    pub used: [usize; 4],
}

/// Physical states in the order of a belief, the number of beliefs that have them, and by steps to go how many of these have asked for sequences.
struct List {
    states: Rc<[u32]>,
    beliefs: u32,
    asked: Vec<u32>,
    laid: Option<Box<Laid>>,
}

/// What has been laid out for a list: by own action, the lines of the tables by steps to go.
#[derive(Default)]
struct Laid {
    moves: [Option<Rc<Move>>; MOST],
    pays: [Option<Rc<Pay>>; MOST],
    lines: Vec<Option<Rc<[f64]>>>,
    sequences: Vec<Option<Rc<Sequences>>>,
}

/// The fixed sequences of own actions that no other one with the same first action beats at every state of a list.
pub struct Sequences {
    /// How many there are by own action, and all together.
    left: [usize; MOST],
    pub all: usize,
    /// How many of them have to be compared: not one that is the only one of its action.
    pub compared: usize,
    /// The values of each by state, and by own action those of the upper table.
    low: Vec<f64>,
    high: Vec<f64>,
}

/// The updates after an own action.
pub struct Move {
    /// The number of `terms`.
    pub products: u64,
    /// The different weights before the observation: the place in the list, the place of the next state's probability in `chances`.
    bases: Vec<(u32, u32)>,
    chances: Vec<f64>,
    /// The different products, those of an observation side by side, among them those of a next state: a weight, a place in `factors`.
    terms: Vec<(u32, u32)>,
    /// The likelihood of an observation, and how often the product occurs (a power of two).
    factors: Vec<(f64, f64)>,
    /// Where the terms of each next state end, counted from the first one of its observation.
    ends: Vec<u32>,
    pub afters: Vec<Behind>,
}

/// An own observation that can occur, with the next states that it leaves.
pub struct Behind {
    pub seen: u32,
    pub list: u32,
    terms: Run,
    ends: Run,
}

/// The expected reward of an own action.
pub struct Pay {
    /// The number of `terms`.
    pub products: u64,
    /// The different products: a place in the list, a place in `factors`.
    terms: Vec<(u32, u32)>,
    /// Probability and reward of a transition, and how often it occurs (a power of two).
    factors: Vec<(f64, f64, f64)>,
}

/// Room for the numbers of one belief.
#[derive(Default)]
pub struct Room {
    bases: Vec<f64>,
    weights: Vec<f64>,
    terms: Vec<f64>,
    totals: Vec<f64>,
    pub atoms: Vec<Atom>,
}

/// A number as a sum of powers of two.
fn powers(times: u32) -> impl Iterator<Item = f64> {
    (0..u32::BITS).filter(move |k| times >> k & 1 != 0).map(|k| (1u32 << k) as f64)
}

/// The place of an entry in a short list, looked for from `from` on; at the end if it is new.
fn place<T>(list: &mut Vec<T>, from: usize, same: impl Fn(&T) -> bool, new: impl FnOnce() -> T) -> usize {
    if let Some(k) = list[from..].iter().position(same) {
        return from + k;
    }
    list.push(new());
    list.len() - 1
}

/// The place of a value in a short list of different ones.
fn different<T: PartialEq + Copy>(list: &mut Vec<T>, x: T) -> u32 {
    place(list, 0, |y| *y == x, || x) as u32
}

impl Lists {
    /// The number of a list of states.
    fn number(&mut self, states: impl Iterator<Item = u32>) -> u32 {
        self.asked.clear();
        self.asked.extend(states);
        if let Some(&k) = self.places.get(&self.asked[..]) {
            return k;
        }
        let (states, k): (Rc<[u32]>, u32) = (self.asked[..].into(), self.all.len() as u32);
        self.places.insert(states.clone(), k);
        self.all.push(List { states, beliefs: 0, asked: vec![], laid: None });
        k
    }

    /// The list of a belief that has not been counted yet.
    pub fn of(&mut self, atoms: &[Atom]) -> u32 {
        let k = self.number(atoms.iter().map(|x| x.state));
        self.one_more(k);
        k
    }

    /// Counts one more belief with this list.
    pub fn one_more(&mut self, list: u32) {
        let beliefs = &mut self.all[list as usize].beliefs;
        *beliefs = beliefs.saturating_add(1);
    }

    pub fn states(&self, list: u32) -> &[u32] {
        &self.all[list as usize].states
    }

    /// The beliefs are forgotten, the layouts are not: the same decision once more finds what it needs and lays nothing out.
    pub fn forget_beliefs(&mut self) {
        for x in &mut self.all {
            x.beliefs = 0;
            x.asked.clear();
        }
    }

    /// The layouts of a list that enough beliefs have, and its states.
    fn laid(&mut self, list: u32) -> Option<(&mut Laid, &[u32])> {
        let List { states, beliefs, laid, .. } = &mut self.all[list as usize];
        (laid.is_some() || *beliefs >= OFTEN).then(|| (&mut **laid.get_or_insert_default(), &**states))
    }

    /// The updates after `a`.
    pub fn after(&mut self, list: u32, a: usize, steps: &mut Steps) -> Option<Rc<Move>> {
        if let Some(x) = &self.laid(list)?.0.moves[a] {
            return Some(x.clone());
        }
        let new = Rc::new(self.lay(list, a, steps));
        self.laid(list)?.0.moves[a] = Some(new.clone());
        Some(new)
    }

    fn lay(&mut self, list: u32, a: usize, steps: &mut Steps) -> Move {
        let states = self.all[list as usize].states.clone();
        let mut new = Move { products: 0, bases: vec![], chances: vec![], terms: vec![], factors: vec![], ends: vec![], afters: vec![] };
        // By observation the next states in the order in which they are first met, each with its different products and their numbers.
        type Next = (u32, Vec<(u32, f64, u32)>);
        let mut behind: Vec<Vec<Next>> = Vec::new();
        for (k, &state) in states.iter().enumerate() {
            let own = new.bases.len();
            for b in 0..steps.others {
                for step in steps.after(state, a, b).range() {
                    let step = steps.steps[step];
                    let chance = different(&mut new.chances, step.p);
                    let base = place(&mut new.bases, own, |x| x.1 == chance, || (k as u32, chance)) as u32;
                    for &(o, likelihood) in steps.seen[step.own.range()].iter().filter(|x| x.1 != 0.0) {
                        if behind.len() <= o as usize {
                            behind.resize_with(o as usize + 1, Vec::new);
                        }
                        let nexts = &mut behind[o as usize];
                        let next = place(nexts, 0, |x| x.0 == step.to, || (step.to, Vec::new()));
                        let terms = &mut nexts[next].1;
                        let term = place(terms, 0, |x| (x.0, x.1) == (base, likelihood), || (base, likelihood, 0));
                        terms[term].2 += 1;
                    }
                }
            }
        }
        for (seen, nexts) in behind.iter().enumerate().filter(|x| !x.1.is_empty()) {
            let (first, from) = (new.terms.len(), new.ends.len());
            for (_, products) in nexts {
                for &(base, likelihood, times) in products {
                    powers(times).for_each(|times| new.terms.push((base, different(&mut new.factors, (likelihood, times)))));
                }
                new.ends.push((new.terms.len() - first) as u32);
            }
            let list = self.number(nexts.iter().map(|x| x.0));
            new.afters.push(Behind { seen: seen as u32, list, terms: Run::new(first, new.terms.len()), ends: Run::new(from, new.ends.len()) });
        }
        (new.bases.shrink_to_fit(), new.terms.shrink_to_fit(), new.ends.shrink_to_fit());
        new.products = new.terms.len() as u64;
        new
    }

    /// The expected reward of `a`.
    pub fn pay(&mut self, list: u32, a: usize, steps: &mut Steps) -> Option<Rc<Pay>> {
        let (laid, states) = self.laid(list)?;
        let pay = laid.pays[a].get_or_insert_with(|| {
            let mut new = Pay { products: 0, terms: vec![], factors: vec![] };
            for (k, &state) in states.iter().enumerate() {
                let mut own: Vec<(f64, f64, u32)> = Vec::new();
                for b in 0..steps.others {
                    for &(p, r) in steps.pays(state, a, b) {
                        let term = place(&mut own, 0, |x| (x.0, x.1) == (p, r), || (p, r, 0));
                        own[term].2 += 1;
                    }
                }
                for (p, r, times) in own {
                    powers(times).for_each(|times| new.terms.push((k as u32, different(&mut new.factors, (p, r, times)))));
                }
            }
            new.terms.shrink_to_fit();
            new.products = new.terms.len() as u64;
            Rc::new(new)
        });
        Some(pay.clone())
    }

    /// The lines of the tables for a known law of the other agent with `r` steps to go: for every own action the entries of the lower table by state, then
    /// those of the upper one.
    pub fn lines(&mut self, list: u32, r: usize, side: &mut Side, n: usize) -> Option<Rc<[f64]>> {
        let (laid, states) = self.laid(list)?;
        if laid.lines.len() <= r {
            laid.lines.resize(r + 1, None);
        }
        let lines = laid.lines[r].get_or_insert_with(|| {
            let by_state: Vec<_> = states.iter().map(|&s| (side.repeated(r, s, true), side.best(r, s, true))).collect();
            let low = (0..n).flat_map(|a| by_state.iter().map(move |x| x.0[a]));
            low.chain((0..n).flat_map(|a| by_state.iter().map(move |x| x.1[a]))).collect()
        });
        Some(lines.clone())
    }

    /// The fixed sequences that are left for a list with `r` steps to go, once enough beliefs have asked for them.
    pub fn sequences(&mut self, list: u32, r: usize, side: &mut Side, published: &mut Published, n: usize) -> Option<Rc<Sequences>> {
        let List { states, asked, laid, .. } = &mut self.all[list as usize];
        if let Some(Some(x)) = laid.as_ref().and_then(|x| x.sequences.get(r)) {
            return Some(x.clone());
        }
        if asked.len() <= r {
            asked.resize(r + 1, 0);
        }
        asked[r] += 1;
        if asked[r] < OFTEN {
            return None;
        }
        let lines: Vec<Rc<Lines>> = states.iter().map(|&s| published.lines(side, r, s, true)).collect();
        let mut new = Sequences { left: [0; MOST], all: 0, compared: 0, low: vec![], high: vec![] };
        for (a, left) in new.left[..n].iter_mut().enumerate() {
            let kept = not_beaten(&lines, n, a);
            #[cfg(test)]
            super::tests::none_beats_them(&lines, n, a, &kept);
            *left = kept.len();
            new.low.extend(kept.into_iter().flat_map(|k| lines.iter().map(move |x| x.all[k])));
        }
        (new.all, new.compared) = (new.left.iter().sum(), new.left.iter().filter(|&&x| x > 1).sum());
        let high: Vec<_> = states.iter().map(|&s| side.best(r, s, true)).collect();
        new.high = (0..n).flat_map(|a| high.iter().map(move |x| x[a])).collect();
        self.made += lines.iter().map(|x| x.all.len() as u64).sum::<u64>();
        let (new, known) = (Rc::new(new), &mut laid.get_or_insert_default().sequences);
        if known.len() <= r {
            known.resize(r + 1, None);
        }
        known[r] = Some(new.clone());
        Some(new)
    }
}

impl Sequences {
    /// The bounds of all actions for the masses of a belief: the largest sum over the sequences of an action, and the upper one.
    pub fn bounds(&self, atoms: &[Atom], room: &mut Room, bounds: &mut [(f64, f64)]) {
        let states = atoms.len();
        let mut low = self.low.chunks_exact(states);
        for ((bound, high), &left) in bounds.iter_mut().zip(self.high.chunks_exact(states)).zip(&self.left) {
            // The best one is found by plain sums; its value is summed exactly.
            let mut best: (&[f64], f64) = (&[], f64::NEG_INFINITY);
            for x in low.by_ref().take(left) {
                let worth = atoms.iter().zip(x).fold(0.0, |sum, (x, v)| sum + x.mass * v);
                if worth > best.1 {
                    best = (x, worth);
                }
            }
            *bound = room.bounds(atoms, best.0, Some(high));
        }
    }
}

impl Move {
    /// How many products the definition has: one for each atom, action of the other agent, next state and own observation.
    #[cfg(test)]
    pub fn all(&self) -> u64 {
        self.terms.iter().map(|x| self.factors[x.1 as usize].1 as u64).sum()
    }

    /// The weights of a belief before the observation; `share` is the probability of each action of the other agent.
    pub fn weigh(&self, atoms: &[Atom], share: f64, room: &mut Room) {
        room.bases.clear();
        room.bases.extend(self.bases.iter().map(|&(k, chance)| atoms[k as usize].mass * share * self.chances[chance as usize]));
    }

    /// The belief after an observation, whose next states are given, in `room.atoms`, and the probability of the observation. Nothing where a number falls
    /// below the smallest one: then the belief may have fewer states.
    pub fn belief(&self, after: &Behind, states: &[u32], room: &mut Room) -> Option<f64> {
        let Room { bases, weights, terms, totals, atoms } = room;
        let behind = &self.terms[after.terms.range()];
        weights.clear();
        weights.extend(behind.iter().map(|x| bases[x.0 as usize] * self.factors[x.1 as usize].0));
        let scale = weights.iter().copied().fold(0.0, max);
        terms.clear();
        terms.extend(weights.iter().zip(behind).map(|(w, x)| w / scale * self.factors[x.1 as usize].1));
        totals.clear();
        let mut from = 0;
        for &end in &self.ends[after.ends.range()] {
            totals.push(sum(&terms[from..end as usize]));
            from = end as usize;
        }
        let total = sum(totals);
        atoms.clear();
        atoms.extend(states.iter().zip(totals.iter()).map(|(&state, x)| Atom { state, other: 0, mass: x / total }));
        (scale.is_finite() && atoms.iter().all(|x| x.mass > 0.0)).then_some(total * scale)
    }
}

impl Pay {
    /// How many products the definition has: one for each atom, action of the other agent and transition with a reward.
    #[cfg(test)]
    pub fn all(&self) -> u64 {
        self.terms.iter().map(|x| self.factors[x.1 as usize].2 as u64).sum()
    }

    pub fn value(&self, atoms: &[Atom], share: f64, room: &mut Room) -> f64 {
        room.terms.clear();
        let term = |&(k, factor): &(u32, u32)| {
            let (p, r, times) = self.factors[factor as usize];
            atoms[k as usize].mass * share * p * r * times
        };
        room.terms.extend(self.terms.iter().map(term));
        sum(&room.terms)
    }
}

impl Room {
    /// The bounds of an action by the lines of the two tables, `None` if both are the same.
    pub fn bounds(&mut self, atoms: &[Atom], low: &[f64], high: Option<&[f64]>) -> (f64, f64) {
        let mut total = |line: &[f64]| {
            self.terms.clear();
            self.terms.extend(atoms.iter().zip(line).map(|(x, v)| x.mass * v));
            sum(&self.terms)
        };
        let low = total(low);
        (low, high.map_or(low, total))
    }
}
