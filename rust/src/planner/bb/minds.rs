//! The beliefs behind a search as numbered records, and the arithmetic that makes new ones. A model is a number within its level. Level 0 holds one
//! model, which acts at random; a belief one level up is a list of (physical state, number of a model, probability). What a decision learns about a
//! model stands in its record, so that nothing is looked up by its content but a belief that has just been formed.
//!
//! Every number is that of `belief.rs`, bit for bit: weights are divided by the largest one, added up exactly for each state and model in the order in
//! which these are first met, and divided by their exact total. In a test every belief is made there a second time and compared.

use std::ops::Range;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::{Error, BINS, SAME};
#[cfg(test)]
use crate::belief::Model;
use crate::num::{fsum, max};
use crate::physics::Physics;

/// The most actions that an agent has in any domain.
pub const MOST: usize = 5;
/// No number.
pub const NONE: u32 = u32::MAX;

/// A model: its level and its number there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Id {
    pub level: usize,
    pub k: u32,
}

/// A stretch of a list, or none yet.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    from: u32,
    to: u32,
}

impl Run {
    pub const NONE: Run = Run { from: 1, to: 0 };
    pub fn new(from: usize, to: usize) -> Run {
        Run { from: from as u32, to: to as u32 }
    }
    pub fn known(self) -> bool {
        self.from <= self.to
    }
    pub fn range(self) -> Range<usize> {
        self.from as usize..self.to as usize
    }
    pub fn len(self) -> usize {
        self.range().len()
    }
}

/// The actions of a set of bits.
pub fn bits(mut set: u8) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let a = set.trailing_zeros() as usize;
        set &= set.wrapping_sub(1);
        (a < 8).then_some(a)
    })
}

// ---------------------------------------------------------------- the records

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atom {
    pub state: u32,
    pub other: u32,
    pub mass: f64,
}

/// An own observation after an action, as its place among all of the agent: its probability, not a number where the module for level 1 has made the
/// belief, and the model after it.
#[derive(Clone, Copy)]
pub struct After {
    pub seen: u32,
    pub next: u32,
    pub p: f64,
}

pub struct Mind {
    pub atoms: Rc<[Atom]>,
    /// The best actions, one bit for each; none as long as they are not known.
    pub law: u8,
    /// Whether it occurs in the belief of a history one level up; whether this has been noted for the models of its own belief.
    pub met: bool,
    pub noted: bool,
    /// The next model with the same hash.
    alike: u32,
    /// At the lowest level the number of its list of states in `Lists`, once somebody has asked.
    pub list: u32,
    /// At the lowest level its number in `level_one.rs`, if it is asked there.
    pub one: u32,
    /// Its list in `Level::pairs`, once somebody has asked; the number of its physical states and actions of the other agent in `Alike`, once that has
    /// been asked, and by own action what the observations tell.
    pub pairs: Run,
    pub possible: u32,
    pub told: [u32; MOST],
    /// By own action, as far as asked for: the expected reward (else not a number), the lists in `Level::outlooks` and in `Level::afters`, and the
    /// block in `Level::nexts`.
    pub rewards: [f64; MOST],
    pub outlook: [Run; MOST],
    pub opened: [Run; MOST],
    pub nexts: [u32; MOST],
    /// The same model as `belief.rs` makes it.
    #[cfg(test)]
    pub model: Option<Rc<Model>>,
    /// The own actions whose reward, and whose opening, went by what is laid out for its list of states.
    #[cfg(test)]
    pub by_list: [u8; 2],
}

/// The models of one level and what is known about them.
pub struct Level {
    pub agent: usize,
    pub n: usize,
    /// The number of the agent's observations.
    pub observations: usize,
    pub minds: Vec<Mind>,
    /// How many of them have been solved.
    pub solved: u64,
    /// (physical state, action of the other agent, mass of both) for each model, by state and action.
    pub pairs: Vec<(u32, u32, f64)>,
    /// (observation, probability) and what follows it, for each model and action one after the other.
    pub outlooks: Vec<(u32, f64)>,
    pub afters: Vec<After>,
    /// Models after single observations, a block of all observations for each model and action, and the probabilities of these observations.
    pub nexts: Vec<u32>,
    pub chances: Vec<f64>,
    /// (next model, probability) after an action when the observations follow a law (`Steps::seen`), those that lead to the same model as one; by model,
    /// action and place of the law their lists in `ways`.
    pub ways: Vec<(u32, f64)>,
    pub by_law: FxHashMap<(u32, u32), Run>,
    /// The first model of each hash.
    heads: FxHashMap<u64, u32>,
}

impl Level {
    pub fn new(physics: &Rc<dyn Physics>, agent: usize, level: usize) -> Level {
        let n = physics.n_actions(agent);
        assert!(n <= MOST, "an agent with {n} actions");
        let mut new = Level {
            agent,
            n,
            observations: physics.all_observations(agent).len(),
            minds: Vec::new(),
            solved: 0,
            pairs: Vec::new(),
            outlooks: Vec::new(),
            afters: Vec::new(),
            nexts: Vec::new(),
            chances: Vec::new(),
            ways: Vec::new(),
            by_law: FxHashMap::default(),
            heads: FxHashMap::default(),
        };
        if level == 0 {
            new.push(&[]);
            new.minds[0].law = ((1u32 << n) - 1) as u8;
        }
        new
    }

    /// A new model, whether there is one with the same belief or not.
    pub fn push(&mut self, atoms: &[Atom]) -> u32 {
        self.minds.push(Mind {
            atoms: atoms.into(),
            law: 0,
            met: false,
            noted: false,
            alike: NONE,
            list: NONE,
            one: NONE,
            pairs: Run::NONE,
            possible: NONE,
            told: [NONE; MOST],
            rewards: [f64::NAN; MOST],
            outlook: [Run::NONE; MOST],
            opened: [Run::NONE; MOST],
            nexts: [NONE; MOST],
            #[cfg(test)]
            model: None,
            #[cfg(test)]
            by_list: [0; 2],
        });
        self.minds.len() as u32 - 1
    }

    /// Forgets a model that `push` has made last and that nothing else points to.
    pub fn drop_last(&mut self, k: u32) {
        assert_eq!(self.minds.len(), k as usize + 1);
        self.minds.pop();
    }

    /// The number of the belief `atoms`: that of the first one met which is the same, with `merge` up to rounding.
    pub fn one(&mut self, atoms: &[Atom], merge: bool) -> u32 {
        let mut hash = 0u64;
        for x in atoms {
            hash = hash.wrapping_add(mixed(x.state, x.other, if merge { rounded(x.mass * BINS) } else { x.mass.to_bits() }));
        }
        let new = self.minds.len() as u32;
        let mut k = *self.heads.entry(hash).or_insert(new);
        while k != new {
            if same(&self.minds[k as usize].atoms, atoms, merge) {
                return k;
            }
            let next = &mut self.minds[k as usize].alike;
            if *next == NONE {
                *next = new;
            }
            k = *next;
        }
        self.push(atoms)
    }

    /// What follows an observation in a list of `afters`; `near` is a place to look first, and gets the one after it.
    pub fn find(&self, list: Run, seen: u32, near: &mut usize) -> Option<After> {
        let list = &self.afters[list.range()];
        let k = if list.get(*near).is_some_and(|x| x.seen == seen) { *near } else { list.iter().position(|x| x.seen == seen)? };
        *near = k + 1;
        Some(list[k])
    }
}

/// `x.round()` of a number that is not negative.
fn rounded(x: f64) -> u64 {
    let whole = x as u64;
    whole + (x - whole as f64 >= 0.5) as u64
}

fn mixed(state: u32, other: u32, bits: u64) -> u64 {
    let mut x = (((state as u64) << 32) | other as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bits;
    x = (x ^ (x >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    x = (x ^ (x >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// Whether two beliefs are one, whatever the order of their atoms: equal in every bit, or with `merge` up to rounding.
pub fn same(x: &[Atom], y: &[Atom], merge: bool) -> bool {
    let places = |x: &[Atom], y: &[Atom]| x.iter().zip(y).all(|(x, y)| (x.state, x.other) == (y.state, y.other));
    let near = |x: &[Atom], y: &[Atom]| match merge {
        true => x.iter().zip(y).map(|(x, y)| (x.mass - y.mass).abs()).sum::<f64>() <= SAME,
        false => x.iter().zip(y).all(|(x, y)| x.mass.to_bits() == y.mass.to_bits()),
    };
    if x.len() != y.len() {
        return false;
    }
    if places(x, y) {
        return near(x, y);
    }
    let sorted = |x: &[Atom]| {
        let mut x = x.to_vec();
        x.sort_unstable_by_key(|x| (x.state, x.other));
        x
    };
    let (x, y) = (sorted(x), sorted(y));
    places(&x, &y) && near(&x, &y)
}

// ---------------------------------------------------------------- the physics as one agent sees it

/// A next state that does not end the episode, with the observation laws of both agents there as stretches of `Steps::seen`.
#[derive(Clone, Copy)]
pub struct Step {
    pub to: u32,
    pub own: Run,
    pub other: Run,
    pub p: f64,
}

/// The laws of the physics in lists, by state, own action and the other agent's; each is made when it is first asked for.
pub struct Steps {
    physics: Rc<dyn Physics>,
    me: usize,
    n: usize,
    pub others: usize,
    /// Whether a belief of this agent holds models that observe.
    deep: bool,
    /// Whether any next state so far shows one of several observations. As long as none does, no two observations can tell the same.
    pub several: bool,
    /// Whether any physical state and actions of both agents so far pay and cost nothing.
    pub unpaid: bool,
    after: Vec<Run>,
    pay: Vec<Run>,
    pub steps: Vec<Step>,
    /// (place of the observation among all of the agent, probability)
    pub seen: Vec<(u32, f64)>,
    /// (probability, own reward) of the transitions that pay or cost anything
    pays: Vec<(f64, f64)>,
    /// By agent the places of the observations.
    places: [FxHashMap<u32, u32>; 2],
    /// Where the laws of observations stand in `seen`. Equal ones are one.
    laws: FxHashMap<Box<[(u32, u64)]>, Run>,
}

impl Steps {
    pub fn new(physics: &Rc<dyn Physics>, me: usize, deep: bool) -> Steps {
        Steps {
            me,
            n: physics.n_actions(me),
            others: physics.n_actions(1 - me),
            deep,
            several: false,
            unpaid: false,
            after: Vec::new(),
            pay: Vec::new(),
            steps: Vec::new(),
            seen: Vec::new(),
            pays: Vec::new(),
            places: [0, 1].map(|agent| physics.all_observations(agent).iter().enumerate().map(|(k, &o)| (o, k as u32)).collect()),
            laws: FxHashMap::default(),
            physics: physics.clone(),
        }
    }

    /// The place of an own observation.
    pub fn place(&self, o: u32) -> Option<u32> {
        self.places[self.me].get(&o).copied()
    }

    fn slot(&self, state: u32, a: usize, b: usize) -> usize {
        (state as usize * self.n + a) * self.others + b
    }

    fn law(&mut self, to: u32, joint: [usize; 2], agent: usize) -> Run {
        let law = self.physics.observe(to, joint, agent);
        self.several |= agent == self.me && law.len() > 1;
        let law: Vec<(u32, f64)> = law.iter().map(|&(o, p)| (self.places[agent][&o], p)).collect();
        self.keep(law.into_iter())
    }

    /// The stretch of `seen` with a law of observations.
    pub fn keep(&mut self, law: impl Iterator<Item = (u32, f64)> + Clone) -> Run {
        let from = self.seen.len();
        *self.laws.entry(law.clone().map(|(o, p)| (o, p.to_bits())).collect()).or_insert_with(|| {
            self.seen.extend(law);
            Run::new(from, self.seen.len())
        })
    }

    /// The next states that do not end the episode, in `steps`.
    pub fn after(&mut self, state: u32, a: usize, b: usize) -> Run {
        let slot = self.slot(state, a, b);
        if let Some(run) = self.after.get(slot).filter(|x| x.known()) {
            return *run;
        }
        let (physics, joint, from) = (self.physics.clone(), super::joint(self.me, a, b), self.steps.len());
        for t in physics.transition(state, joint).iter().filter(|t| !physics.terminal(t.to)) {
            let own = self.law(t.to, joint, self.me);
            let other = if self.deep { self.law(t.to, joint, 1 - self.me) } else { Run::NONE };
            self.steps.push(Step { to: t.to, own, other, p: t.p });
        }
        let run = Run::new(from, self.steps.len());
        put(&mut self.after, slot, run);
        run
    }

    /// The transitions with a reward of its own.
    pub fn pays(&mut self, state: u32, a: usize, b: usize) -> &[(f64, f64)] {
        let slot = self.slot(state, a, b);
        if !self.pay.get(slot).is_some_and(|x| x.known()) {
            let (physics, me, from) = (self.physics.clone(), self.me, self.pays.len());
            self.pays.extend(physics.transition(state, super::joint(me, a, b)).iter().map(|t| (t.p, t.r[me])).filter(|x| x.0 != 0.0 && x.1 != 0.0));
            put(&mut self.pay, slot, Run::new(from, self.pays.len()));
            self.unpaid |= self.pays.len() == from;
        }
        &self.pays[self.pay[slot].range()]
    }
}

fn put(list: &mut Vec<Run>, slot: usize, run: Run) {
    if list.len() <= slot {
        list.resize(slot + 1, Run::NONE);
    }
    list[slot] = run;
}

// ---------------------------------------------------------------- sums

/// `fsum` of a list. For most lists a sum in twice the precision tells the last bit.
pub fn sum(x: &[f64]) -> f64 {
    match *x {
        [] => 0.0,
        [x] => x + 0.0,
        [x, y] => x + y + 0.0,
        _ => settled(x).or_else(|| kept(x)).unwrap_or_else(|| fsum(x.iter().copied())),
    }
}

/// The rounded sum of two numbers and what it lacks.
fn two(x: f64, y: f64) -> (f64, f64) {
    let sum = x + y;
    let back = sum - x;
    (sum, (x - (sum - back)) + (y - back))
}

/// The exact sum rounded once, if all that a sum in twice the precision may miss cannot change it.
fn settled(x: &[f64]) -> Option<f64> {
    let (mut sum, mut lost, mut size) = (0.0f64, 0.0f64, 0.0f64);
    for &x in x {
        let (next, part) = two(sum, x);
        sum = next;
        lost += part;
        size += x.abs();
    }
    let (all, rest) = two(sum, lost);
    // The parts lost on the way are exact, each at most half a unit in the last place of `size`. Adding n of them loses less than a fourth of `off`.
    let n = x.len() as f64;
    let off = n * n * size * (f64::EPSILON * f64::EPSILON);
    (size > 1e-200 && all + (rest + off) == all && all + (rest - off) == all).then_some(all)
}

/// The same where the sum lies half way between two numbers, as those of a few terms often do: nothing is missed if the parts lost add up exactly.
fn kept(x: &[f64]) -> Option<f64> {
    let (mut sum, mut lost) = (0.0f64, 0.0f64);
    for &x in x {
        let (next, part) = two(sum, x);
        let (all, rest) = two(lost, part);
        if rest != 0.0 {
            return None;
        }
        (sum, lost) = (next, all);
    }
    Some(sum + lost)
}

/// Numbers for keys in the order in which they are first met. To empty it takes no time.
#[derive(Default)]
struct Index {
    slots: Vec<(u64, u32, u32)>,
    /// The slots in use, a power of two; what stands there from before has another stamp.
    size: usize,
    stamp: u32,
    keys: Vec<u64>,
}

impl Index {
    fn clear(&mut self, expected: usize) {
        self.keys.clear();
        self.resize((4 * expected).next_power_of_two().max(64));
    }

    fn resize(&mut self, size: usize) {
        self.size = size;
        if self.slots.len() < size {
            self.slots.resize(size, (0, 0, 0));
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.slots.fill((0, 0, 0));
            self.stamp = 1;
        }
    }

    fn number(&mut self, key: u64) -> u32 {
        if 2 * self.keys.len() >= self.size {
            self.resize(4 * self.size);
            for k in 0..self.keys.len() {
                let slot = self.slot(self.keys[k]);
                self.slots[slot] = (self.keys[k], self.stamp, k as u32);
            }
        }
        let slot = self.slot(key);
        if self.slots[slot].1 != self.stamp {
            self.slots[slot] = (key, self.stamp, self.keys.len() as u32);
            self.keys.push(key);
        }
        self.slots[slot].2
    }

    /// Where a key stands or would stand.
    fn slot(&self, key: u64) -> usize {
        let mut k = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - self.size.trailing_zeros())) as usize;
        while self.slots[k].1 == self.stamp && self.slots[k].0 != key {
            k = (k + 1) & (self.size - 1);
        }
        k
    }
}

/// Places for the terms of every group side by side, the groups in the order in which they are first met.
#[derive(Default)]
struct Layout {
    order: Vec<u32>,
    /// By place in `order` where the group's terms end.
    ends: Vec<u32>,
    /// By term its place.
    slots: Vec<u32>,
    count: Vec<u32>,
}

impl Layout {
    fn lay(&mut self, groups: usize, terms: impl Iterator<Item = u32> + Clone) {
        (self.order.clear(), self.ends.clear(), self.slots.clear());
        if self.count.len() < groups {
            self.count.resize(groups, 0);
        }
        for g in terms.clone() {
            let count = &mut self.count[g as usize];
            if *count == 0 {
                self.order.push(g);
            }
            *count += 1;
        }
        let mut end = 0;
        for &g in &self.order {
            let count = std::mem::replace(&mut self.count[g as usize], end);
            end += count;
            self.ends.push(end);
        }
        for g in terms {
            let place = &mut self.count[g as usize];
            self.slots.push(*place);
            *place += 1;
        }
        for &g in &self.order {
            self.count[g as usize] = 0;
        }
    }
}

/// Exact sums by key, the keys in the order in which they are first met.
#[derive(Default)]
pub struct Sums {
    index: Index,
    terms: Vec<(u32, f64)>,
    layout: Layout,
    sorted: Vec<f64>,
}

impl Sums {
    pub fn clear(&mut self, expected: usize) {
        self.index.clear(expected);
        self.terms.clear();
    }

    pub fn add(&mut self, key: u64, x: f64) {
        let k = self.index.number(key);
        self.terms.push((k, x));
    }

    /// Tells every sum. How many numbers were added to another one: none where a key has one number alone.
    pub fn each(&mut self, mut each: impl FnMut(u64, f64)) -> usize {
        if self.index.keys.len() == self.terms.len() {
            self.terms.iter().for_each(|&(k, x)| each(self.index.keys[k as usize], sum(&[x])));
            return 0;
        }
        self.layout.lay(self.index.keys.len(), self.terms.iter().map(|x| x.0));
        self.sorted.resize(self.terms.len(), 0.0);
        self.terms.iter().zip(&self.layout.slots).for_each(|(x, &slot)| self.sorted[slot as usize] = x.1);
        let (mut from, mut alone) = (0, 0);
        for (&k, &end) in self.layout.order.iter().zip(&self.layout.ends) {
            each(self.index.keys[k as usize], sum(&self.sorted[from..end as usize]));
            alone += (end as usize - from == 1) as usize;
            from = end as usize;
        }
        self.terms.len() - alone
    }
}

// ---------------------------------------------------------------- new beliefs

/// One transition of an atom: its weight before the observations, and the pairs of next state and next model behind it with the largest of their
/// probabilities.
struct Unit {
    base: f64,
    most: f64,
    parts: Run,
    own: Run,
}

/// The products of one opening or update, and the belief that is made of them.
#[derive(Default)]
pub struct Scratch {
    index: Index,
    /// (pair of next state and next model, probability of the other agent's observation)
    parts: Vec<(u32, f64)>,
    units: Vec<Unit>,
    /// By own observation the units that it can follow, with its likelihood.
    behind: Vec<Vec<(u32, f64)>>,
    /// The observations that can occur.
    pub seen: Vec<u32>,
    layout: Layout,
    /// Whether the layout is that of all units together.
    whole: bool,
    terms: Vec<f64>,
    totals: Vec<f64>,
    pub atoms: Vec<Atom>,
}

impl Scratch {
    pub fn clear(&mut self, expected: usize) {
        for o in self.seen.drain(..) {
            self.behind[o as usize].clear();
        }
        self.index.clear(expected);
        self.parts.clear();
        self.units.clear();
        self.whole = false;
    }

    /// One more pair of next state and next model behind the next unit.
    pub fn part(&mut self, to: u32, next: u32, p: f64) {
        let pair = self.index.number(((to as u64) << 32) | next as u64);
        self.parts.push((pair, p));
    }

    pub fn parts(&self) -> usize {
        self.parts.len()
    }

    /// (next model, probability) of the parts from `from` on.
    pub fn since(&self, from: usize) -> impl Iterator<Item = (u32, f64)> + '_ {
        self.parts[from..].iter().map(|x| (self.index.keys[x.0 as usize] as u32, x.1))
    }

    /// Adds up the probabilities of the parts from `from` on that have the same pair. The largest probability then, and how many were added up.
    pub fn together(&mut self, from: usize) -> (f64, usize) {
        let (all, mut to, mut most, mut alone) = (self.parts.len(), from, 0.0, 0);
        for k in from..all {
            let pair = self.parts[k].0;
            if self.parts[from..to].iter().any(|x| x.0 == pair) {
                continue;
            }
            let (many, p) = self.parts[k..].iter().filter(|x| x.0 == pair).fold((0, 0.0), |(many, sum), x| (many + 1, sum + x.1));
            self.parts[to] = (pair, p);
            (to, most, alone) = (to + 1, max(most, p), alone + (many == 1) as usize);
        }
        self.parts.truncate(to);
        (most, all - from - alone)
    }

    /// One more unit, with the parts from `from` on.
    pub fn unit(&mut self, base: f64, most: f64, from: usize, own: Run) {
        self.units.push(Unit { base, most, parts: Run::new(from, self.parts.len()), own });
    }

    /// The last unit can lead to the observation `o`.
    pub fn follows(&mut self, o: u32, likelihood: f64) {
        if self.behind.len() <= o as usize {
            self.behind.resize_with(o as usize + 1, Vec::new);
        }
        let list = &mut self.behind[o as usize];
        if list.is_empty() {
            self.seen.push(o);
        }
        list.push((self.units.len() as u32 - 1, likelihood));
    }

    /// Finds for every own observation the units that it can follow, by their laws in `seen`. The number of products behind all beliefs.
    pub fn split(&mut self, seen: &[(u32, f64)], observations: usize) -> u64 {
        if self.behind.len() < observations {
            self.behind.resize_with(observations, Vec::new);
        }
        let mut products = 0;
        for (k, unit) in self.units.iter().enumerate() {
            for &(o, likelihood) in seen[unit.own.range()].iter().filter(|x| x.1 != 0.0) {
                let list = &mut self.behind[o as usize];
                if list.is_empty() {
                    self.seen.push(o);
                }
                list.push((k as u32, likelihood));
                products += unit.parts.len() as u64;
            }
        }
        self.seen.sort_unstable();
        products
    }

    /// How many transitions lead to an observation: the products behind its probability.
    pub fn behind(&self, o: u32) -> u64 {
        self.behind[o as usize].len() as u64
    }

    /// The probability of an observation.
    pub fn probability(&mut self, o: u32) -> f64 {
        self.terms.clear();
        self.terms.extend(self.behind[o as usize].iter().map(|&(k, likelihood)| self.units[k as usize].base * likelihood));
        sum(&self.terms)
    }

    /// The same as the sum of all weights behind it, as in the exact solver.
    pub fn whole(&mut self, o: u32) -> f64 {
        self.terms.clear();
        for &(k, likelihood) in &self.behind[o as usize] {
            let unit = &self.units[k as usize];
            self.terms.extend(self.parts[unit.parts.range()].iter().map(|x| unit.base * x.1 * likelihood));
        }
        sum(&self.terms)
    }

    /// Of the weights of the belief that has just been made those that were added to another one.
    pub fn joined(&self) -> u64 {
        let from = [0].iter().chain(&self.layout.ends);
        from.zip(&self.layout.ends).map(|(from, to)| (to - from) as u64).filter(|&n| n > 1).sum()
    }

    /// Makes the belief after `o` in `atoms` (`belief::from_groups`) and gives what its weights add up to, the probability of `o`. `as_exact`: the
    /// likelihood is the last factor, as in the exact solver.
    pub fn belief(&mut self, o: u32, as_exact: bool) -> Result<f64, Error> {
        let Scratch { index, parts, units, behind, layout, terms, totals, atoms, .. } = self;
        let behind = &behind[o as usize];
        let whole = behind.len() == units.len();
        if !(whole && self.whole) {
            layout.lay(index.keys.len(), behind.iter().flat_map(|x| parts[units[x.0 as usize].parts.range()].iter().map(|x| x.0)));
            self.whole = whole;
        }
        // The factors before and after the probability of the other agent's observation.
        let factors = |unit: &Unit, likelihood: f64| if as_exact { (unit.base, likelihood) } else { (unit.base * likelihood, 1.0) };
        let mut scale = 0.0;
        for &(k, likelihood) in behind {
            let unit = &units[k as usize];
            let (first, last) = factors(unit, likelihood);
            scale = max(scale, first * unit.most * last);
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::Other("ValueError: A belief must have positive total mass".into()));
        }
        terms.resize(layout.slots.len(), 0.0);
        let mut slots = layout.slots.iter();
        for &(k, likelihood) in behind {
            let unit = &units[k as usize];
            let (first, last) = factors(unit, likelihood);
            for (part, &slot) in parts[unit.parts.range()].iter().zip(&mut slots) {
                terms[slot as usize] = first * part.1 * last / scale;
            }
        }
        (atoms.clear(), totals.clear());
        let mut from = 0;
        for (&pair, &end) in layout.order.iter().zip(&layout.ends) {
            let total = sum(&terms[from..end as usize]);
            from = end as usize;
            if total != 0.0 {
                let key = index.keys[pair as usize];
                atoms.push(Atom { state: (key >> 32) as u32, other: key as u32, mass: 0.0 });
                totals.push(total);
            }
        }
        let total = sum(totals);
        for (atom, x) in atoms.iter_mut().zip(totals.iter()) {
            atom.mass = x / total;
            if atom.mass <= 0.0 {
                return Err(Error::Other("FloatingPointError: Positive belief mass underflowed during normalization".into()));
            }
        }
        Ok(total * scale)
    }

    /// The weights behind `o` one by one: next state, next model, weight.
    #[cfg(test)]
    pub fn weights(&self, o: u32, as_exact: bool) -> Vec<(u32, u32, f64)> {
        let each = |&(k, likelihood): &(u32, f64)| {
            let unit = &self.units[k as usize];
            self.parts[unit.parts.range()].iter().map(move |&(pair, p)| {
                let key = self.index.keys[pair as usize];
                ((key >> 32) as u32, key as u32, if as_exact { unit.base * p * likelihood } else { unit.base * likelihood * p })
            })
        };
        self.behind[o as usize].iter().flat_map(each).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::PyRandom;

    /// The sums of short and long lists are those of `fsum` in every bit: terms of one size and of many, of both signs, sums that end half way between two
    /// numbers, and sums that cancel.
    #[test]
    fn sums_are_exact() {
        let (mut rng, mut settled_by, mut kept_by, mut lists) = (PyRandom::from_int(5), [0; 6], [0; 6], [0; 6]);
        for k in 0..200_000 {
            let n = 1 + (rng.random() * if k % 100 == 0 { 400.0 } else { 9.0 }) as usize;
            let kind = k % 6;
            let mut x: Vec<f64> = (0..n)
                .map(|_| match kind {
                    0 => rng.random(),
                    5 => rng.random() * rng.random() * 0.85 / 0.9,
                    1 => rng.random() * (rng.random() * 60.0 - 40.0).exp2(),
                    2 => (rng.random() - 0.5) * (rng.random() * 200.0 - 100.0).exp2(),
                    // Few bits: ties are common.
                    3 => (rng.random() * 16.0).floor() * (-((rng.random() * 56.0).floor())).exp2(),
                    _ => (rng.random() * 8.0 - 4.0).round() / 3.0,
                })
                .collect();
            if kind == 2 && k % 4 == 0 {
                x = x.iter().flat_map(|&x| [x, -x]).collect();
            }
            let right = fsum(x.iter().copied());
            assert_eq!(sum(&x).to_bits(), right.to_bits(), "{x:?}");
            if n > 2 {
                lists[kind] += 1;
                settled_by[kind] += settled(&x).is_some() as usize;
                kept_by[kind] += (settled(&x).is_none() && kept(&x).is_some()) as usize;
            }
        }
        println!("lists of three or more by kind {lists:?}, settled in twice the precision {settled_by:?}, half way {kept_by:?}");
        assert!([0, 5].iter().all(|&k| (settled_by[k] + kept_by[k]) * 100 > lists[k] * 97));
        for x in [&[-0.0][..], &[-0.0, -0.0], &[0.0, -0.0, 0.0], &[1.0, 1e-17, 1e-17], &[1.0, 2f64.powi(-53), 2f64.powi(-53)], &[1.0, 2f64.powi(-53), 1e-300]] {
            assert_eq!(sum(x).to_bits(), fsum(x.iter().copied()).to_bits(), "{x:?}");
        }
    }

    #[test]
    fn rounding_is_that_of_the_library() {
        let mut rng = PyRandom::from_int(6);
        for k in 0..200_000 {
            let x = match k % 4 {
                0 => rng.random() * BINS,
                1 => (rng.random() * 1e6).floor() + 0.5,
                2 => ((rng.random() * 1e6).floor() + 0.5).next_down(),
                _ => rng.random() * 3.0,
            };
            assert_eq!(rounded(x), x.round() as u64, "{x}");
        }
    }

    /// Keys keep the numbers of their first meeting while the table grows, and an emptied table knows none of them.
    #[test]
    fn keys_are_numbered_as_they_are_met() {
        let (mut rng, mut index) = (PyRandom::from_int(7), Index::default());
        for round in 0..300 {
            index.clear(1 + round % 40);
            let mut met: FxHashMap<u64, u32> = FxHashMap::default();
            for _ in 0..(rng.random() * 3000.0) as usize {
                let key = ((rng.random() * 40.0) as u64) << 32 | (rng.random() * 60.0) as u64;
                let next = met.len() as u32;
                assert_eq!(index.number(key), *met.entry(key).or_insert(next));
            }
            assert!(met.len() == index.keys.len() && index.keys.iter().enumerate().all(|(k, key)| met[key] == k as u32));
        }
    }

    /// Two orders of one belief are the same belief; a probability in another bin, another state or another model makes another one.
    #[test]
    fn beliefs_are_told_apart_by_their_atoms() {
        let atom = |state, other, mass| Atom { state, other, mass };
        let x = [atom(3, 0, 0.5), atom(1, 2, 0.25), atom(1, 0, 0.25)];
        let mut y = x;
        y.reverse();
        assert!(same(&x, &y, false) && same(&x, &y, true) && same(&y, &x, true));
        y[0].mass += 2f64.powi(-54);
        assert!(!same(&x, &y, false) && same(&x, &y, true));
        y[0].mass += 1e-12;
        assert!(!same(&x, &y, true));
        for z in [atom(3, 1, 0.5), atom(2, 0, 0.5)] {
            assert!(!same(&x, &[z, x[1], x[2]], true) && !same(&x, &[x[1], x[2], z], true));
        }
        assert!(!same(&x, &x[..2], true));
    }
}
