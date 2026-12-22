//! Bounds on the return of one agent over the physical states alone: from a state with some steps to go, by the first action of both agents, at
//! most and at least what the other agent's behavior allows. The numbers are those of `Frontier`. Every entry is made once, when it is first
//! needed, and without the products that cannot change it:
//!
//! - At the last step an entry is the expected reward.
//! - Observations after which the agent believes the same about the next state ask for the same next action and count as one. Where only one next
//!   state can lie behind an observation, the best value of that state is taken: one product for the state, not one for every own action. Where
//!   several can, a next action is left out if another one is as good at every one of them.
//! - Joint actions of one state with the same law of the next state and of the observations share all that comes later.
//! - The bounds by the own first action are the largest and the smallest entries over the other agent's first action.
//!
//! `table_products` counts one for every expected reward and one for every product of a probability with a likelihood, with the share of an action
//! of level 0, or with a later entry.
//! Transitions and observation laws themselves belong to the physics and are not counted.
//!
//! Beyond the last step an upper entry is moved up and a lower one down by `PAD` of the largest return, which is more than rounding can move it:
//! no bound is too tight because the same sum was taken in another order.

use std::rc::Rc;

use crate::num::{fsum, max, min};
use crate::physics::{Law, Physics};

#[cfg(test)]
pub(super) mod tests;

/// 64 units in the last place, for each step.
const PAD: f64 = 1.0 / (1u64 << 46) as f64;

/// One joint action at one state: the expected reward and the successors that do not end the episode.
pub struct Event {
    pub reward: f64,
    pub next: Box<[Next]>,
    /// Products (state, other action, next state, both observations), and the same without the other agent's observation.
    pub both: u64,
    pub own: u64,
}

pub struct Next {
    pub to: u32,
    pub p: f64,
    pub own: Law,
    pub other: Law,
}

/// One own action at one state, the other agent drawing its action from level 0's law.
pub struct Average {
    pub reward: f64,
    /// (own observation, next state, probability), sorted.
    pub rows: Box<[(u32, u32, f64)]>,
    /// The products behind it, as `Event::own` counts them, over all actions of the other agent.
    pub own: u64,
}

/// Bounds on the return from one state with r steps to go, by (own first action, the other's first action): `[a * others + b]`.
#[derive(Clone)]
pub struct Pair {
    /// Of every policy that begins with a, whatever the other agent does later.
    pub up: Rc<[f64]>,
    /// Of repeating a, against the worst that the other agent can do later.
    pub lo: Rc<[f64]>,
}

/// What an agent may believe about the next state when it acts again, as (next state, probability of going there and of seeing one of the
/// observations that lead to this belief).
pub(super) struct Later {
    /// Observations that leave one next state.
    alone: Box<[(u32, f64)]>,
    /// Observations that leave several, one entry for each belief.
    shared: Box<[Box<[(u32, f64)]>]>,
}

/// Where a state leads, by the first action of both agents, or by the own action alone if the other agent is at level 0. Equal laws are kept once.
struct Place {
    /// For each entry its place in `later` and in `moves`.
    later_of: Box<[usize]>,
    moves_of: Box<[usize]>,
    later: Vec<Later>,
    /// (next state, probability), sorted.
    moves: Vec<Box<[(u32, f64)]>>,
}

/// Upper bounds from one state: by the first action of both agents, by the own one, and the best.
struct Upper {
    entries: Rc<[f64]>,
    by_action: Rc<[f64]>,
    best: f64,
}

/// Lower bounds of repeating one action from one state: by the other's first action, and the worst.
struct Lower {
    entries: Box<[f64]>,
    worst: f64,
}

type ByState<T> = Vec<Option<T>>;
type BySteps<T> = Vec<ByState<T>>;

pub struct Side {
    pub agent: usize,
    pub n: usize,
    pub others: usize,
    pub gamma: f64,
    physics: Rc<dyn Physics>,
    events: ByState<Box<[Option<Rc<Event>>]>>,
    averages: ByState<Box<[Option<Rc<Average>>]>>,
    // In pairs: the other agent may do anything, or it is at level 0.
    rewards: [ByState<Rc<[f64]>>; 2],
    places: [ByState<Rc<Place>>; 2],
    uppers: [BySteps<Rc<Upper>>; 2],
    lowers: [BySteps<Box<[Option<Rc<Lower>>]>>; 2],
    /// The same numbers in the forms in which they are asked for.
    pairs: BySteps<Pair>,
    repeated: [BySteps<Rc<[f64]>>; 2],
    known: BySteps<Rc<[f64]>>,
    /// What an entry is moved outward by, by steps to go.
    pads: Vec<f64>,
    made: u64,
}

fn slot<T>(table: &mut ByState<T>, k: usize) -> &mut Option<T> {
    if table.len() <= k {
        table.resize_with(k + 1, || None);
    }
    &mut table[k]
}

/// `fsum`; one addition does the same for two terms.
fn total(terms: &[f64]) -> f64 {
    match terms {
        [] => 0.0,
        [x] => *x,
        [x, y] => x + y,
        _ => fsum(terms.iter().copied()),
    }
}

pub(super) fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(f64::NEG_INFINITY, max)
}

/// The place of `x` in `list`, which gets it if it holds nothing that is the same.
fn place_of<T>(list: &mut Vec<T>, x: T, same: impl Fn(&T, &T) -> bool) -> usize {
    list.iter().position(|y| same(y, &x)).unwrap_or_else(|| {
        list.push(x);
        list.len() - 1
    })
}

/// The same states with the same weights, up to rounding; `scale` is what the weights of `x` and of `y` are multiplied with first.
fn same_law(x: &[(u32, f64)], y: &[(u32, f64)], scale: (f64, f64)) -> bool {
    let near = |a: f64, b: f64| (a - b).abs() <= 8.0 * f64::EPSILON * a;
    x.len() == y.len() && x.iter().zip(y).all(|(a, b)| a.0 == b.0 && near(a.1 * scale.0, b.1 * scale.1))
}

/// Terms of the same state added up, sorted by state.
fn merged(mut terms: Vec<(u32, f64)>) -> Box<[(u32, f64)]> {
    terms.sort_unstable_by_key(|x| x.0);
    terms.chunk_by(|x, y| x.0 == y.0).map(|x| (x[0].0, total(&x.iter().map(|y| y.1).collect::<Vec<_>>()))).collect()
}

impl Later {
    /// From (observation, next state, weight) and, where the weights are probabilities, those of the next states.
    pub(super) fn new(mut rows: Vec<(u32, u32, f64)>, to: &[(u32, f64)]) -> Later {
        rows.retain(|x| x.2 > 0.0);
        rows.sort_unstable_by_key(|x| x.0);
        let mut alone: Vec<(u32, f64)> = Vec::new();
        // The first belief of its kind and the weights of all.
        let mut shared: Vec<(Box<[(u32, f64)]>, Vec<Vec<f64>>)> = Vec::new();
        for seen in rows.chunk_by(|x, y| x.0 == y.0) {
            let belief = merged(seen.iter().map(|x| (x.1, x.2)).collect());
            if belief.len() == 1 {
                alone.push(belief[0]);
            } else if let Some((_, weights)) = shared.iter_mut().find(|x| same_law(&x.0, &belief, (belief[0].1, x.0[0].1))) {
                weights.iter_mut().zip(&belief).for_each(|(all, x)| all.push(x.1));
            } else {
                let weights = belief.iter().map(|x| vec![x.1]).collect();
                shared.push((belief, weights));
            }
        }
        let mut alone = merged(alone);
        for (s, w) in alone.iter_mut() {
            // Behind none of the shared beliefs: every observation gives the state away.
            if let Some(x) = to.iter().find(|x| x.0 == *s).filter(|_| shared.iter().all(|x| x.0.iter().all(|y| y.0 != *s))) {
                *w = x.1;
            }
        }
        let shared = shared.iter().map(|(belief, weights)| belief.iter().zip(weights).map(|(x, w)| (x.0, total(w))).collect()).collect();
        Later { alone, shared }
    }

    fn same(&self, other: &Later) -> bool {
        let all = self.shared.iter().all(|x| other.shared.iter().any(|y| same_law(x, y, (1.0, 1.0))));
        all && self.shared.len() == other.shared.len() && same_law(&self.alone, &other.alone, (1.0, 1.0))
    }

    /// The best that can be made of it, and the products taken. `value` gives a state's upper bounds by the next own action and the best of them;
    /// differences up to `slack` do not count when two next actions are compared.
    pub(super) fn best<T: AsRef<[f64]>>(&self, slack: f64, mut value: impl FnMut(u32) -> (T, f64)) -> (f64, u64) {
        let mut terms: Vec<f64> = self.alone.iter().map(|&(s, w)| w * value(s).1).collect();
        let mut products = terms.len() as u64;
        for belief in self.shared.iter() {
            let next: Vec<(f64, T)> = belief.iter().map(|&(s, w)| (w, value(s).0)).collect();
            let as_good = |a: usize, b: usize| next.iter().all(|(_, q)| q.as_ref()[a] + slack >= q.as_ref()[b]);
            let mut left: Vec<usize> = (0..next[0].1.as_ref().len()).collect();
            let mut k = 0;
            while k < left.len() {
                if left.iter().any(|&a| a != left[k] && as_good(a, left[k])) {
                    left.remove(k);
                } else {
                    k += 1;
                }
            }
            products += (left.len() * belief.len()) as u64;
            terms.push(largest(left.iter().map(|&a| total(&next.iter().map(|(w, q)| w * q.as_ref()[a]).collect::<Vec<_>>()))));
        }
        (total(&terms), products)
    }
}

impl Side {
    pub fn new(physics: &Rc<dyn Physics>, agent: usize, gamma: f64, horizon: usize) -> Side {
        let (lo, hi) = physics.reward_bounds(agent);
        let (mut pads, mut returns) = (vec![0.0; horizon + 1], 1.0);
        for pad in pads.iter_mut().skip(2) {
            returns = 1.0 + gamma * returns;
            *pad = PAD * max(lo.abs(), hi.abs()) * returns;
        }
        fn by_steps<T>(horizon: usize) -> BySteps<T> {
            (0..=horizon).map(|_| Vec::new()).collect()
        }
        Side {
            agent,
            n: physics.n_actions(agent),
            others: physics.n_actions(1 - agent),
            gamma,
            physics: physics.clone(),
            events: Vec::new(),
            averages: Vec::new(),
            rewards: Default::default(),
            places: Default::default(),
            uppers: [by_steps(horizon), by_steps(horizon)],
            lowers: [by_steps(horizon), by_steps(horizon)],
            pairs: by_steps(horizon),
            repeated: [by_steps(horizon), by_steps(horizon)],
            known: by_steps(horizon),
            pads,
            made: 0,
        }
    }

    pub fn horizon(&self) -> usize {
        self.pads.len() - 1
    }

    /// The products behind all entries made so far.
    pub fn table_products(&self) -> u64 {
        self.made
    }

    /// What rounding may explain in an entry with r steps to go.
    pub fn pad(&self, r: usize) -> f64 {
        self.pads[r]
    }

    // ------------------------------------------------------------ the physics as one agent sees it

    fn joint(&self, a: usize, b: usize) -> [usize; 2] {
        if self.agent == 0 { [a, b] } else { [b, a] }
    }

    /// The other agent's actions behind an entry: one of them, or all together if it is at level 0.
    fn actions(&self, entry: usize, known: bool) -> std::ops::Range<usize> {
        if known { 0..self.others } else { entry..entry + 1 }
    }

    /// Entries for each own action.
    fn width(&self, known: bool) -> usize {
        if known { 1 } else { self.others }
    }

    fn share(&self, known: bool) -> f64 {
        if known { 1.0 / self.others as f64 } else { 1.0 }
    }

    pub fn event(&mut self, state: u32, a: usize, b: usize) -> Rc<Event> {
        let (n, others, joint) = (self.n, self.others, self.joint(a, b));
        let row = slot(&mut self.events, state as usize).get_or_insert_with(|| vec![None; n * others].into_boxed_slice());
        if let Some(e) = &row[a * others + b] {
            return e.clone();
        }
        let law = self.physics.transition(state, joint);
        let reward = fsum(law.iter().map(|t| t.p * t.r[self.agent]));
        let next: Box<[Next]> = law
            .iter()
            .filter(|t| t.p > 0.0 && !self.physics.terminal(t.to))
            .map(|t| Next { to: t.to, p: t.p, own: self.physics.observe(t.to, joint, self.agent), other: self.physics.observe(t.to, joint, 1 - self.agent) })
            .collect();
        let own = 1 + next.iter().map(|x| x.own.len() as u64).sum::<u64>();
        let both = 1 + next.iter().map(|x| (x.own.len() * x.other.len()) as u64).sum::<u64>();
        let e = Rc::new(Event { reward, next, both, own });
        row[a * others + b] = Some(e.clone());
        e
    }

    pub fn average(&mut self, state: u32, a: usize) -> Rc<Average> {
        let n = self.n;
        if let Some(x) = &slot(&mut self.averages, state as usize).get_or_insert_with(|| vec![None; n].into_boxed_slice())[a] {
            return x.clone();
        }
        let rewards: Vec<f64> = (0..self.others).map(|b| self.share(true) * self.reward(state, a, b)).collect();
        let mut terms = self.rows(state, a, 0, true);
        let own = (self.others + terms.len()) as u64;
        terms.retain(|x| x.2 > 0.0);
        terms.sort_unstable_by_key(|x| (x.0, x.1));
        let rows = terms.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)).map(|x| (x[0].0, x[0].1, total(&x.iter().map(|y| y.2).collect::<Vec<_>>()))).collect();
        let x = Rc::new(Average { reward: total(&rewards), rows, own });
        self.averages[state as usize].as_mut().unwrap()[a] = Some(x.clone());
        x
    }

    fn reward(&self, state: u32, a: usize, b: usize) -> f64 {
        total(&self.physics.transition(state, self.joint(a, b)).iter().map(|t| t.p * t.r[self.agent]).collect::<Vec<_>>())
    }

    /// The next states of an entry that do not end the episode, with their probabilities.
    fn next(&self, state: u32, a: usize, entry: usize, known: bool) -> Box<[(u32, f64)]> {
        let mut terms = Vec::new();
        for b in self.actions(entry, known) {
            let law = self.physics.transition(state, self.joint(a, b));
            terms.extend(law.iter().filter(|t| t.p > 0.0 && !self.physics.terminal(t.to)).map(|t| (t.to, self.share(known) * t.p)));
        }
        merged(terms)
    }

    /// (own observation, next state, probability of both), one for each action of the other agent behind the entry.
    fn rows(&self, state: u32, a: usize, entry: usize, known: bool) -> Vec<(u32, u32, f64)> {
        let mut rows = Vec::new();
        for b in self.actions(entry, known) {
            let joint = self.joint(a, b);
            for t in self.physics.transition(state, joint).iter().filter(|t| t.p > 0.0 && !self.physics.terminal(t.to)) {
                rows.extend(self.physics.observe(t.to, joint, self.agent).iter().map(|&(o, l)| (o, t.to, self.share(known) * (t.p * l))));
            }
        }
        rows
    }

    // ------------------------------------------------------------ the tables

    /// The expected rewards at a state, by entry.
    pub fn rewards(&mut self, state: u32, known: bool) -> Rc<[f64]> {
        if let Some(r) = slot(&mut self.rewards[known as usize], state as usize) {
            return r.clone();
        }
        let (n, others) = (self.n, self.others);
        let r: Rc<[f64]> = if known {
            let (rewards, share) = (self.rewards(state, false), self.share(true));
            rewards.chunks(others).map(|x| total(&x.iter().map(|r| share * r).collect::<Vec<_>>())).collect()
        } else {
            (0..n * others).map(|k| self.reward(state, k / others, k % others)).collect()
        };
        self.made += (n * others) as u64;
        self.rewards[known as usize][state as usize] = Some(r.clone());
        r
    }

    fn place(&mut self, state: u32, known: bool) -> Rc<Place> {
        if let Some(p) = slot(&mut self.places[known as usize], state as usize) {
            return p.clone();
        }
        let (mut later_of, mut moves_of, mut later, mut moves) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for a in 0..self.n {
            for entry in 0..self.width(known) {
                let to = self.next(state, a, entry, known);
                let mut rows = Vec::new();
                if known {
                    self.made += (0..self.others).map(|b| self.next(state, a, b, false).len() as u64).sum::<u64>();
                }
                // With one next state every observation gives it away.
                if to.len() > 1 {
                    rows = self.rows(state, a, entry, known);
                    self.made += rows.len() as u64;
                }
                let after = if to.len() > 1 { Later::new(rows, &to) } else { Later { alone: to.clone(), shared: Box::default() } };
                later_of.push(place_of(&mut later, after, Later::same));
                moves_of.push(place_of(&mut moves, to, |x, y| same_law(x, y, (1.0, 1.0))));
            }
        }
        let p = Rc::new(Place { later_of: later_of.into(), moves_of: moves_of.into(), later, moves });
        self.places[known as usize][state as usize] = Some(p.clone());
        p
    }

    fn upper(&mut self, r: usize, state: u32, known: bool) -> Rc<Upper> {
        if let Some(u) = slot(&mut self.uppers[known as usize][r], state as usize) {
            return u.clone();
        }
        let width = self.width(known);
        let mut entries = if r == 0 { vec![0.0; self.n * width] } else { self.rewards(state, known).to_vec() };
        if r > 1 {
            let place = self.place(state, known);
            let mut later = Vec::with_capacity(place.later.len());
            for x in &place.later {
                // At most n - 1 actions are left out one after the other: together less than half of the pad.
                let (best, products) = x.best(self.pads[r] / (2 * self.n) as f64, |s| {
                    let u = self.upper(r - 1, s, known);
                    (u.by_action.clone(), u.best)
                });
                self.made += products;
                later.push(self.gamma * best + self.pads[r]);
            }
            entries.iter_mut().zip(&place.later_of).for_each(|(x, &k)| *x += later[k]);
        }
        let by_action: Rc<[f64]> = entries.chunks(width).map(|x| largest(x.iter().copied())).collect();
        let u = Rc::new(Upper { best: largest(by_action.iter().copied()), by_action, entries: entries.into() });
        self.uppers[known as usize][r][state as usize] = Some(u.clone());
        u
    }

    fn lower(&mut self, r: usize, state: u32, a: usize, known: bool) -> Rc<Lower> {
        let n = self.n;
        if let Some(l) = &slot(&mut self.lowers[known as usize][r], state as usize).get_or_insert_with(|| vec![None; n].into_boxed_slice())[a] {
            return l.clone();
        }
        let own = a * self.width(known)..(a + 1) * self.width(known);
        let mut entries = if r == 0 { vec![0.0; own.len()] } else { self.rewards(state, known)[own.clone()].to_vec() };
        if r > 1 {
            let place = self.place(state, known);
            let mut later: Vec<Option<f64>> = vec![None; place.moves.len()];
            for (x, &k) in entries.iter_mut().zip(&place.moves_of[own]) {
                if later[k].is_none() {
                    let terms: Vec<f64> = place.moves[k].iter().map(|&(s, p)| p * self.lower(r - 1, s, a, known).worst).collect();
                    self.made += terms.len() as u64;
                    later[k] = Some(self.gamma * total(&terms) - self.pads[r]);
                }
                *x += later[k].unwrap();
            }
        }
        let l = Rc::new(Lower { worst: entries.iter().copied().fold(f64::INFINITY, min), entries: entries.into() });
        self.lowers[known as usize][r][state as usize].as_mut().unwrap()[a] = Some(l.clone());
        l
    }

    pub fn pair(&mut self, r: usize, state: u32) -> Pair {
        if let Some(p) = slot(&mut self.pairs[r], state as usize) {
            return p.clone();
        }
        let up = self.upper(r, state, false).entries.clone();
        let lo = (0..self.n).flat_map(|a| self.lower(r, state, a, false).entries.to_vec()).collect();
        let p = Pair { up, lo };
        self.pairs[r][state as usize] = Some(p.clone());
        p
    }

    /// By own first action: an upper bound on the return from `state` with r steps to go. `known`: against level 0's law, else whatever the
    /// other agent does.
    pub fn best(&mut self, r: usize, state: u32, known: bool) -> Rc<[f64]> {
        self.upper(r, state, known).by_action.clone()
    }

    /// By own action: a lower bound on the return of repeating it.
    pub fn repeated(&mut self, r: usize, state: u32, known: bool) -> Rc<[f64]> {
        if let Some(x) = slot(&mut self.repeated[known as usize][r], state as usize) {
            return x.clone();
        }
        let x: Rc<[f64]> = (0..self.n).map(|a| self.lower(r, state, a, known).worst).collect();
        self.repeated[known as usize][r][state as usize] = Some(x.clone());
        x
    }

    /// `best` and `repeated`, whatever the other agent does.
    pub fn above(&mut self, r: usize, state: u32) -> Rc<[f64]> {
        self.best(r, state, false)
    }

    pub fn below(&mut self, r: usize, state: u32) -> Rc<[f64]> {
        self.repeated(r, state, false)
    }

    /// Against level 0's law: `[lower; n], [upper; n]` of the own first action.
    pub fn known(&mut self, r: usize, state: u32) -> Rc<[f64]> {
        if let Some(k) = slot(&mut self.known[r], state as usize) {
            return k.clone();
        }
        let (lo, up) = (self.repeated(r, state, true), self.best(r, state, true));
        let k: Rc<[f64]> = lo.iter().chain(up.iter()).copied().collect();
        self.known[r][state as usize] = Some(k.clone());
        k
    }

    /// What `a` can lead to: every law of the next state once, with the smallest expected reward that comes with it.
    pub fn moves(&mut self, state: u32, a: usize, known: bool) -> Vec<(f64, Box<[(u32, f64)]>)> {
        let (place, rewards) = (self.place(state, known), self.rewards(state, known));
        let own = a * self.width(known)..(a + 1) * self.width(known);
        let mut least: Vec<Option<f64>> = vec![None; place.moves.len()];
        for (&k, &reward) in place.moves_of[own.clone()].iter().zip(&rewards[own]) {
            least[k] = Some(least[k].map_or(reward, |x| min(x, reward)));
        }
        least.iter().zip(&place.moves).filter_map(|(x, law)| x.map(|x| (x, law.clone()))).collect()
    }
}
