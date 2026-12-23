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
//! - States that lead on in the same way have one entry, that of the first of them (`onward`).
//!
//! All numbers of one kind stand in one list, a row for each state, so that an entry asks for no memory of its own.
//!
//! `table_products` counts one for every expected reward and one for every product of a probability with a likelihood, with the share of an action
//! of level 0, or with a later entry; and one for every state looked at to find those that lead on in the same way, where there are any. Of numbers
//! that are added up to one all count, of one that stands alone none; a product counts once with its place in a sum. So does every number that is
//! compared to find beliefs and laws that are equal, or next actions that are never needed; the largest and the smallest of a row do not count.
//! Transitions and observation laws themselves belong to the physics and are not counted.
//!
//! Beyond the last step an upper entry is moved up and a lower one down by `PAD` of the largest return, which is more than rounding can move it:
//! no bound is too tight because the same sum was taken in another order.

use std::ops::Range;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::level_one::{all_of, onward};
use crate::num::{fsum, max, min};
use crate::physics::{Law, Physics, Trans};

#[cfg(test)]
pub(super) mod tests;

/// 64 units in the last place, for each step.
const PAD: f64 = 1.0 / (1u64 << 46) as f64;

/// What was counted to make tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Made {
    /// Products, expected rewards and states looked at.
    pub products: u64,
    /// Numbers added up that are no such products.
    pub added: u64,
    pub compared: u64,
}

impl Made {
    pub(super) fn all(&self) -> u64 {
        self.products + self.added + self.compared
    }
}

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
    /// The products behind it, as `Event::own` counts them, over all actions of the other agent, and the probabilities of one observation and one next
    /// state that are added up.
    pub own: u64,
}

/// Bounds on the return from one state with r steps to go, by (own first action, the other's first action): `[a * others + b]`.
#[derive(Clone, Copy)]
pub struct Pair<'a> {
    /// Of every policy that begins with a, whatever the other agent does later.
    pub up: &'a [f64],
    /// Of repeating a, against the worst that the other agent can do later.
    pub lo: &'a [f64],
}

/// What an agent may believe about the next state when it acts again, as (next state, probability of going there and of seeing one of the
/// observations that lead to this belief).
#[derive(Clone, Copy)]
struct Beliefs<'a> {
    /// Observations that leave one next state.
    alone: &'a [(u32, f64)],
    /// Observations that leave several: one belief after the other, and where each of them ends.
    shared: &'a [(u32, f64)],
    ends: &'a [u32],
}

/// The same with lists of its own, for tables that are kept elsewhere.
#[allow(dead_code)]
pub(super) struct Later {
    alone: Box<[(u32, f64)]>,
    shared: Box<[(u32, f64)]>,
    ends: Box<[u32]>,
    pub(super) made: Made,
}

/// Rows of numbers, one for each state that was asked for.
struct Rows {
    width: usize,
    /// By state: the number of its row counted from 1, or 0.
    at: Vec<u32>,
    numbers: Vec<f64>,
}

/// Where the states lead, by the first action of both agents, or by the own action alone if the other agent is at level 0. Equal laws of one
/// state are kept once. The parts of all states stand one after the other in common lists.
#[derive(Default)]
struct Places {
    /// By state: the number of its line in `of` counted from 1, or 0.
    at: Vec<u32>,
    of: Vec<Place>,
    /// For each entry the number of its beliefs about later and of its law of the next state, among those of its state.
    entries: Vec<(u32, u32)>,
    /// Where the beliefs stand: those of one next state and those of several in `pairs`, and the ends of the latter in `ends`.
    laters: Vec<[Range<usize>; 3]>,
    /// Where the laws stand in `pairs`.
    moves: Vec<Range<usize>>,
    /// Every next state once, in the order in which the beliefs name them.
    next: Vec<u32>,
    /// (next state, probability)
    pairs: Vec<(u32, f64)>,
    ends: Vec<u32>,
}

/// The parts of one state in the lists of `Places`.
struct Place {
    entries: usize,
    laters: Range<usize>,
    moves: Range<usize>,
    next: Range<usize>,
}

/// Lists that are written over again and again.
#[derive(Default)]
struct Paper {
    /// (the other's action, what it leads to)
    laws: Vec<(usize, Rc<[Trans]>)>,
    /// (own observation, next state, probability of both)
    rows: Vec<(u32, u32, f64)>,
    pairs: Vec<(u32, f64)>,
    to: Vec<(u32, f64)>,
    /// `Beliefs`, and on the way there one belief for each observation that leaves several states: where it stands, the number of its kind, and
    /// whether it is the first of it.
    alone: Vec<(u32, f64)>,
    shared: Vec<(u32, f64)>,
    ends: Vec<u32>,
    seen: Vec<(u32, f64)>,
    kinds: Vec<(Range<usize>, usize, bool)>,
    later: Vec<f64>,
    terms: Vec<f64>,
    values: Vec<f64>,
}

type ByState<T> = Vec<Option<T>>;

pub struct Side {
    pub agent: usize,
    pub n: usize,
    pub others: usize,
    pub gamma: f64,
    physics: Rc<dyn Physics>,
    events: ByState<Box<[Option<Rc<Event>>]>>,
    averages: ByState<Box<[Option<Rc<Average>>]>>,
    // In pairs: the other agent may do anything, or it is at level 0.
    rewards: [Rows; 2],
    places: [Places; 2],
    /// By steps to go: upper bounds by the first action of both agents, by the own one, and the best.
    uppers: [Vec<Rows>; 2],
    /// By steps to go: lower bounds of repeating one action, by the first action of both agents, and the worst for each own one; and by row the
    /// own actions for which they are made.
    lowers: [Vec<Rows>; 2],
    lowered: [Vec<Vec<u32>>; 2],
    /// `best` and `repeated` for those who keep them, by steps to go.
    kept: [[Vec<ByState<Rc<[f64]>>>; 2]; 2],
    /// By state the first one met that leads on in the same way, counted from 1, or 0.
    firsts: Vec<u32>,
    by_onward: FxHashMap<u64, u32>,
    /// What an entry is moved outward by, by steps to go.
    pads: Vec<f64>,
    made: Made,
    paper: Paper,
}

fn slot<T>(table: &mut ByState<T>, k: usize) -> &mut Option<T> {
    if table.len() <= k {
        table.resize_with(k + 1, || None);
    }
    &mut table[k]
}

/// `fsum` of `k` terms. One addition does the same for two of them. For more, what rounding takes from the plain sum is added up beside it. If the
/// doubt that is left does not change the last place, this is the number that `fsum` gives, since rounding keeps the order of numbers.
fn total(k: usize, term: impl Fn(usize) -> f64) -> f64 {
    match k {
        0 => 0.0,
        1 => term(0),
        2 => term(0) + term(1),
        _ => {
            let (mut sum, mut lost, mut size) = (0.0, 0.0, 0.0);
            for x in (0..k).map(&term) {
                let new: f64 = sum + x;
                let part = new - sum;
                lost += (sum - (new - part)) + (x - part);
                size += new.abs();
                sum = new;
            }
            // One rounding takes at most 2^-53 of a partial sum. Adding these parts up loses at most 2^-53 of all of them each time.
            let doubt = k as f64 * size * (1.0 / (1u128 << 104) as f64);
            let (low, high) = (sum + (lost - doubt), sum + (lost + doubt));
            if low == high { low } else { fsum((0..k).map(term)) }
        }
    }
}

pub(super) fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(f64::NEG_INFINITY, max)
}

/// The same states with the same weights, up to rounding; `scale` is what the weights of `x` and of `y` are multiplied with first.
fn same_law(x: &[(u32, f64)], y: &[(u32, f64)], scale: (f64, f64), made: &mut Made) -> bool {
    let near = |a: f64, b: f64| (a - b).abs() <= 8.0 * f64::EPSILON * a;
    x.len() == y.len() && x.iter().zip(y).all(|(a, b)| {
        made.compared += 1;
        a.0 == b.0 && near(a.1 * scale.0, b.1 * scale.1)
    })
}

/// Terms of the same state added up, sorted by state, at the end of `out`.
fn merge(terms: &mut [(u32, f64)], out: &mut Vec<(u32, f64)>, made: &mut Made) {
    terms.sort_unstable_by_key(|x| x.0);
    out.extend(terms.chunk_by(|x, y| x.0 == y.0).map(|x| {
        made.added += all_of(x.len());
        (x[0].0, total(x.len(), |k| x[k].1))
    }));
}

impl<'a> Beliefs<'a> {
    fn shared(self) -> impl Iterator<Item = &'a [(u32, f64)]> {
        let from = [0].into_iter().chain(self.ends.iter().copied());
        from.zip(self.ends).map(move |(from, &to)| &self.shared[from as usize..to as usize])
    }

    fn same(self, other: Beliefs, made: &mut Made) -> bool {
        self.ends.len() == other.ends.len()
            && same_law(self.alone, other.alone, (1.0, 1.0), made)
            && self.shared().all(|x| other.shared().any(|y| same_law(x, y, (1.0, 1.0), made)))
    }

    /// The best that can be made of them. `value` gives a state's upper bounds by the next own action and the best of them; differences up to `slack`
    /// do not count when two next actions are compared. `terms` and `values` are written over.
    fn best<T: AsRef<[f64]>>(self, slack: f64, terms: &mut Vec<f64>, values: &mut Vec<f64>, made: &mut Made, mut value: impl FnMut(u32) -> (T, f64)) -> f64 {
        terms.clear();
        terms.extend(self.alone.iter().map(|&(s, w)| w * value(s).1));
        made.products += terms.len() as u64;
        for belief in self.shared() {
            values.clear();
            belief.iter().for_each(|x| values.extend_from_slice(value(x.0).0.as_ref()));
            let n = values.len() / belief.len();
            let mut as_good = |a: usize, b: usize| values.chunks_exact(n).all(|q| {
                made.compared += 1;
                q[a] + slack >= q[b]
            });
            let mut left: u32 = (1 << n) - 1;
            for b in 0..n {
                if (0..n).any(|a| a != b && left >> a & 1 == 1 && as_good(a, b)) {
                    left &= !(1 << b);
                }
            }
            made.products += left.count_ones() as u64 * belief.len() as u64;
            terms.push(largest((0..n).filter(|a| left >> a & 1 == 1).map(|a| total(belief.len(), |k| belief[k].1 * values[k * n + a]))));
        }
        // The best behind each of these beliefs is a sum already; its place in this one counts too.
        made.added += if terms.len() > 1 { self.ends.len() as u64 } else { 0 };
        total(terms.len(), |k| terms[k])
    }
}

#[allow(dead_code)]
impl Later {
    /// From (observation, next state, weight) and, where the weights are probabilities, those of the next states.
    pub(super) fn new(rows: Vec<(u32, u32, f64)>, to: &[(u32, f64)]) -> Later {
        let (mut paper, mut made) = (Paper { rows, to: to.to_vec(), ..Paper::default() }, Made::default());
        paper.sort_out(&mut made);
        Later { alone: paper.alone.into(), shared: paper.shared.into(), ends: paper.ends.into(), made }
    }

    /// `Beliefs::best`.
    pub(super) fn best<T: AsRef<[f64]>>(&self, slack: f64, made: &mut Made, value: impl FnMut(u32) -> (T, f64)) -> f64 {
        Beliefs { alone: &self.alone, shared: &self.shared, ends: &self.ends }.best(slack, &mut Vec::new(), &mut Vec::new(), made, value)
    }
}

impl Paper {
    /// What `rows` leave to believe about the next state, whose probabilities are in `to`.
    fn sort_out(&mut self, made: &mut Made) {
        let Paper { rows, pairs, to, alone, shared, ends, seen, kinds, .. } = self;
        [&mut *alone, shared, seen].into_iter().for_each(Vec::clear);
        ends.clear();
        kinds.clear();
        rows.retain(|x| x.2 > 0.0);
        rows.sort_unstable_by_key(|x| x.0);
        let mut n = 0;
        for behind in rows.chunk_by(|x, y| x.0 == y.0) {
            pairs.clear();
            pairs.extend(behind.iter().map(|x| (x.1, x.2)));
            let from = seen.len();
            merge(pairs, seen, made);
            let belief = &seen[from..];
            if belief.len() == 1 {
                alone.extend(seen.pop());
                continue;
            }
            let known = kinds.iter().filter(|x| x.2).find(|x| same_law(&seen[x.0.clone()], belief, (belief[0].1, seen[x.0.start].1), made)).map(|x| x.1);
            kinds.push((from..seen.len(), known.unwrap_or(n), known.is_none()));
            n += known.is_none() as usize;
        }
        for kind in 0..n {
            // `pairs` takes the weights of one next state in all beliefs of this kind.
            let all = || kinds.iter().filter(|x| x.1 == kind).map(|x| &seen[x.0.clone()]);
            for k in 0..all().next().map_or(0, <[_]>::len) {
                pairs.clear();
                pairs.extend(all().map(|x| x[k]));
                made.added += all_of(pairs.len());
                shared.push((pairs[0].0, total(pairs.len(), |k| pairs[k].1)));
            }
            ends.push(shared.len() as u32);
        }
        pairs.clear();
        pairs.append(alone);
        merge(pairs, alone, made);
        for x in alone.iter_mut().filter(|x| shared.iter().all(|y| y.0 != x.0)) {
            // Every observation gives this state away.
            if let Some(all) = to.iter().find(|y| y.0 == x.0) {
                x.1 = all.1;
            }
        }
    }
}

impl Rows {
    fn new(width: usize) -> Rows {
        Rows { width, at: Vec::new(), numbers: Vec::new() }
    }

    fn find(&self, state: u32) -> Option<usize> {
        self.at.get(state as usize).and_then(|&k| (k as usize).checked_sub(1))
    }

    /// A row of zeros for a state that has none.
    fn add(&mut self, state: u32) -> usize {
        let k = self.numbers.len() / self.width;
        self.numbers.resize((k + 1) * self.width, 0.0);
        enter(&mut self.at, state, k);
        k
    }

    fn row(&self, k: usize) -> &[f64] {
        &self.numbers[k * self.width..(k + 1) * self.width]
    }

    fn row_mut(&mut self, k: usize) -> &mut [f64] {
        &mut self.numbers[k * self.width..(k + 1) * self.width]
    }

    /// The row of a state that has one.
    fn of(&self, state: u32) -> &[f64] {
        self.row(self.at[state as usize] as usize - 1)
    }
}

/// Number `k` for `state` in a list that counts from 1.
fn enter(at: &mut Vec<u32>, state: u32, k: usize) {
    if at.len() <= state as usize {
        at.resize(state as usize + 1, 0);
    }
    at[state as usize] = k as u32 + 1;
}

impl Places {
    fn beliefs(&self, later: &[Range<usize>; 3]) -> Beliefs<'_> {
        let [alone, shared, ends] = later.clone();
        Beliefs { alone: &self.pairs[alone], shared: &self.pairs[shared], ends: &self.ends[ends] }
    }

    /// Where the law of the next state behind an entry stands in `pairs`.
    fn law(&self, place: usize, entry: usize) -> Range<usize> {
        let place = &self.of[place];
        self.moves[place.moves.start + self.entries[place.entries + entry].1 as usize].clone()
    }

    /// The first entry from `from` on and before `entry` with the same law of the next state.
    fn twin(&self, place: usize, from: usize, entry: usize) -> Option<usize> {
        let entries = &self.entries[self.of[place].entries..];
        (from..entry).find(|&x| entries[x].1 == entries[entry].1)
    }

    /// The number of these beliefs and of this law among those of the state whose line is being written.
    fn entry(&mut self, new: &Place, beliefs: Beliefs, law: &[(u32, f64)], made: &mut Made) -> (u32, u32) {
        let known = self.laters[new.laters.start..].iter().position(|x| self.beliefs(x).same(beliefs, made));
        let later = known.unwrap_or_else(|| {
            let (from, end) = (self.pairs.len(), self.ends.len());
            self.pairs.extend(beliefs.alone.iter().chain(beliefs.shared));
            self.ends.extend_from_slice(beliefs.ends);
            let shared = from + beliefs.alone.len();
            self.laters.push([from..shared, shared..self.pairs.len(), end..self.ends.len()]);
            for &(s, _) in &self.pairs[from..] {
                if !self.next[new.next.start..].contains(&s) {
                    self.next.push(s);
                }
            }
            self.laters.len() - 1 - new.laters.start
        });
        let known = self.moves[new.moves.start..].iter().position(|x| same_law(&self.pairs[x.clone()], law, (1.0, 1.0), made));
        let moves = known.unwrap_or_else(|| {
            self.moves.push(self.pairs.len()..self.pairs.len() + law.len());
            self.pairs.extend_from_slice(law);
            self.moves.len() - 1 - new.moves.start
        });
        (later as u32, moves as u32)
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
        fn by_steps<T>(horizon: usize, new: impl Fn() -> T) -> Vec<T> {
            (0..=horizon).map(|_| new()).collect()
        }
        let (n, others) = (physics.n_actions(agent), physics.n_actions(1 - agent));
        let entries = [n * others, n];
        Side {
            agent,
            n,
            others,
            gamma,
            physics: physics.clone(),
            events: Vec::new(),
            averages: Vec::new(),
            rewards: entries.map(Rows::new),
            places: Default::default(),
            uppers: entries.map(|x| by_steps(horizon, || Rows::new(x + n + 1))),
            lowers: entries.map(|x| by_steps(horizon, || Rows::new(x + n))),
            lowered: entries.map(|_| by_steps(horizon, Vec::new)),
            kept: [0, 1].map(|_| entries.map(|_| by_steps(horizon, Vec::new))),
            firsts: Vec::new(),
            by_onward: FxHashMap::default(),
            pads,
            made: Made::default(),
            paper: Paper::default(),
        }
    }

    pub fn horizon(&self) -> usize {
        self.pads.len() - 1
    }

    /// What all entries made so far have taken: products, and numbers added up and compared.
    pub fn table_products(&self) -> u64 {
        self.made.all()
    }

    /// What rounding may explain in an entry with r steps to go.
    pub fn pad(&self, r: usize) -> f64 {
        self.pads[r]
    }

    // ------------------------------------------------------------ the physics as one agent sees it

    fn joint(&self, a: usize, b: usize) -> [usize; 2] {
        if self.agent == 0 { [a, b] } else { [b, a] }
    }

    /// Entries for each own action: one for every action of the other agent, or all together if it is at level 0.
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
        self.laws(state, a, 0, true);
        let (share, agent, laws) = (self.share(true), self.agent, &self.paper.laws);
        let reward = total(laws.len(), |b| share * expected(&laws[b].1, agent));
        self.sights(a, true, false);
        let rows = &mut self.paper.rows;
        let mut own = (self.others + rows.len()) as u64;
        rows.retain(|x| x.2 > 0.0);
        rows.sort_unstable_by_key(|x| (x.0, x.1));
        let rows = rows.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)).map(|x| {
            own += all_of(x.len());
            (x[0].0, x[0].1, total(x.len(), |k| x[k].2))
        });
        let rows = rows.collect();
        let x = Rc::new(Average { reward, rows, own });
        self.averages[state as usize].as_mut().unwrap()[a] = Some(x.clone());
        x
    }

    /// Writes down what the joint actions behind an entry lead to.
    fn laws(&mut self, state: u32, a: usize, entry: usize, known: bool) {
        self.paper.laws.clear();
        for b in if known { 0..self.others } else { entry..entry + 1 } {
            let law = self.physics.transition(state, self.joint(a, b));
            self.paper.laws.push((b, law));
        }
    }

    /// Writes down (own observation, next state, probability of both) for each outcome of `Paper::laws`, own action `a`. With `first` a next state is
    /// the first of its kind; `place` has asked for all of them.
    fn sights(&mut self, a: usize, known: bool, first: bool) {
        let mut rows = std::mem::take(&mut self.paper.rows);
        rows.clear();
        for (b, law) in &self.paper.laws {
            let (joint, share) = (self.joint(a, *b), self.share(known));
            for t in law.iter().filter(|t| t.p > 0.0 && !self.physics.terminal(t.to)) {
                let to = if first { self.firsts[t.to as usize] - 1 } else { t.to };
                rows.extend(self.physics.observe(t.to, joint, self.agent).iter().map(|&(o, l)| (o, to, share * (t.p * l))));
            }
        }
        self.paper.rows = rows;
    }

    /// The first state met that leads on in the same way as this one.
    pub fn first(&mut self, state: u32) -> u32 {
        if let Some(first) = self.firsts.get(state as usize).and_then(|x| x.checked_sub(1)) {
            return first;
        }
        let first = match onward(&*self.physics, state) {
            Some(way) => {
                self.made.products += 1;
                *self.by_onward.entry(way).or_insert(state)
            }
            None => state,
        };
        enter(&mut self.firsts, state, first as usize);
        first
    }

    // ------------------------------------------------------------ the tables

    /// The expected rewards at a state, by entry.
    pub fn rewards(&mut self, state: u32, known: bool) -> &[f64] {
        let row = self.reward_row(state, known);
        self.rewards[known as usize].row(row)
    }

    fn reward_row(&mut self, state: u32, known: bool) -> usize {
        let state = self.first(state);
        if let Some(row) = self.rewards[known as usize].find(state) {
            return row;
        }
        let (n, others) = (self.n, self.others);
        self.made.products += (n * others) as u64;
        if known {
            let (all, share) = (self.reward_row(state, false), self.share(true));
            let [all_of, mean] = &mut self.rewards;
            let row = mean.add(state);
            let all = all_of.row(all).chunks_exact(others);
            mean.row_mut(row).iter_mut().zip(all).for_each(|(x, all)| *x = total(others, |b| share * all[b]));
            return row;
        }
        let row = self.rewards[0].add(state);
        for (a, b) in (0..n).flat_map(|a| (0..others).map(move |b| (a, b))) {
            let law = self.physics.transition(state, self.joint(a, b));
            self.rewards[0].row_mut(row)[a * others + b] = expected(&law, self.agent);
        }
        row
    }

    fn place(&mut self, state: u32, known: bool) -> usize {
        let state = self.first(state);
        if let Some(p) = self.places[known as usize].at.get(state as usize).and_then(|&p| (p as usize).checked_sub(1)) {
            return p;
        }
        let share = self.share(known);
        let of = &self.places[known as usize];
        let mut new = Place { entries: of.entries.len(), laters: of.laters.len()..0, moves: of.moves.len()..0, next: of.next.len()..0 };
        let width = self.width(known);
        for (a, entry) in (0..self.n * width).map(|x| (x / width, x % width)) {
            self.laws(state, a, entry, known);
            self.paper.pairs.clear();
            let laws = std::mem::take(&mut self.paper.laws);
            for (_, law) in &laws {
                let from = self.paper.pairs.len();
                for t in law.iter().filter(|t| t.p > 0.0) {
                    if self.physics.terminal(t.to) {
                        continue;
                    }
                    let to = self.first(t.to);
                    // The products are those of the different next states.
                    self.made.products += (known && self.paper.pairs[from..].iter().all(|x| x.0 != to)) as u64;
                    self.paper.pairs.push((to, share * t.p));
                }
            }
            self.paper.laws = laws;
            let Paper { pairs, to, .. } = &mut self.paper;
            to.clear();
            merge(pairs, to, &mut self.made);
            if to.len() > 1 {
                self.sights(a, known, true);
                self.made.products += self.paper.rows.len() as u64;
                self.paper.sort_out(&mut self.made);
            } else {
                // With one next state every observation gives it away.
                let Paper { alone, shared, ends, to, .. } = &mut self.paper;
                alone.clone_from(to);
                shared.clear();
                ends.clear();
            }
            let (places, Paper { alone, shared, ends, to, .. }) = (&mut self.places[known as usize], &self.paper);
            let entry = places.entry(&new, Beliefs { alone, shared, ends }, to, &mut self.made);
            places.entries.push(entry);
        }
        let places = &mut self.places[known as usize];
        (new.laters.end, new.moves.end, new.next.end) = (places.laters.len(), places.moves.len(), places.next.len());
        enter(&mut places.at, state, places.of.len());
        places.of.push(new);
        places.of.len() - 1
    }

    fn upper(&mut self, r: usize, state: u32, known: bool) -> usize {
        let state = self.first(state);
        let k = known as usize;
        if let Some(row) = self.uppers[k][r].find(state) {
            return row;
        }
        let (n, width) = (self.n, self.width(known));
        let rewards = (r > 0).then(|| self.reward_row(state, known));
        let place = (r > 1).then(|| self.place(state, known));
        for i in place.map_or(0..0, |p| self.places[k].of[p].next.clone()) {
            self.upper(r - 1, self.places[k].next[i], known);
        }
        let Side { uppers, places, made, paper: Paper { later, terms, values, .. }, .. } = self;
        let (below, here) = uppers[k].split_at_mut(r);
        let row = here[0].add(state);
        let (entries, best) = here[0].row_mut(row).split_at_mut(n * width);
        if let Some(rewards) = rewards {
            entries.copy_from_slice(self.rewards[k].row(rewards));
        }
        if let Some(place) = place {
            let (places, below) = (&places[k], &below[r - 1]);
            let place = &places.of[place];
            later.clear();
            for x in &places.laters[place.laters.clone()] {
                // At most n - 1 actions are left out one after the other: together less than half of the pad.
                let best = places.beliefs(x).best(self.pads[r] / (2 * n) as f64, terms, values, made, |s| {
                    let below = &below.of(s)[n * width..];
                    (&below[..n], below[n])
                });
                later.push(self.gamma * best + self.pads[r]);
            }
            for (x, &(k, law)) in entries.iter_mut().zip(&places.entries[place.entries..]) {
                *x += later[k as usize];
                // The reward and what comes later, unless every move ends the game.
                made.added += if places.moves[place.moves.start + law as usize].is_empty() { 0 } else { 2 };
            }
        }
        best.iter_mut().zip(entries.chunks_exact(width)).for_each(|(x, by_other)| *x = largest(by_other.iter().copied()));
        best[n] = largest(best[..n].iter().copied());
        row
    }

    fn lower(&mut self, r: usize, state: u32, a: usize, known: bool) -> usize {
        let state = self.first(state);
        let k = known as usize;
        let row = self.lowers[k][r].find(state);
        if let Some(row) = row.filter(|&row| self.lowered[k][r][row] >> a & 1 == 1) {
            return row;
        }
        let (own, all) = (a * self.width(known)..(a + 1) * self.width(known), self.n * self.width(known));
        let rewards = (r > 0).then(|| self.reward_row(state, known));
        let place = (r > 1).then(|| self.place(state, known));
        for entry in own.clone().filter(|_| place.is_some()) {
            let places = &self.places[k];
            if places.twin(place.unwrap(), own.start, entry).is_none() {
                for i in places.law(place.unwrap(), entry) {
                    self.lower(r - 1, self.places[k].pairs[i].0, a, known);
                }
            }
        }
        let row = row.unwrap_or_else(|| {
            self.lowered[k][r].push(0);
            self.lowers[k][r].add(state)
        });
        self.lowered[k][r][row] |= 1 << a;
        let (below, here) = self.lowers[k].split_at_mut(r);
        let (entries, worst) = here[0].row_mut(row).split_at_mut(all);
        if let Some(rewards) = rewards {
            entries[own.clone()].copy_from_slice(&self.rewards[k].row(rewards)[own.clone()]);
        }
        let later = &mut self.paper.later;
        later.clear();
        for entry in own.clone().filter(|_| place.is_some()) {
            // Entries with the same law of the next state share what comes later.
            let places = &self.places[k];
            let law = &places.pairs[places.law(place.unwrap(), entry)];
            self.made.added += if law.is_empty() { 0 } else { 2 };
            let x = match places.twin(place.unwrap(), own.start, entry) {
                Some(twin) => later[twin - own.start],
                None => {
                    self.made.products += law.len() as u64;
                    self.gamma * total(law.len(), |i| law[i].1 * below[r - 1].of(law[i].0)[all + a]) - self.pads[r]
                }
            };
            later.push(x);
            entries[entry] += x;
        }
        worst[a] = entries[own].iter().copied().fold(f64::INFINITY, min);
        row
    }

    /// `lower` for every own action.
    fn lower_all(&mut self, r: usize, state: u32, known: bool) -> usize {
        let state = self.first(state);
        let done = &self.lowered[known as usize][r];
        match self.lowers[known as usize][r].find(state).filter(|&row| done[row] == (1 << self.n) - 1) {
            Some(row) => row,
            None => (0..self.n).map(|a| self.lower(r, state, a, known)).last().expect("an own action"),
        }
    }

    pub fn pair(&mut self, r: usize, state: u32) -> Pair<'_> {
        let (up, lo) = (self.upper(r, state, false), self.lower_all(r, state, false));
        let entries = self.n * self.others;
        Pair { up: &self.uppers[0][r].row(up)[..entries], lo: &self.lowers[0][r].row(lo)[..entries] }
    }

    /// Against level 0's law, by the own first action: lower bounds of repeating it, and upper bounds.
    pub fn known(&mut self, r: usize, state: u32) -> (&[f64], &[f64]) {
        let (lo, up) = (self.lower_all(r, state, true), self.upper(r, state, true));
        let n = self.n;
        (&self.lowers[1][r].row(lo)[n..], &self.uppers[1][r].row(up)[n..2 * n])
    }

    /// By own first action: an upper bound on the return from `state` with r steps to go. `known`: against level 0's law, else whatever the
    /// other agent does.
    pub fn best(&mut self, r: usize, state: u32, known: bool) -> Rc<[f64]> {
        if let Some(x) = slot(&mut self.kept[0][known as usize][r], state as usize) {
            return x.clone();
        }
        let (row, from) = (self.upper(r, state, known), self.n * self.width(known));
        let x: Rc<[f64]> = self.uppers[known as usize][r].row(row)[from..from + self.n].into();
        self.kept[0][known as usize][r][state as usize] = Some(x.clone());
        x
    }

    /// By own action: a lower bound on the return of repeating it.
    pub fn repeated(&mut self, r: usize, state: u32, known: bool) -> Rc<[f64]> {
        if let Some(x) = slot(&mut self.kept[1][known as usize][r], state as usize) {
            return x.clone();
        }
        let (row, from) = (self.lower_all(r, state, known), self.n * self.width(known));
        let x: Rc<[f64]> = self.lowers[known as usize][r].row(row)[from..].into();
        self.kept[1][known as usize][r][state as usize] = Some(x.clone());
        x
    }

    /// `best` and `repeated`, whatever the other agent does.
    pub fn above(&mut self, r: usize, state: u32) -> Rc<[f64]> {
        self.best(r, state, false)
    }

    pub fn below(&mut self, r: usize, state: u32) -> Rc<[f64]> {
        self.repeated(r, state, false)
    }

    /// What `a` can lead to: every law of the next state once, with the smallest expected reward that comes with it.
    pub fn moves(&mut self, state: u32, a: usize, known: bool) -> Vec<(f64, Box<[(u32, f64)]>)> {
        let (place, row, width) = (self.place(state, known), self.reward_row(state, known), self.width(known));
        let (places, rewards) = (&self.places[known as usize], self.rewards[known as usize].row(row));
        let place = &places.of[place];
        let mut least: Vec<Option<f64>> = vec![None; place.moves.len()];
        for entry in a * width..(a + 1) * width {
            let (law, reward) = (&mut least[places.entries[place.entries + entry].1 as usize], rewards[entry]);
            *law = Some(law.map_or(reward, |x| min(x, reward)));
        }
        least.iter().zip(&places.moves[place.moves.clone()]).filter_map(|(x, law)| x.map(|x| (x, places.pairs[law.clone()].into()))).collect()
    }
}

/// The expected reward of an agent.
fn expected(law: &[Trans], agent: usize) -> f64 {
    total(law.len(), |k| law[k].p * law[k].r[agent])
}
