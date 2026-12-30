//! `density FILE --game --joined`: agent i's decisions with the models of the other agent at one physical state joined into one.
//!
//! What a plan of agent i returns depends on the models of agent j only through one table: for every physical state now, how likely every sequence of
//! j's actions is after every sequence of j's own observations. The return is linear in these numbers, so the tables of all solved models at a state are
//! added up, weighted with agent i's belief, and one model with random actions takes the place of all of them (`Mix::acts`). Models that act alike for the
//! rest of the look-ahead are one entry of this table, whatever they believe, and so are models that act alike along one path only. Nothing is lost.
//! With many steps to go this table is larger than a few models are. So solved models go on one by one, each with one number, until no more than
//! `Shape::steps` are left, and also later where fewer than `Shape::least` of them meet.
//! Where a model is not solved, its mass stands as `open` at the place where it was left. Of whose it is only the set of actions is kept that are still
//! possible for it.
//!
//! The search works in rounds. A round lays out agent i's histories from the present tables, with the actions that the rounds before have opened, and
//! compares the leader, the own action whose lower value exceeds the upper values of the others by most, with every other action:
//! - Settled mass goes on through an opened action; under one that is not opened it is bounded by the tables over states and first actions of both.
//! - Open mass stays where it is. For the upper value of an own action j does the best for it in every state, among the actions that are possible now, and
//!   later among all. For the lower value agent i keeps to one plan, the one of the settled mass, and j does the worst against this plan in every state.
//! - A model that is open at the decision itself, or that waits at a step of the past, plays one action, the same in all its states; it is charged with the
//!   worst one for the difference of the two own actions.
//!
//! If the leader is not proven, settled mass that waits in the plans of the leader and of its closest rival goes on; both plans take the action with the
//! largest upper value at every history behind. If none waits (`Rule::Falling`), the models are followed one by one along these two plans, the likeliest
//! first, to find the open ones by name (`Walk`). Those that one of the two plans meets with at least the probability p are solved. If there are none, p
//! falls to the probability of the likeliest open one, divided by `by` (`by` very large: p = 0, all of them are solved). With p = 0 the order counts:
//! with `Shape::earliest` only those are solved that the plans meet first, with `Shape::leader_first` those of the rival's plan only if the leader's has none.
//! `Rule::Met`: every model is solved as soon as its mass arrives anywhere, so no open mass is ever bounded. Which of the places that wait go on in a round is
//! chosen by what has to be solved for it (`Opening`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::rc::Rc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::density::IMPOSSIBLE;
use super::guards::{above, times};
use super::{bits, in_a_sum, quantized, undecided, Minds, SAME};
use crate::belief::Error;
use crate::num::{max, min};

#[cfg(test)]
#[path = "tests/density/definition.rs"]
pub(super) mod definition;

const ME: usize = 0;
/// The level of agent i in the counters.
const TOP: usize = 2;
/// All observations of the other agent.
const ALL: u64 = u64::MAX;
/// Values that differ by at most this part of the largest return are equal where one has to be picked.
const NEAR: f64 = 1e-10;

/// (state, weight), sorted by state.
type Mass = Vec<(u32, f64)>;
/// Own actions and observations since the decision.
type Path = Vec<(usize, u32)>;
/// Where a plan meets a model: (history, state, probability).
type Places = Vec<(u32, u32, f64)>;

/// What the models at one state do for the rest of the look-ahead.
#[derive(Clone, Default, Debug)]
struct Mix {
    /// The mass of models that are not solved: (the set of actions still possible for them, weight), sorted by the set.
    open: Vec<(u32, f64)>,
    /// Solved models that go on one by one: (item, weight), sorted by item.
    going: Vec<(u32, f64)>,
    /// What the other solved models play, sorted by action.
    acts: Vec<Played>,
}

/// `after`: by the observations that lead there what follows, each with all of `weight`; none at the last step. `asked`: the observations for which this is
/// known of all models here.
#[derive(Clone, Debug)]
struct Played {
    action: usize,
    weight: f64,
    asked: u64,
    after: Vec<(u64, Mix)>,
}

impl Played {
    fn times(&self, by: f64) -> Played {
        Played { action: self.action, weight: self.weight * by, asked: self.asked, after: self.after.iter().map(|(seen, mix)| (*seen, mix.times(by))).collect() }
    }
}

/// Adds to the entry of this name.
fn add_to(sorted: &mut Vec<(u32, f64)>, name: u32, weight: f64) {
    match sorted.binary_search_by_key(&name, |x| x.0) {
        Ok(k) => sorted[k].1 += weight,
        Err(k) => sorted.insert(k, (name, weight)),
    }
}

impl Mix {
    fn open(possible: u32, weight: f64) -> Mix {
        Mix { open: vec![(possible, weight)], ..Mix::default() }
    }

    /// How many weights it holds.
    fn size(&self) -> usize {
        self.open.len() + self.going.len() + self.acts.iter().map(|x| 1 + x.after.iter().map(|k| k.1.size()).sum::<usize>()).sum::<usize>()
    }

    fn total(&self) -> f64 {
        self.open.iter().chain(&self.going).map(|x| x.1).sum::<f64>() + self.acts.iter().map(|x| x.weight).sum::<f64>()
    }

    fn times(&self, by: f64) -> Mix {
        Mix { open: scaled(&self.open, by), going: scaled(&self.going, by), acts: self.acts.iter().map(|x| x.times(by)).collect() }
    }

    fn add(&mut self, other: &Mix, by: f64) {
        other.open.iter().for_each(|&(possible, w)| add_to(&mut self.open, possible, by * w));
        other.going.iter().for_each(|&(x, w)| add_to(&mut self.going, x, by * w));
        for x in &other.acts {
            match self.acts.binary_search_by_key(&x.action, |y| y.action) {
                Ok(k) => {
                    let y = &mut self.acts[k];
                    y.weight += by * x.weight;
                    y.asked &= x.asked;
                    for (seen, mix) in &x.after {
                        match y.after.binary_search_by_key(seen, |z| z.0) {
                            Ok(k) => y.after[k].1.add(mix, by),
                            Err(k) => y.after.insert(k, (*seen, mix.times(by))),
                        }
                    }
                }
                Err(k) => {
                    self.acts.insert(k, x.times(by));
                }
            }
        }
    }

    /// For one with the same `key`: the sum of the absolute differences of all weights.
    fn apart(&self, other: &Mix) -> f64 {
        let of = |x: &[(u32, f64)], y: &[(u32, f64)]| x.iter().zip(y).map(|(x, y)| (x.1 - y.1).abs()).sum::<f64>();
        let after = |(x, y): (&Played, &Played)| (x.weight - y.weight).abs() + x.after.iter().zip(&y.after).map(|(x, y)| x.1.apart(&y.1)).sum::<f64>();
        of(&self.open, &other.open) + of(&self.going, &other.going) + self.acts.iter().zip(&other.acts).map(after).sum::<f64>()
    }

    /// For one with the same `key`: whether it was asked everywhere about all that this one was asked about.
    fn asked_no_more(&self, other: &Mix) -> bool {
        self.acts.iter().zip(&other.acts).all(|(x, y)| x.asked & !y.asked == 0 && x.after.iter().zip(&y.after).all(|(x, y)| x.1.asked_no_more(&y.1)))
    }

    /// The numbers that tell it from others.
    fn key(&self, out: &mut Vec<u64>) {
        out.extend([self.open.len() as u64, self.going.len() as u64, self.acts.len() as u64]);
        self.open.iter().chain(&self.going).for_each(|x| out.extend([x.0 as u64, quantized(x.1)]));
        for x in &self.acts {
            out.extend([x.action as u64, quantized(x.weight), x.after.len() as u64]);
            for (seen, mix) in &x.after {
                out.push(*seen);
                mix.key(out);
            }
        }
    }
}

/// One own action at a history.
#[derive(Clone, Default)]
struct Own {
    opened: bool,
    /// The expected reward of the settled mass, and the histories behind: (own observation, history, probability).
    reward: f64,
    kids: Vec<(u32, u32, f64)>,
    /// What the tables say about the settled and about the open mass: lower and upper ends.
    settled: (f64, f64),
    open: (f64, f64),
    /// `Opening::Cheapest`: how many models have to be solved before its mass goes on, as it was known after so many `news`.
    asks: Option<(usize, usize)>,
}

struct Node {
    /// Steps to go.
    r: usize,
    paths: Vec<Path>,
    above: Vec<(u32, usize)>,
    mass: Vec<(u32, Mix)>,
    /// The same with the solved models joined, once an action was opened; and how many `news` there had been by then.
    joined: Option<(usize, Rc<[(u32, Mix)]>)>,
    acts: Vec<Own>,
    lo: Vec<f64>,
    up: Vec<f64>,
    act_lo: usize,
    act_up: usize,
    dirty: u32,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Rule {
    /// Every model is solved as soon as its mass arrives.
    Met,
    /// The probability from which on a model is solved falls to that of the likeliest open one, divided by `by`. `every`: also where nothing depends on it.
    Falling { by: f64, every: bool },
}

/// From when on solved models at one state are joined: with at most `steps` to go, and at least `least` of them. `opening`: with `Rule::Met`, which of the
/// places that wait go on in a round. With `Rule::Falling`, `earliest`: of the open models that are likely enough only those are solved in a round that the
/// plans meet first, with the most steps to go; `leader_first`: those of the rival's plan only if the leader's plan meets none.
#[derive(Clone, Copy)]
pub struct Shape {
    pub steps: usize,
    pub least: usize,
    pub opening: Opening,
    pub earliest: bool,
    pub leader_first: bool,
}

/// `Rule::Met` has to solve all models behind a place before its mass goes on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Opening {
    /// All places go on.
    All,
    /// The one with the largest width.
    Widest,
    /// Those that need no new solution, or if there are none the one with the most width for each model that has to be solved, one added to their number.
    Cheapest,
}

/// A solved model that is to be followed. The largest one is followed first: the likeliest, of equally likely ones the one with the smallest number, and of the
/// entries of one model the one that was found last.
struct Waiting {
    q: f64,
    item: u32,
    /// How many were found before it.
    found: u32,
    places: Places,
}

impl Ord for Waiting {
    fn cmp(&self, y: &Self) -> Ordering {
        self.q.total_cmp(&y.q).then(y.item.cmp(&self.item)).then(self.found.cmp(&y.found))
    }
}

impl PartialOrd for Waiting {
    fn partial_cmp(&self, y: &Self) -> Option<Ordering> {
        Some(self.cmp(y))
    }
}

impl PartialEq for Waiting {
    fn eq(&self, y: &Self) -> bool {
        self.cmp(y).is_eq()
    }
}

impl Eq for Waiting {}

/// The models on their way along the plan of the upper values that begins with this own action.
struct Walk {
    first: usize,
    /// Solved models that are to be followed.
    ahead: BinaryHeap<Waiting>,
    /// How many of them were found so far.
    found: u32,
    /// The probability with which open models were met, where something depends on what they do, and the most steps to go.
    met: BTreeMap<u32, (f64, usize)>,
    /// The largest of these probabilities. None of them ever falls.
    most: f64,
}

impl Walk {
    fn add(&mut self, item: u32, places: Places) {
        self.ahead.push(Waiting { q: places.iter().map(|x| x.2).sum(), item, found: self.found, places });
        self.found += 1;
    }
}

/// What came of a look at the open models.
enum Found {
    /// Models were solved, or more is known about what follows.
    More,
    Nothing,
}

/// Where agent i's own work goes, for the reader of the counts.
pub const KINDS: [&str; 8] = ["belief", "joining", "histories", "tables", "values", "margins", "choosing", "past"];

pub struct Joined {
    rule: Rule,
    shape: Shape,
    own: usize,
    others: usize,
    pub steps: Vec<(usize, u32)>,
    /// Agent i's belief about the states before the first of them.
    start: Mass,
    /// Agent i's belief: by item the mass that has come to the present, and the mass of open items that waits at a step of the past.
    now: BTreeMap<u32, Mass>,
    late: BTreeMap<(usize, u32), Mass>,
    /// By (step, state, the other's action): the next states with the probability of what agent i has seen then.
    laws: FxHashMap<(usize, u32, usize), Rc<[(u32, f64)]>>,
    /// By (step, state): the smallest and the largest probability of what agent i has seen since, by the other's action then.
    since: FxHashMap<(usize, u32), Rc<[(f64, f64)]>>,
    numbers: FxHashMap<u32, u32>,
    nodes: Vec<Node>,
    index: FxHashMap<Vec<u64>, Vec<u32>>,
    opened: FxHashMap<Path, u32>,
    /// By (item, steps to go): what its models do, as it was known at the last layout; with `Rule::Met` as it was known after so many `news`.
    known: FxHashMap<(u32, usize), (usize, Rc<Mix>)>,
    /// `Rule::Met`: the items that were solved, or whose successors were made, since the last layout: the number of the last time, and how many times in all.
    news: FxHashMap<u32, usize>,
    now_at: usize,
    /// The largest probability of a model that was met for the first time since the last layout and about which something was known already.
    grown: f64,
    /// Own actions that are proven worse than another one.
    out: u32,
    cutoff: f64,
    /// By (steps to go, state, set of actions of the other): the least and the largest return for each own action.
    ends: FxHashMap<(usize, u32, u32), Rc<[(f64, f64)]>>,
    /// For the plan of the leader: its lower value at a history; the return from (history, state) by what the other plays now, and against the worst of a set.
    low: FxHashMap<u32, f64>,
    went: FxHashMap<(u32, u32, usize), f64>,
    worst: FxHashMap<(u32, u32, u32), f64>,
    pub rounds: u64,
    pub layouts: u64,
    pub spent: [u64; KINDS.len()],
    /// The last comparison: leader, (rival, lower end of the lead), and the probability of what was seen, least and most.
    pub last: Compared,
    /// What the leader of the last comparison can lose at most, as a part of the largest return.
    pub loss: f64,
    /// The same as it was proven at the end of the last decision (`Joined::surely`); infinite if it did not end with a proof.
    pub proven: f64,
    /// Values are taken for equal up to this part of the largest return: `NEAR`, and 0 once a proof was not possible with it.
    near: f64,
    /// Every comparison since the start of the last decision, for the tests.
    #[cfg(test)]
    pub all: Vec<Compared>,
}

type Compared = (usize, Vec<(usize, f64)>, (f64, f64));

type Ahead = (Rc<[f64]>, Rc<[f64]>);

/// The first of the largest values, up to rounding, and rather one that is opened: which of two equal actions is taken does not depend on the order in
/// which numbers were added.
fn first_of(values: &[f64], near: f64, opened: impl Fn(usize) -> bool) -> usize {
    let least = values.iter().copied().fold(f64::NEG_INFINITY, max) - near;
    let equal = || (0..values.len()).filter(|&k| values[k] >= least);
    equal().find(|&k| opened(k)).or_else(|| equal().next()).expect("a value")
}

fn scaled(mass: &[(u32, f64)], share: f64) -> Mass {
    mass.iter().map(|&(s, w)| (s, w * share)).collect()
}

/// Joins two masses. How many numbers were added to one another.
fn joined(mass: &mut Mass, more: Mass) -> u64 {
    let apart = mass.len() + more.len();
    more.into_iter().for_each(|(s, w)| add_to(mass, s, w));
    2 * (apart - mass.len()) as u64
}

impl Joined {
    pub fn new(minds: &mut Minds, rule: Rule, shape: Shape, belief: Vec<(u32, Mass)>) -> Result<Joined, Error> {
        // With `Rule::Met` the models are needed by name until one step is left.
        let shape = if rule == Rule::Met { Shape { steps: shape.steps.min(2), ..shape } } else { shape };
        let mut new = Joined {
            rule,
            shape,
            own: minds.side[ME].n,
            others: minds.side[ME].others,
            steps: Vec::new(),
            start: Vec::new(),
            now: BTreeMap::new(),
            late: BTreeMap::new(),
            laws: FxHashMap::default(),
            since: FxHashMap::default(),
            numbers: FxHashMap::default(),
            nodes: Vec::new(),
            index: FxHashMap::default(),
            opened: FxHashMap::default(),
            known: FxHashMap::default(),
            news: FxHashMap::default(),
            now_at: 0,
            grown: 0.0,
            out: 0,
            cutoff: f64::INFINITY,
            ends: FxHashMap::default(),
            low: FxHashMap::default(),
            went: FxHashMap::default(),
            worst: FxHashMap::default(),
            rounds: 0,
            layouts: 0,
            spent: [0; KINDS.len()],
            last: (0, Vec::new(), (1.0, 1.0)),
            loss: f64::INFINITY,
            proven: f64::INFINITY,
            near: NEAR,
            #[cfg(test)]
            all: Vec::new(),
        };
        minds.guards.adds(belief.iter().map(|x| x.1.len()).sum());
        belief.iter().flat_map(|x| &x.1).for_each(|&(s, w)| add_to(&mut new.start, s, w));
        belief.into_iter().try_for_each(|(item, mass)| new.place(minds, 0, item, mass))?;
        Ok(new)
    }

    /// Books what agent i's level has counted since `from` under one kind.
    fn book(&mut self, minds: &Minds, from: u64, kind: usize) {
        self.spent[kind] += Self::own_count(minds) - from;
    }

    fn own_count(minds: &Minds) -> u64 {
        let c = &minds.counts;
        [&c.rows, &c.updates, &c.vectors, &c.lookups, &c.plans, &c.asked, &c.reads, &c.scaled, &c.equal, &c.added].iter().map(|x| x[TOP]).sum()
    }

    // ------------------------------------------------------------ the belief

    /// The mass of an item comes to a step of the past or to the present. Mass of a model whose actions are known goes on to the present.
    fn place(&mut self, minds: &mut Minds, step: usize, item: u32, mass: Mass) -> Result<(), Error> {
        if self.rule == Rule::Met && !minds.too_small(item) {
            minds.close(item)?;
        }
        // It comes to what is there at every place once.
        minds.guards.comes(1);
        if let Some(parts) = minds.items[item as usize].parts.clone() {
            minds.counts.added[TOP] += (parts.len() * mass.len()) as u64;
            return parts.iter().try_for_each(|&(part, share)| self.place(minds, step, part, scaled(&mass, share)));
        }
        if step == self.steps.len() {
            minds.counts.added[TOP] += joined(self.now.entry(item).or_default(), mass);
            return Ok(());
        }
        // Is it solved?
        minds.counts.reads[TOP] += 1;
        if !minds.items[item as usize].done {
            minds.counts.added[TOP] += joined(self.late.entry((step, item)).or_default(), mass);
            return Ok(());
        }
        let (a, o) = self.steps[step];
        let possible = minds.items[item as usize].possible;
        let q = 1.0 / possible.count_ones() as f64;
        let mut after: BTreeMap<u32, BTreeMap<u32, f64>> = BTreeMap::new();
        let mut added = 0;
        for (s, w) in mass {
            for b in bits(possible) {
                let event = minds.side[ME].event(s, a, b);
                minds.counts.updates[TOP] += event.next.len() as u64;
                for next in event.next.iter() {
                    let Some(&(_, p)) = next.own.iter().find(|y| y.0 == o) else { continue };
                    minds.counts.updates[TOP] += next.other.len() as u64;
                    added += next.other.len();
                    for &(seen, p_other) in next.other.iter() {
                        *after.entry(minds.advance(item, b, seen)?).or_default().entry(next.to).or_default() += w * q * next.p * p * p_other;
                    }
                }
            }
        }
        minds.guards.adds(added);
        after.into_iter().try_for_each(|(next, mass)| self.place(minds, step + 1, next, mass.into_iter().collect()))
    }

    /// Agent i has acted and observed.
    pub fn step(&mut self, minds: &mut Minds, a: usize, o: u32) -> Result<(), Error> {
        let (from, step) = (Self::own_count(minds), self.steps.len());
        self.steps.push((a, o));
        self.since.clear();
        let now = std::mem::take(&mut self.now);
        now.into_iter().try_for_each(|(item, mass)| self.place(minds, step, item, mass))?;
        self.book(minds, from, 0);
        Ok(())
    }

    /// Items of the belief that were solved: their mass goes on, or to their parts.
    fn place_again(&mut self, minds: &mut Minds) -> Result<(), Error> {
        let from = Self::own_count(minds);
        minds.counts.reads[TOP] += (self.late.len() + self.now.len()) as u64;
        let solved = |x: u32| minds.items[x as usize].done || minds.items[x as usize].parts.is_some();
        let late: Vec<(usize, u32)> = self.late.keys().copied().filter(|k| solved(k.1)).collect();
        let now: Vec<u32> = self.now.keys().copied().filter(|&x| minds.items[x as usize].parts.is_some()).collect();
        for k in late {
            let mass = self.late.remove(&k).unwrap();
            self.place(minds, k.0, k.1, mass)?;
        }
        for x in now {
            let mass = self.now.remove(&x).unwrap();
            self.place(minds, self.steps.len(), x, mass)?;
        }
        self.book(minds, from, 0);
        Ok(())
    }

    fn law(&mut self, minds: &mut Minds, step: usize, s: u32, b: usize) -> Rc<[(u32, f64)]> {
        if let Some(law) = self.laws.get(&(step, s, b)) {
            return law.clone();
        }
        let (a, o) = self.steps[step];
        let event = minds.side[ME].event(s, a, b);
        minds.counts.updates[TOP] += event.next.len() as u64;
        let law: Rc<[(u32, f64)]> = event.next.iter().filter_map(|x| x.own.iter().find(|y| y.0 == o).map(|y| (x.to, x.p * y.1))).collect();
        self.laws.insert((step, s, b), law.clone());
        law
    }

    fn since(&mut self, minds: &mut Minds, step: usize, s: u32) -> Rc<[(f64, f64)]> {
        if let Some(row) = self.since.get(&(step, s)) {
            return row.clone();
        }
        let mut row = vec![(0.0, 0.0); self.others];
        for (b, x) in row.iter_mut().enumerate() {
            for &(to, p) in self.law(minds, step, s, b).iter() {
                let (least, most) = if step + 1 == self.steps.len() {
                    (1.0, 1.0)
                } else {
                    let later = self.since(minds, step + 1, to);
                    minds.counts.reads[TOP] += 2 * later.len() as u64;
                    later.iter().fold((f64::INFINITY, 0.0), |(l, m), y| (min(l, y.0), max(m, y.1)))
                };
                *x = (x.0 + p * least, x.1 + p * most);
                minds.counts.vectors[TOP] += 2;
            }
        }
        let row: Rc<[(f64, f64)]> = row.into();
        self.since.insert((step, s), row.clone());
        row
    }

    /// The smallest and the largest probability of what agent i has seen, with this mass at a step of the past of an item with these possible actions.
    fn chance(&mut self, minds: &mut Minds, step: usize, possible: u32, mass: &[(u32, f64)]) -> (f64, f64) {
        let mut rows = vec![(0.0, 0.0); self.others];
        minds.guards.adds(mass.len());
        for &(s, w) in mass {
            let since = self.since(minds, step, s);
            bits(possible).for_each(|b| rows[b] = (rows[b].0 + w * since[b].0, rows[b].1 + w * since[b].1));
        }
        minds.counts.lookups[TOP] += 2 * mass.len() as u64 * possible.count_ones() as u64;
        minds.counts.reads[TOP] += 2 * possible.count_ones() as u64;
        bits(possible).fold((f64::INFINITY, 0.0), |(l, m), b| (min(l, rows[b].0), max(m, rows[b].1)))
    }

    /// By own action the least and the largest return from a state in `r` steps, where the other plays one of these actions now.
    fn ends(&mut self, minds: &mut Minds, r: usize, s: u32, possible: u32) -> Rc<[(f64, f64)]> {
        if let Some(ends) = self.ends.get(&(r, s, possible)) {
            return ends.clone();
        }
        let others = self.others;
        let ends: Rc<[(f64, f64)]> = if possible == self.anything() {
            let above = minds.side[ME].above(r, s).to_vec();
            minds.side[ME].below(r, s).iter().copied().zip(above).collect()
        } else {
            minds.counts.reads[TOP] += (2 * self.own) as u64 * possible.count_ones() as u64;
            let pair = minds.side[ME].pair(r, s);
            let of = |a: usize| bits(possible).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, m), b| (min(l, pair.lo[a * others + b]), max(m, pair.up[a * others + b])));
            (0..self.own).map(of).collect()
        };
        self.ends.insert((r, s, possible), ends.clone());
        ends
    }

    /// All actions of the other agent.
    fn anything(&self) -> u32 {
        (1 << self.others) - 1
    }

    // ------------------------------------------------------------ what models do

    /// The place of an observation of the other agent in a set of them.
    fn number(&mut self, o: u32) -> u64 {
        let next = self.numbers.len() as u32;
        let k = *self.numbers.entry(o).or_insert(next);
        assert!(k < 63, "too many observations of the other agent");
        1 << k
    }

    /// What the models of an item do in the next `r` steps, as far as it is known, with the weight 1.
    fn behavior(&mut self, minds: &mut Minds, x: u32, r: usize) -> Rc<Mix> {
        if let Some(known) = self.known.get(&(x, r)) {
            return known.1.clone();
        }
        let mix = if let Some(parts) = minds.items[x as usize].parts.clone() {
            let mut sum = Mix::default();
            minds.guards.adds(parts.len());
            for &(part, share) in parts.iter() {
                let part = self.behavior(minds, part, r);
                minds.counts.rows[TOP] += part.size() as u64;
                sum.add(&part, share);
            }
            sum
        } else if !minds.items[x as usize].done {
            Mix::open(minds.items[x as usize].possible, 1.0)
        } else {
            let possible = minds.items[x as usize].possible;
            let (q, mut acts) = (1.0 / possible.count_ones() as f64, Vec::new());
            for b in bits(possible) {
                let (asked, after) = if r > 1 { self.behind(minds, x, b, r - 1, q) } else { (ALL, Vec::new()) };
                acts.push(Played { action: b, weight: q, asked, after });
            }
            Mix { acts, ..Mix::default() }
        };
        // Each of these numbers is read from what is known about the models.
        minds.counts.reads[TOP] += mix.size() as u64;
        let mix = Rc::new(mix);
        self.known.insert((x, r), (self.now_at, mix.clone()));
        mix
    }

    /// What follows an action of an item, by the observations that lead to the same model, and all these observations. What was never asked for is open.
    fn behind(&mut self, minds: &mut Minds, x: u32, action: usize, r: usize, q: f64) -> (u64, Vec<(u64, Mix)>) {
        let mut next: Vec<(u32, u32)> = minds.items[x as usize].next.iter().filter(|y| y.0.0 == action).map(|y| (y.0.1, *y.1)).collect();
        next.sort_unstable();
        let mut kinds: Vec<(u32, u64)> = Vec::new();
        for (o, y) in next {
            let one = self.number(o);
            match kinds.iter_mut().find(|k| k.0 == y) {
                Some(kind) => kind.1 |= one,
                None => kinds.push((y, one)),
            }
        }
        if kinds.is_empty() {
            return (ALL, vec![(ALL, Mix::open(self.anything(), q))]);
        }
        let asked = kinds.iter().fold(0, |all, kind| all | kind.1);
        // Open models with the same possible actions are one.
        let (mut out, mut open): (Vec<(u64, Mix)>, Vec<(u32, u64)>) = (Vec::new(), Vec::new());
        for (y, seen) in kinds {
            let mix = self.behavior(minds, y, r);
            match mix.open[..] {
                [(possible, _)] if mix.acts.is_empty() => match open.iter_mut().find(|x| x.0 == possible) {
                    Some(x) => x.1 |= seen,
                    None => open.push((possible, seen)),
                },
                _ => out.push((seen, mix.times(q))),
            }
        }
        out.extend(open.into_iter().map(|(possible, seen)| (seen, Mix::open(possible, q))));
        if let [one] = &mut out[..] {
            one.0 = ALL;
        }
        out.sort_unstable_by_key(|x| x.0);
        (asked, out)
    }

    /// The mass at a history with the solved models at every state joined where that is asked for.
    fn join(&mut self, minds: &mut Minds, n: u32) -> Rc<[(u32, Mix)]> {
        if let Some(joined) = &self.nodes[n as usize].joined {
            return joined.1.clone();
        }
        let (from, r, mut mass) = (Self::own_count(minds), self.nodes[n as usize].r, self.nodes[n as usize].mass.clone());
        for (_, mix) in &mut mass {
            if r > self.shape.steps || mix.going.is_empty() || (mix.acts.is_empty() && mix.going.len() < self.shape.least) {
                continue;
            }
            minds.guards.adds(mix.going.len() + 1);
            for (x, w) in std::mem::take(&mut mix.going) {
                let one = self.behavior(minds, x, r);
                minds.counts.rows[TOP] += one.size() as u64;
                mix.add(&one, w);
            }
        }
        self.book(minds, from, 1);
        let mass: Rc<[(u32, Mix)]> = mass.into();
        self.nodes[n as usize].joined = Some((self.now_at, mass.clone()));
        mass
    }

    /// `Rule::Met`: solves every model that arrives behind an own action. What was joined before one of them was solved is joined again.
    fn arrive(&mut self, minds: &mut Minds, n: u32, a: usize) -> Result<(), Error> {
        let (from, r) = (Self::own_count(minds), self.nodes[n as usize].r);
        let asked = self.asked(minds, n, a);
        self.book(minds, from, 6);
        for (x, b, o) in asked {
            if !minds.items[x as usize].next.contains_key(&(b, o)) {
                self.tell(x);
            }
            // The model behind, and all that has taken its place.
            let (mut all, mut k) = (vec![minds.advance(x, b, o)?], 0);
            while k < all.len() {
                let y = all[k];
                if !minds.items[y as usize].done && minds.items[y as usize].parts.is_none() && !minds.too_small(y) {
                    minds.close(y)?;
                    self.tell(y);
                }
                all.extend(minds.items[y as usize].parts.iter().flat_map(|parts| parts.iter().map(|x| x.0)));
                k += 1;
            }
            let behind = all.iter().filter_map(|y| self.news.get(y)).copied().max().unwrap_or(0);
            let last = behind.max(self.news.get(&x).copied().unwrap_or(0));
            for (key, last) in all.into_iter().map(|y| ((y, r - 1), behind)).chain([((x, r), last)]) {
                if self.known.get(&key).is_some_and(|known| known.0 < last) {
                    self.known.remove(&key);
                }
            }
            if self.nodes[n as usize].joined.as_ref().is_some_and(|joined| joined.0 < last) {
                self.nodes[n as usize].joined = None;
            }
        }
        Ok(())
    }

    fn tell(&mut self, x: u32) {
        self.now_at += 1;
        self.news.insert(x, self.now_at);
    }

    // ------------------------------------------------------------ agent i's histories

    /// Lays out the histories again, from what is known by now, with every action opened that was opened before.
    fn lay_out(&mut self, minds: &mut Minds) -> Result<(), Error> {
        self.layouts += 1;
        self.grown = 0.0;
        self.nodes.clear();
        self.index.clear();
        self.known.clear();
        self.news.clear();
        self.now_at = 0;
        let (mut mass, mut open): (BTreeMap<u32, Mix>, FxHashMap<(u32, u32), u64>) = Default::default();
        minds.counts.reads[TOP] += self.now.len() as u64;
        for (&x, at) in &self.now {
            for &(s, w) in at {
                let mix = mass.entry(s).or_default();
                if minds.items[x as usize].done {
                    add_to(&mut mix.going, x, w);
                } else {
                    let possible = minds.items[x as usize].possible;
                    add_to(&mut mix.open, possible, w);
                    *open.entry((s, possible)).or_default() += 1;
                }
            }
        }
        minds.counts.added[TOP] += open.values().filter(|n| **n > 1).sum::<u64>();
        minds.guards.adds(self.now.values().map(Vec::len).sum());
        self.node(minds, minds.horizon, Vec::new(), mass.into_iter().collect());
        let mut todo = vec![0];
        while let Some(n) = todo.pop() {
            let opened = self.nodes[n as usize].paths.iter().filter_map(|path| self.opened.get(path)).fold(0, |all, set| all | set);
            for a in bits(opened) {
                if !self.nodes[n as usize].acts[a].opened {
                    todo.extend(self.open(minds, n, a)?);
                }
            }
        }
        self.bring_up(minds);
        Ok(())
    }

    fn node(&mut self, minds: &mut Minds, r: usize, path: Path, mass: Vec<(u32, Mix)>) -> u32 {
        let (from, own, others) = (Self::own_count(minds), self.own, self.others);
        let (mut acts, mut added) = (vec![Own::default(); own], 0);
        let ends = if r == 1 { 1 } else { 2 };
        for (s, mix) in &mass {
            let (mut played, mut entries, mut shared) = (vec![0.0; others], mix.acts.len(), false);
            mix.acts.iter().for_each(|x| played[x.action] += x.weight);
            for &(x, w) in &mix.going {
                let possible = minds.items[x as usize].possible;
                bits(possible).for_each(|b| played[b] += w / possible.count_ones() as f64);
                entries += possible.count_ones() as usize;
                shared |= possible.count_ones() > 1;
            }
            added += entries + others + mix.open.len();
            let met = played.iter().filter(|w| **w > 0.0).count();
            minds.counts.added[TOP] += if entries > met || shared { entries as u64 } else { 0 };
            {
                let pair = minds.side[ME].pair(r, *s);
                for ((b, w), a) in played.iter().enumerate().filter(|x| *x.1 > 0.0).flat_map(|x| (0..own).map(move |a| (x, a))) {
                    let to = &mut acts[a].settled;
                    *to = (to.0 + w * pair.lo[a * others + b], to.1 + w * pair.up[a * others + b]);
                }
            }
            minds.counts.lookups[TOP] += (met * own * ends) as u64;
            for &(possible, w) in &mix.open {
                let ends = self.ends(minds, r, *s, possible);
                for (act, end) in acts.iter_mut().zip(ends.iter()) {
                    act.open = (act.open.0 + w * end.0, act.open.1 + w * end.1);
                }
                minds.counts.lookups[TOP] += 2 * own as u64;
            }
        }
        minds.guards.adds(added);
        let n = self.nodes.len() as u32;
        self.nodes.push(Node { r, paths: vec![path], above: Vec::new(), mass, joined: None, acts, lo: vec![0.0; own], up: vec![0.0; own], act_lo: 0, act_up: 0, dirty: (1 << own) - 1 });
        self.book(minds, from, 3);
        n
    }

    /// The settled mass of a history goes on through an own action. The histories behind it.
    fn open(&mut self, minds: &mut Minds, n: u32, a: usize) -> Result<Vec<u32>, Error> {
        if self.rule == Rule::Met {
            self.arrive(minds, n, a)?;
        }
        let (r, mass) = (self.nodes[n as usize].r, self.join(minds, n));
        let (from, mut reward, mut added) = (Self::own_count(minds), 0.0, 0);
        let mut behind: BTreeMap<u32, BTreeMap<u32, Mix>> = BTreeMap::new();
        for (s, mix) in mass.iter() {
            for x in &mix.acts {
                let event = minds.side[ME].event(*s, a, x.action);
                reward += x.weight * event.reward;
                added += 1;
                minds.counts.added[TOP] += (event.reward != 0.0) as u64;
                for next in event.next.iter().filter(|_| !x.after.is_empty()) {
                    // An observation about which some of these models were never asked: then all of them are open behind it.
                    let unasked = self.unasked(minds, x.asked, &next.other);
                    added += next.other.len();
                    if unasked > 0.0 {
                        for &(o, p) in next.own.iter() {
                            add_to(&mut behind.entry(o).or_default().entry(next.to).or_default().open, self.anything(), x.weight * next.p * p * unasked);
                        }
                    }
                    for (seen, after) in &x.after {
                        let seen = if unasked > 0.0 { seen & x.asked } else { *seen };
                        let p_other = self.sum_of(minds, seen, &next.other);
                        if p_other <= 0.0 {
                            continue;
                        }
                        minds.counts.rows[TOP] += (next.own.len() * after.size()) as u64;
                        added += 1;
                        for &(o, p) in next.own.iter() {
                            behind.entry(o).or_default().entry(next.to).or_default().add(after, next.p * p * p_other);
                        }
                    }
                }
            }
            for &(x, w) in &mix.going {
                let possible = minds.items[x as usize].possible;
                let q = 1.0 / possible.count_ones() as f64;
                for b in bits(possible) {
                    let event = minds.side[ME].event(*s, a, b);
                    reward += w * q * event.reward;
                    added += 1;
                    minds.counts.added[TOP] += (event.reward != 0.0) as u64;
                    for next in event.next.iter() {
                        // What follows: the models, and what is open, which includes all that was never asked for.
                        let mut after: Vec<(u32, f64)> = Vec::new();
                        let mut open: Vec<(u32, f64)> = Vec::new();
                        for &(o, p) in next.other.iter() {
                            match minds.items[x as usize].next.get(&(b, o)) {
                                Some(&y) => add_to(&mut after, y, p),
                                None => add_to(&mut open, self.anything(), p),
                            }
                        }
                        minds.counts.added[TOP] += if next.other.len() > after.len() + open.len() { next.other.len() as u64 } else { 0 };
                        let mut parts = Vec::new();
                        after.iter().for_each(|&(y, p)| parts_of(minds, y, p, &mut parts));
                        minds.counts.reads[TOP] += parts.len() as u64;
                        let (going, left): (Vec<(u32, f64)>, Vec<(u32, f64)>) = parts.into_iter().partition(|y| minds.items[y.0 as usize].done);
                        left.iter().for_each(|&(y, p)| add_to(&mut open, minds.items[y as usize].possible, p));
                        minds.counts.added[TOP] += if left.len() > open.len() { left.len() as u64 } else { 0 };
                        minds.counts.rows[TOP] += (next.own.len() * (going.len() + open.len())) as u64;
                        added += next.other.len() + going.len() + left.len();
                        for &(o, p) in next.own.iter() {
                            let to = behind.entry(o).or_default().entry(next.to).or_default();
                            let w = w * q * next.p * p;
                            open.iter().for_each(|&(possible, share)| add_to(&mut to.open, possible, w * share));
                            going.iter().for_each(|&(y, share)| add_to(&mut to.going, y, w * share));
                        }
                    }
                }
            }
        }
        let (paths, mut kids, mut out) = (self.nodes[n as usize].paths.clone(), Vec::new(), Vec::new());
        minds.guards.adds(added);
        self.book(minds, from, 2);
        for (o, states) in behind {
            let from = Self::own_count(minds);
            let total: f64 = states.values().map(Mix::total).sum();
            let mass: Vec<(u32, Mix)> = states.into_iter().map(|(s, mix)| (s, mix.times(1.0 / total))).collect();
            let size: usize = mass.iter().map(|x| x.1.size()).sum();
            minds.counts.finished(TOP, size);
            minds.guards.adds(size + 2 * mass.len());
            let mut key = vec![r as u64 - 1];
            mass.iter().for_each(|(s, mix)| {
                key.push(*s as u64);
                mix.key(&mut key);
            });
            self.book(minds, from, 2);
            let after = |path: &Path| path.iter().copied().chain([(a, o)]).collect::<Path>();
            let kid = match self.there(minds, &key, &mass) {
                Some(kid) => {
                    self.nodes[kid as usize].paths.extend(paths.iter().map(after));
                    kid
                }
                None => {
                    let kid = self.node(minds, r - 1, after(&paths[0]), mass);
                    self.nodes[kid as usize].paths.extend(paths[1..].iter().map(after));
                    self.index.entry(key).or_default().push(kid);
                    kid
                }
            };
            self.nodes[kid as usize].above.push((n, a));
            kids.push((o, kid, total));
            out.push(kid);
        }
        let node = &mut self.nodes[n as usize];
        node.dirty |= 1 << a;
        minds.guards.adds(kids.len() + 2);
        (node.acts[a].opened, node.acts[a].reward, node.acts[a].kids) = (true, reward, kids);
        Ok(out)
    }

    /// The history that takes the place of a new one with this mass. The numbers of the key are rounded, so what they say is held against the masses: a plan
    /// returns at most the sum of their differences less, or more, and `Minds::rounding` holds `SAME` of the largest return for each step.
    fn there(&self, minds: &mut Minds, key: &[u64], mass: &[(u32, Mix)]) -> Option<u32> {
        let guards = &mut minds.guards;
        self.index.get(key)?.iter().copied().find(|&kid| {
            let known = &self.nodes[kid as usize].mass;
            let apart: f64 = known.iter().zip(mass).map(|(x, y)| x.1.apart(&y.1)).sum();
            guards.children.work += mass.iter().map(|x| 2 * x.1.size() as u64).sum::<u64>();
            guards.children.says(apart <= SAME, apart, || format!("a history with {} steps to go for another one, apart by {apart:e}", self.nodes[kid as usize].r))
                && guards.covers.says(known.iter().zip(mass).all(|(x, y)| x.1.asked_no_more(&y.1)), 0.0, || format!("a history with {} steps to go whose models were asked about more than those of the one in the place of which it would come", self.nodes[kid as usize].r))
        })
    }

    /// The probability of all observations of the other agent about which some of the models that act here were never asked. One that such a model holds
    /// impossible is among them.
    fn unasked(&self, minds: &mut Minds, asked: u64, other: &[(u32, f64)]) -> f64 {
        if asked == ALL {
            return 0.0;
        }
        let of: f64 = other.iter().filter(|y| !self.numbers.get(&y.0).is_some_and(|k| asked >> k & 1 == 1)).map(|y| y.1).sum();
        minds.guards.covers.work += other.len() as u64;
        minds.guards.covers.says(of <= 0.0, 0.0, || format!("what follows an observation of the probability {of} is not known"));
        of
    }

    /// The probability of a set of observations of the other agent.
    fn sum_of(&self, minds: &mut Minds, seen: u64, other: &[(u32, f64)]) -> f64 {
        if seen == ALL {
            return 1.0;
        }
        let of: Vec<f64> = other.iter().filter(|y| self.numbers.get(&y.0).is_some_and(|k| seen >> k & 1 == 1)).map(|y| y.1).collect();
        minds.counts.added[TOP] += in_a_sum(&of);
        of.iter().sum()
    }

    /// The values of all histories, the deepest first. Under an opened action the lower one is a guide alone: the open mass is charged there with the
    /// repetition of the action.
    fn bring_up(&mut self, minds: &mut Minds) {
        let from = Self::own_count(minds);
        let near = self.near * minds.largest[ME];
        let mut todo: BTreeSet<(usize, u32)> = self.nodes.iter().zip(0..).filter(|x| x.0.dirty != 0).map(|x| (x.0.r, x.1)).collect();
        while let Some((_, n)) = todo.pop_first() {
            let node = &self.nodes[n as usize];
            let ends: Vec<(usize, f64, f64)> = bits(node.dirty)
                .map(|a| {
                    let act = &node.acts[a];
                    let (mut lo, mut up) = if act.opened { (act.reward, act.reward) } else { act.settled };
                    for &(_, kid, p) in &act.kids {
                        let kid = &self.nodes[kid as usize];
                        lo += minds.gamma * p * kid.lo[kid.act_lo];
                        up += minds.gamma * p * kid.up[kid.act_up];
                    }
                    minds.counts.vectors[TOP] += 2 * act.kids.len() as u64;
                    minds.counts.added[TOP] += if act.kids.is_empty() { 2 } else { 4 };
                    (a, lo + act.open.0, up + act.open.1)
                })
                .collect();
            let node = &mut self.nodes[n as usize];
            node.dirty = 0;
            for (a, lo, up) in ends {
                (node.lo[a], node.up[a]) = (lo, up);
            }
            let opened = |a: usize| node.acts[a].opened;
            (node.act_lo, node.act_up) = (first_of(&node.lo, near, opened), first_of(&node.up, near, opened));
            minds.counts.reads[TOP] += 2 * self.own as u64;
            minds.counts.reads[TOP] += node.above.len() as u64;
            for (above, a) in node.above.clone() {
                let above_node = &mut self.nodes[above as usize];
                above_node.dirty |= 1 << a;
                todo.insert((above_node.r, above));
            }
        }
        self.book(minds, from, 4);
    }

    // ------------------------------------------------------------ the leader against the others

    /// From state `s` at history `n`, the other playing `b` now: what agent i's plan that begins with `a` returns against the worst that it does later.
    fn returned(&mut self, minds: &mut Minds, n: u32, a: usize, s: u32, b: usize) -> f64 {
        let r = self.nodes[n as usize].r;
        if !self.nodes[n as usize].acts[a].opened {
            return minds.side[ME].pair(r, s).lo[a * self.others + b];
        }
        let event = minds.side[ME].event(s, a, b);
        let mut value = 0.0;
        for (to, p, o, p_own) in event.next.iter().flat_map(|x| x.own.iter().map(move |y| (x.to, x.p, y.0, y.1))) {
            let kid = self.nodes[n as usize].acts[a].kids.iter().find(|k| k.0 == o).map(|k| k.1);
            // After an observation that no settled model can cause agent i repeats its action.
            let later = match kid {
                Some(kid) => self.worst_at(minds, kid, to, self.anything()),
                None => minds.side[ME].below(r - 1, to)[a],
            };
            value += p * p_own * later;
            minds.counts.vectors[TOP] += 1;
        }
        minds.counts.added[TOP] += (event.reward != 0.0) as u64;
        event.reward + minds.gamma * value
    }

    /// The same, kept. The plan has one action at each history.
    fn went(&mut self, minds: &mut Minds, n: u32, a: usize, s: u32, b: usize) -> f64 {
        if let Some(&x) = self.went.get(&(n, s, b)) {
            return x;
        }
        let x = self.returned(minds, n, a, s, b);
        #[cfg(test)]
        self.compare_with_the_definition(minds, n, a, s, b, x);
        self.went.insert((n, s, b), x);
        x
    }

    /// From a state at a history behind the decision: what the plan returns against the worst action of a set, and the worst later.
    fn worst_at(&mut self, minds: &mut Minds, n: u32, s: u32, possible: u32) -> f64 {
        let (r, a) = (self.nodes[n as usize].r, self.nodes[n as usize].act_lo);
        if !self.nodes[n as usize].acts[a].opened {
            return self.ends(minds, r, s, possible)[a].0;
        }
        if let Some(&x) = self.worst.get(&(n, s, possible)) {
            return x;
        }
        minds.counts.reads[TOP] += possible.count_ones() as u64;
        let x = bits(possible).map(|b| self.went(minds, n, a, s, b)).fold(f64::INFINITY, min);
        self.worst.insert((n, s, possible), x);
        x
    }

    /// The lower value of the leader's plan at a history behind the decision.
    fn low_at(&mut self, minds: &mut Minds, n: u32) -> f64 {
        if let Some(&x) = self.low.get(&n) {
            return x;
        }
        let a = self.nodes[n as usize].act_lo;
        let mut x = self.went_low(minds, n, a);
        if self.nodes[n as usize].acts[a].opened {
            let open: Vec<(u32, u32, f64)> = self.nodes[n as usize].mass.iter().flat_map(|(s, mix)| mix.open.iter().map(move |x| (*s, x.0, x.1))).collect();
            minds.counts.lookups[TOP] += open.len() as u64;
            for (s, possible, w) in open {
                x += w * self.worst_at(minds, n, s, possible);
            }
        } else {
            minds.counts.added[TOP] += 2;
            x += self.nodes[n as usize].acts[a].open.0;
        }
        self.low.insert(n, x);
        x
    }

    /// The same of the settled mass alone, under own action `a`.
    fn went_low(&mut self, minds: &mut Minds, n: u32, a: usize) -> f64 {
        let act = &self.nodes[n as usize].acts[a];
        if !act.opened {
            return act.settled.0;
        }
        let (mut x, kids) = (act.reward, act.kids.clone());
        minds.counts.vectors[TOP] += kids.len() as u64;
        minds.counts.added[TOP] += 1;
        for (_, kid, p) in kids {
            x += minds.gamma * p * self.low_at(minds, kid);
        }
        x
    }

    /// The upper value of the settled mass at the decision under own action `y`.
    fn went_high(&self, minds: &Minds, y: usize) -> f64 {
        let act = &self.nodes[0].acts[y];
        let up = |kid: u32| self.nodes[kid as usize].up[self.nodes[kid as usize].act_up];
        if act.opened { act.reward + act.kids.iter().map(|&(_, kid, p)| minds.gamma * p * up(kid)).sum::<f64>() } else { act.settled.1 }
    }

    /// The own action whose lower value exceeds the upper values of the others by most, or falls short of them by least.
    fn leader(&self, minds: &mut Minds) -> usize {
        let root = &self.nodes[0];
        let left: Vec<usize> = (0..self.own).filter(|&a| self.out >> a & 1 == 0).collect();
        let lead = |x: usize| root.lo[x] - left.iter().filter(|&&y| y != x).map(|&y| root.up[y]).fold(f64::NEG_INFINITY, max);
        // The largest two of the upper values tell all of these differences.
        minds.counts.reads[TOP] += 2 * left.len() as u64;
        minds.counts.added[TOP] += left.len() as u64;
        left[first_of(&left.iter().map(|&x| lead(x)).collect::<Vec<f64>>(), self.near * minds.largest[ME], |k| root.acts[left[k]].opened)]
    }

    /// Lower ends of the lead of own action `x` over every other one that is not out (`last`); what `x` can lose at most, as a part of the largest return; its
    /// closest rival.
    fn compare(&mut self, minds: &mut Minds, x: usize) -> (f64, usize) {
        let from = Self::own_count(minds);
        self.low.clear();
        self.went.clear();
        self.worst.clear();
        let others = self.others;
        let rivals: Vec<usize> = (0..self.own).filter(|&y| y != x && self.out >> y & 1 == 0).collect();
        let lower = self.went_low(minds, 0, x);
        let mut margins: Vec<f64> = rivals.iter().map(|&y| lower - self.went_high(minds, y)).collect();
        minds.counts.added[TOP] += 2 * rivals.len() as u64;
        for act in rivals.iter().map(|&y| &self.nodes[0].acts[y]).filter(|act| act.opened) {
            minds.counts.vectors[TOP] += act.kids.len() as u64;
            minds.counts.added[TOP] += 1;
        }
        // What waits at the decision plays one action, the same in all its states and against both.
        let open: Vec<(u32, Mass)> = self.now.iter().map(|z| (&minds.items[*z.0 as usize], z.1)).filter(|z| !z.0.done).map(|z| (z.0.possible, z.1.clone())).collect();
        minds.guards.adds(open.len() + self.late.len() + 2);
        for (possible, mass) in &open {
            let mut rows = vec![0.0; rivals.len() * others];
            for &(s, w) in mass {
                for b in bits(*possible) {
                    let went = self.went(minds, 0, x, s, b);
                    let up = &minds.side[ME].pair(minds.horizon, s).up;
                    rivals.iter().enumerate().for_each(|(k, &y)| rows[k * others + b] += w * (went - up[y * others + b]));
                }
            }
            let of = possible.count_ones() as usize;
            minds.counts.lookups[TOP] += (mass.len() * of * (1 + rivals.len())) as u64;
            minds.counts.reads[TOP] += (of * rivals.len()) as u64;
            minds.counts.added[TOP] += rivals.len() as u64;
            margins.iter_mut().zip(rows.chunks_exact(others)).for_each(|(m, row)| *m += bits(*possible).map(|b| row[b]).fold(f64::INFINITY, min));
        }
        let arrived: f64 = self.now.values().flatten().map(|x| x.1).sum();
        minds.counts.added[TOP] += self.now.values().map(|x| x.len() as u64).sum::<u64>();
        self.book(minds, from, 5);
        let from = Self::own_count(minds);
        let (mut least, mut most) = (arrived, arrived);
        let late: Vec<(usize, u32, Mass)> = self.late.iter().map(|x| (x.0.0, minds.items[x.0.1 as usize].possible, x.1.clone())).collect();
        let mut ahead: FxHashMap<(usize, u32), Ahead> = FxHashMap::default();
        for (step, possible, mass) in &late {
            // The sums over this mass have as many numbers as those of `chance`.
            let chance = self.chance(minds, *step, *possible, mass);
            (least, most) = (least + chance.0, most + chance.1);
            let mut rows = vec![0.0; rivals.len() * others];
            for &(s, w) in mass {
                let row = self.ahead(minds, *step, s, x, &rivals, &mut ahead).0;
                rows.iter_mut().zip(row.iter()).for_each(|(v, d)| *v += w * d);
            }
            let of = possible.count_ones() as usize * rivals.len();
            minds.counts.lookups[TOP] += (mass.len() * of) as u64;
            minds.counts.reads[TOP] += of as u64;
            minds.counts.added[TOP] += 2 + rivals.len() as u64;
            margins.iter_mut().zip(rows.chunks_exact(others)).for_each(|(m, row)| *m += bits(*possible).map(|b| row[b]).fold(f64::INFINITY, min));
        }
        self.book(minds, from, 7);
        self.last = (x, rivals.into_iter().zip(margins).collect(), (least, most));
        #[cfg(test)]
        self.all.push(self.last.clone());
        self.judge(minds)
    }

    /// What the margins of the last comparison say: which rivals are out, what the leader can lose, and its closest rival.
    fn judge(&mut self, minds: &mut Minds) -> (f64, usize) {
        self.rule_out(minds);
        let (x, margins, (least, most)) = &self.last;
        let charge = minds.rounding[ME] * most;
        minds.counts.reads[TOP] += margins.len() as u64;
        if margins.is_empty() {
            return (0.0, *x);
        }
        let k = first_of(&margins.iter().map(|m| -m.1).collect::<Vec<f64>>(), self.near * minds.largest[ME], |k| self.nodes[0].acts[margins[k].0].opened);
        let short = max(0.0, charge - margins[k].1);
        (if short > 0.0 { short / least / minds.largest[ME] } else { 0.0 }, margins[k].0)
    }

    // ------------------------------------------------------------ what is proven

    /// Rivals whose margin exceeds what rounding can explain are out, if it does so with all that a guard takes from it.
    fn rule_out(&mut self, minds: &mut Minds) {
        let charge = minds.rounding[ME] * self.last.2.1;
        let behind: Vec<(usize, f64)> = self.last.1.iter().copied().filter(|m| m.1 > charge).collect();
        if behind.is_empty() {
            return;
        }
        let (sure, needed) = (self.margins(minds), charge + self.doubt(minds));
        for (y, margin) in behind {
            let sure = sure[&y];
            if minds.guards.uppers.says(sure > needed, (margin - sure) / minds.largest[ME], || format!("own action {y} is behind by {margin:e}, for sure by {sure:e}, and has to be by more than {needed:e}")) {
                self.out |= 1 << y;
            }
        }
    }

    /// The margins of the last comparison against the true upper values. A history passes up the first of its values that are the largest up to `NEAR`; here it
    /// gets what this one lacks, with what the values behind it lack. A margin that is no number says nothing.
    fn margins(&self, minds: &mut Minds) -> FxHashMap<usize, f64> {
        let (mut known, gamma) = (FxHashMap::default(), minds.gamma);
        let mut sure = |&(y, margin): &(usize, f64)| (y, margin - self.lacks_behind(minds, gamma, 0, y, &mut known));
        self.last.1.iter().map(&mut sure).map(|(y, sure)| (y, if sure.is_finite() { sure } else { f64::NEG_INFINITY })).collect()
    }

    /// How much less than its largest value a history passes up.
    fn lacks(&self, minds: &mut Minds, gamma: f64, n: u32, known: &mut FxHashMap<u32, f64>) -> f64 {
        if let Some(&lacks) = known.get(&n) {
            return lacks;
        }
        let node = &self.nodes[n as usize];
        let values: Vec<f64> = (0..self.own).map(|a| node.up[a] + self.lacks_behind(minds, gamma, n, a, known)).collect();
        // The largest one, or none if one of them is no number.
        let most = values.iter().fold(f64::NEG_INFINITY, |most, &v| if most.is_nan() || v <= most { most } else { v });
        let lacks = most - node.up[node.act_up];
        minds.guards.uppers.work += 2 * self.own as u64;
        minds.guards.passed_up.0 += 1;
        minds.guards.passed_up.1 += (lacks != 0.0) as u64;
        known.insert(n, lacks);
        lacks
    }

    fn lacks_behind(&self, minds: &mut Minds, gamma: f64, n: u32, a: usize, known: &mut FxHashMap<u32, f64>) -> f64 {
        let act = &self.nodes[n as usize].acts[a];
        minds.guards.uppers.work += act.kids.len() as u64;
        act.kids.iter().map(|&(_, kid, p)| gamma * p * self.lacks(minds, gamma, kid, known)).sum()
    }

    /// What else can be missing in a margin of the last comparison: the parts of the density outside the certified cells may do the worst in both plans, and agent
    /// i's own sums and tables are rounded.
    fn doubt(&self, minds: &Minds) -> f64 {
        above([times(4.0 * minds.largest[ME], minds.lost(&self.start, &self.steps)), times(minds.slips(self.steps.len()), self.last.2.1)])
    }

    /// What the leader can lose at most, against the true worst of all rivals that are left, and this rival.
    fn surely(&self, minds: &mut Minds) -> (f64, usize) {
        let (x, _, (least, most)) = &self.last;
        let left = self.margins(minds).into_iter().filter(|m| self.out >> m.0 & 1 == 0);
        let Some((y, margin)) = left.min_by(|x, y| x.1.total_cmp(&y.1).then(x.0.cmp(&y.0))) else { return (0.0, *x) };
        let needed = above([times(minds.rounding[ME], *most), self.doubt(minds)]);
        // What was seen may have been less likely by what is lost.
        let lost = minds.lost(&self.start, &self.steps);
        (if margin >= needed { 0.0 } else { minds.losing((needed - margin).next_up(), *least, lost, self.steps.len()) }, y)
    }

    // ------------------------------------------------------------ the past

    /// From state `s` at a step of the past: by rival and by what the other did then, the lower end of the lead of `x` now, times the probability of what agent i has
    /// seen since; and by rival the least of them.
    fn ahead(&mut self, minds: &mut Minds, step: usize, s: u32, x: usize, rivals: &[usize], known: &mut FxHashMap<(usize, u32), Ahead>) -> Ahead {
        if let Some(ahead) = known.get(&(step, s)) {
            return ahead.clone();
        }
        let others = self.others;
        let mut rows = vec![0.0; rivals.len() * others];
        if step == self.steps.len() {
            for b in 0..others {
                let went = self.went(minds, 0, x, s, b);
                let up = &minds.side[ME].pair(minds.horizon, s).up;
                rivals.iter().enumerate().for_each(|(k, &y)| rows[k * others + b] = went - up[y * others + b]);
            }
            minds.counts.added[TOP] += 2 * rows.len() as u64;
        } else {
            for b in 0..others {
                for &(to, p) in self.law(minds, step, s, b).iter() {
                    let least = self.ahead(minds, step + 1, to, x, rivals, known).1;
                    least.iter().enumerate().for_each(|(k, v)| rows[k * others + b] += p * v);
                    minds.counts.vectors[TOP] += rivals.len() as u64;
                }
            }
        }
        minds.counts.reads[TOP] += rows.len() as u64;
        let least = rows.chunks_exact(others).map(|row| row.iter().copied().fold(f64::INFINITY, min)).collect();
        let ahead: Ahead = (rows.into(), least);
        known.insert((step, s), ahead.clone());
        ahead
    }

    // ------------------------------------------------------------ open models by name

    /// The action at a history of the plan of the upper values that begins with this own action.
    fn planned(&self, n: u32, first: usize) -> usize {
        if n == 0 { first } else { self.nodes[n as usize].act_up }
    }

    /// Where settled mass waits in a plan.
    fn waiting(&self, minds: &mut Minds, first: usize, narrow: f64, found: &mut Vec<(u32, usize, f64)>) {
        let mut todo: Vec<(u32, f64)> = vec![(0, 1.0)];
        while let Some((n, weight)) = todo.pop() {
            let (node, a) = (&self.nodes[n as usize], self.planned(n, first));
            let act = &node.acts[a];
            minds.counts.reads[TOP] += 1 + if act.opened { 2 * act.kids.len() as u64 } else { 3 };
            if act.opened {
                todo.extend(act.kids.iter().map(|&(_, kid, p)| (kid, weight * minds.gamma * p)));
            } else if node.r > 1 && weight * (act.settled.1 - act.settled.0) > narrow {
                let width = weight * (act.settled.1 - act.settled.0);
                match found.iter_mut().find(|x| (x.0, x.1) == (n, a)) {
                    Some(x) => x.2 += width,
                    None => found.push((n, a, width)),
                }
            }
        }
    }

    /// `Rule::Met`: which of the places that wait go on now.
    fn chosen(&mut self, minds: &mut Minds, spots: Vec<(u32, usize, f64)>) -> Vec<(u32, usize, f64)> {
        if self.rule != Rule::Met || self.shape.opening == Opening::All || spots.len() < 2 {
            return spots;
        }
        let mut worth: Vec<(f64, usize)> = Vec::new();
        for &(n, a, width) in &spots {
            let mut asks = 0;
            if self.shape.opening == Opening::Cheapest {
                minds.counts.reads[TOP] += 1;
                asks = match self.nodes[n as usize].acts[a].asks {
                    Some((at, asks)) if at == self.now_at => asks,
                    _ => self.asked(minds, n, a).into_iter().map(|(x, b, o)| self.unsolved(minds, x, b, o)).sum(),
                };
                self.nodes[n as usize].acts[a].asks = Some((self.now_at, asks));
            }
            worth.push((width / (1 + asks) as f64, asks));
        }
        minds.counts.reads[TOP] += 2 * spots.len() as u64;
        if self.shape.opening == Opening::Cheapest && worth.iter().any(|x| x.1 == 0) {
            return spots.into_iter().zip(worth).filter(|x| x.1.1 == 0).map(|x| x.0).collect();
        }
        let best = first_of(&worth.iter().map(|x| x.0).collect::<Vec<f64>>(), 0.0, |_| true);
        vec![spots[best]]
    }

    /// The models that the settled mass of a history reaches through an own action: (item, action, observation of the other).
    fn asked(&self, minds: &mut Minds, n: u32, a: usize) -> BTreeSet<(u32, usize, u32)> {
        let mut asked: BTreeSet<(u32, usize, u32)> = BTreeSet::new();
        for (s, x) in self.nodes[n as usize].mass.iter().flat_map(|(s, mix)| mix.going.iter().map(move |x| (*s, x.0))) {
            for b in bits(minds.items[x as usize].possible) {
                asked.extend(minds.side[ME].event(s, a, b).next.iter().flat_map(|next| next.other.iter().map(|y| (x, b, y.0))));
            }
        }
        minds.counts.reads[TOP] += asked.len() as u64;
        asked
    }

    /// How many models have to be solved for the successor of an item, one if it was not made yet.
    fn unsolved(&self, minds: &Minds, x: u32, b: usize, o: u32) -> usize {
        let Some(&y) = minds.items[x as usize].next.get(&(b, o)) else { return 1 };
        let mut parts = Vec::new();
        parts_of(minds, y, 1.0, &mut parts);
        parts.iter().filter(|part| !minds.items[part.0 as usize].done && !minds.too_small(part.0)).count()
    }

    /// The solved models of the belief at the start of a plan.
    fn walk(&self, minds: &mut Minds, first: usize) -> Walk {
        let mut walk = Walk { first, ahead: BinaryHeap::new(), found: 0, met: BTreeMap::new(), most: 0.0 };
        for (&x, mass) in self.now.iter().filter(|x| minds.items[*x.0 as usize].done) {
            minds.counts.added[TOP] += in_a_sum(mass);
            walk.add(x, mass.iter().map(|&(s, w)| (0, s, w)).collect());
        }
        walk
    }

    /// Follows the likeliest solved model through the action that the plan has at each of its places.
    fn follow(&mut self, minds: &mut Minds, walk: &mut Walk, every: bool) -> Result<(), Error> {
        let Some(Waiting { item: x, places: at, .. }) = walk.ahead.pop() else { return Ok(()) };
        let possible = minds.items[x as usize].possible;
        let (q, mut new, mut fresh) = (1.0 / possible.count_ones() as f64, 0, BTreeSet::new());
        for b in bits(possible) {
            let before: FxHashSet<u32> = minds.items[x as usize].next.keys().filter(|y| y.0 == b).map(|y| y.1).collect();
            let mut behind: BTreeMap<u32, BTreeMap<(u32, u32), f64>> = BTreeMap::new();
            for &(n, s, w) in &at {
                let a = self.planned(n, walk.first);
                if !self.nodes[n as usize].acts[a].opened {
                    continue;
                }
                let (event, kids) = (minds.side[ME].event(s, a, b), &self.nodes[n as usize].acts[a].kids);
                for next in event.next.iter() {
                    let mut after: Vec<(u32, f64)> = Vec::new();
                    for &(o, p) in next.other.iter() {
                        let y = minds.advance(x, b, o)?;
                        if !before.contains(&o) && told(minds, y, self.anything()) {
                            fresh.insert(y);
                        }
                        add_to(&mut after, y, p);
                    }
                    minds.counts.added[TOP] += if next.other.len() > after.len() { next.other.len() as u64 } else { 0 };
                    for (model, p_other) in after {
                        for &(o, p) in next.own.iter() {
                            let Some(kid) = kids.iter().find(|k| k.0 == o) else { continue };
                            *behind.entry(model).or_default().entry((kid.1, next.to)).or_default() += w * q * next.p * p * p_other;
                            minds.counts.rows[TOP] += 1;
                        }
                    }
                }
            }
            for (model, mass) in behind {
                if fresh.contains(&model) {
                    minds.counts.added[TOP] += if mass.len() > 1 { mass.len() as u64 } else { 0 };
                    self.grown = max(self.grown, mass.values().sum());
                }
                let mut parts = Vec::new();
                parts_of(minds, model, 1.0, &mut parts);
                minds.counts.added[TOP] += if parts.len() > 1 { (parts.len() * mass.len()) as u64 } else { 0 };
                minds.counts.reads[TOP] += parts.len() as u64;
                for (part, share) in parts {
                    let places: Places = mass.iter().map(|(&(n, s), w)| (n, s, w * share)).collect();
                    if minds.items[part as usize].done {
                        // Behind a history whose action is not opened nothing is met.
                        let places: Places = places.into_iter().filter(|y| self.nodes[y.0 as usize].acts[self.planned(y.0, walk.first)].opened).collect();
                        if !places.is_empty() {
                            minds.counts.added[TOP] += in_a_sum(&places);
                            walk.add(part, places);
                            new += 1;
                        }
                    } else if !minds.too_small(part) {
                        let (mut sum, mut most) = (Vec::new(), 0);
                        for (n, s, w) in places {
                            minds.counts.reads[TOP] += if every { 0 } else { 2 };
                            let depends = |(low, high): (f64, f64)| high > low;
                            let r = self.nodes[n as usize].r;
                            if every || depends(self.ends(minds, r, s, minds.items[part as usize].possible)[self.planned(n, walk.first)]) {
                                sum.push(w);
                                most = most.max(r);
                            }
                        }
                        if !sum.is_empty() {
                            let met = walk.met.entry(part).or_default();
                            minds.counts.added[TOP] += if met.0 > 0.0 { 1 + sum.len() as u64 } else { in_a_sum(&sum) };
                            // Is it the likeliest one now?
                            minds.counts.reads[TOP] += 1;
                            *met = (met.0 + sum.iter().sum::<f64>(), met.1.max(most));
                            walk.most = max(walk.most, met.0);
                        }
                    }
                }
            }
        }
        minds.counts.reads[TOP] += new;
        Ok(())
    }

    /// The open models that a plan meets, or that wait at the decision or in the past, with at least this probability.
    fn likely(walk: &Walk, both: &BTreeMap<u32, f64>, least: f64) -> Vec<u32> {
        let behind = walk.met.iter().filter(|x| x.1.0 + both.get(x.0).unwrap_or(&0.0) >= least).map(|x| *x.0);
        let mut all: Vec<u32> = behind.chain(both.iter().filter(|x| *x.1 >= least).map(|x| *x.0)).collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    /// `Shape::earliest`: of these models those at the decision and in the past, or if there are none those that the plans meet with the most steps to go.
    fn earliest(minds: &mut Minds, walks: &[Walk], both: &BTreeMap<u32, f64>, mut likely: Vec<u32>) -> Vec<u32> {
        let at = |z: &u32| if both.contains_key(z) { usize::MAX } else { walks.iter().filter_map(|walk| walk.met.get(z)).map(|met| met.1).max().unwrap_or(0) };
        minds.counts.reads[TOP] += likely.len() as u64;
        let first = likely.iter().map(at).max().expect("some of them are likely enough");
        likely.retain(|z| at(z) == first);
        likely
    }

    /// Follows the models along the plans of the leader `x` and of its rival `y`, and solves those that one of them meets with at least the present probability.
    fn look_at_open(&mut self, minds: &mut Minds, x: usize, y: usize, by: f64, every: bool) -> Result<Found, Error> {
        let most = self.last.2.1;
        let from = Self::own_count(minds);
        // Models at the decision and in the past count for both plans.
        let mut both: BTreeMap<u32, f64> = BTreeMap::new();
        for (&z, mass) in &self.now {
            if !minds.items[z as usize].done && !minds.too_small(z) {
                *both.entry(z).or_default() += mass.iter().map(|x| x.1).sum::<f64>();
                minds.counts.added[TOP] += in_a_sum(mass);
            }
        }
        let late: Vec<((usize, u32), Mass)> = self.late.iter().filter(|z| !minds.too_small(z.0.1)).map(|z| (*z.0, z.1.clone())).collect();
        for ((step, z), mass) in late {
            minds.counts.added[TOP] += 1;
            *both.entry(z).or_default() += self.chance(minds, step, minds.items[z as usize].possible, &mass).1;
        }
        let mut walks = [self.walk(minds, x), self.walk(minds, y)];
        let top = |walk: &Walk| walk.ahead.peek().map_or(0.0, |x| x.q);
        let waiting = both.values().copied().fold(0.0, max);
        let likeliest = |walks: &[Walk]| walks.iter().map(|x| x.most).fold(waiting, max);
        if walks.iter().all(|x| Self::likely(x, &both, self.cutoff * most * (1.0 - NEAR)).is_empty()) {
            // The likeliest open model is known once no model that is still to be followed is likelier.
            while let Some(k) = (0..2).max_by(|&j, &k| top(&walks[j]).total_cmp(&top(&walks[k]))).filter(|&k| top(&walks[k]) > max(likeliest(&walks), 1e-12 * most)) {
                self.follow(minds, &mut walks[k], every)?;
            }
            let likeliest = likeliest(&walks) / most;
            if likeliest <= 1e-12 || self.grown >= likeliest * most {
                self.book(minds, from, 6);
                return Ok(if self.grown > 0.0 { Found::More } else { Found::Nothing });
            }
            if likeliest < self.cutoff {
                self.cutoff = likeliest / by;
            }
        }
        let least = self.cutoff * most * (1.0 - NEAR);
        for walk in &mut walks {
            while top(walk) >= least && top(walk) > 0.0 {
                self.follow(minds, walk, every)?;
            }
        }
        self.book(minds, from, 6);
        if self.grown >= least {
            return Ok(Found::More);
        }
        minds.counts.reads[TOP] += both.len() as u64 + walks.iter().map(|x| x.met.len() as u64).sum::<u64>();
        let [of_leader, of_rival] = &walks;
        let mut likely = Self::likely(of_leader, &both, least);
        if likely.is_empty() || !self.shape.leader_first {
            likely.extend(Self::likely(of_rival, &both, least));
            likely.sort_unstable();
            likely.dedup();
        }
        if self.shape.earliest {
            likely = Self::earliest(minds, &walks, &both, likely);
        }
        likely.into_iter().try_for_each(|z| minds.close(z))?;
        self.place_again(minds)?;
        Ok(Found::More)
    }

    /// Works until an action is proven to lose at most `enough`: the action and what it can lose.
    pub fn decide(&mut self, minds: &mut Minds, enough: f64) -> Result<(usize, f64), Error> {
        self.opened.clear();
        #[cfg(test)]
        self.all.clear();
        (self.out, self.cutoff, self.loss, self.proven) = (0, f64::INFINITY, f64::INFINITY, f64::INFINITY);
        self.lay_out(minds)?;
        loop {
            minds.allowed()?;
            self.rounds += 1;
            let x = self.leader(minds);
            let (loss, mut y) = self.compare(minds, x);
            if self.last.2.1 <= 0.0 {
                // No model is left that can explain what the agent has seen. This happens only with single models in the place of a density.
                return Err(Error::Unsupported(IMPOSSIBLE.into()));
            }
            self.loss = loss;
            if loss <= enough {
                // The last word has the proof with the true worst rival and all that the guards take from it.
                let (proven, worst) = self.surely(minds);
                if minds.guards.rivals.says(proven <= enough, proven, || format!("after {} moves own action {x} can lose {proven:e} against {worst}, not {loss:e}", self.steps.len())) {
                    minds.charged(self.steps.len())?;
                    self.proven = proven;
                    return Ok((x, loss));
                }
                (self.loss, y) = (proven, worst);
                if self.told_apart(minds) {
                    continue;
                }
            }
            let (from, narrow) = (Self::own_count(minds), minds.narrow[ME] * self.last.2.0);
            let mut spots = Vec::new();
            self.waiting(minds, x, narrow, &mut spots);
            self.waiting(minds, y, narrow, &mut spots);
            let spots = self.chosen(minds, spots);
            self.book(minds, from, 6);
            if !spots.is_empty() {
                for (n, a, _) in spots {
                    *self.opened.entry(self.nodes[n as usize].paths[0].clone()).or_default() |= 1 << a;
                    self.open(minds, n, a)?;
                }
                self.bring_up(minds);
                continue;
            }
            let found = if let Rule::Falling { by, every } = self.rule { self.look_at_open(minds, x, y, by, every)? } else { Found::Nothing };
            if matches!(found, Found::More) {
                self.lay_out(minds)?;
                continue;
            }
            let (near, loss) = (self.near, self.loss);
            if !self.told_apart(minds) {
                return Err(undecided());
            }
            minds.guards.rivals.says(false, loss, || format!("after {} moves own action {x} can lose {loss:e} and nothing is left to be done, with values that are taken for equal up to {near:e}", self.steps.len()));
        }
    }

    /// From now on only equal values are equal. False if this was so before.
    fn told_apart(&mut self, minds: &mut Minds) -> bool {
        if self.near == 0.0 {
            return false;
        }
        self.near = 0.0;
        self.nodes.iter_mut().for_each(|node| node.dirty = (1 << self.own) - 1);
        self.bring_up(minds);
        true
    }

    /// How much of the belief is open: of what has come to the present, and of what waits in the past.
    pub fn open_parts(&self, minds: &Minds) -> (f64, f64) {
        let of = |mass: &Mass| mass.iter().map(|x| x.1).sum::<f64>();
        (self.now.iter().filter(|x| !minds.items[*x.0 as usize].done).map(|x| of(x.1)).sum(), self.late.values().map(of).sum())
    }

    pub fn histories(&self) -> usize {
        self.nodes.len()
    }

    /// The own actions that are not proven worse than another one.
    pub fn possible(&self) -> u32 {
        (1 << self.own) - 1 & !self.out
    }
}

/// Whether something is known about what the models of an item do: that not every action is possible for all of them.
fn told(minds: &Minds, x: u32, anything: u32) -> bool {
    let item = &minds.items[x as usize];
    item.done || item.possible != anything || item.parts.as_ref().is_some_and(|parts| parts.iter().any(|part| told(minds, part.0, anything)))
}

/// The models that have taken the place of an item, each with its share.
fn parts_of(minds: &Minds, x: u32, share: f64, out: &mut Vec<(u32, f64)>) {
    match &minds.items[x as usize].parts {
        Some(parts) => parts.iter().for_each(|&(part, s)| parts_of(minds, part, share * s, out)),
        None => add_to(out, x, share),
    }
}
