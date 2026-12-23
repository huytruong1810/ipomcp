//! A mind of level 1: what an agent does whose partner draws every move with the same probability. Both searches ask here.
//!
//! Such an agent has a problem of its own, and it is one problem whatever the agent believes. So all that follows from the physics is made once, when it
//! is first needed, and serves every belief:
//!
//! - its own steps, the partner's moves averaged. States that lead on in the same way are one place (`onward`), and observations that tell the same
//!   are one piece of news;
//! - two tables over places, by steps to go and first move: what no policy exceeds, even if it learns the place one step late (`upper`), and what
//!   repeating the move returns (`lower`);
//! - the vectors of the last steps: what every plan for them returns from each place, without the plans that are nowhere better than another one.
//!
//! `look` reads the two tables at a belief: a lower and an upper value of every move. `solve` finds the set of best moves and their exact values. It
//! looks ahead from the belief, the move with the largest upper value first and each only as far as it can still be best, and reads the last steps off
//! the vectors. Equal beliefs with the same steps to go are one, for all minds that are asked for.
//!
//! All work is counted, the making apart from the reading (`Counts`). No clock is read here.

use std::hash::Hasher;
use std::ops::Range;
use std::rc::Rc;

use rustc_hash::{FxHashMap, FxHasher};
use serde_json::{json, Value as J};

use super::rounding_allowance;
use crate::belief::Error;
use crate::domains::{PursuitEvasion, NO_DIR};
use crate::exact::TIE_TOLERANCE;
use crate::num::max;
use crate::physics::{Physics, Tables, Trans};

#[cfg(test)]
mod tests;

/// The most moves that an agent has in any domain.
pub const MOST: usize = 5;
const NONE: u32 = u32::MAX;

/// A number for each own move; those behind the agent's moves mean nothing.
pub type Row = [f64; MOST];

/// Beliefs are one if the sum of their absolute differences is at most this. They are looked up by their probabilities times `BINS`, rounded; the factor
/// keeps common fractions off the edges between two bins.
const SAME: f64 = 1e-13;
const BINS: f64 = 1e11 * std::f64::consts::FRAC_1_SQRT_2;

/// See `Solved::close`.
pub const CLOSE: f64 = 1e-7;

/// A number for all that matters of a state once it is reached: states with the same one lead to the same next states with the same probabilities and
/// rewards under all moves of both. In Pursuit-Evasion the two directions tell what is seen on arrival and whether the game ends there, nothing later.
/// None in the other domains, where no two states are the same in this way.
pub fn onward(physics: &dyn Physics, state: u32) -> Option<u64> {
    let (runner, chaser, direction, _, goal) = physics.as_any().downcast_ref::<Tables<PursuitEvasion>>()?.state(state);
    Some([runner, chaser, goal, (direction == NO_DIR) as i64].iter().fold(0, |x, &y| x << 8 | y as u64))
}

/// What was counted. A product is one term of a sum, whatever the number of its factors, and a division is one. Of numbers that are added up to one all
/// count, of one that stands alone none. What is only moved, sorted or found by a key does not count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Making. States looked at to find those that lead on in the same way, probabilities compared to find observations that tell the same, and places
    /// compared to find an equal list.
    pub same: u64,
    /// Products behind the averaged law: one for (own move, partner's move) and the reward, one for (own move, partner's move, next state, observation).
    pub law: u64,
    /// Probabilities added up: those of the same place behind the same observation, those of an observation, and those of observations that tell the same.
    /// Which part of some news a group of observations is: one for the division.
    pub joined: u64,
    /// Products behind the two tables and the reward in each of their sums; in the upper one also what the best next move returns behind some news.
    pub upper: u64,
    pub lower: u64,
    /// Products behind the vectors; numbers added up or compared to leave out those that are nowhere better, and to see where one plan does for all.
    pub vectors: u64,
    pub compared: u64,
    /// Reading. Products of a belief with the averaged law: the beliefs one step later.
    pub products: u64,
    /// Products of a belief with rewards, entries of the tables and vectors.
    pub lookups: u64,
    /// Stored numbers read to choose, to add up and to keep values up to date; probabilities of a belief from outside that are added up to one place.
    pub reads: u64,
    /// For every probability of a belief that is formed two, since all are added up and divided by their sum, and one, since it is compared with those of an
    /// equal belief or kept.
    pub scaled: u64,
    pub equal: u64,
    /// No work: minds looked at and solved, beliefs, beliefs with steps to go, moves followed there, vectors kept.
    pub looked: u64,
    pub solved: u64,
    pub beliefs: u64,
    pub nodes: u64,
    pub followed: u64,
    pub told: u64,
    pub kept: u64,
}

impl Counts {
    pub fn making(&self) -> u64 {
        self.same + self.law + self.joined + self.upper + self.lower + self.vectors + self.compared
    }

    pub fn reading(&self) -> u64 {
        self.products + self.lookups + self.reads + self.scaled + self.equal
    }

    /// What was counted since `before`: the making and the reading.
    pub fn json(&self, before: &Counts) -> [J; 2] {
        let (x, y) = (self, before);
        let making = json!({"finding_places": x.same - y.same, "averaged_law": x.law - y.law, "joined": x.joined - y.joined, "upper_table": x.upper - y.upper,
                            "lower_table": x.lower - y.lower, "vectors": x.vectors - y.vectors, "comparisons": x.compared - y.compared, "vectors_kept": x.kept - y.kept});
        let reading = json!({"products": x.products - y.products, "lookups": x.lookups - y.lookups, "bookkeeping": x.reads - y.reads, "scaled": x.scaled - y.scaled,
                             "equal": x.equal - y.equal, "looked_at": x.looked - y.looked, "solved": x.solved - y.solved, "beliefs": x.beliefs - y.beliefs,
                             "histories": x.nodes - y.nodes, "followed": x.followed - y.followed});
        [making, reading]
    }
}

/// Where the work is given up: the most that this object may count (`LevelOne::spent`), and the most memory of the program.
#[derive(Clone, Copy, Debug)]
pub struct Room {
    pub products: u64,
    pub memory_kib: u64,
}

/// What a mind does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solved {
    /// The moves that may be best, and those that are, by the rule for ties of the exact solver. They are the same unless two values differ by the
    /// tolerance itself, up to rounding.
    pub possible: u32,
    pub certain: u32,
    /// The value of every move of `exact`; of the others a number that the value does not exceed and that is too small for a best move.
    pub values: Row,
    pub exact: u32,
    /// Some move is worse than the best by more than rounding explains and by less than `CLOSE`, or may be: no vector should decide this.
    pub close: bool,
}

/// States that lead on in the same way.
struct Place {
    /// The first of them.
    state: u32,
    rewards: Option<Row>,
    news: [Option<Rc<[News]>>; MOST],
    /// Where a move leads, whatever is observed.
    flows: [Option<Rc<[(u32, f64)]>>; MOST],
}

/// Observations after a move that tell the same if the place before it is known.
struct News {
    /// (observation, probability)
    seen: Box<[(u32, f64)]>,
    /// (next place, probability of going there and of one of these observations)
    next: Box<[(u32, f64)]>,
}

/// What the upper table says about a place with some steps to go.
struct Upper {
    /// By first move the most that any policy returns; the largest of these, and the moves that have it.
    row: Row,
    top: f64,
    set: u8,
    /// By move and news.
    behind: [Box<[Behind]>; MOST],
    /// Whether a belief has read what the other moves lack.
    read: bool,
}

/// The steps behind some news.
#[derive(Clone, Copy)]
struct Behind {
    /// By next move, as far as it is worked out: what it returns at most, discounted and weighted with the probability of the news.
    by_move: Row,
    /// The largest of them, and the moves that reach it.
    most: f64,
    set: u8,
    /// The moves whose difference to it was taken.
    read: u8,
}

/// Rows by place, as far as they are made, with a set of moves for each.
#[derive(Default)]
struct Table(Vec<Option<(Row, u8)>>);

impl Table {
    fn get(&self, place: u32) -> Option<(Row, u8)> {
        self.0.get(place as usize).copied().flatten()
    }

    fn put(&mut self, place: u32, row: Row, set: u8) {
        if self.0.len() <= place as usize {
            self.0.resize(place as usize + 1, None);
        }
        self.0[place as usize] = Some((row, set));
    }
}

/// The places of a belief, sorted, and what follows from them alone.
struct List {
    places: Rc<[u32]>,
    groups: [Option<Rc<[Group]>>; MOST],
}

/// Observations after a move that tell the same at every belief on a list of places.
struct Group {
    seen: Box<[u32]>,
    /// The list of the places behind them, and (place before, place behind, probability together with one of these observations), both places as numbers
    /// in their list.
    next: u32,
    terms: Box<[(u32, u32, f64)]>,
    /// By place before: which of its news this is, if any, and which part of it.
    news: Box<[(u32, f64)]>,
}

/// Vectors over a list of places, one after the other.
struct Vectors {
    width: usize,
    numbers: Vec<f64>,
}

impl Vectors {
    fn each(&self) -> impl Iterator<Item = &[f64]> {
        self.numbers.chunks_exact(self.width)
    }

    fn len(&self) -> usize {
        self.numbers.len() / self.width
    }
}

/// What a move returns from each place of a list with vectors for all steps behind it: `fixed`, and one of the vectors of every part in `open`, whichever is
/// best at the belief. A part is a group of observations with more than one plan behind it.
struct Returns {
    fixed: Vec<f64>,
    open: Vec<Vectors>,
}

/// Several ways to go on, only one of which can be taken at a belief. For each the places where it returns less than the best of them does there, as numbers
/// in the list, and how much less.
type Ways = Box<[Box<[(u32, f64)]>]>;

/// The same as `Returns` to be read with a belief: what the best way returns at every place, and what the ways of each part lack.
struct Short {
    fixed: Vec<f64>,
    open: Vec<Ways>,
}

/// Where the upper table is not the value of a move at every belief on a list, since the places are told apart there one step late.
struct Ahead {
    /// The groups of observations behind which one plan for all places cannot reach it.
    rest: Vec<usize>,
    /// Those of them, by their number in `rest`, behind which not even the next move is the same: the next moves, without those that are nowhere better
    /// than another one.
    ways: Vec<(usize, Ways)>,
}

/// What is known about the steps behind a group of observations at a belief: how much less than the upper table they return at most, since the next move has
/// to be one for all places; the node behind them, once it is needed, and its probability, discounted.
#[derive(Clone, Copy)]
struct Part {
    group: usize,
    less: f64,
    node: u32,
    p: f64,
}

#[derive(Clone, Copy)]
struct Belief {
    list: u32,
    /// Where its probabilities stand.
    from: u32,
    /// By move the place of its first group in `LevelOne::branches`.
    opened: [u32; MOST],
    /// The one before with the same hash.
    alike: u32,
}

/// A belief with steps to go. For every move its value (`exact`), or a number that the value does not exceed.
#[derive(Clone, Copy)]
struct Node {
    belief: u32,
    r: u32,
    q: Row,
    exact: u8,
    /// The largest of them; whether it is the value of the belief.
    top: f64,
    solved: bool,
    /// The largest number by the upper table alone.
    first: f64,
    /// By move the number of its first look ahead in `LevelOne::looks`.
    ahead: [u32; MOST],
}

pub struct LevelOne {
    physics: Rc<dyn Physics>,
    agent: usize,
    n: usize,
    others: usize,
    gamma: f64,
    horizon: usize,
    /// How many of the last steps come from vectors.
    last: usize,
    /// What rounding can explain in the difference of two values; what a vector may be better by somewhere and is left out all the same.
    rounding: f64,
    slack: f64,
    /// By steps to go what is added to a sum of entries of the upper table and taken off one of the lower table, so that rounding makes no bound too tight.
    pads: Vec<f64>,
    /// The place of each observation among all of the agent.
    observations: FxHashMap<u32, u32>,
    // What follows from the physics.
    place_of: Vec<u32>,
    by_onward: FxHashMap<u64, u32>,
    places: Vec<Place>,
    uppers: Vec<Vec<Option<Box<Upper>>>>,
    told: FxHashMap<(u32, u8, u8), Rc<[(u8, bool)]>>,
    lowers: Vec<Table>,
    lists: Vec<List>,
    by_places: FxHashMap<Rc<[u32]>, u32>,
    /// By list, move and steps to go; by list and steps to go.
    aheads: FxHashMap<(u32, u8, u8), Rc<Ahead>>,
    returns: FxHashMap<(u32, u8, u8), Rc<Returns>>,
    shorts: FxHashMap<(u32, u8, u8), Rc<Short>>,
    plans_with: FxHashMap<(u32, u8, u8), Rc<Vectors>>,
    plans: FxHashMap<(u32, u8), Rc<Vectors>>,
    // What the minds have led to.
    beliefs: Vec<Belief>,
    weights: Vec<f64>,
    heads: FxHashMap<u64, u32>,
    /// By group of observations its probability and the belief behind it, if it was needed.
    branches: Vec<(f64, u32)>,
    scratch: Vec<f64>,
    nodes: Vec<Node>,
    at: FxHashMap<(u32, u32), u32>,
    /// What the upper table says of a move at a node, and the parts that may lie below it.
    looks: Vec<(f64, Vec<Part>)>,
    pub room: Room,
    /// All that was counted at the next reading of the memory.
    reading: u64,
    pub counts: Counts,
}

impl LevelOne {
    /// The minds of one agent, all with `horizon` steps to go; `last` of them come from vectors.
    pub fn new(physics: &Rc<dyn Physics>, agent: usize, gamma: f64, horizon: usize, last: usize) -> LevelOne {
        let (n, bounds) = (physics.n_actions(agent), physics.reward_bounds(agent));
        assert!(n <= MOST, "an agent with {n} moves");
        let size = max(bounds.0.abs(), bounds.1.abs());
        let returns = |steps: usize| (0..steps).fold(0.0, |x, _| 1.0 + gamma * x) * size;
        LevelOne {
            physics: physics.clone(),
            agent,
            n,
            others: physics.n_actions(1 - agent),
            gamma,
            horizon,
            last: last.min(horizon),
            rounding: rounding_allowance(bounds, gamma, horizon) + horizon as f64 * SAME * returns(horizon),
            slack: 2f64.powi(-50) * returns(horizon),
            pads: (0..=horizon).map(|r| r.saturating_sub(1) as f64 * 2f64.powi(-46) * returns(horizon)).collect(),
            observations: physics.all_observations(agent).iter().zip(0..).map(|(&o, k)| (o, k)).collect(),
            place_of: Vec::new(),
            by_onward: FxHashMap::default(),
            places: Vec::new(),
            uppers: (0..=horizon).map(|_| Vec::new()).collect(),
            told: FxHashMap::default(),
            lowers: (0..=horizon).map(|_| Table::default()).collect(),
            lists: Vec::new(),
            by_places: FxHashMap::default(),
            aheads: FxHashMap::default(),
            returns: FxHashMap::default(),
            shorts: FxHashMap::default(),
            plans_with: FxHashMap::default(),
            plans: FxHashMap::default(),
            beliefs: Vec::new(),
            weights: Vec::new(),
            heads: FxHashMap::default(),
            branches: Vec::new(),
            scratch: Vec::new(),
            nodes: Vec::new(),
            at: FxHashMap::default(),
            looks: Vec::new(),
            room: Room { products: u64::MAX, memory_kib: u64::MAX },
            reading: 0,
            counts: Counts::default(),
        }
    }

    /// Forgets every mind. What follows from the physics alone stays, so that a later decision makes nothing twice.
    pub fn forget(&mut self) {
        self.beliefs.clear();
        self.weights.clear();
        self.heads.clear();
        self.branches.clear();
        self.nodes.clear();
        self.at.clear();
        self.looks.clear();
    }

    /// What was made, the products of beliefs and the look-ups: what a limit is about.
    pub fn spent(&self) -> u64 {
        self.counts.making() + self.counts.products + self.counts.lookups
    }

    fn check(&mut self) -> Result<(), Error> {
        let all = self.spent();
        if all > self.room.products {
            return Err(Error::Budget("products".into()));
        }
        if self.room.memory_kib < u64::MAX && all >= self.reading {
            self.reading = all + (1 << 20);
            if resident_kib() > self.room.memory_kib {
                return Err(Error::Budget("memory".into()));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ the averaged law

    fn joint(&self, a: usize, b: usize) -> [usize; 2] {
        if self.agent == 0 { [a, b] } else { [b, a] }
    }

    /// What the moves of both lead to at a state.
    fn event(&self, state: u32, a: usize, b: usize) -> Rc<[Trans]> {
        self.physics.transition(state, self.joint(a, b))
    }

    /// The place of a state: that of the first state met which leads on in the same way.
    fn place(&mut self, state: u32) -> u32 {
        if let Some(&place) = self.place_of.get(state as usize).filter(|&&place| place != NONE) {
            return place;
        }
        let new = self.places.len() as u32;
        let place = match onward(&*self.physics, state) {
            Some(way) => {
                self.counts.same += 1;
                *self.by_onward.entry(way).or_insert(new)
            }
            None => new,
        };
        if place == new {
            self.places.push(Place { state, rewards: None, news: Default::default(), flows: Default::default() });
        }
        if self.place_of.len() <= state as usize {
            self.place_of.resize(state as usize + 1, NONE);
        }
        self.place_of[state as usize] = place;
        place
    }

    /// The expected reward of every move.
    fn rewards(&mut self, place: u32) -> Row {
        if let Some(row) = self.places[place as usize].rewards {
            return row;
        }
        let (state, share, mut row) = (self.places[place as usize].state, 1.0 / self.others as f64, [0.0; MOST]);
        for (a, x) in row[..self.n].iter_mut().enumerate() {
            for b in 0..self.others {
                *x += share * self.event(state, a, b).iter().map(|t| t.p * t.r[self.agent]).sum::<f64>();
            }
        }
        self.counts.law += (self.n * self.others) as u64;
        self.places[place as usize].rewards = Some(row);
        row
    }

    /// What there is to observe after a move from a place while the episode goes on.
    fn news(&mut self, place: u32, a: usize) -> Rc<[News]> {
        if let Some(news) = &self.places[place as usize].news[a] {
            return news.clone();
        }
        let (physics, state, share, mut rows) = (self.physics.clone(), self.places[place as usize].state, 1.0 / self.others as f64, Vec::new());
        for b in 0..self.others {
            for t in self.event(state, a, b).iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)) {
                let (to, p) = (self.place(t.to), share * t.p);
                let seen = physics.observe(t.to, self.joint(a, b), self.agent);
                rows.extend(seen.iter().filter(|x| x.1 > 0.0).map(|&(o, l)| (self.observations[&o], to, p * l)));
            }
        }
        self.counts.law += rows.len() as u64;
        let mut all: Vec<News> = Vec::new();
        for behind in added(rows, &mut self.counts.joined).chunk_by(|x, y| x.0 == y.0) {
            let (seen, next) = ((behind[0].0, behind.iter().map(|x| x.2).sum::<f64>()), behind.iter().map(|x| (x.1, x.2)).collect::<Box<[_]>>());
            let Counts { same, joined, .. } = &mut self.counts;
            *joined += all_of(behind.len());
            match all.iter_mut().find(|news| in_proportion(news, &next, seen.1, same, joined)) {
                Some(news) => {
                    news.seen = news.seen.iter().copied().chain([seen]).collect();
                    news.next.iter_mut().zip(&next).for_each(|(x, y)| x.1 += y.1);
                    // The first of these observations counts with the second.
                    *joined += if news.seen.len() == 2 { 2 * next.len() } else { next.len() } as u64;
                }
                None => all.push(News { seen: [seen].into(), next }),
            }
        }
        let news: Rc<[News]> = all.into();
        self.places[place as usize].news[a] = Some(news.clone());
        news
    }

    /// Where a move leads from a place, whatever is observed.
    fn flow(&mut self, place: u32, a: usize) -> Rc<[(u32, f64)]> {
        if let Some(flow) = &self.places[place as usize].flows[a] {
            return flow.clone();
        }
        let rows = self.news(place, a).iter().flat_map(|x| x.next.iter().map(|&(to, p)| (0, to, p))).collect();
        let flow: Rc<[(u32, f64)]> = added(rows, &mut self.counts.joined).into_iter().map(|x| (x.1, x.2)).collect();
        self.places[place as usize].flows[a] = Some(flow.clone());
        flow
    }

    // ------------------------------------------------------------ the tables

    /// The entry of the upper table for a place: by first move the most that any policy returns if it learns the place one step late; the moves with the
    /// largest one.
    fn upper(&mut self, r: usize, place: u32) -> (Row, u8) {
        if let Some(known) = self.uppers[r].get(place as usize).and_then(|x| x.as_ref()) {
            return (known.row, known.set);
        }
        let (mut row, mut all, n) = (self.rewards(place), <[Box<[Behind]>; MOST]>::default(), self.n);
        for a in (0..n).filter(|_| r > 1) {
            let mut behind = Vec::new();
            for news in self.news(place, a).iter() {
                let next: Vec<(f64, (Row, u8))> = news.next.iter().map(|&(to, p)| (self.gamma * p, self.upper(r - 1, to))).collect();
                // A move that is best at every place behind these observations is best at any belief about them.
                let best = next.iter().fold(every(n), |set, x| set & x.1.1);
                let mut x = Behind { by_move: [f64::NAN; MOST], most: f64::NEG_INFINITY, set: best, read: 0 };
                for b in if best == 0 { 0..n } else { let b = best.trailing_zeros() as usize; b..b + 1 } {
                    x.by_move[b] = next.iter().map(|x| x.0 * x.1.0[b]).sum();
                    x.most = max(x.most, x.by_move[b]);
                    self.counts.upper += next.len() as u64;
                }
                if best == 0 {
                    x.set = (0..n).filter(|&b| x.by_move[b] >= x.most - self.slack).fold(0, |set, b| set | 1 << b);
                }
                row[a] += x.most;
                behind.push(x);
            }
            self.counts.upper += all_of(1 + behind.len());
            all[a] = behind.into();
        }
        let top = largest(&row[..n]);
        let set = (0..n).filter(|&a| row[a] >= top - self.slack).fold(0, |set, a| set | 1 << a);
        if self.uppers[r].len() <= place as usize {
            self.uppers[r].resize_with(place as usize + 1, || None);
        }
        self.uppers[r][place as usize] = Some(Box::new(Upper { row, top, set, behind: all, read: false }));
        (row, set)
    }

    /// What the move `b` returns at most behind some news, discounted and weighted with their probability.
    fn behind(&mut self, r: usize, place: u32, a: usize, news: usize, b: usize) -> f64 {
        self.upper(r, place);
        let known = self.uppers[r][place as usize].as_ref().unwrap().behind[a][news].by_move[b];
        if !known.is_nan() {
            return known;
        }
        let mut x = 0.0;
        for &(to, p) in self.news(place, a)[news].next.iter() {
            x += self.gamma * p * self.upper(r - 1, to).0[b];
            self.counts.vectors += 1;
        }
        self.uppers[r][place as usize].as_mut().unwrap().behind[a][news].by_move[b] = x;
        x
    }

    /// How much less than the best move the move `b` returns at most behind some news.
    fn less(&mut self, r: usize, place: u32, a: usize, news: usize, b: usize) -> f64 {
        let x = self.behind(r, place, a, news, b);
        let behind = &mut self.uppers[r][place as usize].as_mut().unwrap().behind[a][news];
        if behind.read >> b & 1 == 0 {
            behind.read |= 1 << b;
            self.counts.vectors += 1;
        }
        x - behind.most
    }

    /// The moves behind a group of observations that reach the upper table at every place of the list before it.
    fn common(&mut self, places: &[u32], group: &Group, a: usize, r: usize) -> u8 {
        let mut set = every(self.n);
        for (&place, &(news, _)) in places.iter().zip(&group.news).filter(|x| x.1.0 != NONE) {
            self.upper(r, place);
            set &= self.uppers[r][place as usize].as_ref().unwrap().behind[a][news as usize].set;
            self.counts.compared += 1;
        }
        set
    }

    /// By group of observations after `a`: the next moves that reach the upper table at every place of the list, and whether one plan for all the steps does.
    fn told(&mut self, list: u32, a: usize, r: usize) -> Rc<[(u8, bool)]> {
        if let Some(told) = self.told.get(&(list, a as u8, r as u8)) {
            return told.clone();
        }
        let places = self.lists[list as usize].places.clone();
        let told: Rc<[(u8, bool)]> = self.groups(list, a).iter().map(|group| {
            let set = self.common(&places, group, a, r);
            (set, (0..self.n).any(|b| set >> b & 1 == 1 && self.reached(group.next, b, r - 1)))
        }).collect();
        self.told.insert((list, a as u8, r as u8), told.clone());
        told
    }

    /// Whether one plan that begins with `a` returns at every place of a list what the upper table says. Then the table tells the value of this move at
    /// every belief on the list.
    fn reached(&mut self, list: u32, a: usize, r: usize) -> bool {
        r == 1 || self.told(list, a, r).iter().all(|x| x.1)
    }

    /// What repeating a move returns from a place.
    fn lower(&mut self, r: usize, place: u32, a: usize) -> f64 {
        let (mut row, set) = self.lowers[r].get(place).unwrap_or(([0.0; MOST], 0));
        if set >> a & 1 == 1 {
            return row[a];
        }
        row[a] = self.rewards(place)[a];
        if r > 1 {
            let flow = self.flow(place, a);
            for &(to, p) in flow.iter() {
                row[a] += self.gamma * p * self.lower(r - 1, to, a);
            }
            self.counts.lower += all_of(1 + flow.len());
        }
        self.lowers[r].put(place, row, set | 1 << a);
        row[a]
    }

    // ------------------------------------------------------------ lists of places and vectors over them

    fn list(&mut self, places: Vec<u32>) -> u32 {
        if let Some(&k) = self.by_places.get(&places[..]) {
            return k;
        }
        let (k, places) = (self.lists.len() as u32, Rc::<[u32]>::from(places));
        self.lists.push(List { places: places.clone(), groups: Default::default() });
        self.by_places.insert(places, k);
        k
    }

    /// The groups of observations after a move that tell the same at every belief on a list.
    fn groups(&mut self, list: u32, a: usize) -> Rc<[Group]> {
        if let Some(groups) = &self.lists[list as usize].groups[a] {
            return groups.clone();
        }
        let places = self.lists[list as usize].places.clone();
        let (m, all) = (places.len(), places.iter().map(|&place| self.news(place, a)).collect::<Vec<_>>());
        // By observation and place: which news it is, and its probability.
        let mut told = vec![(NONE, 0.0); self.observations.len() * m];
        for (i, news) in all.iter().enumerate() {
            for (k, news) in news.iter().enumerate() {
                news.seen.iter().for_each(|&(o, p)| told[o as usize * m + i] = (k as u32, p));
            }
        }
        let mut alike: Vec<Vec<u32>> = Vec::new();
        for o in (0..self.observations.len()).filter(|o| told[o * m..][..m].iter().any(|x| x.0 != NONE)) {
            let compared = &mut self.counts.same;
            match alike.iter_mut().find(|group| tell_the_same(&told[group[0] as usize * m..][..m], &told[o * m..][..m], compared)) {
                Some(group) => group.push(o as u32),
                None => alike.push(vec![o as u32]),
            }
        }
        let mut groups = Vec::with_capacity(alike.len());
        for seen in alike {
            let (mut news, mut next) = (vec![(NONE, 0.0); m], Vec::new());
            for (i, news) in news.iter_mut().enumerate() {
                let k = told[seen[0] as usize * m + i].0;
                if k != NONE {
                    let all = &all[i][k as usize];
                    let part = if seen.len() == all.seen.len() {
                        1.0
                    } else {
                        self.counts.joined += all_of(seen.len()) + all_of(all.seen.len()) + 1;
                        seen.iter().map(|&o| told[o as usize * m + i].1).sum::<f64>() / all.seen.iter().map(|x| x.1).sum::<f64>()
                    };
                    *news = (k, part);
                    next.extend(all.next.iter().map(|x| x.0));
                }
            }
            next.sort_unstable();
            next.dedup();
            self.counts.same += next.len() as u64;
            let mut terms = Vec::new();
            for (i, &(k, part)) in news.iter().enumerate().filter(|x| x.1.0 != NONE) {
                let behind = &all[i][k as usize].next;
                self.counts.law += if part == 1.0 { 0 } else { behind.len() as u64 };
                terms.extend(behind.iter().map(|&(to, p)| (i as u32, next.binary_search(&to).unwrap() as u32, part * p)));
            }
            groups.push(Group { seen: seen.into(), next: self.list(next), terms: terms.into(), news: news.into() });
        }
        let groups: Rc<[Group]> = groups.into();
        self.lists[list as usize].groups[a] = Some(groups.clone());
        groups
    }

    /// Where the upper table with `r` steps to go is not the value of a move at every belief on a list.
    fn ahead(&mut self, list: u32, a: usize, r: usize) -> Rc<Ahead> {
        if let Some(ahead) = self.aheads.get(&(list, a as u8, r as u8)) {
            return ahead.clone();
        }
        let (places, groups, told) = (self.lists[list as usize].places.clone(), self.groups(list, a), self.told(list, a, r));
        let (mut rest, mut all) = (Vec::new(), Vec::new());
        for (g, group) in groups.iter().enumerate().filter(|x| !told[x.0].1) {
            if told[g].0 == 0 {
                let mut ways: Vec<Vec<(u32, f64)>> = vec![Vec::new(); self.n];
                for (i, &(news, part)) in group.news.iter().enumerate().filter(|x| x.1.0 != NONE) {
                    let set = self.uppers[r][places[i] as usize].as_ref().unwrap().behind[a][news as usize].set;
                    for b in (0..self.n).filter(|b| set >> b & 1 == 0) {
                        ways[b].push((i as u32, part * self.less(r, places[i], a, news as usize, b)));
                        self.counts.vectors += (part != 1.0) as u64;
                    }
                }
                all.push((rest.len(), self.needed(ways)));
            }
            rest.push(g);
        }
        let ahead = Rc::new(Ahead { rest, ways: all });
        self.aheads.insert((list, a as u8, r as u8), ahead.clone());
        ahead
    }

    /// Leaves out ways that lack at every place at least as much as another one.
    fn needed(&mut self, ways: Vec<Vec<(u32, f64)>>) -> Ways {
        let mut kept: Vec<Box<[(u32, f64)]>> = Vec::new();
        let compared = &mut self.counts.compared;
        // Whether `x` lacks nowhere more than `y`.
        let mut covers = |x: &[(u32, f64)], y: &[(u32, f64)]| {
            let mut rest = y.iter();
            x.len() <= y.len() && x.iter().all(|x| {
                *compared += 1;
                rest.by_ref().find(|y| y.0 >= x.0).is_some_and(|y| y.0 == x.0 && y.1 <= x.1)
            })
        };
        for new in ways {
            if !kept.iter().any(|old| covers(old, &new)) {
                kept.retain(|old| !covers(&new, old));
                kept.push(new.into());
            }
        }
        kept.into()
    }

    /// What the move `a` returns from each place of a list with `k` steps to go, by the plans behind it.
    fn returns(&mut self, list: u32, a: usize, k: usize) -> Result<Rc<Returns>, Error> {
        if let Some(returns) = self.returns.get(&(list, a as u8, k as u8)) {
            return Ok(returns.clone());
        }
        let places = self.lists[list as usize].places.clone();
        // At which places anything is added to the reward, which then counts too.
        let (m, mut open, mut more) = (places.len(), Vec::new(), vec![false; places.len()]);
        let mut fixed: Vec<f64> = places.iter().map(|&place| self.rewards(place)[a]).collect();
        let groups = if k > 1 { self.groups(list, a) } else { Rc::from([]) };
        let told = if k > 1 { self.told(list, a, k) } else { Rc::from([]) };
        for (g, group) in groups.iter().enumerate() {
            if told[g].1 {
                // One plan does for all.
                for (i, &(news, part)) in group.news.iter().enumerate().filter(|x| x.1.0 != NONE) {
                    fixed[i] += part * self.uppers[k][places[i] as usize].as_ref().unwrap().behind[a][news as usize].most;
                    *if part != 1.0 { &mut self.counts.vectors } else { &mut self.counts.compared } += 1;
                    more[i] = true;
                }
                continue;
            }
            let mut numbers;
            if k == 2 {
                numbers = vec![0.0; self.n * m];
                for (i, &(news, part)) in group.news.iter().enumerate().filter(|x| x.1.0 != NONE) {
                    for b in 0..self.n {
                        numbers[b * m + i] = part * self.behind(k, places[i], a, news as usize, b);
                        self.counts.vectors += (part != 1.0) as u64;
                    }
                }
            } else {
                let plans = self.plans(group.next, k - 1)?;
                numbers = vec![0.0; plans.len() * m];
                for (plan, out) in plans.each().zip(numbers.chunks_exact_mut(m)) {
                    group.terms.iter().for_each(|&(i, j, p)| out[i as usize] += self.gamma * p * plan[j as usize]);
                }
                self.counts.vectors += (plans.len() * group.terms.len()) as u64;
            }
            let part = self.useful(numbers, m);
            if part.len() == 1 {
                fixed.iter_mut().zip(&part.numbers).for_each(|(x, y)| *x += y);
                self.counts.compared += m as u64;
                more.fill(true);
            } else {
                open.push(part);
            }
        }
        self.counts.compared += more.iter().filter(|&&x| x).count() as u64;
        self.check()?;
        let returns = Rc::new(Returns { fixed, open });
        self.returns.insert((list, a as u8, k as u8), returns.clone());
        Ok(returns)
    }

    /// `returns` to be read with a belief.
    fn short(&mut self, list: u32, a: usize, k: usize) -> Result<Rc<Short>, Error> {
        if let Some(short) = self.shorts.get(&(list, a as u8, k as u8)) {
            return Ok(short.clone());
        }
        let returns = self.returns(list, a, k)?;
        let (mut fixed, mut open) = (returns.fixed.clone(), Vec::with_capacity(returns.open.len()));
        for part in &returns.open {
            let most: Vec<f64> = (0..part.width).map(|i| part.each().map(|x| x[i]).fold(f64::NEG_INFINITY, max)).collect();
            fixed.iter_mut().zip(&most).for_each(|(x, y)| *x += y);
            let ways: Ways = part.each().map(|x| (0..).zip(x.iter().zip(&most)).filter(|(_, (x, y))| x < y).map(|(i, (x, y))| (i, x - y)).collect()).collect();
            self.counts.compared += (part.width + part.numbers.len()) as u64;
            open.push(ways);
        }
        self.counts.compared += if open.is_empty() { 0 } else { fixed.len() as u64 };
        let short = Rc::new(Short { fixed, open });
        self.shorts.insert((list, a as u8, k as u8), short.clone());
        Ok(short)
    }

    /// The vectors of all plans for `k` steps that begin with `a`, without those that are nowhere better than another one.
    fn plans_with(&mut self, list: u32, a: usize, k: usize) -> Result<Rc<Vectors>, Error> {
        if let Some(plans) = self.plans_with.get(&(list, a as u8, k as u8)) {
            return Ok(plans.clone());
        }
        let returns = self.returns(list, a, k)?;
        let m = returns.fixed.len();
        let mut sums = Vectors { width: m, numbers: returns.fixed.clone() };
        for part in &returns.open {
            let size = sums.numbers.len() * part.len();
            if size > 1 << 27 {
                return Err(Error::Budget("memory".into()));
            }
            // Each sum is one of two numbers.
            self.counts.compared += 2 * size as u64;
            self.check()?;
            let crossed = sums.each().flat_map(|x| part.each().flat_map(move |y| x.iter().zip(y).map(|(x, y)| x + y))).collect();
            sums = self.useful(crossed, m);
        }
        let plans = Rc::new(sums);
        self.plans_with.insert((list, a as u8, k as u8), plans.clone());
        Ok(plans)
    }

    /// What the plans for `k` steps return from each place of a list, without those that are nowhere better than another one.
    fn plans(&mut self, list: u32, k: usize) -> Result<Rc<Vectors>, Error> {
        if let Some(plans) = self.plans.get(&(list, k as u8)) {
            return Ok(plans.clone());
        }
        let mut all = Vec::new();
        for a in 0..self.n {
            all.extend_from_slice(&self.plans_with(list, a, k)?.numbers);
        }
        let plans = Rc::new(self.useful(all, self.lists[list as usize].places.len()));
        self.plans.insert((list, k as u8), plans.clone());
        Ok(plans)
    }

    /// Leaves out vectors that are nowhere better than another one by more than rounding: at one place all but the largest, at two all below the
    /// others on the line between the places, at more those that another one reaches at every place.
    fn useful(&mut self, numbers: Vec<f64>, m: usize) -> Vectors {
        let (many, compared) = (numbers.len() / m, &mut self.counts.compared);
        let kept = if many == 1 {
            numbers
        } else if m == 1 {
            *compared += many as u64;
            vec![largest(&numbers)]
        } else if m == 2 {
            highest(&numbers, self.slack, compared)
        } else {
            // The largest sum first: then a vector can only be reached by one that is kept already, and what is lost does not add up.
            let mut order: Vec<(f64, usize)> = numbers.chunks_exact(m).map(|x| x.iter().sum()).zip(0..).collect();
            order.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
            *compared += (many * m + sorting(many)) as u64;
            let mut kept: Vec<f64> = Vec::new();
            for new in order.iter().map(|x| &numbers[x.1 * m..][..m]) {
                let reached = kept.chunks_exact(m).any(|old| {
                    let better = old.iter().zip(new).position(|(old, new)| old + self.slack < *new);
                    *compared += better.map_or(m, |k| k + 1) as u64;
                    better.is_none()
                });
                if !reached {
                    kept.extend_from_slice(new);
                }
            }
            kept
        };
        self.counts.kept += (kept.len() / m) as u64;
        Vectors { width: m, numbers: kept }
    }

    // ------------------------------------------------------------ beliefs

    /// The number of a belief: probabilities over the places of a list, all above 0, their sum 1. Equal ones are one.
    fn number(&mut self, list: u32, weights: &[f64]) -> u32 {
        let mut hash = FxHasher::default();
        hash.write_u32(list);
        weights.iter().for_each(|w| hash.write_u64((w * BINS).round() as u64));
        let (hash, m) = (hash.finish(), weights.len());
        let head = self.heads.get(&hash).copied().unwrap_or(NONE);
        let mut k = head;
        while k != NONE {
            let known = &self.beliefs[k as usize];
            if known.list == list {
                self.counts.equal += m as u64;
                if self.weights[known.from as usize..][..m].iter().zip(weights).map(|(x, y)| (x - y).abs()).sum::<f64>() <= SAME {
                    return k;
                }
            }
            k = known.alike;
        }
        let k = self.beliefs.len() as u32;
        self.beliefs.push(Belief { list, from: self.weights.len() as u32, opened: [NONE; MOST], alike: head });
        self.weights.extend_from_slice(weights);
        self.heads.insert(hash, k);
        self.counts.equal += m as u64;
        self.counts.beliefs += 1;
        k
    }

    fn places_of(&self, b: u32) -> (Rc<[u32]>, Range<usize>) {
        let Belief { list, from, .. } = self.beliefs[b as usize];
        let places = self.lists[list as usize].places.clone();
        let to = from as usize + places.len();
        (places, from as usize..to)
    }

    /// The belief behind a group of observations after a move, with its probability.
    fn branch(&mut self, b: u32, a: usize, g: usize) -> Result<(f64, u32), Error> {
        let Belief { list, from, opened, .. } = self.beliefs[b as usize];
        let groups = self.groups(list, a);
        let k = if opened[a] == NONE { self.branches.len() } else { opened[a] as usize } + g;
        if opened[a] == NONE {
            self.beliefs[b as usize].opened[a] = self.branches.len() as u32;
            self.branches.resize(self.branches.len() + groups.len(), (0.0, NONE));
        }
        if self.branches[k].1 == NONE {
            self.check()?;
            let (group, mut after) = (&groups[g], std::mem::take(&mut self.scratch));
            after.clear();
            after.resize(self.lists[group.next as usize].places.len(), 0.0);
            group.terms.iter().for_each(|&(i, j, p)| after[j as usize] += self.weights[(from + i) as usize] * p);
            self.counts.products += group.terms.len() as u64;
            let total: f64 = after.iter().sum();
            after.iter_mut().for_each(|x| *x /= total);
            self.counts.scaled += 2 * after.len() as u64;
            self.branches[k] = (total, self.number(group.next, &after));
            self.scratch = after;
        }
        Ok(self.branches[k])
    }

    // ------------------------------------------------------------ the search

    /// By move a number that no policy exceeds: what the best move returns at most at every place, less what this one lacks there.
    fn bounds(&mut self, b: u32, r: usize) -> Row {
        let ((places, weights), mut top, mut less, mut best) = (self.places_of(b), 0.0, [0.0; MOST], every(self.n));
        for (&place, k) in places.iter().zip(weights) {
            self.upper(r, place);
            let (upper, w) = (self.uppers[r][place as usize].as_mut().unwrap(), self.weights[k]);
            top += w * upper.top;
            best &= upper.set;
            (0..self.n).filter(|a| upper.set >> a & 1 == 0).for_each(|a| less[a] += w * (upper.row[a] - upper.top));
            let others = (self.n - upper.set.count_ones() as usize) as u64;
            self.counts.lookups += 1 + others;
            self.counts.upper += if upper.read { 0 } else { others };
            upper.read = true;
        }
        // What the best moves return is added to what each of the others lacks somewhere.
        self.counts.reads += (self.n - best.count_ones() as usize) as u64;
        less[..self.n].iter_mut().for_each(|x| *x += top + self.pads[r]);
        less
    }

    /// The best of several ways at a belief: how much less it returns than if at every place the best way there could be taken.
    fn lacking(&mut self, ways: &Ways, from: u32) -> f64 {
        let mut least = f64::NEG_INFINITY;
        for way in ways {
            let mut x = 0.0;
            for &(i, less) in way {
                x += self.weights[(from + i) as usize] * less;
                self.counts.lookups += 1;
                // It only falls.
                if x <= least {
                    break;
                }
            }
            least = max(least, x);
        }
        self.counts.reads += ways.len() as u64;
        least
    }

    /// A belief with `r` steps to go. If the vectors cover them all, or if it is the last step, its values are known at once.
    fn node(&mut self, b: u32, r: usize) -> Result<usize, Error> {
        if let Some(&k) = self.at.get(&(b, r as u32)) {
            return Ok(k as usize);
        }
        let (mut q, known) = ([0.0; MOST], r == 1 || r <= self.last);
        if r > 1 && known {
            let (places, weights) = self.places_of(b);
            for (a, q) in q[..self.n].iter_mut().enumerate() {
                let plans = self.plans_with(self.beliefs[b as usize].list, a, r)?;
                *q = best(&plans, &self.weights[weights.clone()]);
                self.counts.lookups += plans.numbers.len() as u64;
                self.counts.reads += plans.len() as u64;
                debug_assert_eq!(places.len(), plans.width);
            }
        } else {
            q = self.bounds(b, r);
        }
        self.counts.reads += self.n as u64;
        self.counts.nodes += 1;
        let k = self.nodes.len();
        let top = largest(&q[..self.n]);
        self.nodes.push(Node { belief: b, r: r as u32, q, exact: if known { every(self.n) } else { 0 }, top, solved: known, first: top - self.pads[r], ahead: [NONE; MOST] });
        self.at.insert((b, r as u32), k as u32);
        Ok(k)
    }

    /// The value of a node if it is at least `floor`; else a number below `floor` that it does not exceed.
    fn value(&mut self, k: usize, floor: f64) -> Result<f64, Error> {
        loop {
            let Node { q, exact, top, solved, .. } = self.nodes[k];
            if solved || top < floor {
                return Ok(top);
            }
            let first = |set: u8| (0..self.n).find(|&a| set >> a & 1 == 1 && q[a] == top);
            if first(exact).is_some() {
                self.nodes[k].solved = true;
                return Ok(top);
            }
            let a = first(!exact).expect("a move with the largest number");
            // Below the value of another move this one need not be known, nor below what another one may still be worth.
            let rival = (0..self.n).filter(|&b| b != a).map(|b| q[b]).fold(floor, max);
            self.follow(k, a, rival)?;
        }
    }

    /// Works out the value of a move if it is at least `floor`; else a number below `floor` that it does not exceed.
    fn follow(&mut self, k: usize, a: usize, floor: f64) -> Result<(), Error> {
        let Node { belief: b, r, q, .. } = self.nodes[k];
        let r = r as usize;
        self.counts.followed += 1;
        let (x, exact) = if self.reached(self.beliefs[b as usize].list, a, r) {
            self.counts.told += 1;
            (q[a] - self.pads[r], true)
        } else {
            self.look_ahead(k, a, floor)?
        };
        let node = &mut self.nodes[k];
        node.q[a] = x;
        node.exact |= (exact as u8) << a;
        node.top = largest(&node.q[..self.n]);
        self.counts.reads += self.n as u64;
        Ok(())
    }

    /// The value of a move by the vectors of the steps behind it.
    fn read_off(&mut self, b: u32, r: usize, a: usize) -> Result<f64, Error> {
        let Belief { list, from, .. } = self.beliefs[b as usize];
        let short = self.short(list, a, r)?;
        let mut x = times(&short.fixed, &self.weights[from as usize..]);
        self.counts.lookups += short.fixed.len() as u64;
        self.counts.reads += short.open.len() as u64;
        for ways in &short.open {
            x += self.lacking(ways, from);
        }
        Ok(x)
    }

    /// What the upper table says of a move at a node less what its parts lack. Two numbers may stand for a part: what the next move lacks, and by how much the
    /// belief there has come down as far as it has been worked on.
    fn left(&mut self, look: usize) -> f64 {
        let (told, parts) = &self.looks[look];
        let part = |x: &Part| x.less + if x.node == NONE { 0.0 } else { x.p * (self.nodes[x.node as usize].top - self.nodes[x.node as usize].first) };
        self.counts.reads += all_of(1 + parts.iter().map(|x| (x.less != 0.0) as usize + (x.node != NONE) as usize).sum::<usize>());
        told + parts.iter().map(part).sum::<f64>()
    }

    /// The value of a move, or an upper value below `floor`; whether it is the value. The upper table's comes first. Behind every group of observations it is
    /// brought down in steps: by the next move, which has to be one for all places, and by the belief there.
    fn look_ahead(&mut self, k: usize, a: usize, floor: f64) -> Result<(f64, bool), Error> {
        let Node { belief: b, r, q, ahead, .. } = self.nodes[k];
        let (r, mut look, Belief { list, from, .. }) = (r as usize, ahead[a] as usize, self.beliefs[b as usize]);
        if ahead[a] == NONE {
            let ahead = self.ahead(list, a, r);
            let mut parts: Vec<Part> = ahead.rest.iter().map(|&group| Part { group, less: 0.0, node: NONE, p: 0.0 }).collect();
            for (i, ways) in &ahead.ways {
                parts[*i].less = self.lacking(ways, from);
            }
            look = self.looks.len();
            self.nodes[k].ahead[a] = look as u32;
            self.looks.push((q[a], parts));
        }
        let mut x = self.left(look);
        if r == 2 {
            // Behind the next move there is nothing.
            return Ok((x - self.pads[r], true));
        }
        if x < floor {
            return Ok((x, false));
        }
        if r <= self.last + 1 {
            return Ok((self.read_off(b, r, a)?, true));
        }
        for i in 0..self.looks[look].1.len() {
            let mut y = self.looks[look].1[i];
            if y.node == NONE {
                let (p, next) = self.branch(b, a, y.group)?;
                (y.p, y.node) = (self.gamma * p, self.node(next, r - 1)? as u32);
                self.looks[look].1[i] = y;
                x = self.left(look);
            }
            let next = y.node as usize;
            // What this belief has to be worth for the move to reach the floor: a division, added to what it may be worth.
            self.counts.reads += 2;
            self.value(next, self.nodes[next].top + (floor - x) / y.p)?;
            x = self.left(look);
            if x >= floor && !self.nodes[next].solved {
                // Rounding: it lies below what it has to be worth, and the sum does not show it.
                self.value(next, f64::NEG_INFINITY)?;
                x = self.left(look);
            }
            if x < floor {
                return Ok((x, false));
            }
        }
        Ok((x - self.pads[r], true))
    }

    // ------------------------------------------------------------ what is asked

    /// The number of a mind: its belief over states, of total 1. It holds until `forget`.
    pub fn mind(&mut self, belief: &[(u32, f64)]) -> u32 {
        let rows = belief.iter().filter(|x| x.1 > 0.0).map(|&(state, w)| (0, self.place(state), w)).collect();
        let rows = added(rows, &mut self.counts.reads);
        let total: f64 = rows.iter().map(|x| x.2).sum();
        self.counts.scaled += 2 * rows.len() as u64;
        let (places, weights): (Vec<u32>, Vec<f64>) = rows.into_iter().map(|x| (x.1, x.2 / total)).unzip();
        let list = self.list(places);
        self.number(list, &weights)
    }

    /// Its belief, each place told by the first of its states.
    pub fn belief(&self, mind: u32) -> Vec<(u32, f64)> {
        let (places, weights) = self.places_of(mind);
        places.iter().zip(&self.weights[weights]).map(|(&place, &w)| (self.places[place as usize].state, w)).collect()
    }

    /// The minds after a move, by the place of the observation among all of the agent. What is missing cannot be observed.
    pub fn after(&mut self, mind: u32, a: usize) -> Result<Vec<(u32, u32)>, Error> {
        let mut after = Vec::new();
        for (g, group) in self.groups(self.beliefs[mind as usize].list, a).iter().enumerate() {
            let next = self.branch(mind, a, g)?.1;
            after.extend(group.seen.iter().map(|&o| (o, next)));
        }
        after.sort_unstable();
        Ok(after)
    }

    /// The mind after a move and one observation, by its place among all of the agent; none if it cannot be observed. Only this belief is formed, and
    /// with it the same one behind other observations that tell the same.
    pub fn next(&mut self, mind: u32, a: usize, o: u32) -> Result<Option<u32>, Error> {
        let groups = self.groups(self.beliefs[mind as usize].list, a);
        let Some(g) = groups.iter().position(|group| group.seen.contains(&o)) else { return Ok(None) };
        Ok(Some(self.branch(mind, a, g)?.1))
    }

    /// A lower and an upper value of every move, by the two tables.
    pub fn look(&mut self, mind: u32) -> Result<[(f64, f64); MOST], Error> {
        let up = if self.horizon > 1 && self.horizon <= self.last { self.bounds(mind, self.horizon) } else { self.node(mind, self.horizon).map(|k| self.nodes[k].q)? };
        let ((places, weights), mut lo) = (self.places_of(mind), [0.0; MOST]);
        for (&place, k) in places.iter().zip(weights) {
            for (a, x) in lo[..self.n].iter_mut().enumerate() {
                *x += self.weights[k] * self.lower(self.horizon, place, a);
            }
        }
        lo.iter_mut().for_each(|x| *x -= self.pads[self.horizon]);
        // With one step to go both tables hold the expected reward.
        self.counts.lookups += if self.horizon == 1 { 0 } else { (self.n * places.len()) as u64 };
        self.counts.looked += 1;
        Ok(std::array::from_fn(|a| (lo[a], up[a])))
    }

    /// The set of best moves, with the value of each of them.
    pub fn solve(&mut self, mind: u32) -> Result<Solved, Error> {
        let k = self.node(mind, self.horizon)?;
        self.counts.solved += 1;
        loop {
            let Node { q, exact, .. } = self.nodes[k];
            let (all, sure) = (0..self.n, |a: usize| exact >> a & 1 == 1);
            let best = all.clone().filter(|&a| sure(a)).map(|a| q[a]).fold(f64::NEG_INFINITY, max);
            // What a best move has to be worth.
            let tie = TIE_TOLERANCE * max(1.0, best.abs());
            let line = if exact == 0 { best } else { best - tie - self.rounding };
            let open = |but: usize| (0..self.n).filter(|&a| a != but && !sure(a) && q[a] >= line).reduce(|x, y| if q[y] > q[x] { y } else { x });
            let Some(a) = open(MOST) else {
                let set = |line: f64| all.clone().filter(|&a| sure(a) && q[a] >= line).fold(0, |set, a| set | 1 << a);
                let (possible, certain) = (set(line), set(best - tie + self.rounding));
                let close = all.clone().any(|a| best - q[a] > self.rounding && best - q[a] < CLOSE);
                return Ok(Solved { possible, certain: if possible.is_power_of_two() { possible } else { certain }, values: q, exact: exact as u32, close });
            };
            let rival = open(a).map_or(line, |b| max(line, q[b]));
            self.follow(k, a, rival)?;
        }
    }

    /// The value of every move.
    pub fn values(&mut self, mind: u32) -> Result<Row, Error> {
        let k = self.node(mind, self.horizon)?;
        for a in 0..self.n {
            if self.nodes[k].exact >> a & 1 == 0 {
                self.follow(k, a, f64::NEG_INFINITY)?;
            }
        }
        Ok(self.nodes[k].q)
    }

    /// A best move with `r` steps to go. With `after` it gives the whole plan of a mind.
    pub fn best(&mut self, mind: u32, r: usize) -> Result<usize, Error> {
        let k = self.node(mind, r)?;
        let top = self.value(k, f64::NEG_INFINITY)?;
        let Node { q, exact, .. } = self.nodes[k];
        Ok((0..self.n).find(|&a| exact >> a & 1 == 1 && q[a] == top).expect("a solved node has a best move"))
    }
}

/// What it counts to add up `n` numbers.
pub(super) fn all_of(n: usize) -> u64 {
    if n > 1 { n as u64 } else { 0 }
}

/// (first key, second key, weight), sorted, the weights of equal keys added up.
fn added(mut rows: Vec<(u32, u32, f64)>, joined: &mut u64) -> Vec<(u32, u32, f64)> {
    rows.sort_by_key(|x| (x.0, x.1));
    *joined += rows.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)).map(|x| all_of(x.len())).sum::<u64>();
    rows.dedup_by(|x, known| {
        let same = (x.0, x.1) == (known.0, known.1);
        known.2 += if same { x.2 } else { 0.0 };
        same
    });
    rows
}

/// Equal up to rounding.
fn near(x: f64, y: f64) -> bool {
    (x - y).abs() <= 8.0 * f64::EPSILON * x.abs()
}

/// Whether an observation with the places `next` behind it and the probability `p` tells the same as those of `news`.
fn in_proportion(news: &News, next: &[(u32, f64)], p: f64, compared: &mut u64, joined: &mut u64) -> bool {
    let all: f64 = news.seen.iter().map(|x| x.1).sum();
    *joined += all_of(news.seen.len());
    news.next.len() == next.len() && news.next.iter().zip(next).all(|(x, y)| {
        *compared += 1;
        x.0 == y.0 && near(x.1 * p, y.1 * all)
    })
}

/// Whether two observations tell the same at every belief on a list: at each place the same news, their probabilities in one proportion everywhere.
fn tell_the_same(x: &[(u32, f64)], y: &[(u32, f64)], compared: &mut u64) -> bool {
    let mut scale = None;
    x.iter().zip(y).all(|(x, y)| {
        *compared += 1;
        x.0 == y.0 && (x.0 == NONE || {
            let (of_x, of_y) = *scale.get_or_insert((x.1, y.1));
            near(x.1 * of_y, y.1 * of_x)
        })
    })
}

/// Of the lines from (0, x) to (1, y) those that are the highest somewhere between.
fn highest(numbers: &[f64], slack: f64, compared: &mut u64) -> Vec<f64> {
    let mut lines: Vec<(f64, f64)> = numbers.chunks_exact(2).map(|x| (x[0], x[1])).collect();
    lines.sort_by(|x, y| (x.1 - x.0).total_cmp(&(y.1 - y.0)).then(x.0.total_cmp(&y.0)));
    *compared += sorting(lines.len()) as u64;
    // Each with the point from which on it is the highest, the steeper ones later.
    let mut kept: Vec<(f64, f64, f64)> = Vec::new();
    for (x, y) in lines {
        *compared += 1;
        if kept.last().is_some_and(|&(_, u, v)| x <= u + slack && y <= v + slack) {
            continue;
        }
        let mut from = 0.0;
        while let Some(&(at, u, v)) = kept.last() {
            *compared += 1;
            from = (u - x) / ((y - x) - (v - u));
            if from > at {
                break;
            }
            kept.pop();
            from = 0.0;
        }
        if from < 1.0 {
            kept.push((from, x, y));
        }
    }
    kept.into_iter().flat_map(|x| [x.1, x.2]).collect()
}

/// Comparisons to sort a list.
fn sorting(many: usize) -> usize {
    many * (usize::BITS - (many - 1).leading_zeros()) as usize
}

fn times(vector: &[f64], weights: &[f64]) -> f64 {
    vector.iter().zip(weights).map(|(x, w)| x * w).sum()
}

fn best(vectors: &Vectors, weights: &[f64]) -> f64 {
    vectors.each().map(|x| times(x, weights)).fold(f64::NEG_INFINITY, max)
}

fn largest(x: &[f64]) -> f64 {
    x.iter().copied().fold(f64::NEG_INFINITY, max)
}

/// The set of all moves.
fn every(n: usize) -> u8 {
    ((1u32 << n) - 1) as u8
}

/// The memory that the program holds now.
fn resident_kib() -> u64 {
    let pages = std::fs::read_to_string("/proc/self/statm").ok().and_then(|x| x.split(' ').nth(1).and_then(|x| x.parse::<u64>().ok()));
    pages.unwrap_or(0) * unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64 / 1024
}
