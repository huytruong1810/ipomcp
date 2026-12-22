//! The published branch and bound for I-POMDPs, the standard heuristic search, and the steps that lead from the first to our planner: one
//! engine with switches, and every product of its belief arithmetic counted. Exact beliefs only. No clock is read here.
//!
//! - `bb`: Sonu, Chen and Doshi, JAIR 59 (2017), section 5, Algorithms 2 to 5. A round goes down from the root. At a history it takes the
//!   action with the largest upper value. An action taken for the first time gets a child for every observation, each with its nested
//!   belief and with bounds from two tables over physical states; else the round goes on in all of its children. Actions whose upper value
//!   lies below the largest lower one are dropped. The search ends when the two values of the root are equal.
//!   Two things in it are ours. The tables choose one action of j for reward, transition and observation together; the printed ones choose
//!   it for every single number, which bounds a value only as long as no later value is negative (`Tables`). And a model of j is solved by
//!   the same search one level down, until every action that is not dropped is closed, because i needs all of j's best actions.
//! - `hsvi`: every model of j is solved by enumeration when it is first needed; then the standard online search on what is one agent's
//!   problem: the largest upper value, the observation with the largest weighted gap, one new history for each round, until the root's gap
//!   is at most epsilon.
//! - `bb-early`, `hsvi-early`: the same with the best end that they can have. A search ends as soon as what is asked is known: at i's root when the
//!   largest lower value is at least the upper value of every other action, at a model of j when its set of best actions is known.
//!   `bb-early-free` is a floor and no method: the published table is counted as if it cost nothing (`Rules::free`).
//! - `s1` to `s5`, `planner`: the ladder, each step on top of the one before (`Rules::named`). The last is our planner with exact beliefs, as it was at
//!   commit 90bdba5; `planner-timed` is the one of the timed program, which leaves out products that nothing asks for.
//! - `exact`: the exact solver of `exact.rs` with its products counted.
//!
//! The tables over physical states are those of `state_tables.rs` and `published.rs`; `planner` alone keeps the ones of our planner.

use std::cell::Cell;
use std::rc::Rc;

use indexmap::IndexMap;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::{json, Map, Value as J};

use super::state_tables::Side;
use super::{plausible_sets, pmax, tighten, Bank, Config, Plan, LEVEL0};
use crate::belief::{self, Error, FilterState, Groups, Model};
use crate::exact::{max_first, REFERENCE_BRANCHES, TIE_TOLERANCE};
use crate::num::{argmax, fsum, max, min};
use crate::physics::Physics;
use crate::run::{greedy_policy, GAMMA};

mod command;
mod published;
#[cfg(test)]
mod tests;

pub use command::main;
use published::Published;

type Law = Rc<[(usize, f64)]>;

/// How the tables over physical states choose the actions of j.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tables {
    /// One action for each state and own action, the same for reward, transition and observation. Valid for rewards of any sign.
    Joint,
    /// As printed: chosen for the reward and for every single probability on its own.
    Printed,
    /// As printed, after the smallest reward has been taken off every step, also off the steps after the end: then no value is negative.
    Shifted,
}

/// The switches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rules {
    /// i's own problem is enumerated as well: the exact solver.
    enumerate: bool,
    /// Models of j are solved by enumeration, else by the same search one level down.
    exact_models: bool,
    tables: Tables,
    /// The lower table holds every fixed sequence of own actions, as published, else only one action repeated, as in our planner.
    sequences: bool,
    /// The table of sequences is counted as if it cost nothing and had one line for each first action: a floor for whatever could be done to make this
    /// table smaller, and no program that could exist.
    free: bool,
    /// The first step of a new history's bounds uses j's modeled actions, else the tables cover it like every later step.
    modeled_step: bool,
    /// A round follows the one observation with the largest weighted gap, else all of them.
    one_branch: bool,
    /// The nested belief of a child is formed when the search enters it, and a model inside it is updated for the observations that occur there; else
    /// all children are formed as soon as their action is opened, and a model is updated for all of its observations in one pass over its atoms.
    late_beliefs: bool,
    /// The last two steps are solved at once.
    two_steps: bool,
    /// i's search ends when all of its best actions are known, else when its two values are equal, which proves one of them.
    whole_set: bool,
    /// A search ends as soon as what is asked is known, however wide the value still is: one best action of i, the set of best actions of a model.
    early: bool,
    /// Actions are dropped by their bounds, else the bounds decide the order only and everything is opened.
    drop: bool,
    /// Beliefs that differ by rounding only are one, and histories of one level with the same belief and steps to go are one, in all searches of the
    /// level: what is learnt on one way to them holds on all.
    merge: bool,
    /// Habits of our planner that change no bound: its own tables over physical states; a search makes a first round even where the first bounds
    /// already tell the set of best actions.
    habits: bool,
    /// A habit that it had until commit 90bdba5: a new history gets the observation probabilities of all its actions. The timed program makes them for
    /// an action when the search first follows it, and at a root also for every action that the bounds alone have closed (`Engine::score`).
    all_outlooks: bool,
}

impl Rules {
    /// `NAME-apart`: the same with equal histories kept apart.
    pub fn named(method: &str) -> Option<Rules> {
        if let Some(name) = method.strip_suffix("-apart") {
            return Rules::named(name).map(|rules| Rules { merge: false, ..rules });
        }
        let bb = Rules {
            enumerate: false,
            exact_models: false,
            tables: Tables::Joint,
            sequences: true,
            free: false,
            modeled_step: false,
            one_branch: false,
            late_beliefs: false,
            two_steps: false,
            whole_set: false,
            early: false,
            drop: true,
            merge: true,
            habits: false,
            all_outlooks: false,
        };
        let s1 = Rules { modeled_step: true, ..bb };
        let s1r = Rules { sequences: false, ..s1 };
        let s2 = Rules { one_branch: true, ..s1r };
        let s3 = Rules { late_beliefs: true, ..s2 };
        let s4 = Rules { two_steps: true, ..s3 };
        let s5 = Rules { whole_set: true, ..s4 };
        let hsvi = Rules { exact_models: true, ..s3 };
        Some(match method {
            "bb" => bb,
            "bb-repeat" => Rules { sequences: false, ..bb },
            "bb-shifted" => Rules { tables: Tables::Shifted, ..bb },
            "bb-printed" => Rules { tables: Tables::Printed, ..bb },
            "bb-whole" => Rules { drop: false, ..bb },
            "bb-early" => Rules { sequences: false, early: true, ..bb },
            "bb-early-sequences" => Rules { early: true, ..bb },
            "bb-early-free" => Rules { early: true, free: true, ..bb },
            "s1" => s1,
            "s1r" => s1r,
            "s2" => s2,
            "s3" => s3,
            "s4" => s4,
            "s5" => s5,
            "planner" => Rules { merge: false, habits: true, all_outlooks: true, ..s5 },
            "planner-timed" => Rules { merge: false, habits: true, ..s5 },
            "hsvi" => hsvi,
            "hsvi-sequences" => Rules { sequences: true, ..hsvi },
            "hsvi-early" => Rules { early: true, ..hsvi },
            "exact" => Rules { enumerate: true, exact_models: true, merge: false, ..bb },
            _ => return None,
        })
    }
}

// ---------------------------------------------------------------- the work

/// What a product belongs to: the expected reward of an action, the probabilities of its observations, the nested belief of a history, the
/// update of a model inside such a belief.
const REWARD: usize = 0;
const OUTLOOK: usize = 1;
const HISTORY: usize = 2;
const MODEL: usize = 3;
const KINDS: [&str; 4] = ["rewards", "observation_probabilities", "beliefs_of_histories", "updates_of_models"];

/// The work of the searches of one level.
#[derive(Clone, Default)]
struct Work {
    /// Products (state and model, other agent's action, next state, observation) by kind, as `COUNTS.md` of the prototype counts them: one for
    /// the reward of (atom, other's action) under an own action, one for each (next state, own observation, other's observation) after it.
    rows: [u64; 4],
    /// Look-ups: products of a history's mass at one physical state with one entry of a table over physical states (of returns, or of the next
    /// state and observation). They do not grow with the nested belief.
    lookups: u64,
    /// Numbers read to bring intervals up to date, to drop actions, to choose where to go on and to see whether the end is reached: the ends of
    /// the intervals of actions and children, and sums of look-ups that are compared. Neither a product nor a look-up counts them.
    bookkeeping: Cell<u64>,
    /// Different models of this level in the beliefs formed one level up.
    met: FxHashSet<u32>,
    /// Models whose actions were needed: those whose best actions the tables at their own belief already tell, and the others, in which the search
    /// took at least one step.
    by_tables: u64,
    searched: u64,
    /// Of both, those that ended before a first round.
    at_start: u64,
    rounds: u64,
    longest: u64,
    /// Histories with bounds of their own, actions opened at them, and nested beliefs formed for histories and for models.
    histories: u64,
    openings: u64,
    beliefs: u64,
    updates: u64,
}

impl Work {
    fn json(&self, level: usize) -> J {
        let rows: Map<String, J> = KINDS.iter().zip(self.rows).map(|(k, n)| (k.to_string(), J::from(n))).collect();
        json!({"level": level, "models_met": self.met.len(), "models_by_tables": self.by_tables, "models_searched": self.searched, "rounds": self.rounds,
               "longest_search": self.longest, "histories": self.histories, "openings": self.openings, "beliefs": self.beliefs, "updates": self.updates,
               "rows": self.rows.iter().sum::<u64>(), "rows_by_kind": rows, "lookups": self.lookups, "bookkeeping": self.bookkeeping.get()})
    }
}

// ---------------------------------------------------------------- the tree

/// One observation of an action: its probability, bounds on probability times value from the parent's belief, and the child once it has a
/// belief of its own.
struct Branch {
    observation: u32,
    p: f64,
    lo: f64,
    hi: f64,
    child: Option<usize>,
}

/// A history: the nested belief it leads to, steps to go, bounds on its value and on every action's.
struct History {
    model: Rc<Model>,
    r: usize,
    lo: f64,
    hi: f64,
    q: Vec<(f64, f64)>,
    dropped: Vec<bool>,
    solved: bool,
    branches: Vec<Vec<Branch>>,
    opened: Vec<bool>,
    /// Without dropping: actions whose whole tree is open.
    complete: Vec<bool>,
    /// The last round that came here.
    round: u64,
}

/// The histories of a search; with `Rules::merge` those of all searches of its level.
#[derive(Default)]
struct Tree {
    nodes: Vec<History>,
    /// With `Rules::merge`: histories by belief and steps to go.
    places: FxHashMap<(u32, usize), usize>,
    /// The search at work: its root, what it asks, its rounds so far.
    root: usize,
    whole_set: bool,
    rounds: u64,
    /// The rounds of all searches so far.
    stamp: u64,
    /// Whether this round has opened an action, made or found a history, or moved a bound.
    moved: bool,
}

/// `NodeBounds` of any table: the first bounds of a history, and per action the bounds on probability times value of every observation (none
/// if the tables cover the first step).
struct Start {
    q: Vec<(f64, f64)>,
    branches: Vec<Vec<(u32, f64, f64)>>,
}

impl Start {
    fn branch(&self, a: usize, o: u32) -> (f64, f64) {
        let &(_, lo, hi) = self.branches[a].iter().find(|b| b.0 == o).expect("a branch of positive mass");
        (lo, hi)
    }
}

/// Beliefs are one if the sum of their absolute differences is at most this. They are looked up by their probabilities times `BINS`, rounded; the
/// factor keeps common fractions off the edges between two bins.
const SAME: f64 = 1e-13;
const BINS: f64 = 1e11 * std::f64::consts::FRAC_1_SQRT_2;

/// A mass over physical states; the flag marks the part whose other agent is at level 0, so that its law is known.
type Mass = Vec<((u32, bool), f64)>;

// ---------------------------------------------------------------- the engine

/// What one decision has computed, by content of the beliefs. Nothing here outlives a decision.
#[derive(Default)]
struct Store {
    /// With `Rules::merge`: models by level and rounded belief, and for every model met the one that stands for it.
    alike: FxHashMap<(usize, Box<[(u32, u32, u64)]>), Vec<Rc<Model>>>,
    first: FxHashMap<u32, Rc<Model>>,
    laws: FxHashMap<u32, Law>,
    rewards: FxHashMap<(u32, usize), f64>,
    outlooks: FxHashMap<(u32, usize), Rc<[(u32, f64)]>>,
    successors: FxHashMap<(u32, usize, u32), Rc<Model>>,
    opened: FxHashMap<(u32, usize), Rc<[(u32, f64, Rc<Model>)]>>,
    starts: FxHashMap<(u32, usize), Rc<Start>>,
    values: FxHashMap<(u32, usize), Rc<[f64]>>,
}

pub struct Engine {
    physics: Rc<dyn Physics>,
    horizon: usize,
    gamma: f64,
    rules: Rules,
    /// The most products that a decision may take, look-ups and the making of tables included, and the most memory of the program in KiB.
    limit: u64,
    memory: u64,
    /// Products of nested beliefs, look-ups, and all products at the next reading of the memory.
    spent: u64,
    looks: u64,
    reading: u64,
    work: Vec<Work>,
    store: Store,
    /// Our planner's bank, for its tolerances and, with its habits, its tables over physical states.
    base: Bank,
    plans: [Plan; 2],
    uniform: [Law; 2],
    orders: [FxHashMap<u32, usize>; 2],
    side: [Side; 2],
    published: [Published; 2],
    /// By agent, the (state, own action) whose law of the next state and observation against level 0 was made for a first step; the products behind.
    averaged: [FxHashSet<(u32, usize)>; 2],
    averaging: u64,
    /// By level: the histories that its searches share.
    graphs: Vec<Tree>,
    /// Products behind the tables that were there when the count began.
    tables_before: u64,
}

/// What a new count forgets first: nothing; all but the tables over physical states; everything.
#[derive(Clone, Copy, PartialEq)]
enum Forget {
    Nothing,
    Beliefs,
    Everything,
}

impl Engine {
    pub fn new(physics: Rc<dyn Physics>, level: usize, horizon: usize, rules: Rules, limit: u64) -> Engine {
        let none = Config { simulations: 0, modeled_simulations: 0, pilot: None };
        let base = Bank::new(physics.clone(), horizon, FilterState::exact(REFERENCE_BRANCHES), none, none, (0, level));
        let uniform = |agent| {
            let n = physics.n_actions(agent);
            (0..n).map(|a| (a, 1.0 / n as f64)).collect::<Law>()
        };
        let order = |agent| physics.all_observations(agent).iter().enumerate().map(|(k, &o)| (o, k)).collect();
        let plan = |agent| {
            // Two beliefs that are taken as one differ by at most `SAME`, once at every step.
            let (lo, hi) = physics.reward_bounds(agent);
            let returns = (0..horizon).fold(0.0, |x, _| 1.0 + GAMMA * x) * max(lo.abs(), hi.abs());
            let more = if rules.merge { horizon as f64 * SAME * returns } else { 0.0 };
            let plan = base.plan(agent);
            Plan { rounding: plan.rounding + more, gap: plan.gap + more, ..plan }
        };
        Engine {
            horizon,
            gamma: GAMMA,
            rules,
            limit,
            memory: u64::MAX,
            spent: 0,
            looks: 0,
            reading: 0,
            work: vec![Work::default(); level + 1],
            store: Store::default(),
            plans: [plan(0), plan(1)],
            base,
            uniform: [uniform(0), uniform(1)],
            orders: [order(0), order(1)],
            side: [0, 1].map(|agent| Side::new(&physics, agent, GAMMA, horizon)),
            published: Self::published(&physics, rules),
            averaged: Default::default(),
            averaging: 0,
            graphs: (0..=level).map(|_| Tree::default()).collect(),
            tables_before: 0,
            physics,
        }
    }

    fn published(physics: &Rc<dyn Physics>, rules: Rules) -> [Published; 2] {
        [0, 1].map(|agent| Published::new(if rules.tables == Tables::Shifted { min(0.0, physics.reward_bounds(agent).0) } else { 0.0 }))
    }

    fn count(&mut self, level: usize, kind: usize, rows: u64) -> Result<(), Error> {
        self.work[level].rows[kind] += rows;
        self.spent += rows;
        self.check()
    }

    fn read(&self, level: usize, numbers: usize) {
        let x = &self.work[level].bookkeeping;
        x.set(x.get() + numbers as u64);
    }

    /// Ends the run at the limit of all products together or at the limit of memory.
    fn check(&mut self) -> Result<(), Error> {
        // The tables of our planner are counted at the end only.
        let all = self.spent + self.looks + if self.rules.habits { 0 } else { self.table_making() };
        if all > self.limit {
            return Err(Error::Budget("products".into()));
        }
        if self.memory < u64::MAX && all >= self.reading {
            self.reading = all + (1 << 20);
            if resident_kib() > self.memory {
                return Err(Error::Budget("memory".into()));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ nested beliefs

    /// The model that stands for `m`: the first one met whose belief is the same up to rounding.
    fn one(&mut self, m: Rc<Model>) -> Rc<Model> {
        if !self.rules.merge {
            return m;
        }
        if let Some(x) = self.store.first.get(&m.cid) {
            return x.clone();
        }
        let atoms = |m: &Model| {
            let mut atoms: Vec<(u32, u32, f64)> = m.belief.as_ref().unwrap().mass.iter().map(|(s, other, p)| (*s, other.cid, *p)).collect();
            atoms.sort_unstable_by_key(|x| (x.0, x.1));
            atoms
        };
        let mine = atoms(&m);
        let alike = self.store.alike.entry((m.frame.level, mine.iter().map(|x| (x.0, x.1, (x.2 * BINS).round() as u64)).collect())).or_default();
        let near = |x: &&Rc<Model>| atoms(x).iter().zip(&mine).map(|(x, y)| (x.2 - y.2).abs()).sum::<f64>() <= SAME;
        let x = alike.iter().find(near).cloned().unwrap_or_else(|| {
            alike.push(m.clone());
            m.clone()
        });
        self.store.first.insert(m.cid, x.clone());
        x
    }

    /// The same for a model that comes from elsewhere, with all models inside.
    fn whole(&mut self, m: &Rc<Model>) -> Result<Rc<Model>, Error> {
        if !self.rules.merge || m.frame.level == 0 {
            return Ok(m.clone());
        }
        if let Some(x) = self.store.first.get(&m.cid) {
            return Ok(x.clone());
        }
        let (mut groups, mut changed) = (Groups::new(), false);
        for (state, other, p) in m.belief.clone().unwrap().mass.iter() {
            let x = self.whole(other)?;
            changed |= x.cid != other.cid;
            groups.add(*state, &x, *p);
        }
        let x = if changed { belief::model(&m.frame, Some(belief::from_groups(groups)?)) } else { m.clone() };
        let x = self.one(x);
        self.store.first.insert(m.cid, x.clone());
        Ok(x)
    }

    /// What the agent of `m` does: anything at level 0, else one of the best actions for all `horizon` steps.
    fn law(&mut self, m: &Rc<Model>) -> Result<Law, Error> {
        let (agent, level) = (m.frame.agent, m.frame.level);
        if level == 0 {
            return Ok(self.uniform[agent].clone());
        }
        if let Some(law) = self.store.laws.get(&m.cid) {
            return Ok(law.clone());
        }
        let law: Law = if self.rules.exact_models {
            let q = self.values(m, self.horizon)?;
            self.read(level, q.len());
            self.work[level].searched += 1;
            greedy_policy(&q.iter().copied().enumerate().collect::<Vec<_>>(), TIE_TOLERANCE).into()
        } else {
            let q = self.search(m)?;
            self.read(level, 2 * q.len());
            let (_, plausible) = plausible_sets(&q, TIE_TOLERANCE, self.plans[agent].rounding)?;
            let best: Vec<usize> = (0..plausible.len()).filter(|&a| plausible[a]).collect();
            best.iter().map(|&a| (a, 1.0 / best.len() as f64)).collect()
        };
        self.store.laws.insert(m.cid, law.clone());
        Ok(law)
    }

    /// The expected reward of `a` at `m`.
    fn reward(&mut self, m: &Rc<Model>, a: usize) -> Result<f64, Error> {
        if let Some(&x) = self.store.rewards.get(&(m.cid, a)) {
            return Ok(x);
        }
        let (physics, me) = (self.physics.clone(), m.frame.agent);
        let (mut terms, mut rows) = (Vec::new(), 0);
        for (state, other, mass) in m.belief.clone().unwrap().mass.iter() {
            for &(b, q) in self.law(other)?.iter() {
                rows += 1;
                terms.extend(physics.transition(*state, joint(me, a, b)).iter().map(|t| mass * q * t.p * t.r[me]));
            }
        }
        self.count(m.frame.level, REWARD, rows)?;
        let x = fsum(terms);
        self.store.rewards.insert((m.cid, a), x);
        Ok(x)
    }

    /// The observations after `a` at `m` while the episode goes on, with their probabilities (`Bank::continuation_law`).
    fn outlook(&mut self, m: &Rc<Model>, a: usize) -> Result<Rc<[(u32, f64)]>, Error> {
        if let Some(x) = self.store.outlooks.get(&(m.cid, a)) {
            return Ok(x.clone());
        }
        let (physics, me) = (self.physics.clone(), m.frame.agent);
        let mut terms: IndexMap<u32, Vec<f64>> = IndexMap::new();
        let mut rows = 0;
        for (state, other, mass) in m.belief.clone().unwrap().mass.iter() {
            for &(b, q) in self.law(other)?.iter() {
                let joint = joint(me, a, b);
                for t in physics.transition(*state, joint).iter().filter(|t| !physics.terminal(t.to)) {
                    for &(o, likelihood) in physics.observe(t.to, joint, me).iter() {
                        rows += 1;
                        terms.entry(o).or_default().push(mass * q * t.p * likelihood);
                    }
                }
            }
        }
        self.count(m.frame.level, OUTLOOK, rows)?;
        terms.sort_unstable_by_key(|o, _| self.orders[me][o]);
        let x: Rc<[(u32, f64)]> = terms.into_iter().map(|(o, p)| (o, fsum(p))).filter(|&(_, p)| p > 0.0).collect();
        self.store.outlooks.insert((m.cid, a), x.clone());
        Ok(x)
    }

    /// The model after `a` and `o` while the episode goes on (`belief::advance`), as the belief of a history or inside one (`kind`).
    fn successor(&mut self, m: &Rc<Model>, a: usize, o: u32, kind: usize) -> Result<Rc<Model>, Error> {
        if let Some(x) = self.store.successors.get(&(m.cid, a, o)) {
            return Ok(x.clone());
        }
        let (physics, me) = (self.physics.clone(), m.frame.agent);
        let impossible = || {
            let (agent, level, action) = (["i", "j"][me], m.frame.level, physics.action_name(me, a));
            Error::Unsupported(format!("a model of agent {agent} at level {level} gives probability 0 to observation {o} after its own action {action}"))
        };
        if kind == MODEL && !self.rules.late_beliefs && !self.rules.enumerate {
            return self.open(m, a, MODEL)?.iter().find(|x| x.0 == o).map(|x| x.2.clone()).ok_or_else(impossible);
        }
        let (mut groups, mut rows) = (Groups::new(), 0);
        for (state, other, mass) in m.belief.clone().unwrap().mass.iter() {
            for &(b, q) in self.law(other)?.iter() {
                let joint = joint(me, a, b);
                for t in physics.transition(*state, joint).iter().filter(|t| !physics.terminal(t.to)) {
                    rows += 1;
                    let likelihood = physics.observe(t.to, joint, me).iter().find(|x| x.0 == o).map_or(0.0, |x| x.1);
                    if likelihood == 0.0 {
                        continue;
                    }
                    let weight = mass * q * t.p * likelihood;
                    if other.frame.level == 0 {
                        groups.add(t.to, other, weight);
                        continue;
                    }
                    for &(seen, p) in physics.observe(t.to, joint, 1 - me).iter() {
                        rows += 1;
                        let next = self.successor(other, b, seen, MODEL)?;
                        groups.add(t.to, &next, weight * p);
                    }
                }
            }
        }
        self.count(m.frame.level, kind, rows)?;
        if groups.is_empty() {
            return Err(impossible());
        }
        let next = self.one(belief::model(&m.frame, Some(belief::from_groups(groups)?)));
        self.store.successors.insert((m.cid, a, o), next.clone());
        self.formed(&next, kind);
        Ok(next)
    }

    /// Every (observation, probability, model) after `a` at `m`, all of them in one pass over the atoms (Algorithm 4), as the beliefs of histories or
    /// inside them (`kind`).
    fn open(&mut self, m: &Rc<Model>, a: usize, kind: usize) -> Result<Rc<[(u32, f64, Rc<Model>)]>, Error> {
        if let Some(x) = self.store.opened.get(&(m.cid, a)) {
            return Ok(x.clone());
        }
        let (physics, me) = (self.physics.clone(), m.frame.agent);
        // The exact solver multiplies in another order and does not share these beliefs with the updates of models; both are kept in its count.
        let as_exact = self.rules.enumerate;
        let mut parts: IndexMap<u32, (Vec<f64>, Groups)> = IndexMap::new();
        let mut rows = 0;
        for (state, other, mass) in m.belief.clone().unwrap().mass.iter() {
            for &(b, q) in self.law(other)?.iter() {
                let joint = joint(me, a, b);
                for t in physics.transition(*state, joint).iter().filter(|t| !physics.terminal(t.to)) {
                    let mut nexts = Vec::new();
                    if other.frame.level > 0 {
                        for &(seen, p) in physics.observe(t.to, joint, 1 - me).iter() {
                            nexts.push((self.successor(other, b, seen, MODEL)?, p));
                        }
                    }
                    for &(o, likelihood) in physics.observe(t.to, joint, me).iter() {
                        if likelihood == 0.0 {
                            continue;
                        }
                        let (terms, groups) = parts.entry(o).or_default();
                        let weight = mass * q * t.p * likelihood;
                        if other.frame.level == 0 {
                            rows += 1;
                            groups.add(t.to, other, weight);
                            terms.push(weight);
                            continue;
                        }
                        rows += nexts.len() as u64;
                        for (next, p) in &nexts {
                            let each = if as_exact { mass * q * t.p * p * likelihood } else { weight * p };
                            groups.add(t.to, next, each);
                            if as_exact {
                                terms.push(each);
                            }
                        }
                        if !as_exact {
                            terms.push(weight);
                        }
                    }
                }
            }
        }
        self.count(m.frame.level, kind, rows)?;
        parts.sort_unstable_by_key(|o, _| self.orders[me][o]);
        let mut out = Vec::with_capacity(parts.len());
        for (o, (terms, groups)) in parts {
            let next = self.one(belief::model(&m.frame, Some(belief::from_groups(groups)?)));
            let next = if as_exact { next } else { self.store.successors.entry((m.cid, a, o)).or_insert(next).clone() };
            self.formed(&next, kind);
            out.push((o, fsum(terms), next));
        }
        let out: Rc<[(u32, f64, Rc<Model>)]> = out.into();
        self.store.opened.insert((m.cid, a), out.clone());
        Ok(out)
    }

    fn formed(&mut self, m: &Rc<Model>, kind: usize) {
        let work = &mut self.work[m.frame.level];
        if kind == MODEL {
            work.updates += 1;
        } else {
            work.beliefs += 1;
            self.meet(m);
        }
    }

    /// Notes the models that occur in the belief of a history, whether it was formed for this history or for another purpose.
    fn meet(&mut self, m: &Rc<Model>) {
        for (_, other, _) in m.belief.as_ref().unwrap().mass.iter() {
            if other.frame.level > 0 {
                self.work[other.frame.level].met.insert(other.cid);
            }
        }
    }

    // ------------------------------------------------------------ enumeration

    /// `Exact::q_values`: every action's value with `r` steps to go, by the whole tree.
    fn values(&mut self, m: &Rc<Model>, r: usize) -> Result<Rc<[f64]>, Error> {
        if let Some(q) = self.store.values.get(&(m.cid, r)) {
            return Ok(q.clone());
        }
        let level = m.frame.level;
        self.meet(m);
        self.work[level].histories += 1;
        let mut q = Vec::new();
        for a in 0..self.plans[m.frame.agent].n {
            let mut terms = Vec::new();
            if r > 1 {
                for (_, p, next) in self.open(m, a, HISTORY)?.iter() {
                    let q = self.values(next, r - 1)?;
                    self.read(level, q.len());
                    terms.push(p * max_first(&q));
                }
            }
            self.work[level].openings += 1;
            q.push(self.reward(m, a)? + self.gamma * fsum(terms));
        }
        let q: Rc<[f64]> = q.into();
        self.store.values.insert((m.cid, r), q.clone());
        Ok(q)
    }

    // ------------------------------------------------------------ tables over physical states

    /// For every own action the bounds that the tables give a mass with `r` steps to go: of the best sequence that begins with it, or of repeating it,
    /// and of everything that it can begin.
    fn by_tables(&mut self, level: usize, agent: usize, r: usize, mass: &Mass) -> Result<Vec<(f64, f64)>, Error> {
        let (physics, n, gamma) = (self.physics.clone(), self.plans[agent].n, self.gamma);
        let alone = mass.len() == 1;
        let mut shifted = Vec::new();
        let mut rows: Vec<(f64, Rc<[f64]>, Rc<[f64]>)> = Vec::with_capacity(mass.len());
        for &((s, known), w) in mass {
            let (side, published) = (&mut self.side[agent], &mut self.published[agent]);
            let (low, high) = if self.rules.habits {
                let f = &mut self.base.frontier[agent];
                (f.alpha_lo(&*physics, gamma, r, s, known), f.qbar(&*physics, gamma, r, s, known))
            } else if !self.rules.sequences {
                (side.repeated(r, s, known), side.best(r, s, known))
            } else if known || self.rules.tables == Tables::Joint {
                let lines = published.lines(side, r, s, known);
                (if alone { &lines.best } else { &lines.all }.clone(), side.best(r, s, known))
            } else {
                shifted.push(w);
                let x = published.printed(side, &physics, r, s);
                (if alone { &x.low.best } else { &x.low.all }.clone(), x.high.clone())
            };
            rows.push((w, low, high));
        }
        let back = if shifted.is_empty() { 0.0 } else { self.published[agent].ended(r, gamma) * fsum(shifted) };
        let rest = rows[0].1.len() / n;
        // With several sequences for each first action the best one is found by plain sums; its value is summed exactly.
        let mut sums = vec![0.0; if rest > 1 { n * rest } else { 0 }];
        if rest > 1 {
            for (w, low, _) in &rows {
                sums.iter_mut().zip(low.iter()).for_each(|(x, v)| *x += w * v);
            }
        }
        let line = |a: usize| a * rest + if rest > 1 { argmax(sums[a * rest..(a + 1) * rest].iter().copied()).unwrap() } else { 0 };
        let lows = (0..n).map(line).map(|k| fsum(rows.iter().map(|x| x.0 * x.1[k])) - back);
        // At the last step against level 0's law both tables hold the expected reward.
        let same = r == 1 && !self.rules.habits && mass.iter().all(|x| x.0.1);
        let bounds = if same { lows.map(|x| (x, x)).collect() } else { lows.enumerate().map(|(a, x)| (x, fsum(rows.iter().map(|x| x.0 * x.2[a])) - back)).collect() };
        let looks = rows.iter().map(|x| if self.rules.free { n } else { x.1.len() } + if same { 0 } else { n }).sum::<usize>() as u64;
        self.work[level].lookups += looks;
        self.looks += looks;
        self.read(level, if self.rules.free { 0 } else { sums.len() });
        self.check()?;
        Ok(bounds)
    }

    /// Every (own observation, next state, probability) after `a` from a physical state under the other agent's action `b` or level 0's law.
    fn first_steps(&mut self, agent: usize, state: u32, a: usize, b: usize, mut each: impl FnMut(u32, u32, f64)) {
        if self.rules.habits {
            let physics = self.physics.clone();
            let kernel = self.base.frontier[agent].kernel(&*physics, state, a, b);
            kernel.groups().for_each(|(o, rows)| rows.iter().for_each(|&(s, p)| each(o, s, p)));
        } else if b == LEVEL0 {
            let average = self.side[agent].average(state, a);
            if self.averaged[agent].insert((state, a)) {
                self.averaging += average.own;
            }
            average.rows.iter().for_each(|&(o, s, p)| each(o, s, p));
        } else {
            let event = self.side[agent].event(state, a, b);
            event.next.iter().for_each(|x| x.own.iter().filter(|x| x.1 > 0.0).for_each(|&(o, l)| each(o, x.to, x.p * l)));
        }
    }

    /// The first bounds of a history (Algorithm 2), once for each belief and number of steps.
    fn start(&mut self, m: &Rc<Model>, r: usize) -> Result<Rc<Start>, Error> {
        if let Some(x) = self.store.starts.get(&(m.cid, r)) {
            return Ok(x.clone());
        }
        let (agent, level, belief) = (m.frame.agent, m.frame.level, m.belief.clone().unwrap());
        let n = self.plans[agent].n;
        let start = if !self.rules.modeled_step {
            // Tables from the first step on: j's models are not asked for anything.
            let mut parts: IndexMap<(u32, bool), Vec<f64>> = IndexMap::new();
            for (state, other, mass) in belief.mass.iter() {
                parts.entry((*state, other.frame.level == 0)).or_default().push(*mass);
            }
            let mass: Mass = parts.into_iter().map(|(s, w)| (s, fsum(w))).collect();
            Start { q: self.by_tables(level, agent, r, &mass)?, branches: vec![] }
        } else if r == 1 {
            let mut q = Vec::with_capacity(n);
            for a in 0..n {
                let x = self.reward(m, a)?;
                q.push((x, x));
            }
            Start { q, branches: vec![] }
        } else {
            // `Bank::node_bounds`: j's modeled actions now, the tables afterwards, the best line of the tables for each observation.
            let mut parts: IndexMap<(u32, usize), Vec<f64>> = IndexMap::new();
            for (state, other, mass) in belief.mass.iter() {
                if other.frame.level == 0 {
                    parts.entry((*state, LEVEL0)).or_default().push(*mass);
                    continue;
                }
                for &(b, q) in self.law(other)?.iter() {
                    parts.entry((*state, b)).or_default().push(mass * q);
                }
            }
            let parts: Vec<((u32, usize), f64)> = parts.into_iter().map(|(k, w)| (k, fsum(w))).filter(|x| x.1 != 0.0).collect();
            let (mut q, mut branches) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for a in 0..n {
                let mut after: IndexMap<u32, IndexMap<(u32, bool), Vec<f64>>> = IndexMap::new();
                let mut looks = 0;
                for &((state, b), weight) in &parts {
                    self.first_steps(agent, state, a, b, |o, s, p| {
                        looks += 1;
                        after.entry(o).or_default().entry((s, b == LEVEL0)).or_default().push(weight * p);
                    });
                }
                self.work[level].lookups += looks;
                self.looks += looks;
                let mut each = Vec::with_capacity(after.len());
                for (o, to) in after {
                    let mass: Mass = to.into_iter().map(|(s, w)| (s, fsum(w))).collect();
                    if fsum(mass.iter().map(|x| x.1)) <= 0.0 {
                        continue;
                    }
                    let bounds = self.by_tables(level, agent, r - 1, &mass)?;
                    // The best of n, below and above, and their part in the sum over the observations.
                    self.read(level, 2 * n + 2);
                    each.push((o, pmax(bounds.iter().map(|x| x.0)), pmax(bounds.iter().map(|x| x.1))));
                }
                let reward = self.reward(m, a)?;
                q.push((reward + self.gamma * fsum(each.iter().map(|b| b.1)), reward + self.gamma * fsum(each.iter().map(|b| b.2))));
                branches.push(each);
            }
            Start { q, branches }
        };
        let start = Rc::new(start);
        self.store.starts.insert((m.cid, r), start.clone());
        Ok(start)
    }

    // ------------------------------------------------------------ the search

    /// A new history with belief `m` and `r` steps to go; `within` holds what its parent's bounds already say about its value.
    fn begin(&mut self, t: &mut Tree, m: Rc<Model>, r: usize, within: (f64, f64)) -> Result<usize, Error> {
        let plan = self.plans[m.frame.agent];
        let n = plan.n;
        t.moved = true;
        if self.rules.merge {
            if let Some(&k) = t.places.get(&(m.cid, r)) {
                let h = &mut t.nodes[k];
                (h.lo, h.hi) = tighten(within, (h.lo, h.hi), plan.gap)?;
                h.solved |= self.rules.drop && h.hi - h.lo <= plan.epsilon;
                return Ok(k);
            }
            t.places.insert((m.cid, r), t.nodes.len());
        }
        self.meet(&m);
        let start = self.start(&m, r)?;
        self.work[m.frame.level].histories += 1;
        let mut h = History {
            r,
            lo: within.0,
            hi: within.1,
            q: start.q.clone(),
            dropped: vec![false; n],
            solved: false,
            branches: (0..n).map(|_| vec![]).collect(),
            opened: vec![false; n],
            complete: vec![false; n],
            round: 0,
            model: m.clone(),
        };
        if self.rules.modeled_step && r == 1 {
            // The last step's rewards are exact.
            let best = pmax(h.q.iter().map(|x| x.0));
            (h.lo, h.hi) = tighten(within, (best, best), plan.gap)?;
            h.solved = true;
            h.complete = vec![true; n];
        } else {
            if self.rules.all_outlooks {
                for a in 0..n {
                    self.outlook(&m, a)?;
                }
            }
            self.drop(&plan, &mut h)?;
            let kept: Vec<usize> = (0..n).filter(|&a| !h.dropped[a]).collect();
            if self.rules.two_steps && r == 2 && kept.iter().any(|&a| h.q[a].0 != h.q[a].1) {
                for &a in &kept {
                    let x = self.two_steps(&m, a)?;
                    h.q[a] = (x, x);
                    h.opened[a] = true;
                    self.work[m.frame.level].openings += 1;
                }
                let best = pmax(kept.iter().map(|&a| h.q[a].0));
                (h.lo, h.hi) = tighten(within, (best, best), plan.gap)?;
                h.solved = true;
            } else {
                self.close(&plan, &mut h)?;
            }
        }
        t.nodes.push(h);
        Ok(t.nodes.len() - 1)
    }

    /// The exact value of `a` with two steps to go: every belief after it is formed and its best reward taken.
    fn two_steps(&mut self, m: &Rc<Model>, a: usize) -> Result<f64, Error> {
        let mut terms = Vec::new();
        for &(o, p) in self.outlook(m, a)?.iter() {
            let next = self.successor(m, a, o, HISTORY)?;
            self.meet(&next);
            let mut rewards = Vec::new();
            for b in 0..self.plans[m.frame.agent].n {
                rewards.push(self.reward(&next, b)?);
            }
            self.read(m.frame.level, rewards.len());
            terms.push(p * pmax(rewards));
        }
        Ok(self.reward(m, a)? + self.gamma * fsum(terms))
    }

    /// Drops the actions that can no longer be best (Algorithm 2, lines 7 to 9; Algorithm 3, lines 13 to 15), by the test of our planner.
    fn drop(&self, plan: &Plan, h: &mut History) -> Result<(), Error> {
        if self.rules.drop {
            self.read(h.model.frame.level, 2 * h.q.len());
            let (_, plausible) = plausible_sets(&h.q, TIE_TOLERANCE, plan.rounding)?;
            for (dropped, plausible) in h.dropped.iter_mut().zip(plausible) {
                *dropped |= !plausible;
            }
        }
        Ok(())
    }

    /// The history's two values from its actions'; it is solved once they are equal, up to the planner's epsilon.
    fn close(&self, plan: &Plan, h: &mut History) -> Result<(), Error> {
        self.read(h.model.frame.level, 2 * h.q.len());
        let values = (pmax(h.q.iter().map(|x| x.0)), pmax(h.q.iter().map(|x| x.1)));
        (h.lo, h.hi) = tighten((h.lo, h.hi), values, plan.gap)?;
        h.solved = if self.rules.drop { h.solved || h.hi - h.lo <= plan.epsilon } else { h.complete.iter().all(|&x| x) };
        Ok(())
    }

    /// The action of a round: the largest upper value; of equal ones the widest. A root takes only actions that may be best and are open.
    fn choose(&self, h: &History, root: bool) -> Result<usize, Error> {
        let plan = &self.plans[h.model.frame.agent];
        self.read(h.model.frame.level, 2 * plan.n * if root && self.rules.drop { 2 } else { 1 });
        let width = |a: usize| h.q[a].1 - h.q[a].0;
        let mut kept: Vec<usize> = (0..plan.n).filter(|&a| if self.rules.drop { !h.dropped[a] } else { !h.complete[a] }).collect();
        if root && self.rules.drop {
            let (_, plausible) = plausible_sets(&h.q, TIE_TOLERANCE, plan.rounding)?;
            let open: Vec<usize> = (0..plan.n).filter(|&a| plausible[a] && width(a) > plan.epsilon).collect();
            if !open.is_empty() {
                kept = open;
            }
        }
        let best = pmax(kept.iter().map(|&a| h.q[a].1));
        kept.retain(|&a| h.q[a].1 == best);
        Ok(kept[argmax(kept.iter().map(|&a| width(a))).unwrap()])
    }

    /// One round below a history that is not solved (Algorithm 3).
    fn visit(&mut self, t: &mut Tree, k: usize) -> Result<(), Error> {
        if std::mem::replace(&mut t.nodes[k].round, t.stamp) == t.stamp {
            // This round has been here on another way.
            return Ok(());
        }
        if self.rules.merge && k != t.root {
            self.renew(t, k)?;
            if t.nodes[k].solved {
                return Ok(());
            }
        }
        let a = self.choose(&t.nodes[k], k == t.root)?;
        let (m, r) = (t.nodes[k].model.clone(), t.nodes[k].r);
        let level = m.frame.level;
        if !t.nodes[k].opened[a] {
            t.moved = true;
            self.work[level].openings += 1;
            if self.rules.late_beliefs {
                let start = self.start(&m, r)?;
                let branches = self.outlook(&m, a)?.iter().map(|&(observation, p)| {
                    let (lo, hi) = start.branch(a, observation);
                    Branch { observation, p, lo, hi, child: None }
                }).collect();
                t.nodes[k].branches[a] = branches;
            }
        }
        if r == 1 {
            let x = self.reward(&m, a)?;
            t.nodes[k].q[a] = tighten(t.nodes[k].q[a], (x, x), self.plans[m.frame.agent].gap)?;
            t.nodes[k].complete[a] = true;
        } else if !self.rules.late_beliefs && !t.nodes[k].opened[a] {
            // Algorithm 4: a child with its nested belief for every observation.
            let start = self.start(&m, r)?;
            for (o, p, next) in self.open(&m, a, HISTORY)?.iter() {
                let (lo, hi) = if self.rules.modeled_step { start.branch(a, *o) } else { (f64::NEG_INFINITY, f64::INFINITY) };
                let child = self.begin(t, next.clone(), r - 1, (lo / p, hi / p))?;
                t.nodes[k].branches[a].push(Branch { observation: *o, p: *p, lo, hi, child: Some(child) });
            }
        } else if !self.rules.one_branch {
            // Of every child: is it solved?
            self.read(level, t.nodes[k].branches[a].len());
            for b in 0..t.nodes[k].branches[a].len() {
                let child = t.nodes[k].branches[a][b].child.expect("a child for every observation");
                if !t.nodes[child].solved {
                    self.visit(t, child)?;
                }
            }
        } else {
            self.read(level, 2 * t.nodes[k].branches[a].len());
            let mut widest: Option<(usize, f64)> = None;
            for (b, branch) in t.nodes[k].branches[a].iter().enumerate() {
                let gap = match branch.child {
                    None => branch.hi - branch.lo,
                    Some(c) if t.nodes[c].solved => continue,
                    Some(c) => branch.p * (t.nodes[c].hi - t.nodes[c].lo),
                };
                if gap > 0.0 && widest.is_none_or(|w| gap > w.1) {
                    widest = Some((b, gap));
                }
            }
            if let Some((b, _)) = widest {
                let Branch { observation, p, lo, hi, child } = t.nodes[k].branches[a][b];
                if let Some(child) = child {
                    self.visit(t, child)?;
                } else {
                    let next = self.successor(&m, a, observation, HISTORY)?;
                    t.nodes[k].branches[a][b].child = Some(self.begin(t, next, r - 1, (lo / p, hi / p))?);
                }
            }
        }
        t.nodes[k].opened[a] = true;
        self.back_up(t, k, a)
    }

    /// The two values of `a` from its children (Algorithm 5), then the history's.
    fn back_up(&mut self, t: &mut Tree, k: usize, a: usize) -> Result<(), Error> {
        self.gather(t, k, a)?;
        let plan = self.plans[t.nodes[k].model.frame.agent];
        self.drop(&plan, &mut t.nodes[k])?;
        self.close(&plan, &mut t.nodes[k])
    }

    fn gather(&mut self, t: &mut Tree, k: usize, a: usize) -> Result<(), Error> {
        let (m, r) = (t.nodes[k].model.clone(), t.nodes[k].r);
        if r == 1 {
            return Ok(());
        }
        let reward = self.reward(&m, a)?;
        let ends = |b: &Branch| b.child.map_or((b.lo, b.hi), |c| (b.p * t.nodes[c].lo, b.p * t.nodes[c].hi));
        let branches = &t.nodes[k].branches[a];
        self.read(m.frame.level, 2 * branches.len());
        let values = (reward + self.gamma * fsum(branches.iter().map(|b| ends(b).0)), reward + self.gamma * fsum(branches.iter().map(|b| ends(b).1)));
        let complete = branches.iter().all(|b| b.child.is_some_and(|c| t.nodes[c].solved));
        let q = tighten(t.nodes[k].q[a], values, self.plans[m.frame.agent].gap)?;
        t.moved |= (q, complete) != (t.nodes[k].q[a], t.nodes[k].complete[a]);
        (t.nodes[k].q[a], t.nodes[k].complete[a]) = (q, complete);
        Ok(())
    }

    /// Brings a history up to date with its children, which other ways may have led to. This takes no products.
    fn renew(&mut self, t: &mut Tree, k: usize) -> Result<(), Error> {
        let plan = self.plans[t.nodes[k].model.frame.agent];
        for a in 0..plan.n {
            if t.nodes[k].opened[a] && !t.nodes[k].dropped[a] && !t.nodes[k].branches[a].is_empty() {
                self.gather(t, k, a)?;
            }
        }
        self.drop(&plan, &mut t.nodes[k])?;
        self.close(&plan, &mut t.nodes[k])
    }

    /// The search of `m` with its first bounds.
    fn plant(&mut self, m: &Rc<Model>, whole_set: bool) -> Result<Tree, Error> {
        let m = self.whole(m)?;
        let mut t = if self.rules.merge { std::mem::take(&mut self.graphs[m.frame.level]) } else { Tree::default() };
        (t.whole_set, t.rounds) = (whole_set, 0);
        t.root = self.begin(&mut t, m, self.horizon, (f64::NEG_INFINITY, f64::INFINITY))?;
        Ok(t)
    }

    /// Whether the search may end. As published: the root's two values are equal; for the whole set also every action that may be best is closed (the
    /// rule of our planner, `Bank::resolved`). `early`: what is asked is known, whatever the width of the best action's own value.
    fn ended(&self, t: &Tree) -> Result<bool, Error> {
        let root = &t.nodes[t.root];
        let plan = &self.plans[root.model.frame.agent];
        if !self.rules.drop || !(t.whole_set || self.rules.early) || (self.rules.habits && t.rounds == 0 && !root.solved) {
            return Ok(root.solved);
        }
        let read = |times: usize| self.read(root.model.frame.level, times * 2 * plan.n);
        read(1);
        if root.solved && (!t.whole_set || (0..plan.n).all(|a| root.dropped[a] || root.q[a].1 - root.q[a].0 <= plan.epsilon)) {
            return Ok(true);
        }
        let (certain, plausible) = plausible_sets(&root.q, TIE_TOLERANCE, plan.rounding)?;
        if certain == plausible {
            return Ok(true);
        }
        if !self.rules.early {
            return Ok(false);
        }
        if t.whole_set {
            // One action is left: it is the set. Actions that may tie have to be closed.
            return Ok(plausible.iter().filter(|&&p| p).count() == 1);
        }
        // The leader against all others, its own upper value left out.
        read(1);
        let leader = leader(&root.q);
        let mut q = root.q.clone();
        q[leader].1 = q[leader].0;
        Ok(plausible_sets(&q, TIE_TOLERANCE, plan.rounding)?.0[leader])
    }

    /// One round from the root. A round that changes nothing would be repeated for ever.
    fn round(&mut self, t: &mut Tree) -> Result<(), Error> {
        t.moved = false;
        t.stamp += 1;
        self.visit(t, t.root)?;
        t.rounds += 1;
        if self.rules.merge {
            self.renew(t, t.root)?;
        }
        if !t.moved {
            return Err(Error::Other(format!("round {} changed nothing", t.rounds)));
        }
        Ok(())
    }

    /// The search of a model of j, up to the bounds of its actions that tell the best ones.
    fn search(&mut self, m: &Rc<Model>) -> Result<Vec<(f64, f64)>, Error> {
        let mut t = self.plant(m, true)?;
        while !self.ended(&t)? {
            self.round(&mut t)?;
        }
        self.finish(&t)?;
        let q = t.nodes[t.root].q.clone();
        if self.rules.merge {
            self.graphs[m.frame.level] = t;
        }
        Ok(q)
    }

    /// After a search our planner values the actions of its root once more (`Bank::score_tree`): those that it has followed and, where the value is known,
    /// those that the bounds have closed. It reads the observation probabilities of each, and with two steps to go also the beliefs after it; what the
    /// search has not made is made here.
    fn score(&mut self, t: &Tree) -> Result<(), Error> {
        let root = &t.nodes[t.root];
        if !self.rules.habits || self.rules.all_outlooks || root.r == 1 || !root.solved {
            return Ok(());
        }
        let (m, start) = (root.model.clone(), self.start(&root.model, root.r)?);
        for a in 0..root.q.len() {
            if root.opened[a] || root.q[a].1 - root.q[a].0 > self.plans[m.frame.agent].epsilon {
                continue;
            }
            if root.r > 2 {
                self.outlook(&m, a)?;
            } else if start.q[a].0 != start.q[a].1 {
                self.two_steps(&m, a)?;
            }
        }
        Ok(())
    }

    /// Books a finished search.
    fn finish(&mut self, t: &Tree) -> Result<(), Error> {
        self.score(t)?;
        let root = &t.nodes[t.root];
        let work = &mut self.work[root.model.frame.level];
        work.rounds += t.rounds;
        work.longest = work.longest.max(t.rounds);
        work.at_start += (t.rounds == 0) as u64;
        if t.rounds == 0 && !root.opened.contains(&true) {
            work.by_tables += 1;
        } else {
            work.searched += 1;
        }
        Ok(())
    }

    // ------------------------------------------------------------ i's decision

    /// i's model after its history, with every belief as the exact filter gives it.
    fn replay(&mut self, start: &Rc<Model>, history: &[(usize, u32)]) -> Result<Rc<Model>, Error> {
        let merge = std::mem::replace(&mut self.rules.merge, false);
        let end = history.iter().try_fold(start.clone(), |m, &(a, o)| self.successor(&m, a, o, HISTORY));
        self.rules.merge = merge;
        end
    }

    /// The products that made tables over physical states since the count began, every entry once. They depend on the physics alone.
    fn table_making(&self) -> u64 {
        self.tables() - self.tables_before
    }

    fn tables(&self) -> u64 {
        if !self.rules.habits {
            let sequences = if self.rules.free { 0 } else { self.published.iter().map(|x| x.made).sum::<u64>() };
            return self.averaging + self.side.iter().map(|x| x.table_products()).sum::<u64>() + sequences;
        }
        let mut products = 0;
        for (agent, f) in self.base.frontier.iter().enumerate() {
            let n = self.plans[agent].n;
            let each = |state: u32, known: bool, size: &dyn Fn(&super::Kernel) -> usize| -> u64 {
                let laws = f.laws(&*self.physics, known);
                (0..n).flat_map(|a| laws.iter().map(move |&b| (state, a, b))).map(|k| size(&f.kernels[&k]) as u64).sum()
            };
            products += f.qbar.keys().map(|&(_, s, known)| each(s, known, &|k| n * k.rows.len())).sum::<u64>();
            products += f.alpha.keys().map(|&(_, s, known)| each(s, known, &|k| k.alive.len())).sum::<u64>();
        }
        products
    }

    /// Begins a new count: of a cold decision, of a later one, or of what comes on top.
    fn restart(&mut self, forget: Forget) -> Vec<Work> {
        (self.spent, self.looks, self.reading) = (0, 0, 0);
        if forget != Forget::Nothing {
            self.store = Store::default();
            self.graphs.iter_mut().for_each(|x| *x = Tree::default());
        }
        if forget == Forget::Everything {
            self.side = [0, 1].map(|agent| Side::new(&self.physics, agent, self.gamma, self.horizon));
            self.published = Self::published(&self.physics, self.rules);
            self.averaged = Default::default();
            self.averaging = 0;
            for f in self.base.frontier.iter_mut() {
                f.kernels.clear();
                f.qbar.clear();
                f.alpha.clear();
            }
            // As the timed program's cold decision (`Bank::forget`).
            self.physics.forget_laws();
            belief::forget_digests();
        }
        self.tables_before = self.tables();
        let levels = self.work.len();
        std::mem::replace(&mut self.work, vec![Work::default(); levels])
    }

    /// i's decision at `m`; `trace` gets a line for the first bounds and one after every round. `Err(Budget)` is a run that reached the limit.
    fn decide(&mut self, m: &Rc<Model>, mut trace: Option<&mut Vec<J>>) -> (Result<(), Error>, Vec<(f64, f64)>, u64) {
        if self.rules.enumerate {
            return match self.values(m, self.horizon) {
                Ok(q) => (Ok(()), q.iter().map(|&x| (x, x)).collect(), 0),
                Err(e) => (Err(e), vec![], 0),
            };
        }
        let mut t = match self.plant(m, self.rules.whole_set) {
            Ok(t) => t,
            Err(e) => return (Err(e), vec![], 0),
        };
        let end = loop {
            if let Some(lines) = trace.as_deref_mut() {
                lines.push(self.line(&t));
            }
            match self.ended(&t) {
                Ok(true) => break Ok(()),
                Ok(false) => {}
                Err(e) => break Err(e),
            }
            if let Err(e) = self.round(&mut t) {
                break Err(e);
            }
        };
        let end = end.and_then(|_| self.finish(&t));
        (end, t.nodes[t.root].q.clone(), t.rounds)
    }

    /// One line of the trace: the leader, what choosing it can cost at most, and the counters.
    fn line(&self, t: &Tree) -> J {
        let root = &t.nodes[t.root];
        let leader = leader(&root.q);
        let rival = root.q.iter().enumerate().filter(|x| x.0 != leader).map(|x| x.1.1).fold(f64::NEG_INFINITY, max);
        let levels = &self.work[1..];
        json!({"round": t.rounds, "leader": self.physics.action_name(0, leader), "regret": max(0.0, rival - root.q[leader].0), "value": [root.lo, root.hi],
               "kept": root.dropped.iter().filter(|&&d| !d).count(), "rows": self.spent,
               "lookups": self.looks,
               "models_met": levels.iter().map(|w| w.met.len()).collect::<Vec<_>>(), "models_by_tables": levels.iter().map(|w| w.by_tables).collect::<Vec<_>>(),
               "models_searched": levels.iter().map(|w| w.searched).collect::<Vec<_>>(), "beliefs": levels.iter().map(|w| w.beliefs).collect::<Vec<_>>(),
               "histories": levels.iter().map(|w| w.histories).collect::<Vec<_>>(), "openings": levels.iter().map(|w| w.openings).collect::<Vec<_>>()})
    }
}

/// The action that a decision takes: the largest lower value; of equal ones the one that may be worth most.
fn leader(q: &[(f64, f64)]) -> usize {
    let best = pmax(q.iter().map(|x| x.0));
    argmax(q.iter().map(|x| if x.0 == best { x.1 } else { f64::NEG_INFINITY })).unwrap()
}

fn joint(me: usize, own: usize, other: usize) -> [usize; 2] {
    if me == 0 { [own, other] } else { [other, own] }
}

/// The memory that the program holds now.
fn resident_kib() -> u64 {
    let pages = std::fs::read_to_string("/proc/self/statm").ok().and_then(|x| x.split(' ').nth(1).and_then(|x| x.parse::<u64>().ok()));
    pages.unwrap_or(0) * unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64 / 1024
}

/// The work of every level from i's own down to level 1, and its sums: products of nested beliefs, look-ups, bookkeeping.
fn work_json(work: &[Work]) -> ([u64; 3], J) {
    let sums = [work.iter().flat_map(|w| w.rows).sum(), work.iter().map(|w| w.lookups).sum(), work.iter().map(|w| w.bookkeeping.get()).sum()];
    (sums, J::Array((1..work.len()).rev().map(|level| work[level].json(level)).collect()))
}
