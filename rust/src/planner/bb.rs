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
//! - `s1` to `s5`, `planner`: the ladder, each step on top of the one before (`Rules::named`). The last is our planner with exact beliefs.
//! - `exact`: the exact solver of `exact.rs` with its products counted.

use std::rc::Rc;

use indexmap::IndexMap;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::{json, Map, Value as J};

use super::{plausible_sets, pmax, tighten, Bank, Config, Plan, LEVEL0};
use crate::belief::{self, Error, FilterState, Groups, Model};
use crate::exact::{max_first, REFERENCE_BRANCHES, TIE_TOLERANCE};
use crate::num::{argmax, fsum, max, min, pow};
use crate::physics::Physics;
use crate::run::{greedy_policy, GAMMA};

mod command;
#[cfg(test)]
mod tests;

pub use command::main;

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
    /// The first step of a new history's bounds uses j's modeled actions, else the tables cover it like every later step.
    modeled_step: bool,
    /// A round follows the one observation with the largest weighted gap, else all of them.
    one_branch: bool,
    /// The nested belief of a child is formed when the search enters it, else for all children as soon as their action is opened.
    late_beliefs: bool,
    /// The last two steps are solved at once.
    two_steps: bool,
    /// i's search ends when all of its best actions are known, else when its two values are equal, which proves one of them.
    whole_set: bool,
    /// A search ends as soon as what is asked is known, however wide the value still is: one best action of i, the set of best actions of a model.
    early: bool,
    /// Actions are dropped by their bounds, else the bounds decide the order only and everything is opened.
    drop: bool,
    /// Two habits of our planner that change no bound: a new history gets the observation probabilities of all its actions, not of those only
    /// that the search follows, and a search makes a first round even where the first bounds already tell the set of best actions.
    habits: bool,
}

impl Rules {
    pub fn named(method: &str) -> Option<Rules> {
        let bb = Rules {
            enumerate: false,
            exact_models: false,
            tables: Tables::Joint,
            sequences: true,
            modeled_step: false,
            one_branch: false,
            late_beliefs: false,
            two_steps: false,
            whole_set: false,
            early: false,
            drop: true,
            habits: false,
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
            "bb-tree" => Rules { drop: false, ..bb },
            "bb-early" => Rules { sequences: false, early: true, ..bb },
            "bb-early-sequences" => Rules { early: true, ..bb },
            "s1" => s1,
            "s1r" => s1r,
            "s2" => s2,
            "s3" => s3,
            "s4" => s4,
            "s5" => s5,
            "planner" => Rules { habits: true, ..s5 },
            "hsvi" => hsvi,
            "hsvi-sequences" => Rules { sequences: true, ..hsvi },
            "hsvi-early" => Rules { early: true, ..hsvi },
            "exact" => Rules { enumerate: true, exact_models: true, ..bb },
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
    /// Products of a history's mass over physical states with the tables. They do not grow with the nested belief and are kept apart.
    table_products: u64,
    /// Different models of this level in the beliefs formed one level up.
    met: FxHashSet<u32>,
    /// Models whose actions were needed: settled by the bounds of their root alone, and the others.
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
               "rows": self.rows.iter().sum::<u64>(), "rows_by_kind": rows, "table_products": self.table_products})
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
}

struct Tree {
    nodes: Vec<History>,
    whole_set: bool,
    rounds: u64,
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

/// A mass over physical states; the flag marks the part whose other agent is at level 0, so that its law is known.
type Mass = Vec<((u32, bool), f64)>;

// ---------------------------------------------------------------- the engine

/// What one decision has computed, by content of the beliefs. Nothing here outlives a decision.
#[derive(Default)]
struct Store {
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
    /// The most products of nested beliefs that a decision may take.
    limit: u64,
    spent: u64,
    work: Vec<Work>,
    store: Store,
    /// Our planner's bank, for its tables over physical states and its tolerances only.
    base: Bank,
    plans: [Plan; 2],
    uniform: [Law; 2],
    orders: [FxHashMap<u32, usize>; 2],
    sequences: [FxHashMap<(usize, u32, bool), Rc<[f64]>>; 2],
    printed: [FxHashMap<(usize, u32), Rc<(Vec<f64>, Vec<f64>)>>; 2],
    /// Products that filled `printed`.
    built: u64,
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
        Engine {
            horizon,
            gamma: GAMMA,
            rules,
            limit,
            spent: 0,
            work: vec![Work::default(); level + 1],
            store: Store::default(),
            plans: [base.plan(0), base.plan(1)],
            base,
            uniform: [uniform(0), uniform(1)],
            orders: [order(0), order(1)],
            sequences: Default::default(),
            printed: Default::default(),
            built: 0,
            physics,
        }
    }

    fn count(&mut self, level: usize, kind: usize, rows: u64) -> Result<(), Error> {
        self.work[level].rows[kind] += rows;
        self.spent += rows;
        if self.spent > self.limit {
            return Err(Error::Budget(format!("more than {} products", self.limit)));
        }
        Ok(())
    }

    // ------------------------------------------------------------ nested beliefs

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
            self.work[level].searched += 1;
            greedy_policy(&q.iter().copied().enumerate().collect::<Vec<_>>(), TIE_TOLERANCE).into()
        } else {
            let tree = self.search(m, true)?;
            let (_, plausible) = plausible_sets(&tree.nodes[0].q, TIE_TOLERANCE, self.plans[agent].rounding)?;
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
            return Err(Error::Unsupported(format!("{} holds an observation impossible", m.frame.repr())));
        }
        let next = belief::model(&m.frame, Some(belief::from_groups(groups)?));
        self.store.successors.insert((m.cid, a, o), next.clone());
        self.formed(&next, kind);
        Ok(next)
    }

    /// Every (observation, probability, model) after `a` at `m`, all of them in one pass over the atoms (Algorithm 4).
    fn open(&mut self, m: &Rc<Model>, a: usize) -> Result<Rc<[(u32, f64, Rc<Model>)]>, Error> {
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
        self.count(m.frame.level, HISTORY, rows)?;
        parts.sort_unstable_by_key(|o, _| self.orders[me][o]);
        let mut out = Vec::with_capacity(parts.len());
        for (o, (terms, groups)) in parts {
            let next = belief::model(&m.frame, Some(belief::from_groups(groups)?));
            let next = if as_exact { next } else { self.store.successors.entry((m.cid, a, o)).or_insert(next).clone() };
            self.formed(&next, HISTORY);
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
            return;
        }
        work.beliefs += 1;
        self.meet(m);
    }

    /// Notes the models that occur in the belief of a history.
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
        if r == self.horizon {
            self.meet(m);
        }
        self.work[level].histories += 1;
        let mut q = Vec::new();
        for a in 0..self.plans[m.frame.agent].n {
            let mut terms = Vec::new();
            if r > 1 {
                for (_, p, next) in self.open(m, a)?.iter() {
                    terms.push(p * max_first(&self.values(next, r - 1)?));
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

    /// Lower values of all sequences of `r` own actions from `state` against the worst action of j at every step. The first action has the highest
    /// place: entry `a * n^(r - 1) + rest` starts with `a`.
    fn sequences(&mut self, agent: usize, r: usize, state: u32, known: bool) -> Rc<[f64]> {
        if r == 0 {
            return Rc::new([0.0]);
        }
        if let Some(v) = self.sequences[agent].get(&(r, state, known)) {
            return v.clone();
        }
        let physics = self.physics.clone();
        let n = self.plans[agent].n;
        let rest = n.pow(r as u32 - 1);
        let mut out = vec![f64::INFINITY; n * rest];
        for (a, row) in out.chunks_exact_mut(rest).enumerate() {
            for b in self.base.frontier[agent].laws(&*physics, known) {
                let kernel = self.base.frontier[agent].kernel(&*physics, state, a, b);
                let nexts: Vec<(f64, Rc<[f64]>)> = kernel.alive.iter().map(|&(s, p)| (p, self.sequences(agent, r - 1, s, known))).collect();
                for (k, slot) in row.iter_mut().enumerate() {
                    let later = if let [(p, v)] = &nexts[..] { p * v[k] } else { fsum(nexts.iter().map(|(p, v)| p * v[k])) };
                    *slot = min(*slot, kernel.reward + self.gamma * later);
                }
            }
        }
        let v: Rc<[f64]> = out.into();
        self.sequences[agent].insert((r, state, known), v.clone());
        v
    }

    /// The smallest reward of `agent` or 0, whichever is less: what `Tables::Shifted` takes off every step.
    fn shift(&self, agent: usize) -> f64 {
        if self.rules.tables == Tables::Shifted { min(0.0, self.physics.reward_bounds(agent).0) } else { 0.0 }
    }

    /// The tables as printed (section 5.1; Eq. 17), on shifted rewards: lower values of all sequences and upper values of all actions.
    fn printed(&mut self, agent: usize, r: usize, state: u32) -> Rc<(Vec<f64>, Vec<f64>)> {
        if r == 0 {
            return Rc::new((vec![0.0], vec![0.0; self.plans[agent].n]));
        }
        if let Some(v) = self.printed[agent].get(&(r, state)) {
            return v.clone();
        }
        let physics = self.physics.clone();
        let (n, others, shift) = (self.plans[agent].n, physics.n_actions(1 - agent), self.shift(agent));
        let ended = -shift * self.discounts(r - 1);
        let (mut lows, mut highs) = (Vec::new(), Vec::new());
        for a in 0..n {
            let (mut worst, mut best) = (f64::INFINITY, f64::NEG_INFINITY);
            let mut moves: IndexMap<u32, Vec<f64>> = IndexMap::new();
            let mut seen: IndexMap<u32, IndexMap<u32, f64>> = IndexMap::new();
            for b in 0..others {
                let joint = joint(agent, a, b);
                let law = physics.transition(state, joint);
                let reward = fsum(law.iter().map(|t| t.p * t.r[agent]));
                (worst, best) = (min(worst, reward), max(best, reward));
                for t in law.iter() {
                    moves.entry(t.to).or_insert_with(|| vec![0.0; others])[b] += t.p;
                }
            }
            // The largest likelihood is taken over all actions of j, whether they lead to this state or not.
            for &to in moves.keys().filter(|&&s| !physics.terminal(s)) {
                for b in 0..others {
                    for &(o, likelihood) in physics.observe(to, joint(agent, a, b), agent).iter() {
                        let most = seen.entry(o).or_default().entry(to).or_insert(0.0);
                        *most = max(*most, likelihood);
                    }
                }
            }
            let least = |s: u32| moves[&s].iter().copied().fold(f64::INFINITY, min);
            let most = |s: u32| moves[&s].iter().copied().fold(0.0, max);
            let over: Vec<u32> = moves.keys().copied().filter(|&s| physics.terminal(s)).collect();
            let alive: Vec<(u32, Rc<(Vec<f64>, Vec<f64>)>)> = moves.keys().copied().filter(|&s| !physics.terminal(s)).map(|s| (s, self.printed(agent, r - 1, s))).collect();
            self.built += (moves.len() * n.pow(r as u32 - 1) + n * seen.values().map(|to| to.len()).sum::<usize>()) as u64;
            for k in 0..n.pow(r as u32 - 1) {
                let later = fsum(alive.iter().map(|(s, v)| least(*s) * v.0[k]).chain(over.iter().map(|&s| least(s) * ended)));
                lows.push(worst - shift + self.gamma * later);
            }
            let next = |s: u32| &alive.iter().find(|x| x.0 == s).unwrap().1.1;
            let later = seen.values().map(|to| pmax((0..n).map(|k| fsum(to.iter().map(|(&s, l)| l * most(s) * next(s)[k])))));
            highs.push(best - shift + self.gamma * fsum(later.chain(over.iter().map(|&s| most(s) * ended))));
        }
        let v = Rc::new((lows, highs));
        self.printed[agent].insert((r, state), v.clone());
        v
    }

    /// 1 + gamma + ... over `r` steps.
    fn discounts(&self, r: usize) -> f64 {
        fsum((0..r).map(|k| pow(self.gamma, k as f64)))
    }

    /// For every own action the best lower value that the table gives a mass with `r` steps to go: the best sequence that begins with it, or itself
    /// repeated.
    fn lower(&mut self, agent: usize, r: usize, mass: &Mass) -> Vec<f64> {
        let (physics, n, gamma) = (self.physics.clone(), self.plans[agent].n, self.gamma);
        if !self.rules.sequences {
            let rows: Vec<(f64, Rc<[f64]>)> = mass.iter().map(|&((s, known), w)| (w, self.base.frontier[agent].alpha_lo(&*physics, gamma, r, s, known))).collect();
            return (0..n).map(|a| fsum(rows.iter().map(|(w, v)| w * v[a]))).collect();
        }
        let back = self.shift(agent) * self.discounts(r);
        let mut rows: Vec<(f64, f64, Rc<[f64]>)> = Vec::with_capacity(mass.len());
        for &((s, known), w) in mass {
            if known || self.rules.tables == Tables::Joint {
                rows.push((w, 0.0, self.sequences(agent, r, s, known)));
            } else {
                rows.push((w, back, self.printed(agent, r, s).0.as_slice().into()));
            }
        }
        let rest = n.pow(r as u32 - 1);
        let mut total = vec![0.0; n * rest];
        for (w, back, v) in &rows {
            for (slot, x) in total.iter_mut().zip(v.iter()) {
                *slot += w * (x + back);
            }
        }
        // Chosen by plain sums; its value is summed exactly.
        let best = total.chunks_exact(rest).enumerate().map(|(a, row)| a * rest + argmax(row.iter().copied()).unwrap());
        best.map(|k| fsum(rows.iter().map(|(w, back, v)| w * (v[k] + back)))).collect()
    }

    /// For every own action the upper value that the table gives a mass with `r` steps to go.
    fn upper(&mut self, agent: usize, r: usize, mass: &Mass) -> Vec<f64> {
        let (physics, n, gamma) = (self.physics.clone(), self.plans[agent].n, self.gamma);
        let back = self.shift(agent) * self.discounts(r);
        let mut rows: Vec<(f64, f64, Rc<[f64]>)> = Vec::with_capacity(mass.len());
        for &((s, known), w) in mass {
            if known || self.rules.tables == Tables::Joint {
                rows.push((w, 0.0, self.base.frontier[agent].qbar(&*physics, gamma, r, s, known)));
            } else {
                rows.push((w, back, self.printed(agent, r, s).1.as_slice().into()));
            }
        }
        (0..n).map(|a| fsum(rows.iter().map(|(w, back, v)| w * (v[a] + back)))).collect()
    }

    /// Products of one evaluation of both tables at `states` states.
    fn table_products(&self, agent: usize, r: usize, states: usize) -> u64 {
        let n = self.plans[agent].n;
        (states * (n + if self.rules.sequences { n.pow(r as u32) } else { n })) as u64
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
            self.work[level].table_products += self.table_products(agent, r, mass.len());
            Start { q: self.lower(agent, r, &mass).into_iter().zip(self.upper(agent, r, &mass)).collect(), branches: vec![] }
        } else if r == 1 {
            let mut q = Vec::with_capacity(n);
            for a in 0..n {
                let x = self.reward(m, a)?;
                q.push((x, x));
            }
            Start { q, branches: vec![] }
        } else {
            // `Bank::node_bounds`: j's modeled actions now, the tables afterwards, the best line of the tables for each observation.
            let physics = self.physics.clone();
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
                for &((state, b), weight) in &parts {
                    let kernel = self.base.frontier[agent].kernel(&*physics, state, a, b);
                    for (o, rows) in kernel.groups() {
                        let to = after.entry(o).or_default();
                        for &(s, p) in rows {
                            self.work[level].table_products += 1;
                            to.entry((s, b == LEVEL0)).or_default().push(weight * p);
                        }
                    }
                }
                let mut each = Vec::with_capacity(after.len());
                for (o, to) in after {
                    let mass: Mass = to.into_iter().map(|(s, w)| (s, fsum(w))).collect();
                    if fsum(mass.iter().map(|x| x.1)) <= 0.0 {
                        continue;
                    }
                    self.work[level].table_products += self.table_products(agent, r - 1, mass.len());
                    each.push((o, pmax(self.lower(agent, r - 1, &mass)), pmax(self.upper(agent, r - 1, &mass))));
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
            model: m.clone(),
        };
        if self.rules.modeled_step && r == 1 {
            // The last step's rewards are exact.
            let best = pmax(h.q.iter().map(|x| x.0));
            (h.lo, h.hi) = tighten(within, (best, best), plan.gap)?;
            h.solved = true;
            h.complete = vec![true; n];
        } else {
            if self.rules.habits {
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
            let mut rewards = Vec::new();
            for b in 0..self.plans[m.frame.agent].n {
                rewards.push(self.reward(&next, b)?);
            }
            terms.push(p * pmax(rewards));
        }
        Ok(self.reward(m, a)? + self.gamma * fsum(terms))
    }

    /// Drops the actions that can no longer be best (Algorithm 2, lines 7 to 9; Algorithm 3, lines 13 to 15), by the test of our planner.
    fn drop(&self, plan: &Plan, h: &mut History) -> Result<(), Error> {
        if self.rules.drop {
            let (_, plausible) = plausible_sets(&h.q, TIE_TOLERANCE, plan.rounding)?;
            for (dropped, plausible) in h.dropped.iter_mut().zip(plausible) {
                *dropped |= !plausible;
            }
        }
        Ok(())
    }

    /// The history's two values from its actions'; it is solved once they are equal, up to the planner's epsilon.
    fn close(&self, plan: &Plan, h: &mut History) -> Result<(), Error> {
        let values = (pmax(h.q.iter().map(|x| x.0)), pmax(h.q.iter().map(|x| x.1)));
        (h.lo, h.hi) = tighten((h.lo, h.hi), values, plan.gap)?;
        h.solved = if self.rules.drop { h.solved || h.hi - h.lo <= plan.epsilon } else { h.complete.iter().all(|&x| x) };
        Ok(())
    }

    /// The action of a round: the largest upper value; of equal ones the widest. A root takes only actions that may be best and are open.
    fn choose(&self, h: &History, root: bool) -> Result<usize, Error> {
        let plan = &self.plans[h.model.frame.agent];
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
        let a = self.choose(&t.nodes[k], k == 0)?;
        let (m, r) = (t.nodes[k].model.clone(), t.nodes[k].r);
        let level = m.frame.level;
        if !t.nodes[k].opened[a] {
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
            for (o, p, next) in self.open(&m, a)?.iter() {
                let (lo, hi) = if self.rules.modeled_step { start.branch(a, *o) } else { (f64::NEG_INFINITY, f64::INFINITY) };
                let child = self.begin(t, next.clone(), r - 1, (lo / p, hi / p))?;
                t.nodes[k].branches[a].push(Branch { observation: *o, p: *p, lo, hi, child: Some(child) });
            }
        } else if !self.rules.one_branch {
            for b in 0..t.nodes[k].branches[a].len() {
                let child = t.nodes[k].branches[a][b].child.expect("a child for every observation");
                if !t.nodes[child].solved {
                    self.visit(t, child)?;
                }
            }
        } else {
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
        let (m, r) = (t.nodes[k].model.clone(), t.nodes[k].r);
        let plan = self.plans[m.frame.agent];
        if r > 1 {
            let reward = self.reward(&m, a)?;
            let ends = |b: &Branch| b.child.map_or((b.lo, b.hi), |c| (b.p * t.nodes[c].lo, b.p * t.nodes[c].hi));
            let branches = &t.nodes[k].branches[a];
            let values = (reward + self.gamma * fsum(branches.iter().map(|b| ends(b).0)), reward + self.gamma * fsum(branches.iter().map(|b| ends(b).1)));
            let complete = branches.iter().all(|b| b.child.is_some_and(|c| t.nodes[c].solved));
            let h = &mut t.nodes[k];
            h.q[a] = tighten(h.q[a], values, plan.gap)?;
            h.complete[a] = complete;
        }
        self.drop(&plan, &mut t.nodes[k])?;
        self.close(&plan, &mut t.nodes[k])
    }

    /// A tree with its root's first bounds.
    fn plant(&mut self, m: &Rc<Model>, whole_set: bool) -> Result<Tree, Error> {
        self.meet(m);
        let mut t = Tree { nodes: vec![], whole_set, rounds: 0 };
        self.begin(&mut t, m.clone(), self.horizon, (f64::NEG_INFINITY, f64::INFINITY))?;
        Ok(t)
    }

    /// Whether the search may end. As published: the root's two values are equal; for the whole set also every action that may be best is closed (the
    /// rule of our planner, `Bank::resolved`). `early`: what is asked is known, whatever the width of the best action's own value.
    fn ended(&self, t: &Tree) -> Result<bool, Error> {
        let (root, plan) = (&t.nodes[0], &self.plans[t.nodes[0].model.frame.agent]);
        if !self.rules.drop || !(t.whole_set || self.rules.early) || (self.rules.habits && t.rounds == 0 && !root.solved) {
            return Ok(root.solved);
        }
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
        let leader = leader(&root.q);
        let mut q = root.q.clone();
        q[leader].1 = q[leader].0;
        Ok(plausible_sets(&q, TIE_TOLERANCE, plan.rounding)?.0[leader])
    }

    /// One round from the root. A round that opens nothing and makes no new history would be repeated for ever.
    fn round(&mut self, t: &mut Tree) -> Result<(), Error> {
        let level = t.nodes[0].model.frame.level;
        let before = (t.nodes.len(), self.work[level].openings);
        self.visit(t, 0)?;
        t.rounds += 1;
        if before == (t.nodes.len(), self.work[level].openings) {
            return Err(Error::Other(format!("round {} changed nothing", t.rounds)));
        }
        Ok(())
    }

    fn search(&mut self, m: &Rc<Model>, whole_set: bool) -> Result<Tree, Error> {
        let mut t = self.plant(m, whole_set)?;
        while !self.ended(&t)? {
            self.round(&mut t)?;
        }
        self.finish(&t);
        Ok(t)
    }

    /// Books a finished search.
    fn finish(&mut self, t: &Tree) {
        let root = &t.nodes[0];
        let work = &mut self.work[root.model.frame.level];
        work.rounds += t.rounds;
        work.longest = work.longest.max(t.rounds);
        work.at_start += (t.rounds == 0) as u64;
        if t.rounds == 0 && !root.opened.contains(&true) {
            work.by_tables += 1;
        } else {
            work.searched += 1;
        }
    }

    // ------------------------------------------------------------ i's decision

    /// i's model after its history.
    fn replay(&mut self, start: &Rc<Model>, history: &[(usize, u32)]) -> Result<Rc<Model>, Error> {
        history.iter().try_fold(start.clone(), |m, &(a, o)| self.successor(&m, a, o, HISTORY))
    }

    /// Products that filled the tables over physical states, every entry once. They depend on the physics alone.
    fn table_building(&self) -> u64 {
        let mut products = self.built;
        for (agent, f) in self.base.frontier.iter().enumerate() {
            let n = self.plans[agent].n;
            let each = |state: u32, known: bool, size: &dyn Fn(&super::Kernel) -> usize| -> u64 {
                let laws = f.laws(&*self.physics, known);
                (0..n).flat_map(|a| laws.iter().map(move |&b| (state, a, b))).map(|k| size(&f.kernels[&k]) as u64).sum()
            };
            products += f.qbar.keys().map(|&(_, s, known)| each(s, known, &|k| n * k.rows.len())).sum::<u64>();
            products += f.alpha.keys().map(|&(_, s, known)| each(s, known, &|k| k.alive.len())).sum::<u64>();
            products += self.sequences[agent].keys().map(|&(r, s, known)| each(s, known, &|k| n.pow(r as u32 - 1) * k.alive.len())).sum::<u64>();
        }
        products
    }

    /// Starts the count again; a cold decision also forgets everything that was computed before it.
    fn restart(&mut self, cold: bool) -> Vec<Work> {
        self.spent = 0;
        if cold {
            self.store = Store::default();
            self.sequences = Default::default();
            self.printed = Default::default();
            self.built = 0;
            for f in self.base.frontier.iter_mut() {
                f.kernels.clear();
                f.qbar.clear();
                f.alpha.clear();
            }
        }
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
        if end.is_ok() {
            self.finish(&t);
        }
        (end, t.nodes[0].q.clone(), t.rounds)
    }

    /// One line of the trace: the leader, what choosing it can cost at most, and the counters.
    fn line(&self, t: &Tree) -> J {
        let root = &t.nodes[0];
        let leader = leader(&root.q);
        let rival = root.q.iter().enumerate().filter(|x| x.0 != leader).map(|x| x.1.1).fold(f64::NEG_INFINITY, max);
        let levels = &self.work[1..];
        json!({"round": t.rounds, "leader": self.physics.action_name(0, leader), "regret": max(0.0, rival - root.q[leader].0), "value": [root.lo, root.hi],
               "kept": root.dropped.iter().filter(|&&d| !d).count(), "rows": self.spent,
               "table_products": levels.iter().map(|w| w.table_products).sum::<u64>(),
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

/// The work of every level from i's own down to level 1, and its sum.
fn work_json(work: &[Work]) -> (u64, u64, J) {
    let rows = work.iter().flat_map(|w| w.rows).sum();
    let products = work.iter().map(|w| w.table_products).sum();
    (rows, products, J::Array((1..work.len()).rev().map(|level| work[level].json(level)).collect()))
}
