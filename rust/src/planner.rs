//! Our planner with `--profile certified` (`planning/`): certified search directed by its bounds (outcome rule "gap", root rule
//! "open", I-FIB frontier bounds, probability-weighted scoring, exact two-step tail, pruning), modeled levels resolved to their cap and
//! predicted by their plausible sets, the deviation bound, and the `decide` row.
//!
//! Under the gap rule the search draws nothing at random, so the search seed is never needed.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use indexmap::IndexMap;
use rustc_hash::FxHashMap;
use serde_json::{Map, Value as J};

use crate::belief::{self, Ctx, Error, FilterState, Model};
use crate::exact::TIE_TOLERANCE;
use crate::num::{argmax, fsum, max, min, pow};
use crate::physics::Physics;
use crate::run::{action_map, cpu_seconds, greedy_policy, loss, row_head, Args, Problem, GAMMA};

/// `max(iterable)` of Python: the first of equal values.
fn pmax(values: impl IntoIterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.into_iter().collect();
    values[argmax(values.iter().copied()).expect("max() of an empty sequence")]
}



/// `plausible_sets(bounds, tie, rounding)`: (certain & plausible, plausible), as flags per entry of `bounds`.
fn plausible_sets(bounds: &[(f64, f64)], tie: f64, rounding: f64) -> Result<(Vec<bool>, Vec<bool>), Error> {
    if !bounds.iter().all(|b| b.0 <= b.1 + rounding) {
        return Err(Error::Other(format!("ArithmeticError: Some interval's lower end lies above its upper end: {bounds:?}")));
    }
    let m_lo = pmax(bounds.iter().map(|b| b.0));
    let m_hi = pmax(bounds.iter().map(|b| b.1));
    let tau_plus = tie * max(max(1.0, m_lo.abs()), m_hi.abs());
    let tau_minus = if m_lo <= 0.0 && 0.0 <= m_hi { tie } else { tie * max(1.0, min(m_lo.abs(), m_hi.abs())) };
    let plausible: Vec<bool> = bounds.iter().map(|b| b.1 >= m_lo - tau_plus - rounding).collect();
    let certain: Vec<bool> = bounds
        .iter()
        .enumerate()
        .map(|(a, b)| {
            plausible[a]
                && b.0 >= m_hi - tau_minus
                && bounds.iter().enumerate().all(|(other, o)| other == a || b.0 >= o.1 - tau_minus + rounding)
        })
        .collect();
    Ok((certain, plausible))
}

/// `plausible_policy(bounds, tie, rounding)` over `(action, interval)` pairs: (uniform over the plausible ones, resolved, delta).
fn plausible_policy(bounds: &[(usize, (f64, f64))], tie: f64, rounding: f64) -> Result<(Vec<(usize, f64)>, bool, f64), Error> {
    let intervals: Vec<(f64, f64)> = bounds.iter().map(|b| b.1).collect();
    let (certain, plausible) = plausible_sets(&intervals, tie, rounding)?;
    let count = plausible.iter().filter(|&&p| p).count();
    let policy = bounds.iter().zip(&plausible).filter(|x| *x.1).map(|(b, _)| (b.0, 1.0 / count as f64)).collect();
    let n_certain = certain.iter().filter(|&&c| c).count();
    Ok((policy, certain == plausible, 1.0 - (n_certain.max(1) as f64) / count as f64))
}

/// `policy.rounding_allowance(reward_bounds, gamma, depth)`.
fn rounding_allowance(bounds: (f64, f64), gamma: f64, depth: usize) -> f64 {
    let mut returns = 0.0;
    for _ in 0..depth {
        returns = 1.0 + gamma * returns;
    }
    2f64.powi(-45) * depth as f64 * pmax([bounds.0.abs(), bounds.1.abs()]) * returns
}

/// `chance_scoring.tighten(inherited, interval, gap)`: `interval` put inside `inherited`.
fn tighten(inherited: (f64, f64), interval: (f64, f64), gap: f64) -> Result<(f64, f64), Error> {
    let ((floor, ceiling), (lo, hi)) = (inherited, interval);
    if lo > ceiling + gap || hi < floor - gap {
        return Err(Error::Other(format!("ArithmeticError: Certified bounds crossed: [{lo}, {hi}] against [{floor}, {ceiling}]")));
    }
    Ok((min(max(lo, floor), ceiling), max(min(hi, ceiling), floor)))
}

/// `_tighten(cert, lo, hi)`: [lo, hi] put inside the interval the history has from its parent's belief.
fn tighten_cert(plan: &Plan, cert: &mut Cert, lo: f64, hi: f64) -> Result<(), Error> {
    let (lo, hi) = match (cert.lo, cert.hi) {
        (Some(floor), Some(ceiling)) => tighten((floor, ceiling), (lo, hi), plan.gap)?,
        _ => (lo, hi),
    };
    cert.lo = Some(lo);
    cert.hi = Some(hi);
    Ok(())
}

/// Stands for "a_j drawn from level 0's law" wherever an action of j indexes a kernel (`frontier_bounds.LEVEL0`).
const LEVEL0: usize = usize::MAX;

// ---------------------------------------------------------------- frontier bounds

/// `NodeBounds`: per action, Q bounds and probability-weighted branch bounds per observation.
pub struct NodeBounds {
    q_lo: Vec<f64>,
    q_hi: Vec<f64>,
    /// Per action, (o, lower, upper) bounds on p_o V(b_ao) for every observation of positive mass, in the order first met.
    branches: Vec<Box<[(u32, f64, f64)]>>,
}

impl NodeBounds {
    fn branch(&self, a: usize, o: u32) -> (f64, f64) {
        let &(_, lo, hi) = self.branches[a].iter().find(|b| b.0 == o).expect("a branch of positive mass");
        (lo, hi)
    }
}

/// `_kernel(state, action, other_action)`: R-bar, and the successors from the first time that somebody reads them. The last step of the bounds
/// reads R-bar alone.
struct Kernel {
    reward: f64,
    successors: OnceCell<Successors>,
}

/// The alive successors, and per observation (in the order first met) its rows, as flat arrays: observation k holds
/// `rows[ends[k - 1]..ends[k]]`.
struct Successors {
    alive: Box<[(u32, f64)]>,
    observations: Box<[u32]>,
    ends: Box<[u32]>,
    rows: Box<[(u32, f64)]>,
}

impl Kernel {
    fn successors(&self) -> &Successors {
        self.successors.get().expect("a kernel of `kernel_with_successors`")
    }
}

impl Successors {
    fn flat(alive: Vec<(u32, f64)>, by_observation: IndexMap<u32, Vec<(u32, f64)>>) -> Successors {
        let observations = by_observation.keys().copied().collect();
        let mut ends = Vec::with_capacity(by_observation.len());
        let mut rows = Vec::new();
        for group in by_observation.into_values() {
            rows.extend(group);
            ends.push(rows.len() as u32);
        }
        Successors { alive: alive.into_boxed_slice(), observations, ends: ends.into_boxed_slice(), rows: rows.into_boxed_slice() }
    }

    fn groups(&self) -> impl Iterator<Item = (u32, &[(u32, f64)])> {
        self.observations.iter().enumerate().map(|(k, &o)| {
            let start = if k == 0 { 0 } else { self.ends[k - 1] as usize };
            (o, &self.rows[start..self.ends[k] as usize])
        })
    }
}

/// `FrontierBounds` of one agent: the I-FIB state tables.
struct Frontier {
    agent: usize,
    /// The law of a level-0 opponent (`FrontierBounds.level0`), averaged instead of bounded.
    level0: Option<Rc<[(usize, f64)]>>,
    kernels: FxHashMap<(u32, usize, usize), Rc<Kernel>>,
    qbar: FxHashMap<(usize, u32, bool), Rc<[f64]>>,
    alpha: FxHashMap<(usize, u32, bool), Rc<[f64]>>,
    nodes: FxHashMap<(u32, usize), Rc<NodeBounds>>,
}

impl Frontier {
    /// The kernel with its R-bar, all that the last step of the bounds reads.
    fn kernel(&mut self, physics: &dyn Physics, state: u32, action: usize, other_action: usize) -> Rc<Kernel> {
        if let Some(k) = self.kernels.get(&(state, action, other_action)) {
            return k.clone();
        }
        let reward = if other_action == LEVEL0 {
            let law = self.level0.clone().expect("the law of level 0");
            fsum(law.iter().map(|&(other_action, probability)| probability * self.kernel(physics, state, action, other_action).reward))
        } else {
            fsum(physics.transition(state, self.joint(action, other_action)).iter().map(|t| t.p * t.r[self.agent]))
        };
        let k = Rc::new(Kernel { reward, successors: OnceCell::new() });
        self.kernels.insert((state, action, other_action), k.clone());
        k
    }

    /// The kernel with its R-bar and with its successors.
    fn kernel_with_successors(&mut self, physics: &dyn Physics, state: u32, action: usize, other_action: usize) -> Rc<Kernel> {
        let k = self.kernel(physics, state, action, other_action);
        if k.successors.get().is_none() {
            let successors = if other_action == LEVEL0 {
                self.average_successors(physics, state, action)
            } else {
                self.successors(physics, state, self.joint(action, other_action))
            };
            let _ = k.successors.set(successors);
        }
        k
    }

    fn joint(&self, action: usize, other_action: usize) -> [usize; 2] {
        let mut joint = [0; 2];
        joint[self.agent] = action;
        joint[1 - self.agent] = other_action;
        joint
    }

    fn successors(&self, physics: &dyn Physics, state: u32, joint: [usize; 2]) -> Successors {
        let mut alive = Vec::new();
        let mut by_observation: IndexMap<u32, Vec<(u32, f64)>> = IndexMap::new();
        for t in physics.transition(state, joint).iter() {
            if physics.terminal(t.to) {
                continue;
            }
            alive.push((t.to, t.p));
            for &(o, likelihood) in physics.observe(t.to, joint, self.agent).iter() {
                by_observation.entry(o).or_default().push((t.to, t.p * likelihood));
            }
        }
        Successors::flat(alive, by_observation)
    }

    /// The successors of `_average_kernel(state, action)`: under level 0's law instead of one action of j.
    fn average_successors(&mut self, physics: &dyn Physics, state: u32, action: usize) -> Successors {
        let mut alive: IndexMap<u32, Vec<f64>> = IndexMap::new();
        let mut by_observation: IndexMap<u32, IndexMap<u32, Vec<f64>>> = IndexMap::new();
        let law = self.level0.clone().expect("the law of level 0");
        for &(other_action, probability) in law.iter() {
            let k = self.kernel_with_successors(physics, state, action, other_action);
            for &(s, mass) in k.successors().alive.iter() {
                alive.entry(s).or_default().push(probability * mass);
            }
            for (o, rows) in k.successors().groups() {
                let successors = by_observation.entry(o).or_default();
                for &(s, mass) in rows {
                    successors.entry(s).or_default().push(probability * mass);
                }
            }
        }
        let alive = alive.into_iter().map(|(s, terms)| (s, fsum(terms))).collect();
        let by_observation = by_observation.into_iter().map(|(o, rows)| (o, rows.into_iter().map(|(s, terms)| (s, fsum(terms))).collect())).collect();
        Successors::flat(alive, by_observation)
    }

    /// What a table takes its extremes over: every action of j, or level 0's law alone.
    fn laws(&self, physics: &dyn Physics, known: bool) -> Vec<usize> {
        if known { vec![LEVEL0] } else { (0..physics.n_actions(1 - self.agent)).collect() }
    }

    /// The upper table with r >= 1 steps to go. No step follows the last one: what follows it counts 0.
    fn qbar(&mut self, physics: &dyn Physics, gamma: f64, r: usize, state: u32, known: bool) -> Rc<[f64]> {
        #[cfg(test)]
        crate::tests::row_asked();
        let n = physics.n_actions(self.agent);
        if let Some(q) = self.qbar.get(&(r, state, known)) {
            return q.clone();
        }
        let mut values = Vec::with_capacity(n);
        for action in 0..n {
            let mut best = f64::NEG_INFINITY;
            for other_action in self.laws(physics, known) {
                if r == 1 {
                    best = max(best, self.kernel(physics, state, action, other_action).reward + gamma * 0.0);
                    continue;
                }
                let kernel = self.kernel_with_successors(physics, state, action, other_action);
                let mut groups = Vec::with_capacity(kernel.successors().observations.len());
                for (_, rows) in kernel.successors().groups() {
                    // A successor's row holds the values of all actions: it is looked up once.
                    let rows: Vec<(f64, Rc<[f64]>)> = rows.iter().map(|&(s, w)| (w, self.qbar(physics, gamma, r - 1, s, known))).collect();
                    groups.push(pmax((0..n).map(|k| fsum(rows.iter().map(|(w, row)| w * row[k])))));
                }
                best = max(best, kernel.reward + gamma * fsum(groups));
            }
            values.push(best);
        }
        let q: Rc<[f64]> = values.into();
        self.qbar.insert((r, state, known), q.clone());
        q
    }

    /// The lower table with r >= 1 steps to go, as the upper one.
    fn alpha_lo(&mut self, physics: &dyn Physics, gamma: f64, r: usize, state: u32, known: bool) -> Rc<[f64]> {
        #[cfg(test)]
        crate::tests::row_asked();
        let n = physics.n_actions(self.agent);
        if let Some(q) = self.alpha.get(&(r, state, known)) {
            return q.clone();
        }
        let mut values = Vec::with_capacity(n);
        for k in 0..n {
            let mut worst = f64::INFINITY;
            for other_action in self.laws(physics, known) {
                if r == 1 {
                    worst = min(worst, self.kernel(physics, state, k, other_action).reward + gamma * 0.0);
                    continue;
                }
                let kernel = self.kernel_with_successors(physics, state, k, other_action);
                let mut terms = Vec::with_capacity(kernel.successors().alive.len());
                for &(s, t) in kernel.successors().alive.iter() {
                    terms.push(t * self.alpha_lo(physics, gamma, r - 1, s, known)[k]);
                }
                worst = min(worst, kernel.reward + gamma * fsum(terms));
            }
            values.push(worst);
        }
        let q: Rc<[f64]> = values.into();
        self.alpha.insert((r, state, known), q.clone());
        q
    }
}

// ---------------------------------------------------------------- the bank

#[derive(Clone, Copy)]
struct Config {
    simulations: usize,
    modeled_simulations: usize,
    /// `ModeledResolution(pilot)`, modeled levels only.
    pilot: Option<usize>,
}

struct PolicyEntry {
    policy: Rc<[(usize, f64)]>,
    delta: f64,
}

/// DIAGNOSTIC (P3), never timed as a method: the memory of the rollout policy, (state, mass) in Python's order. The gap rule never reads it.
type Memory = Rc<[(u32, f64)]>;

/// The solver bank of one decision: the filter, the integrals, the modeled policies and the frontier tables.
pub struct Bank {
    physics: Rc<dyn Physics>,
    depth: usize,
    gamma: f64,
    filter: FilterState,
    own: Config,
    lower: Config,
    top: (usize, usize),
    policies: FxHashMap<u32, PolicyEntry>,
    unresolved: BTreeSet<usize>,
    /// `charged_levels` and `_charge_readers` (`SolverBank.charge_unresolved`).
    charged: BTreeSet<usize>,
    readers: BTreeSet<usize>,
    /// `_modeled_searches`: (level, reason) -> [searches, simulations, largest, at_budget]; `_modeled_solves`.
    searches: BTreeMap<(usize, &'static str), [u64; 4]>,
    solves: u64,
    /// DIAGNOSTIC (P3): `_rollout_posterior`, which no cold start empties, in Python either.
    memories: FxHashMap<(Vec<(u32, u64)>, usize, u32, usize), Memory>,
    /// `_observation_orders`: {observation: position in `get_all_observations`} per agent.
    orders: [Option<FxHashMap<u32, usize>>; 2],
    rewards: FxHashMap<u32, Rc<[f64]>>,
    laws: FxHashMap<(u32, usize), Rc<[(u32, f64)]>>,
    frontier: [Frontier; 2],
}

impl Ctx for Bank {
    fn filter(&mut self) -> &mut FilterState {
        &mut self.filter
    }

    /// `SolverBank.policy`: the modeled solution of the model's planner.
    fn policy(&mut self, model: &Rc<Model>) -> Result<Vec<(usize, f64)>, Error> {
        Ok(self.policy_entry(model)?.0.to_vec())
    }
}

/// A search tree's node: one private history.
#[derive(Default)]
struct Node {
    action_values: IndexMap<usize, f64>,
    rollout_value: Option<f64>,
    cert: Option<Cert>,
}

#[derive(Default)]
struct Cert {
    lo: Option<f64>,
    hi: Option<f64>,
    expanded: bool,
    solved: bool,
    q_lo: Vec<f64>,
    q_hi: Vec<f64>,
    pruned: Vec<bool>,
    /// `continuation_law` of each action, made when the search first follows the action.
    law: Vec<Option<Rc<[(u32, f64)]>>>,
    bounds: Option<Rc<NodeBounds>>,
}

impl Cert {
    fn branch_lo(&self, a: usize, o: u32) -> f64 {
        self.bounds.as_ref().unwrap().branch(a, o).0
    }
    fn branch_hi(&self, a: usize, o: u32) -> f64 {
        self.bounds.as_ref().unwrap().branch(a, o).1
    }
}

pub struct Tree {
    nodes: Vec<Node>,
    children: FxHashMap<(usize, usize, u32), usize>,
    model: Rc<Model>,
    /// DIAGNOSTIC (P3): `_physical_marginal(model)`.
    memory: Memory,
    simulations: usize,
    /// The root's `visit_count`: the simulations that ran.
    runs: usize,
}

impl Tree {
    fn new(model: Rc<Model>) -> Tree {
        let mut marginal: IndexMap<u32, f64> = IndexMap::new();
        for (state, _, mass) in &model.belief.as_ref().unwrap().mass {
            *marginal.entry(*state).or_insert(0.0) += mass;
        }
        let memory: Memory = std::hint::black_box(marginal.into_iter().collect());
        Tree { nodes: vec![Node::default()], children: FxHashMap::default(), model, memory, simulations: 0, runs: 0 }
    }

    fn child(&self, node: usize, action: usize, observation: u32) -> Option<usize> {
        self.children.get(&(node, action, observation)).copied()
    }

    fn create_child(&mut self, node: usize, action: usize, observation: u32) -> usize {
        if let Some(c) = self.child(node, action, observation) {
            return c;
        }
        self.nodes.push(Node::default());
        let c = self.nodes.len() - 1;
        self.children.insert((node, action, observation), c);
        c
    }

    fn value_estimate(&self, node: usize) -> f64 {
        let n = &self.nodes[node];
        if !n.action_values.is_empty() {
            return pmax(n.action_values.values().copied());
        }
        n.rollout_value.expect("History node has neither action nor rollout estimates")
    }
}

/// What a planner of one agent needs: its agent, actions and tolerance.
#[derive(Clone, Copy)]
struct Plan {
    agent: usize,
    n: usize,
    epsilon: f64,
    /// `_rounding`: what rounding can explain in a set test.
    rounding: f64,
    /// `_gap`: how far two intervals of one value may miss each other.
    gap: f64,
}

/// `ChanceScores`
pub struct Scores {
    values: IndexMap<usize, f64>,
    exact: bool,
    /// In the order of `ChanceScores.bounds`: evaluated actions first, then the untried ones.
    bounds: IndexMap<usize, (f64, f64)>,
    rounding: f64,
    heuristic_branches: usize,
    heuristic_mass: f64,
}

struct Tally {
    heuristic_branches: usize,
    heuristic_mass: Vec<f64>,
}

impl Bank {
    fn new(physics: Rc<dyn Physics>, depth: usize, filter: FilterState, own: Config, lower: Config, top: (usize, usize)) -> Bank {
        let level0 = |agent: usize| {
            let n = physics.n_actions(1 - agent);
            Some((0..n).map(|a| (a, 1.0 / n as f64)).collect::<Rc<[(usize, f64)]>>())
        };
        let frontier = |agent| Frontier {
            agent,
            level0: level0(agent),
            kernels: FxHashMap::default(),
            qbar: FxHashMap::default(),
            alpha: FxHashMap::default(),
            nodes: FxHashMap::default(),
        };
        let frontier = [frontier(0), frontier(1)];
        Bank {
            physics,
            depth,
            gamma: GAMMA,
            filter,
            own,
            lower,
            top,
            policies: FxHashMap::default(),
            unresolved: BTreeSet::new(),
            charged: BTreeSet::new(),
            readers: BTreeSet::new(),
            searches: BTreeMap::new(),
            solves: 0,
            memories: FxHashMap::default(),
            orders: [None, None],
            rewards: FxHashMap::default(),
            laws: FxHashMap::default(),
            frontier,
        }
    }

    fn plan(&self, agent: usize) -> Plan {
        let (lo, hi) = self.physics.reward_bounds(agent);
        let (lo, hi) = (min(0.0, lo), max(0.0, hi));
        let steps: Vec<f64> = (0..self.depth).map(|step| pow(self.gamma, step as f64)).collect();
        let width = (hi - lo) * fsum(steps);
        let rounding = rounding_allowance(self.physics.reward_bounds(agent), self.gamma, self.depth);
        let gap = if self.filter.compress.is_none() { rounding } else { f64::INFINITY };
        Plan { agent, n: self.physics.n_actions(agent), epsilon: 1e-9 * width, rounding, gap }
    }

    // ------------------------------------------------------------ integrals

    /// `expected_rewards(model)`
    fn expected_rewards(&mut self, model: &Rc<Model>) -> Result<Rc<[f64]>, Error> {
        if let Some(r) = self.rewards.get(&model.cid) {
            return Ok(r.clone());
        }
        let physics = self.physics.clone();
        let me = model.frame.agent;
        let n = physics.n_actions(me);
        let mut terms: Vec<Vec<f64>> = vec![Vec::new(); n];
        let b = model.belief.clone().unwrap();
        for (state, opponent, mass) in b.mass.iter() {
            if physics.terminal(*state) {
                continue;
            }
            let law = belief::action_distribution(self, opponent)?;
            for &(other_action, probability) in law.iter() {
                for (action, slot) in terms.iter_mut().enumerate() {
                    let mut joint = [0; 2];
                    joint[me] = action;
                    joint[opponent.frame.agent] = other_action;
                    for t in physics.transition(*state, joint).iter() {
                        slot.push(mass * probability * t.p * t.r[me]);
                    }
                }
            }
        }
        let r: Rc<[f64]> = terms.into_iter().map(fsum).collect();
        self.rewards.insert(model.cid, r.clone());
        Ok(r)
    }

    /// `continuation_law(model, action)`: (o, P(o, alive | b, a)) of positive probability.
    fn continuation_law(&mut self, model: &Rc<Model>, action: usize) -> Result<Rc<[(u32, f64)]>, Error> {
        if let Some(l) = self.laws.get(&(model.cid, action)) {
            return Ok(l.clone());
        }
        let physics = self.physics.clone();
        let me = model.frame.agent;
        let mut terms: IndexMap<u32, Vec<f64>> = IndexMap::new();
        let b = model.belief.clone().unwrap();
        for (state, opponent, mass) in b.mass.iter() {
            if physics.terminal(*state) {
                continue;
            }
            let law = belief::action_distribution(self, opponent)?;
            for &(other_action, probability) in law.iter() {
                let mut joint = [0; 2];
                joint[me] = action;
                joint[opponent.frame.agent] = other_action;
                for t in physics.transition(*state, joint).iter() {
                    if physics.terminal(t.to) {
                        continue;
                    }
                    for &(o, likelihood) in physics.observe(t.to, joint, me).iter() {
                        terms.entry(o).or_default().push(mass * probability * t.p * likelihood);
                    }
                }
            }
        }
        if self.orders[me].is_none() {
            self.orders[me] = Some(physics.all_observations(me).iter().enumerate().map(|(k, &o)| (o, k)).collect());
        }
        let order = self.orders[me].as_ref().unwrap();
        let mut keys: Vec<u32> = terms.keys().copied().collect();
        keys.sort_by_key(|o| order[o]);
        let law: Rc<[(u32, f64)]> = keys.into_iter().map(|o| (o, fsum(terms.swap_remove(&o).unwrap()))).filter(|&(_, p)| p > 0.0).collect();
        self.laws.insert((model.cid, action), law.clone());
        Ok(law)
    }

    fn successor(&mut self, model: &Rc<Model>, action: usize, observation: u32) -> Result<Rc<Model>, Error> {
        belief::advance(self, model, action, observation, Some(false))
    }

    /// `FrontierBounds.node_bounds(model, r, bank)`
    fn node_bounds(&mut self, model: &Rc<Model>, r: usize) -> Result<Rc<NodeBounds>, Error> {
        let agent = model.frame.agent;
        if let Some(nb) = self.frontier[agent].nodes.get(&(model.cid, r)) {
            return Ok(nb.clone());
        }
        assert!(r >= 1 && r <= self.depth, "Steps to go must lie in [1, depth]");
        let rewards = self.expected_rewards(model)?;
        let n = rewards.len();
        let nb = if r == 1 {
            NodeBounds { q_lo: rewards.to_vec(), q_hi: rewards.to_vec(), branches: vec![] }
        } else {
            let physics = self.physics.clone();
            let mut weights: IndexMap<(u32, usize), Vec<f64>> = IndexMap::new();
            let b = model.belief.clone().unwrap();
            let level0 = self.frontier[agent].level0.is_some();
            for (state, opponent, mass) in b.mass.iter() {
                if physics.terminal(*state) {
                    continue;
                }
                if level0 && opponent.frame.level == 0 {
                    weights.entry((*state, LEVEL0)).or_default().push(*mass);
                    continue;
                }
                let law = belief::action_distribution(self, opponent)?;
                for &(other_action, probability) in law.iter() {
                    weights.entry((*state, other_action)).or_default().push(mass * probability);
                }
            }
            let weights: Vec<((u32, usize), f64)> = weights.into_iter().map(|(k, w)| (k, fsum(w))).collect();
            let gamma = self.gamma;
            let f = &mut self.frontier[agent];
            let (mut q_lo, mut q_hi, mut branches) = (vec![], vec![], vec![]);
            for action in 0..n {
                let mut mu: IndexMap<u32, IndexMap<(u32, bool), Vec<f64>>> = IndexMap::new();
                for &((state, other_action), weight) in &weights {
                    if weight == 0.0 {
                        continue;
                    }
                    let kernel = f.kernel_with_successors(&*physics, state, action, other_action);
                    let known = other_action == LEVEL0;
                    for (o, rows) in kernel.successors().groups() {
                        let target = mu.entry(o).or_default();
                        for &(following, mass) in rows {
                            target.entry((following, known)).or_default().push(weight * mass);
                        }
                    }
                }
                let mut rows: Vec<(u32, f64, f64)> = Vec::new();
                for (o, posterior) in mu {
                    let posterior: Vec<((u32, bool), f64)> = posterior.into_iter().map(|(s, t)| (s, fsum(t))).collect();
                    if fsum(posterior.iter().map(|p| p.1)) <= 0.0 {
                        continue;
                    }
                    // A state's row holds the values of all actions: it is looked up once in each table.
                    let upper: Vec<Rc<[f64]>> = posterior.iter().map(|&((s, known), _)| f.qbar(&*physics, gamma, r - 1, s, known)).collect();
                    let lower: Vec<Rc<[f64]>> = posterior.iter().map(|&((s, known), _)| f.alpha_lo(&*physics, gamma, r - 1, s, known)).collect();
                    let best = |table: &[Rc<[f64]>]| pmax((0..n).map(|k| fsum(posterior.iter().zip(table).map(|(&(_, p), row)| p * row[k]))));
                    rows.push((o, best(&lower), best(&upper)));
                }
                q_lo.push(rewards[action] + gamma * fsum(rows.iter().map(|b| b.1)));
                q_hi.push(rewards[action] + gamma * fsum(rows.iter().map(|b| b.2)));
                branches.push(rows.into_boxed_slice());
            }
            NodeBounds { q_lo, q_hi, branches }
        };
        let nb = Rc::new(nb);
        self.frontier[agent].nodes.insert((model.cid, r), nb.clone());
        Ok(nb)
    }

    // ------------------------------------------------------------ policies

    /// `_cached_policy(model)`: (policy items, delta), recording an unresolved level.
    fn policy_entry(&mut self, model: &Rc<Model>) -> Result<(Rc<[(usize, f64)]>, f64), Error> {
        if let Some(e) = self.policies.get(&model.cid) {
            return Ok((e.policy.clone(), e.delta));
        }
        self.solves += 1;
        let (policy, resolved, delta) = self.modeled_solution(model)?;
        self.readers.insert(model.frame.level);
        if !resolved {
            self.unresolved.insert(model.frame.level);
        }
        let policy: Rc<[(usize, f64)]> = policy.into();
        self.policies.insert(model.cid, PolicyEntry { policy: policy.clone(), delta });
        Ok((policy, delta))
    }

    /// `deviation(model)`
    fn deviation(&mut self, model: &Rc<Model>) -> Result<f64, Error> {
        if model.frame.level == 0 {
            return Ok(0.0);
        }
        let (_, delta) = self.policy_entry(model)?;
        Ok(if self.grounded_level(model.frame.level) { delta } else { 1.0 })
    }

    /// `grounded_level(level)`: no level below `level` is charged as unresolved.
    fn grounded_level(&self, level: usize) -> bool {
        self.charged.iter().all(|&c| c >= level)
    }

    /// `charge_unresolved()`: charge every level found unresolved; true when the computation must be repeated.
    fn charge_unresolved(&mut self) -> bool {
        let new: Vec<usize> = self.unresolved.difference(&self.charged).copied().collect();
        self.charged = self.unresolved.clone();
        if !new.iter().any(|&level| self.readers.iter().any(|&reader| reader > level)) {
            return false;
        }
        self.clear_caches();
        true
    }

    /// `count_search(level, reason, simulations, budget)`
    fn count_search(&mut self, level: usize, reason: &'static str, simulations: u64, budget: u64) {
        let row = self.searches.entry((level, reason)).or_insert([0; 4]);
        row[0] += 1;
        row[1] += simulations;
        row[2] = row[2].max(simulations);
        row[3] += (simulations == budget) as u64;
    }

    /// `SolverBank.take_searches()`: ("modeled" rows sorted by level and reason, "solves").
    fn take_searches(&mut self) -> (J, J) {
        let counted = std::mem::take(&mut self.searches);
        let solves = std::mem::take(&mut self.solves);
        let modeled = counted
            .into_iter()
            .map(|((level, reason), [searches, simulations, largest, at_budget])| {
                serde_json::json!({"level": level, "reason": reason, "searches": searches, "simulations": simulations,
                                   "largest": largest, "at_budget": at_budget})
            })
            .collect();
        (J::Array(modeled), J::from(solves))
    }

    /// `_stop_reason(node, budget, settled, bounds, widened)`: why the search ended, the first label that applies.
    fn stop_reason(&self, plan: &Plan, tree: &Tree, budget: usize, settled: bool, bounds: &[(usize, (f64, f64))], widened: &[(usize, (f64, f64))]) -> Result<&'static str, Error> {
        if settled {
            return Ok("settled");
        }
        if !self.resolved(plan, tree, 0)? {
            return Ok(if tree.runs == budget { "budget" } else { "width" });
        }
        for (reason, intervals) in [("rounding", widened), ("inherited", bounds)] {
            let ordered: Vec<(f64, f64)> = intervals.iter().map(|&(_, (a, b))| (min(a, b), max(a, b))).collect();
            let (certain, plausible) = plausible_sets(&ordered, TIE_TOLERANCE, 0.0)?;
            if certain == plausible {
                return Ok(reason);
            }
        }
        Ok("closed")
    }

    /// `SolverBank.forget()`: every store and table emptied, the model's own included (a cold decision); unresolved and charged levels stay.
    fn forget(&mut self) {
        for f in self.frontier.iter_mut() {
            f.kernels.clear();
            f.qbar.clear();
            f.alpha.clear();
        }
        self.clear_caches();
        self.physics.forget_laws();
    }

    /// `clear_caches()`: drop what depends on the modeled solutions (unresolved levels are kept).
    fn clear_caches(&mut self) {
        self.policies.clear();
        self.filter.clear();
        self.rewards.clear();
        self.laws.clear();
        for f in self.frontier.iter_mut() {
            f.nodes.clear();
        }
        belief::forget_digests();
    }

    /// `update_rollout_memory`: tiger's Bayes step with the other agent uniform, stored by its arguments; every other domain keeps the memory.
    fn next_memory(&mut self, memory: &Memory, action: usize, observation: u32, agent: usize) -> Result<Memory, Error> {
        if self.physics.name() != "tiger-joint" {
            return Ok(memory.clone());
        }
        let key = (memory.iter().map(|&(s, w)| (s, w.to_bits())).collect::<Vec<_>>(), action, observation, agent);
        if let Some(known) = self.memories.get(&key) {
            return Ok(known.iter().copied().collect()); // Python hands out a copy
        }
        let others = self.physics.n_actions(1 - agent);
        let mut posterior: IndexMap<u32, f64> = self.physics.initial().iter().map(|&(s, _)| (s, 0.0)).collect();
        for &(state, mass) in memory.iter() {
            for other in 0..others {
                let joint = if agent == 0 { [action, other] } else { [other, action] };
                for t in self.physics.transition(state, joint).iter() {
                    let likelihood = self.physics.observe(t.to, joint, agent).iter().find(|x| x.0 == observation).map_or(0.0, |x| x.1);
                    *posterior.get_mut(&t.to).unwrap() += mass * t.p * likelihood / others as f64;
                }
            }
        }
        let evidence = fsum(posterior.values().copied());
        if evidence == 0.0 {
            return Err(Error::Other("ValueError: Impossible Tiger observation for the rollout memory".into()));
        }
        let next: Memory = posterior.into_iter().map(|(s, w)| (s, w / evidence)).collect();
        crate::trace::event("memories", || format!("step {agent} {action} {} {} -> {}", self.physics.obs_value(observation).stable(false), self.shown(memory), self.shown(&next)));
        self.memories.insert(key, next.clone());
        Ok(next.iter().copied().collect())
    }

    /// Asked in a trace build alone, for the comparison with Python.
    fn shown(&self, memory: &Memory) -> String {
        memory.iter().map(|&(s, w)| format!("{}={}", self.physics.state_text(s).1, crate::num::float_hex(w))).collect::<Vec<_>>().join(" ")
    }

    fn config_of(&self, model: &Model) -> Config {
        if (model.frame.agent, model.frame.level) == self.top { self.own } else { self.lower }
    }

    /// `modeled_solution(model)` with `modeled_resolution` and plausible prediction: (policy, resolved, delta).
    fn modeled_solution(&mut self, model: &Rc<Model>) -> Result<(Vec<(usize, f64)>, bool, f64), Error> {
        let config = self.config_of(model);
        let pilot = config.pilot.expect("a modeled level with a resolution");
        let b = model.belief.clone().unwrap();
        if b.mass.iter().any(|a| self.physics.terminal(a.0)) {
            return Err(Error::Other("ValueError: Condition on public continuation before requesting a policy".into()));
        }
        let plan = self.plan(model.frame.agent);
        let cap = config.modeled_simulations;
        let mut tree = Tree::new(model.clone());
        let mut checkpoints = Vec::new();
        let mut size = pilot;
        while size < cap {
            checkpoints.push(size);
            size *= 2;
        }
        checkpoints.push(cap);
        for simulations in checkpoints {
            let scores = self.grow(&plan, &mut tree, simulations)?;
            let deviation = self.deviation_bound(&plan, &tree, 0, &tree.model.clone())?;
            let widened: Vec<(usize, (f64, f64))> = (0..plan.n).map(|a| (a, (scores.bounds[&a].0 - deviation[a], scores.bounds[&a].1 + deviation[a]))).collect();
            let (policy, resolved, delta) = plausible_policy(&widened, TIE_TOLERANCE, plan.rounding)?;
            if resolved || simulations == cap {
                let bounds: Vec<(usize, (f64, f64))> = scores.bounds.iter().map(|(&a, &b)| (a, b)).collect();
                let reason = self.stop_reason(&plan, &tree, cap, resolved, &bounds, &widened)?;
                self.count_search(model.frame.level, reason, tree.runs as u64, cap as u64);
                return Ok((policy, resolved, delta));
            }
        }
        unreachable!()
    }

    // ------------------------------------------------------------ search

    /// `_GrowingSearch.grow(simulations, bounds=True)` under certified search.
    fn grow(&mut self, plan: &Plan, tree: &mut Tree, simulations: usize) -> Result<Scores, Error> {
        if simulations < plan.n {
            return Err(Error::Other("ValueError: Search budget must evaluate every action".into()));
        }
        let model = tree.model.clone();
        let memory = tree.memory.clone();
        if tree.simulations == 0 {
            crate::trace::event("memories", || format!("search {} {} {} {}", plan.agent, model.frame.level, belief::digest_of(model.belief.as_ref().unwrap()), self.shown(&memory)));
        }
        for _ in tree.simulations..simulations {
            if self.resolved(plan, tree, 0)? {
                break;
            }
            self.simulate(plan, tree, 0, 0, &memory, &model)?;
            tree.runs += 1;
        }
        tree.simulations = simulations;
        self.score_tree(plan, tree, &model)
    }

    fn resolved(&self, plan: &Plan, tree: &Tree, node: usize) -> Result<bool, Error> {
        let Some(cert) = &tree.nodes[node].cert else { return Ok(false) };
        if !cert.expanded {
            return Ok(false);
        }
        let closed = (0..plan.n).filter(|&a| !cert.pruned[a]).all(|a| cert.q_hi[a] - cert.q_lo[a] <= plan.epsilon);
        if cert.solved && closed {
            return Ok(true);
        }
        let bounds: Vec<(f64, f64)> = (0..plan.n).map(|a| (cert.q_lo[a], cert.q_hi[a])).collect();
        let (certain, plausible) = plausible_sets(&bounds, TIE_TOLERANCE, plan.rounding)?;
        Ok(certain == plausible)
    }

    /// `_simulate_certified` (the gap rule).
    fn simulate(&mut self, plan: &Plan, tree: &mut Tree, node: usize, depth: usize, memory: &Memory, model: &Rc<Model>) -> Result<f64, Error> {
        let remaining = self.depth - depth;
        if tree.nodes[node].cert.as_ref().is_none_or(|c| !c.expanded) {
            self.expand(plan, tree, node, model, remaining)?;
        }
        let solved = tree.nodes[node].cert.as_ref().unwrap().solved;
        if solved && (depth > 0 || self.resolved(plan, tree, node)?) {
            return Ok(tree.nodes[node].cert.as_ref().unwrap().lo.unwrap());
        }
        self.directed_step(plan, tree, node, depth, memory, model)
    }

    fn directed_action(&self, plan: &Plan, cert: &Cert, depth: usize) -> Result<usize, Error> {
        let width = |a: usize| cert.q_hi[a] - cert.q_lo[a];
        let mut candidates: Vec<usize> = (0..plan.n).filter(|&a| !cert.pruned[a]).collect();
        if depth == 0 {
            let bounds: Vec<(f64, f64)> = (0..plan.n).map(|a| (cert.q_lo[a], cert.q_hi[a])).collect();
            let (_, plausible) = plausible_sets(&bounds, TIE_TOLERANCE, plan.rounding)?;
            let unsettled: Vec<usize> = (0..plan.n).filter(|&a| plausible[a] && width(a) > plan.epsilon).collect();
            if !unsettled.is_empty() {
                candidates = unsettled;
            }
        }
        let best = pmax(candidates.iter().map(|&a| cert.q_hi[a]));
        let tied: Vec<usize> = candidates.into_iter().filter(|&a| cert.q_hi[a] == best).collect();
        Ok(tied[argmax(tied.iter().map(|&a| width(a))).unwrap()])
    }

    fn directed_step(&mut self, plan: &Plan, tree: &mut Tree, node: usize, depth: usize, memory: &Memory, model: &Rc<Model>) -> Result<f64, Error> {
        let remaining = self.depth - depth;
        let action = self.directed_action(plan, tree.nodes[node].cert.as_ref().unwrap(), depth)?;
        let stored = tree.nodes[node].cert.as_ref().unwrap().law[action].clone();
        let law = match stored {
            Some(law) => law,
            None => {
                let law = self.continuation_law(model, action)?;
                tree.nodes[node].cert.as_mut().unwrap().law[action] = Some(law.clone());
                law
            }
        };
        let mut best: Option<(u32, f64)> = None;
        {
            let cert = tree.nodes[node].cert.as_ref().unwrap();
            for &(o, p) in law.iter() {
                let gap = match tree.child(node, action, o) {
                    None => cert.branch_hi(action, o) - cert.branch_lo(action, o),
                    Some(c) => {
                        let cc = tree.nodes[c].cert.as_ref().unwrap();
                        if cc.solved {
                            continue;
                        }
                        p * (cc.hi.unwrap() - cc.lo.unwrap())
                    }
                };
                if gap > 0.0 && best.is_none_or(|(_, g)| gap > g) {
                    best = Some((o, gap));
                }
            }
        }
        if let Some((observation, _)) = best {
            let child = match tree.child(node, action, observation) {
                Some(c) => c,
                None => {
                    let cert = tree.nodes[node].cert.as_ref().unwrap();
                    let p = law.iter().find(|x| x.0 == observation).unwrap().1;
                    let (lo, hi) = (cert.branch_lo(action, observation) / p, cert.branch_hi(action, observation) / p);
                    let c = tree.create_child(node, action, observation);
                    tree.nodes[c].cert = Some(Cert { lo: Some(lo), hi: Some(hi), ..Default::default() });
                    c
                }
            };
            let next_model = self.successor(model, action, observation)?;
            if !tree.nodes[child].cert.as_ref().unwrap().expanded {
                self.expand(plan, tree, child, &next_model, remaining - 1)?;
                let lo = tree.nodes[child].cert.as_ref().unwrap().lo;
                tree.nodes[child].rollout_value = lo;
            } else {
                let next_memory = std::hint::black_box(self.next_memory(memory, action, observation, plan.agent)?);
                self.simulate(plan, tree, child, depth + 1, &next_memory, &next_model)?;
            }
        }
        let mut terms = Vec::with_capacity(law.len());
        for &(o, p) in law.iter() {
            match tree.child(node, action, o) {
                None => terms.push(tree.nodes[node].cert.as_ref().unwrap().branch_lo(action, o)),
                Some(c) => terms.push(p * tree.value_estimate(c)),
            }
        }
        let reward = self.expected_rewards(model)?[action];
        tree.nodes[node].action_values.insert(action, reward + self.gamma * fsum(terms));
        self.refresh(plan, tree, node, model, action)?;
        Ok(tree.nodes[node].action_values[&action])
    }

    /// `_expand(node, model, remaining)`
    fn expand(&mut self, plan: &Plan, tree: &mut Tree, node: usize, model: &Rc<Model>, remaining: usize) -> Result<(), Error> {
        let nb = self.node_bounds(model, remaining)?;
        {
            let cert = tree.nodes[node].cert.get_or_insert_with(Cert::default);
            cert.expanded = true;
            cert.q_lo = nb.q_lo.clone();
            cert.q_hi = nb.q_hi.clone();
            if cert.pruned.is_empty() {
                cert.pruned = vec![false; plan.n];
            }
            cert.bounds = Some(nb.clone());
        }
        if remaining == 1 {
            if tree.nodes[node].action_values.is_empty() {
                let rewards = self.expected_rewards(model)?;
                for (a, &r) in rewards.iter().enumerate() {
                    tree.nodes[node].action_values.insert(a, r);
                }
            }
            let value = pmax(tree.nodes[node].action_values.values().copied());
            let cert = tree.nodes[node].cert.as_mut().unwrap();
            tighten_cert(plan, cert, value, value)?;
            cert.solved = true;
            return Ok(());
        }
        tree.nodes[node].cert.as_mut().unwrap().law = vec![None; plan.n];
        self.prune(plan, tree.nodes[node].cert.as_mut().unwrap())?;
        if remaining == 2 {
            let cert = tree.nodes[node].cert.as_ref().unwrap();
            if (0..plan.n).filter(|&a| !cert.pruned[a]).all(|a| cert.q_lo[a] == cert.q_hi[a]) {
                // Every opponent is at level 0: the bounds are the exact values already.
                return self.close(plan, &mut tree.nodes[node]);
            }
            return self.exact_tail(plan, tree, node, model);
        }
        self.close(plan, &mut tree.nodes[node])
    }

    /// `exact_two_step(model, action, ...)`
    fn exact_two_step(&mut self, model: &Rc<Model>, action: usize) -> Result<f64, Error> {
        let rewards = self.expected_rewards(model)?;
        if self.gamma == 0.0 {
            return Ok(rewards[action]);
        }
        let law = self.continuation_law(model, action)?;
        let mut terms = Vec::with_capacity(law.len());
        for &(o, p) in law.iter() {
            let next = self.successor(model, action, o)?;
            let r = self.expected_rewards(&next)?;
            terms.push(p * pmax(r.iter().copied()));
        }
        Ok(rewards[action] + self.gamma * fsum(terms))
    }

    fn exact_tail(&mut self, plan: &Plan, tree: &mut Tree, node: usize, model: &Rc<Model>) -> Result<(), Error> {
        for a in 0..plan.n {
            if tree.nodes[node].cert.as_ref().unwrap().pruned[a] {
                continue;
            }
            let value = self.exact_two_step(model, a)?;
            let cert = tree.nodes[node].cert.as_mut().unwrap();
            cert.q_lo[a] = value;
            cert.q_hi[a] = value;
            tree.nodes[node].action_values.insert(a, value);
        }
        let cert = tree.nodes[node].cert.as_mut().unwrap();
        let best = pmax((0..plan.n).filter(|&a| !cert.pruned[a]).map(|a| cert.q_lo[a]));
        tighten_cert(plan, cert, best, best)?;
        cert.solved = true;
        Ok(())
    }

    /// `_prune` under the gap rule: actions the stop test no longer counts as possibly optimal.
    fn prune(&self, plan: &Plan, cert: &mut Cert) -> Result<(), Error> {
        let bounds: Vec<(f64, f64)> = (0..plan.n).map(|a| (cert.q_lo[a], cert.q_hi[a])).collect();
        let (_, plausible) = plausible_sets(&bounds, TIE_TOLERANCE, plan.rounding)?;
        for a in 0..plan.n {
            if !plausible[a] {
                cert.pruned[a] = true;
            }
        }
        Ok(())
    }

    /// `_close(node)`
    fn close(&self, plan: &Plan, node: &mut Node) -> Result<(), Error> {
        let cert = node.cert.as_mut().unwrap();
        let lo = pmax(cert.q_lo.iter().copied());
        let hi = pmax(cert.q_hi.iter().copied());
        tighten_cert(plan, cert, lo, hi)?;
        if cert.hi.unwrap() - cert.lo.unwrap() <= plan.epsilon {
            cert.solved = true;
            for a in 0..plan.n {
                if !node.action_values.contains_key(&a) && cert.q_hi[a] - cert.q_lo[a] <= plan.epsilon {
                    node.action_values.insert(a, cert.q_lo[a]);
                }
            }
        }
        Ok(())
    }

    /// `_refresh(node, model, action)`
    fn refresh(&mut self, plan: &Plan, tree: &mut Tree, node: usize, model: &Rc<Model>, action: usize) -> Result<(), Error> {
        let reward = self.expected_rewards(model)?[action];
        let gamma = self.gamma;
        let (mut lows, mut highs) = (vec![], vec![]);
        {
            let cert = tree.nodes[node].cert.as_ref().unwrap();
            for &(o, p) in cert.law[action].as_ref().expect("the law of the action just followed").iter() {
                match tree.child(node, action, o).and_then(|c| tree.nodes[c].cert.as_ref()) {
                    Some(cc) => {
                        lows.push(p * cc.lo.unwrap());
                        highs.push(p * cc.hi.unwrap());
                    }
                    None => {
                        lows.push(cert.branch_lo(action, o));
                        highs.push(cert.branch_hi(action, o));
                    }
                }
            }
        }
        let n = &mut tree.nodes[node];
        let cert = n.cert.as_mut().unwrap();
        (cert.q_lo[action], cert.q_hi[action]) = tighten((cert.q_lo[action], cert.q_hi[action]), (reward + gamma * fsum(lows), reward + gamma * fsum(highs)), plan.gap)?;
        self.prune(plan, cert)?;
        self.close(plan, n)?;
        let cert = n.cert.as_ref().unwrap();
        for (&a, value) in n.action_values.iter_mut() {
            *value = min(max(*value, cert.q_lo[a]), cert.q_hi[a]);
        }
        Ok(())
    }

    // ------------------------------------------------------------ scoring

    /// `_Span(r_min, r_max, gamma, depth)`
    fn span(&self, agent: usize) -> (Vec<f64>, Vec<f64>) {
        let (r_min, r_max) = self.physics.reward_bounds(agent);
        let (mut lo, mut hi) = (vec![0.0], vec![0.0]);
        for _ in 0..self.depth {
            lo.push(r_min + self.gamma * min(0.0, *lo.last().unwrap()));
            hi.push(r_max + self.gamma * max(0.0, *hi.last().unwrap()));
        }
        (lo, hi)
    }

    /// `score_tree(root, model, depth, ..., bounds=True, frontier, scoring="pw")`
    fn score_tree(&mut self, plan: &Plan, tree: &Tree, model: &Rc<Model>) -> Result<Scores, Error> {
        let span = self.span(plan.agent);
        let mut tally = Tally { heuristic_branches: 0, heuristic_mass: vec![] };
        let (values, exact, mut intervals) = self.action_values(plan, tree, 0, model, self.depth, &span, &mut tally)?;
        if self.depth > 1 {
            let rewards = self.expected_rewards(model)?;
            for a in 0..plan.n {
                if !intervals.contains_key(&a) {
                    let i = self.untried_interval(plan, tree, 0, model, self.depth, a, rewards[a], &span)?;
                    intervals.insert(a, i);
                }
            }
        }
        Ok(Scores { values, exact, bounds: intervals, rounding: plan.rounding, heuristic_branches: tally.heuristic_branches, heuristic_mass: fsum(tally.heuristic_mass) })
    }

    #[allow(clippy::too_many_arguments)]
    fn untried_interval(&mut self, plan: &Plan, tree: &Tree, node: usize, model: &Rc<Model>, remaining: usize, action: usize, reward: f64, span: &(Vec<f64>, Vec<f64>)) -> Result<(f64, f64), Error> {
        let mut interval = (reward + self.gamma * min(0.0, span.0[remaining - 1]), reward + self.gamma * max(0.0, span.1[remaining - 1]));
        let nb = self.node_bounds(model, remaining)?;
        interval = tighten(interval, (nb.q_lo[action], nb.q_hi[action]), plan.gap)?;
        if let Some(cert) = &tree.nodes[node].cert
            && cert.expanded
        {
            interval = tighten((cert.q_lo[action], cert.q_hi[action]), interval, plan.gap)?;
        }
        Ok(interval)
    }

    /// `_value(node, model, remaining, ctx)`: (V*(h), exact, interval).
    fn value(&mut self, plan: &Plan, tree: &Tree, node: usize, model: &Rc<Model>, remaining: usize, span: &(Vec<f64>, Vec<f64>), tally: &mut Tally) -> Result<(f64, bool, (f64, f64)), Error> {
        if remaining == 1 {
            let v = pmax(self.expected_rewards(model)?.iter().copied());
            return Ok((v, true, (v, v)));
        }
        let n = &tree.nodes[node];
        if let Some(cert) = &n.cert
            && cert.solved
        {
            // Closed is not yet exact: the value is exact only if rounding explains the width.
            let (lo, hi) = (cert.lo.unwrap(), cert.hi.unwrap());
            return Ok((lo, hi - lo <= plan.rounding, (lo, hi)));
        }
        if n.action_values.is_empty() {
            let rollout = n.rollout_value.expect("History node has neither action nor rollout estimates");
            let mut interval = (span.0[remaining], span.1[remaining]);
            let nb = self.node_bounds(model, remaining)?;
            interval = tighten(interval, (pmax(nb.q_lo.iter().copied()), pmax(nb.q_hi.iter().copied())), plan.gap)?;
            if let Some(cert) = &n.cert
                && let Some(lo) = cert.lo
            {
                interval = tighten((lo, cert.hi.unwrap()), interval, plan.gap)?;
            }
            let value = min(max(rollout, interval.0), interval.1);
            return Ok((value, false, interval));
        }
        let (values, exact, intervals) = self.action_values(plan, tree, node, model, remaining, span, tally)?;
        let mut lows: Vec<f64> = intervals.values().map(|i| i.0).collect();
        let mut highs: Vec<f64> = intervals.values().map(|i| i.1).collect();
        let rewards = self.expected_rewards(model)?;
        for a in 0..plan.n {
            if !intervals.contains_key(&a) {
                let i = self.untried_interval(plan, tree, node, model, remaining, a, rewards[a], span)?;
                lows.push(i.0);
                highs.push(i.1);
            }
        }
        let mut interval = (pmax(lows), pmax(highs));
        if let Some(cert) = &tree.nodes[node].cert
            && let Some(lo) = cert.lo
        {
            interval = tighten((lo, cert.hi.unwrap()), interval, plan.gap)?;
        }
        Ok((pmax(values.values().copied()), exact, interval))
    }

    /// `_action_values(node, model, remaining, ctx)` with probability-weighted scoring.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn action_values(&mut self, plan: &Plan, tree: &Tree, node: usize, model: &Rc<Model>, remaining: usize, span: &(Vec<f64>, Vec<f64>), tally: &mut Tally) -> Result<(IndexMap<usize, f64>, bool, IndexMap<usize, (f64, f64)>), Error> {
        let rewards = self.expected_rewards(model)?;
        if remaining == 1 {
            let values: IndexMap<usize, f64> = rewards.iter().copied().enumerate().collect();
            let intervals = rewards.iter().map(|&r| (r, r)).enumerate().collect();
            return Ok((values, true, intervals));
        }
        let gamma = self.gamma;
        let n = &tree.nodes[node];
        let mut exact = n.action_values.len() == plan.n;
        let nb = if remaining > 2 { Some(self.node_bounds(model, remaining)?) } else { None };
        // `_Ctx.closed_values`: the actions whose value the tables of a level-0 opponent already give.
        let mut closed: FxHashMap<usize, f64> = FxHashMap::default();
        if remaining == 2 && self.frontier[plan.agent].level0.is_some() {
            let nb = self.node_bounds(model, remaining)?;
            closed = (0..plan.n).filter(|&a| nb.q_lo[a] == nb.q_hi[a]).map(|a| (a, nb.q_lo[a])).collect();
        }
        let (mut values, mut intervals) = (IndexMap::new(), IndexMap::new());
        let evaluated: Vec<usize> = n.action_values.keys().copied().collect();
        for action in evaluated {
            if gamma == 0.0 || closed.contains_key(&action) {
                let value = closed.get(&action).copied().unwrap_or(rewards[action]);
                values.insert(action, value);
                intervals.insert(action, (value, value));
                continue;
            }
            let law = self.continuation_law(model, action)?;
            let missing = remaining > 2 && law.iter().any(|&(o, _)| tree.child(node, action, o).is_none());
            let (mut terms, mut lows, mut highs) = (vec![], vec![], vec![]);
            for &(o, p) in law.iter() {
                let child = tree.child(node, action, o);
                if missing && child.is_none() {
                    let nb = nb.as_ref().unwrap();
                    let (branch_lo, branch_hi) = nb.branch(action, o);
                    let lo = max(p * span.0[remaining - 1], branch_lo);
                    let hi = min(p * span.1[remaining - 1], branch_hi);
                    lows.push(lo);
                    highs.push(hi);
                    terms.push(lo);
                    tally.heuristic_branches += 1;
                    tally.heuristic_mass.push(p);
                    exact = false;
                    continue;
                }
                if remaining > 2
                    && let Some(c) = child
                    && let Some(cc) = &tree.nodes[c].cert
                    && !cc.expanded
                {
                    // `_frontier_child`
                    let interval = tighten((cc.lo.unwrap(), cc.hi.unwrap()), (span.0[remaining - 1], span.1[remaining - 1]), plan.gap)?;
                    let rollout = tree.nodes[c].rollout_value.expect("a frontier's estimate");
                    let value = min(max(rollout, interval.0), interval.1);
                    terms.push(p * value);
                    exact = false;
                    lows.push(p * interval.0);
                    highs.push(p * interval.1);
                    continue;
                }
                let following = self.successor(model, action, o)?;
                let (child_value, child_exact, child_interval) = if remaining == 2 {
                    let v = pmax(self.expected_rewards(&following)?.iter().copied());
                    (v, true, (v, v))
                } else {
                    self.value(plan, tree, child.unwrap(), &following, remaining - 1, span, tally)?
                };
                terms.push(p * child_value);
                exact = exact && child_exact;
                lows.push(p * child_interval.0);
                highs.push(p * child_interval.1);
            }
            let mut interval = (rewards[action] + gamma * fsum(lows), rewards[action] + gamma * fsum(highs));
            if let Some(cert) = &tree.nodes[node].cert
                && cert.expanded
            {
                interval = tighten((cert.q_lo[action], cert.q_hi[action]), interval, plan.gap)?;
            }
            intervals.insert(action, interval);
            let value = rewards[action] + gamma * fsum(terms);
            values.insert(action, min(max(value, interval.0), interval.1));
        }
        Ok((values, exact, intervals))
    }

    // ------------------------------------------------------------ deviation

    /// `deviation_bound(root, model, depth, ...)`: {a: Delta(a)}.
    fn deviation_bound(&mut self, plan: &Plan, tree: &Tree, root: usize, model: &Rc<Model>) -> Result<Vec<f64>, Error> {
        if self.grounded_level(model.frame.level) {
            return Ok(vec![0.0; plan.n]);
        }
        let b = model.belief.clone().unwrap();
        if b.mass.iter().all(|a| a.1.frame.level == 0) {
            return Ok(vec![0.0; plan.n]);
        }
        let (lo, hi) = self.span(plan.agent);
        let width: Vec<f64> = (0..=self.depth).map(|r| hi[r] - lo[r]).collect();
        let depth = self.depth;
        let base = width[depth] * self.d(model)?;
        let mut out = Vec::with_capacity(plan.n);
        for a in 0..plan.n {
            let extra = if depth > 1 { self.gamma * self.branch_sum(plan, tree, Some(root), model, a, depth, &width)? } else { 0.0 };
            out.push(min(width[depth], base + extra));
        }
        Ok(out)
    }

    fn d(&mut self, model: &Rc<Model>) -> Result<f64, Error> {
        let b = model.belief.clone().unwrap();
        let mut terms = Vec::new();
        for (state, opponent, mass) in b.mass.iter() {
            if self.physics.terminal(*state) {
                continue;
            }
            terms.push(mass * self.deviation(opponent)?);
        }
        Ok(fsum(terms))
    }

    fn expanded(tree: &Tree, node: Option<usize>) -> bool {
        match node {
            None => false,
            Some(n) => match &tree.nodes[n].cert {
                Some(c) => c.expanded,
                None => !tree.nodes[n].action_values.is_empty(),
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn branch_sum(&mut self, plan: &Plan, tree: &Tree, node: Option<usize>, model: &Rc<Model>, action: usize, r: usize, width: &[f64]) -> Result<f64, Error> {
        let law = self.continuation_law(model, action)?;
        let mut terms = Vec::new();
        for &(o, p) in law.iter() {
            let child = node.and_then(|n| tree.child(n, action, o));
            if r - 1 == 0 {
                continue;
            }
            if Self::expanded(tree, child) {
                let next = self.successor(model, action, o)?;
                terms.push(p * self.e(plan, tree, child, &next, r - 1, width)?);
            } else {
                terms.push(p * width[r - 1]);
            }
        }
        Ok(fsum(terms))
    }

    fn e(&mut self, plan: &Plan, tree: &Tree, node: Option<usize>, model: &Rc<Model>, r: usize, width: &[f64]) -> Result<f64, Error> {
        if r == 0 {
            return Ok(0.0);
        }
        let base = width[r] * self.d(model)?;
        if r == 1 || base >= width[r] {
            return Ok(min(width[r], base));
        }
        let mut sums = Vec::with_capacity(plan.n);
        for a in 0..plan.n {
            sums.push(self.branch_sum(plan, tree, node, model, a, r, width)?);
        }
        Ok(min(width[r], base + self.gamma * pmax(sums)))
    }

    // ------------------------------------------------------------ compression slack

    /// `compression_bound(root, model, depth, bank, successor, gamma)`: {a: c_H(a)}, the deterministic compression slack.
    ///
    /// c_1 = 0, c_r(h, a) = gamma * sum_o P(o, alive | b_h, a) [W_{r-1} eps_{hao} + max_a' c_{r-1}(hao, a')] over the children
    /// the tree expanded, and over every branch with two steps to go; eps is the mass a head-tail compression replaced.
    fn compression_bound(&mut self, plan: &Plan, tree: &Tree, root: usize, model: &Rc<Model>) -> Result<Vec<f64>, Error> {
        let n = self.expected_rewards(model)?.len();
        if self.filter.compress.is_none() || self.depth < 2 {
            return Ok(vec![0.0; n]);
        }
        if self.filter.head_tail.is_none() {
            return Err(Error::Other("ValueError: A compression bound needs exact beliefs or head-tail compression (it records its loss)".into()));
        }
        let (lo, hi) = self.span(plan.agent);
        let width: Vec<f64> = (0..=self.depth).map(|r| hi[r] - lo[r]).collect();
        let depth = self.depth;
        let mut out = Vec::with_capacity(n);
        for a in 0..n {
            out.push(self.slack(tree, Some(root), model, a, depth, &width, n)?);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn slack(&mut self, tree: &Tree, node: Option<usize>, model: &Rc<Model>, action: usize, r: usize, width: &[f64], n: usize) -> Result<f64, Error> {
        let Some(node) = node else { return Ok(0.0) };
        if r <= 1 {
            return Ok(0.0);
        }
        let law = self.continuation_law(model, action)?;
        let mut terms = Vec::new();
        for &(o, p) in law.iter() {
            let child = tree.child(node, action, o);
            if r == 2 {
                // With two steps to go every branch is valued from its own (compressed) belief, node of the tree or not.
                let following = self.successor(model, action, o)?;
                terms.push(p * width[1] * self.filter.loss(following.belief.as_ref().unwrap()));
                continue;
            }
            if !Self::expanded(tree, child) {
                continue;
            }
            let following = self.successor(model, action, o)?;
            let mut deeper: Option<f64> = None;
            for a in 0..n {
                let v = self.slack(tree, child, &following, a, r - 1, width, n)?;
                if deeper.is_none_or(|d| v > d) {
                    deeper = Some(v);
                }
            }
            let eps = self.filter.loss(following.belief.as_ref().unwrap());
            terms.push(p * (width[r - 1] * eps + deeper.unwrap_or(0.0)));
        }
        Ok(self.gamma * fsum(terms))
    }

    /// `BestResponseReference(physics, bank, GAMMA).q_values(model, horizon)`: i's own beliefs enumerated exactly, the
    /// opponents' laws and nested updates this bank's (branch budget 200,000).
    fn reference_q(&mut self, model: &Rc<Model>, horizon: usize) -> Result<Vec<f64>, Error> {
        let mut cache: FxHashMap<(u32, usize), Rc<[f64]>> = FxHashMap::default();
        self.reference_values(model, horizon, &mut cache).map(|q| q.to_vec())
    }

    fn reference_values(&mut self, model: &Rc<Model>, horizon: usize, cache: &mut FxHashMap<(u32, usize), Rc<[f64]>>) -> Result<Rc<[f64]>, Error> {
        if let Some(q) = cache.get(&(model.cid, horizon)) {
            return Ok(q.clone());
        }
        let physics = self.physics.clone();
        let n = physics.n_actions(model.frame.agent);
        let q: Rc<[f64]> = match horizon {
            0 => vec![0.0; n].into(),
            1 => crate::exact::immediate(self, &*physics, model)?.into(),
            _ => {
                let mut values = Vec::with_capacity(n);
                for action in 0..n {
                    let branches = crate::exact::branches(self, &*physics, model, action, 200_000, None)?;
                    let mut terms = Vec::with_capacity(branches.successors.len());
                    for (_, p, successor) in branches.successors.iter() {
                        let q = self.reference_values(successor, horizon - 1, cache)?;
                        terms.push(p * crate::exact::max_first(&q));
                    }
                    values.push(branches.reward + self.gamma * fsum(terms));
                }
                values.into()
            }
        };
        cache.insert((model.cid, horizon), q.clone());
        Ok(q)
    }
}

/// `HierarchyBuilder.build` with the bank's filter: i's model at its level.
fn build(bank: &Bank, physics: &Rc<dyn Physics>, level: usize) -> Result<Rc<Model>, Error> {
    let mut beliefs: FxHashMap<(usize, usize), Option<Rc<belief::Belief>>> = FxHashMap::default();
    fn create(bank: &Bank, who: usize, lvl: usize, physics: &Rc<dyn Physics>, beliefs: &mut FxHashMap<(usize, usize), Option<Rc<belief::Belief>>>) -> Result<(), Error> {
        if beliefs.contains_key(&(who, lvl)) {
            return Ok(());
        }
        if lvl == 0 {
            beliefs.insert((who, 0), None);
            return Ok(());
        }
        let other = 1 - who;
        for a in [who, other] {
            for lower in 0..lvl {
                create(bank, a, lower, physics, beliefs)?;
            }
        }
        let lower = lvl - 1;
        let opponent = belief::model(&belief::frame(other, lower, physics), beliefs[&(other, lower)].clone());
        let rows = physics.initial().iter().map(|&(s, p)| (s, opponent.clone(), p * 1.0 / 1.0)).collect();
        beliefs.insert((who, lvl), Some(bank.filter.initial_belief(rows)?));
        Ok(())
    }
    create(bank, 0, level, physics, &mut beliefs)?;
    Ok(belief::model(&belief::frame(0, level, physics), beliefs[&(0, level)].clone()))
}

const CERTIFIED: [(&str, &str); 9] = [
    ("frontier_bounds", "\"ifib-level0\""),
    ("scoring", "\"pw\""),
    ("exact_tail", "true"),
    ("prune", "true"),
    ("selection", "\"iemax\""),
    ("leaf_eval", "\"bound\""),
    ("lazy_expansion", "true"),
    ("outcome", "\"gap\""),
    ("root_rule", "\"open\""),
];

fn certified_json() -> Map<String, J> {
    CERTIFIED.iter().map(|(k, v)| (k.to_string(), serde_json::from_str(v).unwrap())).collect()
}

/// `policy.decision_policy(scores)`: (the law of a real decision, settled).
fn decision_policy(scores: &Scores) -> Result<(Vec<(usize, f64)>, bool), Error> {
    let bounds: Vec<(usize, (f64, f64))> = scores.bounds.iter().map(|(&a, &b)| (a, b)).collect();
    let (policy, settled, _) = plausible_policy(&bounds, TIE_TOLERANCE, scores.rounding)?;
    if settled {
        return Ok((policy, true));
    }
    let values: Vec<(usize, f64)> = scores.values.iter().map(|(&a, &v)| (a, v)).collect();
    Ok((greedy_policy(&values, if scores.exact { TIE_TOLERANCE } else { 0.0 }), false))
}

/// A live planner for i: the bank and i's model.
pub struct Planner {
    pub bank: Bank,
    pub model: Rc<Model>,
    /// `_root_searches`: (simulations, reason) of every search of a real decision since the last `take_searches`.
    root_searches: Vec<(usize, &'static str)>,
}

impl Planner {
    pub fn new(physics: Rc<dyn Physics>, level: usize, horizon: usize, budget: usize, modeled: usize, particles: usize, seed: i64, head_tail: bool) -> Result<Planner, String> {
        let cap = if modeled > 0 { modeled } else { budget };
        let mut filter = if particles > 0 { FilterState::compressed(particles, seed, None) } else { FilterState::exact(crate::exact::REFERENCE_BRANCHES) };
        if head_tail {
            filter = filter.with_head_tail();
        }
        let own = Config { simulations: budget, modeled_simulations: cap, pilot: None };
        let lower = Config { simulations: cap, modeled_simulations: cap, pilot: Some(50.min(cap)) };
        let bank = Bank::new(physics.clone(), horizon, filter, own, lower, (0, level));
        let model = build(&bank, &physics, level).map_err(|e| e.to_string())?;
        Ok(Planner { bank, model, root_searches: Vec::new() })
    }

    /// `take_searches()`: {"root": [[simulations, reason], ...], "modeled": [...], "solves": n}.
    pub fn take_searches(&mut self) -> J {
        #[cfg(test)]
        crate::tests::event("searches taken");
        let root = std::mem::take(&mut self.root_searches);
        let (modeled, solves) = self.bank.take_searches();
        serde_json::json!({"root": root.into_iter().map(|(s, r)| serde_json::json!([s, r])).collect::<Vec<_>>(), "modeled": modeled, "solves": solves})
    }

    /// `update_root`: the update repeated while it finds a newly unresolved level below a solution it used.
    pub fn update(&mut self, action: usize, observation: u32) -> Result<(), Error> {
        loop {
            let p = belief::update(&mut self.bank, &self.model, action, observation, Some(false))?;
            if !self.bank.charge_unresolved() {
                self.model = belief::model(&self.model.frame, Some(p.belief));
                return Ok(());
            }
        }
    }

    /// `policy_for(model)` of i's own planner: (policy, scores, the tree's deviation bound).
    pub fn decide(&mut self) -> Result<(Vec<(usize, f64)>, bool, Scores, Tree), Error> {
        let model = self.model.clone();
        let b = model.belief.clone().unwrap();
        if b.mass.iter().any(|a| self.bank.physics.terminal(a.0)) {
            return Err(Error::Other("ValueError: Condition on public continuation before requesting a policy".into()));
        }
        let plan = self.bank.plan(0);
        let (scores, tree) = loop {
            let mut tree = Tree::new(model.clone());
            let scores = self.bank.grow(&plan, &mut tree, self.bank.own.simulations)?;
            // `_count_root`
            let (_, settled) = decision_policy(&scores)?;
            let bounds: Vec<(usize, (f64, f64))> = scores.bounds.iter().map(|(&a, &b)| (a, b)).collect();
            let reason = self.bank.stop_reason(&plan, &tree, self.bank.own.simulations, settled, &bounds, &bounds)?;
            self.root_searches.push((tree.runs, reason));
            if !self.bank.charge_unresolved() {
                break (scores, tree);
            }
        };
        let (policy, settled) = decision_policy(&scores)?;
        Ok((policy, settled, scores, tree))
    }
}

/// The flags this port supports for our planner: `--profile certified` and nothing that changes it.
pub fn check_flags(args: &Args) -> Result<(), String> {
    let changed = ["profile-off", "ladder", "count-work", "modeled-exact", "selection", "outcome", "root-rule", "modeled-resolve", "search-particles"];
    if args.str_or("profile", "") != "certified"
        || changed.iter().any(|f| args.has(f))
        || !matches!(args.str_or("compression", "stratified").as_ref(), "stratified" | "head-tail")
        || args.int("modeled-pilot", 50) != 50
    {
        return Err("unimplemented: our planner other than --profile certified".into());
    }
    Ok(())
}

/// `decide` with `--planner mcts --profile certified`.
pub fn decide(problem: &Problem, args: &Args) -> Result<Map<String, J>, String> {
    check_flags(args)?;
    if problem.json.contains_key("q_shared") {
        return Err("unimplemented: q_shared rows for our planner".into());
    }
    let wide = match problem.json.get("prior") {
        None | Some(J::Null) => None,
        Some(p) => {
            if p["kind"] != "wide" || problem.level != 2 {
                return Err(format!("ValueError: Unknown prior {p}"));
            }
            Some((p["M"].as_u64().unwrap() as usize, p.get("w0").and_then(J::as_f64).unwrap_or(0.0)))
        }
    };
    if let Some((m_count, w0)) = wide {
        let exact = belief::from_rows(crate::exact::prior_rows(&problem.physics, m_count, w0)).map_err(|e| e.to_string())?;
        if Some(&*belief::digest_of(&exact)) != problem.json["prior_digest"].as_str() {
            return Err("ValueError: The rebuilt wide prior does not match the problem's prior digest".into());
        }
    }
    let budget = args.int("budget", 0);
    let seed = args.int("seed", 0);
    let modeled = args.int("modeled", 0);
    let particles = args.int("particles", 0);
    let physics = problem.physics.clone();
    let mut row = row_head(problem, "mcts", budget, seed, modeled, particles);
    if let Some(p) = problem.json.get("prior").filter(|p| !p.is_null()) {
        row.insert("prior".into(), p.clone());
    }
    row.insert("certified".into(), J::Object(certified_json()));
    let head_tail = args.str_or("compression", "stratified") == "head-tail";
    if head_tail {
        if particles == 0 {
            return Err("ValueError: Head-tail compression is an I-POMCP arm with particles".into());
        }
        row.insert("compression".into(), J::from("head-tail"));
    }
    let mut modeled_options = Map::new();
    let cap = if modeled > 0 { modeled } else { budget };
    modeled_options.insert("modeled_resolution".into(), J::from(format!("ModeledResolution(pilot={}, rel_width=0.0, tie=1e-09)", 50.min(cap))));
    modeled_options.insert("modeled_prediction".into(), J::from("plausible"));
    modeled_options.extend(certified_json());
    row.insert("modeled_options".into(), J::Object(modeled_options));
    // `--planner-cache`: the size of the stores (memory against CPU, never a result), recorded only when not the default.
    let planner_cache = args.int("planner-cache", 4096);
    if planner_cache != 4096 {
        row.insert("planner_cache".into(), J::from(planner_cache));
    }
    let mut planner = Planner::new(physics.clone(), problem.level, problem.horizon, budget as usize, modeled as usize, particles as usize, seed, head_tail)?;
    if let Some((m_count, w0)) = wide {
        let rows = crate::exact::prior_rows(&physics, m_count, w0);
        let b = planner.bank.filter.initial_belief(rows).map_err(|e| e.to_string())?;
        planner.model = belief::model(&planner.model.frame, Some(b));
    }
    let cold = args.has("cold");
    if cold {
        row.insert("cold".into(), J::Bool(true));
    }
    // The phases of the row's `searches`: "updates" (the replay), then "decision".
    let mut searches = Map::new();
    let failure = |row: &mut Map<String, J>, e: Error, phase: &str, started: f64, planner: &mut Planner, mut searches: Map<String, J>| -> Result<Map<String, J>, String> {
        let elapsed = cpu_seconds() - started;
        match e {
            Error::Unsupported(text) => {
                row.insert("failure".into(), J::from(text));
                row.insert("loss".into(), J::Null);
                row.insert("failed_in".into(), J::from(phase));
                row.insert("failed_cpu_seconds".into(), J::from(elapsed));
                searches.insert(phase.into(), planner.take_searches());
                row.insert("searches".into(), J::Object(searches));
                Ok(row.clone())
            }
            other => Err(other.to_string()),
        }
    };
    let started = cpu_seconds();
    for &(a, o) in &problem.history {
        if let Err(e) = planner.update(a, o) {
            return failure(&mut row, e, "updates", started, &mut planner, searches);
        }
    }
    searches.insert("updates".into(), planner.take_searches());
    if cold {
        planner.bank.forget();
    }
    let started = cpu_seconds();
    let (policy, settled, scores, tree) = match planner.decide() {
        Ok(x) => x,
        Err(e) => return failure(&mut row, e, "decision", started, &mut planner, searches),
    };
    let cpu = cpu_seconds() - started;
    searches.insert("decision".into(), planner.take_searches());
    if std::env::var_os("IPOMCP_MEMSTATS").is_some() {
        let b = &planner.bank;
        let f = &b.frontier;
        eprintln!(
            "store {:?} filter {:?} policies {} rewards {} laws {} kernels {} qbar {} alpha {} node_bounds {} tree_nodes {} states {}",
            belief::store_sizes(),
            b.filter.sizes(),
            b.policies.len(),
            b.rewards.len(),
            b.laws.len(),
            f[0].kernels.len() + f[1].kernels.len(),
            f[0].qbar.len() + f[1].qbar.len(),
            f[0].alpha.len() + f[1].alpha.len(),
            f[0].nodes.len() + f[1].nodes.len(),
            tree.nodes.len(),
            physics.states_known()
        );
    }
    let p = &*physics;
    row.insert("loss".into(), loss(p, &policy, &problem.q));
    row.insert("policy".into(), action_map(p, &policy));
    let values: Vec<(usize, f64)> = scores.values.iter().map(|(&a, &v)| (a, v)).collect();
    row.insert("values".into(), action_map(p, &values));
    row.insert("cpu_seconds".into(), J::from(cpu));
    row.insert("root_support".into(), J::from(planner.model.belief.as_ref().unwrap().mass.len()));
    row.insert("exact_root".into(), J::Bool(scores.exact));
    row.insert("settled".into(), J::Bool(settled));
    let pair = |b: (f64, f64)| J::Array(vec![J::from(b.0), J::from(b.1)]);
    let names = |a: usize| p.action_name(0, a).to_string();
    row.insert("bounds".into(), J::Object(scores.bounds.iter().map(|(&a, &b)| (names(a), pair(b))).collect()));
    row.insert("bound_width".into(), J::from(pmax(scores.bounds.values().map(|b| b.1 - b.0))));
    row.insert("rounding".into(), J::from(scores.rounding));
    row.insert("heuristic_branches".into(), J::from(scores.heuristic_branches));
    row.insert("heuristic_mass".into(), J::from(scores.heuristic_mass));
    row.insert("searches".into(), J::Object(searches));
    let plan = planner.bank.plan(0);
    let model = planner.model.clone();
    if head_tail {
        // Outside the decision's try in Python as well: an error here ends the program.
        let slack = planner.bank.compression_bound(&plan, &tree, 0, &model).map_err(|e| e.to_string())?;
        row.insert("compression_slack".into(), J::Object(slack.iter().enumerate().map(|(a, &v)| (names(a), J::from(v))).collect()));
        row.insert("max_loss".into(), J::from(planner.bank.filter.max_loss()));
        let widened: Vec<(usize, (f64, f64))> = scores.bounds.iter().map(|(&a, &(lo, hi))| (a, (lo - slack[a], hi + slack[a]))).collect();
        row.insert("bounds_compression_widened".into(), J::Object(widened.iter().map(|&(a, b)| (names(a), pair(b))).collect()));
        // The searched model (this bank's opponent laws and nested filter) without compressing i's own belief below the root.
        let searched = planner.bank.reference_q(&model, problem.horizon).map_err(|e| e.to_string())?;
        row.insert("q_searched_uncompressed".into(), J::Object(searched.iter().enumerate().map(|(a, &v)| (names(a), J::from(v))).collect()));
        let within = |value: &dyn Fn(usize) -> f64| scores.bounds.iter().all(|(&a, &(lo, hi))| lo - slack[a] - 1e-9 <= value(a) && value(a) <= hi + slack[a] + 1e-9);
        row.insert("bounds_compression_widened_contain_searched".into(), J::Bool(within(&|a| searched[a])));
        if let Some(q) = &problem.q {
            let value = |a: usize| q.iter().find(|(k, _)| k == p.action_name(0, a)).unwrap().1;
            row.insert("bounds_compression_widened_contain_reference".into(), J::Bool(within(&value)));
        }
    }
    // Outside the decision's try in Python: an error here ends the program.
    let deviation = planner.bank.deviation_bound(&plan, &tree, 0, &model).map_err(|e| e.to_string())?;
    // In the order of `bounds` (evaluated actions, then untried), as Python builds the dict from bounds.items().
    let widened: Vec<(usize, (f64, f64))> = scores.bounds.iter().map(|(&a, &(lo, hi))| (a, (lo - deviation[a], hi + deviation[a]))).collect();
    row.insert("deviation".into(), J::Object(deviation.iter().enumerate().map(|(a, &d)| (names(a), J::from(d))).collect()));
    row.insert("bounds_widened".into(), J::Object(widened.iter().map(|&(a, b)| (names(a), pair(b))).collect()));
    row.insert("model_certified".into(), J::Bool(planner.bank.unresolved.is_empty()));
    row.insert("unresolved_levels".into(), J::Array(planner.bank.unresolved.iter().map(|&l| J::from(l)).collect()));
    if let Some(q) = &problem.q {
        let value = |a: usize| q.iter().find(|(k, _)| k == p.action_name(0, a)).unwrap().1;
        let contains = |bounds: &[(usize, (f64, f64))]| bounds.iter().all(|&(a, b)| b.0 - 1e-9 <= value(a) && value(a) <= b.1 + 1e-9);
        row.insert("bounds_widened_contain_reference".into(), J::Bool(contains(&widened)));
        let bounds: Vec<(usize, (f64, f64))> = scores.bounds.iter().map(|(&a, &b)| (a, b)).collect();
        row.insert("bounds_contain_reference".into(), J::Bool(contains(&bounds)));
    }
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::make_physics;
    use crate::tests::{rows_asked, start_counting};

    /// The bounds as the program formed them before: every kernel with its successors, a zero for each of them after the last step, and a
    /// successor's row looked up anew for every action. Nothing but the rows is kept.
    struct Before {
        physics: Rc<dyn Physics>,
        agent: usize,
        /// (upper, r, state, known): the row.
        rows: FxHashMap<(bool, usize, u32, bool), Vec<f64>>,
    }

    /// R-bar, the alive successors, and those of each observation.
    type Whole = (f64, Vec<(u32, f64)>, IndexMap<u32, Vec<(u32, f64)>>);

    impl Before {
        fn kernel(&self, state: u32, action: usize, other_action: usize) -> Whole {
            let (physics, me) = (&self.physics, self.agent);
            if other_action == LEVEL0 {
                let n = physics.n_actions(1 - me);
                let parts: Vec<Whole> = (0..n).map(|a| self.kernel(state, action, a)).collect();
                let average = |lists: Vec<&Vec<(u32, f64)>>| {
                    let mut terms: IndexMap<u32, Vec<f64>> = IndexMap::new();
                    lists.into_iter().flatten().for_each(|&(s, mass)| terms.entry(s).or_default().push(1.0 / n as f64 * mass));
                    terms.into_iter().map(|(s, terms)| (s, fsum(terms))).collect::<Vec<_>>()
                };
                let seen: BTreeSet<u32> = parts.iter().flat_map(|p| p.2.keys().copied()).collect();
                let groups = seen.into_iter().map(|o| (o, average(parts.iter().filter_map(|p| p.2.get(&o)).collect()))).collect();
                return (fsum(parts.iter().map(|p| 1.0 / n as f64 * p.0)), average(parts.iter().map(|p| &p.1).collect()), groups);
            }
            let mut joint = [0; 2];
            joint[me] = action;
            joint[1 - me] = other_action;
            let law = physics.transition(state, joint);
            let (mut alive, mut groups) = (Vec::new(), IndexMap::new());
            for t in law.iter().filter(|t| !physics.terminal(t.to)) {
                alive.push((t.to, t.p));
                for &(o, likelihood) in physics.observe(t.to, joint, me).iter() {
                    groups.entry(o).or_insert_with(Vec::new).push((t.to, t.p * likelihood));
                }
            }
            (fsum(law.iter().map(|t| t.p * t.r[me])), alive, groups)
        }

        fn row(&mut self, upper: bool, r: usize, state: u32, known: bool) -> Vec<f64> {
            let n = self.physics.n_actions(self.agent);
            if r == 0 {
                return vec![0.0; n];
            }
            if let Some(row) = self.rows.get(&(upper, r, state, known)) {
                return row.clone();
            }
            let laws: Vec<usize> = if known { vec![LEVEL0] } else { (0..self.physics.n_actions(1 - self.agent)).collect() };
            let mut row = Vec::new();
            for action in 0..n {
                let mut best = if upper { f64::NEG_INFINITY } else { f64::INFINITY };
                for &other_action in &laws {
                    let (reward, alive, groups) = self.kernel(state, action, other_action);
                    let mut after = |rows: &[(u32, f64)], k: usize| fsum(rows.iter().map(|&(s, w)| w * self.row(upper, r - 1, s, known)[k]).collect::<Vec<_>>());
                    if upper {
                        let sums: Vec<f64> = groups.values().map(|rows| pmax((0..n).map(|k| after(rows, k)).collect::<Vec<_>>())).collect();
                        best = max(best, reward + GAMMA * fsum(sums));
                    } else {
                        best = min(best, reward + GAMMA * after(&alive, action));
                    }
                }
                row.push(best);
            }
            self.rows.insert((upper, r, state, known), row.clone());
            row
        }

        /// `node_bounds` of a belief: per action q_lo, q_hi and the branches by observation; and how many successors all branches have together.
        /// `None` where a search of the other agent's model loses its belief.
        #[allow(clippy::type_complexity)]
        fn node(&mut self, bank: &mut Bank, model: &Rc<Model>, r: usize) -> Option<(Vec<(f64, f64, BTreeMap<u32, (f64, f64)>)>, usize)> {
            let rewards = bank.expected_rewards(model).ok()?;
            let n = rewards.len();
            let mut weights: IndexMap<(u32, usize), Vec<f64>> = IndexMap::new();
            for (state, opponent, mass) in model.belief.as_ref().unwrap().mass.iter().filter(|a| !self.physics.terminal(a.0)) {
                if opponent.frame.level == 0 {
                    weights.entry((*state, LEVEL0)).or_default().push(*mass);
                    continue;
                }
                for &(other_action, probability) in belief::action_distribution(bank, opponent).ok()?.iter() {
                    weights.entry((*state, other_action)).or_default().push(mass * probability);
                }
            }
            let (mut out, mut successors) = (Vec::new(), 0);
            for (action, reward) in rewards.iter().enumerate() {
                let mut mu: IndexMap<u32, IndexMap<(u32, bool), Vec<f64>>> = IndexMap::new();
                for (&(state, other_action), weight) in &weights {
                    let weight = fsum(weight.iter().copied());
                    for (o, rows) in self.kernel(state, action, other_action).2 {
                        for (s, mass) in rows {
                            mu.entry(o).or_default().entry((s, other_action == LEVEL0)).or_default().push(weight * mass);
                        }
                    }
                }
                let mut branches = BTreeMap::new();
                for (o, posterior) in mu {
                    let posterior: Vec<((u32, bool), f64)> = posterior.into_iter().map(|(s, terms)| (s, fsum(terms))).collect();
                    let mut best = |upper| pmax((0..n).map(|k| fsum(posterior.iter().map(|&((s, known), p)| p * self.row(upper, r - 1, s, known)[k]).collect::<Vec<_>>())).collect::<Vec<_>>());
                    branches.insert(o, (best(false), best(true)));
                    successors += posterior.len();
                }
                let sum = |upper: bool| reward + GAMMA * fsum(branches.values().map(|b| if upper { b.1 } else { b.0 }));
                out.push((sum(false), sum(true), branches.clone()));
            }
            Some((out, successors))
        }
    }

    fn bits(row: &[f64]) -> Vec<u64> {
        row.iter().map(|x| x.to_bits()).collect()
    }

    const DOMAINS: [&str; 5] = ["tiger-joint", "uav", "wumpus3", "rc-cap4", "pe-r2-c35"];

    /// The states that an agent can meet within two steps, at most COUNT of them.
    fn some_states(physics: &dyn Physics, count: usize) -> Vec<u32> {
        let mut states: Vec<u32> = physics.initial().iter().map(|s| s.0).collect();
        for next in 0.. {
            if next >= states.len() || states.len() >= count {
                break;
            }
            for (a, b) in (0..physics.n_actions(0)).flat_map(|a| (0..physics.n_actions(1)).map(move |b| (a, b))) {
                for t in physics.transition(states[next], [a, b]).iter() {
                    if !physics.terminal(t.to) && !states.contains(&t.to) {
                        states.push(t.to);
                    }
                }
            }
        }
        states.truncate(count);
        states
    }

    /// The tables and the bounds of a belief are those of before, and each row that they are made of is looked up once, not once for every action.
    #[test]
    fn a_row_is_looked_up_once_for_all_actions() {
        for domain in DOMAINS {
            belief::reset();
            let physics = make_physics(domain).unwrap();
            let states = some_states(&*physics, 12);
            let (mut rows, mut beliefs) = (0, 0);
            for (level, particles) in [(1, 0), (2, 16), (3, 16)] {
                let mut planner = Planner::new(physics.clone(), level, 3, 100, 40, particles, 5, false).unwrap();
                let (model, bank) = (planner.model.clone(), &mut planner.bank);
                // The tables, for either agent.
                for agent in 0..2 {
                    let mut before = Before { physics: physics.clone(), agent, rows: FxHashMap::default() };
                    let f = &mut bank.frontier[agent];
                    for (r, &s, known) in (2..4).flat_map(|r| states.iter().flat_map(move |s| [(r, s, false), (r, s, true)])) {
                        let laws = f.laws(&*physics, known);
                        let successors: usize = (0..physics.n_actions(agent)).flat_map(|a| laws.iter().map(move |&b| (a, b))).map(|(a, b)| before.kernel(s, a, b).2.values().map(Vec::len).sum::<usize>()).sum();
                        start_counting();
                        let upper = f.qbar(&*physics, GAMMA, r, s, known);
                        // With two steps to go, none of these rows is stored yet, and the rows below look nothing up.
                        assert!(r > 2 || rows_asked() == 1 + successors, "{domain}, agent {agent}, state {s}, {known}: {} rows looked up, {successors} successors", rows_asked());
                        assert_eq!(bits(&upper), bits(&before.row(true, r, s, known)), "{domain}, agent {agent}, state {s}, {known}, r = {r}");
                        assert_eq!(bits(&f.alpha_lo(&*physics, GAMMA, r, s, known)), bits(&before.row(false, r, s, known)), "{domain}, agent {agent}, state {s}, {known}, r = {r}");
                        rows += 2;
                    }
                }
                // The bounds of i's first belief and of those after one step.
                let mut before = Before { physics: physics.clone(), agent: 0, rows: FxHashMap::default() };
                let mut models = vec![model.clone()];
                for (action, &o) in physics.all_observations(0).iter().enumerate().map(|(k, o)| (k % physics.n_actions(0), o)).take(40) {
                    models.extend(bank.successor(&model, action, o).ok());
                }
                for model in models.iter().filter(|m| m.belief.as_ref().unwrap().mass.iter().all(|a| !physics.terminal(a.0))) {
                    for r in 2..4 {
                        // First, since it asks for the policies of the other agent's models, whose searches look rows up too.
                        let Some((expected, successors)) = before.node(bank, model, r) else { continue };
                        bank.frontier[0].nodes.clear();
                        start_counting();
                        let nb = bank.node_bounds(model, r).unwrap();
                        if r == 2 {
                            assert_eq!(rows_asked(), 2 * successors, "{domain}, level {level}: rows looked up");
                        }
                        for (action, (lo, hi, branches)) in expected.into_iter().enumerate() {
                            assert_eq!([nb.q_lo[action], nb.q_hi[action]].map(f64::to_bits), [lo, hi].map(f64::to_bits), "{domain}, level {level}, r = {r}, action {action}");
                            let found: BTreeMap<u32, (f64, f64)> = nb.branches[action].iter().map(|&(o, lo, hi)| (o, (lo, hi))).collect();
                            assert_eq!(found, branches, "{domain}, level {level}, r = {r}, action {action}");
                        }
                        beliefs += 1;
                    }
                }
            }
            println!("{domain}: {rows} rows and the bounds of {beliefs} beliefs are those of before");
            assert!(beliefs >= 6, "{domain}: {beliefs}");
        }
    }

    /// Both tables with one step to go hold the rewards that the whole kernels give, no kernel has made its successors for them, and a kernel whose
    /// R-bar was read first gives the same successors as a whole one.
    #[test]
    fn the_last_step_of_the_bounds_reads_the_reward_alone() {
        for domain in DOMAINS {
            belief::reset();
            let physics = make_physics(domain).unwrap();
            let states = some_states(&*physics, 40);
            let mut bank = Planner::new(physics.clone(), 2, 3, 100, 40, 0, 5, false).unwrap().bank;
            for agent in 0..2 {
                let mut before = Before { physics: physics.clone(), agent, rows: FxHashMap::default() };
                let f = &mut bank.frontier[agent];
                let mut apart = 0;
                for (&s, known) in states.iter().flat_map(|s| [(s, false), (s, true)]) {
                    let (upper, lower) = (f.qbar(&*physics, GAMMA, 1, s, known), f.alpha_lo(&*physics, GAMMA, 1, s, known));
                    assert_eq!(bits(&upper), bits(&before.row(true, 1, s, known)), "{domain}, agent {agent}, state {s}, {known}");
                    assert_eq!(bits(&lower), bits(&before.row(false, 1, s, known)), "{domain}, agent {agent}, state {s}, {known}");
                    apart += (upper != lower) as usize;
                }
                let kernels = f.kernels.len();
                assert!(kernels > 0 && f.kernels.values().all(|k| k.successors.get().is_none()), "{domain}: successors that nobody reads");
                for (&s, known) in states.iter().take(10).flat_map(|s| [(s, false), (s, true)]) {
                    let laws = f.laws(&*physics, known);
                    for (action, other_action) in (0..physics.n_actions(agent)).flat_map(|a| laws.iter().map(move |&b| (a, b))) {
                        let (reward, alive, groups) = before.kernel(s, action, other_action);
                        let k = f.kernel_with_successors(&*physics, s, action, other_action);
                        assert_eq!(k.reward.to_bits(), reward.to_bits());
                        assert_eq!(*k.successors().alive, *alive, "{domain}, agent {agent}, state {s}");
                        let made: BTreeMap<u32, Vec<(u32, f64)>> = k.successors().groups().map(|(o, rows)| (o, rows.to_vec())).collect();
                        assert_eq!(made, groups.into_iter().collect(), "{domain}, agent {agent}, state {s}");
                    }
                }
                println!("{domain}, agent {agent}: {} states, {kernels} kernels read for their reward alone, {apart} rows whose two bounds differ", states.len());
            }
        }
    }

    #[test]
    fn the_law_of_an_action_is_made_when_the_search_first_follows_it() {
        let mut never = 0;
        for (domain, level, particles) in [("tiger-joint", 3, 0), ("uav", 2, 0), ("uav", 2, 16), ("wumpus3", 2, 64), ("rc-cap4", 2, 0), ("pe-r2-c35", 2, 16)] {
            belief::reset();
            let mut planner = Planner::new(make_physics(domain).unwrap(), level, 4, 100, 40, particles, 5, false).unwrap();
            let (model, bank) = (planner.model.clone(), &mut planner.bank);
            let plan = bank.plan(0);
            let mut tree = Tree::new(model.clone());
            bank.expand(&plan, &mut tree, 0, &model, 4).unwrap();
            assert!(bank.laws.keys().all(|k| k.0 != model.cid), "{domain}: a law made by the expansion");
            for _ in 0..30 {
                if bank.resolved(&plan, &mut tree, 0).unwrap() {
                    break;
                }
                match bank.simulate(&plan, &mut tree, 0, 0, &model) {
                    Err(Error::Unsupported(_)) => break, // the belief is lost
                    done => done.unwrap(),
                };
                for (k, node) in tree.nodes.iter().enumerate() {
                    let made: Vec<usize> = node.cert.iter().flat_map(|c| c.law.iter().enumerate().filter(|(_, l)| l.is_some()).map(|(a, _)| a)).collect();
                    let followed: BTreeSet<usize> = tree.children.keys().filter(|c| c.0 == k).map(|c| c.1).collect();
                    assert_eq!(made, followed.into_iter().collect::<Vec<_>>(), "{domain}, N = {particles}, node {k}");
                }
            }
            let root = &tree.nodes[0].cert.as_ref().unwrap().law;
            println!("{domain}, N = {particles}: {} nodes; laws of the root's actions made: {} of {}", tree.nodes.len(), root.iter().flatten().count(), plan.n);
            never += root.iter().filter(|l| l.is_none()).count();
        }
        assert!(never > 0);
    }
}
