//! Our planner with `--profile certified` (`planning/`): certified search directed by its bounds (outcome rule "gap", root rule
//! "open", I-FIB frontier bounds, probability-weighted scoring, exact two-step tail, pruning), modeled levels resolved to their cap and
//! predicted by their plausible sets, the deviation bound, and the `decide` row.
//!
//! Under the gap rule the search draws nothing at random, so the search seed is never needed.

use std::collections::BTreeSet;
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


fn intersect(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (max(a.0, b.0), min(a.1, b.1))
}

/// `plausible_sets(bounds, tie)`: (certain & plausible, plausible), as flags per action.
fn plausible_sets(bounds: &[(f64, f64)], tie: f64) -> (Vec<bool>, Vec<bool>) {
    let m_lo = pmax(bounds.iter().map(|b| b.0));
    let m_hi = pmax(bounds.iter().map(|b| b.1));
    let tau_plus = tie * max(max(1.0, m_lo.abs()), m_hi.abs());
    let tau_minus = if m_lo <= 0.0 && 0.0 <= m_hi { tie } else { tie * max(1.0, min(m_lo.abs(), m_hi.abs())) };
    let plausible: Vec<bool> = bounds.iter().map(|b| b.1 >= m_lo - tau_plus).collect();
    let certain: Vec<bool> = bounds.iter().zip(&plausible).map(|(b, &p)| b.0 >= m_hi - tau_minus && p).collect();
    (certain, plausible)
}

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

/// `_kernel(state, action, other_action)`: R-bar, the alive successors, and per observation (in the order first met) its rows, as flat
/// arrays: observation k holds `rows[ends[k - 1]..ends[k]]`.
struct Kernel {
    reward: f64,
    alive: Box<[(u32, f64)]>,
    observations: Box<[u32]>,
    ends: Box<[u32]>,
    rows: Box<[(u32, f64)]>,
}

impl Kernel {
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
    kernels: FxHashMap<(u32, usize, usize), Rc<Kernel>>,
    qbar: FxHashMap<(usize, u32), Rc<[f64]>>,
    alpha: FxHashMap<(usize, u32), Rc<[f64]>>,
    nodes: FxHashMap<(u32, usize), Rc<NodeBounds>>,
}

impl Frontier {
    fn kernel(&mut self, physics: &dyn Physics, state: u32, action: usize, other_action: usize) -> Rc<Kernel> {
        if let Some(k) = self.kernels.get(&(state, action, other_action)) {
            return k.clone();
        }
        let mut joint = [0; 2];
        joint[self.agent] = action;
        joint[1 - self.agent] = other_action;
        let mut rewards = Vec::new();
        let mut alive = Vec::new();
        let mut by_observation: IndexMap<u32, Vec<(u32, f64)>> = IndexMap::new();
        for t in physics.transition(state, joint).iter() {
            rewards.push(t.p * t.r[self.agent]);
            if physics.terminal(t.to) {
                continue;
            }
            alive.push((t.to, t.p));
            for &(o, likelihood) in physics.observe(t.to, joint, self.agent).iter() {
                by_observation.entry(o).or_default().push((t.to, t.p * likelihood));
            }
        }
        let observations = by_observation.keys().copied().collect();
        let mut ends = Vec::with_capacity(by_observation.len());
        let mut rows = Vec::new();
        for group in by_observation.into_values() {
            rows.extend(group);
            ends.push(rows.len() as u32);
        }
        let k = Rc::new(Kernel {
            reward: fsum(rewards),
            alive: alive.into_boxed_slice(),
            observations,
            ends: ends.into_boxed_slice(),
            rows: rows.into_boxed_slice(),
        });
        self.kernels.insert((state, action, other_action), k.clone());
        k
    }

    fn qbar(&mut self, physics: &dyn Physics, gamma: f64, r: usize, state: u32) -> Rc<[f64]> {
        let n = physics.n_actions(self.agent);
        if r == 0 {
            return vec![0.0; n].into();
        }
        if let Some(q) = self.qbar.get(&(r, state)) {
            return q.clone();
        }
        let mut values = Vec::with_capacity(n);
        for action in 0..n {
            let mut best = f64::NEG_INFINITY;
            for other_action in 0..physics.n_actions(1 - self.agent) {
                let kernel = self.kernel(physics, state, action, other_action);
                let mut groups = Vec::with_capacity(kernel.observations.len());
                for (_, rows) in kernel.groups() {
                    let mut per_action = Vec::with_capacity(n);
                    for k in 0..n {
                        let mut terms = Vec::with_capacity(rows.len());
                        for &(s, w) in rows {
                            terms.push(w * self.qbar(physics, gamma, r - 1, s)[k]);
                        }
                        per_action.push(fsum(terms));
                    }
                    groups.push(pmax(per_action));
                }
                best = max(best, kernel.reward + gamma * fsum(groups));
            }
            values.push(best);
        }
        let q: Rc<[f64]> = values.into();
        self.qbar.insert((r, state), q.clone());
        q
    }

    fn alpha_lo(&mut self, physics: &dyn Physics, gamma: f64, r: usize, state: u32) -> Rc<[f64]> {
        let n = physics.n_actions(self.agent);
        if r == 0 {
            return vec![0.0; n].into();
        }
        if let Some(q) = self.alpha.get(&(r, state)) {
            return q.clone();
        }
        let mut values = Vec::with_capacity(n);
        for k in 0..n {
            let mut worst = f64::INFINITY;
            for other_action in 0..physics.n_actions(1 - self.agent) {
                let kernel = self.kernel(physics, state, k, other_action);
                let mut terms = Vec::with_capacity(kernel.alive.len());
                for &(s, t) in kernel.alive.iter() {
                    terms.push(t * self.alpha_lo(physics, gamma, r - 1, s)[k]);
                }
                worst = min(worst, kernel.reward + gamma * fsum(terms));
            }
            values.push(worst);
        }
        let q: Rc<[f64]> = values.into();
        self.alpha.insert((r, state), q.clone());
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
    law: Vec<Rc<[(u32, f64)]>>,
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
    simulations: usize,
}

impl Tree {
    fn new(model: Rc<Model>) -> Tree {
        Tree { nodes: vec![Node::default()], children: FxHashMap::default(), model, simulations: 0 }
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

}

/// `ChanceScores`
pub struct Scores {
    values: IndexMap<usize, f64>,
    exact: bool,
    bounds: Vec<(f64, f64)>,
    heuristic_branches: usize,
    heuristic_mass: f64,
}

struct Tally {
    heuristic_branches: usize,
    heuristic_mass: Vec<f64>,
}

impl Bank {
    fn new(physics: Rc<dyn Physics>, depth: usize, filter: FilterState, own: Config, lower: Config, top: (usize, usize)) -> Bank {
        let frontier = |agent| Frontier {
            agent,
            kernels: FxHashMap::default(),
            qbar: FxHashMap::default(),
            alpha: FxHashMap::default(),
            nodes: FxHashMap::default(),
        };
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
            rewards: FxHashMap::default(),
            laws: FxHashMap::default(),
            frontier: [frontier(0), frontier(1)],
        }
    }

    fn plan(&self, agent: usize) -> Plan {
        let (lo, hi) = self.physics.reward_bounds(agent);
        let (lo, hi) = (min(0.0, lo), max(0.0, hi));
        let steps: Vec<f64> = (0..self.depth).map(|step| pow(self.gamma, step as f64)).collect();
        let width = (hi - lo) * fsum(steps);
        Plan { agent, n: self.physics.n_actions(agent), epsilon: 1e-9 * width }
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
        let law: Rc<[(u32, f64)]> = terms.into_iter().map(|(o, w)| (o, fsum(w))).filter(|&(_, p)| p > 0.0).collect();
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
            for (state, opponent, mass) in b.mass.iter() {
                if physics.terminal(*state) {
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
                let mut mu: IndexMap<u32, IndexMap<u32, Vec<f64>>> = IndexMap::new();
                for &((state, other_action), weight) in &weights {
                    if weight == 0.0 {
                        continue;
                    }
                    let kernel = f.kernel(&*physics, state, action, other_action);
                    for (o, rows) in kernel.groups() {
                        let target = mu.entry(o).or_default();
                        for &(following, mass) in rows {
                            target.entry(following).or_default().push(weight * mass);
                        }
                    }
                }
                let mut rows: Vec<(u32, f64, f64)> = Vec::new();
                for (o, posterior) in mu {
                    let posterior: Vec<(u32, f64)> = posterior.into_iter().map(|(s, t)| (s, fsum(t))).collect();
                    if fsum(posterior.iter().map(|p| p.1)) <= 0.0 {
                        continue;
                    }
                    let mut hi_k = Vec::with_capacity(n);
                    let mut lo_k = Vec::with_capacity(n);
                    for k in 0..n {
                        let mut terms = Vec::with_capacity(posterior.len());
                        for &(s, p) in &posterior {
                            terms.push(p * f.qbar(&*physics, gamma, r - 1, s)[k]);
                        }
                        hi_k.push(fsum(terms));
                    }
                    for k in 0..n {
                        let mut terms = Vec::with_capacity(posterior.len());
                        for &(s, p) in &posterior {
                            terms.push(p * f.alpha_lo(&*physics, gamma, r - 1, s)[k]);
                        }
                        lo_k.push(fsum(terms));
                    }
                    rows.push((o, pmax(lo_k), pmax(hi_k)));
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
        let (policy, resolved, delta) = self.modeled_solution(model)?;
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
        if self.unresolved.iter().any(|&l| l < model.frame.level) {
            return Ok(1.0);
        }
        Ok(delta)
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
            let widened: Vec<(f64, f64)> = (0..plan.n).map(|a| (scores.bounds[a].0 - deviation[a], scores.bounds[a].1 + deviation[a])).collect();
            let (certain, plausible) = plausible_sets(&widened, TIE_TOLERANCE);
            let count = plausible.iter().filter(|&&p| p).count();
            let policy: Vec<(usize, f64)> = (0..plan.n).filter(|&a| plausible[a]).map(|a| (a, 1.0 / count as f64)).collect();
            let n_certain = certain.iter().filter(|&&c| c).count();
            let delta = 1.0 - (n_certain.max(1) as f64) / count as f64;
            let resolved = certain == plausible;
            if resolved || simulations == cap {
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
        for _ in tree.simulations..simulations {
            if self.resolved(plan, tree, 0) {
                break;
            }
            self.simulate(plan, tree, 0, 0, &model)?;
        }
        tree.simulations = simulations;
        self.score_tree(plan, tree, &model)
    }

    fn resolved(&self, plan: &Plan, tree: &Tree, node: usize) -> bool {
        let Some(cert) = &tree.nodes[node].cert else { return false };
        if !cert.expanded {
            return false;
        }
        let closed = (0..plan.n).filter(|&a| !cert.pruned[a]).all(|a| cert.q_hi[a] - cert.q_lo[a] <= plan.epsilon);
        if cert.solved && closed {
            return true;
        }
        let bounds: Vec<(f64, f64)> = (0..plan.n).map(|a| (cert.q_lo[a], cert.q_hi[a])).collect();
        let (certain, plausible) = plausible_sets(&bounds, TIE_TOLERANCE);
        certain == plausible
    }

    /// `_simulate_certified` (the gap rule).
    fn simulate(&mut self, plan: &Plan, tree: &mut Tree, node: usize, depth: usize, model: &Rc<Model>) -> Result<f64, Error> {
        let remaining = self.depth - depth;
        if tree.nodes[node].cert.as_ref().is_none_or(|c| !c.expanded) {
            self.expand(plan, tree, node, model, remaining)?;
        }
        let solved = tree.nodes[node].cert.as_ref().unwrap().solved;
        if solved && (depth > 0 || self.resolved(plan, tree, node)) {
            return Ok(tree.nodes[node].cert.as_ref().unwrap().lo.unwrap());
        }
        self.directed_step(plan, tree, node, depth, model)
    }

    fn directed_action(&self, plan: &Plan, cert: &Cert, depth: usize) -> usize {
        let width = |a: usize| cert.q_hi[a] - cert.q_lo[a];
        let mut candidates: Vec<usize> = (0..plan.n).filter(|&a| !cert.pruned[a]).collect();
        if depth == 0 {
            let bounds: Vec<(f64, f64)> = (0..plan.n).map(|a| (cert.q_lo[a], cert.q_hi[a])).collect();
            let (_, plausible) = plausible_sets(&bounds, TIE_TOLERANCE);
            let unsettled: Vec<usize> = (0..plan.n).filter(|&a| plausible[a] && width(a) > plan.epsilon).collect();
            if !unsettled.is_empty() {
                candidates = unsettled;
            }
        }
        let best = pmax(candidates.iter().map(|&a| cert.q_hi[a]));
        let tied: Vec<usize> = candidates.into_iter().filter(|&a| cert.q_hi[a] == best).collect();
        tied[argmax(tied.iter().map(|&a| width(a))).unwrap()]
    }

    fn directed_step(&mut self, plan: &Plan, tree: &mut Tree, node: usize, depth: usize, model: &Rc<Model>) -> Result<f64, Error> {
        let remaining = self.depth - depth;
        let action = self.directed_action(plan, tree.nodes[node].cert.as_ref().unwrap(), depth);
        let law = tree.nodes[node].cert.as_ref().unwrap().law[action].clone();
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
                self.simulate(plan, tree, child, depth + 1, &next_model)?;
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
            cert.lo = Some(value);
            cert.hi = Some(value);
            cert.solved = true;
            return Ok(());
        }
        let mut law = Vec::with_capacity(plan.n);
        for a in 0..plan.n {
            law.push(self.continuation_law(model, a)?);
        }
        tree.nodes[node].cert.as_mut().unwrap().law = law;
        self.prune(plan, tree.nodes[node].cert.as_mut().unwrap());
        if remaining == 2 {
            return self.exact_tail(plan, tree, node, model);
        }
        self.close(plan, &mut tree.nodes[node]);
        Ok(())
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
        cert.lo = Some(best);
        cert.hi = Some(best);
        cert.solved = true;
        Ok(())
    }

    /// `_prune` under the gap rule: actions the stop test no longer counts as possibly optimal.
    fn prune(&self, plan: &Plan, cert: &mut Cert) {
        let bounds: Vec<(f64, f64)> = (0..plan.n).map(|a| (cert.q_lo[a], cert.q_hi[a])).collect();
        let (_, plausible) = plausible_sets(&bounds, TIE_TOLERANCE);
        for a in 0..plan.n {
            if !plausible[a] {
                cert.pruned[a] = true;
            }
        }
    }

    /// `_close(node)`
    fn close(&self, plan: &Plan, node: &mut Node) {
        let cert = node.cert.as_mut().unwrap();
        let lo = pmax(cert.q_lo.iter().copied());
        let hi = pmax(cert.q_hi.iter().copied());
        cert.lo = Some(cert.lo.map_or(lo, |x| max(x, lo)));
        cert.hi = Some(cert.hi.map_or(hi, |x| min(x, hi)));
        if cert.hi.unwrap() - cert.lo.unwrap() <= plan.epsilon {
            cert.solved = true;
            for a in 0..plan.n {
                if !node.action_values.contains_key(&a) && cert.q_hi[a] - cert.q_lo[a] <= plan.epsilon {
                    node.action_values.insert(a, cert.q_lo[a]);
                }
            }
        }
    }

    /// `_refresh(node, model, action)`
    fn refresh(&mut self, plan: &Plan, tree: &mut Tree, node: usize, model: &Rc<Model>, action: usize) -> Result<(), Error> {
        let reward = self.expected_rewards(model)?[action];
        let gamma = self.gamma;
        let (mut lows, mut highs) = (vec![], vec![]);
        {
            let cert = tree.nodes[node].cert.as_ref().unwrap();
            for &(o, p) in cert.law[action].iter() {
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
        cert.q_lo[action] = max(cert.q_lo[action], reward + gamma * fsum(lows));
        cert.q_hi[action] = min(cert.q_hi[action], reward + gamma * fsum(highs));
        self.prune(plan, cert);
        self.close(plan, n);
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
                    let i = self.untried_interval(tree, 0, model, self.depth, a, rewards[a], &span)?;
                    intervals.insert(a, i);
                }
            }
        }
        let bounds = (0..plan.n).map(|a| intervals[&a]).collect();
        Ok(Scores { values, exact, bounds, heuristic_branches: tally.heuristic_branches, heuristic_mass: fsum(tally.heuristic_mass) })
    }

    #[allow(clippy::too_many_arguments)]
    fn untried_interval(&mut self, tree: &Tree, node: usize, model: &Rc<Model>, remaining: usize, action: usize, reward: f64, span: &(Vec<f64>, Vec<f64>)) -> Result<(f64, f64), Error> {
        let mut interval = (reward + self.gamma * min(0.0, span.0[remaining - 1]), reward + self.gamma * max(0.0, span.1[remaining - 1]));
        let nb = self.node_bounds(model, remaining)?;
        interval = intersect(interval, (nb.q_lo[action], nb.q_hi[action]));
        if let Some(cert) = &tree.nodes[node].cert
            && cert.expanded
        {
            interval = intersect(interval, (cert.q_lo[action], cert.q_hi[action]));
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
            return Ok((cert.lo.unwrap(), true, (cert.lo.unwrap(), cert.hi.unwrap())));
        }
        if n.action_values.is_empty() {
            let rollout = n.rollout_value.expect("History node has neither action nor rollout estimates");
            let mut interval = (span.0[remaining], span.1[remaining]);
            let nb = self.node_bounds(model, remaining)?;
            interval = intersect(interval, (pmax(nb.q_lo.iter().copied()), pmax(nb.q_hi.iter().copied())));
            if let Some(cert) = &n.cert
                && let Some(lo) = cert.lo
            {
                interval = intersect(interval, (lo, cert.hi.unwrap()));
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
                let i = self.untried_interval(tree, node, model, remaining, a, rewards[a], span)?;
                lows.push(i.0);
                highs.push(i.1);
            }
        }
        let mut interval = (pmax(lows), pmax(highs));
        if let Some(cert) = &tree.nodes[node].cert
            && let Some(lo) = cert.lo
        {
            interval = intersect(interval, (lo, cert.hi.unwrap()));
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
        let (mut values, mut intervals) = (IndexMap::new(), IndexMap::new());
        let evaluated: Vec<usize> = n.action_values.keys().copied().collect();
        for action in evaluated {
            if gamma == 0.0 {
                values.insert(action, rewards[action]);
                intervals.insert(action, (rewards[action], rewards[action]));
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
                    let interval = intersect((span.0[remaining - 1], span.1[remaining - 1]), (cc.lo.unwrap(), cc.hi.unwrap()));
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
                interval = intersect(interval, (cert.q_lo[action], cert.q_hi[action]));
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
        if self.unresolved.is_empty() {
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
    ("frontier_bounds", "\"ifib\""),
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

/// A live planner for i: the bank and i's model.
pub struct Planner {
    pub bank: Bank,
    pub model: Rc<Model>,
}

impl Planner {
    pub fn new(physics: Rc<dyn Physics>, level: usize, horizon: usize, budget: usize, modeled: usize, particles: usize, seed: i64) -> Result<Planner, String> {
        let cap = if modeled > 0 { modeled } else { budget };
        let filter = if particles > 0 { FilterState::compressed(particles, seed, None) } else { FilterState::exact(crate::exact::REFERENCE_BRANCHES) };
        let own = Config { simulations: budget, modeled_simulations: cap, pilot: None };
        let lower = Config { simulations: cap, modeled_simulations: cap, pilot: Some(50.min(cap)) };
        let bank = Bank::new(physics.clone(), horizon, filter, own, lower, (0, level));
        let model = build(&bank, &physics, level).map_err(|e| e.to_string())?;
        Ok(Planner { bank, model })
    }

    pub fn update(&mut self, action: usize, observation: u32) -> Result<(), Error> {
        let p = belief::update(&mut self.bank, &self.model, action, observation, Some(false))?;
        self.model = belief::model(&self.model.frame, Some(p.belief));
        Ok(())
    }

    /// `policy_for(model)` of i's own planner: (policy, scores, the tree's deviation bound).
    pub fn decide(&mut self) -> Result<(Vec<(usize, f64)>, Scores, Tree), Error> {
        let model = self.model.clone();
        let b = model.belief.clone().unwrap();
        if b.mass.iter().any(|a| self.bank.physics.terminal(a.0)) {
            return Err(Error::Other("ValueError: Condition on public continuation before requesting a policy".into()));
        }
        let plan = self.bank.plan(0);
        let mut tree = Tree::new(model);
        let scores = self.bank.grow(&plan, &mut tree, self.bank.own.simulations)?;
        let values: Vec<(usize, f64)> = scores.values.iter().map(|(&a, &v)| (a, v)).collect();
        let policy = greedy_policy(&values, if scores.exact { TIE_TOLERANCE } else { 0.0 });
        Ok((policy, scores, tree))
    }
}

/// The flags this port supports for our planner: `--profile certified` and nothing that changes it.
pub fn check_flags(args: &Args) -> Result<(), String> {
    let changed = ["profile-off", "ladder", "count-work", "modeled-exact", "selection", "outcome", "root-rule", "modeled-resolve", "search-particles"];
    if args.str_or("profile", "") != "certified"
        || changed.iter().any(|f| args.has(f))
        || args.str_or("compression", "stratified") != "stratified"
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
    let mut modeled_options = Map::new();
    let cap = if modeled > 0 { modeled } else { budget };
    modeled_options.insert("modeled_resolution".into(), J::from(format!("ModeledResolution(pilot={}, rel_width=0.0, tie=1e-09)", 50.min(cap))));
    modeled_options.insert("modeled_prediction".into(), J::from("plausible"));
    modeled_options.extend(certified_json());
    row.insert("modeled_options".into(), J::Object(modeled_options));
    let failure = |row: &mut Map<String, J>, e: Error| -> Result<Map<String, J>, String> {
        match e {
            Error::Unsupported(text) => {
                row.insert("failure".into(), J::from(text));
                row.insert("loss".into(), J::Null);
                Ok(row.clone())
            }
            other => Err(other.to_string()),
        }
    };
    let mut planner = Planner::new(physics.clone(), problem.level, problem.horizon, budget as usize, modeled as usize, particles as usize, seed)?;
    if let Some((m_count, w0)) = wide {
        let rows = crate::exact::prior_rows(&physics, m_count, w0);
        let b = planner.bank.filter.initial_belief(rows).map_err(|e| e.to_string())?;
        planner.model = belief::model(&planner.model.frame, Some(b));
    }
    for &(a, o) in &problem.history {
        if let Err(e) = planner.update(a, o) {
            return failure(&mut row, e);
        }
    }
    let started = cpu_seconds();
    let (policy, scores, tree) = match planner.decide() {
        Ok(x) => x,
        Err(e) => return failure(&mut row, e),
    };
    let cpu = cpu_seconds() - started;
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
    let pair = |b: (f64, f64)| J::Array(vec![J::from(b.0), J::from(b.1)]);
    let names = |a: usize| p.action_name(0, a).to_string();
    row.insert("bounds".into(), J::Object(scores.bounds.iter().enumerate().map(|(a, &b)| (names(a), pair(b))).collect()));
    row.insert("bound_width".into(), J::from(pmax(scores.bounds.iter().map(|b| b.1 - b.0))));
    row.insert("heuristic_branches".into(), J::from(scores.heuristic_branches));
    row.insert("heuristic_mass".into(), J::from(scores.heuristic_mass));
    let plan = planner.bank.plan(0);
    let model = planner.model.clone();
    let deviation = match planner.bank.deviation_bound(&plan, &tree, 0, &model) {
        Ok(d) => d,
        Err(e) => return failure(&mut row, e),
    };
    let widened: Vec<(f64, f64)> = scores.bounds.iter().zip(&deviation).map(|(b, d)| (b.0 - d, b.1 + d)).collect();
    row.insert("deviation".into(), J::Object(deviation.iter().enumerate().map(|(a, &d)| (names(a), J::from(d))).collect()));
    row.insert("bounds_widened".into(), J::Object(widened.iter().enumerate().map(|(a, &b)| (names(a), pair(b))).collect()));
    row.insert("model_certified".into(), J::Bool(planner.bank.unresolved.is_empty()));
    row.insert("unresolved_levels".into(), J::Array(planner.bank.unresolved.iter().map(|&l| J::from(l)).collect()));
    if let Some(q) = &problem.q {
        let value = |a: usize| q.iter().find(|(k, _)| k == p.action_name(0, a)).unwrap().1;
        let contains = |bounds: &[(f64, f64)]| bounds.iter().enumerate().all(|(a, b)| b.0 - 1e-9 <= value(a) && value(a) <= b.1 + 1e-9);
        row.insert("bounds_widened_contain_reference".into(), J::Bool(contains(&widened)));
        row.insert("bounds_contain_reference".into(), J::Bool(contains(&scores.bounds)));
    }
    Ok(row)
}
