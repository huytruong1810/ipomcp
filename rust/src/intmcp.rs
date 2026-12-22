//! I-NTMCP (Schwartz, Zhou and Kurniawati 2022) on our domains: the authors' `NestedSearchTree` (`tree/nst.py`) behind our
//! `POSGAdapter` (`baselines/intmcp.py`), with `--intmcp-variant rejection`. Every random draw is made in Python's order, from the
//! stream Python makes it from: the module-level stream (the tree) or the adapter's own (the domain).
//!
//! Histories are kept in one trie: a history is an integer, and extending or comparing one is a lookup.

use std::rc::Rc;

use rustc_hash::FxHashMap;

use crate::num::{pow, py_sum};
use crate::physics::Physics;
use crate::rng::PyRandom;

pub const NULL_ACTION: u8 = u8::MAX;
pub const NULL_OBS: u32 = u32::MAX;
pub const ENDED_OBS: u32 = u32::MAX - 1;

/// Every agent history met, as a trie: `parent`, last step (action, observation).
pub struct Trie {
    nodes: Vec<(u32, u8, u32)>,
    index: FxHashMap<(u32, u8, u32), u32>,
}

impl Trie {
    fn new() -> Self {
        Trie { nodes: vec![(u32::MAX, NULL_ACTION, NULL_OBS)], index: FxHashMap::default() }
    }
    pub fn extend(&mut self, history: u32, action: u8, obs: u32) -> u32 {
        let key = (history, action, obs);
        if let Some(&k) = self.index.get(&key) {
            return k;
        }
        let k = self.nodes.len() as u32;
        self.nodes.push(key);
        self.index.insert(key, k);
        k
    }
    pub fn parent(&self, history: u32) -> u32 {
        self.nodes[history as usize].0
    }
    pub fn last(&self, history: u32) -> (u8, u32) {
        let (_, a, o) = self.nodes[history as usize];
        (a, o)
    }
    pub fn len(&self, history: u32) -> usize {
        let mut n = 0;
        let mut h = history;
        while h != 0 {
            h = self.parent(h);
            n += 1;
        }
        n
    }
}

#[derive(Clone, Copy)]
pub struct Particle {
    pub state: u32,
    pub hist: [u32; 2],
    /// The end diagnostic's flag: this particle's trajectory has reached a terminal state.
    pub ended: bool,
}

struct Node {
    /// The action (an action node) or the observation (an observation node) that leads here.
    h: u32,
    parent: u32,
    v: f64,
    n: f64,
    children: Vec<u32>,
    /// None: the root's initial belief, which samples fresh states (never sampled here).
    belief: Option<Vec<Particle>>,
    /// An observation node's policy, from when the tree above first asks for it until one of the counts that it is made of changes.
    policy: Option<Policy>,
}

/// What `sample_action` draws an action from: the running sums of the probabilities of a node's children at this temperature.
struct Policy {
    temperature: f64,
    sums: Box<[f64]>,
}

/// A tree's rollout policy: uniformly random, or the authors' shortest-path policy for the runner (`PESPPolicy`), whose
/// state persists across simulations as in their code. Of the policy's own history only the last observation is ever read, so it alone is kept.
#[derive(Clone, Copy)]
pub enum Rollout {
    Random,
    Pesp { last: u32, loc: i64, prev: i64, updates: u32 },
}

/// The model the trees plan on: our kernels behind `POSGAdapter`, or the authors' Pursuit-Evasion model.
pub enum Model {
    Kernels { physics: Rc<dyn Physics>, adapter: PyRandom, initial: Vec<(u32, f64)>, opts: Options },
    Authors(crate::intmcp_pe::PeModel),
}

struct Tree {
    rollout: Rollout,
    ego: usize,
    level: usize,
    nested: Option<usize>,
    nodes: Vec<Node>,
    memo: FxHashMap<u32, u32>,
    n_actions: usize,
    extra: usize,
    depth_limit: i64,
    uct_c: f64,
    fail_limit: usize,
    num_sims: usize,
    #[cfg(test)]
    policies: tests::Policies,
}

impl Tree {
    /// One visit more at NODE. READER is the observation node whose policy is made of this count, itself or the parent of an action node: its policy is dropped.
    fn visit(&mut self, node: u32, reader: u32) {
        self.nodes[node as usize].n += 1.0;
        self.nodes[reader as usize].policy = None;
    }

    /// The policy at an observation node, from the counts as they stand. A temperature of 1 leaves a count as it is.
    fn policy(&self, obs_node: u32, temperature: f64) -> Policy {
        let node = &self.nodes[obs_node as usize];
        let root_n = node.n.sqrt();
        let count = |c: u32| self.nodes[c as usize].n;
        let probs: Vec<f64> = node.children.iter().map(|&c| (if temperature == 1.0 { count(c) } else { pow(count(c), temperature) } / root_n).exp()).collect();
        let total = py_sum(&probs);
        let mut sum = 0.0;
        Policy { temperature, sums: probs.iter().map(|p| { sum += p / total; sum }).collect() }
    }
}

const ROOT: u32 = 0;
const SAMPLE_RETRY_LIMIT: usize = 1000;
const TUNED_REJECTIONS: f64 = 50.0;

/// The adapter's options.
pub struct Options {
    pub end_token: bool,
    pub end_diag: bool,
}

/// The refill counts of one level (`control_refill`), in the row's order of keys.
#[derive(Clone, Default)]
pub struct RefillCounts {
    pub level: usize,
    pub refills: u64,
    pub missing: u64,
    pub disagree: u64,
    pub ended: u64,
    pub bad_first: u64,
    pub proposals: u64,
    pub kept: u64,
    pub inherited: u64,
}

/// `control_refill(tree, mode, seed)`: the mode, the streams of the repeated proposals (`_RefillStreams`) and the counts per tree.
pub struct Refill {
    pub matching: bool,
    global: PyRandom,
    model: PyRandom,
    pub counts: Vec<RefillCounts>,
}

/// Repeated proposals of the matching refill per missing particle, pooled over one refill.
const REFILL_PROPOSALS: i64 = 1000;

pub struct Agent {
    model: Model,
    /// `--intmcp-refill`: None leaves the program alone.
    pub refill: Option<Refill>,
    /// What the last `search()` returned.
    pub returned: Option<usize>,
    trees: Vec<Tree>,
    pub trie: Trie,
    /// `random` at module level: the tree's draws (and every draw of the authors' model).
    pub module: PyRandom,
    gamma: f64,
    pub history: u32,
    started: bool,
    end_diag: bool,
    pub values: Vec<(usize, f64)>,
    pub search_cpu_seconds: f64,
    pub forced_shares: Vec<f64>,
    pub root_particle_counts: Vec<usize>,
    pub root_flagged_shares: Vec<f64>,
}

impl Agent {
    /// `INTMCPAgent(physics, level, simulations, horizon, gamma, seed, variant="rejection")`.
    pub fn new(physics: Rc<dyn Physics>, level: usize, simulations: usize, horizon: usize, gamma: f64, seed: i64, opts: Options) -> Self {
        let module = PyRandom::from_int(seed);
        let adapter = PyRandom::from_int(seed);
        let (lo0, hi0) = physics.reward_bounds(0);
        let (lo1, hi1) = physics.reward_bounds(1);
        let (r_min, r_max) = (crate::num::min(lo0, lo1), crate::num::max(hi0, hi1));
        let initial = physics.initial().to_vec();
        let n_actions = [physics.n_actions(0), physics.n_actions(1)];
        let end_diag = opts.end_diag;
        let model = Model::Kernels { physics, adapter, initial, opts };
        Self::with_model(model, module, n_actions, 0, [Rollout::Random, Rollout::Random], r_min, r_max, level, simulations, horizon, gamma, end_diag)
    }

    /// The trees of `NestedSearchTree.initialize` with ego agent `ego`, and the rejection variant's failure limit on every tree.
    #[allow(clippy::too_many_arguments)]
    pub fn with_model(
        model: Model,
        module: PyRandom,
        n_actions: [usize; 2],
        ego: usize,
        rollouts: [Rollout; 2],
        r_min: f64,
        r_max: f64,
        level: usize,
        simulations: usize,
        horizon: usize,
        gamma: f64,
        end_diag: bool,
    ) -> Self {
        assert!(level >= 1 && horizon >= 1);
        let uct_c = (r_max - r_min).abs();
        let epsilon = pow(gamma, horizon as f64 - 1.5);
        let depth_limit = if gamma == 0.0 { 0 } else { (epsilon.ln() / gamma.ln()).ceil() as i64 };
        let extra = (simulations as f64 * (1.0 / 16.0)).ceil() as usize;
        let target = (simulations * 17) as f64 / 16.0;
        let fail_limit = (TUNED_REJECTIONS * target / SAMPLE_RETRY_LIMIT as f64).ceil() as usize;
        let nesting = level - 1;
        let mut trees = Vec::new();
        for (k, lvl) in (0..=nesting).rev().enumerate() {
            let tree_ego = (ego + k) % 2;
            let root = Node { h: u32::MAX, parent: u32::MAX, v: 0.0, n: 0.0, children: vec![], belief: None, policy: None };
            trees.push(Tree {
                rollout: rollouts[tree_ego],
                ego: tree_ego,
                level: lvl,
                nested: if lvl > 0 { Some(k + 1) } else { None },
                nodes: vec![root],
                memo: FxHashMap::default(),
                n_actions: n_actions[tree_ego],
                extra,
                depth_limit,
                uct_c,
                fail_limit,
                num_sims: simulations,
                #[cfg(test)]
                policies: Default::default(),
            });
        }
        Agent {
            model,
            refill: None,
            returned: None,
            trees,
            trie: Trie::new(),
            module,
            gamma,
            history: 0,
            started: false,
            end_diag,
            values: vec![],
            search_cpu_seconds: 0.0,
            forced_shares: vec![],
            root_particle_counts: vec![],
            root_flagged_shares: vec![],
        }
    }

    fn n_actions(&self, agent: usize) -> usize {
        match &self.model {
            Model::Kernels { physics, .. } => physics.n_actions(agent),
            Model::Authors(_) => 4,
        }
    }

    // ------------------------------------------------------------ the adapter

    /// `_sample(law, rng)`: no draw for one outcome, else one weighted `choices`.
    fn sample_law(rng: &mut PyRandom, law: &[(u32, f64)]) -> u32 {
        if law.len() == 1 {
            return law[0].0;
        }
        law[rng.choose(law.iter().map(|x| x.1))].0
    }

    /// The particles of `_initial_nested_update` for one history: its initial belief (`get_init_belief(ego, obs)`) and
    /// initial joint observation (`sample_initial_obs`).
    fn initial_particle(&mut self, ego: usize, init_obs: u32) -> Particle {
        let (state, obs) = match &mut self.model {
            Model::Kernels { adapter, initial, .. } => (Self::sample_law(adapter, initial), [NULL_OBS, NULL_OBS]),
            Model::Authors(pe) => pe.initial_particle(ego, init_obs, &mut self.module),
        };
        let hist = [self.trie.extend(0, NULL_ACTION, obs[0]), self.trie.extend(0, NULL_ACTION, obs[1])];
        Particle { state, hist, ended: false }
    }

    /// `model.step(state, joint)`: (next state, its end flag, observation of each agent, rewards, done). Where nobody reads an agent's
    /// observation (`read`), our kernels draw its random number alone, so that every later draw stays the same.
    fn step(&mut self, state: u32, ended: bool, joint: [usize; 2], read: [bool; 2]) -> (u32, bool, [u32; 2], [f64; 2], bool) {
        let (physics, adapter, opts) = match &mut self.model {
            Model::Authors(pe) => {
                let (next, obs, rewards, done) = pe.step(state, joint);
                return (next, false, obs, rewards, done);
            }
            Model::Kernels { physics, adapter, opts, .. } => (physics, adapter, opts),
        };
        let law = physics.transition(state, joint);
        let k = if law.len() == 1 {
            0
        } else {
            adapter.choose(law.iter().map(|t| t.p))
        };
        let t = law[k];
        let mut obs = [NULL_OBS; 2];
        for (agent, o) in obs.iter_mut().enumerate() {
            let law = physics.observe(t.to, joint, agent);
            if read[agent] {
                *o = Self::sample_law(adapter, &law);
            } else if law.len() > 1 {
                adapter.random();
            }
        }
        let done = physics.terminal(t.to);
        if opts.end_token && done {
            obs = [ENDED_OBS, ENDED_OBS];
        }
        let flag = opts.end_diag && (ended || done);
        (t.to, flag, obs, t.r, done)
    }

    // ------------------------------------------------------------ rollout policies

    fn rollout_reset(&mut self, t: usize, hist: u32) {
        if let Rollout::Pesp { last, .. } = &mut self.trees[t].rollout {
            *last = self.trie.last(hist).1;
        }
    }

    /// `PESPPolicy.update(action, obs)`; nothing for the random policy.
    fn rollout_update(&mut self, t: usize, action: usize, obs: u32) {
        let Model::Authors(pe) = &self.model else { return };
        let ego = self.trees[t].ego;
        if let Rollout::Pesp { last, loc, prev, updates } = &mut self.trees[t].rollout {
            *last = obs;
            if *updates == 0 {
                *loc = pe.start_of(ego);
            } else {
                *prev = *loc;
                *loc = pe.next_loc(action, *loc);
            }
            *updates += 1;
        }
    }

    /// `rollout_policy.get_action()` of tree t.
    fn rollout_action(&mut self, t: usize) -> usize {
        match self.trees[t].rollout {
            Rollout::Random => self.module.choice(self.trees[t].n_actions),
            Rollout::Pesp { last, loc, prev, .. } => {
                let Model::Authors(pe) = &self.model else { unreachable!() };
                let goal = pe.goal_of(last);
                let cumulative = pe.sp_cumulative(loc, prev, goal);
                self.module.choose_cumulative(&cumulative)
            }
        }
    }

    /// `get_action_init_values(history)`: (v_init, n_init) per action.
    fn init_values(&self, t: usize, hist: u32) -> Option<Vec<(f64, f64)>> {
        let Rollout::Pesp { .. } = self.trees[t].rollout else { return None };
        let Model::Authors(pe) = &self.model else { unreachable!() };
        let ego = self.trees[t].ego;
        // `_get_loc_from_history`: the agent's own moves from its start cell, the null action skipped.
        let mut steps = Vec::new();
        let mut h = hist;
        while h != 0 {
            steps.push(self.trie.last(h));
            h = self.trie.parent(h);
        }
        let (mut loc, mut prev) = (pe.start_of(ego), -1);
        for &(a, _) in steps.iter().rev() {
            if a == NULL_ACTION {
                continue;
            }
            prev = loc;
            loc = pe.next_loc(a as usize, loc);
        }
        let goal = pe.goal_of(self.trie.last(hist).1);
        Some(pe.init_values(loc, prev, goal))
    }

    // ------------------------------------------------------------ the tree

    fn new_node(&mut self, t: usize, h: u32, parent: u32) -> u32 {
        self.new_node_with(t, h, parent, 0.0, 0.0)
    }

    fn new_node_with(&mut self, t: usize, h: u32, parent: u32, v: f64, n: f64) -> u32 {
        let nodes = &mut self.trees[t].nodes;
        let k = nodes.len() as u32;
        nodes.push(Node { h, parent, v, n, children: vec![], belief: Some(vec![]), policy: None });
        let above = &mut nodes[parent as usize];
        above.children.push(k);
        above.policy = None;
        k
    }

    fn get_child(&mut self, t: usize, node: u32, h: u32) -> u32 {
        let tree = &self.trees[t];
        for &c in &tree.nodes[node as usize].children {
            if tree.nodes[c as usize].h == h {
                return c;
            }
        }
        self.new_node(t, h, node)
    }

    /// `traverse(history)`: creates the nodes that are missing, in the order of the walk.
    fn traverse(&mut self, t: usize, history: u32) -> u32 {
        if history == 0 {
            return ROOT;
        }
        if let Some(&n) = self.trees[t].memo.get(&history) {
            return n;
        }
        let parent = self.trie.parent(history);
        let (a, o) = self.trie.last(history);
        let p = self.traverse(t, parent);
        let an = self.get_child(t, p, a as u32);
        let on = self.get_child(t, an, o);
        self.trees[t].memo.insert(history, on);
        on
    }

    /// `expand(obs_node, hist)`: the missing action children, with the rollout policy's initial values.
    fn expand(&mut self, t: usize, obs_node: u32, hist: u32) {
        let init = self.init_values(t, hist);
        for a in 0..self.trees[t].n_actions {
            let tree = &self.trees[t];
            if tree.nodes[obs_node as usize].children.iter().any(|&c| tree.nodes[c as usize].h == a as u32) {
                continue;
            }
            let (v, n) = init.as_ref().map_or((0.0, 0.0), |values| values[a]);
            self.new_node_with(t, a as u32, obs_node, v, n);
        }
    }

    fn belief_size(&self, t: usize, node: u32) -> Option<usize> {
        self.trees[t].nodes[node as usize].belief.as_ref().map(Vec::len)
    }

    fn sample_particle(&mut self, t: usize, node: u32) -> Particle {
        let particles = self.trees[t].nodes[node as usize].belief.as_ref().expect("sampling the root's initial belief");
        assert!(!particles.is_empty(), "random.choice of an empty belief (IndexError in Python)");
        particles[self.module.choice(particles.len())]
    }

    fn add_particle(&mut self, t: usize, node: u32, particle: Particle) {
        self.trees[t].nodes[node as usize].belief.as_mut().unwrap().push(particle);
    }

    /// `get_action_from_node`
    fn action_from_node(&mut self, t: usize, obs_node: u32, history: u32, deterministic: bool) -> usize {
        if self.trees[t].nodes[obs_node as usize].children.len() < self.trees[t].n_actions {
            self.expand(t, obs_node, history);
        }
        let tree = &self.trees[t];
        let node = &tree.nodes[obs_node as usize];
        if node.n == 0.0 {
            let n = tree.n_actions;
            return self.module.choice(n);
        }
        let log_n = node.n.ln();
        let mut max_v = f64::NEG_INFINITY;
        let mut max_action = tree.nodes[node.children[0] as usize].h;
        for &c in &node.children {
            let child = &tree.nodes[c as usize];
            if child.n == 0.0 {
                if deterministic {
                    continue;
                }
                return child.h as usize;
            }
            let mut action_v = child.v;
            if !deterministic {
                action_v += tree.uct_c * (log_n / child.n).sqrt();
            }
            if action_v > max_v {
                max_v = action_v;
                max_action = child.h;
            }
        }
        max_action as usize
    }

    /// `sample_action(history, deterministic=False, temperature)`. While a tree is searched, the counts of the tree below stand still, so the
    /// policy at a node is made at the first question and kept until one of its counts changes.
    fn sample_action(&mut self, t: usize, history: u32, temperature: f64) -> usize {
        let obs_node = self.traverse(t, history);
        let tree = &mut self.trees[t];
        let node = &tree.nodes[obs_node as usize];
        if node.n == 0.0 || node.children.is_empty() {
            let n = tree.n_actions;
            return self.module.choice(n);
        }
        if node.policy.as_ref().is_none_or(|kept| kept.temperature != temperature) {
            #[cfg(test)]
            tree.policy_is_made(obs_node, temperature);
            tree.nodes[obs_node as usize].policy = Some(tree.policy(obs_node, temperature));
        }
        #[cfg(test)]
        tree.policy_is_asked(obs_node, temperature);
        let node = &tree.nodes[obs_node as usize];
        let k = self.module.choose_cumulative(&node.policy.as_ref().unwrap().sums);
        tree.nodes[node.children[k] as usize].h as usize
    }

    /// `get_joint_action(h_state, ego_action, deterministic=False, temperature)`
    fn joint_action(&mut self, t: usize, particle: &Particle, ego_action: usize, temperature: f64) -> [usize; 2] {
        let ego = self.trees[t].ego;
        let mut joint = [0usize; 2];
        for (i, slot) in joint.iter_mut().enumerate() {
            *slot = if i == ego {
                ego_action
            } else if let Some(nested) = self.trees[t].nested {
                self.sample_action(nested, particle.hist[i], temperature)
            } else {
                let n = self.n_actions(i);
                self.module.choice(n)
            };
        }
        joint
    }

    /// Whose histories the particles of tree t need: both agents' where a nested tree reads the other's, else the ego agent's alone.
    fn followed(&self, t: usize) -> [bool; 2] {
        let tree = &self.trees[t];
        [0, 1].map(|i| i == tree.ego || tree.nested.is_some())
    }

    /// The joint history after one step in tree t; an agent's that nobody reads there is not extended.
    fn extend_joint(&mut self, t: usize, mut hist: [u32; 2], joint: [usize; 2], obs: [u32; 2]) -> [u32; 2] {
        let followed = self.followed(t);
        for i in 0..2 {
            if followed[i] {
                hist[i] = self.trie.extend(hist[i], joint[i] as u8, obs[i]);
            }
        }
        hist
    }

    fn simulate(&mut self, t: usize, particle: Particle, obs_node: u32, depth: i64) -> f64 {
        if depth > self.trees[t].depth_limit {
            return 0.0;
        }
        let ego = self.trees[t].ego;
        if self.trees[t].nodes[obs_node as usize].children.is_empty() {
            self.expand(t, obs_node, particle.hist[ego]);
            return self.rollout(t, particle.state, particle.ended, depth);
        }
        let ego_action = self.action_from_node(t, obs_node, particle.hist[ego], false);
        let joint = self.joint_action(t, &particle, ego_action, 1.0);
        let (next, flag, obs, rewards, done) = self.step(particle.state, particle.ended, joint, self.followed(t));
        let mut ego_reward = rewards[ego];
        let hist = self.extend_joint(t, particle.hist, joint, obs);
        let next_particle = Particle { state: next, hist, ended: flag };
        let action_node = self.get_child(t, obs_node, ego_action as u32);
        let child = self.get_child(t, action_node, obs[ego]);
        self.trees[t].visit(child, child);
        self.add_particle(t, child, next_particle);
        if !done {
            self.update_rollouts(t, joint, obs);
            self.rollout_update(t, ego_action, obs[ego]);
            ego_reward += self.gamma * self.simulate(t, next_particle, child, depth + 1);
        }
        let tree = &mut self.trees[t];
        tree.visit(action_node, obs_node);
        let node = &mut tree.nodes[action_node as usize];
        node.v += (ego_reward - node.v) / node.n;
        ego_reward
    }

    fn rollout(&mut self, t: usize, state: u32, ended: bool, depth: i64) -> f64 {
        if depth > self.trees[t].depth_limit {
            return 0.0;
        }
        let mut joint = [0usize; 2];
        for (i, slot) in joint.iter_mut().enumerate() {
            *slot = if i == self.trees[t].ego {
                self.rollout_action(t)
            } else if let Some(nested) = self.trees[t].nested {
                self.rollout_action(nested)
            } else {
                let n = self.n_actions(i);
                self.module.choice(n)
            };
        }
        // On our kernels both agents roll out at random and read no observation.
        let (next, flag, obs, rewards, done) = self.step(state, ended, joint, [false; 2]);
        let reward = rewards[self.trees[t].ego];
        if done {
            return reward;
        }
        self.update_rollouts(t, joint, obs);
        reward + self.gamma * self.rollout(t, next, flag, depth + 1)
    }

    /// The rollout policies' `update(a_i, o_i)` of the ego agent and of the nested tree's agent.
    fn update_rollouts(&mut self, t: usize, joint: [usize; 2], obs: [u32; 2]) {
        for i in 0..2 {
            if i == self.trees[t].ego {
                self.rollout_update(t, joint[i], obs[i]);
            } else if let Some(nested) = self.trees[t].nested {
                self.rollout_update(nested, joint[i], obs[i]);
            }
        }
    }

    fn nested_sim(&mut self, t: usize, history: u32, search_level: usize, top_level: bool) {
        let root = self.traverse(t, history);
        if self.trees[t].nodes[root as usize].children.is_empty() {
            self.expand(t, root, history);
        }
        self.handle_depleted(t, history, root, top_level);
        let particle = self.sample_particle(t, root);
        if self.trees[t].level > search_level {
            let nested = self.trees[t].nested.unwrap();
            let other = self.trees[nested].ego;
            self.nested_sim(nested, particle.hist[other], search_level, false);
        } else {
            for i in 0..2 {
                if i == self.trees[t].ego {
                    self.rollout_reset(t, particle.hist[i]);
                } else if let Some(nested) = self.trees[t].nested {
                    self.rollout_reset(nested, particle.hist[i]);
                }
            }
            self.simulate(t, particle, root, 0);
            self.trees[t].visit(root, root);
        }
    }

    fn handle_depleted(&mut self, t: usize, history: u32, node: u32, top_level: bool) {
        let Some(size) = self.belief_size(t, node) else { return };
        let extra = self.trees[t].extra;
        if size == 0 || (size < extra && top_level) {
            self.reinvigorate_belief(t, history, extra as i64, node, None, true);
        }
    }

    /// `_reinvigorate_belief`
    fn reinvigorate_belief(&mut self, t: usize, history: u32, target: i64, node: u32, fail_limit: Option<usize>, recurse_up: bool) {
        let fail_limit = fail_limit.unwrap_or(self.trees[t].fail_limit);
        let Some(size) = self.belief_size(t, node) else { return };
        let num_samples = target - size as i64;
        if num_samples < 0 {
            return;
        }
        let action_node = self.trees[t].nodes[node as usize].parent;
        let parent = self.trees[t].nodes[action_node as usize].parent;
        let parent_size = self.belief_size(t, parent);
        // `parent_obs_node.parent is None` never holds: the root's parent is a NullNode.
        if recurse_up && parent_size == Some(0) {
            let up = self.trie.parent(history);
            self.reinvigorate_belief(t, up, target, parent, Some(1), false);
        }
        self.rejection_sample(t, parent, node, history, num_samples, fail_limit, false);
        let size = self.belief_size(t, node).unwrap() as i64;
        if size < target {
            self.rejection_sample(t, parent, node, history, target - size, fail_limit, true);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rejection_sample(&mut self, t: usize, parent: u32, child: u32, history: u32, num_samples: i64, fail_limit: usize, force: bool) {
        if force && self.refill.is_some() {
            return self.controlled_refill(t, parent, child, history, num_samples);
        }
        let (action, obs) = self.trie.last(history);
        let ego = self.trees[t].ego;
        let (mut count, mut retry) = (0i64, 0usize);
        while count < num_samples && retry < fail_limit * SAMPLE_RETRY_LIMIT {
            let temperature = 1.0 / ((retry / SAMPLE_RETRY_LIMIT == 0) as u8 as f64 + 1.0);
            let particle = self.sample_particle(t, parent);
            let joint = self.joint_action(t, &particle, action as usize, temperature);
            let (next, flag, obs_drawn, _, _) = self.step(particle.state, particle.ended, joint, self.followed(t));
            if obs_drawn[ego] != obs && !force {
                retry += 1;
                continue;
            }
            let hist = self.extend_joint(t, particle.hist, joint, obs_drawn);
            self.add_particle(t, child, Particle { state: next, hist, ended: flag });
            count += 1;
        }
    }

    /// `update_history_dist` over every history of `histories` (`get_nested_history_dist`), for the agent of the nested tree.
    fn nested_history_dist(&mut self, t: usize, histories: &[(u32, f64)]) -> Vec<(u32, f64)> {
        let other = self.trees[self.trees[t].nested.unwrap()].ego;
        let mut out: Vec<(u32, f64)> = Vec::new();
        let mut index: FxHashMap<u32, usize> = FxHashMap::default();
        for &(hist, h_prob) in histories {
            let node = self.traverse(t, hist);
            let particles = self.trees[t].nodes[node as usize].belief.as_ref().expect("update_history_dist at the root");
            if particles.is_empty() {
                continue;
            }
            let size = particles.len() as f64;
            let mut counts: Vec<(u32, f64)> = Vec::new();
            let mut where_: FxHashMap<u32, usize> = FxHashMap::default();
            for p in particles {
                let h = p.hist[other];
                match where_.get(&h) {
                    Some(&k) => counts[k].1 += 1.0,
                    None => {
                        where_.insert(h, counts.len());
                        counts.push((h, 1.0));
                    }
                }
            }
            for (h, count) in counts {
                let k = *index.entry(h).or_insert_with(|| {
                    out.push((h, 0.0));
                    out.len() - 1
                });
                out[k].1 += h_prob * (count / size);
            }
        }
        out
    }

    fn initial_nested_update(&mut self, t: usize, histories: &[(u32, f64)]) {
        for &(hist, h_prob) in histories {
            let node = self.traverse(t, hist);
            let count = (h_prob * self.trees[t].num_sims as f64).ceil() as usize;
            let (ego, init_obs) = (self.trees[t].ego, self.trie.last(hist).1);
            let mut particles = Vec::with_capacity(count);
            for _ in 0..count {
                particles.push(self.initial_particle(ego, init_obs));
            }
            self.trees[t].nodes[node as usize].belief = Some(particles);
        }
        if self.trees[t].level > 0 {
            let nested = self.nested_history_dist(t, histories);
            self.initial_nested_update(self.trees[t].nested.unwrap(), &nested);
        }
    }

    fn prune(&mut self, t: usize, horizon: usize) {
        // Clears the beliefs of the observation nodes whose history has horizon - 2 steps (the authors' `_prune`).
        if horizon < 4 {
            return;
        }
        let depth = horizon - 2;
        let mut stack: Vec<(u32, usize)> = Vec::new();
        for &a in &self.trees[t].nodes[ROOT as usize].children {
            for &o in &self.trees[t].nodes[a as usize].children {
                stack.push((o, 1));
            }
        }
        while let Some((node, len)) = stack.pop() {
            let tree = &mut self.trees[t];
            if len == depth {
                if let Some(b) = tree.nodes[node as usize].belief.as_mut() {
                    b.clear();
                }
                continue;
            }
            for &a in &tree.nodes[node as usize].children {
                for &o in &tree.nodes[a as usize].children {
                    stack.push((o, len + 1));
                }
            }
        }
    }

    fn reinvigorate_histories(&mut self, t: usize, histories: &[(u32, f64)]) {
        let target_total = (self.trees[t].num_sims + self.trees[t].extra) as f64;
        for &(hist, h_prob) in histories {
            let node = self.traverse(t, hist);
            let mut num_samples = (h_prob * target_total).ceil() as i64;
            if let Some(size) = self.belief_size(t, node) {
                num_samples -= size as i64;
            }
            self.reinvigorate_belief(t, hist, num_samples, node, None, true);
        }
    }

    fn nested_update(&mut self, t: usize, histories: &[(u32, f64)], horizon: usize) {
        self.prune(t, horizon);
        self.reinvigorate_histories(t, histories);
        if self.trees[t].level > 0 {
            let nested = self.nested_history_dist(t, histories);
            self.nested_update(self.trees[t].nested.unwrap(), &nested, horizon);
        }
    }

    /// `uct_c`: the exploration constant of every tree, in place of the authors' default |r_max - r_min|.
    pub fn set_uct_c(&mut self, c: f64) {
        for tree in self.trees.iter_mut() {
            tree.uct_c = c;
        }
    }

    /// `control_refill(self.tree, mode, seed)`: "forced" counts the refill's unchecked draws, "matching" repeats them.
    pub fn control_refill(&mut self, mode: &str, seed: i64) -> Result<(), String> {
        let matching = match mode {
            "forced" => false,
            "matching" => true,
            _ => return Err(format!("ValueError: refill must be one of ('forced', 'matching'), not {mode:?}")),
        };
        let counts = self.trees.iter().map(|t| RefillCounts { level: t.level + 1, ..Default::default() }).collect();
        self.refill = Some(Refill {
            matching,
            global: PyRandom::from_int((1i64 << 40) + seed),
            model: PyRandom::from_int((1i64 << 41) + seed),
            counts,
        });
        Ok(())
    }

    /// The streams of `_RefillStreams` in place of the module's stream and, on our adapter, of the model's own.
    fn swap_streams(&mut self) {
        let refill = self.refill.as_mut().unwrap();
        std::mem::swap(&mut self.module, &mut refill.global);
        if let Model::Kernels { adapter, .. } = &mut self.model {
            std::mem::swap(adapter, &mut refill.model);
        }
    }

    /// One draw of the authors' sampler: (particle, whether its own observation disagrees, whether it ended the episode).
    fn refill_draw(&mut self, t: usize, parent: u32, action: u8, obs: u32) -> (Particle, bool, bool) {
        let ego = self.trees[t].ego;
        let source = self.sample_particle(t, parent);
        let joint = self.joint_action(t, &source, action as usize, 0.5);
        let (next, flag, obs_drawn, _, done) = self.step(source.state, source.ended, joint, self.followed(t));
        let hist = self.extend_joint(t, source.hist, joint, obs_drawn);
        (Particle { state: next, hist, ended: flag }, obs_drawn[ego] != obs, done)
    }

    /// `_controlled(tree, ...)`'s `sample` with `force_sample=True`.
    fn controlled_refill(&mut self, t: usize, parent: u32, child: u32, history: u32, num_samples: i64) {
        let (action, obs) = self.trie.last(history);
        let earlier = self.trie.parent(history);
        let ego = self.trees[t].ego;
        let matching = self.refill.as_ref().unwrap().matching;
        {
            let c = &mut self.refill.as_mut().unwrap().counts[t];
            c.refills += 1;
            c.missing += num_samples as u64;
        }
        let mut left = REFILL_PROPOSALS * num_samples;
        for _ in 0..num_samples.max(0) {
            let (mut particle, mut disagrees, mut ended) = self.refill_draw(t, parent, action, obs);
            {
                let c = &mut self.refill.as_mut().unwrap().counts[t];
                c.disagree += disagrees as u64;
                c.ended += ended as u64;
                c.bad_first += (disagrees || ended) as u64;
            }
            if matching && left > 0 && (disagrees || ended) {
                let authors = particle;
                self.swap_streams();
                while left > 0 && (disagrees || ended) {
                    left -= 1;
                    self.refill.as_mut().unwrap().counts[t].proposals += 1;
                    (particle, disagrees, ended) = self.refill_draw(t, parent, action, obs);
                }
                self.swap_streams();
                if disagrees || ended {
                    particle = authors;
                }
            }
            let inherited = self.trie.parent(particle.hist[ego]) != earlier;
            let c = &mut self.refill.as_mut().unwrap().counts[t];
            c.kept += (disagrees || ended) as u64;
            c.inherited += inherited as u64;
            self.add_particle(t, child, particle);
        }
    }

    fn get_action(&mut self) -> usize {
        let top_level = self.trees[0].level;
        for level in 0..=top_level {
            for _ in 0..self.trees[0].num_sims {
                self.nested_sim(0, self.history, level, true);
            }
        }
        let node = self.traverse(0, self.history);
        self.action_from_node(0, node, self.history, true)
    }

    // ------------------------------------------------------------ INTMCPAgent

    pub fn search(&mut self) {
        self.search_from(NULL_OBS);
    }

    /// `search()`, whose first call is `step(initial observation)`. Building the first nested particles is part of the state, not of the search,
    /// so the clock starts behind it.
    pub fn search_from(&mut self, initial_obs: u32) {
        if !self.started {
            self.history = self.trie.extend(0, NULL_ACTION, initial_obs);
            self.initial_nested_update(0, &[(self.history, 1.0)]);
            self.started = true;
            #[cfg(test)]
            crate::tests::event("first particles");
        }
        let started = crate::run::cpu_seconds();
        self.returned = Some(self.get_action());
        self.search_cpu_seconds = crate::run::cpu_seconds() - started;
        let root = self.traverse(0, self.history);
        let tree = &self.trees[0];
        self.values = tree.nodes[root as usize]
            .children
            .iter()
            .map(|&c| &tree.nodes[c as usize])
            .filter(|n| n.n > 0.0)
            .map(|n| (n.h as usize, n.v))
            .collect();
    }

    pub fn update_root(&mut self, action: usize, obs: u32) {
        assert!(self.started);
        self.history = self.trie.extend(self.history, action as u8, obs);
        let horizon = self.trie.len(self.history);
        self.nested_update(0, &[(self.history, 1.0)], horizon);
        let root = self.traverse(0, self.history);
        let particles = self.trees[0].nodes[root as usize].belief.as_ref().unwrap();
        let ego = self.trees[0].ego;
        let forced = particles.iter().filter(|p| p.hist[ego] != self.history).count();
        let n = particles.len();
        self.forced_shares.push(if n > 0 { forced as f64 / n as f64 } else { 1.0 });
        if self.end_diag {
            let flagged = particles.iter().filter(|p| p.ended).count();
            self.root_particle_counts.push(n);
            self.root_flagged_shares.push(if n > 0 { flagged as f64 / n as f64 } else { 0.0 });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intmcp_pe::PursuitAgent;
    use crate::physics::make_physics;
    use crate::run::Problem;
    use crate::tests::{draws, made, start_counting};

    /// What the policies of one tree were made of, and how often one was asked for, made, and made again at a node.
    #[derive(Default)]
    pub struct Policies {
        made_of: FxHashMap<u32, (u64, Vec<u64>)>,
        pub counts: [usize; 3],
    }

    impl Tree {
        /// The temperature, the node's count and the counts of its actions.
        fn made_of(&self, obs_node: u32, temperature: f64) -> (u64, Vec<u64>) {
            let node = &self.nodes[obs_node as usize];
            (temperature.to_bits(), std::iter::once(node.n).chain(node.children.iter().map(|&c| self.nodes[c as usize].n)).map(f64::to_bits).collect())
        }

        /// A policy is never made twice in a row of the same counts.
        pub fn policy_is_made(&mut self, obs_node: u32, temperature: f64) {
            let of = self.made_of(obs_node, temperature);
            let last = self.policies.made_of.insert(obs_node, of);
            assert_ne!(last.as_ref(), self.policies.made_of.get(&obs_node), "a policy made again of the same counts");
            self.policies.counts[1] += 1;
            self.policies.counts[2] += last.is_some() as usize;
        }

        /// The policy that is about to be drawn from is the one of the counts as they stand, formed as in Python.
        pub fn policy_is_asked(&mut self, obs_node: u32, temperature: f64) {
            self.policies.counts[0] += 1;
            let node = &self.nodes[obs_node as usize];
            let root_n = node.n.sqrt();
            let probs: Vec<f64> = node.children.iter().map(|&c| (pow(self.nodes[c as usize].n, temperature) / root_n).exp()).collect();
            let total = py_sum(&probs);
            let sums: Vec<u64> = probs.iter().scan(0.0, |sum, p| { *sum += p / total; Some(f64::to_bits(*sum)) }).collect();
            let kept: Vec<u64> = node.policy.as_ref().unwrap().sums.iter().map(|x| x.to_bits()).collect();
            assert_eq!(kept, sums, "a kept policy that is not the one of its counts");
        }
    }

    fn searched(domain: &str, level: usize, simulations: usize) -> Agent {
        crate::belief::reset();
        let opts = Options { end_token: false, end_diag: false };
        let mut agent = Agent::new(make_physics(domain).unwrap(), level, simulations, 4, crate::run::GAMMA, 5, opts);
        agent.search();
        agent
    }

    fn particles(agent: &Agent, t: usize) -> Vec<Particle> {
        agent.trees[t].nodes.iter().filter_map(|n| n.belief.as_ref()).flatten().copied().collect()
    }

    fn adapter(agent: &mut Agent) -> &mut PyRandom {
        let Model::Kernels { adapter, .. } = &mut agent.model else { unreachable!() };
        adapter
    }

    #[test]
    fn a_step_draws_the_number_of_an_observation_that_nobody_reads() {
        for domain in ["tiger-joint", "uav", "wumpus3", "rc-cap4", "pe-r2-c35"] {
            let mut agent = searched(domain, 3, 64);
            let Model::Kernels { physics, .. } = &agent.model else { unreachable!() };
            let physics = physics.clone();
            let states: Vec<Particle> = particles(&agent, 0).into_iter().filter(|p| !physics.terminal(p.state)).take(300).collect();
            for (k, p) in states.iter().enumerate() {
                let joint = [k % agent.n_actions(0), k / 2 % agent.n_actions(1)];
                let before = adapter(&mut agent).clone();
                let whole = agent.step(p.state, false, joint, [true; 2]);
                let next = adapter(&mut agent).random();
                for read in [[true, false], [false, true], [false; 2]] {
                    *adapter(&mut agent) = before.clone();
                    let (to, flag, obs, rewards, done) = agent.step(p.state, false, joint, read);
                    assert_eq!((to, flag, rewards, done), (whole.0, whole.1, whole.3, whole.4), "{domain}");
                    assert_eq!(obs, [0, 1].map(|i| if read[i] { whole.2[i] } else { NULL_OBS }), "{domain}");
                    assert_eq!(adapter(&mut agent).random(), next, "{domain}: another number of draws");
                }
            }
            assert!(!states.is_empty());
        }
    }

    /// Three searches with a history that grows between them: the hooks above look at every policy that is asked for.
    #[test]
    fn a_policy_is_kept_until_one_of_its_counts_changes() {
        let mut agents = Vec::new();
        for (domain, levels) in [("tiger-joint", 2..=4), ("uav", 2..=3), ("wumpus3", 2..=3), ("rc-cap4", 2..=3), ("pe-r2-c35", 2..=3)] {
            for level in levels {
                let physics = make_physics(domain).unwrap();
                let mut agent = Agent::new(physics.clone(), level, 256, 4, crate::run::GAMMA, 5, Options { end_token: false, end_diag: false });
                agent.search();
                for _ in 0..2 {
                    let root = agent.traverse(0, agent.history) as usize;
                    let nodes = &agent.trees[0].nodes;
                    let action = &nodes[nodes[root].children[0] as usize];
                    let (action, obs) = (action.h, nodes[*action.children.last().unwrap() as usize].h);
                    agent.update_root(action as usize, obs);
                    agent.search();
                }
                agents.push((format!("{domain}, level {level}"), agent));
            }
        }
        let problem = Problem::from_json(made(("pe-r2-c35", 3, 2, 970001, 2))).unwrap();
        for level in [2, 3] {
            let mut pursuit = PursuitAgent::new(problem.physics.clone(), level, 256, 6, 5, "published").unwrap();
            for &(action, obs) in &problem.history {
                pursuit.update_root(action, obs);
                pursuit.search();
            }
            agents.push((format!("the authors' model, level {level}"), pursuit.agent));
        }
        for (name, agent) in &agents {
            let [asked, made, again] = agent.trees.iter().fold([0; 3], |sum, tree| [0, 1, 2].map(|k| sum[k] + tree.policies.counts[k]));
            println!("{name}: {asked} policies asked for, {made} made, {again} of them made again after a change");
            assert!(asked > 2 * made && again > 0, "{name}: {asked}, {made}, {again}");
        }
    }

    /// One by one, everything that a policy is made of.
    #[test]
    fn a_policy_follows_each_change() {
        let mut agent = searched("tiger-joint", 2, 256);
        let history = particles(&agent, 0).iter().map(|p| p.hist[1]).find(|&h| {
            let node = agent.trees[1].memo.get(&h).copied();
            node.is_some_and(|k| agent.trees[1].nodes[k as usize].n > 3.0 && !agent.trees[1].nodes[k as usize].children.is_empty())
        });
        let history = history.expect("a node of the lower tree with visits");
        let node = agent.traverse(1, history);
        let made = |agent: &Agent| agent.trees[1].policies.counts[1];
        agent.sample_action(1, history, 1.0);
        let mut before = made(&agent);
        let mut asks = |agent: &mut Agent, what: &str, temperature: f64, makes: usize| {
            // The hook in `sample_action` compares the policy with its counts.
            agent.sample_action(1, history, temperature);
            assert_eq!(made(agent) - before, makes, "{what}");
            before = made(agent);
        };
        asks(&mut agent, "nothing changed", 1.0, 0);
        asks(&mut agent, "another temperature", 0.5, 1);
        asks(&mut agent, "the same temperature again", 0.5, 0);
        asks(&mut agent, "back to the first temperature", 1.0, 1);
        agent.trees[1].visit(node, node);
        asks(&mut agent, "the node's own count", 1.0, 1);
        let child = agent.trees[1].nodes[node as usize].children[0];
        agent.trees[1].visit(child, node);
        asks(&mut agent, "the count of an action", 1.0, 1);
        agent.get_child(1, node, 77);
        asks(&mut agent, "a new action", 1.0, 1);
        agent.get_child(1, node, 77);
        asks(&mut agent, "an action that is there already", 1.0, 0);
    }

    /// Python raises every count to the power of the temperature; to the power 1 it stays the same number.
    #[test]
    fn a_count_to_the_power_one_is_the_count() {
        let mut made = PyRandom::from_int(3);
        for n in (0..2_000_000).map(f64::from).chain((0..200_000).map(|_| made.choice(1 << 30) as f64 / 7.0)) {
            assert_eq!(pow(n, 1.0).to_bits(), n.to_bits());
        }
    }

    /// Tiger never ends, and each agent always has several possible observations.
    #[test]
    fn a_rollout_looks_no_observation_up() {
        let mut agent = searched("tiger-joint", 3, 64);
        let state = particles(&agent, 0)[0].state;
        for t in 0..3 {
            start_counting();
            agent.rollout(t, state, false, 0);
            let steps = agent.trees[t].depth_limit as usize + 1;
            assert_eq!(draws("a number alone"), 2 * steps);
        }
    }

    #[test]
    fn the_lowest_tree_follows_its_own_agent_alone() {
        for domain in ["tiger-joint", "uav", "wumpus3", "rc-cap4", "pe-r2-c35"] {
            for level in [2, 3] {
                let agent = searched(domain, level, 256);
                for t in 0..level {
                    let (ego, lowest) = (agent.trees[t].ego, t == level - 1);
                    assert_eq!(agent.trees[t].nested.is_none(), lowest);
                    let lengths: Vec<[usize; 2]> = particles(&agent, t).iter().map(|p| p.hist.map(|h| agent.trie.len(h))).collect();
                    assert!(lengths.iter().any(|n| n[ego] > 1), "{domain}: no step in tree {t}");
                    assert!(lengths.iter().all(|n| n[1 - ego] == if lowest { 1 } else { n[ego] }), "{domain}, tree {t}");
                }
            }
        }
    }

    /// Every history in the table is the beginning of a particle's: neither a rollout nor the lowest tree adds one that nobody reads.
    #[test]
    fn a_search_makes_no_history_that_nobody_reads() {
        let unread = |agent: &Agent| {
            let mut read = vec![false; agent.trie.nodes.len()];
            read[0] = true;
            for mut h in (0..agent.trees.len()).flat_map(|t| particles(agent, t)).flat_map(|p| p.hist).chain([agent.history]) {
                while !std::mem::replace(&mut read[h as usize], true) {
                    h = agent.trie.parent(h);
                }
            }
            read.iter().filter(|r| !**r).count()
        };
        for domain in ["tiger-joint", "uav", "wumpus3", "rc-cap4", "pe-r2-c35"] {
            assert_eq!(unread(&searched(domain, 3, 256)), 0, "{domain}");
        }
        let problem = Problem::from_json(made(("pe-r2-c35", 3, 2, 970001, 2))).unwrap();
        let (action, briefing) = problem.history[0];
        for level in [2, 3] {
            let mut pursuit = PursuitAgent::new(problem.physics.clone(), level, 256, 6, 5, "published").unwrap();
            pursuit.update_root(action, briefing);
            pursuit.search();
            assert!(pursuit.agent.trie.nodes.len() > 10);
            assert_eq!(unread(&pursuit.agent), 0, "the authors' model, level {level}");
        }
    }
}
