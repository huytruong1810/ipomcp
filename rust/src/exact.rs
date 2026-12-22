//! The exact I-POMDP solver (`reference/best_response.py`, `reference/exact_agent.py`) and the `reference` command
//! (`experiments/reachable_decisions.py`: `reference`, `history`; `experiments/wide_prior.py`; `wumpus_qualification.nested_levels`).
//!
//! Every intentional agent, real or modeled, plays the uniform law over the exact maximizers (relative tolerance 1e-9) of its H-step
//! problem, solved by enumeration against its own exactly solved lower levels. Values depend only on the contents of beliefs, so the
//! caches are keyed by content; clearing a cache changes cost only.

use std::rc::Rc;

use indexmap::IndexMap;
use rustc_hash::FxHashMap;
use serde_json::{Map, Value as J};

use crate::belief::{self, Ctx, Error, FilterState, Model};
use crate::num::{fsum, py_sum};
use crate::physics::{make_physics, Physics};
use crate::rng::PyRandom;
use crate::run::{cpu_seconds, greedy_policy, Args, GAMMA};

/// `oracle.REFERENCE_BRANCHES`: the guard of the real agent's exact updates.
pub const REFERENCE_BRANCHES: usize = 50_000_000;
/// `BestResponseReference(max_branches=10_000_000)`.
const ENUMERATION_BRANCHES: usize = 10_000_000;
pub const TIE_TOLERANCE: f64 = 1e-9;

/// `branches(model, action)`: expected reward, and (own observation, probability, successor model) per observation.
pub struct Branches {
    pub reward: f64,
    pub successors: Vec<(u32, f64, Rc<Model>)>,
}

/// A bank of exact agents: the filter (exact, the bank's policy provider) and the reference's caches.
pub struct Exact {
    pub physics: Rc<dyn Physics>,
    pub horizon: usize,
    pub gamma: f64,
    pub filter: FilterState,
    cache_size: usize,
    q: FxHashMap<(u32, usize), Rc<[f64]>>,
    branches: FxHashMap<(u32, usize), Rc<Branches>>,
    #[cfg(feature = "reference-trace")]
    trace: Trace,
}

impl Exact {
    /// `SolverBank.forget()` of the exact solver: posteriors, values, branches and the model's own tables emptied (results never change).
    pub fn forget(&mut self) {
        #[cfg(feature = "reference-trace")]
        if self.trace.skip_clear {
            return;
        }
        self.filter.clear();
        self.q.clear();
        self.branches.clear();
        self.physics.forget_laws();
    }
}

impl Ctx for Exact {
    fn filter(&mut self) -> &mut FilterState {
        &mut self.filter
    }

    /// `SolverBank.policy`: the exact solver of the model's frame, `greedy_policy(q_values(model), TIE_TOLERANCE)`.
    fn policy(&mut self, model: &Rc<Model>) -> Result<Vec<(usize, f64)>, Error> {
        let horizon = self.horizon;
        let q = self.q_values(model, horizon)?;
        let values: Vec<(usize, f64)> = q.iter().copied().enumerate().collect();
        Ok(greedy_policy(&values, TIE_TOLERANCE))
    }
}

pub fn max_first(values: &[f64]) -> f64 {
    let mut best = values[0];
    for &v in &values[1..] {
        if v > best {
            best = v;
        }
    }
    best
}

impl Exact {
    pub fn new(physics: Rc<dyn Physics>, horizon: usize, gamma: f64, max_branches: usize, cache_size: usize) -> Exact {
        Exact {
            physics,
            horizon,
            gamma,
            filter: FilterState::exact(max_branches),
            cache_size,
            q: FxHashMap::default(),
            branches: FxHashMap::default(),
            #[cfg(feature = "reference-trace")]
            trace: Trace::default(),
        }
    }

    /// `q_values(model, horizon)`: one value per action of the model's agent.
    pub fn q_values(&mut self, model: &Rc<Model>, horizon: usize) -> Result<Rc<[f64]>, Error> {
        if let Some(q) = self.q.get(&(model.cid, horizon)) {
            return Ok(q.clone());
        }
        let n = self.physics.n_actions(model.frame.agent);
        let q: Rc<[f64]> = match horizon {
            0 => vec![0.0; n].into(),
            1 => self.immediate(model)?.into(),
            _ => {
                let mut values = Vec::with_capacity(n);
                for action in 0..n {
                    let branches = self.branches(model, action)?;
                    let mut terms = Vec::with_capacity(branches.successors.len());
                    for (_, p, successor) in branches.successors.iter() {
                        let q = self.q_values(successor, horizon - 1)?;
                        terms.push(p * max_first(&q));
                    }
                    values.push(branches.reward + self.gamma * fsum(terms));
                }
                values.into()
            }
        };
        if self.q.len() >= self.cache_size {
            self.q.clear();
            #[cfg(feature = "reference-trace")]
            {
                self.trace.counts[1] += 1;
            }
        }
        #[cfg(feature = "reference-trace")]
        {
            self.trace.counts[0] += 1;
        }
        self.q.insert((model.cid, horizon), q.clone());
        Ok(q)
    }

    /// `_immediate(model)`: E[R | b, a] for every action.
    fn immediate(&mut self, model: &Rc<Model>) -> Result<Vec<f64>, Error> {
        let physics = self.physics.clone();
        let mut values = Vec::with_capacity(physics.n_actions(model.frame.agent));
        for action in 0..physics.n_actions(model.frame.agent) {
            // Stored branches hold the same sum.
            let stored = self.branches.get(&(model.cid, action)).map(|b| b.reward);
            values.push(match stored {
                Some(reward) => reward,
                None => expected_reward(self, &*physics, model, action)?,
            });
        }
        Ok(values)
    }

    /// `branches(model, action)` (`_enumerate` with the bank's action law, expanded).
    pub fn branches(&mut self, model: &Rc<Model>, action: usize) -> Result<Rc<Branches>, Error> {
        if let Some(b) = self.branches.get(&(model.cid, action)) {
            return Ok(b.clone());
        }
        let physics = self.physics.clone();
        // The value of the last step is the expected reward: where it is stored, the same terms are not summed again.
        let reward = self.q.get(&(model.cid, 1)).map(|q| q[action]);
        let b = Rc::new(branches(self, &*physics, model, action, ENUMERATION_BRANCHES, reward)?);
        if self.branches.len() >= self.cache_size {
            self.branches.clear();
            #[cfg(feature = "reference-trace")]
            {
                self.trace.counts[3] += 1;
            }
        }
        #[cfg(feature = "reference-trace")]
        {
            self.trace.counts[2] += 1;
        }
        self.branches.insert((model.cid, action), b.clone());
        Ok(b)
    }
}

/// `BestResponseReference._immediate(model)` with `c` the bank (its filter's action laws).
pub fn immediate<C: Ctx + ?Sized>(c: &mut C, physics: &dyn Physics, model: &Rc<Model>) -> Result<Vec<f64>, Error> {
    (0..physics.n_actions(model.frame.agent)).map(|action| expected_reward(c, physics, model, action)).collect()
}

/// E[R | b, a] of one action.
fn expected_reward<C: Ctx + ?Sized>(c: &mut C, physics: &dyn Physics, model: &Rc<Model>, action: usize) -> Result<f64, Error> {
    let me = model.frame.agent;
    let belief = model.belief.clone().unwrap();
    let mut terms = Vec::new();
    for (state, opponent, prior) in belief.mass.iter() {
        let law = belief::action_distribution(c, opponent)?;
        for &(other_action, mass) in law.iter() {
            let mut joint = [0; 2];
            joint[me] = action;
            joint[opponent.frame.agent] = other_action;
            for t in physics.transition(*state, joint).iter() {
                terms.push(prior * mass * t.p * t.r[me]);
            }
        }
    }
    Ok(fsum(terms))
}

/// `BestResponseReference.branches(model, action)` with `c` the bank, under its branch budget `max_branches`; `reward` is its expected reward if the
/// caller holds it.
pub fn branches<C: Ctx + ?Sized>(c: &mut C, physics: &dyn Physics, model: &Rc<Model>, action: usize, max_branches: usize, reward: Option<f64>) -> Result<Branches, Error> {
    let me = model.frame.agent;
    let belief = model.belief.clone().unwrap();
    let mut rewards = Vec::new();
    let mut terminal_mass = Vec::new();
    let mut rows: IndexMap<u32, Vec<(u32, Rc<Model>, f64)>> = IndexMap::new();
    let mut count = 0usize;
    for (state, opponent, prior) in belief.mass.iter() {
        let other = opponent.frame.agent;
        let law = belief::action_distribution(c, opponent)?;
        for &(other_action, policy_mass) in law.iter() {
            let mut joint = [0; 2];
            joint[me] = action;
            joint[other] = other_action;
            for t in physics.transition(*state, joint).iter() {
                let event = prior * policy_mass * t.p;
                if reward.is_none() {
                    rewards.push(event * t.r[me]);
                }
                if physics.terminal(t.to) {
                    terminal_mass.push(event);
                    continue;
                }
                let advanced: Vec<(Rc<Model>, f64)> = if opponent.frame.level == 0 {
                    vec![(opponent.clone(), 1.0)]
                } else {
                    let private = physics.observe(t.to, joint, other);
                    let mut out = Vec::with_capacity(private.len());
                    for &(o, p) in private.iter() {
                        out.push((belief::advance(c, opponent, other_action, o, Some(false))?, p));
                    }
                    out
                };
                let own = physics.observe(t.to, joint, me);
                for (next, private_mass) in &advanced {
                    for &(observation, likelihood) in own.iter() {
                        count += 1;
                        if count > max_branches {
                            return Err(Error::Budget("Reference branch budget exceeded".into()));
                        }
                        rows.entry(observation).or_default().push((t.to, next.clone(), event * private_mass * likelihood));
                    }
                }
            }
        }
    }
    let mut successors = Vec::with_capacity(rows.len());
    for (observation, entries) in rows {
        let p = fsum(entries.iter().map(|e| e.2));
        successors.push((observation, p, belief::model(&model.frame, Some(belief::from_rows(entries)?))));
    }
    let total = fsum(successors.iter().map(|s| s.1).chain(terminal_mass.iter().copied()));
    if (total - 1.0).abs() > f64::max(1e-12 * f64::max(total.abs(), 1.0), 1e-12) {
        return Err(Error::Other("ValueError: Reference branches do not conserve probability".into()));
    }
    Ok(Branches { reward: reward.unwrap_or_else(|| fsum(rewards)), successors })
}

/// `nested_levels(level)`: each level k >= 1 models the other agent at level k - 1.
fn nested_levels(level: usize) -> Vec<Vec<(usize, f64)>> {
    (0..=level).map(|k| if k == 0 { vec![] } else { vec![(k - 1, 1.0)] }).collect()
}

/// `build_exact_agent(...)`: the initial belief of every (agent, level) up to i's level; returns i's model.
pub fn build(physics: &Rc<dyn Physics>, level: usize) -> Rc<Model> {
    let nested = nested_levels(level);
    let prior = physics.initial();
    let mut beliefs: FxHashMap<(usize, usize), Option<Rc<belief::Belief>>> = FxHashMap::default();
    fn create(
        who: usize,
        lvl: usize,
        physics: &Rc<dyn Physics>,
        nested: &[Vec<(usize, f64)>],
        prior: &[(u32, f64)],
        beliefs: &mut FxHashMap<(usize, usize), Option<Rc<belief::Belief>>>,
    ) {
        if beliefs.contains_key(&(who, lvl)) {
            return;
        }
        if lvl == 0 {
            beliefs.insert((who, 0), None);
            return;
        }
        let other = 1 - who;
        for lower in 0..lvl {
            create(who, lower, physics, nested, prior, beliefs);
            create(other, lower, physics, nested, prior, beliefs);
        }
        let weights = &nested[lvl];
        let total = py_sum(&weights.iter().map(|w| w.1).collect::<Vec<_>>());
        let mut rows = Vec::new();
        for &(lower, mass) in weights {
            if mass == 0.0 {
                continue;
            }
            let frame = belief::frame(other, lower, physics);
            let opponent = belief::model(&frame, beliefs[&(other, lower)].clone());
            rows.extend(prior.iter().map(|&(s, p)| (s, opponent.clone(), p * mass / total)));
        }
        beliefs.insert((who, lvl), Some(belief::from_rows(rows).expect("a prior")));
    }
    create(0, level, physics, &nested, &prior, &mut beliefs);
    belief::model(&belief::frame(0, level, physics), beliefs[&(0, level)].clone())
}

/// `wide_prior.opponent_models`: (model of j, weight) for j level 0 (weight w0, if positive), then M level-1 models.
fn opponent_models(physics: &Rc<dyn Physics>, m_count: usize, w0: f64) -> Vec<(Rc<Model>, f64)> {
    let prior = physics.initial();
    assert_eq!(prior.len(), 2, "The wide-prior grid is defined for two-state domains");
    let (s0, s1) = (prior[0].0, prior[1].0);
    let i_level0 = belief::model(&belief::frame(0, 0, physics), None);
    let mut models = Vec::new();
    if w0 > 0.0 {
        models.push((belief::model(&belief::frame(1, 0, physics), None), w0));
    }
    for m in 0..m_count {
        let p = (m as f64 + 0.5) / m_count as f64;
        let b = belief::from_rows(vec![(s0, i_level0.clone(), p), (s1, i_level0.clone(), 1.0 - p)]).expect("a prior");
        models.push((belief::model(&belief::frame(1, 1, physics), Some(b)), (1.0 - w0) / m_count as f64));
    }
    models
}

pub fn prior_rows(physics: &Rc<dyn Physics>, m_count: usize, w0: f64) -> Vec<(u32, Rc<Model>, f64)> {
    let models = opponent_models(physics, m_count, w0);
    let mut rows = Vec::new();
    for &(s, p) in physics.initial().iter() {
        for (model, w) in &models {
            rows.push((s, model.clone(), p * w));
        }
    }
    rows
}

enum HistoryError {
    Ended(String),
    Failed(Error),
}

impl From<Error> for HistoryError {
    fn from(e: Error) -> Self {
        HistoryError::Failed(e)
    }
}

/// `history(physics, steps, seed, ModeledAgent(bank, start))`.
fn history(bank: &mut Exact, steps: usize, seed: i64, mut opponent: Rc<Model>) -> Result<Vec<(usize, u32)>, HistoryError> {
    let physics = bank.physics.clone();
    let mut world = PyRandom::from_text(&format!("reachable/{seed}"));
    let mut script = PyRandom::from_text(&format!("reachable/script/{seed}"));
    let initial = physics.initial();
    let weights: Vec<f64> = initial.iter().map(|x| x.1).collect();
    let mut state = initial[world.choices(&weights, 1)[0]].0;
    let sample = |law: &[(u32, f64)], rng: &mut PyRandom| -> u32 {
        if law.len() == 1 {
            return law[0].0;
        }
        let w: Vec<f64> = law.iter().map(|x| x.1).collect();
        law[rng.choices(&w, 1)[0]].0
    };
    let mut out = Vec::new();
    for _ in 0..steps {
        // ModeledAgent.act: the policy's actions sorted by their text.
        let policy: Vec<(usize, f64)> = if opponent.frame.level == 0 {
            (0..physics.n_actions(1)).map(|a| (a, 1.0)).collect()
        } else {
            belief::action_distribution(bank, &opponent)?.to_vec()
        };
        let mut actions = policy.clone();
        actions.sort_by(|a, b| physics.action_name(1, a.0).cmp(physics.action_name(1, b.0)));
        let w: Vec<f64> = actions.iter().map(|a| a.1).collect();
        let other = actions[world.choices(&w, 1)[0]].0;
        let safe: Vec<usize> =
            (0..physics.n_actions(0)).filter(|&a| !physics.transition(state, [a, other]).iter().any(|t| physics.terminal(t.to))).collect();
        if safe.is_empty() {
            return Err(HistoryError::Ended("Every action of i ends the episode".into()));
        }
        let joint = [safe[script.choice(safe.len())], other];
        let law = physics.transition(state, joint);
        state = if law.len() == 1 {
            law[0].to
        } else {
            let w: Vec<f64> = law.iter().map(|t| t.p).collect();
            law[world.choices(&w, 1)[0]].to
        };
        if physics.terminal(state) {
            return Err(HistoryError::Ended("The episode ended during the history".into()));
        }
        let observation = sample(&physics.observe(state, joint, 0), &mut world);
        out.push((joint[0], observation));
        let private = sample(&physics.observe(state, joint, 1), &mut world);
        if opponent.frame.level > 0 {
            opponent = belief::advance(bank, &opponent, other, private, Some(false))?;
        }
    }
    Ok(out)
}

/// The `reference` command's row.
pub fn reference_command(args: &Args) -> Result<Map<String, J>, String> {
    let domain = args.get("domain").ok_or("--domain is required")?.to_string();
    let level = args.int("level", -1);
    let horizon = args.int("horizon", -1);
    let seed = args.int("seed", 0);
    let mut steps = args.int("steps", 0);
    if args.has("digest-only") || args.str_or("opponent-horizon", "fixed") != "fixed" {
        return Err("unimplemented: reference --digest-only or --opponent-horizon shared".into());
    }
    let cache_size = args.int("reference-cache", 200_000) as usize;
    let prior = args.get("prior-m").map(|m| (m.parse::<usize>().unwrap(), args.float("prior-w0", 0.0)));
    let mut head = Map::new();
    head.insert("domain".into(), J::from(domain.clone()));
    head.insert("level".into(), J::from(level));
    head.insert("horizon".into(), J::from(horizon));
    head.insert("seed".into(), J::from(seed));
    let prior_json = |(m, w0): (usize, f64)| {
        let mut p = Map::new();
        p.insert("kind".into(), J::from("wide"));
        p.insert("M".into(), J::from(m));
        p.insert("w0".into(), J::from(w0));
        J::Object(p)
    };
    if level < 2 {
        return Err("ValueError: Reachable decisions need an intentional opponent: level >= 2".into());
    }
    let (level, horizon) = (level as usize, horizon as usize);
    let physics = make_physics(&domain)?;
    let mut bank = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, cache_size);
    let mut agent = build(&physics, level);
    let mut extra = Map::new();
    let start = match prior {
        None => {
            let b = agent.belief.as_ref().unwrap();
            b.mass.iter().map(|a| a.1.clone()).find(|m| m.frame.level == level - 1).unwrap()
        }
        Some((m_count, w0)) => {
            if level != 2 {
                return Err("ValueError: The wide prior is defined for i at level 2 (j at level 1 or 0)".into());
            }
            let rows = prior_rows(&physics, m_count, w0);
            agent = belief::model(&agent.frame, Some(bank.filter.initial_belief(rows).map_err(|e| e.to_string())?));
            let models = opponent_models(&physics, m_count, w0);
            let mut rng = PyRandom::from_text(&format!("reachable/opponent/{seed}"));
            let weights: Vec<f64> = models.iter().map(|m| m.1).collect();
            let start = models[rng.choices(&weights, 1)[0]].0.clone();
            let exact_prior = belief::from_rows(prior_rows(&physics, m_count, w0)).map_err(|e| e.to_string())?;
            extra.insert("prior".into(), prior_json((m_count, w0)));
            extra.insert("prior_digest".into(), J::from(belief::digest_of(&exact_prior).to_string()));
            extra.insert("true_opponent_level".into(), J::from(start.frame.level));
            let p = match &start.belief {
                None => J::Null,
                Some(b) => {
                    let first = physics.initial()[0].0;
                    let hit: Vec<f64> = b.mass.iter().filter(|a| a.0 == first).map(|a| a.2).collect();
                    let all: Vec<f64> = b.mass.iter().map(|a| a.2).collect();
                    J::from(py_sum(&hit) / py_sum(&all))
                }
            };
            extra.insert("true_opponent_p".into(), p);
            start
        }
    };
    let taken = match args.get("history-from") {
        None => match history(&mut bank, steps as usize, seed, start) {
            Ok(h) => h,
            Err(HistoryError::Ended(text)) => {
                head.insert("steps".into(), J::from(steps));
                head.insert("ended".into(), J::from(text));
                if let Some(p) = prior {
                    head.insert("prior".into(), prior_json(p));
                }
                return Ok(head);
            }
            Err(HistoryError::Failed(e)) => return Err(e.to_string()),
        },
        Some(path) => {
            let problem: J = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| e.to_string())?;
            let mut out = Vec::new();
            for step in problem["history"].as_array().ok_or("a history")? {
                let name = step[0].as_str().ok_or("an action")?;
                let a = physics.action_index(0, name).ok_or("an action of i")?;
                out.push((a, physics.obs_id(&crate::pyval::V::from_json(&step[1]))));
            }
            steps = out.len() as i64;
            extra.remove("true_opponent_level");
            extra.remove("true_opponent_p");
            extra.insert("history_given".into(), J::Bool(true));
            out
        }
    };
    for &(action, observation) in &taken {
        let posterior = belief::update(&mut bank, &agent, action, observation, Some(false)).map_err(|e| e.to_string())?;
        agent = belief::model(&agent.frame, Some(posterior.belief));
    }
    let cold = args.has("cold");
    #[cfg(feature = "reference-trace")]
    bank.trace_replayed(cold)?;
    if cold {
        bank.forget();
    }
    #[cfg(feature = "reference-trace")]
    bank.trace_cleared(&agent, horizon)?;
    let started = cpu_seconds();
    let q = bank.q_values(&agent, horizon).map_err(|e| e.to_string())?;
    #[cfg(not(feature = "reference-trace"))]
    let cpu = cpu_seconds() - started;
    #[cfg(feature = "reference-trace")]
    let ended = cpu_seconds();
    #[cfg(feature = "reference-trace")]
    let cpu = ended - started;
    #[cfg(feature = "reference-trace")]
    bank.trace_ended(&domain, args.get("history-from"), cold, started, ended)?;
    if args.has("again") {
        // The same decision once more, as a later one of the same game finds it: with the laws of the physics, and with nothing else.
        bank.filter.clear();
        bank.q.clear();
        bank.branches.clear();
        let started = cpu_seconds();
        let later = bank.q_values(&agent, horizon).map_err(|e| e.to_string())?;
        let cpu = cpu_seconds() - started;
        if later != q {
            return Err("ValueError: A later decision came out in another way than the first".into());
        }
        extra.insert("again".into(), serde_json::json!({"cpu_seconds": cpu}));
    }
    let b = agent.belief.as_ref().unwrap();
    head.insert("steps".into(), J::from(steps));
    head.insert(
        "history".into(),
        J::Array(taken.iter().map(|&(a, o)| J::Array(vec![J::from(physics.action_name(0, a)), physics.obs_value(o).to_json()])).collect()),
    );
    head.insert("q".into(), J::Object(q.iter().enumerate().map(|(a, &v)| (physics.action_name(0, a).to_string(), J::from(v))).collect()));
    head.insert("reference_cpu_seconds".into(), J::from(cpu));
    head.insert("support".into(), J::from(b.mass.len()));
    head.insert("digest".into(), J::from(belief::digest_of(b).to_string()));
    for (k, v) in extra {
        head.insert(k, v);
    }
    if cold {
        head.insert("cold".into(), J::Bool(true));
    }
    Ok(head)
}

/// Checks of the cold path, only with `--features reference-trace`; the timed program is built without it and holds none of this.
/// - IPOMCP_TRACE_REFERENCE=FILE appends one JSON line to FILE: the stores after the replay, after clearing, at the solve's start (with
///   whether the root's values were already stored) and at its end, beside the very clock readings that the row's time is made of;
/// - IPOMCP_REFERENCE_WARM=1 (without --cold) solves once before the clock, so that the timed solve finds its values (a positive control);
/// - IPOMCP_REFERENCE_SKIP_CLEAR=1 (with --cold) leaves the stores as the replay left them (a negative control: the check must fail it).
#[cfg(feature = "reference-trace")]
#[derive(Default)]
struct Trace {
    /// q and branch entries computed, and clears of each cache at its size limit: q computed, q clears, branches computed, branch clears.
    counts: [u64; 4],
    file: Option<std::ffi::OsString>,
    warm: bool,
    skip_clear: bool,
    points: Vec<J>,
}

#[cfg(feature = "reference-trace")]
impl Exact {
    /// One point: the size of every store and the counts so far, taken outside the timed interval. Filter entries are inserted on a miss
    /// and removed only by `forget`, so their sizes count what was computed between two points.
    fn trace_point(&mut self, moment: &str, root_stored: Option<bool>) {
        if self.trace.file.is_none() {
            return;
        }
        let (updates, advances, policies, atoms) = self.filter.sizes();
        let [transitions, observations, texts] = self.physics.laws_stored();
        let counts = self.trace.counts;
        let mut point = serde_json::json!({
            "moment": moment,
            "filter_updates": updates, "filter_advances": advances, "filter_policies": policies, "filter_atoms": atoms,
            "q_entries": self.q.len(), "branch_entries": self.branches.len(),
            "transition_laws": transitions, "observation_laws": observations, "state_texts": texts,
            "q_computed": counts[0], "q_clears": counts[1], "branches_computed": counts[2], "branch_clears": counts[3],
        });
        if let Some(stored) = root_stored {
            point["root_stored"] = J::Bool(stored);
        }
        self.trace.points.push(point);
    }

    fn trace_replayed(&mut self, cold: bool) -> Result<(), String> {
        let on = |name: &str| std::env::var(name).is_ok_and(|v| v == "1");
        self.trace.file = std::env::var_os("IPOMCP_TRACE_REFERENCE");
        self.trace.warm = on("IPOMCP_REFERENCE_WARM");
        self.trace.skip_clear = on("IPOMCP_REFERENCE_SKIP_CLEAR");
        if self.trace.warm && cold {
            return Err("IPOMCP_REFERENCE_WARM is a check without --cold".into());
        }
        if self.trace.skip_clear && !cold {
            return Err("IPOMCP_REFERENCE_SKIP_CLEAR is a check with --cold".into());
        }
        self.trace_point("after the replay", None);
        Ok(())
    }

    fn trace_cleared(&mut self, agent: &Rc<Model>, horizon: usize) -> Result<(), String> {
        self.trace_point("after clearing", None);
        if self.trace.warm {
            self.q_values(agent, horizon).map_err(|e| e.to_string())?;
        }
        let stored = self.q.contains_key(&(agent.cid, horizon));
        self.trace_point("at the solve's start", Some(stored));
        Ok(())
    }

    fn trace_ended(&mut self, domain: &str, history_from: Option<&str>, cold: bool, started: f64, ended: f64) -> Result<(), String> {
        self.trace_point("at the solve's end", None);
        let Some(path) = &self.trace.file else { return Ok(()) };
        let argv: Vec<String> = std::env::args().collect();
        let line = serde_json::json!({"pid": std::process::id(), "argv": argv, "domain": domain, "history_from": history_from,
                                      "cold": cold, "warm": self.trace.warm, "skip_clear": self.trace.skip_clear, "clock_start": started, "clock_end": ended,
                                      "reference_cpu_seconds": ended - started, "points": self.trace.points});
        use std::io::Write as _;
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| e.to_string())?;
        writeln!(file, "{line}").map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::make_physics;

    /// The two sums of an expected reward have the same bits, and the function that comes second takes the stored number, here a marked one.
    #[test]
    fn an_expected_reward_is_summed_once() {
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for domain in ["tiger-joint", "uav", "wumpus3", "rc-cap4", "pe-r2-c35"] {
            belief::reset();
            let physics = make_physics(domain).unwrap();
            let model = build(&physics, 3);
            let mut bank = Exact::new(physics.clone(), 2, GAMMA, REFERENCE_BRANCHES, 200_000);
            let n = physics.n_actions(0);
            let alone = bank.immediate(&model).unwrap();
            let within: Vec<f64> = (0..n).map(|a| bank.branches(&model, a).unwrap().reward).collect();
            assert_eq!(bits(&alone), bits(&within), "{domain}");
            let marked: Vec<f64> = (0..n).map(|a| 7e6 + a as f64).collect();
            bank.forget();
            bank.q.insert((model.cid, 1), marked.clone().into());
            assert!((0..n).all(|a| bank.branches(&model, a).unwrap().reward == marked[a]), "{domain}");
            bank.forget();
            for (a, &reward) in marked.iter().enumerate() {
                bank.branches.insert((model.cid, a), Rc::new(Branches { reward, successors: vec![] }));
            }
            assert_eq!(bank.immediate(&model).unwrap(), marked, "{domain}");
        }
    }
}
