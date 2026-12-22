//! IPF + RTS as published (`--planner rts --rts-published`): `baselines/rts.py` with the published backup, `PublishedParticleFilter`
//! (`belief/particle_filter.py`), the hierarchy of `experiments/bootstrapper.py`, and every level-1 model solved exactly.
//!
//! One bank per decision: the published filter (its exact inner filter for level-1 beliefs), the exact level-1 solver, and the RTS
//! solvers of the levels above, which differ only in their agent.

use std::rc::Rc;

use rustc_hash::FxHashMap;
use serde_json::{Map, Value as J};

use crate::belief::{self, Error, Model};
use crate::exact::{Exact, TIE_TOLERANCE};
use crate::num::fsum;
use crate::physics::Physics;
use crate::pyval::json_str;
use crate::rng::PyRandom;
use crate::run::{action_map, cpu_seconds, greedy_policy, loss, row_head, Args, Problem, GAMMA};

type Key = (u32, u32, u32, u8);

pub struct Rts {
    physics: Rc<dyn Physics>,
    depth: usize,
    samples: usize,
    gamma: f64,
    particles: usize,
    seed: i64,
    /// The exact level-1 solver; its filter is the published filter's exact inner filter.
    exact: Exact,
    /// The updated belief joined with its owner's frame, one model for each update: many particles ask for the same few again and again.
    updates: FxHashMap<Key, Rc<Model>>,
    policies: FxHashMap<u32, Rc<[(usize, f64)]>>,
    rewards: FxHashMap<u32, Rc<[f64]>>,
    /// `SolverBank.ordered_mass`: the canonical order of a belief's atoms, computed once per object. The indices hold for the object they were
    /// taken from, so it is the key and is kept beside them: an equal belief that lists its atoms in another order is a separate object.
    orders: FxHashMap<*const belief::Belief, (Rc<belief::Belief>, Rc<[usize]>)>,
    /// `stable_value(settings)`, compact.
    settings: String,
}

fn terminal_code(terminal: Option<bool>) -> u8 {
    match terminal {
        None => 2,
        Some(t) => t as u8,
    }
}

fn quoted(text: &str) -> String {
    let mut out = String::new();
    json_str(&mut out, text);
    out
}

impl Rts {
    pub fn new(physics: Rc<dyn Physics>, depth: usize, samples: usize, particles: usize, seed: i64, cache_size: usize) -> Rts {
        let gamma = GAMMA;
        let settings = format!(
            "[\"dict\",[[\"config\",[\"dict\",[[\"backup\",\"published\"],[\"depth\",{depth}],[\"gamma\",[\"float\",\"{}\"]],[\"observation_samples\",{samples}]]]],[\"planner\",\"RTS\"]]]",
            crate::num::float_hex(gamma)
        );
        Rts {
            exact: Exact::new(physics.clone(), depth, gamma, 10_000_000, cache_size),
            physics,
            depth,
            samples,
            gamma,
            particles,
            seed,
            updates: FxHashMap::default(),
            policies: FxHashMap::default(),
            rewards: FxHashMap::default(),
            orders: FxHashMap::default(),
            settings,
        }
    }

    // ------------------------------------------------------------ the bank

    /// `filter.action_distribution(opponent)`: uniform at level 0, the exact law at level 1, the RTS policy above.
    fn action_distribution(&mut self, opponent: &Rc<Model>) -> Result<Rc<[(usize, f64)]>, Error> {
        let frame = &opponent.frame;
        if frame.level == 0 {
            let n = frame.physics.n_actions(frame.agent);
            return Ok((0..n).map(|a| (a, 1.0 / n as f64)).collect());
        }
        if let Some(p) = self.policies.get(&opponent.cid) {
            return Ok(p.clone());
        }
        let policy = if frame.level == 1 {
            let q = self.exact.q_values(opponent, self.depth)?;
            greedy_policy(&q.iter().copied().enumerate().collect::<Vec<_>>(), TIE_TOLERANCE)
        } else {
            let values = self.values(opponent)?;
            greedy_policy(&values.iter().copied().enumerate().collect::<Vec<_>>(), 0.0)
        };
        let p: Rc<[(usize, f64)]> = belief::checked(&policy, "Policy")?.into();
        self.policies.insert(opponent.cid, p.clone());
        Ok(p)
    }

    /// `SolverBank.expected_rewards(model)`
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
            let law = self.action_distribution(opponent)?;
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

    /// `SolverBank.forget()`: every store emptied, the exact bottom level's and the model's own tables included (results never change).
    pub fn forget(&mut self) {
        self.updates.clear();
        self.policies.clear();
        self.rewards.clear();
        self.orders.clear();
        self.exact.forget();
        self.physics.forget_laws();
        belief::forget_digests();
    }

    /// `SolverBank.ordered_mass(belief)`, as indices into the belief's atoms.
    fn ordered(&mut self, b: &Rc<belief::Belief>) -> Rc<[usize]> {
        if let Some((_, order)) = self.orders.get(&Rc::as_ptr(b)) {
            return order.clone();
        }
        // The text of an atom holds the digest of its model's belief. Above level 1 that belief is solved and updated here as well, in its own
        // order, so its digest is taken in that order and the belief is encoded once. The order of a level-1 belief is read by nobody.
        for (_, opponent, _) in &b.mass {
            if opponent.frame.level > 1
                && let Some(nested) = &opponent.belief
                && !belief::has_digest(nested)
            {
                let order = self.ordered(nested);
                belief::digest_in_order(nested, &order);
            }
        }
        let order: Rc<[usize]> = belief::canonical_order(b).into();
        self.orders.insert(Rc::as_ptr(b), (b.clone(), order.clone()));
        order
    }

    fn rng(&self, labels: &str) -> PyRandom {
        PyRandom::from_text(&belief::digest_text(&format!("[{},{labels}]", self.seed)))
    }

    // ------------------------------------------------------------ the published filter

    /// `PublishedParticleFilter.initial_belief(rows)`: exact if every opponent is level 0, else N draws.
    pub fn initial_belief(&self, rows: Vec<(u32, Rc<Model>, f64)>) -> Result<Rc<belief::Belief>, Error> {
        let exact = belief::from_rows(rows)?;
        if exact.mass.iter().all(|a| a.1.frame.level == 0) {
            return Ok(exact);
        }
        let (order, d) = belief::canonical_and_digest(&exact);
        let mut rng = self.rng(&format!("\"initial-published\",\"{d}\""));
        let weights: Vec<f64> = order.iter().map(|&k| exact.mass[k].2).collect();
        let drawn = rng.choices(&weights, self.particles);
        belief::from_rows(drawn.into_iter().map(|i| {
            let (s, m, _) = &exact.mass[order[i]];
            (*s, m.clone(), 1.0)
        }))
    }

    /// The model with the belief of `filter.update(model, action, observation, terminal=...)`: no decision reads the evidence, so none is summed for a sampled update.
    pub fn update(&mut self, model: &Rc<Model>, action: usize, observation: u32, terminal: Option<bool>) -> Result<Rc<Model>, Error> {
        let key = (model.cid, action as u32, observation, terminal_code(terminal));
        if let Some(updated) = self.updates.get(&key) {
            return Ok(updated.clone());
        }
        let posterior = if model.frame.level == 1 {
            belief::update(&mut self.exact, model, action, observation, terminal)?.belief
        } else {
            self.published_update(model, action, observation, terminal)?
        };
        let updated = belief::model(&model.frame, Some(posterior));
        self.updates.insert(key, updated.clone());
        Ok(updated)
    }

    fn published_update(&mut self, model: &Rc<Model>, action: usize, observation: u32, terminal: Option<bool>) -> Result<Rc<belief::Belief>, Error> {
        let frame = model.frame.clone();
        if frame.level == 0 {
            return Err(Error::Other("ValueError: Uniform-random L0 has no belief to update".into()));
        }
        let physics = self.physics.clone();
        let me = frame.agent;
        let other = 1 - me;
        let b = model.belief.clone().unwrap();
        let order = self.ordered(&b);
        let d = belief::digest_in_order(&b, &order);
        #[cfg(test)]
        crate::tests::digest_read(&b);
        let terminal_text = match terminal {
            None => "null",
            Some(true) => "true",
            Some(false) => "false",
        };
        let mut rng = self.rng(&format!(
            "\"update-published\",\"{d}\",{},{},{},{terminal_text}",
            quoted(["i", "j"][me]),
            quoted(physics.action_name(me, action)),
            physics.obs_value(observation).stable(false)
        ));
        // `_particles`: the counts of an N-particle multiset, else N draws.
        let weights: Vec<f64> = order.iter().map(|&k| b.mass[k].2).collect();
        let total = fsum(weights.iter().copied());
        let n = self.particles;
        let counts: Vec<f64> = weights.iter().map(|w| w / total * n as f64).collect();
        let rounded: Vec<f64> = counts.iter().map(|c| c.round_ties_even()).collect();
        let particles: Vec<usize> = if rounded.iter().sum::<f64>() == n as f64 && counts.iter().zip(&rounded).all(|(c, r)| (c - r).abs() < 1e-6) {
            order.iter().zip(&rounded).flat_map(|(&k, &r)| std::iter::repeat_n(k, r as usize)).collect()
        } else {
            rng.choices(&weights, n).into_iter().map(|i| order[i]).collect()
        };
        let mut rows: Vec<(u32, Rc<Model>, f64)> = Vec::new();
        for k in particles {
            let (state, opponent, _) = &b.mass[k];
            let law = self.action_distribution(opponent)?;
            let other_action = law[rng.choose(law.iter().map(|x| x.1))].0;
            let mut joint = [0; 2];
            joint[me] = action;
            joint[other] = other_action;
            let transitions = physics.transition(*state, joint);
            let following = if transitions.len() == 1 {
                transitions[0].to
            } else {
                transitions[rng.choose(transitions.iter().map(|t| t.p))].to
            };
            let ended = physics.terminal(following);
            if terminal.is_some_and(|x| x != ended) {
                continue;
            }
            let weight = physics.observe(following, joint, me).iter().find(|o| o.0 == observation).map_or(0.0, |o| o.1);
            if weight == 0.0 {
                continue;
            }
            if opponent.frame.level == 0 || ended {
                rows.push((following, opponent.clone(), weight));
                continue;
            }
            for &(private, p_private) in physics.observe(following, joint, other).iter() {
                if p_private <= 0.0 {
                    continue;
                }
                let nested = match self.update(opponent, other_action, private, Some(false)) {
                    Ok(nested) => nested,
                    Err(Error::Unsupported(_)) => continue,
                    Err(e) => return Err(e),
                };
                #[cfg(test)]
                crate::tests::nested((opponent.cid, other_action, private), &nested);
                rows.push((following, nested, weight * p_private));
            }
        }
        if rows.is_empty() {
            return Err(Error::Unsupported(format!(
                "{}: no particle explains action={}, observation={}",
                frame.repr(),
                crate::pyval::py_str_repr(physics.action_name(me, action)),
                physics.obs_value(observation).repr()
            )));
        }
        let weights: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let drawn = rng.choices(&weights, n);
        belief::from_rows(drawn.into_iter().map(|i| (rows[i].0, rows[i].1.clone(), 1.0)))
    }

    // ------------------------------------------------------------ the RTS solver

    /// `RTSPlanner.policy_for(model)`'s values: the published RTS lookahead from the model's belief.
    pub fn values(&mut self, model: &Rc<Model>) -> Result<Vec<f64>, Error> {
        let b = model.belief.clone().unwrap();
        if b.mass.iter().any(|a| self.physics.terminal(a.0)) {
            return Err(Error::Other("ValueError: Condition on public continuation before requesting a policy".into()));
        }
        let order = self.ordered(&b);
        let d = belief::digest_in_order(&b, &order);
        #[cfg(test)]
        crate::tests::digest_read(&b);
        let text = format!("[{},{},{},\"{d}\",{}]", self.seed, quoted(["i", "j"][model.frame.agent]), model.frame.level, self.settings);
        let mut rng = PyRandom::from_text(&belief::digest_text(&text));
        self.q_values(model, self.depth, &mut rng)
    }

    fn q_values(&mut self, model: &Rc<Model>, remaining: usize, rng: &mut PyRandom) -> Result<Vec<f64>, Error> {
        let rewards = self.expected_rewards(model)?;
        if remaining == 1 {
            return Ok(rewards.to_vec());
        }
        let mut values = Vec::with_capacity(rewards.len());
        for (action, &reward) in rewards.iter().enumerate() {
            let continuation = self.continuation(model, action, remaining, rng)?;
            values.push(reward + self.gamma * continuation);
        }
        Ok(values)
    }

    /// `_observation_laws(model, action)` at the sampled observations alone: {o: P(o, continuing | b, a)}, summed in canonical order.
    pub(crate) fn observation_law(&mut self, model: &Rc<Model>, action: usize, sampled: &[u32]) -> Result<FxHashMap<u32, f64>, Error> {
        #[cfg(test)]
        crate::tests::weighed(sampled);
        let physics = self.physics.clone();
        let me = model.frame.agent;
        let b = model.belief.clone().unwrap();
        let order = self.ordered(&b);
        let total = fsum(order.iter().map(|&k| b.mass[k].2));
        let mut law: FxHashMap<u32, f64> = sampled.iter().map(|&o| (o, 0.0)).collect();
        for &k in order.iter() {
            let (state, opponent, w) = &b.mass[k];
            let other = opponent.frame.agent;
            let policy = self.action_distribution(opponent)?;
            for &(other_action, p_other) in policy.iter() {
                let mut joint = [0; 2];
                joint[me] = action;
                joint[other] = other_action;
                for t in physics.transition(*state, joint).iter() {
                    if physics.terminal(t.to) {
                        continue;
                    }
                    for &(observation, p_obs) in physics.observe(t.to, joint, me).iter() {
                        if let Some(p) = law.get_mut(&observation) {
                            *p += w / total * p_other * t.p * p_obs;
                        }
                    }
                }
            }
        }
        Ok(law)
    }

    /// `_weighted_continuation` with the published backup.
    fn continuation(&mut self, model: &Rc<Model>, action: usize, remaining: usize, rng: &mut PyRandom) -> Result<f64, Error> {
        let physics = self.physics.clone();
        let me = model.frame.agent;
        let b = model.belief.clone().unwrap();
        let order = self.ordered(&b);
        let weights: Vec<f64> = order.iter().map(|&k| b.mass[k].2).collect();
        let mut chosen: Vec<u32> = Vec::new();
        for i in rng.choices(&weights, self.samples) {
            // `tree_step(particle, action, ...)`
            let (state, opponent, _) = &b.mass[order[i]];
            let other = opponent.frame.agent;
            let policy = self.action_distribution(opponent)?;
            let other_action = policy[rng.choose(policy.iter().map(|x| x.1))].0;
            let mut joint = [0; 2];
            joint[me] = action;
            joint[other] = other_action;
            let transitions = physics.transition(*state, joint);
            let next = if transitions.len() == 1 {
                &transitions[0]
            } else {
                &transitions[rng.choose(transitions.iter().map(|t| t.p))]
            };
            let following = next.to;
            let terminal = physics.terminal(following);
            // The other agent's own observation is read by nobody; its random number is drawn, so that a seed keeps the observations it samples
            // for i. The other agent's model is not advanced here; the successor belief does that itself (rts.py since dfb169e).
            if opponent.frame.level > 0 && !terminal && next.several(&*physics, joint, other) {
                rng.random();
            }
            if terminal {
                continue;
            }
            let own = physics.observe(following, joint, me);
            let observation = if own.len() == 1 {
                own[0].0
            } else {
                own[rng.choose(own.iter().map(|x| x.1))].0
            };
            if !chosen.contains(&observation) {
                chosen.push(observation);
            }
        }
        if chosen.is_empty() {
            return Ok(0.0);
        }
        let law = self.observation_law(model, action, &chosen)?;
        let mut total = 0.0;
        for observation in chosen {
            let successor = self.update(model, action, observation, Some(false))?;
            let q = self.q_values(&successor, remaining - 1, rng)?;
            let mut best = q[0];
            for &v in &q[1..] {
                if v > best {
                    best = v;
                }
            }
            total += law[&observation] * best;
        }
        Ok(total)
    }
}

/// `HierarchyBuilder.build`: the initial belief of every (agent, level) up to i's level, by the published filter.
pub fn build(rts: &Rts, physics: &Rc<dyn Physics>, level: usize) -> Result<Rc<Model>, Error> {
    let mut beliefs: FxHashMap<(usize, usize), Option<Rc<belief::Belief>>> = FxHashMap::default();
    fn create(
        rts: &Rts,
        who: usize,
        lvl: usize,
        physics: &Rc<dyn Physics>,
        beliefs: &mut FxHashMap<(usize, usize), Option<Rc<belief::Belief>>>,
    ) -> Result<(), Error> {
        if beliefs.contains_key(&(who, lvl)) {
            return Ok(());
        }
        if lvl == 0 {
            beliefs.insert((who, 0), None);
            return Ok(());
        }
        let other = 1 - who;
        for (a, b) in [(who, other), (other, who)] {
            let _ = b;
            for lower in 0..lvl {
                create(rts, a, lower, physics, beliefs)?;
            }
        }
        // nested_levels: one level below, weight 1.
        let lower = lvl - 1;
        let opponent = belief::model(&belief::frame(other, lower, physics), beliefs[&(other, lower)].clone());
        let rows = physics.initial().iter().map(|&(s, p)| (s, opponent.clone(), p * 1.0 / 1.0)).collect();
        beliefs.insert((who, lvl), Some(rts.initial_belief(rows)?));
        Ok(())
    }
    create(rts, 0, level, physics, &mut beliefs)?;
    Ok(belief::model(&belief::frame(0, level, physics), beliefs[&(0, level)].clone()))
}

/// `decide` with `--planner rts --rts-published`.
pub fn decide(problem: &Problem, args: &Args) -> Result<Map<String, J>, String> {
    if !args.has("rts-published") || args.str_or("particle-filter", "sampled") != "sampled" {
        return Err("unimplemented: IPF + RTS other than --rts-published with the sampled filter".into());
    }
    let budget = args.int("budget", 0);
    let seed = args.int("seed", 0);
    let particles = args.int("particles", 0);
    if particles == 0 {
        return Err("unimplemented: IPF + RTS with exact beliefs".into());
    }
    if problem.json.contains_key("q_shared") {
        return Err("unimplemented: q_shared rows".into());
    }
    if args.str_or("compression", "stratified") != "stratified" {
        return Err("ValueError: Head-tail compression is an I-POMCP arm with particles".into());
    }
    let physics = problem.physics.clone();
    let mut row = row_head(problem, "rts", budget, seed, args.int("modeled", 0), particles);
    row.insert("particle_filter".into(), J::from("sampled"));
    row.insert("rts_variant".into(), J::from("published"));
    let wide = match problem.json.get("prior") {
        None | Some(J::Null) => None,
        Some(p) => {
            if p["kind"] != "wide" || problem.level != 2 {
                return Err(format!("ValueError: Unknown prior {p}"));
            }
            Some((p["M"].as_u64().unwrap() as usize, p.get("w0").and_then(J::as_f64).unwrap_or(0.0)))
        }
    };
    if let Some(p) = problem.json.get("prior").filter(|p| !p.is_null()) {
        row.insert("prior".into(), p.clone());
    }
    let mut rts = Rts::new(physics.clone(), problem.horizon, budget as usize, particles as usize, seed, args.int("reference-cache", 200_000) as usize);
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
    let mut model = match build(&rts, &physics, problem.level) {
        Ok(m) => m,
        Err(e) => return failure(&mut row, e),
    };
    if let Some((m_count, w0)) = wide {
        let exact = belief::from_rows(crate::exact::prior_rows(&physics, m_count, w0)).map_err(|e| e.to_string())?;
        if Some(&*belief::digest_of(&exact)) != problem.json["prior_digest"].as_str() {
            return Err("ValueError: The rebuilt wide prior does not match the problem's prior digest".into());
        }
        let rows = crate::exact::prior_rows(&physics, m_count, w0);
        let b = rts.initial_belief(rows).map_err(|e| e.to_string())?;
        model = belief::model(&model.frame, Some(b));
    }
    let cold = args.has("cold");
    if cold {
        row.insert("cold".into(), J::Bool(true));
    }
    // A lost belief records the phase that was running ("updates", the replay, or "decision") and its CPU seconds.
    let phase_failure = |row: &mut Map<String, J>, e: Error, phase: &str, started: f64| {
        let elapsed = cpu_seconds() - started;
        let mut out = failure(row, e)?;
        out.insert("failed_in".into(), J::from(phase));
        out.insert("failed_cpu_seconds".into(), J::from(elapsed));
        Ok::<_, String>(out)
    };
    let started = cpu_seconds();
    for &(action, observation) in &problem.history {
        match rts.update(&model, action, observation, Some(false)) {
            Ok(updated) => model = updated,
            Err(e) => return phase_failure(&mut row, e, "updates", started),
        }
    }
    if cold {
        rts.forget();
    }
    let started = cpu_seconds();
    let values = match rts.values(&model) {
        Ok(v) => v,
        Err(e) => return phase_failure(&mut row, e, "decision", started),
    };
    let values: Vec<(usize, f64)> = values.into_iter().enumerate().collect();
    let policy = greedy_policy(&values, 0.0);
    // The clock stops once the decision has its policy, as release 11's decision phase ends after policy_for (greedy_policy of the values);
    // scoring against the reference and writing the row stay outside it.
    let cpu = cpu_seconds() - started;
    row.insert("loss".into(), loss(&*physics, &policy, &problem.q));
    row.insert("policy".into(), action_map(&*physics, &policy));
    row.insert("values".into(), action_map(&*physics, &values));
    row.insert("cpu_seconds".into(), J::from(cpu));
    row.insert("root_support".into(), J::from(model.belief.as_ref().unwrap().mass.len()));
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{made, nested_models, replayed, start_counting, MADE};

    #[test]
    fn a_cold_start_empties_every_store() {
        for (case, problem) in MADE.iter().zip(MADE.map(made)) {
            let (mut rts, model) = [16, 64, 512].into_iter().find_map(|particles| replayed(&problem, 4, particles)).unwrap();
            let _ = rts.values(&model);
            assert!([rts.updates.len(), rts.policies.len(), rts.rewards.len(), rts.orders.len()].iter().all(|&n| n > 0), "{case:?}");
            rts.forget();
            assert_eq!([rts.updates.len(), rts.policies.len(), rts.rewards.len(), rts.orders.len()], [0; 4], "{case:?}");
        }
    }

    /// Many particles ask for one nested update: each gets the one model that the store holds, and none is joined again.
    #[test]
    fn an_update_makes_its_model_once() {
        for (case, particles) in [(("tiger-joint", 4, 2, 970001, 2), 64), (("uav", 3, 2, 970201, 2), 512)] {
            let (mut rts, model) = replayed(&made(case), 1, particles).unwrap();
            start_counting();
            rts.values(&model).unwrap();
            let (rows, updates, objects) = nested_models();
            println!("{case:?}: {rows} rows, {updates} nested updates, {objects} models");
            assert!(rows > 5 * updates && objects == updates, "{case:?}: {rows} rows, {updates} nested updates, {objects} models");
        }
    }

    /// One belief held by an agent of level 2 and by one of level 3: the updated belief is the same, and each gets it in a frame of its own.
    #[test]
    fn an_update_keeps_the_frame_of_the_model_that_asked() {
        for case in [("tiger-joint", 4, 2, 970001, 2), ("uav", 3, 2, 970201, 2)] {
            let (mut rts, model) = replayed(&made(case), 4, 64).unwrap();
            let physics = model.frame.physics.clone();
            let mut j = model.belief.as_ref().unwrap().mass[0].1.clone();
            while j.frame.level > 2 {
                j = j.belief.as_ref().unwrap().mass[0].1.clone();
            }
            assert_eq!(j.frame.level, 2);
            let holders = [2, 3].map(|level| belief::model(&belief::frame(j.frame.agent, level, &physics), j.belief.clone()));
            let observations = physics.all_observations(j.frame.agent);
            let asked: Vec<(usize, u32)> = (0..physics.n_actions(j.frame.agent)).flat_map(|a| observations.iter().map(move |&o| (a, o))).collect();
            let mut compared = 0;
            for round in 0..2 {
                for &(action, o) in &asked {
                    let [Ok(low), Ok(high)] = holders.each_ref().map(|holder| rts.update(holder, action, o, Some(false))) else { continue };
                    for (updated, holder) in [(&low, &holders[0]), (&high, &holders[1])] {
                        assert!(Rc::ptr_eq(&updated.frame, &holder.frame), "{case:?}, round {round}: a model in the frame of another");
                        assert_eq!(updated.cid, belief::model(&holder.frame, updated.belief.clone()).cid);
                    }
                    assert_eq!(low.belief.as_ref().unwrap().cid, high.belief.as_ref().unwrap().cid, "{case:?}");
                    compared += 1;
                }
            }
            assert!(compared > 4, "{case:?}: {compared}");
        }
    }
}
