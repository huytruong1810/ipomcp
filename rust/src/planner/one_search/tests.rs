//! The search against the exact solver, at every round of every decision: the margins, the intervals, the set of every model, and at the end
//! every history. The problems are made here, on the variants of the domains, so no belief of a study can occur.
//!
//! `ONE_SEARCH_CHECK="DOMAIN LEVEL HORIZON STEPS SEEDS;..."` (SEEDS as FIRST-LAST) runs other problems with `cargo test ... more_problems`.

use std::collections::{BTreeMap, HashSet};

use super::batch::{Batch, Size, Standing};
use super::command::{known_digests, refuse_known, replayed_exactly};
use super::proof::Own;
use super::*;
use crate::num::argmax;
use crate::belief::{self, Ctx};
use crate::domains::{pe_goals, Joint, Native, PursuitEvasion, RunnerChaser, Tiger, Uav, PE_BLOCKED, PE_CHASER_STARTS, PE_RUNNER_STARTS};
use crate::exact::{build, Exact, REFERENCE_BRANCHES};
use crate::planner::made::history;
use crate::planner::variants;
use crate::pyval::V;
use crate::rng::PyRandom;
use crate::run::GAMMA;

/// A small domain made at random, for what the five domains show rarely: policies that change with every observation, observations that only
/// some of the other agent's actions can cause, ties, episodes that end. The rewards depend on both actions.
struct Small {
    seed: u64,
    states: usize,
    actions: [usize; 2],
    observations: usize,
    ends: bool,
    /// By (state, joint action): (next state, probability).
    moves: Vec<Vec<(u8, f64)>>,
    /// By (next state, joint action, agent): the law of the observation.
    seen: Vec<Vec<f64>>,
    /// By (state, joint action): the rewards of both agents, and what the next state adds to them.
    rewards: Vec<[f64; 2]>,
    goals: Vec<[f64; 2]>,
}

impl Small {
    fn new(seed: u64) -> Small {
        let mut rng = PyRandom::from_text(&format!("one-search/small/{seed}"));
        let (states, observations) = (2 + rng.choice(3), 2 + rng.choice(2));
        let actions = [2 + rng.choice(2), 2 + rng.choice(2)];
        let (ends, whole, noise) = (states > 2 && rng.choice(3) == 0, rng.choice(2) == 0, [0.0, 0.1, 0.3][rng.choice(3)]);
        let rows = states * actions[0] * actions[1];
        let mut moves = Vec::new();
        for _ in 0..rows {
            let (to, other) = (rng.choice(states) as u8, rng.choice(states) as u8);
            moves.push(if to == other || rng.choice(3) == 0 { vec![(to, 1.0)] } else { vec![(to, 0.7), (other, 0.3)] });
        }
        let mut seen = Vec::new();
        for _ in 0..2 * rows {
            // Mostly one observation, or no sign at all.
            let sign = rng.choice(observations);
            seen.push(if rng.choice(4) == 0 {
                vec![1.0 / observations as f64; observations]
            } else {
                (0..observations).map(|o| if o == sign { 1.0 - noise } else { noise / (observations - 1) as f64 }).collect()
            });
        }
        let mut reward = || if whole { rng.choice(7) as f64 - 3.0 } else { 8.0 * rng.random() - 4.0 };
        let rewards = (0..rows).map(|_| [reward(), reward()]).collect();
        let goals = (0..states).map(|_| [reward(), reward()]).collect();
        Small { seed, states, actions, observations, ends, moves, seen, rewards, goals }
    }

    fn row(&self, state: u8, joint: Joint) -> usize {
        (state as usize * self.actions[0] + joint[0]) * self.actions[1] + joint[1]
    }
}

impl Native for Small {
    type S = u8;
    fn identity(&self) -> (&'static str, &'static str, V) {
        ("tests", "Small", V::Int(self.seed as i64))
    }
    fn actions(&self, agent: usize) -> &'static [&'static str] {
        &["a", "b", "c"][..self.actions[agent]]
    }
    fn initial(&self) -> Vec<(u8, f64)> {
        let n = self.states - self.ends as usize;
        (0..n).map(|k| (k as u8, 1.0 / n as f64)).collect()
    }
    fn transition(&self, state: &u8, joint: Joint) -> Vec<(u8, f64)> {
        self.moves[self.row(*state, joint)].clone()
    }
    fn observation(&self, following: &u8, joint: Joint, agent: usize) -> Vec<(V, f64)> {
        let law = &self.seen[2 * self.row(*following, joint) + agent];
        law.iter().enumerate().filter(|x| *x.1 > 0.0).map(|(o, &p)| (V::Int(o as i64), p)).collect()
    }
    fn reward(&self, state: &u8, joint: Joint, following: &u8, agent: usize) -> f64 {
        self.rewards[self.row(*state, joint)][agent] + self.goals[*following as usize][agent]
    }
    fn terminal(&self, state: &u8) -> bool {
        self.ends && *state as usize == self.states - 1
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        let ends = |list: &[[f64; 2]]| list.iter().map(|x| x[agent]).fold((f64::INFINITY, f64::NEG_INFINITY), |m, x| (min(m.0, x), max(m.1, x)));
        let (rewards, goals) = (ends(&self.rewards), ends(&self.goals));
        (rewards.0 + goals.0, rewards.1 + goals.1)
    }
    fn all_observations(&self, _agent: usize) -> Vec<V> {
        (0..self.observations).map(|o| V::Int(o as i64)).collect()
    }
    fn value(&self, state: &u8) -> V {
        V::Int(*state as i64)
    }
}

/// A variant of `variants::physics`; "small", a domain made at random; or "any-..." for a domain of the study with sensors, rewards or starts
/// drawn by the seed.
fn physics_of(domain: &str, seed: u64) -> Rc<dyn Physics> {
    let mut rng = PyRandom::from_text(&format!("one-search/{domain}/{seed}"));
    let mut between = |lo: f64, hi: f64| lo + (hi - lo) * rng.random();
    let name = format!("{domain}-{seed}");
    fn tables<D: Native + 'static>(domain: D, name: &str) -> Rc<dyn Physics> {
        Rc::new(crate::physics::Tables::new(domain, name))
    }
    match domain {
        "small" => tables(Small::new(seed), &name),
        "any-tiger" => {
            let growl = [between(0.55, 0.97), between(0.55, 0.97)];
            tables(Tiger { growl, creak: between(0.4, 0.97), solo_penalty: between(0.0, 10.0).round(), ..Tiger::joint(between(5.0, 60.0).round()) }, &name)
        }
        "any-uav" => {
            let (uav_accuracy, target_accuracy) = (between(0.4, 0.97), between(0.4, 0.97));
            let (spot_reward, step_cost, cell) = (between(10.0, 100.0).round(), between(0.0, 10.0).round(), between(0.0, 9.0) as i64);
            tables(Uav { start: (cell / 3, cell % 3), uav_accuracy, target_accuracy, spot_reward, step_cost, ..Uav::default() }, &name)
        }
        "any-rc" => loop {
            let made = RunnerChaser::new(["cap3", "cap4", "cap7"][between(0.0, 3.0) as usize]).unwrap();
            let cells = (made.height * made.width) as f64;
            let start = (between(0.0, cells) as i64, between(0.0, cells) as i64);
            let free = |cell: &i64| !made.blocked.contains(cell) && !made.safe.contains(cell);
            if start != made.start && start.0 != start.1 && free(&start.0) && free(&start.1) {
                let name = format!("{domain}-{}-{}-{}", made.layout, start.0, start.1);
                break tables(RunnerChaser { start, ..made }, &name);
            }
        },
        "any-pe" => loop {
            let (runner, chaser_start) = (PE_RUNNER_STARTS[between(0.0, 6.0) as usize], between(0.0, 64.0) as i64);
            // Never the study's own starts.
            if chaser_start != runner && !PE_BLOCKED.contains(&chaser_start) && !PE_CHASER_STARTS.contains(&chaser_start) {
                let goals = pe_goals(runner).iter().copied().filter(|&g| g != chaser_start).collect();
                let name = format!("{domain}-{runner}-{chaser_start}");
                break tables(PursuitEvasion { chaser_start, goals, ..PursuitEvasion::new(runner, PE_CHASER_STARTS[0]).unwrap() }, &name);
            }
        },
        _ => variants::physics(domain).unwrap(),
    }
}

/// A decision of agent i after some steps.
struct Case {
    model: Rc<Model>,
    history: Vec<(usize, u32)>,
    /// The probability of what i saw, given its actions.
    probability: f64,
}

/// `steps` steps of agent i: its own actions uniform, its observations drawn from its own belief, no episode that has ended.
fn played(physics: &Rc<dyn Physics>, level: usize, horizon: usize, steps: usize, seed: u64) -> Option<Case> {
    let mut rng = PyRandom::from_text(&format!("one-search/{}/{level}/{horizon}/{steps}/{seed}", physics.name()));
    let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX);
    'again: for _ in 0..50 {
        let mut case = Case { model: build(physics, level), history: Vec::new(), probability: 1.0 };
        for _ in 0..steps {
            let action = rng.choice(physics.n_actions(0));
            // A nested model may hold an observation impossible that i's belief allows; such a history is no problem.
            let Ok(branches) = exact.branches(&case.model, action) else { continue 'again };
            if branches.successors.is_empty() {
                continue 'again;
            }
            let weights: Vec<f64> = branches.successors.iter().map(|s| s.1).collect();
            let (observation, p, next) = branches.successors[rng.choices(&weights, 1)[0]].clone();
            case.history.push((action, observation));
            case.probability *= p;
            case.model = next;
        }
        return Some(case);
    }
    None
}

/// The exact solver beside a search.
struct Judge {
    exact: Exact,
    physics: Rc<dyn Physics>,
    /// By item: the model it stands for and its exact set of best actions.
    items: Vec<(Rc<Model>, u32)>,
    /// The state of every item when it was checked last.
    seen: Vec<u32>,
    checks: u64,
}

const EPS: f64 = 1e-8;

impl Judge {
    fn new(physics: &Rc<dyn Physics>, horizon: usize) -> Judge {
        let exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX);
        Judge { exact, physics: physics.clone(), items: Vec::new(), seen: Vec::new(), checks: 0 }
    }

    fn model(&self, agent: usize, level: usize, atoms: impl IntoIterator<Item = (u32, Rc<Model>, f64)>) -> Rc<Model> {
        belief::model(&belief::frame(agent, level, &self.physics), Some(belief::from_rows(atoms).unwrap()))
    }

    fn learn_items(&mut self, minds: &Minds) -> Result<(), String> {
        while self.items.len() < minds.items.len() {
            let x = self.items.len() as u32;
            let item = &minds.items[x as usize];
            let model = match &item.kind {
                Kind::Random => belief::model(&belief::frame(item.agent, 0, &self.physics), None),
                Kind::Point { .. } | Kind::Met(Met::Belief(_)) | Kind::Mind { .. } => {
                    let random = self.items[minds.random[1 - item.agent] as usize].0.clone();
                    self.model(item.agent, 1, states(minds, x).into_iter().map(|(s, p)| (s, random.clone(), p)))
                }
                Kind::Tree(_) | Kind::Met(_) if item.after.is_some() => {
                    let (before, action, observation) = item.after.unwrap();
                    let before = self.items[before as usize].0.clone();
                    belief::advance(&mut self.exact, &before, action, observation, Some(false)).map_err(|e| e.to_string())?
                }
                Kind::Tree(_) | Kind::Met(_) => {
                    let atoms = minds.trees.values().flatten().find(|found| found.0 == x).expect("the atoms of an item").1.clone();
                    self.model(item.agent, item.level, atoms.iter().map(|&(s, m, w)| (s, self.items[m as usize].0.clone(), w)))
                }
            };
            let set = if item.level == 0 {
                (1 << self.physics.n_actions(item.agent)) - 1
            } else {
                self.exact.policy(&model).map_err(|e| e.to_string())?.iter().fold(0, |m, &(a, _)| m | 1 << a)
            };
            self.items.push((model, set));
            self.seen.push(u32::MAX);
        }
        Ok(())
    }

    /// Everything that the search claims now, `q` being the exact values of the root's actions and `scale` the probability of the past.
    fn check(&mut self, minds: &mut Minds, t: &Tree, q: &[f64], scale: f64) -> Result<(), String> {
        self.learn_items(minds)?;
        let n = q.len();
        let (least, most) = minds.late_afresh(t, None).0;
        if least > scale * (1.0 + 1e-9) || most < scale * (1.0 - 1e-9) {
            return Err(format!("the past has probability {scale}, not between {least} and {most}"));
        }
        let best = q[argmax(q.iter().copied()).unwrap()];
        let set = (0..n).filter(|&a| q[a] >= best - TIE_TOLERANCE * max(1.0, best.abs())).fold(0u32, |m, a| m | 1 << a);
        let eps = EPS * max(1.0, best.abs());
        for x in 0..n {
            for b in (0..n).filter(|&b| b != x) {
                // With sums made wrong on purpose only what was worked out afresh has to hold.
                let kept: &[(&str, &Vec<f64>)] = if minds.skew == 0.0 { &[("margin", &t.margin), ("latest margin", &t.latest)] } else { &[] };
                for (name, margins) in kept.iter().chain(&[("proven margin", &t.proven)]) {
                    if margins[x * n + b] > (q[x] - q[b] + eps) * scale {
                        return Err(format!("{name} of {x} over {b} is {} and the exact difference {} times {scale}", margins[x * n + b], q[x] - q[b]));
                    }
                }
            }
            // While mass waits in the past the root's intervals hold the rest alone.
            if minds.skew == 0.0 && !Minds::waits(t) && (t.nodes[0].lo[x] > (q[x] + eps) * scale || t.nodes[0].up[x] < (q[x] - eps) * scale) {
                return Err(format!("the interval [{}, {}] of action {x} does not hold {}", t.nodes[0].lo[x], t.nodes[0].up[x], q[x]));
            }
        }
        if t.verdict.certain & !set != 0 || set & !t.verdict.possible != 0 {
            return Err(format!("the verdict {:?} against the best actions {set:b} of {q:?}", t.verdict));
        }
        let (leader, regret) = minds.standing(t);
        if best - q[leader] > regret + eps {
            return Err(format!("the leader {leader} loses {} and its certified regret is {regret}", best - q[leader]));
        }
        for (x, item) in minds.items.iter().enumerate() {
            if self.seen[x] == item.version {
                continue;
            }
            self.seen[x] = item.version;
            let (set, possible) = (self.items[x].1, item.possible);
            if set & !possible != 0 || (item.done && set != possible) {
                return Err(format!("item {x} of level {} holds {possible:b} (final: {}) and its best actions are {set:b}", item.level, item.done));
            }
        }
        self.checks += 1;
        Ok(())
    }

    /// The intervals of every history of the decision's own search and of every search inside a model, and those of every level-1 model.
    fn check_histories(&mut self, minds: &Minds, t: &Tree) -> Result<(), String> {
        self.learn_items(minds)?;
        if minds.skew == 0.0 {
            self.check_tree(t)?;
        }
        for (k, x) in minds.items.iter().enumerate() {
            match &x.kind {
                Kind::Tree(Some(inner)) if minds.skew == 0.0 => self.check_tree(inner)?,
                Kind::Random | Kind::Tree(_) | Kind::Met(_) | Kind::Mind { .. } => {}
                Kind::Point { point, .. } => {
                    let q = self.exact.q_values(&self.items[k].0, minds.horizon).map_err(|e| e.to_string())?;
                    let (lo, up) = minds.floor[x.agent].interval(*point);
                    for (a, q) in q.iter().enumerate() {
                        let eps = EPS * max(1.0, q.abs());
                        if lo[a] > q + eps || up[a] < q - eps {
                            return Err(format!("model {k}, action {a}: [{}, {}] does not hold {q}", lo[a], up[a]));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Against the exact values of the mass that arrived at each history.
    fn check_tree(&mut self, t: &Tree) -> Result<(), String> {
        for (n, node) in t.nodes.iter().enumerate() {
            let atoms: Vec<(u32, Rc<Model>, f64)> =
                node.entries.iter().flat_map(|e| e.mass.iter().map(|&(s, w)| (s, self.items[e.item as usize].0.clone(), w))).collect();
            if atoms.is_empty() {
                continue;
            }
            let total: f64 = atoms.iter().map(|x| x.2).sum();
            let model = self.model(t.agent, t.level, atoms);
            let q = self.exact.q_values(&model, node.r).map_err(|e| e.to_string())?;
            for (a, q) in q.iter().enumerate() {
                let eps = EPS * max(1.0, q.abs());
                if node.lo[a] > q * total + eps || node.up[a] < q * total - eps {
                    return Err(format!("history {n}, action {a}: [{}, {}] does not hold {}", node.lo[a], node.up[a], q * total));
                }
            }
        }
        Ok(())
    }
}

/// The lower ends of the mass that waits under an opened action belong to one policy, whose action depends on the history alone: they are
/// worked out again here from the actions at the histories. How many were compared.
fn check_policy(minds: &mut Minds, t: &Tree) -> Result<u64, String> {
    let (mut known, mut compared, others) = (FxHashMap::default(), 0, minds.side[t.agent].others);
    for (n, node) in t.nodes.iter().enumerate() {
        for a in (0..node.acts.len()).filter(|&a| node.acts[a].opened) {
            for entry in node.entries.iter().filter(|e| e.passed >> a & 1 == 0) {
                for b in bits(minds.items[entry.item as usize].possible) {
                    let value: f64 = entry.mass.iter().map(|&(s, w)| w * followed(minds, t, &mut known, n as u32, a, s, b)).sum();
                    let kept = entry.lo[a * others + b];
                    if (value - kept).abs() > EPS * max(1.0, value.abs()) {
                        return Err(format!("history {n}, action {a}: the policy returns {value} against an item that plays {b}, not {kept}"));
                    }
                    compared += 1;
                }
            }
        }
    }
    Ok(compared)
}

/// From state `s` at history `n`, the other playing `b` now and the worst later: the return of `a` and then of the action at each history.
fn followed(minds: &mut Minds, t: &Tree, known: &mut FxHashMap<(u32, u32), f64>, n: u32, a: usize, s: u32, b: usize) -> f64 {
    let node = &t.nodes[n as usize];
    let others = minds.side[t.agent].others;
    if !node.acts[a].opened {
        return minds.side[t.agent].pair(node.r, s).lo[a * others + b];
    }
    let event = minds.side[t.agent].event(s, a, b);
    let mut later = 0.0;
    for x in event.next.iter() {
        for &(o, p) in x.own.iter() {
            let kid = node.acts[a].kids.iter().find(|k| k.0 == o).expect("a history of this action").1;
            let worst = match known.get(&(kid, x.to)) {
                Some(&worst) => worst,
                None => {
                    let act = t.nodes[kid as usize].act_lo;
                    let worst = (0..others).map(|b| followed(minds, t, known, kid, act, x.to, b)).fold(f64::INFINITY, min);
                    known.insert((kid, x.to), worst);
                    worst
                }
            };
            later += x.p * p * worst;
        }
    }
    event.reward + minds.gamma * later
}

/// One decision with every check, from i's belief or from the start of the game. The rounds checked, or what is wrong.
fn examine(physics: &Rc<dyn Physics>, horizon: usize, case: &Case, config: &Config, from_start: bool) -> Result<u64, String> {
    examine_with(physics, horizon, case, config, from_start, 0.0).map(|x| x.0)
}

/// The same with the sums that are kept made wrong by `skew`: also in how many rounds they claimed more than what is true.
fn examine_with(physics: &Rc<dyn Physics>, horizon: usize, case: &Case, config: &Config, from_start: bool, skew: f64) -> Result<(u64, u64), String> {
    if config.batch {
        return examine_batches(physics, horizon, case, config, from_start).map(|x| (x, 0));
    }
    let mut judge = Judge::new(physics, horizon);
    let q = judge.exact.q_values(&case.model, horizon).map_err(|e| e.to_string())?;
    let mut minds = Minds::new(physics, horizon, GAMMA, config.clone());
    minds.skew = skew;
    let tree = if from_start { minds.root_since(&build(physics, case.model.frame.level), &case.history) } else { minds.root_of(&case.model) };
    let mut tree = tree.map_err(|e| e.to_string())?;
    let scale = if from_start { case.probability } else { 1.0 };
    let (mut wrong, mut false_claims) = (None, 0);
    let finished = minds.run(&mut tree, u64::MAX, |minds, tree| {
        if wrong.is_some() {
            // A search that goes on with a wrong number may never end.
            minds.cap.products = 0;
        } else {
            wrong = judge.check(minds, tree, &q, scale).and_then(|_| check_policy(minds, tree)).and_then(|_| if skew == 0.0 { minds.check_kept(tree) } else { Ok(()) }).err();
            let n = q.len();
            false_claims += (0..n * n).any(|k| k / n != k % n && tree.margin[k] > (q[k / n] - q[k % n]) * scale + 1e-7) as u64;
        }
    });
    if let Some(wrong) = wrong {
        return Err(wrong);
    }
    if !finished.map_err(|e| e.to_string())? {
        return Err("the search stopped without a proof".into());
    }
    if config.set && tree.verdict.certain != tree.verdict.possible {
        return Err("the whole set was asked for".into());
    }
    judge.check_histories(&minds, &tree)?;
    for level in 1..LEVELS {
        // Whatever was not looked at may still do everything.
        let unseen = minds.items.iter().filter(|x| x.level == level && matches!(x.kind, Kind::Met(_)));
        let (count, untouched) = unseen.fold((0, true), |(k, all), x| (k + 1, all && x.version == 0 && x.possible.count_ones() as usize == minds.side[x.agent].n));
        if !untouched || count + minds.counts.looked[level] != minds.counts.met[level] || (count > 0 && config.eager) {
            return Err(format!("level {level}: {count} models were not looked at, {} were, {} were met", minds.counts.looked[level], minds.counts.met[level]));
        }
    }
    for agent in 0..2 {
        minds.floor[agent].check_plans(&mut minds.side[agent])?;
    }
    for x in 0..minds.items.len() {
        let Kind::Tree(place) = &mut minds.items[x].kind else { continue };
        let inner = place.take().expect("a search inside a model");
        check_policy(&mut minds, &inner)?;
        if skew == 0.0 {
            minds.check_kept(&inner)?;
        }
        minds.items[x].kind = Kind::Tree(Some(inner));
    }
    Ok((judge.checks, false_claims))
}

/// The belief over states of a model of level 1.
fn states(minds: &Minds, x: u32) -> Vec<(u32, f64)> {
    let agent = minds.items[x as usize].agent;
    match minds.items[x as usize].kind {
        Kind::Point { belief, .. } | Kind::Met(Met::Belief(belief)) => minds.floor[agent].support(belief).to_vec(),
        Kind::Mind { mind, .. } => minds.one[agent].as_ref().unwrap().table.belief(mind),
        _ => panic!("not of level 1"),
    }
}

/// The sum of the absolute differences between two beliefs. Equal models may be two items, if a probability lies where its rounded digits change.
fn apart(minds: &Minds, one: &[Atom], other: &[Atom]) -> f64 {
    let mut groups: Vec<Atom> = Vec::new();
    let mut found: FxHashMap<(u32, u32), usize> = FxHashMap::default();
    for (sign, list) in [(1.0, one), (-1.0, other)] {
        for &(s, m, w) in list {
            let k = found.get(&(s, m)).copied().or_else(|| (0..groups.len()).find(|&k| groups[k].0 == s && alike(minds, groups[k].1, m)));
            let k = k.unwrap_or(groups.len());
            if k == groups.len() {
                groups.push((s, m, 0.0));
            }
            found.insert((s, m), k);
            groups[k].2 += sign * w;
        }
    }
    groups.iter().map(|x| x.2.abs()).sum()
}

fn alike(minds: &Minds, x: u32, y: u32) -> bool {
    let place = |x: u32| (minds.items[x as usize].agent, minds.items[x as usize].level);
    let belief = |x: u32| match minds.items[x as usize].level {
        1 => states(minds, x).into_iter().map(|(s, p)| (s, 0, p)).collect(),
        _ => minds.trees.values().flatten().find(|found| found.0 == x).map_or(Vec::new(), |found| found.1.to_vec()),
    };
    x == y || (place(x) == place(y) && apart(minds, &belief(x), &belief(y)) <= 1e-11)
}

/// One decision in rounds: the verdict, agent i's belief, every history of every pass, the leads at the roots, the answer after every
/// round, and the set of every model.
fn examine_batches(physics: &Rc<dyn Physics>, horizon: usize, case: &Case, config: &Config, from_start: bool) -> Result<u64, String> {
    let mut judge = Judge::new(physics, horizon);
    let q = judge.exact.q_values(&case.model, horizon).map_err(|e| e.to_string())?;
    let mut minds = Minds::new(physics, horizon, GAMMA, config.clone());
    let v = if from_start { minds.decide_in_batches(&build(physics, case.model.frame.level), &case.history) } else { minds.decide_in_batches(&case.model, &[]) };
    let v = v.map_err(|e| e.to_string())?;
    let mut atoms = minds.atoms_of(&case.model).map_err(|e| e.to_string())?;
    atoms.iter_mut().for_each(|x| x.0 = minds.side[case.model.frame.agent].first(x.0));
    judge.learn_items(&minds)?;
    let best_of = |q: &[f64]| {
        let best = q[argmax(q.iter().copied()).unwrap()];
        (0..q.len()).filter(|&a| q[a] >= best - TIE_TOLERANCE * max(1.0, best.abs())).fold(0u32, |m, a| m | 1 << a)
    };
    let set = best_of(&q);
    if v.certain & !set != 0 || set & !v.possible != 0 || v.certain == 0 || (config.set && v.certain != v.possible) {
        return Err(format!("the verdict {v:?} against the best actions {set:b} of {q:?}"));
    }
    for (x, item) in minds.items.iter().enumerate() {
        let (set, possible) = (judge.items[x].1, item.possible);
        if set & !possible != 0 || (item.done && set != possible) {
            return Err(format!("item {x} of level {} holds {possible:b} (final: {}) and its best actions are {set:b}", item.level, item.done));
        }
    }
    // From the start of the game as well the search has the exact belief, up to rounding.
    let mut checks = 0;
    let mut passes = std::mem::take(&mut minds.batch.passes);
    let decided = (case.model.frame.agent, case.model.frame.level);
    for (k, (_, root, g)) in passes.iter().filter(|x| x.0 == decided).enumerate() {
        let off = apart(&minds, g.root(*root).1, &by_item(atoms.clone()).0);
        if off > 1e-11 {
            return Err(format!("the belief at the decision is off by {off}"));
        }
        // The first look is at the tables alone.
        if config.settle_first && (k > 0 || decided.1 == 1) && g.claims().any(|x| x.1.iter().any(|x| !minds.items[x.1 as usize].done)) {
            return Err("a model that was met is open, and all had to be solved".into());
        }
    }
    // After every round the values lie in their intervals, and the answer loses no more than is said and rules out no best action.
    let best = q[argmax(q.iter().copied()).unwrap()];
    let eps = EPS * max(1.0, best.abs());
    for (k, round) in minds.batch.rounds.iter().enumerate() {
        let (values, Standing { leader, loss, verdict }) = (&round.values, round.standing);
        let held = q.iter().zip(values).all(|(q, v)| v.0 <= q + eps && q - eps <= v.1);
        if !held || best - q[leader] > loss + eps || verdict.certain & !set != 0 || set & !verdict.possible != 0 {
            return Err(format!("round {k} says {values:?}, {:?} and the values are {q:?}", round.standing));
        }
    }
    // Every lead that the answer has taken in, against the values; and it is what agent i's lower policy, as it is then, leaves of it.
    let own = q.len();
    for (k, [taken, again]) in minds.batch.taken.iter().enumerate() {
        if let Some(j) = (0..own * own).find(|&j| j / own != j % own && (taken[j] > q[j / own] - q[j % own] + eps || (taken[j] - again[j]).abs() > eps)) {
            return Err(format!("state {k} says that {} leads {} by at least {}, with the lower policy by {}, and the values are {q:?}", j / own, j % own, taken[j], again[j]));
        }
    }
    // A batch goes on as long as it has fewer models than were asked for or, with `Config::paid`, has cost less than its round before it.
    for (k, Size { few, models, counts }) in minds.batch.sizes.iter().enumerate() {
        let cost = |c: &Counts| [c.rows, c.updates, c.vectors, c.plans, c.lookups, c.asked, c.scaled].iter().flatten().sum::<u64>();
        let (solved, pass) = (counts.len() - 2, cost(&counts[1]) - cost(&counts[0]));
        let goes_on = |many: usize| many < *few || (config.paid && cost(&counts[many + 1]) - cost(&counts[1]) < pass);
        if (0..solved).any(|many| !goes_on(many)) || (solved < *models && goes_on(solved)) {
            return Err(format!("batch {k} has {solved} of {models} models, {few} were asked for and its round has cost {pass}"));
        }
    }
    let last = minds.batch.standing.ok_or("no answer")?;
    if last != minds.batch.rounds.last().ok_or("no round")?.standing || last.loss != 0.0 || v.certain >> last.leader & 1 == 0 || last.verdict.certain & v.certain != v.certain {
        return Err(format!("the search ends with {v:?} and tells {last:?}"));
    }
    if (config.settle_first || config.settle_late) && minds.batch.rounds.len() != 1 {
        return Err(format!("{} rounds without an open model", minds.batch.rounds.len()));
    }
    let inside = (2..LEVELS).flat_map(|level| (0..2).map(move |agent| (agent, level)));
    let graphs = passes.iter().map(|(who, root, g)| (*who, Some(*root), g)).chain(inside.map(|who| (who, None, &minds.batch.graphs[who.1])));
    for ((agent, level), root, g) in graphs {
        for (n, (r, atoms, lo, up)) in g.claims().enumerate() {
            if root.is_none() && atoms.iter().any(|x| minds.items[x.1 as usize].agent == agent) {
                continue;
            }
            let model = judge.model(agent, level, atoms.iter().map(|&(s, m, w)| (s, judge.items[m as usize].0.clone(), w)));
            let q = judge.exact.q_values(&model, r).map_err(|e| e.to_string())?;
            for (a, &q) in q.iter().enumerate() {
                let eps = EPS * max(1.0, q.abs());
                if lo[a] > q + eps || up[a] < q - eps {
                    return Err(format!("level {level}, history {n}, action {a}: [{}, {}] does not hold {q}", lo[a], up[a]));
                }
            }
            if root.is_some_and(|root| root as usize == n) {
                let margins = g.root(root.unwrap()).0;
                let own = q.len();
                if let Some(k) = (0..own * own).find(|&k| k / own != k % own && margins[k] > q[k / own] - q[k % own] + EPS * max(1.0, q[k / own].abs())) {
                    return Err(format!("level {level}: the lead of {} over {} is at least {} and in truth {}", k / own, k % own, margins[k], q[k / own] - q[k % own]));
                }
            }
            checks += 1;
        }
    }
    let other = |level: usize| if (decided.1 - level) % 2 == 0 { decided.0 } else { 1 - decided.0 };
    passes.iter_mut().try_for_each(|(who, _, g)| minds.audit(g, *who))?;
    for level in 2..decided.1 {
        let mut g = std::mem::take(&mut minds.batch.graphs[level]);
        minds.audit(&mut g, (other(level), level))?;
    }
    let rounds: Vec<_> = passes.iter().zip(&minds.batch.begins).filter(|x| x.0 .0 == decided).map(|((_, root, g), begin)| (*root, g, begin)).collect();
    minds.audit_kept(decided.0, &rounds)?;
    if let Some(part) = config.threshold.filter(|_| decided.1 > 1) {
        let passes: Vec<_> = passes.iter().filter(|x| x.0 == decided).map(|x| (x.1, &x.2)).collect();
        minds.audit_likely(decided, &passes, part as f64)?;
        return Ok(checks);
    }
    if config.likeliest && decided.1 > 1 {
        let (_, root, g) = passes.iter().rfind(|x| x.0 == decided).ok_or("no pass")?;
        first_models(&minds, g.root(*root).1)?;
        return Ok(checks);
    }
    // No model of a batch is narrower than the level of `batch_of`. With one best action the open widths add up to at least its lead in every round, and
    // at most 2K models are solved, those on the way included, K being the least number such that the largest widths of all others add up to at most half
    // of `Config::part` of the lead.
    let lead = (0..q.len()).filter(|&a| set >> a & 1 == 0).map(|a| best - q[a]).fold(f64::INFINITY, min);
    let mut widest: Vec<f64> = minds.batch.widest.values().copied().collect();
    widest.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let (mut others, mut few) = (0.0, widest.len());
    while few > 0 && others + widest[widest.len() - few] <= config.part * lead / 2.0 {
        others += widest[widest.len() - few];
        few -= 1;
    }
    let solved: usize = minds.batch.rounds.iter().map(|r| r.on_the_way + r.batch.as_ref().map_or(0, |b| b.solved)).sum();
    for Batch { gap, room, own, open, level, narrowest, solved, .. } in minds.batch.rounds.iter().filter_map(|r| r.batch.as_ref()) {
        if *narrowest < level - minds.even[decided.0] || (!config.set && set.count_ones() == 1 && *open < lead * (1.0 - 1e-9)) {
            return Err(format!("a batch of {solved} models from {narrowest} on, the level is {level}, all open ones add up to {open} and the lead is {lead}"));
        }
        // Nothing that is open is left out.
        if own + open < gap + room - eps {
            return Err(format!("{own} and the open models, {open}, are less than the gap {gap} and the room {room}"));
        }
    }
    if !config.set && set.count_ones() == 1 && solved > 2 * few {
        return Err(format!("{solved} models were solved, and {few} are enough for the lead {lead}"));
    }
    Ok(checks)
}

/// `Config::likeliest`: the first 1, 2, 4, ... models of the belief are solved, the most likely first, among equally likely ones the first that was met.
/// Each time a round follows, unless all of the new ones were solved before. Of the others nothing was read, unless one was solved behind the root.
fn first_models(minds: &Minds, atoms: &[Atom]) -> Result<(), String> {
    let mut chances: BTreeMap<u32, f64> = BTreeMap::new();
    atoms.iter().for_each(|x| *chances.entry(x.1).or_default() += x.2);
    let before = |x: u32, y: u32| (chances[&x] - chances[&y]).abs() <= 1e-12 && x < y || chances[&x] > chances[&y] + 1e-12;
    let place = |x: u32| chances.keys().filter(|&&y| before(y, x)).count();
    let (firsts, all) = (&minds.batch.firsts, chances.len());
    let doubled = |k: usize| firsts[k][0] == if k == 0 { 1 } else { min(2.0 * firsts[k - 1][0] as f64, all as f64) as usize };
    let left_out = |k: usize| firsts[k][1] == firsts[k + 1][1] && firsts[k][2] != firsts[k][0] - if k == 0 { 0 } else { firsts[k - 1][0] };
    if !(0..firsts.len()).all(doubled) || (1..firsts.len()).any(|k| firsts[k][0] == firsts[k - 1][0] || left_out(k - 1)) {
        return Err(format!("of {all} models the first {firsts:?} were solved"));
    }
    let many = firsts.last().map_or(0, |x| x[0]);
    for &x in chances.keys() {
        let item = &minds.items[x as usize];
        let read = match item.kind {
            Kind::Mind { seen, .. } => seen,
            Kind::Met(_) => minds.batch.roots.contains_key(&x) || !matches!(item.kind, Kind::Met(Met::Atoms(_)) | Kind::Met(Met::Belief(_))),
            _ => true,
        };
        if !item.done && (place(x) < many || read) {
            return Err(format!("model {x}, the {}th of {all}, is not solved after the first {many}; looked at: {read}", place(x) + 1));
        }
    }
    Ok(())
}

/// The settings that the checks go through in turn: every order at every place, every switch, and mixtures.
fn settings() -> Vec<Config> {
    let mut out = Vec::new();
    for (k, &top) in [Order::Pair, Order::Upper, Order::Both].iter().enumerate() {
        for (j, &low) in [Order::Upper, Order::Pair, Order::Both].iter().enumerate() {
            let mut inside = [[Order::Pair, Order::Both, Order::Upper][(k + j) % 3]; LEVELS];
            inside[1] = low;
            out.push(Config {
                top,
                inside,
                set: (k + j) % 2 == 1,
                half: k == 1,
                own_first: j == 2,
                branch: (k + 2 * j) % 4 == 3,
                single: (2 * k + j) % 4 == 1,
                settle_first: k == 2 && j == 2,
                eager: (k + j) % 2 == 0 && k != 1,
                share: k != 2 || j == 0,
                shared: (k != 2 || j == 0) && (k + j) % 2 == 0,
                merge: j != k,
                reuse: j == 1,
                proven: (k + j) % 3 == 1,
                joint: (2 * k + j) % 3 == 1,
                open_past: (k + j) % 2 == 0,
                ..Config::default()
            });
        }
    }
    out.insert(0, Config::default());
    out
}

/// `met`: the problems so far, since two seeds may lead to the same one. Those of the list `ONE_SEARCH_KNOWN` are left out.
fn examine_all(domain: &str, level: usize, horizon: usize, steps: usize, seeds: impl Iterator<Item = u64>, met: &mut HashSet<String>) -> (u64, u64, Vec<String>) {
    let (settings, mut problems, mut rounds, mut wrong) = (settings(), 0, 0, Vec::new());
    let known = std::env::var("ONE_SEARCH_KNOWN").map_or(HashSet::new(), |x| known_digests(&std::fs::read_to_string(x).unwrap()).unwrap());
    for seed in seeds {
        belief::reset();
        let physics = physics_of(domain, seed);
        let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
        let digest = belief::digest_of(case.model.belief.as_ref().unwrap()).to_string();
        if known.contains(&digest) || !met.insert(format!("{} {level} {horizon} {digest}", physics.name())) {
            continue;
        }
        // From level 3 on a model may meet an observation that it holds impossible: then the exact solver has no value either.
        if let Err(Error::Unsupported(_)) = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX).q_values(&case.model, horizon) {
            assert!(level > 2, "{domain} level {level} seed {seed}: no exact value");
            continue;
        }
        problems += 1;
        // The default on every problem, one of the others in turn, with the late look and without, and one of them from the start of the game with
        // the past open.
        let other = &settings[1 + (seed as usize + steps + level) % (settings.len() - 1)];
        let open = Config { open_past: true, ..settings[(seed as usize + 2 * steps + level) % settings.len()].clone() };
        let other_way = Config { eager: !other.eager, ..other.clone() };
        // The control in its strongest form.
        let control = Config { settle_first: true, shared: true, eager: seed % 2 == 0, ..Config::default() };
        // Models that are looked at when they are met: from i's belief, and what the setting with the open past does not do in this.
        let eager = Config { eager: true, ..Config::default() };
        let other_look = Config { eager: !open.eager, ..open.clone() };
        let both = [(other, seed % 2 == 0), (&other_way, seed % 2 == 0), (&open, true), (&other_look, true)];
        // The form in rounds, from i's belief and from the start of the game; its two controls; with open models at every level; and a mixture. The same
        // with models of level 1 that are looked up.
        let batch = Config { batch: true, record: true, ..Config::default() };
        let up = Config { last: Some(seed as usize % 4), ..batch.clone() };
        let quick = Config { on_the_way: true, paid: true, part: 0.25, ..batch.clone() };
        let mut batches = [
            (batch.clone(), false),
            (batch.clone(), true),
            (Config { last: Some((seed as usize + 1) % 4), ..quick.clone() }, false),
            (quick, true),
            (Config { likeliest: true, last: Some((seed as usize + 2) % 4), ..batch.clone() }, false),
            (Config { likeliest: true, last: Some((seed as usize + 3) % 4), ..batch.clone() }, true),
            (Config { likeliest: true, look_again: seed % 4 < 2, set: seed % 3 == 2, ..batch.clone() }, seed % 2 == 1),
            (Config { threshold: Some(2), last: Some((seed as usize + 1) % 4), ..batch.clone() }, false),
            (Config { threshold: Some(4), last: Some(seed as usize % 4), ..batch.clone() }, true),
            (Config { threshold: Some(2 + seed as u32 % 4), set: seed % 3 == 1, ..batch.clone() }, seed % 2 == 0),
            (Config { settle_first: true, set: seed % 3 == 0, ..batch.clone() }, seed % 2 == 0),
            (Config { settle_late: true, look_again: seed % 3 != 0, one_by_one: seed % 3 == 1, set: seed % 3 == 1, ..batch.clone() }, seed % 2 == 1),
            (Config { every_level: true, set: seed % 2 == 0, ..batch.clone() }, false),
            (Config { set: seed % 2 == 1, share: seed % 5 != 0, shared: seed % 4 == 0, every_level: seed % 3 == 1, ..batch }, seed % 3 == 0),
            (up.clone(), false),
            (Config { last: Some((seed as usize + 1) % 4), ..up.clone() }, true),
            (Config { settle_first: true, set: seed % 3 == 1, last: Some((seed as usize + 2) % 4), ..up.clone() }, seed % 2 == 1),
            (Config { settle_late: true, look_again: seed % 4 > 1, one_by_one: seed % 4 == 3, set: seed % 3 == 0, last: Some((seed as usize + 3) % 4), ..up.clone() }, seed % 2 == 0),
            (Config { every_level: true, set: seed % 2 == 1, ..up }, seed % 3 == 1),
        ];
        // All but the first ten go through all combinations of what may change about the rounds.
        for (j, (config, _)) in batches.iter_mut().enumerate().skip(10) {
            let k = seed as usize + 5 * j + steps + level;
            (config.on_the_way, config.paid, config.part) = (k % 2 == 1, k / 2 % 2 == 1, [0.5, 0.25, 0.125][k % 3]);
            config.hold = if k % 5 == 0 { 0 } else { config.hold };
            config.deep = (seed as usize + j) % 2 == 0;
        }
        let first = [(&settings[0], false), (&control, false), (&eager, seed % 3 == 0)];
        let only = std::env::var("ONE_SEARCH_ONLY").is_ok();
        for (config, from_start) in first.into_iter().chain(both).filter(|_| !only).chain(batches.iter().map(|x| (&x.0, x.1))) {
            match examine(&physics, horizon, &case, config, from_start) {
                Ok(checked) => rounds += checked,
                Err(text) => wrong.push(format!("{domain} level {level} H {horizon} steps {steps} seed {seed} from start {from_start} {config:?}: {text}")),
            }
        }
    }
    (problems, rounds, wrong)
}

/// Runs lines "DOMAIN LEVEL HORIZON STEPS FIRST-LAST" and panics at the end if anything was wrong.
fn run_lines(lines: &[&str]) {
    let lines: Vec<String> = lines.iter().map(|x| x.to_string()).collect();
    let run = move || {
        let (mut all, mut all_rounds, mut all_wrong, mut met) = (0, 0, Vec::new(), HashSet::new());
        for line in &lines {
            let words: Vec<&str> = line.split_whitespace().collect();
            let number = |k: usize| words[k].parse::<usize>().unwrap();
            let (first, last) = words[4].split_once('-').unwrap();
            let seeds = first.parse::<u64>().unwrap()..=last.parse::<u64>().unwrap();
            let (problems, rounds, wrong) = examine_all(words[0], number(1), number(2), number(3), seeds, &mut met);
            println!("{line}: {problems} problems, {rounds} rounds checked, {} wrong", wrong.len());
            for text in wrong.iter().take(3) {
                println!("  WRONG {}", text.chars().take(600).collect::<String>());
            }
            all += problems;
            all_rounds += rounds;
            all_wrong.extend(wrong);
        }
        println!("in all: {all} problems, {all_rounds} rounds checked, {} wrong", all_wrong.len());
        assert!(all > 0 && all_wrong.is_empty(), "{} decisions are wrong, the first: {}", all_wrong.len(), all_wrong.first().map_or("", |x| x));
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap();
}

#[test]
fn small_domains_made_at_random() {
    run_lines(&["small 1 4 1 0-19", "small 2 2 1 0-59", "small 2 3 2 100-159", "small 2 4 1 200-209", "small 3 2 2 240-279", "small 3 3 1 300-307"]);
    // Where a wrong charge of the open mass has been seen to matter.
    run_lines(&["small 2 4 1 33-33", "small 2 3 1 331-331", "small 3 2 2 18-18"]);
}

/// A problem that `search --make` makes from this seed.
fn made(domain: &str, level: usize, horizon: usize, steps: usize, seed: i64) -> (Rc<dyn Physics>, Case) {
    let physics = physics_of(domain, 0);
    let mut bank = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX);
    let other = build(&physics, level).belief.as_ref().unwrap().mass[0].1.clone();
    let history = history(&mut bank, other, steps, seed).unwrap().unwrap();
    let model = replayed_exactly(&physics, level, horizon, &history).unwrap();
    (physics, Case { model, history, probability: 1.0 })
}

/// What the lower policy returns for the open mass holds for the plan as it was then. In these decisions a history is read again after that, and with the old
/// returns a lead would be too large.
#[test]
fn returns_are_worked_out_again_for_a_changed_plan() {
    let run = || {
        let batch = Config { batch: true, record: true, last: Some(1), ..Config::default() };
        for (domain, steps, seed, part) in [("tiger-joint-v1", 4, 990006, 3), ("tiger-joint-v3", 3, 990032, 8), ("tiger-joint-v4", 3, 990004, 4)] {
            belief::reset();
            let (physics, case) = made(domain, 2, 3, steps, seed);
            examine(&physics, 3, &case, &Config { threshold: Some(part), ..batch.clone() }, false).unwrap();
        }
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap();
}

#[test]
fn small_problems_of_every_domain() {
    run_lines(&[
        "tiger-joint-v1 1 3 1 0-5",
        "tiger-joint-v1 2 1 2 0-5",
        "tiger-joint-v2 2 2 1 0-7",
        "tiger-joint-v3 2 2 2 0-7",
        "tiger-joint-v4 2 3 1 0-3",
        "tiger-joint-v1 2 3 1 0-9",
        "tiger-joint-v3 2 3 2 0-9",
        "tiger-joint-v1 3 2 1 0-3",
        "tiger-joint-v4 3 1 1 0-9",
        "uav-v1 1 2 1 0-3",
        "uav-v3 2 1 1 0-3",
        "uav-v4 2 2 1 0-2",
        "rc-cap4-v1 1 4 1 0-3",
        "rc-cap4-v1 2 3 1 0-5",
        "rc-cap4-v2 2 4 2 0-5",
        "pe-r2-v1 2 2 1 0-3",
        "pe-r23-v2 2 3 2 0-3",
        "wumpus3-v1 2 1 1 0-1",
    ]);
}

/// Sums that are kept from round to round only lead the search. Made wrong on purpose they change the work, but no verdict, no action that is
/// dropped, no set of a model and no certified regret.
#[test]
fn wrong_sums_prove_nothing() {
    let run = || {
        let (settings, mut rounds, mut false_claims, mut problems, mut wrong) = (settings(), 0, 0, 0, Vec::new());
        for (domain, level, horizon, steps, seeds) in
            [("small", 2, 2, 2, 0..12), ("small", 2, 3, 1, 12..20), ("small", 3, 2, 2, 20..30), ("tiger-joint-v2", 2, 2, 2, 0..4), ("uav-v3", 2, 2, 1, 0..2), ("rc-cap4-v1", 2, 3, 2, 0..3), ("tiger-joint-v1", 3, 2, 1, 0..2)]
        {
            for seed in seeds {
                belief::reset();
                let physics = physics_of(domain, seed);
                let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
                if Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX).q_values(&case.model, horizon).is_err() {
                    continue;
                }
                problems += 1;
                for (k, skew) in [1e-6, -1e-6, 1e-4, 1e-2, -1e-2, 0.2].into_iter().enumerate() {
                    let other = &settings[1 + (seed as usize + k) % (settings.len() - 1)];
                    for (config, from_start) in [(&settings[0], false), (&Config { set: true, ..Config::default() }, false), (&Config { open_past: true, ..other.clone() }, true)] {
                        match examine_with(&physics, horizon, &case, config, from_start, skew) {
                            Ok(found) => (rounds, false_claims) = (rounds + found.0, false_claims + found.1),
                            Err(text) => wrong.push(format!("{domain} level {level} H {horizon} steps {steps} seed {seed} sums moved by {skew} from start {from_start} {config:?}: {text}")),
                        }
                    }
                }
            }
        }
        println!("{problems} problems, {rounds} rounds, {false_claims} of them with a margin above the truth, {} wrong", wrong.len());
        assert!(problems > 25 && false_claims > 500, "too few wrong sums");
        assert!(wrong.is_empty(), "{} decisions are wrong, the first: {}", wrong.len(), wrong[0]);
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap();
}

/// Without the last steps of earlier searches inside models the decision has the same rounds with the same values.
#[test]
fn what_is_let_go_changes_no_answer() {
    let run = || {
        let (mut problems, mut fewer) = (0, 0);
        for (domain, level, horizon, steps, seeds) in [("small", 3, 3, 1, 0..12), ("small", 3, 4, 0, 20..24), ("tiger-joint-v2", 3, 3, 1, 0..3), ("uav-v3", 3, 3, 0, 0..1), ("small", 3, 2, 2, 40..44)] {
            for seed in seeds {
                belief::reset();
                let physics = physics_of(domain, seed);
                let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
                for settle_late in [false, true] {
                    let told = [usize::MAX, 0].map(|hold| {
                        let mut minds = Minds::new(&physics, horizon, GAMMA, Config { batch: true, record: true, last: Some(1), on_the_way: true, hold, settle_late, ..Config::default() });
                        minds.decide_in_batches(&case.model, &[]).map(|_| minds)
                    });
                    let [Ok(all), Ok(less)] = &told else {
                        assert!(told.iter().all(|x| x.is_err()), "{domain} level {level} seed {seed}: one of two forms gives no answer");
                        continue;
                    };
                    problems += 1;
                    let held = |x: &Minds| x.batch.graphs[2].claims().count();
                    fewer += (held(less) < held(all)) as usize;
                    assert!(horizon > 2 || (held(less) == held(all) && less.counts.nodes == all.counts.nodes));
                    assert!(all.batch.rounds.len() == less.batch.rounds.len() && all.batch.standing == less.batch.standing, "{domain} seed {seed}");
                    for (x, y) in all.batch.rounds.iter().zip(&less.batch.rounds) {
                        assert!(x.values.iter().zip(&y.values).all(|(x, y)| (x.0 - y.0).abs() + (x.1 - y.1).abs() < 1e-9 * max(1.0, x.1.abs())), "{domain} seed {seed}");
                    }
                }
            }
        }
        assert!(problems > 25 && fewer > 10, "{fewer} of {problems} decisions let something go");
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap();
}

/// Only masses whose reward is zero are left out of a product. Every pair of a list is looked at once for each own action, and as long as every pair has
/// paid nothing is looked for.
#[test]
fn only_what_pays_is_multiplied() {
    let mut kinds = [0, 0];
    for domain in ["uav-v1", "uav-v4", "tiger-joint-v1", "pe-r2-v1", "rc-cap4-v1", "small"] {
        let physics = physics_of(domain, 3);
        let mut minds = Minds::new(&physics, 3, GAMMA, Config { batch: true, ..Config::default() });
        for agent in 0..2 {
            let (own, others) = (minds.side[agent].n, minds.side[agent].others);
            let mut states: std::collections::BTreeSet<u32> = physics.initial().iter().map(|x| x.0).take(40).collect();
            for _ in 0..2 {
                let next = |&s| (0..own * others).flat_map(|k| minds.side[agent].event(s, k / others, k % others).next.iter().map(|x| x.to).collect::<Vec<_>>()).collect::<Vec<_>>();
                let more: Vec<u32> = states.clone().iter().flat_map(next).take(200).collect();
                states.extend(more);
            }
            let all: Vec<(u32, u32)> = (0..).zip(&states).map(|(n, &s)| (s, 1 + n % ((1 << others) - 1))).collect();
            let mut right = vec![vec![0; all.len()]; own];
            for (a, row) in right.iter_mut().enumerate() {
                for (x, &(s, law)) in row.iter_mut().zip(&all) {
                    *x = bits(law).filter(|&k| minds.side[agent].event(s, a, k).reward != 0.0).fold(0, |m, k| m | 1 << k);
                }
            }
            let everything = right.iter().all(|row| row.iter().zip(&all).all(|(x, y)| *x == y.1));
            let (before, pairs) = (minds.batch.lists.made, all.iter().map(|x| x.1.count_ones() as u64).sum::<u64>());
            for looks in [if everything { 0 } else { own as u64 * pairs }, 0] {
                let before = minds.batch.lists.made;
                let at_places = minds.paying_at((agent, 2), &all);
                assert_eq!(at_places.is_none(), everything);
                for (a, row) in right.iter().enumerate() {
                    let mut told = vec![0; all.len()];
                    minds.paying((agent, 2), &all, &mut None, a).iter().for_each(|x| told[x.0 as usize] = x.1);
                    assert_eq!(&told, row, "{domain}, agent {agent}");
                    assert!(at_places.iter().all(|all| all.iter().zip(row).all(|(x, row)| (x >> a & 1 == 1) == (*row != 0))), "{domain}, agent {agent}, action {a}");
                }
                assert_eq!(minds.batch.lists.made - before, looks, "{domain}, agent {agent}");
            }
            assert!(all.len() > 1 && minds.batch.lists.made - before <= own as u64 * pairs);
            kinds[everything as usize] += 1;
        }
    }
    assert!(kinds.iter().all(|&k| k > 1), "{kinds:?}");
}

/// The verdict from the ends of the intervals is that of all margins, ties and values at the thresholds included.
#[test]
fn two_forms_of_the_verdict() {
    let mut rng = PyRandom::from_int(7);
    let mut kinds = [0; 3];
    for _ in 0..400_000 {
        let n = 1 + rng.choice(6);
        let scale = [1e-3, 1.0, 100.0][rng.choice(3)];
        let steps = [0.0, 0.0, 0.0, 1e-9, -1e-9, 1e-9 * scale, 1.1e-9, 5e-10, 1e-13, scale, -scale, 0.3 * scale];
        let mut value = || scale * rng.choice(3) as f64 - scale + steps[rng.choice(12)] + steps[rng.choice(12)];
        let ends: Vec<(f64, f64)> = (0..n).map(|_| (value(), value())).map(|(x, y)| if x < y { (x, y) } else { (y, x) }).collect();
        let (lo, up): (Vec<f64>, Vec<f64>) = ends.into_iter().unzip();
        let best = |x: &[f64]| x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for rounding in [0.0, 1e-13, 3e-10] {
            let whole = verdict(n, |x, b| lo[x] - up[b], best(&lo), best(&up), rounding);
            assert_eq!(floor::verdict_by_ends(&lo, &up, floor::Top::of(&lo), floor::Top::of(&up), rounding), whole, "{lo:?} {up:?} {rounding}");
            kinds[(whole.certain != 0) as usize + (whole.certain == whole.possible) as usize] += 1;
        }
    }
    assert!(kinds.iter().all(|&k| k > 10_000), "{kinds:?}");
}

/// Every nested belief is read once. At the start of a game every atom holds the same model, and in the smallest Wumpus domain each of the three
/// levels has 2,048 atoms: read for each atom above, they would be 2,048 to the third power before the first product, where no limit looks.
#[test]
fn a_nested_belief_is_read_once() {
    fn atoms(model: &Model, seen: &mut HashSet<u32>) -> usize {
        match &model.belief {
            Some(belief) if seen.insert(model.cid) => belief.mass.len() + belief.mass.iter().map(|x| atoms(&x.1, seen)).sum::<usize>(),
            _ => 0,
        }
    }
    let mut from_the_start = Vec::new();
    // Small ones first: a program that reads more often fails at them and does not come to the large one.
    for (domain, horizon, steps) in [("tiger-joint-v1", 2, 2), ("uav-v1", 1, 1), ("tiger-joint-v1", 3, 0), ("uav-v1", 2, 0), ("wumpus3-v1", 1, 0), ("wumpus3-v1", 2, 0)] {
        belief::reset();
        let physics = variants::physics(domain).unwrap();
        let model = if steps == 0 { build(&physics, 3) } else { (0..).find_map(|seed| played(&physics, 3, horizon, steps, seed)).unwrap().model };
        let mut minds = Minds::new(&physics, horizon, GAMMA, Config::default());
        minds.cap = Cap { products: 20_000_000, memory_kib: u64::MAX };
        let mut tree = minds.root_of(&model).unwrap();
        assert_eq!(minds.atoms_read, atoms(&model, &mut Default::default()), "{domain}, {steps} steps");
        assert!(minds.run(&mut tree, u64::MAX, |_, _| ()).unwrap(), "{domain} is proven within the limit");
        if steps == 0 {
            from_the_start.push((minds.atoms_read, minds.counts.work()));
        }
    }
    assert!(from_the_start == [(6, 84), (24, 9184), (6144, 71680), (6144, 546876)], "{from_the_start:?}");
}

/// From i's exact belief: the counts since ways that bring the same go on together. (Work, rounds, histories, models worked on) by problem.
#[test]
fn the_default_is_the_same_search_as_before() {
    let mut found = [Vec::new(), Vec::new()];
    for (domain, level, horizon, steps) in
        [("tiger-joint-v1", 2, 3, 2), ("tiger-joint-v4", 2, 3, 3), ("tiger-joint-v2", 3, 2, 2), ("uav-v2", 2, 2, 2), ("uav-v3", 2, 3, 1), ("rc-cap4-v1", 2, 5, 2), ("pe-r23-v2", 2, 3, 2), ("wumpus3-v1", 2, 2, 1)]
    {
        for seed in 0..3 {
            belief::reset();
            let physics = variants::physics(domain).unwrap();
            let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
            for (eager, found) in [true, false].into_iter().zip(&mut found) {
                let mut minds = Minds::new(&physics, horizon, GAMMA, Config { eager, ..Config::default() });
                let mut tree = minds.root_of(&case.model).unwrap();
                minds.run(&mut tree, u64::MAX, |_, _| ()).unwrap();
                let sum = |x: &[u64; LEVELS]| x.iter().sum::<u64>();
                found.push((minds.counts.work(), sum(&minds.counts.rounds), sum(&minds.counts.nodes), sum(&minds.counts.worked)));
            }
        }
    }
    let eager = [
        [(1038, 8, 18, 2), (1038, 8, 18, 2), (1038, 8, 18, 2), (44554, 3, 377, 0), (1200, 0, 26, 0), (1200, 0, 26, 0), (12524, 12, 71, 7), (1068, 0, 12, 0)],
        [(12524, 12, 71, 7), (8870, 40, 52, 5), (7806, 30, 47, 4), (1320, 0, 13, 0), (120888, 1010, 690, 32), (141731, 1235, 843, 41), (36805, 326, 220, 13), (1168, 32, 23, 6)],
        [(815, 18, 15, 3), (1168, 32, 23, 6), (2576, 1, 34, 0), (2576, 1, 34, 0), (2576, 1, 34, 0), (240610, 11, 20, 2), (78336, 0, 17, 0), (51636, 0, 9, 0)],
    ];
    let late = [
        [(2390, 17, 18, 3), (2390, 17, 18, 3), (966, 10, 12, 2), (34502, 64, 73, 5), (5042, 10, 11, 0), (5042, 10, 11, 0), (4802, 16, 32, 7), (108, 0, 1, 0)],
        [(4802, 16, 32, 7), (9169, 74, 52, 5), (8151, 66, 47, 4), (1320, 12, 13, 0), (147036, 1283, 840, 41), (142928, 1286, 845, 41), (36500, 342, 214, 13), (1168, 38, 23, 6)],
        [(775, 21, 14, 3), (1168, 38, 23, 6), (1184, 6, 7, 0), (1184, 6, 7, 0), (1184, 6, 7, 0), (210520, 14, 15, 2), (24000, 0, 1, 0), (3960, 0, 1, 0)],
    ];
    assert!(found == [eager.concat(), late.concat()], "{found:?}");
}

/// `--proof`: whatever the setting, a file comes out whose claim is right and whose parts fit together. Whether it proves the claim is for the second
/// program to say.
#[test]
fn a_proof_of_every_decision() {
    let run = || {
        let mut files = 0;
        for (domain, level, horizon, steps) in
            [("tiger-joint-v1", 2, 3, 2), ("tiger-joint-v3", 3, 2, 2), ("uav-v2", 2, 2, 1), ("rc-cap4-v1", 2, 4, 2), ("pe-r2-v1", 2, 2, 1), ("small", 1, 3, 2), ("small", 2, 3, 2), ("small", 3, 2, 2)]
        {
            let batch = Config { batch: true, ..Config::default() };
            let late = Config { settle_late: true, ..batch.clone() };
            let control = [Config { settle_first: true, ..batch.clone() }, late.clone(), Config { look_again: true, ..late.clone() }, Config { look_again: true, one_by_one: true, ..late }];
            let up = (0..4).map(|last| Config { last: Some(last), settle_late: last == 3, ..batch.clone() }).collect::<Vec<_>>();
            let quick = Config { on_the_way: true, paid: true, part: 0.25, ..batch.clone() };
            let likely = [Config { likeliest: true, ..batch.clone() }, Config { threshold: Some(2), ..batch.clone() }, Config { threshold: Some(4), set: true, ..batch.clone() }];
            let likely = likely.into_iter().flat_map(|config| [Config { last: Some(1), ..config.clone() }, config]).collect::<Vec<_>>();
            let batches = [batch.clone(), quick.clone(), Config { last: Some(1), ..quick }, Config { set: true, ..batch }].into_iter().chain(control).chain(up).chain(likely);
            for (seed, config) in (0..).zip(settings().into_iter().filter(|config| !config.joint)).chain((0..).zip(batches)) {
                belief::reset();
                let physics = physics_of(domain, seed);
                let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
                let Ok(q) = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX).q_values(&case.model, horizon) else { continue };
                let (mut minds, prior) = (Minds::new(&physics, horizon, GAMMA, config), build(&physics, level));
                let (action, text) = if minds.config.batch {
                    minds.decide_in_batches(&prior, &case.history).unwrap();
                    let action = minds.batch.standing.unwrap().leader;
                    (action, minds.proof(Own::Pass, &prior, &case.history, action, &*physics, domain).unwrap())
                } else {
                    let Ok(mut t) = minds.root_since(&prior, &case.history) else { continue };
                    if !matches!(minds.run(&mut t, u64::MAX, |_, _| ()), Ok(true)) {
                        continue;
                    }
                    let action = t.verdict.certain.trailing_zeros() as usize;
                    (action, minds.proof(Own::Tree(&mut t), &prior, &case.history, action, &*physics, domain).unwrap())
                };
                check_proof(&serde_json::from_str(&text).unwrap(), &physics, level, action, &case.history);
                let best = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                assert!(q[action] >= best - 2.0 * TIE_TOLERANCE * f64::max(1.0, best.abs()));
                files += 1;
            }
        }
        assert!(files > 100, "{files} files");
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap();
}

fn check_proof(file: &serde_json::Value, physics: &Rc<dyn Physics>, level: usize, action: usize, history: &[(usize, u32)]) {
    let (models, nodes) = (file["models"].as_array().unwrap(), file["nodes"].as_array().unwrap());
    let number = |x: &serde_json::Value| x.as_u64().unwrap() as usize;
    let set = |m: &serde_json::Value, key: &str| m[key].as_array().map(|x| x.iter().map(number).collect::<Vec<_>>());
    assert!(models[0].is_null() && file["format"] == 2);
    for m in &models[1..] {
        let (agent, all) = (number(&m["agent"]), physics.n_actions(number(&m["agent"])));
        assert_eq!((level - number(&m["level"])) % 2, agent);
        let (may, sure) = (set(m, "may").unwrap_or((0..all).collect()), set(m, "sure").unwrap_or_default());
        assert!(!may.is_empty() && may.windows(2).all(|x| x[0] < x[1]) && may.iter().all(|&a| a < all) && sure.iter().all(|a| may.contains(a)));
        assert_eq!(m["trees"].is_array(), m["may"].is_array() || m["sure"].is_array());
        assert!(set(m, "trees").unwrap_or_default().iter().all(|&n| n < nodes.len()));
        for step in m["next"].as_array().into_iter().flatten() {
            let next = &models[number(&step[2])];
            assert!((&next["agent"], &next["level"]) == (&m["agent"], &m["level"]) && number(&step[1]) < physics.all_observations(agent).len());
            // Agent i takes the actions of its history, whatever is best; everybody else acts by a proven set.
            assert!(number(&m["level"]) == level || (may == sure && sure.contains(&number(&step[0]))));
        }
        if m["prior"].is_u64() {
            let below = &models[number(&m["prior"])];
            assert!(if number(&m["level"]) == 1 { below.is_null() } else { below["prior"].is_u64() && number(&below["level"]) + 1 == number(&m["level"]) });
        }
    }
    for (_, x) in nodes.iter().filter_map(|n| n["open"].as_object()).flatten() {
        assert!(x["next"].as_array().unwrap().iter().all(|k| number(&k[1]) < nodes.len()));
        assert!(set(x, "wait").unwrap_or_default().iter().all(|&m| models[m]["sure"].is_array()));
    }
    let seen = physics.all_observations(0);
    let end = history.iter().fold(number(&file["start"]), |m, &(a, o)| {
        let step = models[m]["next"].as_array().unwrap().iter().find(|x| number(&x[0]) == a && seen[number(&x[1])] == o);
        number(&step.unwrap()[2])
    });
    assert!((number(&file["claim"][0]), number(&file["claim"][1])) == (end, action) && set(&models[end], "sure").unwrap() == [action]);
}

#[test]
fn more_problems() {
    let Some(text) = std::env::var("ONE_SEARCH_CHECK").ok().filter(|x| !x.is_empty()) else { return };
    run_lines(&text.split(';').map(str::trim).filter(|x| !x.is_empty()).collect::<Vec<_>>());
}

/// `ONE_SEARCH_MAKE="DOMAIN LEVEL HORIZON STEPS SEEDS WANT;..."` with `ONE_SEARCH_FOLDER` and `ONE_SEARCH_KNOWN`: writes problem files that the
/// exact solver cannot reach, so without exact values. The other agent acts by its exact policy, as this search proves it; agent i's actions
/// are uniform among those that cannot end the episode. A listed belief is left out.
#[test]
fn make_problems() {
    let var = |name: &str| std::env::var(name).ok().filter(|x| !x.is_empty());
    let Some(text) = var("ONE_SEARCH_MAKE") else { return };
    let folder = var("ONE_SEARCH_FOLDER").expect("ONE_SEARCH_FOLDER");
    let known = known_digests(&std::fs::read_to_string(var("ONE_SEARCH_KNOWN").expect("ONE_SEARCH_KNOWN")).unwrap()).unwrap();
    for line in text.split(';').map(str::trim).filter(|x| !x.is_empty()) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let [domain, level, horizon, steps, seeds, want] = words[..] else { panic!("six words, not {line:?}") };
        let (level, horizon, steps, want): (usize, usize, usize, usize) = (level.parse().unwrap(), horizon.parse().unwrap(), steps.parse().unwrap(), want.parse().unwrap());
        let (first, last) = seeds.split_once('-').expect("FIRST-LAST");
        let (mut written, mut listed) = (Vec::new(), 0);
        for seed in first.parse::<u64>().unwrap()..=last.parse().unwrap() {
            if written.len() == want {
                break;
            }
            belief::reset();
            let physics = variants::physics(domain).unwrap();
            let mut replay = replay::Replay::new(&physics, horizon, GAMMA, Cap { products: 2_000_000_000, memory_kib: 2_500_000 }, false);
            let Some(history) = simulated(&mut replay, &physics, level, steps, seed) else { continue };
            let model = match replayed(&physics, level, horizon, GAMMA, &history, Cap { products: 4_000_000_000, memory_kib: 2_500_000 }, false) {
                Ok((model, _)) => model,
                Err(e) => {
                    println!("  {line} seed {seed}: {e}");
                    continue;
                }
            };
            let belief = model.belief.as_ref().unwrap();
            let digest = belief::digest_of(belief).to_string();
            if refuse_known(&digest, &known).is_err() {
                listed += 1;
                continue;
            }
            if written.contains(&digest) {
                continue;
            }
            let steps_json: Vec<serde_json::Value> = history.iter().map(|&(a, o)| serde_json::json!([physics.action_name(0, a), physics.obs_value(o).to_json()])).collect();
            let row = serde_json::json!({"domain": domain, "level": level, "horizon": horizon, "seed": seed, "steps": steps, "history": steps_json,
                                         "support": belief.mass.len(), "digest": digest});
            std::fs::write(format!("{folder}/n_{domain}_l{level}_h{horizon}_s{steps}_{seed}.json"), format!("{row}\n")).unwrap();
            written.push(digest);
        }
        println!("{line}: {} written, {listed} listed and left out", written.len());
    }
}

/// A history of agent i against the other agent's exact policy; none if the episode ends or a nested model meets what it excludes.
fn simulated(replay: &mut replay::Replay, physics: &Rc<dyn Physics>, level: usize, steps: usize, seed: u64) -> Option<Vec<(usize, u32)>> {
    let mut rng = PyRandom::from_text(&format!("one-search/made/{seed}"));
    let mut draw = |law: &[(u32, f64)]| law[rng.choices(&law.iter().map(|x| x.1).collect::<Vec<_>>(), 1)[0]].0;
    let start = build(physics, level);
    let mut other = start.belief.as_ref().unwrap().mass[0].1.clone();
    let mut state = draw(&physics.initial().iter().map(|x| (x.0, x.1)).collect::<Vec<_>>());
    let mut history = Vec::new();
    for _ in 0..steps {
        let b = draw(&belief::action_distribution(replay, &other).ok()?.iter().map(|x| (x.0 as u32, x.1)).collect::<Vec<_>>()) as usize;
        let safe: Vec<(u32, f64)> =
            (0..physics.n_actions(0)).filter(|&a| !physics.transition(state, [a, b]).iter().any(|t| physics.terminal(t.to))).map(|a| (a as u32, 1.0)).collect();
        if safe.is_empty() {
            return None;
        }
        let joint = [draw(&safe) as usize, b];
        state = draw(&physics.transition(state, joint).iter().map(|t| (t.to, t.p)).collect::<Vec<_>>());
        if physics.terminal(state) {
            return None;
        }
        history.push((joint[0], draw(&physics.observe(state, joint, 0))));
        let seen = draw(&physics.observe(state, joint, 1));
        if other.frame.level > 0 {
            other = belief::advance(replay, &other, b, seen, Some(false)).ok()?;
        }
    }
    Some(history)
}

#[test]
fn a_known_belief_is_refused() {
    let (free, known) = ("0".repeat(64), "00cb".repeat(16));
    let line = |digest: &str| format!("pe-r2-c26\t2\t6\t{digest}\tlists/a.tsv,lists/b.tsv");
    let list = format!("{}\n{}\n", line(&"ab12".repeat(16)), line(&known));
    let digests = known_digests(&list).unwrap();
    assert_eq!(digests.len(), 2, "the first line counts: the list has no header");
    assert!(refuse_known(&known, &digests).is_err());
    assert!(refuse_known(&free, &digests).is_ok());
    assert!(refuse_known("6", &digests).is_err(), "a horizon is no digest");
    // Lists of another form are no guard.
    assert!(known_digests("").is_err());
    assert!(known_digests(&format!("domain\tlevel\thorizon\tdigest\tsources\n{list}")).is_err());
    assert!(known_digests(&format!("pe-r2-c26\t2\t{known}\t6\tlists/a.tsv\n")).is_err());
}

#[test]
fn a_verdict_keeps_ties_and_drops_the_rest() {
    let of = |lo: &[f64], up: &[f64]| {
        let top = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        verdict(lo.len(), |x, b| lo[x] - up[b], top(lo), top(up), 1e-12)
    };
    assert_eq!(of(&[1.0, 1.0, 0.0], &[1.0, 1.0, 0.5]), Verdict { possible: 0b011, certain: 0b011 });
    assert_eq!(of(&[1.0, 0.0, 0.0], &[3.0, 1.5, 0.5]), Verdict { possible: 0b011, certain: 0 });
    assert_eq!(of(&[2.0, 0.0, 0.0], &[3.0, 1.5, 0.5]), Verdict { possible: 0b001, certain: 0b001 });
    // Equal within the exact solver's tolerance, and just outside it.
    assert_eq!(of(&[100.0, 100.0 - 5e-8], &[100.0, 100.0 - 5e-8]), Verdict { possible: 0b11, certain: 0b11 });
    assert_eq!(of(&[100.0, 100.0 - 2e-7], &[100.0, 100.0 - 2e-7]), Verdict { possible: 0b01, certain: 0b01 });
}

/// The masses of a search with an open past carry the probability of what agent i has seen, which may be tiny. Neither the verdicts nor the
/// order of the work depend on it.
#[test]
fn the_scale_of_the_past_changes_nothing() {
    let mut shown = 0;
    for (domain, level, horizon, steps) in [("tiger-joint-v1", 2, 3, 3), ("tiger-joint-v3", 2, 2, 5), ("tiger-joint-v2", 3, 2, 2), ("uav-v2", 2, 2, 2), ("rc-cap4-v1", 2, 4, 3)] {
        for seed in 0..5 {
            belief::reset();
            let physics = variants::physics(domain).unwrap();
            let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
            let run = |factor: f64, set: bool| {
                let mut minds = Minds::new(&physics, horizon, GAMMA, Config { open_past: true, set, ..Config::default() });
                let atoms = minds.atoms_of(&build(&physics, level)).unwrap();
                let scaled = |mass: Vec<(u32, f64)>| mass.into_iter().map(|(s, w)| (s, w * factor)).collect();
                let mass = by_item(atoms).1.into_iter().map(|(item, mass)| (steps, item, scaled(mass))).collect();
                let mut tree = minds.plant_later(0, level, case.history.clone(), mass).unwrap();
                let mut lines = Vec::new();
                minds.run(&mut tree, u64::MAX, |minds, tree| lines.push((minds.counts.clone(), minds.standing(tree).0, tree.verdict))).unwrap();
                lines
            };
            // A power of two moves no digit: every round is the same.
            for set in [false, true] {
                let whole = run(1.0, set);
                shown += (whole.len() > 5) as u32;
                for power in [-20, -30, -43] {
                    assert!(run(2f64.powi(power), set) == whole, "{domain} level {level} seed {seed}: another search at the scale 2^{power}");
                }
            }
            // Other factors change last digits, by which equal widths are ordered; the set of best actions stays.
            let q = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX).q_values(&case.model, horizon).unwrap();
            let best = q[argmax(q.iter().copied()).unwrap()];
            let exact = (0..q.len()).filter(|&a| q[a] >= best - TIE_TOLERANCE * max(1.0, best.abs())).fold(0u32, |m, a| m | 1 << a);
            for factor in [1.0, 1e-6, 1e-9, 1e-13] {
                let verdict = run(factor, true).pop().unwrap().2;
                assert_eq!(verdict, Verdict { possible: exact, certain: exact }, "{domain} level {level} seed {seed} at the scale {factor}: {q:?}");
            }
        }
    }
    assert!(shown > 10, "too few searches with several rounds");
}

/// The replay with this search's sets of best actions gives the exact solver's belief to the last bit.
#[test]
fn a_replay_without_the_exact_solver() {
    let mut replayed_problems = 0;
    let shapes = [("tiger-joint-v1", 2, 3, 3), ("tiger-joint-v3", 2, 2, 6), ("tiger-joint-v2", 3, 2, 2), ("uav-v2", 2, 2, 3), ("rc-cap4-v1", 2, 4, 5), ("pe-r23-v2", 2, 3, 2), ("wumpus3-v1", 2, 1, 1)];
    for (domain, level, horizon, steps) in shapes {
        for seed in 0..4 {
            belief::reset();
            let physics = variants::physics(domain).unwrap();
            let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
            let exact = super::command::replayed_exactly(&physics, level, horizon, &case.history).unwrap();
            for batch in [false, true] {
                let model = replayed(&physics, level, horizon, GAMMA, &case.history, Cap::NONE, batch).unwrap().0;
                let atoms = |m: &Model| m.belief.as_ref().unwrap().mass.iter().map(|(s, other, w)| (*s, other.cid, w.to_bits())).collect::<Vec<_>>();
                assert!(atoms(&exact) == atoms(&model), "{domain} level {level} seed {seed}: another belief");
                assert_eq!(belief::digest_of(exact.belief.as_ref().unwrap()), belief::digest_of(model.belief.as_ref().unwrap()));
            }
            replayed_problems += 1;
        }
    }
    assert!(replayed_problems > 20, "too few problems: {replayed_problems}");
}

/// A search given up at its cap, anywhere inside: what it says of the decision holds, and it says no more than it has proven.
#[test]
fn a_cap_leaves_what_is_proven() {
    let (mut stopped, mut inside) = (0, 0);
    for (domain, level, horizon, steps) in [("tiger-joint-v4", 2, 3, 2), ("tiger-joint-v2", 3, 2, 2), ("uav-v2", 2, 2, 2), ("rc-cap4-v1", 2, 4, 2)] {
        for seed in 0..4 {
            belief::reset();
            let physics = variants::physics(domain).unwrap();
            let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
            let q = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX).q_values(&case.model, horizon).unwrap();
            let best = q[argmax(q.iter().copied()).unwrap()];
            let exact = (0..q.len()).filter(|&a| q[a] >= best - TIE_TOLERANCE * max(1.0, best.abs())).fold(0u32, |m, a| m | 1 << a);
            let run = |cap: Cap, open_past: bool| {
                let mut minds = Minds::new(&physics, horizon, GAMMA, Config { open_past, set: true, ..Config::default() });
                minds.cap = cap;
                let tree = if open_past { minds.root_since(&build(&physics, level), &case.history) } else { minds.root_of(&case.model) };
                // The cap may be reached before there is a decision to speak of.
                let mut tree = match tree {
                    Err(Error::Budget(_)) => return None,
                    tree => tree.unwrap(),
                };
                let finished = match minds.run(&mut tree, u64::MAX, |_, _| ()) {
                    Ok(finished) => finished,
                    Err(Error::Budget(_)) => false,
                    Err(e) => panic!("{e}"),
                };
                Some((finished, minds.standing(&tree), tree.verdict, minds.counts.work() + minds.made()))
            };
            // The form in rounds and its controls, from i's belief and from the start of the game.
            let in_rounds = |cap: Cap, settle: usize, from_start: bool| {
                let last = if from_start == (seed % 2 == 0) { Some(settle % 4) } else { None };
                let config = Config { batch: true, record: true, settle_first: settle == 1, settle_late: settle == 2, likeliest: settle == 3, threshold: (settle == 4).then_some(2 + seed as u32), last, set: seed % 2 == 0, ..Config::default() };
                let mut minds = Minds::new(&physics, horizon, GAMMA, config);
                minds.cap = cap;
                let result = if from_start { minds.decide_in_batches(&build(&physics, level), &case.history) } else { minds.decide_in_batches(&case.model, &[]) };
                assert!(!matches!(result, Err(Error::Unsupported(_))), "{domain} seed {seed}: {result:?}");
                (result.is_ok(), minds.batch.standing, minds.counts.work() + minds.made())
            };
            for (settle, from_start) in (0..5).flat_map(|settle| [(settle, false), (settle, true)]) {
                let whole = in_rounds(Cap::NONE, settle, from_start);
                assert!(whole.0 && whole.1.is_some_and(|s| s.loss == 0.0 && exact >> s.leader & 1 == 1));
                let mut loss = f64::INFINITY;
                for part in [0, 1, 3, 10, 30, 60, 90, 99] {
                    let (finished, standing, _) = in_rounds(Cap { products: whole.2 * part / 100, ..Cap::NONE }, settle, from_start);
                    let Some(s) = standing else { continue };
                    assert!(best - q[s.leader] <= s.loss + 1e-8 * max(1.0, best.abs()), "{domain} seed {seed}: the leader loses more than {}", s.loss);
                    assert!(exact & !s.verdict.possible == 0 && s.verdict.certain & !exact == 0, "{domain} seed {seed}: {s:?} against {exact:b}");
                    // With more work the answer is no worse.
                    assert!(s.loss <= loss, "{domain} seed {seed}: the certified loss rises from {loss} to {}", s.loss);
                    loss = s.loss;
                    stopped += !finished as u32;
                    inside += (!finished && s.verdict.possible.count_ones() < q.len() as u32) as u32;
                }
                assert!(!in_rounds(Cap { memory_kib: 1, ..Cap::NONE }, settle, from_start).0);
            }
            for open_past in [false, true] {
                let whole = run(Cap::NONE, open_past).unwrap();
                assert!(whole.0 && whole.2 == Verdict { possible: exact, certain: exact });
                for part in [0, 1, 3, 10, 30, 60, 90, 99] {
                    let limit = whole.3 * part / 100;
                    let Some((finished, (leader, regret), verdict, _)) = run(Cap { products: limit, ..Cap::NONE }, open_past) else { continue };
                    assert!(best - q[leader] <= regret + 1e-8 * max(1.0, best.abs()), "{domain} seed {seed}: the leader loses more than {regret}");
                    assert!(exact & !verdict.possible == 0 && verdict.certain & !exact == 0, "{domain} seed {seed}: {verdict:?} against {exact:b}");
                    stopped += !finished as u32;
                    inside += (!finished && verdict.possible.count_ones() < q.len() as u32) as u32;
                }
                // Any process is larger than 1 KiB.
                assert!(run(Cap { memory_kib: 1, ..Cap::NONE }, open_past).is_none_or(|x| !x.0 || whole.3 == x.3));
            }
        }
    }
    assert!(stopped > 40 && inside > 5, "too few searches were given up: {stopped}, {inside} of them with an action excluded");
}

/// The row of the command for a made problem, which stands in a file for that time.
fn row_of(json: &serde_json::Map<String, serde_json::Value>, flags: &str) -> serde_json::Map<String, serde_json::Value> {
    tried(json, flags).unwrap()
}

/// The same, or why there is none.
fn tried(json: &serde_json::Map<String, serde_json::Value>, flags: &str) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    belief::reset();
    let path = std::env::temp_dir().join(format!("one_search_{}_{:?}.json", std::process::id(), std::thread::current().id()));
    std::fs::write(&path, serde_json::Value::Object(json.clone()).to_string()).unwrap();
    let problem = variants::load(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let words: Vec<String> = flags.split_whitespace().map(String::from).collect();
    super::command::decide(&problem, &crate::run::Args::parse(&words))
}

/// The problem of a played history as `row_of` takes it.
fn problem_of(physics: &Rc<dyn Physics>, domain: &str, horizon: usize, seed: u64, case: &Case) -> serde_json::Map<String, serde_json::Value> {
    let history: Vec<serde_json::Value> = case.history.iter().map(|&(a, o)| serde_json::json!([physics.action_name(0, a), physics.obs_value(o).to_json()])).collect();
    // As the command makes it: another way to the same belief differs in last digits.
    let model = replayed(physics, 2, horizon, GAMMA, &case.history, Cap::NONE, false).unwrap().0;
    let digest = belief::digest_of(model.belief.as_ref().unwrap()).to_string();
    let json = serde_json::json!({"domain": domain, "level": 2, "horizon": horizon, "steps": case.history.len(), "seed": seed, "history": history, "digest": digest});
    json.as_object().unwrap().clone()
}

/// `--batch` alone is the method, with whatever goes with it, and no form that is named takes anything of it.
#[test]
fn the_method_is_what_batch_does() {
    belief::reset();
    let physics = variants::physics("tiger-joint-v1").unwrap();
    let json = problem_of(&physics, "tiger-joint-v1", 2, 0, &played(&physics, 2, 2, 1, 0).unwrap());
    let row = |form: &str| row_of(&json, &format!("--registered --batch {form}"));
    for with in ["", "--last 1", "--last 2 --set", "--from-start", "--again"] {
        let (it, named) = (row(with), row(&format!("{with} --threshold 4")));
        assert_eq!(it["options"]["threshold"], 4, "{with}");
        for key in ["options", "work", "bookkeeping", "made", "models_settled", "rounds", "again"] {
            assert_eq!(it.get(key), named.get(key), "{with}: {key}");
        }
    }
    assert_eq!(row("--threshold 2")["options"]["threshold"], 2);
    let others = ["--likeliest", "--share 2", "--share 4 --on-the-way --paid", "--on-the-way", "--paid", "--widths", "--every-level", "--settle", "--settle-late", "--settle-late --look-again"];
    for form in others {
        assert!(row(form)["options"]["threshold"].is_null(), "{form}");
    }
}

/// An option that the command does not know is refused before anything is read, alone or within a group of settings, and it knows every one that it asks for.
#[test]
fn unknown_options_are_refused() {
    let tell = |flags: &str| super::command::main(&flags.split_whitespace().map(String::from).collect::<Vec<_>>()).unwrap_err();
    assert_eq!(tell("none.json --batch --settle-late --look-agian"), "unknown option --look-agian");
    let within = ["none.json", "--batch", "--settings", " --settle;--likely --last 1"].map(String::from);
    assert_eq!(super::command::main(&within).unwrap_err(), "unknown option --likely");
    let mut asked = 0;
    for part in ["args.has(\"", "args.get(\"", "args.str_or(\"", "numbers(args, \""] {
        for text in include_str!("command.rs").split(part).skip(1) {
            let name = text.split('"').next().unwrap();
            assert!(super::command::OPTIONS.contains(&name), "{name}");
            asked += 1;
        }
    }
    assert!(asked > 60, "{asked}");
}

/// Wherever a limit of products or of memory stops the first decision, the row says so and there is no later one; a proven decision has a proven later one.
#[test]
fn a_stopped_row_has_no_later_decision() {
    let (mut proven, mut stopped) = (0, [0; 2]);
    for (domain, steps, seed, last) in [("tiger-joint-v1", 1, 0, 2), ("tiger-joint-v1", 2, 1, 2), ("uav-v2", 1, 2, 1)] {
        belief::reset();
        let physics = variants::physics(domain).unwrap();
        let json = problem_of(&physics, domain, 3, seed, &played(&physics, 2, 3, steps, seed).unwrap());
        for form in ["--threshold 4", "--likeliest", "--on-the-way --paid --share 4", "--on-the-way --paid", "--settle-late", "--settle"] {
            // A limit that stops the replay leaves an error instead of a row; the exact replay has none.
            let form = format!("--registered --replay exact --batch --again --last {last} {form}");
            let whole = row_of(&json, &form);
            // Limits up to beyond the last count, most of them from the making alone on, which a later decision begins with; and sizes from less than any
            // process has.
            let (work, made) = (whole["work"].as_u64().unwrap(), whole["made"].as_u64().unwrap());
            let products = (1..=8).map(|k| k * made / 8).chain((made..made + work + 40).step_by(work as usize / 60 + 1)).map(|x| (0, x));
            let memory = [1, 1000].into_iter().chain((0..6).map(|k| resident_kib() + (1 << k) * 64)).map(|x| (1, x));
            for (kind, limit) in products.chain(memory) {
                let row = row_of(&json, &format!("{form} {} {limit}", ["--limit", "--memory-kib"][kind]));
                let what = format!("{domain} seed {seed} {form}, {kind} up to {limit}");
                if row["proven"] == true {
                    assert!(row["stopped_by"].is_null() && row["again"]["proven"] == true && row["everything"] == whole["everything"], "{what}");
                    assert!(row["again"]["everything"] == whole["again"]["everything"] && row["again"]["made"] == 0, "{what}");
                    proven += 1;
                } else {
                    assert!(row["stopped_by"] == ["products", "memory"][kind] && !row.contains_key("again") && row["end"].as_str().unwrap().starts_with("unfinished"), "{what}");
                    stopped[kind] += 1;
                }
            }
        }
    }
    assert!(proven > 100 && stopped[0] > 200 && stopped[1] >= 24, "{proven} proven, {stopped:?} stopped");
}

/// One run with marks notes what runs with these budgets return, and a later decision with the same tables is the same decision.
#[test]
fn marks_and_a_later_decision() {
    let run = row_of;
    let (mut reached, mut problems, mut stopped) = (0, 0, 0);
    for (domain, horizon, steps) in [("tiger-joint-v1", 3, 1), ("tiger-joint-v4", 3, 2), ("uav-v2", 2, 1), ("rc-cap7-v2", 5, 1)] {
        for seed in 0..4 {
            belief::reset();
            let physics = variants::physics(domain).unwrap();
            let Some(case) = played(&physics, 2, horizon, steps, seed) else { continue };
            problems += 1;
            let json = &problem_of(&physics, domain, horizon, seed, &case);
            // The belief is made here, so no list of known ones is needed.
            for form in ["", "--batch", "--batch --from-start", "--batch --settle", "--batch --settle-late --set", "--batch --last 1", "--batch --last 2 --from-start", "--batch --last 0 --settle-late", "--batch --likeliest", "--batch --likeliest --last 1", "--batch --threshold 2", "--batch --threshold 4 --last 1 --from-start"] {
                let whole = run(json, &format!("--registered --again --trace --marks 0,50,1000,5000,20000,1000000000000 {form}"));
                assert_eq!(whole["again"]["returned_action"], whole["returned_action"]);
                assert_eq!(whole["again"]["table_products"], serde_json::json!([0, 0]));
                for line in whole["marks"].as_array().unwrap() {
                    let stopped = run(json, &format!("--registered --budget {} {form}", line["mark"]));
                    for (key, value) in line.as_object().unwrap().iter().filter(|x| x.0 != "mark") {
                        assert_eq!(&stopped[key], value, "{domain} seed {seed}, budget {} {form}: {key}", line["mark"]);
                    }
                    reached += 1;
                }
                assert_eq!(whole["marks"].as_array().unwrap().len(), [0, 50, 1000, 5000, 20000].iter().filter(|&&m| whole["work"].as_u64().unwrap() >= m).count());
                // The last line of the trace is the end, and a switch that only tells changes no number.
                let (plain, last) = (run(json, &format!("--registered {form}")), whole["trace"].as_array().unwrap().last().unwrap().clone());
                for key in ["returned_action", "regret", "work", "bookkeeping", "rounds", "models_settled"] {
                    assert!(plain[key] == whole[key] && last[key] == whole[key], "{domain} seed {seed} {form}: {key}");
                }
            }
            // A run that was given up has the counts reached and tells nothing that is read off a search in the middle of a step.
            for flags in ["", "--settle", "--settle --shared", "--from-start", "--batch", "--batch --settle", "--batch --settle-late", "--batch --from-start", "--batch --last 1", "--batch --last 0 --settle"] {
                let row = run(json, &format!("--registered --replay exact --limit 40 {flags}"));
                let end = row["end"].as_str().unwrap();
                assert!(row["proven"] == !end.starts_with("unfinished") && row["work"].is_u64() && row["models_met"].is_array());
                if end.starts_with("unfinished") {
                    assert!(row["open_at_the_end"].is_null() && row["returned_action"].is_null() == end.starts_with("unfinished before"), "{end}");
                    stopped += 1;
                }
            }
        }
    }
    assert!(problems > 10 && reached > 2 * problems, "too few marks reached: {reached} in {problems} problems");
    assert!(stopped > 2 * problems, "too few runs were given up: {stopped} in {problems} problems");
}

/// A whole game against the exact solver and against single decisions. The first decision has the numbers of a single one. Every belief is the exact one, every
/// verdict holds for its values and agrees with that of a single decision. Every model has its exact best actions, and none is solved twice.
#[test]
fn a_whole_game() {
    let (mut games, mut solved_before, mut looked, mut same) = (0, 0, 0, 0);
    let batch = Config { batch: true, ..Config::default() };
    let late = Config { settle_late: true, ..batch.clone() };
    let again = Config { look_again: true, ..late.clone() };
    let forms = [
        Config { threshold: Some(4), ..batch.clone() },
        Config { likeliest: true, ..batch.clone() },
        late,
        Config { settle_first: true, ..batch },
        Config { one_by_one: true, ..again.clone() },
        again,
    ];
    for (domain, level, horizon, steps, seeds) in
        [("tiger-joint-v1", 2, 3, 3, 3), ("tiger-joint-v3", 3, 2, 2, 2), ("uav-v2", 2, 3, 2, 2), ("uav-v3", 3, 2, 1, 2), ("pe-r23-v2", 2, 3, 3, 2), ("any-tiger", 2, 3, 4, 3)]
    {
        for seed in 0..seeds {
            belief::reset();
            let physics = physics_of(domain, seed);
            let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
            games += 1;
            let mut judge = Judge::new(&physics, horizon);
            let mut beliefs = vec![build(&physics, level)];
            for &(a, o) in &case.history {
                beliefs.push(belief::advance(&mut judge.exact, &beliefs[beliefs.len() - 1], a, o, Some(false)).unwrap());
            }
            for (k, form) in forms.iter().enumerate() {
                let last = [None, Some(0), Some(1), Some(2), Some(3)][(seed as usize + k + steps) % 5];
                let config = Config { last, ..form.clone() };
                let what = format!("{domain} level {level} seed {seed} {config:?}");
                let mut minds = Minds::new(&physics, horizon, GAMMA, config.clone());
                let mut decided = Vec::new();
                minds.play(&beliefs[0], &case.history, &mut decided).unwrap();
                assert_eq!(decided.len(), steps + 1, "{what}");
                let single = |model: &Model| {
                    let mut minds = Minds::new(&physics, horizon, GAMMA, config.clone());
                    let v = minds.decide_in_batches(model, &[]).unwrap();
                    (v, minds)
                };
                let first = single(&beliefs[0]).1;
                assert!(decided[0].counts == first.counts && decided[0].made == first.made() && decided[0].standing == first.batch.standing, "{what}");
                // The passes of each decision: one for each of its rounds, and the first look in the forms that have one.
                let passes: Vec<_> = minds.batch.passes.iter().filter(|x| x.0 == (0, level)).map(|x| x.2.root(x.1).1.to_vec()).collect();
                let until = |t: usize| decided[t].counts.rounds[level] as usize + if config.settle_late { 0 } else { t + 1 };
                assert_eq!(until(steps), passes.len(), "{what}");
                let mut masses = 0;
                for (t, belief) in beliefs.iter().enumerate() {
                    let q = judge.exact.q_values(belief, horizon).unwrap();
                    let best = q[argmax(q.iter().copied()).unwrap()];
                    let set = (0..q.len()).filter(|&a| q[a] >= best - TIE_TOLERANCE * max(1.0, best.abs())).fold(0u32, |m, a| m | 1 << a);
                    let (v, alone) = (decided[t].standing.unwrap().verdict, single(belief));
                    assert!(v.certain != 0 && v.certain & !set == 0 && set & !v.possible == 0, "{what}: after {t} steps {v:?}, and the values are {q:?}");
                    assert!(v.certain & alone.0.possible != 0 && alone.0.certain & v.possible != 0, "{what}: after {t} steps {v:?}, and alone {:?}", alone.0);
                    let part = if t == 0 { decided[0].counts.clone() } else { decided[t].counts.since(&decided[t - 1].counts) };
                    solved_before += (alone.1.counts.settled[1] > part.settled[1]) as u64;
                    if config.settle_first {
                        // Agent i's own search is that of a decision with every update before it, which scales the beliefs before this one as well. But models that
                        // are solved already may prove the action at the first look, without a round.
                        let mut later = Minds::new(&physics, horizon, GAMMA, config.clone());
                        later.decide_in_batches(&beliefs[0], &case.history[..t]).unwrap();
                        let own = |c: &Counts, before: u64| [c.scaled[level] - before, c.rows[level], c.opened[level], c.nodes[level], c.rounds[level]];
                        let (in_game, else_) = (own(&part, 0), own(&later.counts, 2 * masses));
                        assert!(in_game == else_ || in_game[4] == 0 && else_[4] > 0 && in_game[0] <= else_[0], "{what}: after {t} steps {in_game:?}, and else {else_:?}");
                        same += (in_game == else_ && in_game[4] > 0) as u64;
                        masses += if t == 0 { minds.atoms_of(belief).unwrap().len() } else { passes[until(t - 1)].len() } as u64;
                    }
                    let mut atoms = minds.atoms_of(belief).unwrap();
                    atoms.iter_mut().for_each(|x| x.0 = minds.side[0].first(x.0));
                    let atoms = by_item(atoms).0;
                    for pass in &passes[if t == 0 { 0 } else { until(t - 1) }..until(t)] {
                        assert!(apart(&minds, pass, &atoms) <= 1e-11, "{what}: another belief after {t} steps");
                        looked += 1;
                    }
                }
                judge.items.clear();
                judge.seen.clear();
                judge.learn_items(&minds).unwrap();
                for (x, item) in minds.items.iter().enumerate() {
                    assert!(judge.items[x].1 & !item.possible == 0 && (!item.done || judge.items[x].1 == item.possible), "{what}: model {x} holds {:b} and its best actions are {:b}", item.possible, judge.items[x].1);
                }
                for l in 1..level {
                    let done = minds.items.iter().filter(|x| x.level == l && x.done).count() as u64;
                    assert_eq!(minds.counts.settled[l] + minds.counts.by_tables[l], done, "{what}: a model of level {l} was solved twice");
                }
            }
        }
    }
    assert!(games > 8 && solved_before > 20 && looked > 100 && same > 10, "{games} games, {solved_before} decisions with models from before, {looked} passes, {same} equal searches");
}

/// The row of a whole game: the parts of its decisions add up to it, whether it ends or a limit stops it; the first decision is that of the game's start;
/// and no game is played that leads through a listed belief.
#[test]
fn the_row_of_a_whole_game() {
    use serde_json::Value;
    let numbers = |x: &Value| x.as_array().map_or_else(|| vec![x.as_u64().unwrap()], |x| x.iter().map(|x| x.as_u64().unwrap()).collect());
    let columns = ["work", "products", "bookkeeping", "rows", "updates", "vectors", "lookups", "reads", "scaled", "equal", "opened", "histories", "rounds", "models_met", "models_looked_at", "models_by_tables",
        "models_worked_on", "models_settled", "models_settled_by_others", "made", "everything"];
    let (mut stopped, mut before) = (0, 0);
    for (domain, steps, seed, last) in [("tiger-joint-v1", 3, 0, 2), ("uav-v2", 2, 1, 1)] {
        belief::reset();
        let physics = variants::physics(domain).unwrap();
        let case = played(&physics, 2, 3, steps, seed).unwrap();
        let json = problem_of(&physics, domain, 3, seed, &case);
        let start = problem_of(&physics, domain, 3, seed, &Case { model: build(&physics, 2), history: Vec::new(), probability: 1.0 });
        for form in ["--threshold 4", "--likeliest", "--settle-late", "--settle-late --look-again", "--settle-late --look-again --one-by-one", "--settle"] {
            let form = format!("--registered --replay exact --batch --last {last} {form}");
            let (whole, first) = (row_of(&json, &format!("{form} --game")), row_of(&start, &form));
            assert!(whole["proven"] == true && whole["stopped_by"].is_null() && whole["game"].as_array().unwrap().len() == steps + 1);
            // What a limit is about, from the making alone on.
            let (work, made) = (whole["work"].as_u64().unwrap(), whole["made"].as_u64().unwrap());
            assert_eq!(whole["options"], first["options"]);
            for (key, value) in whole["game"][0].as_object().unwrap().iter().filter(|x| !x.0.ends_with("_so_far")) {
                assert_eq!(&first[key], value, "{domain} {form}: {key} of the first decision");
            }
            for limit in [made / 4, made / 2].into_iter().chain((0..12).map(|k| made + k * work / 12)).chain([u64::MAX]) {
                let row = row_of(&json, &format!("{form} --game --limit {limit}"));
                let game = row["game"].as_array().unwrap();
                for column in columns {
                    let parts = game.iter().map(|x| numbers(&x[column])).reduce(|x, y| x.iter().zip(&y).map(|(x, y)| x + y).collect()).unwrap();
                    assert_eq!(parts, numbers(&row[column]), "{domain} {form} up to {limit}: {column}");
                }
                let end = &game[game.len() - 1];
                assert!(end["everything_so_far"] == row["everything"] && end["models_settled_so_far"] == row["models_settled"]);
                assert!(end["proven"] == row["proven"] && game.iter().rev().skip(1).all(|x| x["proven"] == true));
                if row["proven"] == false {
                    assert!(row["stopped_by"] == "products" && row["end"].as_str().unwrap().starts_with("unfinished"));
                    stopped += 1;
                    before += game.len() - 1;
                }
            }
            // Of the beliefs that the game leads through each one in turn is on the list, and at last another one.
            let flags = form.replace("--registered ", "") + " --game --known ";
            for listed in 0..=steps + 1 {
                let digest = if listed > steps { "0".repeat(64) } else { belief::digest_of(replayed(&physics, 2, 3, GAMMA, &case.history[..listed], Cap::NONE, false).unwrap().0.belief.as_ref().unwrap()).to_string() };
                let path = std::env::temp_dir().join(format!("one_search_{}_{:?}_known.tsv", std::process::id(), std::thread::current().id()));
                std::fs::write(&path, format!("{domain}\t2\t3\t{digest}\ta test\n")).unwrap();
                let row = tried(&json, &(flags.clone() + path.to_str().unwrap()));
                if form.ends_with("--threshold 4") {
                    // The same if the game stands in a group of settings.
                    let [problem, rows] = ["json", "jsonl"].map(|kind| path.with_extension(kind));
                    std::fs::write(&problem, Value::Object(json.clone()).to_string()).unwrap();
                    let mut words: Vec<String> = [&problem, &path, &rows].iter().zip(["", "--known ", "--out "]).flat_map(|(path, flag)| [flag.trim(), path.to_str().unwrap()].map(String::from)).filter(|x| !x.is_empty()).collect();
                    words.extend(["--settings".into(), format!(" --batch --last {last};--batch --last {last} --game")]);
                    super::command::main(&words).unwrap();
                    let text = std::fs::read_to_string(&rows).unwrap();
                    assert!(text.lines().count() == 2 && text.lines().all(|line| line.contains("a known belief must not be run") == (listed <= steps)), "{text}");
                    [problem, rows].iter().for_each(|path| std::fs::remove_file(path).unwrap());
                }
                std::fs::remove_file(&path).unwrap();
                assert!(if listed > steps { row.is_ok() } else { row.is_err_and(|e| e.starts_with("a known belief must not be run")) }, "{domain} {form}: the belief after {listed} steps is listed");
            }
        }
    }
    assert!(stopped > 60 && before > 60, "{stopped} games were stopped, after {before} decisions");
}

/// A budget stops after the first round that reaches it, where the trace of the whole run has the same line.
#[test]
fn a_budget_gives_the_line_of_the_trace() {
    belief::reset();
    let physics = variants::physics("tiger-joint-v1").unwrap();
    let run = |model: &Model, budget: u64| {
        let mut minds = Minds::new(&physics, 3, GAMMA, Config::default());
        let mut tree = minds.root_of(model).unwrap();
        let mut lines = Vec::new();
        minds.run(&mut tree, budget, |minds, tree| lines.push((minds.counts.clone(), minds.standing(tree)))).unwrap();
        lines
    };
    let mut shown = 0;
    for model in (0..20).filter_map(|seed| played(&physics, 2, 3, 1, seed)).map(|case| case.model) {
        let whole = run(&model, u64::MAX);
        if whole.len() < 10 {
            continue;
        }
        shown += 1;
        // Worked out from the state at the stop, so it may rise for a while; at the end it is 0.
        assert!(whole.iter().all(|line| line.1.1 >= 0.0) && whole.last().unwrap().1.1 == 0.0);
        let middle = whole[whole.len() / 2].0.work();
        for budget in [0, 1, middle, middle + 1, u64::MAX] {
            let stop = whole.iter().position(|line| line.0.work() >= budget).unwrap_or(whole.len() - 1);
            assert!(run(&model, budget) == whole[..=stop], "budget {budget}");
        }
    }
    assert!(shown > 0, "no decision with enough rounds");
}
