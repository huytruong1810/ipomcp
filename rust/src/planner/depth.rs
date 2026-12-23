//! Problems in which agent i does not know how deep the other agent thinks.
//!
//! Agent i stands above every finite level. Its belief gives the weight p_k to "the other agent thinks at level k", for k = 0, 1, 2, ... without an end;
//! every type of the other agent is finitely nested, and a mind at level k believes in level k - 1 alone; level 0 moves at random. At the start of the
//! game both agents share one belief over the physical states, and each of them sees its own place. Agent i learns about the levels from what it sees.

use std::fs::OpenOptions;
use std::io::Write;
use std::rc::Rc;

use rustc_hash::FxHashMap;
use serde_json::{json, Map, Value as J};

use super::made::Known;
use super::bb;
use super::one_search::{decide_depths, Cap, Way};
use super::variants;
use crate::belief::{self, Belief, Error, Model};
use crate::domains::{pe_goals, pe_walls, PursuitEvasion, PE_BLOCKED, PE_CHASER_STARTS, PE_HEIGHT, PE_WIDTH};
use crate::exact::{Exact, REFERENCE_BRANCHES, TIE_TOLERANCE};
use crate::num::{fsum, max};
use crate::physics::{Physics, Tables};
use crate::rng::PyRandom;
use crate::run::{greedy_policy, Args, GAMMA};

// ---------------------------------------------------------------- how deep the other agent thinks

/// The weights of the levels.
#[derive(Clone, Debug, PartialEq)]
pub struct Prior {
    pub name: String,
    /// By level its weight, and the weight of it and of all deeper ones together.
    weights: Vec<f64>,
    from: Vec<f64>,
}

/// Levels that are written down one by one. None is ever opened so deep; behind them stands their weight alone.
const WRITTEN: usize = 200;

impl Prior {
    /// `poisson-MEAN`, `geometric-FACTOR`, `heavy` (1 / (k + 1)^2), `only-LEVEL`; and any of these with `-to-LEVEL`: cut behind this level, the weights
    /// of the others scaled to 1.
    pub fn named(name: &str) -> Result<Prior, String> {
        if let Some((whole, last)) = name.rsplit_once("-to-") {
            let last: usize = last.parse().ok().filter(|&k| k < WRITTEN).ok_or_else(|| format!("no level in {name:?}"))?;
            let whole = Prior::named(whole)?;
            let sum = fsum(whole.weights[..=last].iter().copied());
            if sum <= 0.0 {
                return Err(format!("nothing is left of {name:?}"));
            }
            let weights: Vec<f64> = (0..WRITTEN).map(|k| if k <= last { whole.weights[k] / sum } else { 0.0 }).collect();
            let from = (0..=WRITTEN).map(|k| fsum(weights[k..].iter().copied())).collect();
            return Ok(Prior { name: name.into(), weights, from });
        }
        let number = |text: &str| text.parse::<f64>().map_err(|_| format!("no number in {name:?}"));
        let weights: Vec<f64> = if let Some(mean) = name.strip_prefix("poisson-") {
            let mean = number(mean)?;
            let next = |p: &mut f64, k: usize| {
                *p *= if k == 0 { 1.0 } else { mean / k as f64 };
                Some(*p)
            };
            (0..WRITTEN).scan((-mean).exp(), next).collect()
        } else if let Some(factor) = name.strip_prefix("geometric-") {
            let factor = number(factor)?;
            (0..WRITTEN).map(|k| (1.0 - factor) * factor.powi(k as i32)).collect()
        } else if name == "heavy" {
            (0..WRITTEN).map(|k| 6.0 / (std::f64::consts::PI * (k + 1) as f64).powi(2)).collect()
        } else if let Some(level) = name.strip_prefix("only-") {
            let level: usize = level.parse().map_err(|_| format!("no level in {name:?}"))?;
            (0..WRITTEN).map(|k| (k == level) as u8 as f64).collect()
        } else {
            return Err(format!("unknown weights {name:?}"));
        };
        // The light ones are added up from their end, so that no small weight is lost. The heavy ones have no end that could be written down.
        let from = match name {
            "heavy" => (0..=WRITTEN).map(|k| max(0.0, 1.0 - fsum(weights[..k].iter().copied()))).collect(),
            _ => (0..=WRITTEN).map(|k| fsum(weights[k..].iter().copied())).collect(),
        };
        Ok(Prior { name: name.into(), weights, from })
    }

    pub fn weight(&self, level: usize) -> f64 {
        self.weights[level]
    }

    /// The weight of `level` and all deeper ones.
    pub fn from(&self, level: usize) -> f64 {
        self.from[level]
    }

    /// The lowest level from `level` on that has any weight.
    pub fn next(&self, level: usize) -> Option<usize> {
        (level..WRITTEN).find(|&k| self.weights[k] > 0.0)
    }

    /// Whether no deeper level has any weight.
    pub fn last(&self, level: usize) -> bool {
        self.next(level + 1).is_none()
    }
}

// ---------------------------------------------------------------- the start of the game

/// The start of a game.
#[derive(Clone, Debug)]
pub struct Start {
    /// The common belief: every state once, with its probability.
    pub states: Vec<(u32, f64)>,
    /// By agent and by place in that list what the agent sees, as a number.
    pub seen: [Vec<u32>; 2],
}

impl Start {
    /// The belief of an agent that sees `view`: (state, what the other agent sees there, probability), the arithmetic of `belief::from_groups`.
    pub fn belief(&self, agent: usize, view: u32) -> Vec<(u32, u32, f64)> {
        let here: Vec<usize> = (0..self.states.len()).filter(|&k| self.seen[agent][k] == view && self.states[k].1 > 0.0).collect();
        let scale = here.iter().map(|&k| self.states[k].1).fold(0.0, max);
        let scaled: Vec<f64> = here.iter().map(|&k| self.states[k].1 / scale).collect();
        let total = fsum(scaled.iter().copied());
        here.iter().zip(scaled).map(|(&k, p)| (self.states[k].0, self.seen[1 - agent][k], p / total)).collect()
    }

    /// What an agent can see.
    pub fn views(&self, agent: usize) -> Vec<u32> {
        let mut views = self.seen[agent].clone();
        views.sort_unstable();
        views.dedup();
        views
    }
}

/// The minds at the start as objects of `belief.rs`, each made once.
pub struct Nest {
    physics: Rc<dyn Physics>,
    pub start: Start,
    made: FxHashMap<(usize, usize, u32), Rc<Model>>,
}

impl Nest {
    pub fn new(physics: &Rc<dyn Physics>, start: &Start) -> Nest {
        Nest { physics: physics.clone(), start: start.clone(), made: FxHashMap::default() }
    }

    /// The mind of an agent at a level that sees `view`.
    pub fn mind(&mut self, agent: usize, level: usize, view: u32) -> Rc<Model> {
        if let Some(model) = self.made.get(&(agent, level, view)) {
            return model.clone();
        }
        let belief = (level > 0).then(|| {
            let rows: Vec<_> = self.start.belief(agent, view).into_iter().map(|(s, other, p)| (s, self.mind(1 - agent, level - 1, other), p)).collect();
            // `Start::belief` has scaled it already.
            belief::belief_of(rows)
        });
        let model = belief::model(&belief::frame(agent, level, &self.physics), belief);
        self.made.insert((agent, level, view), model.clone());
        model
    }
}

/// One decision of agent i.
pub struct Problem {
    pub domain: String,
    pub horizon: usize,
    pub seed: u64,
    pub physics: Rc<dyn Physics>,
    pub start: Start,
    /// What agent i sees at the start, and its own steps since: (action, observation).
    pub view: u32,
    pub history: Vec<(usize, u32)>,
    /// The level of the other agent that the history was played against.
    pub played: Option<usize>,
}

/// Weights drawn evenly from all distributions over `n` things.
fn weights(rng: &mut PyRandom, n: usize) -> Vec<f64> {
    let drawn: Vec<f64> = (0..n).map(|_| -(1.0 - rng.random()).ln()).collect();
    let total = fsum(drawn.iter().copied());
    drawn.iter().map(|x| x / total).collect()
}

/// The start of a game of a variant, by its seed: tiger: the place of the tiger drawn from [0, 1]; UAV: a random belief over the target's cell, the UAV at its
/// start; Pursuit-Evasion: the chaser at its start, a random belief over six cells of the runner within six steps of it and over the runner's goals.
pub fn start(domain: &str, seed: u64) -> Result<(Rc<dyn Physics>, Start), String> {
    let physics = variants::physics(domain)?;
    let mut rng = PyRandom::from_text(&format!("depth/{domain}/{seed}"));
    let initial = physics.initial();
    if domain.starts_with("tiger") {
        let p = rng.random();
        let states = vec![(initial[0].0, p), (initial[1].0, 1.0 - p)];
        return Ok((physics, Start { states, seen: [vec![0, 0], vec![0, 0]] }));
    }
    if domain.starts_with("uav") {
        let w = weights(&mut rng, initial.len());
        let states: Vec<(u32, f64)> = initial.iter().zip(&w).map(|(x, &w)| (x.0, w)).collect();
        // The target sees its cell; the UAV starts where both know it to be.
        let n = states.len() as u32;
        return Ok((physics, Start { states, seen: [vec![0; n as usize], (0..n).collect()] }));
    }
    let Some(tables) = physics.as_any().downcast_ref::<Tables<PursuitEvasion>>() else { return Err(format!("no random start for {domain}")) };
    let game = &tables.native;
    let (chaser, runner) = (game.chaser_start, game.runner_start);
    if PE_CHASER_STARTS.contains(&chaser) {
        return Err("a start of the study".into());
    }
    let near = distances(chaser);
    let goals: Vec<i64> = pe_goals(runner).to_vec();
    // Neither seen at once nor at a goal, else the game is over before it begins.
    let mut cells: Vec<i64> = (0..PE_HEIGHT * PE_WIDTH)
        .filter(|&c| !PE_BLOCKED.contains(&c) && c != chaser && near[c as usize].is_some_and(|d| d <= 6) && !game.sees(chaser, 0, c) && !goals.contains(&c))
        .collect();
    let mut chosen: Vec<i64> = (0..6).map(|_| cells.swap_remove(rng.choice(cells.len()))).collect();
    chosen.sort_unstable();
    let places = weights(&mut rng, chosen.len());
    let (mut states, mut seen) = (Vec::new(), Vec::new());
    for (&cell, &p) in chosen.iter().zip(&places) {
        for (&goal, &q) in goals.iter().zip(&weights(&mut rng, goals.len())) {
            states.push((tables.state_id((cell, chaser, 0, 0, goal)), p * q));
            seen.push(seen.len() as u32);
        }
    }
    let n = states.len();
    Ok((physics, Start { states, seen: [vec![0; n], seen] }))
}

/// Steps from a cell to every other one.
fn distances(from: i64) -> Vec<Option<usize>> {
    let mut out = vec![None; (PE_HEIGHT * PE_WIDTH) as usize];
    let (mut now, mut d) = (vec![from], 0);
    while !now.is_empty() {
        let mut next = Vec::new();
        for c in now {
            if out[c as usize].is_none() {
                out[c as usize] = Some(d);
                let walls = pe_walls(c);
                next.extend([(0, -PE_WIDTH), (1, PE_WIDTH), (2, 1), (3, -1)].into_iter().filter(|x| !walls[x.0]).map(|x| c + x.1));
            }
        }
        (now, d) = (next, d + 1);
    }
    out
}

/// The levels that the other agent may have in a history that is played: drawn from the Poisson weights with mean 1.5, at most this one.
const PLAYED: usize = 3;

/// The problem of a seed after `steps` own steps of agent i: its actions drawn evenly from those that do not end the game, the other agent at a level that is
/// drawn as well, its mind solved exactly. None if the game ends before.
pub fn make(domain: &str, horizon: usize, steps: usize, seed: u64) -> Result<Option<Problem>, String> {
    let (physics, start) = start(domain, seed)?;
    let mut problem = Problem { domain: domain.into(), horizon, seed, physics: physics.clone(), start, view: 0, history: Vec::new(), played: None };
    if steps == 0 {
        return Ok(Some(problem));
    }
    let mut rng = PyRandom::from_text(&format!("depth/{domain}/{seed}/{steps}"));
    let prior = Prior::named("poisson-1.5")?;
    let level = rng.choices(&(0..=PLAYED).map(|k| prior.weight(k)).collect::<Vec<_>>(), 1)[0];
    let place = rng.choices(&problem.start.states.iter().map(|x| x.1).collect::<Vec<_>>(), 1)[0];
    let mut state = problem.start.states[place].0;
    let mut bank = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX);
    bank.filter.refuted = true;
    let mut other = Nest::new(&physics, &problem.start).mind(1, level, problem.start.seen[1][place]);
    let mut draw = |law: &[(u32, f64)]| law[rng.choices(&law.iter().map(|x| x.1).collect::<Vec<_>>(), 1)[0]].0;
    for _ in 0..steps {
        let failed = |e: Error| format!("{domain} seed {seed}: {e}");
        let law: Vec<(u32, f64)> = belief::action_distribution(&mut bank, &other).map_err(failed)?.iter().map(|&(b, p)| (b as u32, p)).collect();
        let b = draw(&law) as usize;
        let safe: Vec<(u32, f64)> = (0..physics.n_actions(0))
            .filter(|&a| !physics.transition(state, [a, b]).iter().any(|t| physics.terminal(t.to)))
            .map(|a| (a as u32, 1.0))
            .collect();
        if safe.is_empty() {
            return Ok(None);
        }
        let joint = [draw(&safe) as usize, b];
        state = draw(&physics.transition(state, joint).iter().map(|t| (t.to, t.p)).collect::<Vec<_>>());
        if physics.terminal(state) {
            return Ok(None);
        }
        let own = draw(&physics.observe(state, joint, 0));
        let private = draw(&physics.observe(state, joint, 1));
        problem.history.push((joint[0], own));
        if other.frame.level > 0 {
            // Agent i need not act as the other agent expects it to.
            other = belief::after(&mut bank, &other, b, private, Some(false)).map_err(failed)?;
        }
    }
    problem.played = Some(level);
    Ok(Some(problem))
}

// ---------------------------------------------------------------- by enumeration

/// The exact solver at one decision.
pub struct Judge<'a> {
    pub bank: Exact,
    problem: &'a Problem,
    nest: Nest,
    /// By level of the other agent, as far as asked for: agent i's belief after its own steps if the other agent is at this level for sure, and the
    /// probability of what it has seen; None if this level cannot lead to it.
    after: Vec<Option<(Rc<Belief>, f64)>>,
    /// The first one acts at random.
    replies: Vec<Reply>,
}

impl<'a> Judge<'a> {
    pub fn new(problem: &'a Problem) -> Judge<'a> {
        let mut bank = Exact::new(problem.physics.clone(), problem.horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX);
        bank.filter.refuted = true;
        let random = Reply { atoms: Vec::new(), best: Some((0..problem.physics.n_actions(1)).map(|b| (b, 1.0 / problem.physics.n_actions(1) as f64)).collect()), next: FxHashMap::default() };
        Judge { bank, problem, nest: Nest::new(&problem.physics, &problem.start), after: Vec::new(), replies: vec![random] }
    }

    fn own(&self, belief: Rc<Belief>) -> Rc<Model> {
        belief::model(&belief::frame(0, OWN, &self.problem.physics), Some(belief))
    }

    /// Agent i's belief at the start if the other agent is at this level for sure.
    fn at_start(&mut self, level: usize) -> Rc<Belief> {
        let rows: Vec<_> = self.problem.start.belief(0, self.problem.view).into_iter().map(|(s, view, p)| (s, self.nest.mind(1, level, view), p)).collect();
        belief::belief_of(rows)
    }

    pub fn after(&mut self, level: usize) -> Result<Option<(Rc<Belief>, f64)>, Error> {
        while self.after.len() <= level {
            let mut now = (self.at_start(self.after.len()), 1.0);
            let mut possible = true;
            for &(a, o) in &self.problem.history {
                let model = self.own(now.0.clone());
                match belief::update(&mut self.bank, &model, a, o, Some(false)) {
                    Ok(next) => now = (next.belief, now.1 * next.evidence),
                    Err(Error::Unsupported(_)) => {
                        possible = false;
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
            self.after.push(possible.then_some(now));
        }
        Ok(self.after[level].clone())
    }

    /// Agent i's belief with these weights of the levels before the game, and the probability of what it has seen times their sum.
    pub fn mixed(&mut self, weights: &[(usize, f64)]) -> Result<Option<(Rc<Model>, f64)>, Error> {
        let (mut rows, mut seen) = (Vec::new(), Vec::new());
        for &(level, weight) in weights.iter().filter(|x| x.1 > 0.0) {
            if let Some((belief, p)) = self.after(level)? {
                rows.extend(belief.mass.iter().map(|(s, m, w)| (*s, m.clone(), w * p * weight)));
                seen.push(p * weight);
            }
        }
        Ok(if rows.is_empty() { None } else { Some((self.own(belief::from_rows(rows)?), fsum(seen))) })
    }

    /// The values of agent i's moves, each times the probability of what it has seen.
    pub fn values(&mut self, weights: &[(usize, f64)]) -> Result<Option<Vec<f64>>, Error> {
        let Some((model, seen)) = self.mixed(weights)? else { return Ok(None) };
        let q = self.bank.q_values(&model, self.problem.horizon)?;
        Ok(Some(q.iter().map(|x| x * seen).collect()))
    }

    /// A number for all that a mind does in the next `r` steps, whatever it may come to see from the states `states`: two minds with one number do the same
    /// at every place that they can reach.
    pub fn behavior(&mut self, known: &mut Behaviors, model: &Rc<Model>, states: &[u32], r: usize) -> Result<u32, Error> {
        if model.frame.level == 0 || r == 0 {
            return Ok(if r == 0 { 0 } else { 1 });
        }
        if let Some(&id) = known.done.get(&(model.cid, states.to_vec(), r)) {
            return Ok(id);
        }
        let (physics, me) = (self.problem.physics.clone(), model.frame.agent);
        let law = belief::action_distribution(&mut self.bank, model)?;
        let mut acts = Vec::new();
        for &(b, _) in law.iter() {
            // By what it may see, the states where it may then be.
            let mut then: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
            for &s in states {
                for a in 0..physics.n_actions(1 - me) {
                    let joint = if me == 0 { [b, a] } else { [a, b] };
                    for t in physics.transition(s, joint).iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)) {
                        physics.observe(t.to, joint, me).iter().filter(|x| x.1 > 0.0).for_each(|x| then.entry(x.0).or_default().push(t.to));
                    }
                }
            }
            let mut seen = Vec::new();
            for (o, mut states) in then.into_iter().filter(|_| r > 1) {
                states.sort_unstable();
                states.dedup();
                let next = belief::after(&mut self.bank, model, b, o, Some(false))?;
                seen.push((o, self.behavior(known, &next, &states, r - 1)?));
            }
            acts.push((b, seen));
        }
        let next = known.numbers.len() as u32 + 2;
        let id = *known.numbers.entry(acts).or_insert(next);
        known.done.insert((model.cid, states.to_vec(), r), id);
        Ok(id)
    }

    /// `behavior` of the minds of an agent at a level, one for each thing that it may see at the start, over `r` steps.
    pub fn behaviors(&mut self, known: &mut Behaviors, agent: usize, level: usize, r: usize) -> Result<Vec<u32>, Error> {
        let mut out = Vec::new();
        for view in self.problem.start.views(agent) {
            let states: Vec<u32> = self.problem.start.belief(agent, view).iter().map(|x| x.0).collect();
            let mind = self.nest.mind(agent, level, view);
            out.push(self.behavior(known, &mind, &states, r)?);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------- any behavior in place of the levels that were not opened

/// What stands for all the levels that were not opened.
#[derive(Clone, Debug)]
pub enum Filling {
    /// The minds at this level.
    Level(usize),
    /// A policy drawn by this number: its action depends on what it sees at the start and on every own action and observation since.
    Drawn(u64),
    /// A mind that plans like all others, but takes agent i for the policy drawn by this number.
    Reply(u64),
}

/// The other agent in a belief that is filled up: a mind, or a drawn policy with all that it knows as one number, or a mind with a belief over the states and
/// a drawn policy, by its place in `Judge::replies`; without an entry there it acts at random.
#[derive(Clone)]
enum Other {
    Mind(Rc<Model>),
    Drawn(u64),
    Reply(usize),
}

type Atoms = Vec<(u32, Other, f64)>;

/// A mind that holds the other agent for a drawn policy: its belief, its best actions once they are known, and its places after (action, observation).
pub struct Reply {
    atoms: Atoms,
    best: Option<Vec<(usize, f64)>>,
    next: FxHashMap<usize, FxHashMap<u32, usize>>,
}

fn mixed(x: u64, y: u64) -> u64 {
    let mut x = x.rotate_left(17) ^ y.wrapping_add(0x9e37_79b9_7f4a_7c15).wrapping_mul(0xff51_afd7_ed55_8ccd);
    x = (x ^ (x >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 29)
}

impl Judge<'_> {
    /// The values of agent i's moves times the probability of what it has seen, by an evaluation of its own that shares nothing with the exact solver but
    /// the minds of the other agent: every level below `next(view)` is what it is, all deeper ones together do what `filling` says.
    pub fn filled(&mut self, prior: &Prior, next: &dyn Fn(u32) -> Option<usize>, filling: &Filling) -> Result<Vec<f64>, Error> {
        let mut atoms: Atoms = Vec::new();
        for (s, view, p) in self.problem.start.belief(0, self.problem.view) {
            let open = next(view);
            for level in (0..open.unwrap_or(WRITTEN)).filter(|&level| prior.weight(level) > 0.0) {
                atoms.push((s, Other::Mind(self.nest.mind(1, level, view)), p * prior.weight(level)));
            }
            if let Some(open) = open {
                let rest = match *filling {
                    Filling::Level(level) => Other::Mind(self.nest.mind(1, level, view)),
                    Filling::Drawn(number) => Other::Drawn(mixed(number, view as u64)),
                    Filling::Reply(number) => {
                        let believed = self.problem.start.belief(1, view).into_iter().map(|(s, own, p)| (s, Other::Drawn(mixed(number, own as u64)), p));
                        self.replies.push(Reply { atoms: believed.collect(), best: None, next: FxHashMap::default() });
                        let (new, known) = (self.replies.len() - 1, atoms.iter().find(|x| matches!(x.1, Other::Reply(_)) && self.problem.start.seen[1][self.place(x.0)] == view));
                        // One mind for each view.
                        match known {
                            Some((_, reply, _)) => reply.clone(),
                            None => Other::Reply(new),
                        }
                    }
                };
                atoms.push((s, rest, p * prior.from(open)));
            }
        }
        for &(a, o) in &self.problem.history {
            atoms = self.step(0, &atoms, a, true)?.1.remove(&o).unwrap_or_default();
        }
        self.play(0, &atoms, self.problem.horizon)
    }

    /// The place of a state in the common belief.
    fn place(&self, state: u32) -> usize {
        self.problem.start.states.iter().position(|x| x.0 == state).expect("a state of the start")
    }

    /// The values of the moves of agent `me`.
    fn play(&mut self, me: usize, atoms: &Atoms, r: usize) -> Result<Vec<f64>, Error> {
        let mut q = Vec::new();
        for a in 0..self.problem.physics.n_actions(me) {
            let (reward, after) = self.step(me, atoms, a, r > 1)?;
            let mut later = Vec::new();
            for atoms in after.into_values() {
                later.push(self.play(me, &atoms, r - 1)?.into_iter().fold(f64::NEG_INFINITY, max));
            }
            q.push(reward + GAMMA * fsum(later));
        }
        Ok(q)
    }

    fn best_reply(&mut self, k: usize) -> Result<Vec<(usize, f64)>, Error> {
        if self.replies[k].best.is_none() {
            let atoms = self.replies[k].atoms.clone();
            let q = self.play(1, &atoms, self.problem.horizon)?;
            // The rule for ties of the exact solver.
            let best = greedy_policy(&q.into_iter().enumerate().collect::<Vec<_>>(), TIE_TOLERANCE);
            self.replies[k].best = Some(best);
        }
        Ok(self.replies[k].best.clone().unwrap())
    }

    /// The same mind after its own action and observation; at random if it holds the observation impossible.
    fn replied(&mut self, k: usize, b: usize, z: u32) -> Result<usize, Error> {
        if k == 0 {
            return Ok(0);
        }
        if !self.replies[k].next.contains_key(&b) {
            let atoms = self.replies[k].atoms.clone();
            let mut after = FxHashMap::default();
            for (z, mut atoms) in self.step(1, &atoms, b, true)?.1 {
                let total = fsum(atoms.iter().map(|x| x.2));
                atoms.iter_mut().for_each(|x| x.2 /= total);
                self.replies.push(Reply { atoms, best: None, next: FxHashMap::default() });
                after.insert(z, self.replies.len() - 1);
            }
            self.replies[k].next.insert(b, after);
        }
        Ok(self.replies[k].next[&b].get(&z).copied().unwrap_or(0))
    }

    /// The expected reward of `a` for agent `me`, and by its observation what may then be.
    fn step(&mut self, me: usize, atoms: &Atoms, a: usize, on: bool) -> Result<(f64, std::collections::BTreeMap<u32, Atoms>), Error> {
        let physics = self.problem.physics.clone();
        let joint = |a: usize, b: usize| if me == 0 { [a, b] } else { [b, a] };
        let (mut rewards, mut after) = (Vec::new(), std::collections::BTreeMap::<u32, (FxHashMap<(u32, u8, u64), usize>, Atoms)>::new());
        for (s, other, w) in atoms {
            let law = match other {
                Other::Mind(mind) => belief::action_distribution(&mut self.bank, mind)?.to_vec(),
                Other::Drawn(knows) => vec![(mixed(*knows, 1) as usize % physics.n_actions(1 - me), 1.0)],
                Other::Reply(k) => self.best_reply(*k)?,
            };
            for (b, p) in law {
                for t in physics.transition(*s, joint(a, b)).iter().filter(|t| t.p > 0.0) {
                    rewards.push(w * p * t.p * t.r[me]);
                    if !on || physics.terminal(t.to) {
                        continue;
                    }
                    for &(z, q) in physics.observe(t.to, joint(a, b), 1 - me).iter().filter(|x| x.1 > 0.0) {
                        let next = match other {
                            Other::Mind(mind) if mind.frame.level == 0 => other.clone(),
                            Other::Mind(mind) => Other::Mind(belief::after(&mut self.bank, mind, b, z, Some(false))?),
                            Other::Drawn(knows) => Other::Drawn(mixed(mixed(*knows, 2 + b as u64), z as u64)),
                            Other::Reply(k) => Other::Reply(self.replied(*k, b, z)?),
                        };
                        let key = match &next {
                            Other::Mind(mind) => (t.to, 0, mind.cid as u64),
                            Other::Drawn(knows) => (t.to, 1, *knows),
                            Other::Reply(k) => (t.to, 2, *k as u64),
                        };
                        for &(o, l) in physics.observe(t.to, joint(a, b), me).iter().filter(|x| x.1 > 0.0) {
                            let (places, atoms) = after.entry(o).or_default();
                            let new = atoms.len();
                            let place = *places.entry(key).or_insert(new);
                            if place == new {
                                atoms.push((t.to, next.clone(), 0.0));
                            }
                            atoms[place].2 += w * p * t.p * q * l;
                        }
                    }
                }
            }
        }
        Ok((fsum(rewards), after.into_iter().map(|(o, x)| (o, x.1)).collect()))
    }
}

/// The behaviors met so far.
#[derive(Default)]
pub struct Behaviors {
    /// By model, states and steps its number.
    done: FxHashMap<(u32, Vec<u32>, usize), u32>,
    /// (action, (observation, number afterwards)...) for each best action.
    numbers: FxHashMap<Vec<(usize, Vec<(u32, u32)>)>, u32>,
}

/// The level that agent i's own frame bears: above all others.
const OWN: usize = super::one_search::LEVELS - 1;

/// The largest probability with which any behavior of the other agent lets agent i see what it has seen. What it does first can depend on what it sees at
/// the start; later on it may know everything.
fn most_likely(problem: &Problem) -> f64 {
    let (physics, history) = (&problem.physics, &problem.history);
    let mut worth: FxHashMap<(usize, u32), f64> = FxHashMap::default();
    fn from(physics: &dyn Physics, history: &[(usize, u32)], k: usize, s: u32, worth: &mut FxHashMap<(usize, u32), f64>) -> f64 {
        if k == history.len() {
            return 1.0;
        }
        if let Some(&x) = worth.get(&(k, s)) {
            return x;
        }
        let x = (0..physics.n_actions(1)).map(|b| step(physics, history, k, s, b, worth)).fold(0.0, max);
        worth.insert((k, s), x);
        x
    }
    fn step(physics: &dyn Physics, history: &[(usize, u32)], k: usize, s: u32, b: usize, worth: &mut FxHashMap<(usize, u32), f64>) -> f64 {
        let (a, o) = history[k];
        let mut sum = 0.0;
        for t in physics.transition(s, [a, b]).iter().filter(|t| !physics.terminal(t.to)) {
            let p = physics.observe(t.to, [a, b], 0).iter().find(|x| x.0 == o).map_or(0.0, |x| x.1);
            if p > 0.0 {
                sum += t.p * p * from(physics, history, k + 1, t.to, worth);
            }
        }
        sum
    }
    if history.is_empty() {
        return 1.0;
    }
    let mut views: FxHashMap<u32, Vec<(u32, f64)>> = FxHashMap::default();
    problem.start.belief(0, problem.view).into_iter().for_each(|(s, view, p)| views.entry(view).or_default().push((s, p)));
    let mut each = |states: &[(u32, f64)]| {
        (0..physics.n_actions(1)).map(|b| states.iter().map(|&(s, p)| p * step(&**physics, history, 0, s, b, &mut worth)).sum::<f64>()).fold(0.0, max)
    };
    fsum(views.values().map(|states| each(states)).collect::<Vec<_>>())
}

/// What enumeration says about a problem, for levels 0 to `deepest` of the other agent.
fn exact_row(problem: &Problem, priors: &[Prior], deepest: usize) -> Result<Map<String, J>, String> {
    let failed = |e: Error| e.to_string();
    let physics = &problem.physics;
    let mut judge = Judge::new(problem);
    let named = |q: &[f64]| J::Object(q.iter().enumerate().map(|(a, &x)| (physics.action_name(0, a).to_string(), J::from(x))).collect());
    let mut row = Map::new();
    let (mut seen, mut alone) = (Vec::new(), Vec::new());
    for level in 0..=deepest {
        seen.push(judge.after(level).map_err(failed)?.map(|x| x.1));
        alone.push(judge.values(&[(level, 1.0)]).map_err(failed)?.map(|q| named(&q)));
    }
    row.insert("seen_by_level".into(), J::from(seen.iter().map(|x| J::from(*x)).collect::<Vec<_>>()));
    row.insert("values_by_level".into(), J::from(alone.into_iter().map(J::from).collect::<Vec<_>>()));
    let mut mixed = Map::new();
    for prior in priors {
        let mut by_level = Vec::new();
        for level in 0..=deepest {
            let weights: Vec<(usize, f64)> = (0..=level).map(|k| (k, prior.weight(k))).collect();
            let q = judge.values(&weights).map_err(failed)?;
            by_level.push(json!({"values": q.as_deref().map(named), "left": prior.from(level + 1)}));
        }
        mixed.insert(prior.name.clone(), J::from(by_level));
    }
    row.insert("mixed".into(), J::Object(mixed));
    row.insert("refutations".into(), J::from(judge.bank.filter.refutations));
    Ok(row)
}

/// The behaviors of the minds of both agents at the start by level, over `r` steps.
fn repeat_row(problem: &Problem, deepest: usize, r: usize) -> Result<Map<String, J>, String> {
    let (mut judge, mut known) = (Judge::new(problem), Behaviors::default());
    let mut row = Map::new();
    for (agent, name) in [(1, "j"), (0, "i")] {
        let mut by_level = Vec::new();
        for level in 1..=deepest {
            by_level.push(judge.behaviors(&mut known, agent, level, r).map_err(|e| e.to_string())?);
        }
        row.insert(format!("behaviors_{name}"), J::from(by_level));
    }
    row.insert("steps_compared".into(), J::from(r));
    Ok(row)
}

// ---------------------------------------------------------------- the command

/// `ipomcp depth --domain NAME --horizon H --steps N --seeds A-B --known LIST [--out FILE]` with what is wanted: `--ways demand,needed,fixed-5,... --priors
/// poisson-1.5,...` a row for each problem, prior and way of the search (`one_search::Way`); `--exact K` a row by enumeration for levels 0 to K; `--repeat K`
/// a row with the behaviors of the levels 1 to K. `--limit N`, `--memory-kib N`: where a search is given up.
pub fn main(argv: &[String]) -> Result<(), String> {
    let run = || -> Result<(), String> {
        let args = Args::parse(argv);
        let known = Known::read(&args)?;
        let mut out: Box<dyn Write> = match args.get("out") {
            Some(path) => Box::new(OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("{path}: {e}"))?),
            None => Box::new(std::io::stdout()),
        };
        let number = |flag: &str| args.get(flag).ok_or_else(|| format!("--{flag} is required"))?.parse::<u64>().map_err(|_| format!("bad --{flag}"));
        let domain = args.get("domain").ok_or("--domain is required")?;
        let (horizon, steps) = (number("horizon")? as usize, number("steps")? as usize);
        let seeds = args.get("seeds").ok_or("--seeds is required")?;
        let (first, last) = seeds.split_once('-').and_then(|x| Some((x.0.parse::<u64>().ok()?, x.1.parse::<u64>().ok()?))).ok_or("--seeds is FIRST-LAST")?;
        let priors = args.str_or("priors", "poisson-1.5").split(',').map(Prior::named).collect::<Result<Vec<_>, _>>()?;
        // A way of our search, else one of the search of 2017 or of enumeration.
        let ways = args.str_or("ways", "").split(',').filter(|name| !name.is_empty());
        let ways = ways.map(|name| bb::Way::named(name).map_or_else(|| Way::named(name).map(Ok), |way| Ok(Err(way))).map(|way| (name, way))).collect::<Result<Vec<_>, _>>()?;
        let limit = |flag: &str| if args.has(flag) { number(flag) } else { Ok(u64::MAX) };
        let cap = Cap { products: limit("limit")?, memory_kib: limit("memory-kib")? };
        for seed in first..=last {
            belief::reset();
            let head = json!({"domain": domain, "horizon": horizon, "steps": steps, "seed": seed});
            let mut write = |kind: &str, more: J, row: Result<Map<String, J>, String>| {
                let mut line = head.as_object().unwrap().clone();
                line.insert("kind".into(), J::from(kind));
                line.extend(more.as_object().unwrap().clone());
                line.extend(row.unwrap_or_else(|error| Map::from_iter([("error".to_string(), J::from(error))])));
                writeln!(out, "{}", J::Object(line)).and_then(|_| out.flush()).map_err(|e| e.to_string())
            };
            let Some(problem) = make(domain, horizon, steps, seed)? else {
                write("no problem", json!({}), Ok(Map::new()))?;
                continue;
            };
            if args.has("digests") {
                for line in digests(&problem).map_err(|e| e.to_string())? {
                    writeln!(out, "{line}").map_err(|e| e.to_string())?;
                }
                continue;
            }
            refuse(&problem, &known)?;
            let physics = &problem.physics;
            let history: Vec<J> = problem.history.iter().map(|&(a, o)| json!([physics.action_name(0, a), physics.obs_value(o).to_json()])).collect();
            let states: Vec<J> = problem.start.states.iter().map(|&(s, p)| json!([physics.state_value(s).to_json(), p])).collect();
            // For the bound that needs no search: the most that the returns can differ, and the most likely that what agent i has seen can be made.
            let (low, high) = physics.reward_bounds(0);
            let range = (0..horizon).fold(0.0, |x, _| 1.0 + GAMMA * x) * (high - low);
            let more = json!({"states": states, "history": history, "played_against_level": problem.played, "range_of_returns": range, "most_likely": most_likely(&problem)});
            write("problem", more, Ok(Map::new()))?;
            if args.has("exact") {
                write("exact", json!({}), exact_row(&problem, &priors, number("exact")? as usize))?;
            }
            if args.has("repeat") {
                write("repeat", json!({}), repeat_row(&problem, number("repeat")? as usize, horizon))?;
            }
            for prior in &priors {
                for (name, way) in &ways {
                    let row = match way {
                        Ok(way) => decide_depths(&problem, prior, way, cap),
                        Err(way) => bb::decide_depths(&problem, prior, *way, cap.products, cap.memory_kib),
                    };
                    write("search", json!({"prior": prior.name, "way": name}), row)?;
                }
            }
        }
        Ok(())
    };
    // Enumeration recurses as deep as the horizon times the level.
    std::thread::scope(|scope| std::thread::Builder::new().stack_size(512 << 20).spawn_scoped(scope, run).expect("a thread").join())
        .map_err(|_| "a decision panicked".to_string())?
}

/// Agent i's beliefs if the other agent is at one level for sure, for the levels of `refuse`: those before each own step and the one of the decision, a
/// line for each in the form of a list of known beliefs. Nothing is decided.
fn digests(problem: &Problem) -> Result<Vec<String>, Error> {
    let (mut judge, mut lines, steps) = (Judge::new(problem), Vec::new(), problem.history.len());
    for level in 0..=if steps == 0 { 3 } else { 2 } {
        let mut now = judge.at_start(level);
        for n in 0..=steps {
            let said = if n == steps { "decided here" } else { "passed through on the way to a later decision" };
            let digest = belief::digest_of(&now);
            lines.push(format!("{}\t{}\t{}\t{digest}\t{said}: levels of the other agent, {steps} steps, seed {}", problem.domain, level + 1, problem.horizon, problem.seed));
            let Some(&(a, o)) = problem.history.get(n) else { break };
            let model = judge.own(now);
            now = match belief::update(&mut judge.bank, &model, a, o, Some(false)) {
                Ok(next) => next.belief,
                Err(Error::Unsupported(_)) => break,
                Err(e) => return Err(e),
            };
        }
    }
    Ok(lines)
}

/// No belief of the study: agent i's belief if the other agent is at one level for sure, for the levels that the study has.
fn refuse(problem: &Problem, known: &Known) -> Result<(), String> {
    let mut judge = Judge::new(problem);
    for level in 0..=if problem.history.is_empty() { 3 } else { 2 } {
        if let Some((belief, _)) = judge.after(level).map_err(|e| e.to_string())? {
            known.refuse(&belief::digest_of(&belief))?;
        }
    }
    Ok(())
}

/// Problems for the checks of all engines.
#[cfg(test)]
pub mod problems {
    use super::*;
    use crate::planner::one_search::tests::physics_of;

    /// A problem of a domain of the study as the table has it, or of a small domain made at random, where both agents see something at the start.
    pub fn problem(domain: &str, horizon: usize, steps: usize, seed: u64) -> Option<Problem> {
        if domain != "small" {
            return make(domain, horizon, steps, seed).unwrap();
        }
        let physics = physics_of("small", seed);
        let mut rng = PyRandom::from_text(&format!("depth/small/{seed}/{horizon}/{steps}"));
        let drawn: Vec<(u32, f64)> = physics.initial().iter().map(|x| (x.0, -(1.0 - rng.random()).ln())).collect();
        let total = fsum(drawn.iter().map(|x| x.1));
        let states: Vec<(u32, f64)> = drawn.iter().map(|x| (x.0, x.1 / total)).collect();
        let seen = [0, 1].map(|_| (0..states.len()).map(|_| rng.choice(2) as u32).collect::<Vec<u32>>());
        let mut problem = Problem { domain: "small".into(), horizon, seed, physics: physics.clone(), view: seen[0][0], start: Start { states, seen }, history: Vec::new(), played: None };
        // What agent i sees: drawn from a play against moves at random.
        let mut state = problem.start.belief(0, problem.view)[0].0;
        for _ in 0..steps {
            let joint = [rng.choice(physics.n_actions(0)), rng.choice(physics.n_actions(1))];
            let next: Vec<(u32, f64)> = physics.transition(state, joint).iter().filter(|t| !physics.terminal(t.to)).map(|t| (t.to, t.p)).collect();
            if next.is_empty() {
                return None;
            }
            state = next[rng.choices(&next.iter().map(|x| x.1).collect::<Vec<_>>(), 1)[0]].0;
            let law = physics.observe(state, joint, 0);
            problem.history.push((joint[0], law[rng.choices(&law.iter().map(|x| x.1).collect::<Vec<_>>(), 1)[0]].0));
        }
        Some(problem)
    }

    /// (domain, horizon, own steps before, seeds)
    pub const PROBLEMS: [(&str, usize, usize, std::ops::Range<u64>); 14] = [
        ("small", 2, 0, 0..60),
        ("small", 3, 0, 60..80),
        ("small", 2, 1, 80..120),
        ("small", 2, 2, 120..150),
        ("small", 3, 1, 150..160),
        ("tiger-joint-v1", 2, 0, 0..6),
        ("tiger-joint-v2", 3, 0, 0..2),
        ("tiger-joint-v3", 2, 1, 0..6),
        ("tiger-joint-v4", 2, 2, 0..6),
        ("uav-v1", 2, 0, 0..3),
        ("uav-v2", 2, 1, 0..3),
        ("pe-r2-v1", 2, 0, 0..4),
        ("pe-r23-v2", 2, 1, 0..4),
        ("pe-r54-v2", 2, 2, 0..4),
    ];
    /// More of them, which take the exact solver too long.
    pub const LONG: (&str, usize, usize, std::ops::Range<u64>) = ("tiger-joint-v2", 3, 0, 2..6);

    /// Prints the beliefs that the checks meet, for the lists of what no later draw may use.
    #[test]
    #[ignore]
    fn beliefs_of_the_checks() {
        for (domain, horizon, steps, seeds) in PROBLEMS.into_iter().chain([LONG]).filter(|x| x.0 != "small") {
            for seed in seeds {
                crate::belief::reset();
                if let Some(problem) = problem(domain, horizon, steps, seed) {
                    super::digests(&problem).unwrap().iter().for_each(|line| println!("{line}, a check"));
                }
            }
        }
    }
}
