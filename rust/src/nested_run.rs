//! `decide --planner intmcp --intmcp-nested WORDS`: one decision of `nested.rs`, scored against the exact values of its problem, in the row
//! format and with the clocks of the present version (`run.rs`); `Live`, the same agent in an episode. `range`: the paper's constant c,
//! measured as the authors did.

use std::collections::BTreeMap;
use std::rc::Rc;

use rustc_hash::FxHashMap;
use serde_json::{Map, Value as J};

use crate::belief::{self, Model};
use crate::domains::PursuitEvasion;
use crate::exact::Exact;
use crate::intmcp::{NULL_ACTION, NULL_OBS};
use crate::intmcp_pe::{chaser_observation, PeModel, CHASER, RUNNER};
use crate::nested::{planted, Grain, Nested, Points};
use crate::nested_games::{Game, Kernels, Pursuit};
use crate::physics::{make_physics, Physics, Tables};
use crate::pyval::V;
use crate::rng::PyRandom;
use crate::run::{aside, clock, finish_intmcp, greedy_policy, row_head, tick, Args, Problem, GAMMA};

/// The model on which I-NTMCP plans: the authors' own in Pursuit-Evasion, our kernels elsewhere.
pub fn game_of(physics: &Rc<dyn Physics>) -> Game {
    match pursuit_of(&**physics) {
        Some(grid) => Game::Pursuit(Box::new(Pursuit::new(PeModel::of(PursuitEvasion::changed(grid.runner_start, grid.chaser_start, grid.goals.clone(), grid.hearing))))),
        None => Game::Kernels(Kernels::new(physics.clone())),
    }
}

fn pursuit_of(physics: &dyn Physics) -> Option<&PursuitEvasion> {
    physics.as_any().downcast_ref::<Tables<PursuitEvasion>>().map(|t| &t.native)
}

/// What the row of a lost belief says.
pub const LOST: &str = "I-NTMCP: no particle fits the history";

/// The words of the new version: `--intmcp-nested WORDS`, or `--intmcp-variant nested,WORDS`, which does the same. None if neither is there;
/// `--intmcp-variant` with another text means what it means in `run.rs`. The words hold every setting, so no other flag of I-NTMCP and no
/// `--cold` may stand beside them, nor either form twice.
pub fn words(args: &Args) -> Result<Option<&str>, String> {
    if !args.has("intmcp-nested") && !args.all("intmcp-variant").any(|text| text.starts_with("nested,")) {
        return Ok(None);
    }
    let flags: Vec<&str> = args.names().filter(|&name| (name.starts_with("intmcp-") || name == "cold") && !(planted(40) && name == "intmcp-uct-c")).collect();
    let given: Vec<&str> = args.all("intmcp-nested").chain(args.all("intmcp-variant")).collect();
    match (&flags[..], &given[..]) {
        (&["intmcp-nested"], &[words]) => Ok(Some(words)),
        (&["intmcp-variant"], &[_]) if planted(45) => Ok(Some("code")),
        (&["intmcp-variant"], &[text]) => Ok(text.strip_prefix("nested,")),
        _ => Err(format!("--intmcp-nested WORDS or --intmcp-variant nested,WORDS stands once and alone, no other flag of I-NTMCP and no --cold beside it: {flags:?} with {given:?}")),
    }
}

/// The new version along one real history, with the steps and observations of our kernels and the clock of its last search. `decide` and
/// `episode` both play it.
pub struct Live {
    pub agent: Nested,
    physics: Rc<dyn Physics>,
    /// The top agent's first observation: none outside of Pursuit-Evasion, there that of the briefing step, not known before it.
    first: Option<u32>,
    begun: bool,
    /// After each real step the share of the particles that contradict the history.
    pub forced_shares: Vec<f64>,
    pub search_cpu_seconds: f64,
}

impl Live {
    pub fn new(points: Points, physics: Rc<dyn Physics>, level: usize, sims: usize, horizon: usize, seed: i64) -> Result<Live, String> {
        let game = game_of(&physics);
        let (ego, first) = if matches!(game, Game::Pursuit(_)) { (CHASER, None) } else { (0, Some(NULL_OBS)) };
        let agent = Nested::new(points, game, ego, level, sims, horizon, GAMMA, seed)?;
        Ok(Live { agent, physics, first, begun: false, forced_shares: vec![], search_cpu_seconds: 0.0 })
    }

    /// One search. The first one makes the belief at the start of the episode, inside its clock, as `intmcp.rs` does. None before the briefing.
    pub fn search(&mut self) -> Option<usize> {
        let first = self.first?;
        let mut started = clock();
        if !self.begun {
            self.begun = true;
            self.agent.begin(first);
            if planted(46) {
                started = clock();
            }
        }
        let action = self.agent.search();
        self.search_cpu_seconds = clock() - started + if planted(41) { self.search_cpu_seconds } else { 0.0 };
        Some(action)
    }

    /// Whether no particle fits the history. Then there is no decision, as for a lost belief of IPF + RTS.
    pub fn lost(&self) -> bool {
        self.agent.lost
    }

    /// (action, mean return) of the actions that were tried; nothing before the first search.
    pub fn values(&self) -> Vec<(usize, f64)> {
        if self.begun { self.agent.values() } else { vec![] }
    }

    pub fn update(&mut self, action: usize, observation: u32) {
        let pursuit = matches!(self.agent.game, Game::Pursuit(_));
        let obs = if pursuit { chaser_observation(&self.physics.obs_value(observation)) } else { observation };
        if self.first.is_none() {
            self.first = Some(obs);
            return;
        }
        self.agent.update(action, obs);
        if !self.agent.lost {
            self.forced_shares.push(self.agent.contradicting_share());
        }
    }
}

/// One decision. The row has the fields of the present version and besides `reading` (the words), `points` (every setting written out),
/// `visits` and `work`; with `--measure` also the largest size of the trees and the distance of the beliefs from the exact ones. What only
/// measures lies outside of the clocks.
pub fn decide(problem: &Problem, args: &Args, words: &str) -> Result<Map<String, J>, String> {
    let points = Points::parse(words)?;
    let (budget, seed) = (args.int("budget", 0), args.int("seed", 0));
    let mut row = row_head(problem, "intmcp", budget, seed, args.int("modeled", 0), args.int("particles", 0));
    row.insert("intmcp_variant".into(), J::from(format!("nested,{words}")));
    row.insert("reading".into(), J::from(words));
    row.insert("points".into(), J::from(points.text()));
    let started = clock();
    let mut live = Live::new(points, problem.physics.clone(), problem.level, budget as usize, problem.horizon, seed)?;
    live.agent.measure = args.has("measure");
    let mut returned = live.search();
    for &(a, o) in &problem.history {
        live.update(a, o);
        if live.lost() {
            // The fields of a lost belief of IPF + RTS (`rts.rs`); a belief is always lost in an update.
            row.insert("failure".into(), J::from(LOST));
            row.insert("loss".into(), J::Null);
            row.insert("failed_in".into(), J::from("updates"));
            row.insert("failed_cpu_seconds".into(), J::from(clock() - started));
            row.insert("work".into(), aside(|| work(&live.agent)));
            return Ok(row);
        }
        returned = live.search();
    }
    let total = clock() - started + if planted(42) { live.search_cpu_seconds } else { 0.0 };
    let returned = returned.ok_or("ValueError: A policy requires finite action values (no step after the briefing)")?;
    let physics = &*problem.physics;
    let values = live.values();
    let policy = greedy_policy(&values, 0.0);
    finish_intmcp(&mut row, problem, &policy, &values, Some(physics.action_name(0, returned).to_string()), live.search_cpu_seconds, total, &live.forced_shares);
    aside(|| -> Result<(), String> {
        tick(1 << 20);
        let agent = &mut live.agent;
        row.insert("visits".into(), J::from((0..physics.n_actions(0)).map(|a| agent.trees[0].action(agent.root, a).0).collect::<Vec<_>>()));
        row.insert("work".into(), work(agent));
        if agent.measure && problem.json.contains_key("belief") {
            row.insert("distance".into(), J::Object(distance(problem, agent)?));
        }
        Ok(())
    })?;
    Ok(row)
}

/// Simulated steps of the last decision and of the searches before it, per tree (the top one first), and what the refill did.
fn work(agent: &Nested) -> J {
    let part = |tallies: &[crate::nested::Tally]| {
        let mut out = Map::new();
        let trees = agent.trees.len();
        let sum = |f: fn(&crate::nested::Tally) -> &Vec<u64>| (0..trees).map(|k| tallies.iter().map(|t| f(t)[k]).sum::<u64>()).collect::<Vec<_>>();
        out.insert("search".into(), J::from(sum(|t| &t.search)));
        out.insert("refill".into(), J::from(sum(|t| &t.refill)));
        out.insert("asked".into(), J::from(sum(|t| &t.asked)));
        out.insert("missing".into(), J::from(sum(|t| &t.missing)));
        out.insert("made".into(), J::from(sum(|t| &t.made)));
        out.insert("misses".into(), J::from(sum(|t| &t.misses)));
        out.insert("nodes".into(), J::from(sum(|t| &t.nodes)));
        out.insert("grains".into(), J::from(sum(|t| &t.grains)));
        let one = |f: fn(&crate::nested::Tally) -> u64| J::from(tallies.iter().map(f).sum::<u64>());
        out.insert("back".into(), one(|t| t.back));
        out.insert("lost".into(), one(|t| t.lost));
        out.insert("forced".into(), one(|t| t.forced));
        out.insert("contradict".into(), one(|t| t.contradict));
        J::Object(out)
    };
    let (last, before) = agent.tally.split_last().unwrap();
    let mut out = Map::new();
    out.insert("last".into(), part(std::slice::from_ref(last)));
    out.insert("before".into(), part(before));
    if agent.measure {
        out.insert("bytes".into(), J::from(agent.most_bytes));
    }
    J::Object(out)
}

// ---------------------------------------------------------------- distance of the beliefs from the exact ones

/// The exact belief of j (level 1) at each of its histories, a node of the tree below the top one; none for a history that cannot happen under
/// j's model (it goes on after the end of the episode, where a version keeps such particles).
pub struct Mind {
    pub bank: Exact,
    start: Rc<Model>,
    models: FxHashMap<u32, Option<Rc<Model>>>,
}

impl Mind {
    pub fn new(physics: &Rc<dyn Physics>, horizon: usize) -> Mind {
        let bank = Exact::new(physics.clone(), horizon, GAMMA, usize::MAX, 200_000);
        let i = crate::exact::build(physics, 2);
        let start = i.belief.as_ref().unwrap().mass[0].1.clone();
        Mind { bank, start, models: FxHashMap::default() }
    }

    pub fn at(&mut self, agent: &Nested, history: u32) -> Result<Option<Rc<Model>>, String> {
        if let Some(model) = self.models.get(&history) {
            return Ok(model.clone());
        }
        let node = agent.trees[1].nodes[history as usize];
        let physics = self.bank.physics.clone();
        let pursuit = pursuit_of(&*physics).is_some();
        let before = if node.len == 1 { Some(self.start.clone()) } else { self.at(agent, node.parent)? };
        let model = match before {
            Some(before) if node.len > 1 || pursuit => {
                // In Pursuit-Evasion the first observation comes from the briefing step, at which no action matters.
                let action = if node.action == NULL_ACTION || planted(20) { 0 } else { node.action as usize };
                let obs = if pursuit { physics.obs_id(&runner_observation(node.obs)) } else { node.obs };
                match belief::advance(&mut self.bank, &before, action, obs, Some(false)) {
                    Ok(model) => Some(model),
                    Err(belief::Error::Unsupported(_)) => None,
                    Err(e) => return Err(e.to_string()),
                }
            }
            before => before,
        };
        self.models.insert(history, model.clone());
        Ok(model)
    }
}

/// The authors' runner observation as that of our kernels (walls, seen, heard, goal).
fn runner_observation(bits: u32) -> V {
    let bit = |k: u32| V::Bool(bits >> k & 1 == 1);
    V::Seq(vec![V::Seq((0..4).map(bit).collect()), bit(4), bit(5), V::Int((bits >> 6 & 63) as i64)])
}

/// The state of our kernels for a state of the game.
fn kernel_state(physics: &dyn Physics, state: u32) -> u32 {
    match physics.as_any().downcast_ref::<Tables<PursuitEvasion>>() {
        None => state,
        Some(tables) => {
            let s = state as i64;
            let directions = if planted(21) { (s >> 14 & 3, s >> 12 & 3) } else { (s >> 12 & 3, s >> 14 & 3) };
            tables.state_id((s & 63, s >> 6 & 63, directions.0 as u8, directions.1 as u8, s >> 16 & 63))
        }
    }
}

/// Half the sum of absolute differences.
pub fn variation<K: Ord>(a: &BTreeMap<K, f64>, b: &BTreeMap<K, f64>) -> f64 {
    let mut sum = 0.0;
    for (k, &p) in a {
        sum += (p - b.get(k).copied().unwrap_or(0.0)).abs();
    }
    for (k, &p) in b {
        if !a.contains_key(k) {
            sum += p;
        }
    }
    if planted(22) { sum } else { sum / 2.0 }
}

fn shares<K: Ord>(items: impl Iterator<Item = (K, f64)>) -> BTreeMap<K, f64> {
    let mut out = BTreeMap::new();
    for (k, p) in items {
        *out.entry(k).or_insert(0.0) += p;
    }
    out
}

/// Distances (total variation) at the time of the decision, against the problem's stored exact belief:
/// - `state`, `pair`: the particles of the real history, over physical states, and over (state, belief of j);
/// - `below`: the particles in the nodes of j's histories against j's exact beliefs, weighted by X;
/// - `law`: j's predicted action at these histories against j's exact policy, weighted by X, over the share `known` of the weight whose
///   belief of j stands in the exact belief of i;
/// - `impossible`: the share of the particles whose history of j cannot happen under j's model. No exact pair and no exact belief of j is like
///   them, so they count in full in `pair` and `below`.
pub fn distance(problem: &Problem, agent: &mut Nested) -> Result<Map<String, J>, String> {
    let mut out = Map::new();
    if problem.level != 2 {
        return Ok(out);
    }
    let physics = problem.physics.clone();
    let exact = &problem.json["belief"];
    let states: Vec<&str> = exact["states"].as_array().ok_or("states")?.iter().map(|s| s.as_str().unwrap()).collect();
    let minds: Vec<(&str, Vec<f64>)> = exact["minds"]
        .as_array()
        .ok_or("minds")?
        .iter()
        .map(|m| (m["digest"].as_str().unwrap(), m["law"].as_array().unwrap().iter().map(|p| p.as_f64().unwrap()).collect()))
        .collect();
    let atoms: Vec<(usize, usize, f64)> = exact["atoms"]
        .as_array()
        .ok_or("atoms")?
        .iter()
        .map(|a| (a[0].as_u64().unwrap() as usize, a[1].as_u64().unwrap() as usize, a[2].as_f64().unwrap()))
        .collect();
    let text = |state: u32| physics.state_text(kernel_state(&*physics, state)).1.clone();
    let digest = |m: &Model| belief::digest_of(m.belief.as_ref().unwrap()).to_string();
    let mut mind = Mind::new(&physics, problem.horizon);
    let root = agent.root;
    // At the start of the episode the belief is b0 itself; its draws would only measure their own number.
    let top: Vec<Grain> = agent.grains(0, root, 10_000);
    let share = 1.0 / top.len() as f64;
    let (mut pairs, mut impossible) = (vec![], 0);
    for g in &top {
        let other = match mind.at(agent, g.other)? {
            Some(model) => digest(&model),
            None => {
                impossible += 1;
                if planted(27) {
                    continue;
                }
                "impossible".into()
            }
        };
        pairs.push(((text(g.state), other), share));
    }
    out.insert("impossible".into(), J::from(impossible as f64 * share));
    let ours = shares(pairs.iter().cloned());
    let theirs = shares(atoms.iter().map(|&(s, m, p)| ((states[s].to_string(), minds[m].0.to_string()), p)));
    out.insert("pair".into(), J::from(variation(&ours, &theirs)));
    let ours = shares(pairs.iter().map(|((s, _), p)| (s.clone(), *p)));
    let theirs = shares(atoms.iter().map(|&(s, _, p)| (states[s].to_string(), p)));
    out.insert("state".into(), J::from(variation(&ours, &theirs)));
    out.insert("particles".into(), J::from(top.len()));
    let known: FxHashMap<&str, &Vec<f64>> = minds.iter().map(|(d, law)| (*d, law)).collect();
    let histories = shares(top.iter().map(|g| (g.other, share)));
    let (mut below, mut law, mut weight) = (0.0, 0.0, 0.0);
    for (&history, &x) in &histories {
        let Some(model) = mind.at(agent, history)? else {
            below += if planted(28) { 0.0 } else { x };
            continue;
        };
        let list = agent.grains(1, history, 1_000);
        if list.is_empty() {
            below += x;
        } else {
            let ours = shares(list.iter().map(|g| (text(g.state), 1.0 / (if planted(25) { top.len() } else { list.len() }) as f64)));
            let theirs = shares(model.belief.as_ref().unwrap().mass.iter().map(|(s, _, p)| (physics.state_text(*s).1.clone(), *p)));
            below += if planted(24) { variation(&ours, &theirs) } else { x * variation(&ours, &theirs) };
        }
        if let Some(exact) = known.get(digest(&model).as_str()) {
            let ours = agent.law(1, if planted(23) { agent.trees[1].nodes[history as usize].parent } else { history });
            law += x * ours.iter().zip(exact.iter()).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.0;
            weight += x;
        }
    }
    out.insert("below".into(), J::from(below));
    out.insert("law".into(), if weight > 0.0 { J::from(law / weight) } else { J::Null });
    out.insert("known".into(), J::from(weight));
    out.insert("histories".into(), J::from(histories.len()));
    Ok(out)
}

// ---------------------------------------------------------------- the constant c

/// The discounted return of agent `who` over `steps` steps from b0: planning at the paper's level 0 with c = 0 against an agent that acts
/// uniformly at random, or acting at random itself (`sims` 0).
fn sample_run(physics: &Rc<dyn Physics>, who: usize, steps: usize, sims: usize, seed: i64) -> Result<f64, String> {
    let mut game = game_of(physics);
    let mut world = PyRandom::from_text(&format!("range/{seed}"));
    let pursuit = matches!(game, Game::Pursuit(_));
    // The runner's first observation holds its goal, so the state is drawn as the chaser sees it.
    let (state, first) = if pursuit {
        let (state, runner_obs) = game.first(CHASER, 0, &mut world);
        let chaser_obs = game.first(RUNNER, runner_obs, &mut world).1;
        let mut first = [0; 2];
        (first[RUNNER], first[CHASER]) = (runner_obs, chaser_obs);
        (state, first)
    } else {
        (game.first(0, NULL_OBS, &mut world).0, [NULL_OBS; 2])
    };
    let mut points = Points::paper();
    points.c = crate::nested::C::Given([0.0; 2]);
    // The authors measure c with random rollouts.
    points.know = crate::nested::Know::None;
    let mut agent = if sims > 0 { Some(Nested::new(points, game_of(physics), who, 1, sims, steps, GAMMA, seed)?) } else { None };
    if let Some(agent) = &mut agent {
        agent.begin(first[who]);
    }
    let (mut state, mut total, mut weight) = (state, 0.0, 1.0);
    for step in 0..steps {
        let mut joint = [0; 2];
        joint[1 - who] = world.choice(game.actions(1 - who));
        joint[who] = match &mut agent {
            Some(agent) => agent.search(),
            None => world.choice(game.actions(who)),
        };
        let out = game.step(state, joint, &mut world);
        total += weight * out.r[who];
        weight *= GAMMA;
        if out.done || step + 1 == steps {
            break;
        }
        if let Some(agent) = &mut agent {
            agent.update(joint[who], out.obs[who]);
            if agent.lost && !planted(53) {
                return Err(format!("range: the belief of agent {who} is lost (seed {seed}, M = {sims})"));
            }
        }
        state = out.to;
    }
    Ok(total)
}

/// `range --domain D --horizon H --seed S`: c = highest return of the paper's level 0 with c = 0 against a random agent (the highest over
/// several numbers of simulations, 50 episodes each) minus the lowest return of a random agent against a random one (200 episodes).
/// These numbers are the authors' (`iros_paper/uct_c_exp_process.rst`: "10-50" episodes, "the max over all the different #sims used",
/// "same or larger number of episodes").
pub fn range(args: &Args) -> Result<Map<String, J>, String> {
    let domain = args.get("domain").ok_or("--domain is required")?;
    let horizon = args.int("horizon", 0) as usize;
    let seed = args.int("seed", 0);
    let (episodes, random) = (args.int("episodes", 50), args.int("random-episodes", 200));
    let physics = make_physics(domain)?;
    let mut row = Map::new();
    row.insert("domain".into(), J::from(domain));
    row.insert("horizon".into(), J::from(horizon));
    row.insert("seed".into(), J::from(seed));
    // Our agent i first. In Pursuit-Evasion it is the chaser, the authors' agent 1.
    let agents = if pursuit_of(&*physics).is_some() { [CHASER, RUNNER] } else { [0, 1] };
    let mut c = [0.0; 2];
    for (name, who) in ["i", "j"].iter().zip(agents) {
        let (mut high, mut low) = (f64::NEG_INFINITY, f64::INFINITY);
        for (n, sims) in [250, 1000, 4000].into_iter().enumerate() {
            for e in 0..episodes {
                high = high.max(sample_run(&physics, who, horizon, sims, seed + n as i64 * episodes + e)?);
            }
        }
        for e in 0..random {
            low = low.min(sample_run(&physics, who, horizon, 0, seed + 3 * episodes + e)?);
        }
        c[who] = high - low;
        let mut part = Map::new();
        part.insert("high".into(), J::from(high));
        part.insert("low".into(), J::from(low));
        part.insert("c".into(), J::from(high - low));
        row.insert((*name).into(), J::Object(part));
    }
    // In the game's own numbering of the agents, as `c=` takes them.
    row.insert("c".into(), J::from(format!("{}:{}", c[0], c[1])));
    Ok(row)
}

#[cfg(test)]
#[path = "nested_run_tests.rs"]
pub mod tests;
