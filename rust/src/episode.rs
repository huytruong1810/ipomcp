//! `ipomcp episode ...`: episodes of one arm against the exact level-1 opponent (`experiments/online_episodes.py`).
//!
//! One live agent per episode: decide, step, update the root. The world, each agent's sensor and each agent's ties have their own
//! streams, derived from the episode number; i's planner seed is the episode number.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use serde_json::{Map, Value as J};

use crate::belief::{self, Error, Model};
use crate::domains::{PE_CHASER_STARTS, PE_RUNNER_STARTS};
use crate::exact::{Exact, TIE_TOLERANCE};
use crate::intmcp::{Agent, Options};
use crate::intmcp_pe::PursuitAgent;
use crate::nested::{planted, Points};
use crate::nested_run::Live;
use crate::physics::{make_physics, Physics};
use crate::rng::PyRandom;
use crate::planner::Planner;
use crate::rts::Rts;
use crate::run::{cpu_seconds, greedy_policy, Args, GAMMA};

/// A float that JSON cannot hold; written as Python writes it.
const NAN: &str = "\u{0}NaN";

fn nan() -> J {
    J::from(NAN)
}

/// `json.dumps` with NaN as Python writes it.
fn dumps(value: &J) -> String {
    serde_json::to_string(value).unwrap().replace("\"\\u0000NaN\"", "NaN")
}

enum Arm {
    Intmcp(Box<Agent>),
    Pursuit(Box<PursuitAgent>),
    Nested(Box<Live>),
    Rts { rts: Box<Rts>, model: Rc<Model> },
    Exact { bank: Box<Exact>, model: Rc<Model>, horizon: usize },
    Mcts(Box<Planner>),
}

impl Arm {
    /// `Arm.searches()`: why the searches since the last call ended; our planner only (its arms are certified).
    fn searches(&mut self) -> Option<J> {
        match self {
            Arm::Mcts(planner) => Some(planner.take_searches()),
            _ => None,
        }
    }
}

enum Failure {
    /// An expected end: "Window" or "Collapsed".
    Ended(&'static str),
    Raised(String),
}

impl Arm {
    fn new(physics: &Rc<dyn Physics>, level: usize, horizon: usize, flags: &[String], seed: i64) -> Result<Arm, String> {
        if flags == ["exact"] {
            let mut bank = Exact::new(physics.clone(), horizon, GAMMA, 100_000, 200_000);
            bank.horizon = horizon;
            let model = crate::exact::build(physics, level);
            return Ok(Arm::Exact { bank: Box::new(bank), model, horizon });
        }
        let args = Args::parse(flags);
        if ["ladder", "count-work", "cold", "intmcp-record", "intmcp-end-diag", "intmcp-refill"].iter().any(|f| args.has(f)) {
            return Err("ValueError: An episode arm takes no ladder, work count, cold start, record or diagnostic".into());
        }
        let budget = args.int("budget", 0) as usize;
        match args.get("planner") {
            Some("intmcp") => {
                if let Some(words) = crate::nested_run::words(&args)? {
                    if args.has("measure") {
                        return Err("ValueError: An episode arm measures nothing".into());
                    }
                    let points = if planted(39) { Points::code() } else { Points::parse(words)? };
                    return Ok(Arm::Nested(Box::new(Live::new(points, physics.clone(), level, budget, horizon, seed)?)));
                }
                if args.str_or("intmcp-variant", "published") != "rejection" {
                    return Err("unimplemented: an I-NTMCP variant other than rejection".into());
                }
                let mut ignored = serde_json::Map::new();
                let uct_c = crate::run::uct_c(&args, &mut ignored)?;
                if args.str_or("intmcp-model", "kernels") == "authors" {
                    let mut agent = PursuitAgent::new(physics.clone(), level, budget, horizon, seed, args.str_or("intmcp-rollouts", "random"))?;
                    if let Some(c) = uct_c {
                        agent.agent.set_uct_c(c);
                    }
                    return Ok(Arm::Pursuit(Box::new(agent)));
                }
                let opts = Options { end_token: args.has("intmcp-end-token"), end_diag: false };
                let mut agent = Agent::new(physics.clone(), level, budget, horizon, GAMMA, seed, opts);
                if let Some(c) = uct_c {
                    agent.set_uct_c(c);
                }
                Ok(Arm::Intmcp(Box::new(agent)))
            }
            Some("rts") => {
                if !args.has("rts-published") || args.str_or("particle-filter", "sampled") != "sampled" || args.int("particles", 0) == 0 {
                    return Err("unimplemented: IPF + RTS other than --rts-published with sampled particles".into());
                }
                let rts = Rts::new(physics.clone(), horizon, budget, args.int("particles", 0) as usize, seed, args.int("reference-cache", 200_000) as usize);
                let model = crate::rts::build(&rts, physics, level).map_err(|e| e.to_string())?;
                Ok(Arm::Rts { rts: Box::new(rts), model })
            }
            Some("mcts") => {
                crate::planner::check_flags(&args)?;
                if args.str_or("compression", "stratified") != "stratified" {
                    return Err("unimplemented: head-tail compression in episodes".into());
                }
                let planner = Planner::new(physics.clone(), level, horizon, budget, args.int("modeled", 0) as usize, args.int("particles", 0) as usize, seed, false)?;
                Ok(Arm::Mcts(Box::new(planner)))
            }
            other => Err(format!("unimplemented: episode arm --planner {other:?}")),
        }
    }

    fn status(&self, error: Error) -> Failure {
        match (self, error) {
            (Arm::Exact { .. }, Error::Budget(_)) => Failure::Ended("Window"),
            (Arm::Rts { .. }, Error::Unsupported(_)) => Failure::Ended("Collapsed"),
            (Arm::Nested(_), Error::Unsupported(_)) if !planted(52) => Failure::Ended("Collapsed"),
            (_, e) => Failure::Raised(e.to_string()),
        }
    }

    /// `decide()`: i's policy.
    fn decide(&mut self) -> Result<Vec<(usize, f64)>, Failure> {
        let values: Vec<(usize, f64)>;
        let tolerance;
        match self {
            Arm::Intmcp(agent) => {
                agent.search();
                values = agent.values.clone();
                tolerance = 0.0;
            }
            Arm::Pursuit(agent) => {
                let _ = agent.search();
                values = agent.agent.values.clone();
                tolerance = 0.0;
            }
            Arm::Nested(live) => {
                let _ = live.search();
                values = live.values();
                tolerance = 0.0;
            }
            Arm::Rts { rts, model } => {
                let model = model.clone();
                values = match rts.values(&model) {
                    Ok(v) => v.into_iter().enumerate().collect(),
                    Err(e) => return Err(self.status(e)),
                };
                tolerance = 0.0;
            }
            Arm::Mcts(planner) => {
                return match planner.decide() {
                    Ok((policy, _, _, _)) => Ok(policy),
                    Err(e) => Err(self.status(e)),
                };
            }
            Arm::Exact { bank, model, horizon } => {
                let (model, horizon) = (model.clone(), *horizon);
                values = match bank.q_values(&model, horizon) {
                    Ok(q) => q.iter().copied().enumerate().collect(),
                    Err(e) => return Err(self.status(e)),
                };
                tolerance = TIE_TOLERANCE;
            }
        }
        if values.is_empty() || values.iter().any(|v| !v.1.is_finite()) {
            return Err(Failure::Raised("ValueError: A policy requires finite action values".into()));
        }
        Ok(greedy_policy(&values, tolerance))
    }

    /// `update(action, observation)`
    fn update(&mut self, action: usize, observation: u32) -> Result<(), Failure> {
        let result = match self {
            Arm::Intmcp(agent) => {
                agent.update_root(action, observation);
                Ok(())
            }
            Arm::Pursuit(agent) => {
                agent.update_root(action, observation);
                Ok(())
            }
            Arm::Nested(live) => {
                live.update(action, observation);
                if live.lost() {
                    return Err(self.status(Error::Unsupported(crate::nested_run::LOST.into())));
                }
                Ok(())
            }
            Arm::Rts { rts, model } => rts.update(model, action, observation, Some(false)).map(|p| *model = belief::model(&model.frame, Some(p.belief))),
            Arm::Mcts(planner) => planner.update(action, observation),
            Arm::Exact { bank, model, .. } => {
                belief::update(&mut **bank, model, action, observation, Some(false)).map(|p| *model = belief::model(&model.frame, Some(p.belief)))
            }
        };
        result.map_err(|e| self.status(e))
    }
}

/// `_sample(policy, rng)`: the actions sorted by their text.
fn draw(physics: &dyn Physics, agent: usize, policy: &[(usize, f64)], rng: &mut PyRandom) -> usize {
    let mut actions = policy.to_vec();
    actions.sort_by(|a, b| physics.action_name(agent, a.0).cmp(physics.action_name(agent, b.0)));
    let weights: Vec<f64> = actions.iter().map(|a| a.1).collect();
    actions[rng.choices(&weights, 1)[0]].0
}

fn sample_law(law: &[(u32, f64)], rng: &mut PyRandom) -> u32 {
    if law.len() == 1 {
        return law[0].0;
    }
    let w: Vec<f64> = law.iter().map(|x| x.1).collect();
    law[rng.choices(&w, 1)[0]].0
}

/// The next state and i's reward (`sample_transition`, `get_reward`).
fn transition(physics: &dyn Physics, state: u32, joint: [usize; 2], rng: &mut PyRandom) -> (u32, f64) {
    let law = physics.transition(state, joint);
    let k = if law.len() == 1 {
        0
    } else {
        let w: Vec<f64> = law.iter().map(|t| t.p).collect();
        rng.choices(&w, 1)[0]
    };
    (law[k].to, law[k].r[0])
}

fn rss_mb() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status.lines().find_map(|l| l.strip_prefix("VmRSS:")).and_then(|v| v.split_whitespace().next()?.parse::<f64>().ok()).map_or(0.0, |kb| kb / 1024.0)
}

struct Rows {
    rows: Vec<J>,
    progress: Option<PathBuf>,
}

impl Rows {
    fn push(&mut self, row: Map<String, J>) {
        let row = J::Object(row);
        if let Some(path) = &self.progress {
            let mut file = std::fs::OpenOptions::new().append(true).open(path).expect("the progress file");
            writeln!(file, "{}", dumps(&row)).expect("a progress line");
            file.flush().unwrap();
        }
        self.rows.push(row);
    }

    fn unplayed(&mut self, first: usize, steps: usize, status: &str) {
        for step in first..=steps {
            let mut row = Map::new();
            row.insert("step".into(), J::from(step));
            row.insert("status".into(), J::from(status));
            row.insert("reward_i".into(), nan());
            row.insert("cum_reward_i".into(), nan());
            self.push(row);
        }
    }
}

/// `episode_domain(domain, episode)`
fn episode_domain(domain: &str, episode: i64) -> String {
    if domain == "pe" {
        let pairs: Vec<(i64, i64)> = PE_RUNNER_STARTS.iter().flat_map(|&r| PE_CHASER_STARTS.iter().map(move |&c| (r, c))).collect();
        let (r, c) = pairs[PyRandom::from_text(&format!("episode/{episode}/start")).choice(pairs.len())];
        return format!("pe-r{r}-c{c}");
    }
    domain.to_string()
}

/// `run_episode(...)`: the rows.
pub(crate) fn run_episode(domain: &str, level: usize, horizon: usize, steps: usize, flags: &[String], episode: i64, progress: Option<PathBuf>) -> Result<Vec<J>, String> {
    let name = episode_domain(domain, episode);
    let physics = make_physics(&name)?;
    let p = &*physics;
    let mut world = PyRandom::from_text(&format!("episode/{episode}/world"));
    let mut sensor = [PyRandom::from_text(&format!("episode/{episode}/sensor/i")), PyRandom::from_text(&format!("episode/{episode}/sensor/j"))];
    let mut ties = [PyRandom::from_text(&format!("episode/{episode}/ties/i")), PyRandom::from_text(&format!("episode/{episode}/ties/j"))];
    // `_exact_opponent_policy`: j's exact model, as i's exact reference holds it, advanced on j's own history.
    let mut opponent_bank = Exact::new(physics.clone(), horizon, GAMMA, 100_000, 200_000);
    let start_model = crate::exact::build(&physics, level);
    let mut opponent = start_model.belief.as_ref().unwrap().mass.iter().map(|a| a.1.clone()).find(|m| m.frame.level == level - 1).unwrap();
    // j's model is advanced only when its next law is needed, as `_exact_opponent_policy` builds it.
    let mut pending: Vec<(usize, u32)> = Vec::new();
    let mut arm = Arm::new(&physics, level, horizon, flags, episode)?;
    if let Some(path) = &progress {
        std::fs::write(path, "").map_err(|e| e.to_string())?;
    }
    let mut out = Rows { rows: Vec::new(), progress };
    let initial = p.initial();
    let weights: Vec<f64> = initial.iter().map(|x| x.1).collect();
    let mut state = initial[world.choices(&weights, 1)[0]].0;
    let mut total = 0.0;
    let mut start = Map::new();
    start.insert("step".into(), J::from(0));
    start.insert("status".into(), J::from("Active"));
    start.insert("domain".into(), J::from(name.clone()));
    start.insert("cum_reward_i".into(), J::from(0.0));
    start.insert("reward_i".into(), J::from(0.0));
    start.insert("rss_mb".into(), J::from(rss_mb()));
    let raised = |f: Failure| match f {
        Failure::Raised(t) => t,
        Failure::Ended(s) => format!("unexpected end {s}"),
    };
    if name.starts_with("pe-") || name.starts_with("pex-") {
        let joint = [0, 0];
        state = transition(p, state, joint, &mut world).0;
        let seen = [sample_law(&p.observe(state, joint, 0), &mut sensor[0]), sample_law(&p.observe(state, joint, 1), &mut sensor[1])];
        start.insert("briefing".into(), J::Bool(true));
        let started = cpu_seconds();
        arm.update(joint[0], seen[0]).map_err(raised)?;
        start.insert("update_cpu_i".into(), J::from(cpu_seconds() - started));
        if let Some(s) = arm.searches() {
            start.insert("searches_i".into(), s);
        }
        pending.push((joint[1], seen[1]));
    }
    out.push(start);
    let mut terminal = p.terminal(state);
    for step in 1..=steps {
        if terminal {
            let mut row = Map::new();
            row.insert("step".into(), J::from(step));
            row.insert("status".into(), J::from("Terminal"));
            row.insert("cum_reward_i".into(), J::from(total));
            row.insert("reward_i".into(), J::from(0.0));
            out.push(row);
            continue;
        }
        let started = cpu_seconds();
        let policy = match arm.decide() {
            Ok(policy) => policy,
            Err(Failure::Ended(status)) => {
                out.unplayed(step, steps, status);
                break;
            }
            Err(Failure::Raised(text)) => return Err(text),
        };
        let decision_cpu = cpu_seconds() - started;
        let i_action = draw(p, 0, &policy, &mut ties[0]);
        for (a, o) in pending.drain(..) {
            opponent = belief::advance(&mut opponent_bank, &opponent, a, o, Some(false)).map_err(|e| e.to_string())?;
        }
        let j_policy = belief::action_distribution(&mut opponent_bank, &opponent).map_err(|e| e.to_string())?;
        let j_action = draw(p, 1, &j_policy, &mut ties[1]);
        let joint = [i_action, j_action];
        let (following, reward) = transition(p, state, joint, &mut world);
        total += reward;
        terminal = p.terminal(following);
        let mut row = Map::new();
        row.insert("step".into(), J::from(step));
        row.insert("status".into(), J::from(if terminal { "Terminal" } else { "Active" }));
        row.insert("action_i".into(), J::from(p.action_name(0, i_action)));
        row.insert("action_j".into(), J::from(p.action_name(1, j_action)));
        row.insert("reward_i".into(), J::from(reward));
        row.insert("cum_reward_i".into(), J::from(total));
        row.insert("decision_cpu_i".into(), J::from(decision_cpu));
        row.insert("policy_i".into(), crate::run::action_map(p, &policy));
        if planted(47) && matches!(arm, Arm::Nested(_)) {
            row.insert("forced_share".into(), J::from(0.0));
        }
        let mut ended = None;
        if !terminal {
            let seen = [sample_law(&p.observe(following, joint, 0), &mut sensor[0]), sample_law(&p.observe(following, joint, 1), &mut sensor[1])];
            row.insert("observation_i".into(), J::from(p.obs_value(seen[0]).py_str()));
            pending.push((joint[1], seen[1]));
            if step < steps {
                let started = cpu_seconds();
                match arm.update(joint[0], seen[0]) {
                    Ok(()) => {
                        row.insert("update_cpu_i".into(), J::from(cpu_seconds() - started));
                    }
                    Err(Failure::Ended(status)) => {
                        row.insert(status.to_lowercase(), J::from("update"));
                        ended = Some(status);
                    }
                    Err(Failure::Raised(text)) => return Err(text),
                }
            }
        }
        if let Some(s) = arm.searches() {
            row.insert("searches_i".into(), s);
        }
        row.insert("rss_mb".into(), J::from(rss_mb()));
        out.push(row);
        state = following;
        if let Some(status) = ended {
            out.unplayed(step + 1, steps, status);
            break;
        }
    }
    Ok(out.rows)
}

/// `ipomcp episode --domain D --level L --horizon H --steps T --episode E --arm "FLAGS" --out FILE`
pub fn main(argv: &[String]) -> Result<(), String> {
    let get = |name: &str| -> Result<String, String> {
        let k = argv.iter().position(|a| a == &format!("--{name}")).ok_or(format!("--{name} is required"))?;
        argv.get(k + 1).cloned().ok_or(format!("--{name} needs a value"))
    };
    let domain = get("domain")?;
    let level: usize = get("level")?.parse().map_err(|_| "--level")?;
    let horizon: usize = get("horizon")?.parse().map_err(|_| "--horizon")?;
    let steps: usize = get("steps")?.parse().map_err(|_| "--steps")?;
    let episode: i64 = get("episode")?.parse().map_err(|_| "--episode")?;
    let arm = get("arm")?;
    let out = PathBuf::from(get("out")?);
    if out.exists() {
        return Ok(());
    }
    let flags: Vec<String> = arm.split_whitespace().map(str::to_string).collect();
    let started = cpu_seconds();
    let progress = out.with_file_name(format!("{}.progress.jsonl", out.file_name().unwrap().to_string_lossy()));
    let rows = run_episode(&domain, level, horizon, steps, &flags, episode, Some(progress))?;
    let mut record = Map::new();
    record.insert("domain".into(), J::from(domain));
    record.insert("level".into(), J::from(level));
    record.insert("horizon".into(), J::from(horizon));
    record.insert("steps".into(), J::from(steps));
    record.insert("episode".into(), J::from(episode));
    record.insert("arm".into(), J::from(arm));
    record.insert("rows".into(), J::Array(rows));
    record.insert("total_cpu_seconds".into(), J::from(cpu_seconds() - started));
    if planted(48) && flags.iter().any(|flag| flag.contains("nested")) {
        record.insert("intmcp_variant".into(), J::from("nested"));
    }
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = out.with_file_name(format!(".{}.{}.tmp", out.file_name().unwrap().to_string_lossy(), std::process::id()));
    std::fs::write(&tmp, dumps(&J::Object(record))).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, Path::new(&out)).map_err(|e| e.to_string())
}
