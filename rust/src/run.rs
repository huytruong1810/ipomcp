//! The command line of `python -m ipomdp.experiments.reachable_decisions` (`reference`, `decide`), its rows and its CPU clock.

use std::cell::Cell;
use std::path::Path;
use std::rc::Rc;

use serde_json::{Map, Value as J};

use crate::num::{argmax, py_sum};
use crate::physics::{make_physics, Physics};
use crate::pyval::V;

pub const GAMMA: f64 = 0.95;

/// Process CPU seconds (`time.process_time`); in a batch, the thread's.
pub fn cpu_seconds() -> f64 {
    #[cfg(test)]
    {
        if let Some(work) = TICKS.with(Cell::get) {
            return work as f64;
        }
    }
    let clock = if crate::batch::in_batch() { libc::CLOCK_THREAD_CPUTIME_ID } else { libc::CLOCK_PROCESS_CPUTIME_ID };
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(clock, &mut t) };
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

thread_local!(static ASIDE: Cell<f64> = const { Cell::new(0.0) });

/// Runs what only measures (`nested_run.rs`): `clock` stands still meanwhile.
pub fn aside<T>(measure: impl FnOnce() -> T) -> T {
    let before = clock();
    let out = measure();
    let spent = clock() - before;
    if !crate::nested::planted(43) {
        ASIDE.with(|a| a.set(a.get() + spent));
    }
    out
}

/// `cpu_seconds` without what went into `aside`. The present planners put nothing there.
pub fn clock() -> f64 {
    cpu_seconds() - ASIDE.with(Cell::get)
}

// A clock for tests that counts work, not time: while `TICKS` holds a number, `cpu_seconds` is this number and `tick` adds to it.
#[cfg(test)]
thread_local!(pub static TICKS: Cell<Option<u64>> = const { Cell::new(None) });

/// Work of a known size, for the clock of the tests; nothing outside of tests.
#[inline(always)]
pub fn tick(_work: u64) {
    #[cfg(test)]
    TICKS.with(|t| t.set(t.get().map(|n| n + _work)));
}

/// The flags of one command: `--name value ...` in the order given, and the words before the first flag.
pub struct Args {
    pub words: Vec<String>,
    flags: Vec<(String, Vec<String>)>,
}

impl Args {
    pub fn parse(argv: &[String]) -> Args {
        let mut words = Vec::new();
        let mut flags: Vec<(String, Vec<String>)> = Vec::new();
        for arg in argv {
            if let Some(name) = arg.strip_prefix("--") {
                flags.push((name.to_string(), Vec::new()));
            } else if let Some((_, values)) = flags.last_mut() {
                values.push(arg.clone());
            } else {
                words.push(arg.clone());
            }
        }
        Args { words, flags }
    }
    pub fn has(&self, name: &str) -> bool {
        self.flags.iter().any(|(n, _)| n == name)
    }
    pub fn values(&self, name: &str) -> Option<&[String]> {
        self.flags.iter().rev().find(|(n, _)| n == name).map(|(_, v)| v.as_slice())
    }
    pub fn get(&self, name: &str) -> Option<&str> {
        self.values(name).map(|v| v.last().map(String::as_str).unwrap_or_else(|| panic!("--{name} needs a value")))
    }
    pub fn int(&self, name: &str, default: i64) -> i64 {
        self.get(name).map(|v| v.parse().unwrap_or_else(|_| panic!("--{name} {v}: not an integer"))).unwrap_or(default)
    }
    pub fn float(&self, name: &str, default: f64) -> f64 {
        self.get(name).map(|v| v.parse().unwrap_or_else(|_| panic!("--{name} {v}: not a number"))).unwrap_or(default)
    }
    pub fn str_or<'a>(&'a self, name: &str, default: &'a str) -> &'a str {
        self.get(name).unwrap_or(default)
    }
    /// Every value of every flag of this name, in the order given.
    pub fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.flags.iter().filter(move |flag| flag.0 == name).flat_map(|flag| &flag.1).map(String::as_str)
    }
    /// Every flag given, for a check that nothing unsupported was asked for.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.flags.iter().map(|(n, _)| n.as_str())
    }
}

/// A stored problem (`reference` output).
pub struct Problem {
    pub json: Map<String, J>,
    pub physics: Rc<dyn Physics>,
    pub level: usize,
    pub horizon: usize,
    pub q: Option<Vec<(String, f64)>>,
    /// i's history: (action index, observation id).
    pub history: Vec<(usize, u32)>,
}

impl Problem {
    pub fn load(path: &Path) -> Result<Problem, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let json: Map<String, J> = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        Problem::from_json(json)
    }
    pub fn from_json(json: Map<String, J>) -> Result<Problem, String> {
        tick(1000);
        let physics = make_physics(json["domain"].as_str().unwrap())?;
        let level = json["level"].as_u64().unwrap() as usize;
        let horizon = json["horizon"].as_u64().unwrap() as usize;
        let q = json.get("q").and_then(J::as_object).map(|q| q.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap())).collect());
        let mut history = Vec::new();
        for step in json.get("history").and_then(J::as_array).map(Vec::as_slice).unwrap_or(&[]) {
            let action = step[0].as_str().unwrap();
            let a = physics.action_index(0, action).ok_or_else(|| format!("unknown action {action:?}"))?;
            history.push((a, physics.obs_id(&V::from_json(&step[1]))));
        }
        Ok(Problem { json, physics, level, horizon, q, history })
    }
}

/// `greedy_policy(values, tolerance)`: (action, probability) over the maximizers, in the order given.
pub fn greedy_policy(values: &[(usize, f64)], tolerance: f64) -> Vec<(usize, f64)> {
    assert!(!values.is_empty() && values.iter().all(|(_, q)| q.is_finite()), "A policy requires finite action values");
    let best = values[argmax(values.iter().map(|&(_, q)| q)).unwrap()].1;
    let floor = best - tolerance * crate::num::max(1.0, best.abs());
    let actions: Vec<usize> = values.iter().filter(|&&(_, q)| q >= floor).map(|&(a, _)| a).collect();
    let p = 1.0 / actions.len() as f64;
    actions.into_iter().map(|a| (a, p)).collect()
}

/// `_loss(policy, q)`.
pub fn loss(physics: &dyn Physics, policy: &[(usize, f64)], q: &Option<Vec<(String, f64)>>) -> J {
    let Some(q) = q else { return J::Null };
    let best = q[argmax(q.iter().map(|(_, v)| *v)).unwrap()].1;
    let value = |a: usize| q.iter().find(|(k, _)| k == physics.action_name(0, a)).unwrap().1;
    let terms: Vec<f64> = policy.iter().map(|&(a, p)| p * value(a)).collect();
    J::from(best - py_sum(&terms))
}

pub fn action_map(physics: &dyn Physics, items: &[(usize, f64)]) -> J {
    J::Object(items.iter().map(|&(a, v)| (physics.action_name(0, a).to_string(), J::from(v))).collect())
}

/// The fields every decision row starts with.
pub fn row_head(problem: &Problem, planner: &str, budget: i64, seed: i64, modeled: i64, particles: i64) -> Map<String, J> {
    let p = &problem.json;
    let mut row = Map::new();
    row.insert("domain".into(), p["domain"].clone());
    row.insert("level".into(), p["level"].clone());
    row.insert("horizon".into(), p["horizon"].clone());
    row.insert("problem_seed".into(), p["seed"].clone());
    row.insert("steps".into(), p["steps"].clone());
    row.insert("digest".into(), p["digest"].clone());
    row.insert("planner".into(), J::from(planner));
    row.insert("budget".into(), J::from(budget));
    row.insert("seed".into(), J::from(seed));
    row.insert("modeled".into(), J::from(modeled));
    row.insert("particles".into(), J::from(particles));
    row.insert("scored".into(), J::Bool(problem.q.is_some()));
    row
}

/// `_write`: through a temporary file, so that a row is never half written.
pub fn write_row(path: &Path, row: &Map<String, J>) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string(row).unwrap())?;
    std::fs::rename(tmp, path)
}

/// `--intmcp-uct-c`: the exploration constant, recorded in the row when given.
pub fn uct_c(args: &Args, row: &mut Map<String, J>) -> Result<Option<f64>, String> {
    if !args.has("intmcp-uct-c") {
        return Ok(None);
    }
    let text = args.str_or("intmcp-uct-c", "");
    let c: f64 = text.parse().map_err(|_| format!("bad --intmcp-uct-c {text}"))?;
    row.insert("intmcp_uct_c".into(), J::from(c));
    Ok(Some(c))
}

/// `decide` with `--planner intmcp`.
pub fn decide_intmcp(problem: &Problem, args: &Args) -> Result<Map<String, J>, String> {
    if let Some(words) = crate::nested_run::words(args)? {
        return crate::nested_run::decide(problem, args, words);
    }
    let budget = args.int("budget", 0);
    let seed = args.int("seed", 0);
    let variant = args.str_or("intmcp-variant", "published");
    if variant != "rejection" {
        return Err(format!("unimplemented: --intmcp-variant {variant} (baselines/intmcp.py)"));
    }
    if args.str_or("intmcp-model", "kernels") != "kernels" {
        return crate::intmcp_pe::decide(problem, args);
    }
    let mut row = row_head(problem, "intmcp", budget, seed, args.int("modeled", 0), args.int("particles", 0));
    row.insert("intmcp_variant".into(), J::from(variant));
    if args.has("cold") {
        return Err("ValueError: I-NTMCP stores no solutions that a cold decision could drop".into());
    }
    let (end_token, end_diag) = (args.has("intmcp-end-token"), args.has("intmcp-end-diag"));
    if end_token {
        let domain = problem.json["domain"].as_str().unwrap();
        if domain.starts_with("rc-") || domain.starts_with("pe-") {
            return Err("The end token is registered for UAV, Wumpus and tiger only".into());
        }
        row.insert("intmcp_end_token".into(), J::Bool(true));
    }
    let started = cpu_seconds();
    let opts = crate::intmcp::Options { end_token, end_diag };
    let physics = problem.physics.clone();
    let mut agent = crate::intmcp::Agent::new(physics.clone(), problem.level, budget as usize, problem.horizon, GAMMA, seed, opts);
    if let Some(c) = uct_c(args, &mut row)? {
        agent.set_uct_c(c);
    }
    start_refill(&mut row, &mut agent, args, seed)?;
    agent.search();
    for &(a, o) in &problem.history {
        agent.update_root(a, o);
        agent.search();
    }
    end_refill(&mut row, &agent);
    let total = cpu_seconds() - started;
    let policy = greedy_policy(&agent.values, 0.0);
    if end_diag {
        let mut diag = Map::new();
        diag.insert("root_particles".into(), J::from(agent.root_particle_counts.clone()));
        diag.insert("flagged_shares".into(), J::from(agent.root_flagged_shares.clone()));
        diag.insert("forced_shares".into(), J::from(agent.forced_shares.clone()));
        row.insert("intmcp_end_diag".into(), J::Object(diag));
    }
    let returned = agent.returned.map(|a| physics.action_name(0, a).to_string());
    finish_intmcp(&mut row, problem, &policy, &agent.values, returned, agent.search_cpu_seconds, total, &agent.forced_shares);
    Ok(row)
}

/// `--intmcp-refill MODE`: `control_refill` on the agent's trees, and the row's `intmcp_refill` (filled in by `end_refill`).
pub fn start_refill(row: &mut Map<String, J>, agent: &mut crate::intmcp::Agent, args: &Args, seed: i64) -> Result<(), String> {
    let Some(mode) = args.get("intmcp-refill") else { return Ok(()) };
    agent.control_refill(mode, seed)?;
    row.insert("intmcp_refill".into(), J::Null);
    Ok(())
}

pub fn end_refill(row: &mut Map<String, J>, agent: &crate::intmcp::Agent) {
    let Some(refill) = &agent.refill else { return };
    let levels = refill
        .counts
        .iter()
        .map(|c| {
            let mut m = Map::new();
            for (k, v) in [
                ("level", c.level as u64),
                ("refills", c.refills),
                ("missing", c.missing),
                ("disagree", c.disagree),
                ("ended", c.ended),
                ("bad_first", c.bad_first),
                ("proposals", c.proposals),
                ("kept", c.kept),
                ("inherited", c.inherited),
            ] {
                m.insert(k.into(), J::from(v));
            }
            J::Object(m)
        })
        .collect();
    let mut value = Map::new();
    value.insert("mode".into(), J::from(if refill.matching { "matching" } else { "forced" }));
    value.insert("levels".into(), J::Array(levels));
    row.insert("intmcp_refill".into(), J::Object(value));
}

/// The end of an I-NTMCP row; `returned` is `str()` of what the last search returned ("None" when it searched nothing).
#[allow(clippy::too_many_arguments)]
pub fn finish_intmcp(row: &mut Map<String, J>, problem: &Problem, policy: &[(usize, f64)], values: &[(usize, f64)], returned: Option<String>, search: f64, total: f64, forced: &[f64]) {
    let physics = &*problem.physics;
    if problem.json.contains_key("q_shared") {
        unimplemented!("q_shared rows (reachable_decisions.py:500)");
    }
    row.insert("loss".into(), loss(physics, policy, &problem.q));
    row.insert("policy".into(), action_map(physics, policy));
    row.insert("values".into(), action_map(physics, values));
    row.insert("returned_action".into(), J::from(returned.unwrap_or_else(|| "None".into())));
    row.insert("cpu_seconds".into(), J::from(search));
    row.insert("history_cpu_seconds".into(), J::from(total - search));
    let max = forced.iter().copied().fold(None, |m: Option<f64>, x| Some(match m { Some(m) => crate::num::max(m, x), None => x }));
    row.insert("forced_share".into(), J::from(max.unwrap_or(0.0)));
}

/// `ipomcp decide ...` and `ipomcp reference ...`: one row, written to `--out` unless that file exists.
pub fn main_command(command: &str, argv: &[String]) -> Result<(), String> {
    let args = Args::parse(argv);
    let out = args.get("out").ok_or("--out is required")?.to_string();
    let out = Path::new(&out);
    if out.exists() {
        return Ok(());
    }
    match row_of(command, &args)? {
        Some(row) => write_row(out, &row).map_err(|e| e.to_string()),
        None => Ok(()),
    }
}

/// The row of one command; `None` for a problem that has ended.
pub fn row_of(command: &str, args: &Args) -> Result<Option<Map<String, J>>, String> {
    crate::belief::reset();
    Ok(Some(match command {
        "decide" => {
            let path = args.get("problem").ok_or("--problem is required")?;
            let problem: Map<String, J> =
                serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| e.to_string())?;
            if problem.get("ended").is_some_and(|e| !e.is_null() && e != &J::Bool(false) && e != "") {
                return Ok(None);
            }
            whole_decision(problem, args)?
        }
        "reference" => crate::exact::reference_command(args)?,
        "made" => crate::made::made(args)?,
        "range" => crate::nested_run::range(args)?,
        _ => return Err(format!("unknown command {command}")),
    }))
}

/// The row of one decision, with the CPU time of the whole, the reading of the problem included.
pub fn whole_decision(problem: Map<String, J>, args: &Args) -> Result<Map<String, J>, String> {
    let started = clock();
    let mut row = decide(Problem::from_json(problem)?, args)?;
    row.insert("total_cpu_seconds".into(), J::from(clock() - started));
    Ok(row)
}

pub fn decide(problem: Problem, args: &Args) -> Result<Map<String, J>, String> {
    match args.get("planner").ok_or("--planner is required")? {
        "intmcp" => decide_intmcp(&problem, args),
        other => crate::decide::decide(problem, other, args),
    }
}
