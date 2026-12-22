//! The row of `decide --planner one-search`.
//!
//! - `--budget N`: stop after the first round at which the work reaches N products, and return the leader with its certified regret.
//! - `--trace`: one line for the state before the first round and after every round, so that one run holds the whole curve.
//! - `--top pair|upper|both`, `--inside RULE,...` (levels 1, 2, ...; also `threat`), `--half`, `--own-first`, `--branch`, `--no-share`, `--reuse`,
//!   `--proven`, `--single`, `--joint`, `--open-past`, `--set`: see `Config`.
//! - `--from-start`: the search begins at the start of the game and also does the work of agent i's own updates; `past_work` is the part of
//!   the work that was done before the first round of the decision.
//! - `--known FILE`: the beliefs that must not be run; the command refuses them. Only `--registered` lifts this.
//! - `--clock`: CPU seconds in the row and in the trace. Without it no clock is read.

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::rc::Rc;

use serde_json::{json, Map, Value as J};

use super::tree::NOW;
use super::{bits, Config, Counts, Minds, Order, Tree, LEVELS};
use crate::belief::{self, Model};
use crate::exact::{self, Exact};
use crate::num::max;
use crate::physics::Physics;
use crate::run::{cpu_seconds, loss, row_head, Args, Problem, GAMMA};

fn is_digest(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The digests in a list of known beliefs, whose lines are domain, level, horizon, digest, sources. A list of another form is refused: a
/// guard that reads the wrong field never fires.
pub fn known_digests(text: &str) -> Result<HashSet<String>, String> {
    let mut out = HashSet::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 5 || fields[1].parse::<u32>().is_err() || fields[2].parse::<u32>().is_err() || !is_digest(fields[3]) {
            return Err(format!("the list of known beliefs has a line of another form: {}", line.chars().take(80).collect::<String>()));
        }
        out.insert(fields[3].to_string());
    }
    if out.is_empty() {
        return Err("the list of known beliefs is empty".into());
    }
    Ok(out)
}

/// Refuses a belief of the list.
pub fn refuse_known(digest: &str, known: &HashSet<String>) -> Result<(), String> {
    if !is_digest(digest) {
        return Err(format!("no digest: {digest:?}"));
    }
    if known.contains(digest) {
        return Err(format!("a known belief must not be run: {digest}"));
    }
    Ok(())
}

/// Agent i's exact nested belief after `history`.
pub fn replayed(physics: &Rc<dyn Physics>, level: usize, horizon: usize, history: &[(usize, u32)]) -> Result<Rc<Model>, String> {
    let mut exact = Exact::new(physics.clone(), horizon, GAMMA, exact::REFERENCE_BRANCHES, usize::MAX);
    let mut model = exact::build(physics, level);
    for &(a, o) in history {
        model = belief::advance(&mut exact, &model, a, o, Some(false)).map_err(|e| e.to_string())?;
    }
    Ok(model)
}

fn order(text: &str) -> Result<Order, String> {
    match text {
        "pair" => Ok(Order::Pair),
        "upper" => Ok(Order::Upper),
        "both" => Ok(Order::Both),
        "threat" => Ok(Order::Threat),
        _ => Err(format!("an order is pair, upper, both or threat, not {text:?}")),
    }
}

fn config(args: &Args) -> Result<Config, String> {
    let mut c = Config::default();
    if let Some(text) = args.get("top") {
        c.top = order(text)?;
    }
    if let Some(text) = args.get("inside") {
        for (k, rule) in text.split(',').enumerate() {
            *c.inside.get_mut(k + 1).ok_or("--inside names too many levels")? = order(rule)?;
        }
    }
    (c.half, c.own_first, c.branch, c.set) = (args.has("half"), args.has("own-first"), args.has("branch"), args.has("set"));
    (c.share, c.reuse, c.proven, c.single) = (!args.has("no-share"), args.has("reuse"), args.has("proven"), args.has("single"));
    (c.joint, c.open_past) = (args.has("joint"), args.has("open-past"));
    Ok(c)
}

fn name(order: Order) -> &'static str {
    match order {
        Order::Pair => "pair",
        Order::Upper => "upper",
        Order::Both => "both",
        Order::Threat => "threat",
    }
}

/// The counts of each kind by level, from level 1 to the decision's own.
fn counts(c: &Counts, level: usize) -> Map<String, J> {
    let kinds: [(&str, &[u64; LEVELS]); 13] = [
        ("rows", &c.rows),
        ("updates", &c.updates),
        ("vectors", &c.vectors),
        ("glances", &c.glances),
        ("looks", &c.looks),
        ("opened", &c.opened),
        ("histories", &c.nodes),
        ("rounds", &c.rounds),
        ("models_met", &c.met),
        ("models_by_tables", &c.by_tables),
        ("models_worked_on", &c.worked),
        ("models_settled", &c.settled),
        ("models_settled_by_others", &c.by_others),
    ];
    let mut out = Map::new();
    out.insert("work".into(), J::from(c.work()));
    for (kind, by_level) in kinds {
        out.insert(kind.into(), J::from(by_level[1..=level].to_vec()));
    }
    out
}

impl Minds {
    /// The models of the other agent that are not settled at the end: their number, and by step of agent i's lower policy the probability
    /// that the other agent then has one of them. "free" are those that may still take every action.
    fn left_open(&self, t: &Tree) -> J {
        let all = (1 << self.side[1 - t.agent].n) - 1;
        let models = self.items.iter().filter(|x| x.level + 1 == t.level && x.agent != t.agent && !x.done);
        let (open, free) = models.fold((0, 0), |(open, free), x| (open + 1, free + (x.possible == all) as u64));
        let mut by_step = vec![[0.0; 2]; self.horizon];
        let mut histories = vec![(0, 0)];
        let (leader, whole) = (self.standing(t).0, self.reach(t).1);
        while let Some((n, step)) = histories.pop() {
            let node = &t.nodes[n as usize];
            let a = if n == 0 { leader } else { node.act_lo };
            for entry in &node.entries {
                let item = &self.items[entry.item as usize];
                if !item.done {
                    // Of mass that waits in the past at most what the agent's observations since can leave of it.
                    let mass = if entry.since == NOW { entry.mass.iter().map(|x| x.1).sum() } else { bits(item.possible).map(|k| entry.up[k]).fold(0.0, max) };
                    let mass: f64 = mass / whole;
                    // What is open at one step stays open at all later ones.
                    for later in &mut by_step[step..] {
                        later[0] += mass;
                        later[1] += if item.possible == all { mass } else { 0.0 };
                    }
                }
            }
            histories.extend(node.acts[a].kids.iter().map(|&(_, kid)| (kid, step + 1)));
        }
        let column = |k: usize| by_step.iter().map(|x| x[k]).collect::<Vec<f64>>();
        json!({"models": open, "free_models": free, "probability_by_step": column(0), "free_probability_by_step": column(1)})
    }
}

/// `ipomcp one-search PROBLEM.json ... [--out FILE.jsonl]` with the flags of `decide`: one row for each file, whose domain may also be a
/// variant of `variants.rs`. A problem that fails gives a row with its error, and the next one runs. With `--settings "FLAGS;FLAGS;..."`
/// each problem is decided once for each group of flags, every time from nothing, and the row names the group.
pub fn main(argv: &[String]) -> Result<(), String> {
    let run = || -> Result<(), String> {
        let args = Args::parse(argv);
        let mut out: Box<dyn Write> = match args.get("out") {
            Some(path) => Box::new(OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("{path}: {e}"))?),
            None => Box::new(std::io::stdout()),
        };
        let settings: Vec<Option<&str>> = args.get("settings").map_or(vec![None], |text| text.split(';').map(Some).collect());
        for path in &args.words {
            belief::reset();
            let stem = Path::new(path).file_stem().map(|x| x.to_string_lossy().into_owned());
            let start = super::super::variants::load(Path::new(path)).and_then(|problem| Ok((start(&problem, &args)?, problem)));
            for &setting in &settings {
                let words = setting.map(|text| argv.iter().cloned().chain(text.split_whitespace().map(String::from)).collect::<Vec<_>>());
                let args = words.map_or_else(|| Args::parse(argv), |words| Args::parse(&words));
                let row = start.as_ref().map_err(String::clone).and_then(|(model, problem)| search(problem, model, &args));
                let mut row = row.unwrap_or_else(|error| Map::from_iter([("error".to_string(), J::from(error))]));
                row.insert("problem".into(), J::from(stem.clone()));
                row.insert("setting".into(), J::from(setting));
                writeln!(out, "{}", J::Object(row)).and_then(|_| out.flush()).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    };
    // Exact replays recurse as deep as the horizon times the level.
    std::thread::scope(|scope| std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, run).expect("a thread").join())
        .map_err(|_| "a decision panicked".to_string())?
}

pub fn decide(problem: &Problem, args: &Args) -> Result<Map<String, J>, String> {
    let clock = args.has("clock");
    let started = if clock { cpu_seconds() } else { 0.0 };
    let model = start(problem, args)?;
    let replayed = if clock { cpu_seconds() - started } else { 0.0 };
    let mut row = search(problem, &model, args)?;
    if clock {
        row.insert("history_cpu_seconds".into(), J::from(replayed));
    }
    Ok(row)
}

/// Agent i's exact belief at the decision, if it may be run.
fn start(problem: &Problem, args: &Args) -> Result<Rc<Model>, String> {
    let model = replayed(&problem.physics, problem.level, problem.horizon, &problem.history)?;
    let digest = belief::digest_of(model.belief.as_ref().ok_or("a level-0 agent decides nothing")?);
    if problem.json["digest"].as_str() != Some(&*digest) {
        return Err(format!("the history leads to the belief {digest}, not to the problem's"));
    }
    if !args.has("registered") {
        let path = args.get("known").ok_or("--known FILE is required: the list of beliefs that must not be run")?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        refuse_known(&digest, &known_digests(&text)?)?;
    }
    Ok(model)
}

fn search(problem: &Problem, model: &Model, args: &Args) -> Result<Map<String, J>, String> {
    let config = config(args)?;
    let budget = match args.get("budget") {
        Some(text) => text.parse::<u64>().map_err(|_| format!("bad --budget {text}"))?,
        None => u64::MAX,
    };
    let clock = args.has("clock");
    let physics = problem.physics.clone();
    let mut row = row_head(problem, "one-search", if budget == u64::MAX { -1 } else { budget as i64 }, 0, 0, 0);
    let inside: Vec<&str> = config.inside[1..problem.level.max(2)].iter().map(|&o| name(o)).collect();
    row.insert(
        "options".into(),
        json!({"top": name(config.top), "inside": inside, "half": config.half, "own_first": config.own_first, "branch": config.branch, "share": config.share, "reuse": config.reuse, "proven": config.proven, "single": config.single, "joint": config.joint, "open_past": config.open_past, "set": config.set}),
    );
    let searching = if clock { cpu_seconds() } else { 0.0 };
    let mut minds = Minds::new(&physics, problem.horizon, GAMMA, config);
    let tree = if args.has("from-start") { minds.root_since(&exact::build(&physics, problem.level), &problem.history) } else { minds.root_of(model) };
    let mut tree = tree.map_err(|e| e.to_string())?;
    row.insert("from_start".into(), J::Bool(args.has("from-start")));
    row.insert("past_work".into(), J::from(minds.counts.work()));
    let action = |a: usize| physics.action_name(0, a);
    let mut trace = Vec::new();
    let tracing = args.has("trace");
    let finished = minds.run(&mut tree, budget, |minds, tree| {
        if !tracing {
            return;
        }
        let (leader, regret) = minds.standing(tree);
        let mut line = Map::new();
        line.insert("leader".into(), J::from(action(leader)));
        line.insert("regret".into(), J::from(regret));
        line.extend(counts(&minds.counts, problem.level));
        if clock {
            line.insert("cpu_seconds".into(), J::from(cpu_seconds() - searching));
        }
        trace.push(J::Object(line));
    });
    let finished = finished.map_err(|e| e.to_string())?;
    let (leader, regret) = minds.standing(&tree);
    let names = |set: u32| J::from(bits(set).map(action).collect::<Vec<_>>());
    row.insert("proven".into(), J::Bool(finished));
    row.insert("best_actions".into(), names(tree.verdict.certain));
    row.insert("possible_actions".into(), names(tree.verdict.possible));
    row.insert("returned_action".into(), J::from(action(leader)));
    row.insert("regret".into(), J::from(regret));
    row.insert("loss".into(), loss(&*physics, &[(leader, 1.0)], &problem.q));
    row.extend(counts(&minds.counts, problem.level));
    row.insert("table_products".into(), J::from(minds.side.iter().map(|x| x.table_products()).collect::<Vec<u64>>()));
    row.insert("open_at_the_end".into(), minds.left_open(&tree));
    if tracing {
        row.insert("trace".into(), J::Array(trace));
    }
    if clock {
        row.insert("cpu_seconds".into(), J::from(cpu_seconds() - searching));
    }
    Ok(row)
}
