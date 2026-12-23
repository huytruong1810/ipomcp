//! `ipomcp search FILE ... --method NAME[,NAME ...] --known LIST [--limit PRODUCTS] [--memory KIB] [--out FILE] [--trace] [--again]
//! [--from-start] [--clock]`: one JSON line for each problem file and method, with values and counts. `ipomcp search --make ...` writes problem files (`made.rs`).
//!
//! - `rows`: products of nested beliefs (openings and updates). `lookups`: products of a mass at one physical state with one entry of a table.
//!   `table_making`: products behind the tables over physical states. `--limit` holds for all three together; a run that reaches it, or the limit of
//!   memory, still gives its row, with `proven` false.
//! - `bookkeeping`: numbers read to bring intervals up to date, to drop actions, to choose where to go on and to see the end, which neither a product
//!   nor a look-up counts. `scaled` and `equal`: what it takes to finish a new belief beside its products, two for each mass, which is added up with the
//!   others and divided by their sum, and one, which is compared with that of an equal belief or kept. None of the three has a limit.
//! - `models_met`; `models_by_tables`: their best actions are known from the tables at their own belief; `models_searched`: solved, with at least one
//!   step of a search inside.
//! - `level_one` and `level_one_making`, for methods that end with `-last0` to `-last3`: what `level_one.rs` has counted. Its making is part of
//!   `table_making`, its reading of the other numbers of level 1; `models_by_module` are the models that it has solved.
//! - `--again`: after a proven decision everything is forgotten but what follows from the physics alone, that is its laws, their layouts for lists of
//!   states (`lists.rs`) and the tables over physical states, and it is made once more, as a later decision would be. It has to come out the same,
//!   with no product for tables, and the layouts can only save it work at the lowest level. Its row stands under `again`. It has no limits of its own:
//!   as it begins with all that the first one has made, the limit of memory could stop it all the same.
//! - `--from-start`: the row counts everything that agent i has worked out since the start of the game: its own updates by the method itself, with the
//!   models of the other agent behind them, and the decision on top of them, the tables made once. The exact replay before is for the check of the
//!   belief alone and is not counted, as always.
//! - `--clock`: `cpu_seconds`, the processor time from the first step of the decision to the action that it takes, the making of the tables over
//!   physical states included; the later decision has a clock of its own. Without the flag no clock is read.

use std::io::Write;
use std::path::Path;
use std::rc::Rc;

use rustc_hash::FxHashSet;
use serde_json::{json, Map, Value as J};

use super::super::{made, plausible_sets, variants};
use super::{leader, work_json, Engine, Forget, Rules};
use crate::belief::{self, Error, Model};
use crate::exact::{build, TIE_TOLERANCE};
use crate::num::max;
use crate::run::{cpu_seconds, Args, Problem};

pub fn main(argv: &[String]) -> Result<(), String> {
    let args = Args::parse(argv);
    if args.has("make") {
        return made::main(&args);
    }
    let known = made::Known::read(&args)?;
    let how = How {
        limit: args.int("limit", i64::MAX) as u64,
        memory: args.int("memory", i64::MAX) as u64,
        trace: args.has("trace"),
        again: args.has("again"),
        from_start: args.has("from-start"),
        clock: args.has("clock"),
    };
    if how.from_start && how.again {
        return Err("--from-start and --again exclude each other: a later decision has no start".into());
    }
    let mut methods = Vec::new();
    for name in args.str_or("method", "bb").split(',') {
        methods.push((name, Rules::named(name).ok_or_else(|| format!("unknown method {name:?}"))?));
    }
    let mut out: Box<dyn Write> = match args.get("out") {
        None => Box::new(std::io::stdout()),
        Some(path) => Box::new(std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("{path}: {e}"))?),
    };
    for file in &args.words {
        for &(method, rules) in &methods {
            belief::reset();
            let problem = variants::load(Path::new(file))?;
            let row = decision(&problem, method, rules, how, &known).map_err(|e| format!("{file} {method}: {e}"))?;
            writeln!(out, "{}", J::Object(row)).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// How a decision is run.
#[derive(Clone, Copy)]
pub(super) struct How {
    pub limit: u64,
    pub memory: u64,
    pub trace: bool,
    pub again: bool,
    pub from_start: bool,
    pub clock: bool,
}

/// i's decision in one problem by one method: the check of the belief, the replay of i's history, the check again, then the decision, for which
/// nothing of the replay is left.
pub(super) fn decision(problem: &Problem, method: &str, rules: Rules, how: How, known: &made::Known) -> Result<Map<String, J>, String> {
    let physics = problem.physics.clone();
    let mut row = Map::new();
    for key in ["domain", "level", "horizon", "seed", "steps", "digest"] {
        row.insert(key.into(), problem.json.get(key).cloned().unwrap_or(J::Null));
    }
    row.insert("method".into(), J::from(method));
    row.insert("cold".into(), J::Bool(true));
    row.insert("beliefs_refused".into(), known.size());
    for (key, limit) in [("limit", how.limit), ("memory", how.memory)] {
        if limit < i64::MAX as u64 {
            row.insert(key.into(), J::from(limit));
        }
    }
    let stated = problem.json.get("digest").and_then(J::as_str).ok_or("a problem without a digest")?;
    known.refuse(stated)?;
    let mut engine = Engine::new(physics.clone(), problem.level, problem.horizon, rules, how.limit);
    engine.memory = how.memory;
    let model = match engine.replay(&build(&physics, problem.level), &problem.history) {
        Ok(model) => model,
        Err(Error::Budget(what)) => {
            row.insert("replay".into(), replay(&mut engine));
            row.insert("end".into(), J::from("unfinished in the replay"));
            row.insert("proven".into(), J::Bool(false));
            row.insert("stopped_by".into(), J::from(what));
            return Ok(row);
        }
        Err(e) => return Err(e.to_string()),
    };
    let belief = model.belief.clone().unwrap();
    let digest = belief::digest_of(&belief).to_string();
    known.refuse(&digest)?;
    if stated != digest {
        return Err(format!("the replay ends in the belief {digest}, not in the one of the file"));
    }
    row.insert("support".into(), J::from(belief.mass.len()));
    row.insert("models".into(), J::from(belief.mass.iter().map(|x| x.1.cid).collect::<FxHashSet<u32>>().len()));
    row.insert("replay".into(), replay(&mut engine));
    if how.from_start {
        row.insert("from_start".into(), J::Bool(true));
    }
    let first = outcome(&mut engine, problem, &model, how)?;
    if how.again && first["proven"] == true {
        engine.restart(Forget::Beliefs);
        (engine.limit, engine.memory) = (u64::MAX, u64::MAX);
        let again = outcome(&mut engine, problem, &model, how)?;
        let ((right, most), (same, counts)) = (apart(&first), apart(&again));
        if same != right || again["table_making"] != 0 || counts.iter().zip(&most).any(|(x, most)| x > most) {
            return Err("the same decision came out in another way with the tables of the first".into());
        }
        row.insert("again".into(), J::Object(again));
    }
    row.extend(first);
    Ok(row)
}

/// What a later decision has in common with the first one, and apart from it what the layouts for lists of states can save at the lowest level: products,
/// look-ups and numbers read. The making of tables and the clock are in neither.
fn apart(row: &Map<String, J>) -> (J, [u64; 3]) {
    let mut own = row.clone();
    ["table_making", "level_one_making", "cpu_seconds"].iter().for_each(|&key| {
        own.remove(key);
    });
    let counts = ["rows", "lookups", "bookkeeping"].map(|key| own.remove(key).and_then(|x| x.as_u64()).unwrap());
    let lowest = own["levels"].as_array_mut().and_then(|x| x.last_mut()).and_then(J::as_object_mut).unwrap();
    ["rows", "rows_by_kind", "lookups", "bookkeeping"].iter().for_each(|&key| {
        lowest.remove(key).unwrap();
    });
    for line in own.get_mut("trace").and_then(J::as_array_mut).into_iter().flatten() {
        ["rows", "lookups"].iter().for_each(|&key| line[key] = J::Null);
    }
    (J::Object(own), counts)
}

/// The counts of the replay; what it has computed is forgotten.
fn replay(engine: &mut Engine) -> J {
    let tables = engine.table_making();
    let ([rows, looks, bookkeeping, scaled, equal], levels) = work_json(&engine.restart(Forget::Everything), engine.one.is_some());
    json!({"rows": rows, "lookups": looks, "table_making": tables, "bookkeeping": bookkeeping, "scaled": scaled, "equal": equal, "levels": levels})
}

/// One decision and its counts.
fn outcome(engine: &mut Engine, problem: &Problem, model: &Rc<Model>, how: How) -> Result<Map<String, J>, String> {
    let (mut row, mut lines) = (Map::new(), Vec::new());
    let started = how.clock.then(cpu_seconds);
    let (end, q, rounds) = if how.from_start {
        engine.decide_since(&build(&problem.physics, problem.level), &problem.history, how.trace.then_some(&mut lines))
    } else {
        engine.decide(model, how.trace.then_some(&mut lines))
    };
    let taken = (!q.is_empty()).then(|| leader(&q));
    let seconds = started.map(|started| cpu_seconds() - started);
    let name = |a: usize| problem.physics.action_name(0, a).to_string();
    let stopped = match end {
        Ok(()) => None,
        Err(Error::Budget(what)) => Some(what),
        Err(e) => return Err(e.to_string()),
    };
    let mut ending = "unfinished";
    if let Some(leader) = taken {
        let (certain, plausible) = plausible_sets(&q, TIE_TOLERANCE, engine.plans[0].rounding).map_err(|e| e.to_string())?;
        if stopped.is_none() {
            // What the end proves: all best actions, the value and one best action, or one best action only.
            let closed = (0..q.len()).all(|a| q[a].1 - q[leader].0 <= engine.plans[0].epsilon);
            ending = if certain == plausible || plausible.iter().filter(|&&p| p).count() == 1 { "set" } else if closed { "value" } else { "decision" };
        }
        row.insert("leader".into(), J::from(name(leader)));
        row.insert("may_be_best".into(), J::Array((0..q.len()).filter(|&a| plausible[a]).map(|a| J::from(name(a))).collect()));
        row.insert("bounds".into(), J::Object(q.iter().enumerate().map(|(a, b)| (name(a), json!([b.0, b.1]))).collect()));
        if let Some(truth) = &problem.q {
            let value = |a: usize| truth.iter().find(|x| x.0 == name(a)).unwrap().1;
            let best = truth.iter().map(|x| x.1).fold(f64::NEG_INFINITY, max);
            row.insert("loss".into(), J::from(best - value(leader)));
            row.insert("holds".into(), J::Bool(q.iter().enumerate().all(|(a, b)| b.0 - 1e-9 <= value(a) && value(a) <= b.1 + 1e-9)));
            row.insert("to_the_last_bit".into(), J::Bool(q.iter().enumerate().all(|(a, b)| b.0 == value(a) && b.1 == value(a))));
        }
    }
    row.insert("end".into(), J::from(ending));
    row.insert("proven".into(), J::Bool(stopped.is_none()));
    row.insert("stopped_by".into(), stopped.map_or(J::Null, J::from));
    row.insert("rounds".into(), J::from(rounds));
    let ([rows, looks, bookkeeping, scaled, equal], levels) = work_json(&engine.work, engine.one.is_some());
    row.insert("rows".into(), J::from(rows));
    row.insert("vector_rows".into(), J::from(0));
    row.insert("lookups".into(), J::from(looks));
    row.insert("table_making".into(), J::from(engine.table_making()));
    row.insert("bookkeeping".into(), J::from(bookkeeping));
    row.insert("scaled".into(), J::from(scaled));
    row.insert("equal".into(), J::from(equal));
    row.insert("levels".into(), levels);
    if let Some(one) = &engine.one {
        let [making, reading] = one.counts.json(&engine.one_before);
        row.insert("level_one".into(), reading);
        row.insert("level_one_making".into(), making);
    }
    if let Some(seconds) = seconds {
        row.insert("cpu_seconds".into(), J::from(seconds));
    }
    if how.trace {
        row.insert("trace".into(), J::Array(lines));
    }
    Ok(row)
}
