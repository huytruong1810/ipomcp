//! `ipomcp search FILE ... --method NAME[,NAME ...] --known LIST [--limit PRODUCTS] [--out FILE] [--trace] [--warm]`: one JSON line for each
//! problem file and method, with values and counts, never a time. `ipomcp search --make ...` writes problem files (`made.rs`).

use std::io::Write;
use std::path::Path;

use rustc_hash::FxHashSet;
use serde_json::{json, Map, Value as J};

use super::super::{made, plausible_sets, variants};
use super::{leader, work_json, Engine, Rules};
use crate::belief::{self, Error};
use crate::exact::{build, TIE_TOLERANCE};
use crate::num::max;
use crate::run::{Args, Problem};

pub fn main(argv: &[String]) -> Result<(), String> {
    let args = Args::parse(argv);
    if args.has("make") {
        return made::main(&args);
    }
    let known = made::Known::read(&args)?;
    let limit = args.int("limit", i64::MAX) as u64;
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
            let row = decision(&problem, method, rules, limit, !args.has("warm"), args.has("trace"), &known).map_err(|e| format!("{file} {method}: {e}"))?;
            writeln!(out, "{}", J::Object(row)).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// i's decision in one problem by one method: the check of the belief, the replay of i's history, the check again, then the decision, cold unless
/// asked otherwise.
pub(super) fn decision(problem: &Problem, method: &str, rules: Rules, limit: u64, cold: bool, trace: bool, known: &made::Known) -> Result<Map<String, J>, String> {
    let physics = problem.physics.clone();
    let mut row = Map::new();
    for key in ["domain", "level", "horizon", "seed", "steps", "digest"] {
        row.insert(key.into(), problem.json.get(key).cloned().unwrap_or(J::Null));
    }
    row.insert("method".into(), J::from(method));
    row.insert("cold".into(), J::Bool(cold));
    row.insert("beliefs_refused".into(), known.size());
    if limit < i64::MAX as u64 {
        row.insert("limit".into(), J::from(limit));
    }
    let stated = problem.json.get("digest").and_then(J::as_str).ok_or("a problem without a digest")?;
    known.refuse(stated)?;
    let mut engine = Engine::new(physics.clone(), problem.level, problem.horizon, rules, limit);
    let model = match engine.replay(&build(&physics, problem.level), &problem.history) {
        Ok(model) => model,
        Err(Error::Budget(_)) => {
            row.insert("end".into(), J::from("unfinished in the replay"));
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
    if cold {
        let (rows, _, levels) = work_json(&engine.restart(true));
        row.insert("replay".into(), json!({"rows": rows, "levels": levels}));
    }
    let mut lines = Vec::new();
    let (end, q, rounds) = engine.decide(&model, trace.then_some(&mut lines));
    let name = |a: usize| physics.action_name(0, a).to_string();
    let finished = match end {
        Ok(()) => true,
        Err(Error::Budget(_)) => false,
        Err(e) => return Err(e.to_string()),
    };
    let mut ending = "unfinished";
    if !q.is_empty() {
        let (certain, plausible) = plausible_sets(&q, TIE_TOLERANCE, engine.plans[0].rounding).map_err(|e| e.to_string())?;
        let leader = leader(&q);
        if finished {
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
            row.insert("equal".into(), J::Bool(q.iter().enumerate().all(|(a, b)| b.0 == value(a) && b.1 == value(a))));
        }
    }
    row.insert("end".into(), J::from(ending));
    row.insert("rounds".into(), J::from(rounds));
    let (rows, products, levels) = work_json(&engine.work);
    row.insert("rows".into(), J::from(rows));
    row.insert("vector_rows".into(), J::from(0));
    row.insert("table_products".into(), J::from(products));
    row.insert("table_building".into(), J::from(engine.table_building()));
    row.insert("levels".into(), levels);
    if trace {
        row.insert("trace".into(), J::Array(lines));
    }
    Ok(row)
}
