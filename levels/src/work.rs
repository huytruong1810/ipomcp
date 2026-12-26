//! One problem under the limits of the rules, section 6: the base block, then the variation, in one process.
//! `run` starts `work` as its child in the same control group, so that it can say how the child ended also when the kernel has stopped it.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value as J, json};

use crate::block::{self, WEIGHTS, check, lines, write};
use crate::solve::{Counts, Flag, Solver};

/// The limit of terms for one problem.
pub const TERMS: u64 = 100_000_000_000;
/// The limit of memory in bytes.
pub const MEMORY: u64 = 3_000_000_000;
/// How a child says that it was stopped by the number of terms.
const STOPPED_BY_TERMS: i32 = 3;
/// The w of the variation, 9/29.
const VARIATION: [usize; 1] = [3];

/// What the control group of this process says in one of its files.
fn group(file: &str) -> Option<String> {
    let own = fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = own.lines().find_map(|l| l.strip_prefix("0::"))?;
    Some(fs::read_to_string(format!("/sys/fs/cgroup{path}/{file}")).ok()?.trim().to_string())
}

/// The highest memory of the control group so far.
fn peak() -> u64 {
    group("memory.peak").and_then(|t| t.parse().ok()).unwrap_or(0)
}

/// What the child writes down while it works: the block, the key, the terms, the flags, and for a finished block that it has ended. No return stands there.
struct Note {
    path: PathBuf,
}

impl Note {
    fn write(&self, note: &J) {
        let new = self.path.with_extension("new");
        fs::write(&new, note.to_string()).unwrap();
        fs::rename(&new, &self.path).unwrap();
    }
}

fn block_name(variation: bool) -> &'static str {
    if variation { "variation" } else { "base" }
}

/// The line of a problem in the file of the draw.
pub fn find(problems: &Path, id: &str) -> String {
    let text = fs::read_to_string(problems).unwrap();
    let mut found = text.lines().filter(|l| serde_json::from_str::<J>(l).unwrap()["id"] == id);
    let line = found.next().unwrap_or_else(|| panic!("no problem {id}")).to_string();
    assert!(found.next().is_none(), "problem {id} is there twice");
    line
}

/// Works out both blocks of a problem and writes them into the folder. Prints nothing but how many checks were made.
pub fn work(problems: &Path, id: &str, horizon: usize, folder: &Path, limit: u64) {
    fs::create_dir_all(folder).unwrap();
    let problem = block::problem(&find(problems, id));
    let mut solver = Solver::new(problem.game.clone(), horizon);
    solver.limit = limit;
    let path = folder.join(format!("{id}.now"));
    let mut checks = 0;
    let mut before = json!([]);
    let mut flags_before = 0;
    for variation in [false, true] {
        let ws: &[usize] = if variation { &VARIATION } else { &[0, 1, 2, 3, 4, 5] };
        let name = block_name(variation);
        let state = |planner: &str, w: &str, counts: &Counts, flags: usize, stopped: bool, before: &J| {
            json!({"block": name, "key": [planner, w], "terms": counts.terms, "flags": flags, "stopped": stopped, "ended": before})
        };
        let mut begin = |planner: &str, w: &str, solver: &Solver| Note { path: path.clone() }.write(&state(planner, w, &solver.counts, solver.flags.len() - flags_before, false, &before));
        // the number of terms from time to time, with the key that stands in the note
        let watched = path.clone();
        solver.watch = Box::new(move |counts, stopped| {
            let mut note: J = serde_json::from_str(&fs::read_to_string(&watched).unwrap()).unwrap();
            (note["terms"], note["stopped"]) = (json!(counts.terms), json!(stopped));
            Note { path: watched.clone() }.write(&note);
            if stopped {
                std::process::exit(STOPPED_BY_TERMS);
            }
        });
        let all = lines(&mut solver, &problem.start, variation, ws, &mut begin);
        let same = check(&all, variation).and_then(|n| Ok(n + write(folder, id, horizon, variation, &all, ws)?));
        checks += same.unwrap_or_else(|e| { eprintln!("{id} {name}: {e}"); std::process::exit(1) });
        save_flags(folder, id, horizon, variation, &solver.flags[flags_before..]);
        before.as_array_mut().unwrap().push(json!({"block": name, "memory": peak(), "terms": solver.counts.terms, "flags": solver.flags.len() - flags_before}));
        flags_before = solver.flags.len();
        Note { path: path.clone() }.write(&json!({"block": J::Null, "ended": before}));
    }
    println!("{id}: 2 blocks, {checks} checks");
}

fn save_flags(folder: &Path, id: &str, horizon: usize, variation: bool, flags: &[Flag]) {
    let text: String = flags.iter().map(|f| json!({"problem": id, "horizon": horizon, "variation": variation, "agent": f.agent, "level": f.level, "steps": f.steps,
        "gap over limit": f.ratio, "resolved": "whole numbers", "best": f.best}).to_string() + "\n").collect();
    fs::write(folder.join(format!("{id}.{}.flags", block_name(variation))), text).unwrap();
}

/// Starts `work` in this control group and writes one line for the attempt at each block into FOLDER/attempts.jsonl.
/// `run` names the run, `attempt` counts from 1. Returns whether both blocks ended.
/// MEMORY and TERMS are the limits of the rules, except when a stop is tried on a made problem.
pub fn run(kind: &str, problems: &Path, id: &str, horizon: usize, folder: &Path, run: &str, attempt: u32, limits: (u64, u64)) -> bool {
    assert!(kind == "made" || (["pilot", "final"].contains(&kind) && limits == (MEMORY, TERMS)), "other limits than those of the rules");
    let most = group("memory.max").and_then(|t| t.parse::<u64>().ok()).unwrap_or(u64::MAX);
    assert!(most <= limits.0 && most > limits.0 - 4096, "the control group does not have the limit of memory of the rules, but {most}");
    assert_eq!(group("memory.swap.max").as_deref(), Some("0"), "the control group may swap");
    fs::create_dir_all(folder).unwrap();
    let note = folder.join(format!("{id}.now"));
    let _ = fs::remove_file(&note);
    let status = Command::new(std::env::current_exe().unwrap()).args(["work", problems.to_str().unwrap(), id, &horizon.to_string(), folder.to_str().unwrap(), &limits.1.to_string()]).status().unwrap();
    let killed = group("memory.events").is_some_and(|t| t.lines().any(|l| l.strip_prefix("oom_kill ").is_some_and(|n| n != "0")));
    let said: J = fs::read_to_string(&note).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(json!({"block": "base", "key": J::Null, "ended": []}));
    let limit = if status.success() { J::Null } else if status.code() == Some(STOPPED_BY_TERMS) { json!("terms") } else if killed { json!("memory") } else { J::Null };
    let reason = if status.success() || !limit.is_null() { J::Null } else { json!(status.to_string()) };
    let mut out = String::new();
    let ended = said["ended"].as_array().unwrap();
    for name in ["base", "variation"] {
        let head = json!({"program": "first", "kind": kind, "problem": id, "horizon": horizon, "block": name, "run": run, "attempt": attempt});
        let mut line = head.as_object().unwrap().clone();
        let rest = match ended.iter().find(|b| b["block"] == name) {
            Some(b) => json!({"ended": true, "limit": J::Null, "reason": J::Null, "key": J::Null, "memory": b["memory"], "terms": b["terms"], "flags": b["flags"]}),
            None if said["block"] == name => json!({"ended": false, "limit": limit, "reason": reason, "key": said["key"], "memory": peak(), "terms": said["terms"], "flags": said["flags"]}),
            None => json!({"ended": false, "limit": limit, "reason": if limit.is_null() { reason.clone() } else { json!("the base block was stopped") }, "key": J::Null, "memory": peak(), "terms": J::Null, "flags": 0}),
        };
        line.extend(rest.as_object().unwrap().clone());
        out += &(J::Object(line).to_string() + "\n");
    }
    OpenOptions::new().create(true).append(true).open(folder.join("attempts.jsonl")).unwrap().write_all(out.as_bytes()).unwrap();
    let _ = fs::remove_file(&note);
    ended.len() == 2
}

/// What a problem needs, for made problems only: works out the lines and the checks and prints sizes, no value.
pub fn sizes(problems: &Path, id: &str, horizon: usize, limit: u64) {
    let problem = block::problem(&find(problems, id));
    let mut solver = Solver::new(problem.game.clone(), horizon);
    solver.limit = limit;
    let name = id.to_string();
    solver.watch = Box::new(move |counts, stopped| if stopped { println!("{name}: more than {} terms", counts.terms); std::process::exit(STOPPED_BY_TERMS) });
    let mut said = Vec::new();
    for variation in [false, true] {
        let ws: &[usize] = if variation { &VARIATION } else { &[0, 1, 2, 3, 4, 5] };
        let all = lines(&mut solver, &problem.start, variation, ws, |_, _, _| ());
        let checks = check(&all, variation).unwrap_or_else(|e| panic!("{id}: {e}"));
        let [models, first, second] = solver.sizes();
        said.push(format!("{:.3e} terms, {models} models, {first} and {second} pairs, {} flags, {checks} checks", solver.counts.terms as f64, solver.flags.len()));
    }
    let memory = fs::read_to_string("/proc/self/status").unwrap();
    let most = memory.lines().find_map(|l| l.strip_prefix("VmHWM:")).unwrap().trim().trim_end_matches(" kB").trim().parse::<u64>().unwrap();
    println!("{id} H {horizon} | base {} | with the variation {} | widest {} | off by at most {:.0e} | {} MB", said[0], said[1], solver.counts.widest, solver.counts.drift, most / 1024);
}

/// The names of the weights, for the drivers.
pub fn weights() -> Vec<&'static str> {
    WEIGHTS.iter().map(|w| w.0).collect()
}

/// The largest difference between values in doubles and in whole numbers, over at most so many of the models of a problem.
pub fn digits(problems: &Path, id: &str, horizon: usize, most: usize) -> (f64, usize) {
    let problem = block::problem(&find(problems, id));
    let mut solver = Solver::new(problem.game.clone(), horizon);
    lines(&mut solver, &problem.start, false, &[0, 1, 2, 3, 4, 5], |_, _, _| ());
    solver.doubles_against_whole_numbers(most)
}
