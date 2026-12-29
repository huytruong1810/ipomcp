//! `ipomcp batch TASKS OUT.jsonl --threads N`: many decisions in one process, one thread per decision.
//!
//! A task is one line of TASKS, in one of these forms:
//! - the flags of one `decide` (or `reference`) command, separated by spaces, the command word optional;
//! - a JSON array of those words, or a JSON object `{"tag": ..., "args": [...] or "..."}`;
//! - a line of a job table, `GROUP<TAB>OUTPUT<TAB>COMMAND[<TAB>...]`, whose command holds `reachable_decisions decide ...`; its tag is
//!   OUTPUT.
//!
//! `--planner P` runs only the tasks of planner P. With `--files`, each row is also written to its task's `--out` path (as a single run writes it, plus `batch`), and a task whose
//! `--out` file exists is skipped. Without it `--out` in a task is ignored: every row is appended to OUT.jsonl as one line, in the order finished, with a field `batch` holding the
//! task's tag (by default its flags without `--out`). Tasks whose tag already has a row in OUT.jsonl are skipped. Each decision runs alone on
//! its thread, with its own tables, so a row equals that of a single run except for its CPU times (the thread's clock) and `batch`.

use std::cell::Cell;
use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use serde_json::Value as J;

thread_local!(static IN_BATCH: Cell<bool> = const { Cell::new(false) });

/// Whether this thread runs a decision of a batch (CPU time is then the thread's).
pub fn in_batch() -> bool {
    IN_BATCH.with(Cell::get)
}

struct Task {
    tag: String,
    out: Option<String>,
    command: String,
    argv: Vec<String>,
}

fn without_out(words: &[String]) -> Vec<String> {
    let mut kept = Vec::new();
    let mut skip = false;
    for w in words {
        if skip && !w.starts_with("--") {
            continue;
        }
        skip = w == "--out";
        if !skip {
            kept.push(w.clone());
        }
    }
    kept
}

fn task(line: &str) -> Result<Option<Task>, String> {
    let line = line.trim_end_matches(['\n', '\r']);
    if line.trim().is_empty() || line.starts_with('#') {
        return Ok(None);
    }
    let (tag, mut words): (Option<String>, Vec<String>) = if line.trim_start().starts_with(['[', '{']) {
        let value: J = serde_json::from_str(line).map_err(|e| format!("{e}: {line}"))?;
        let words = |v: &J| -> Result<Vec<String>, String> {
            match v {
                J::Array(items) => items.iter().map(|w| w.as_str().map(str::to_string).ok_or("a word that is not a string".to_string())).collect(),
                J::String(s) => Ok(s.split_whitespace().map(str::to_string).collect()),
                _ => Err(format!("no flags in {line}")),
            }
        };
        match &value {
            J::Object(map) => (map.get("tag").and_then(J::as_str).map(str::to_string), words(map.get("args").ok_or(format!("no args in {line}"))?)?),
            other => (None, words(other)?),
        }
    } else if line.contains('\t') {
        // The first column after the tag whose words hold the command (a job table may carry more columns).
        let columns: Vec<&str> = line.split('\t').collect();
        let found = columns[1..].iter().find_map(|column| {
            let all: Vec<String> = column.split_whitespace().map(str::to_string).collect();
            let start = all.iter().position(|w| w == "decide" || w == "reference")?;
            Some(all[start..].to_vec())
        });
        // The tag is the output path, unique where the first column names a group of jobs.
        let tag = if columns.len() > 2 { columns[1] } else { columns[0] };
        (Some(tag.to_string()), found.ok_or(format!("no decide command in {line}"))?)
    } else {
        (None, line.split_whitespace().map(str::to_string).collect())
    };
    let command = match words.first().map(String::as_str) {
        Some(c @ ("decide" | "reference" | "made" | "range")) => {
            let c = c.to_string();
            words.remove(0);
            c
        }
        _ => "decide".to_string(),
    };
    let out = words.iter().position(|w| w == "--out").and_then(|k| words.get(k + 1)).cloned();
    let argv = without_out(&words);
    let tag = tag.unwrap_or_else(|| argv.join(" "));
    Ok(Some(Task { tag, out, command, argv }))
}

/// Runs one task on this thread: its row, `None` for a problem that has ended.
fn run(task: &Task) -> Result<Option<serde_json::Map<String, J>>, String> {
    let args = crate::run::Args::parse(&task.argv);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::run::row_of(&task.command, &args)))
        .unwrap_or_else(|panic| {
            let text = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()));
            Err(format!("panic: {}", text.unwrap_or_default()))
        })
}

pub fn main(argv: &[String]) -> Result<(), String> {
    let args = crate::run::Args::parse(argv);
    let [tasks_path, out_path] = &args.words[..] else {
        return Err("usage: ipomcp batch TASKS OUT.jsonl --threads N".into());
    };
    let threads = (args.int("threads", 1) as usize).max(1);
    let files = args.has("files");
    let mut done = HashSet::new();
    if let Ok(file) = std::fs::File::open(out_path) {
        for line in BufReader::new(file).lines() {
            let line = line.map_err(|e| e.to_string())?;
            // A line cut short by a crash is no row.
            if let Ok(J::Object(row)) = serde_json::from_str::<J>(&line)
                && let Some(J::String(tag)) = row.get("batch")
            {
                done.insert(tag.clone());
            }
        }
    }
    let text = std::fs::read_to_string(tasks_path).map_err(|e| format!("{tasks_path}: {e}"))?;
    let only = args.get("planner").map(str::to_string);
    let mut tasks = Vec::new();
    let mut seen = HashSet::new();
    for line in text.lines() {
        if let Some(t) = task(line)? {
            // `--planner P`: only the tasks of that planner.
            if let Some(p) = &only {
                let planner = t.argv.iter().position(|w| w == "--planner").and_then(|k| t.argv.get(k + 1));
                if planner != Some(p) {
                    continue;
                }
            }
            let written = files && t.out.as_ref().is_some_and(|o| std::path::Path::new(o).exists());
            if !written && !done.contains(&t.tag) && seen.insert(t.tag.clone()) {
                tasks.push(t);
            }
        }
    }
    let mut out = OpenOptions::new().create(true).append(true).open(out_path).map_err(|e| format!("{out_path}: {e}"))?;
    // A row after a cut line starts on a line of its own.
    if std::fs::read(out_path).map_err(|e| e.to_string())?.last().is_some_and(|&b| b != b'\n') {
        out.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    let out = Mutex::new(out);
    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    eprintln!("batch: {} tasks to run, {} already done, {threads} threads", tasks.len(), done.len());
    std::thread::scope(|scope| {
        for _ in 0..threads.min(tasks.len()) {
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(scope, || {
                    IN_BATCH.with(|b| b.set(true));
                    loop {
                        let k = next.fetch_add(1, Ordering::SeqCst);
                        let Some(task) = tasks.get(k) else { break };
                        match run(task) {
                            Ok(Some(mut row)) => {
                                row.insert("batch".into(), J::from(task.tag.clone()));
                                if files && let Some(path) = &task.out {
                                    crate::run::write_row(std::path::Path::new(path), &row).expect("writing a row file");
                                }
                                let mut line = serde_json::to_string(&row).unwrap();
                                line.push('\n');
                                let mut out = out.lock().unwrap();
                                out.write_all(line.as_bytes()).and_then(|_| out.flush()).expect("writing a row");
                            }
                            Ok(None) => {}
                            Err(error) => {
                                failed.fetch_add(1, Ordering::SeqCst);
                                eprintln!("batch: task {} failed: {error}", task.tag);
                            }
                        }
                    }
                })
                .expect("a thread");
        }
    });
    let failed = failed.into_inner();
    if failed > 0 {
        return Err(format!("batch: {failed} tasks failed"));
    }
    Ok(())
}
