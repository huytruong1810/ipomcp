//! Checks of the new version as a program: its flags, rows and clocks in `decide`, `batch` and `episode`, beside the present version. They run
//! with those of `nested_tests.rs`, with and without the planted mistakes that are listed there.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Map, Value as J};

use super::{game_of, Live, LOST};
use crate::belief;
use crate::domains::Joint;
use crate::intmcp::NULL_OBS;
use crate::intmcp_pe::{chaser_observation, CHASER};
use crate::nested::tests::{ensure, history, Check, NEAR, P, Q, Q_UAV};
use crate::nested::{Nested, Points, PATIENCE};
use crate::nested_games::Game;
use crate::physics::{make_physics, Law, Physics, Trans};
use crate::pyval::V;
use crate::run::{decide_intmcp, tick, whole_decision, Args, Problem, GAMMA, TICKS};

type Row = Map<String, J>;

/// The present version by its flags, and the same choices in the words of the new one.
struct Case {
    domain: &'static str,
    level: usize,
    horizon: usize,
    old: &'static str,
    code: &'static str,
}

const TIGER: &str = "tiger-g80-c80";
const UAV: &str = "uav-u75-t70";
const CASES: [Case; 3] = [
    Case { domain: TIGER, level: 3, horizon: 3, old: "--intmcp-variant rejection", code: "code" },
    Case { domain: UAV, level: 2, horizon: 3, old: "--intmcp-variant rejection --intmcp-end-token", code: "code,ended=token" },
    Case { domain: "pe-r2-c26", level: 2, horizon: 4, old: "--intmcp-variant rejection --intmcp-model authors --intmcp-rollouts published", code: "code,know=stale" },
];
/// M, and the planner's seed, of every decision here.
const SIMS: usize = 200;
const SEED: i64 = 5;
const CLOCKS: [&str; 3] = ["cpu_seconds", "history_cpu_seconds", "total_cpu_seconds"];

fn args(text: &str) -> Args {
    Args::parse(&text.split_whitespace().map(str::to_string).collect::<Vec<_>>())
}

/// A problem at a given history of i, with invented exact values.
fn problem_at(physics: &dyn Physics, level: usize, horizon: usize, line: &[(usize, u32)]) -> Row {
    let steps = line.len();
    let line = line.iter().map(|&(a, o)| J::Array(vec![J::from(physics.action_name(0, a)), physics.obs_value(o).to_json()])).collect();
    let q = (0..physics.n_actions(0)).map(|a| (physics.action_name(0, a).to_string(), J::from(1.5 * a as f64 - 2.0))).collect();
    let fields = [
        ("domain", J::from(physics.name())),
        ("level", J::from(level)),
        ("horizon", J::from(horizon)),
        ("seed", J::from(1)),
        ("steps", J::from(steps)),
        ("digest", J::from("invented")),
        ("history", J::Array(line)),
        ("q", J::Object(q)),
    ];
    fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

/// The same after so many random moves; in Pursuit-Evasion the briefing comes before them.
fn problem(domain: &str, level: usize, horizon: usize, moves: usize) -> Result<Row, String> {
    let physics = make_physics(domain)?;
    let line = history(&physics, moves + domain.starts_with("pe") as usize, 9);
    Ok(problem_at(&*physics, level, horizon, &line))
}

/// The row that `decide` writes.
fn row(problem: &Row, flags: &str) -> Result<Row, String> {
    belief::reset();
    whole_decision(problem.clone(), &args(&format!("--planner intmcp --budget {SIMS} --seed {SEED} {flags}")))
}

/// A row with nothing on its clocks.
fn still(row: &Row) -> Row {
    row.iter().map(|(k, v)| (k.clone(), if CLOCKS.contains(&k.as_str()) { J::Null } else { v.clone() })).collect()
}

/// The names of all fields, at every depth.
fn names(value: &J, out: &mut Vec<String>) {
    match value {
        J::Object(fields) => {
            for (name, value) in fields {
                out.push(name.clone());
                names(value, out);
            }
        }
        J::Array(items) => items.iter().for_each(|item| names(item, out)),
        _ => {}
    }
}

fn all_names(row: &Row) -> Vec<String> {
    let mut out = vec![];
    names(&J::Object(row.clone()), &mut out);
    out
}

/// A new folder for the files of one check.
fn new_folder() -> Result<PathBuf, String> {
    static NUMBER: AtomicUsize = AtomicUsize::new(0);
    let folder = std::env::temp_dir().join(format!("intmcp_test_{}_{}", std::process::id(), NUMBER.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
    Ok(folder)
}

// ---------------------------------------------------------------- rows

/// A row of the present version beside one of the new version with the same choices. Every difference stands in one of three lists; all other
/// fields have the same values and the same order.
fn rows_side_by_side() -> Check {
    let gone = ["intmcp_end_token", "intmcp_model", "intmcp_rollouts"];
    let more = ["reading", "points", "visits", "work"];
    let other = ["intmcp_variant", CLOCKS[0], CLOCKS[1], CLOCKS[2]];
    let rest = |row: &Row, left_out: &[&str]| -> Vec<(String, J)> {
        let fields = row.iter().filter(|(k, _)| !left_out.contains(&k.as_str()));
        fields.map(|(k, v)| (k.clone(), if other.contains(&k.as_str()) { J::Null } else { v.clone() })).collect()
    };
    for case in &CASES {
        for moves in [0, 2] {
            let problem = problem(case.domain, case.level, case.horizon, moves)?;
            let (old, new) = (row(&problem, case.old)?, row(&problem, &format!("--intmcp-nested {}", case.code))?);
            let (x, y) = (rest(&old, &gone), rest(&new, &more));
            ensure(x == y, || format!("{}, {moves} moves: {:?}", case.domain, x.iter().zip(&y).find(|(x, y)| x != y)))?;
            ensure(more.iter().all(|k| new.contains_key(*k)), || format!("{}: one of {more:?} is missing", case.domain))?;
            let words = format!("nested,{}", case.code);
            ensure(old["intmcp_variant"] == "rejection" && new["intmcp_variant"] == words && new["reading"] == case.code, || format!("{:?}", new["intmcp_variant"]))?;
            ensure(new["planner"] == "intmcp" && new["modeled"] == 0 && new["particles"] == 0 && new["scored"] == true, || format!("{new:?}"))?;
            for row in [&old, &new] {
                let clocks: Vec<String> = all_names(row).into_iter().filter(|name| name.ends_with("_seconds")).collect();
                ensure(clocks == CLOCKS, || format!("{}: clocks {clocks:?}", case.domain))?;
                let [last, before, whole] = CLOCKS.map(|k| row[k].as_f64().unwrap());
                ensure(last > 0.0 && before >= 0.0 && last + before <= whole + 1e-9, || format!("{}: {last}, {before} and {whole}", case.domain))?;
            }
        }
    }
    Ok(())
}

/// Size of the trees and distance of the beliefs only with `--measure`, which changes nothing else.
fn measured_only_when_asked() -> Check {
    let words = format!("--domain {TIGER} --level 2 --horizon 2 --seed 7480600003 --steps 2 --no-limits");
    let problem = crate::made::made(&args(&words))?;
    ensure(problem.contains_key("belief"), || "another seed is needed".into())?;
    for reading in [P, Q] {
        let plain = row(&problem, &format!("--intmcp-nested {reading}"))?;
        let mut measured = row(&problem, &format!("--intmcp-nested {reading} --measure"))?;
        for (row, there) in [(&plain, false), (&measured, true)] {
            let names = all_names(row);
            for name in ["bytes", "distance"] {
                ensure(names.iter().any(|n| n == name) == there, || format!("{reading}, measured {there}: {name}"))?;
            }
        }
        let bytes = measured["work"].as_object_mut().unwrap().remove("bytes").unwrap();
        ensure(bytes.as_u64().unwrap() > 10_000, || format!("{bytes} bytes"))?;
        measured.remove("distance");
        ensure(still(&plain) == still(&measured), || format!("{reading}: measuring changes the row"))?;
    }
    Ok(())
}

// ---------------------------------------------------------------- flags

/// Both forms of the flag do the same. Beside either of them, before it or after it, every other flag of I-NTMCP and `--cold` is an error, in
/// `decide` and in an episode; so are both forms together and one form twice. An unknown reading is an error. `--intmcp-variant` with another
/// text means what it meant: `rejection` is the present version, everything else an error.
fn words_stand_once_and_alone() -> Check {
    let problem = problem(TIGER, 2, 3, 1)?;
    let forms = [format!("--intmcp-nested {P}"), format!("--intmcp-variant nested,{P}")];
    let rows = [row(&problem, &forms[0])?, row(&problem, &forms[1])?];
    for (row, form) in rows.iter().zip(&forms) {
        let right = row["reading"] == P && row["intmcp_variant"] == format!("nested,{P}") && row["points"] == Points::parse(P)?.text();
        ensure(right, || format!("{form}: {} with {}", row["intmcp_variant"], row["points"]))?;
    }
    ensure(still(&rows[0]) == still(&rows[1]), || "the two forms give two rows".into())?;
    ensure(episode(TIGER, 3, &forms[0], 900_001)? == episode(TIGER, 3, &forms[1], 900_001)?, || "the two forms give two episodes".into())?;
    let beside = [
        "--intmcp-end-diag",
        "--intmcp-end-token",
        "--intmcp-model authors",
        "--intmcp-model kernels",
        "--intmcp-record FILE",
        "--intmcp-refill matching",
        "--intmcp-rollouts published",
        "--intmcp-uct-c 100",
        "--intmcp-variant rejection",
        "--intmcp-any-other",
        "--cold",
        forms[0].as_str(),
        forms[1].as_str(),
    ];
    for form in &forms {
        for flag in beside {
            for flags in [format!("{form} {flag}"), format!("{flag} {form}")] {
                let refused = row(&problem, &flags).is_err_and(|e| e.contains("stands once and alone"));
                ensure(refused, || format!("decide takes {flags}"))?;
                ensure(episode(TIGER, 3, &flags, 900_001).is_err(), || format!("an episode takes {flags}"))?;
            }
        }
    }
    let present = row(&problem, "--intmcp-variant rejection")?;
    ensure(present["intmcp_variant"] == "rejection" && !present.contains_key("reading"), || "rejection is no longer the present version".into())?;
    let wrong = [
        "",
        "--intmcp-variant nested",
        "--intmcp-variant nested,",
        "--intmcp-variant published",
        "--intmcp-variant paper,c=100",
        "--intmcp-variant nested,paper",
        "--intmcp-variant nested,paper,c=100,know=all",
        "--intmcp-nested",
        "--intmcp-nested paper",
        "--intmcp-nested paper,c=100,know=all",
        "--intmcp-nested nested,paper,c=100",
        "--intmcp-nested paper,c=100 code",
    ];
    for flags in wrong {
        ensure(row(&problem, flags).is_err(), || format!("decide takes {flags:?}"))?;
        ensure(episode(TIGER, 3, flags, 900_001).is_err(), || format!("an episode takes {flags:?}"))?;
    }
    Ok(())
}

/// `batch` with three threads writes the rows of `decide`, the counts of the work included, for both forms; two runs of `decide` give one row; a
/// line with an old flag beside the words fails and leaves no row. All on a thread of its own: the threads of a batch do not see a planted
/// mistake, so beside a thread that sees it this check would find every one of them and say nothing.
fn batch_as_decide() -> Check {
    std::thread::spawn(batch_beside_decide).join().map_err(|_| "a panic beside the batch".to_string())?
}

fn batch_beside_decide() -> Check {
    let folder = new_folder()?;
    let text = |e: std::io::Error| e.to_string();
    let path = |name: &str| folder.join(name).to_str().unwrap().to_string();
    // How the batch ended, and its rows by their tags.
    let run = |lines: &[String], name: &str| -> Result<(Check, BTreeMap<String, Row>), String> {
        let (tasks, rows) = (path(&format!("{name}.tasks")), path(&format!("{name}.jsonl")));
        std::fs::write(&tasks, lines.join("\n")).map_err(text)?;
        let end = crate::batch::main(&[tasks, rows.clone(), "--threads".to_string(), "3".to_string()]);
        let mut found = BTreeMap::new();
        for line in std::fs::read_to_string(&rows).map_err(text)?.lines() {
            let mut row: Row = serde_json::from_str(line).map_err(|e| e.to_string())?;
            let tag = row.remove("batch").ok_or("a row without its tag")?;
            found.insert(tag.as_str().unwrap().to_string(), row);
        }
        Ok((end, found))
    };
    let (mut lines, mut single) = (vec![], BTreeMap::new());
    for (domain, level, horizon, words) in [(TIGER, 3, 3, P), (TIGER, 3, 3, Q), (UAV, 2, 3, P), (UAV, 2, 3, Q_UAV), (NEAR, 2, 4, P), (NEAR, 2, 4, Q)] {
        let problem = problem(domain, level, horizon, 2)?;
        let file = path(&format!("{domain}.json"));
        std::fs::write(&file, serde_json::to_string(&problem).unwrap()).map_err(text)?;
        for form in [format!("--intmcp-nested {words}"), format!("--intmcp-variant nested,{words}")] {
            let tag = format!("{domain}|{form}");
            let flags = format!("decide --problem {file} --planner intmcp --budget {SIMS} --seed {SEED} {form}");
            lines.push(serde_json::json!({"tag": tag, "args": flags}).to_string());
            let one = row(&problem, &form)?;
            ensure(still(&one) == still(&row(&problem, &form)?), || format!("{tag}: two runs, two rows"))?;
            single.insert(tag, one);
        }
    }
    let (end, found) = run(&lines, "good")?;
    end?;
    ensure(found.len() == 12 && found.keys().eq(single.keys()), || format!("{} rows for 12 lines", found.len()))?;
    for (tag, one) in &single {
        ensure(still(one) == still(&found[tag]), || format!("{tag}: another row in the batch"))?;
    }
    let bad = lines[0].replace("--budget", "--intmcp-uct-c 100 --budget");
    let (end, found) = run(&[bad], "bad")?;
    ensure(end.is_err() && found.is_empty(), || "a batch takes an old flag beside the words".into())?;
    std::fs::remove_dir_all(&folder).map_err(text)
}

// ---------------------------------------------------------------- clocks

/// A game that counts the steps of the present version, which asks for the transition once a step.
struct Counted(Rc<dyn Physics>);

impl Physics for Counted {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn n_actions(&self, agent: usize) -> usize {
        self.0.n_actions(agent)
    }
    fn action_name(&self, agent: usize, action: usize) -> &'static str {
        self.0.action_name(agent, action)
    }
    fn initial(&self) -> Law {
        self.0.initial()
    }
    fn transition(&self, state: u32, joint: Joint) -> Rc<[Trans]> {
        tick(1);
        self.0.transition(state, joint)
    }
    fn observe(&self, following: u32, joint: Joint, agent: usize) -> Law {
        self.0.observe(following, joint, agent)
    }
    fn terminal(&self, state: u32) -> bool {
        self.0.terminal(state)
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        self.0.reward_bounds(agent)
    }
    fn all_observations(&self, agent: usize) -> Rc<[u32]> {
        self.0.all_observations(agent)
    }
    fn obs_value(&self, obs: u32) -> V {
        self.0.obs_value(obs)
    }
    fn obs_id(&self, value: &V) -> u32 {
        self.0.obs_id(value)
    }
    fn state_text(&self, state: u32) -> Rc<(String, String)> {
        self.0.state_text(state)
    }
    fn state_value(&self, state: u32) -> V {
        self.0.state_value(state)
    }
    fn identity(&self) -> &(String, String) {
        self.0.identity()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self.0.as_any()
    }
    fn states_known(&self) -> usize {
        self.0.states_known()
    }
}

/// Runs something with a clock that counts work instead of time. The real clock comes back also after a panic.
fn counting<T>(work: impl FnOnce() -> T) -> T {
    struct Real;
    impl Drop for Real {
        fn drop(&mut self) {
            TICKS.with(|t| t.set(None));
        }
    }
    let _real = Real;
    TICKS.with(|t| t.set(Some(0)));
    work()
}

/// The work on a clock that counts: a whole number but for the rounding when the work put aside is taken off.
fn shown_by(row: &Row, clock: &str) -> f64 {
    (row[clock].as_f64().unwrap() * 1e6).round() / 1e6
}

/// What the clocks have to show, added up from the counts of the planner alone: the work of the last search, and all before it. It is one for
/// each step of the game and for each particle of the start; the particles of the start belong to the first search.
fn by_hand(problem: &Row, words: &str) -> Result<[f64; 2], String> {
    belief::reset();
    let problem = Problem::from_json(problem.clone())?;
    let game = game_of(&problem.physics);
    let pursuit = matches!(game, Game::Pursuit(_));
    let mut line = problem.history.iter().map(|&(a, o)| (a, if pursuit { chaser_observation(&problem.physics.obs_value(o)) } else { o }));
    let first = if pursuit { line.next().unwrap().1 } else { NULL_OBS };
    let mut agent = Nested::new(Points::parse(words)?, game, if pursuit { CHASER } else { 0 }, problem.level, SIMS, problem.horizon, GAMMA, SEED)?;
    agent.begin(first);
    let start: u64 = agent.trees.iter().flat_map(|tree| &tree.nodes).map(|n| n.size as u64).sum();
    let work = |agent: &Nested| start + agent.tally.iter().flat_map(|t| t.search.iter().chain(&t.refill)).sum::<u64>();
    agent.search();
    let (mut last, mut all) = (work(&agent), work(&agent));
    for (a, o) in line {
        agent.update(a, o);
        let before = work(&agent);
        agent.search();
        all = work(&agent);
        last = all - before;
    }
    if agent.most_bytes > 0 {
        return Err("the size of the trees is worked out though nobody asked".into());
    }
    Ok([last as f64, (all - last) as f64])
}

/// The three clocks, with a clock that counts. `cpu_seconds`: the last search, at the start of an episode with its first belief;
/// `history_cpu_seconds`: all other work of the agent, the new particles of the last real step included; `total_cpu_seconds`: both and the
/// reading of the problem (1,000 here). Nothing that only measures lies in any of them, whether `--measure` is there or not. In the present
/// version the first two hold the same steps at the same places.
fn clocks_count_the_same_work() -> Check {
    let new = [
        (TIGER, 3, 3, "code"),
        (TIGER, 3, 3, P),
        (TIGER, 3, 3, Q),
        (UAV, 2, 3, "code,ended=token"),
        (UAV, 2, 3, P),
        (UAV, 2, 3, Q_UAV),
        (NEAR, 2, 4, P),
        (NEAR, 2, 4, Q),
        ("pe-r2-c26", 2, 4, "code,know=stale"),
    ];
    for (domain, level, horizon, words) in new {
        for moves in [0, 1, 3] {
            let problem = problem(domain, level, horizon, moves)?;
            let [last, before] = by_hand(&problem, words)?;
            if domain == TIGER && moves == 0 {
                // Three trees, 200 simulations of three steps in each; and 200 particles of the start in each, but not for P.
                ensure([last, before] == [if words == P { 1800.0 } else { 2400.0 }, 0.0], || format!("{words}: {last} and {before}"))?;
            }
            for flags in [format!("--intmcp-nested {words}"), format!("--intmcp-nested {words} --measure")] {
                let row = counting(|| row(&problem, &flags))?;
                let shown = CLOCKS.map(|k| shown_by(&row, k));
                let right = [last, before, 1000.0 + last + before];
                ensure(shown == right, || format!("{domain}, {flags}, {moves} moves: the clocks show {shown:?}, not {right:?}"))?;
            }
        }
    }
    for case in &CASES[..2] {
        for moves in [0, 1, 3] {
            let problem = problem(case.domain, case.level, case.horizon, moves)?;
            let [last, before] = by_hand(&problem, case.code)?;
            belief::reset();
            let mut counted = Problem::from_json(problem)?;
            counted.physics = Rc::new(Counted(counted.physics.clone()));
            let row = counting(|| decide_intmcp(&counted, &args(&format!("--budget {SIMS} --seed {SEED} {}", case.old))))?;
            let shown = [CLOCKS[0], CLOCKS[1]].map(|k| shown_by(&row, k));
            // Its particles of the start make no step of the game, so this clock does not see them.
            let start = (case.level * SIMS) as f64;
            let right = if moves == 0 { [last - start, before] } else { [last, before - start] };
            ensure(shown == right, || format!("{}, present version, {moves} moves: the clocks show {shown:?}, not {right:?}", case.domain))?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- the share of contradicting particles

/// A history of i in which it always takes its first action and sees what is least likely while the episode goes on, the other agent at random.
fn unlikely(physics: &dyn Physics, steps: usize, act: usize) -> Vec<(usize, u32)> {
    let mut now: BTreeMap<u32, f64> = physics.initial().iter().copied().collect();
    let mut line = vec![];
    for _ in 0..steps {
        let mut after: BTreeMap<u32, BTreeMap<u32, f64>> = BTreeMap::new();
        for (&state, &p) in &now {
            for joint in (0..physics.n_actions(1)).map(|other| [act, other]) {
                for t in physics.transition(state, joint).iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)) {
                    for &(seen, q) in physics.observe(t.to, joint, 0).iter().filter(|x| x.1 > 0.0) {
                        *after.entry(seen).or_default().entry(t.to).or_insert(0.0) += p * t.p * q;
                    }
                }
            }
        }
        let share = |states: &BTreeMap<u32, f64>| states.values().sum::<f64>();
        let seen = *after.iter().min_by(|x, y| share(x.1).total_cmp(&share(y.1))).unwrap().0;
        now = after.remove(&seen).unwrap();
        line.push((act, seen));
    }
    line
}

/// `forced_share`. With the choices of the public code it is, after every real step, that of the present version, which compares the whole own
/// history of each particle. For Q with one tree: at the first step with draws that did not fit, their part of all particles. For P always 0.
fn contradicting_shares() -> Check {
    for (domain, level, horizon, old, words) in [
        ("tiger-g99-c99", 2, 3, "--intmcp-variant rejection", "code"),
        ("tiger-g99-c99", 3, 2, "--intmcp-variant rejection", "code"),
        ("uav-u99-t99", 2, 3, "--intmcp-variant rejection --intmcp-end-token", "code,ended=token"),
    ] {
        let physics = make_physics(domain)?;
        let listen = if domain.starts_with("uav") { 4 } else { 0 };
        let line = unlikely(&*physics, 4, listen);
        let mut some = 0;
        for moves in 1..=4 {
            let problem = problem_at(&*physics, level, horizon, &line[..moves]);
            let share = |flags: &str| row(&problem, flags).map(|row| row["forced_share"].as_f64().unwrap());
            let (present, new, of_p) = (share(old)?, share(&format!("--intmcp-nested {words}"))?, share(&format!("--intmcp-nested {P}"))?);
            ensure(present == new, || format!("{domain}, level {level}, {moves} moves: {present} and {new}"))?;
            ensure(of_p == 0.0, || format!("{domain}, {moves} moves: {of_p} for P"))?;
            some += (new > 0.0 && new < 1.0) as usize;
        }
        ensure(some > 0, || format!("{domain}: none or all of the particles contradict the history"))?;
    }
    let physics = make_physics("tiger-g99-c99")?;
    for words in [Q, "code"] {
        let mut live = Live::new(Points::parse(words)?, physics.clone(), 1, SIMS, 3, SEED)?;
        live.search();
        let mut found = false;
        for (a, o) in unlikely(&*physics, 4, 0) {
            live.update(a, o);
            let (misfits, size) = (live.agent.tally.last().unwrap().contradict, live.agent.trees[0].nodes[live.agent.root as usize].size);
            let share = *live.forced_shares.last().unwrap();
            if misfits > 0 {
                ensure(share == misfits as f64 / size as f64 && share < 1.0, || format!("{words}: {share}, but {misfits} of {size}"))?;
                found = true;
                break;
            }
            ensure(share == 0.0, || format!("{words}: {share} without a draw that did not fit"))?;
            live.search();
        }
        ensure(found, || format!("{words}: every draw fitted"))?;
    }
    Ok(())
}

// ---------------------------------------------------------------- episodes

const STEPS: usize = 4;

/// The rows of one episode with nothing on their clocks. The numbers of the episodes lie far from those of the study.
fn episode(domain: &str, horizon: usize, flags: &str, number: i64) -> Result<Vec<J>, String> {
    episode_of(SIMS, domain, horizon, flags, number)
}

fn episode_of(sims: usize, domain: &str, horizon: usize, flags: &str, number: i64) -> Result<Vec<J>, String> {
    belief::reset();
    let flags: Vec<String> = format!("--planner intmcp --budget {sims} {flags}").split_whitespace().map(str::to_string).collect();
    let mut rows = crate::episode::run_episode(domain, 2, horizon, STEPS, &flags, number, None)?;
    for row in &mut rows {
        for name in ["decision_cpu_i", "update_cpu_i", "rss_mb"] {
            if let Some(value) = row.get_mut(name) {
                *value = J::Null;
            }
        }
    }
    Ok(rows)
}

/// Every state that can follow with this text of i's observation (None: with any), and the one observation that has it.
fn follow(physics: &dyn Physics, states: &BTreeSet<u32>, joint: Joint, text: Option<&str>) -> Result<(BTreeSet<u32>, u32), String> {
    let (mut next, mut seen) = (BTreeSet::new(), BTreeSet::new());
    for &state in states {
        for t in physics.transition(state, joint).iter().filter(|t| !physics.terminal(t.to)) {
            for &(o, _) in physics.observe(t.to, joint, 0).iter() {
                if text.is_none_or(|text| physics.obs_value(o).py_str() == text) {
                    next.insert(t.to);
                    seen.insert(o);
                }
            }
        }
    }
    match (seen.len(), seen.first()) {
        (1, Some(&o)) => Ok((next, o)),
        (n, _) => Err(format!("{n} observations for {text:?}")),
    }
}

/// i's history at each decision of an episode, from its rows alone.
fn histories(physics: &dyn Physics, rows: &[J]) -> Result<Vec<Vec<(usize, u32)>>, String> {
    let mut states: BTreeSet<u32> = physics.initial().iter().map(|x| x.0).collect();
    let mut line = vec![];
    if rows[0].get("briefing").is_some() {
        let (next, seen) = follow(physics, &states, [0, 0], None)?;
        states = next;
        line.push((0, seen));
    }
    let mut out = vec![];
    for row in rows.iter().filter(|row| row.get("policy_i").is_some()) {
        out.push(line.clone());
        let Some(text) = row.get("observation_i").and_then(J::as_str) else { continue };
        let joint = [(0, "action_i"), (1, "action_j")].map(|(agent, name)| physics.action_index(agent, row[name].as_str().unwrap()).unwrap());
        let (next, seen) = follow(physics, &states, joint, Some(text))?;
        states = next;
        line.push((joint[0], seen));
    }
    Ok(out)
}

/// An episode of the new version. Each of its decisions is the one that `decide` makes at the same history. With the choices of the public code
/// its rows are those of the present version, field by field; with those of P or Q they are not.
fn episodes_as_single_decisions() -> Check {
    for (domain, horizon, words) in [(TIGER, 3, P), (TIGER, 3, Q), (UAV, 3, P), (UAV, 3, Q_UAV), (NEAR, 4, P), (NEAR, 4, Q)] {
        let physics = make_physics(domain)?;
        let mut decisions = 0;
        for number in 900_001..900_004 {
            let rows = episode(domain, horizon, &format!("--intmcp-nested {words}"), number)?;
            let policies = rows.iter().filter_map(|row| row.get("policy_i"));
            for (line, policy) in histories(&*physics, &rows)?.iter().zip(policies) {
                belief::reset();
                let flags = args(&format!("--planner intmcp --intmcp-nested {words} --budget {SIMS} --seed {number}"));
                let one = whole_decision(problem_at(&*physics, 2, horizon, line), &flags)?;
                ensure(one["policy"] == *policy, || format!("{domain}, {words}, episode {number}, after {} steps: {policy}, alone {}", line.len(), one["policy"]))?;
                decisions += 1;
            }
        }
        ensure(decisions > 3, || format!("{domain}: only {decisions} decisions in three episodes"))?;
    }
    for case in &CASES {
        let (mut others, mut briefings) = (0, 0);
        for number in 900_001..900_007 {
            let old = episode(case.domain, case.horizon, case.old, number)?;
            let new = episode(case.domain, case.horizon, &format!("--intmcp-nested {}", case.code), number)?;
            ensure(old == new, || format!("{}, episode {number}: not the rows of the present version", case.domain))?;
            for words in [P, if case.domain == UAV { Q_UAV } else { Q }] {
                others += (old != episode(case.domain, case.horizon, &format!("--intmcp-nested {words}"), number)?) as usize;
            }
            briefings += old[0].get("briefing").is_some() as usize;
        }
        ensure(others > 0, || format!("{}: P and Q play as the present version", case.domain))?;
        let expected = if case.domain.starts_with("pe") { 6 } else { 0 };
        ensure(briefings == expected, || format!("{}: {briefings} briefings", case.domain))?;
    }
    Ok(())
}

/// The place of a row in its episode.
fn place_of(row: &J) -> &'static str {
    match (row["step"].as_u64().unwrap() as usize, row["status"] == "Active", row.get("policy_i").is_some()) {
        (0, ..) if row.get("briefing").is_some() => "start with a briefing",
        (0, ..) => "start",
        (STEPS, true, true) => "last step",
        (_, true, true) => "step",
        (_, false, true) => "step that ends the game",
        (_, false, false) => "after the end",
        (_, true, false) => "active without a decision",
    }
}

fn fields_of(row: &J) -> Vec<String> {
    row.as_object().unwrap().keys().cloned().collect()
}

/// Holds rows against the fields of the present version at the same place, in their order.
fn same_fields(present: &BTreeMap<&'static str, Vec<String>>, rows: &[J], name: &str) -> Check {
    for row in rows {
        let (place, fields) = (place_of(row), fields_of(row));
        ensure(present.get(place) == Some(&fields), || format!("{name}, {place}: {fields:?}, present version {:?}", present.get(place)))?;
    }
    Ok(())
}

/// The rows of an episode, and its file, have the fields of the present version in the same order, nothing more and nothing less: at the start,
/// at a step, at the last step, at the step that ends the game, after it, and in a game with a lost belief. What was asked for stands in `arm`
/// alone, as it came. A belief is lost when every particle contradicts the history; here one simulation and the sharpest sensors bring that
/// about. In P no such particle can stand; how its lost beliefs end a game is checked by `lost_beliefs`.
fn episode_fields() -> Check {
    let numbers = 900_001..900_009;
    let mut present: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    for case in &CASES {
        for number in numbers.clone() {
            for row in episode(case.domain, case.horizon, case.old, number)? {
                let (place, fields) = (place_of(&row), fields_of(&row));
                let known = present.entry(place).or_insert_with(|| fields.clone());
                ensure(*known == fields, || format!("present version, {place}: {fields:?}, before {known:?}"))?;
            }
        }
    }
    let places: Vec<&str> = present.keys().copied().collect();
    // No game of the present version ends before the last step here; the rows behind such an end are written before any planner is asked (episode.rs).
    ensure(places == ["last step", "start", "start with a briefing", "step", "step that ends the game"], || format!("only {places:?}"))?;
    for case in &CASES {
        for words in [case.code, P, if case.domain == UAV { Q_UAV } else { Q }] {
            for number in numbers.clone() {
                same_fields(&present, &episode(case.domain, case.horizon, &format!("--intmcp-nested {words}"), number)?, words)?;
            }
        }
    }

    let folder = new_folder()?;
    let text = |e: std::io::Error| e.to_string();
    for case in &CASES {
        let mut of_file: Vec<String> = vec![];
        let versions = [case.old.to_string(), format!("--intmcp-nested {}", case.code), format!("--intmcp-nested {P}"), format!("--intmcp-variant nested,{Q}")];
        for (n, flags) in versions.iter().enumerate() {
            let arm = format!("--planner intmcp  --budget {SIMS}  {flags}");
            let out = folder.join(format!("{}_{n}.json", case.domain)).to_str().unwrap().to_string();
            let words = format!("--domain {} --level 2 --horizon {} --steps {STEPS} --episode 900001 --out {out} --arm", case.domain, case.horizon);
            let words: Vec<String> = words.split_whitespace().map(str::to_string).chain([arm.clone()]).collect();
            crate::episode::main(&words)?;
            let file: J = serde_json::from_str(&std::fs::read_to_string(&out).map_err(text)?).map_err(|e| e.to_string())?;
            ensure(file["arm"] == arm.as_str(), || format!("arm {} for {arm:?}", file["arm"]))?;
            let rows = file["rows"].as_array().unwrap();
            same_fields(&present, rows, flags)?;
            let lines = std::fs::read_to_string(format!("{out}.progress.jsonl")).map_err(text)?;
            let lines: Vec<J> = lines.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
            ensure(lines == *rows, || format!("{flags}: the lines written on the way are not the rows of the file"))?;
            if n == 0 {
                of_file = fields_of(&file);
            }
            ensure(fields_of(&file) == of_file, || format!("{flags}: the file has {:?}, present version {of_file:?}", fields_of(&file)))?;
        }
    }
    std::fs::remove_dir_all(&folder).map_err(text)?;

    let domain = "tiger-g99-c99";
    let physics = make_physics(domain)?;
    for flags in ["--intmcp-variant rejection".to_string(), "--intmcp-nested code".to_string(), format!("--intmcp-nested {Q}")] {
        let mut lost = false;
        for number in 900_001..900_601 {
            let rows = episode_of(1, domain, 3, &flags, number)?;
            same_fields(&present, &rows, &flags)?;
            belief::reset();
            let line = histories(&*physics, &rows)?.pop().unwrap();
            let one = whole_decision(problem_at(&*physics, 2, 3, &line), &args(&format!("--planner intmcp {flags} --budget 1 --seed {number}")))?;
            lost = one["forced_share"] == 1.0;
            if lost {
                break;
            }
        }
        ensure(lost, || format!("{flags}: no belief is lost in 600 games"))?;
    }
    Ok(())
}

/// While it lives, a refill of P makes no particle at all.
struct Impatient;

impl Impatient {
    fn new() -> Impatient {
        PATIENCE.with(|p| p.set(Some([0, 0])));
        Impatient
    }
}

impl Drop for Impatient {
    fn drop(&mut self) {
        PATIENCE.with(|p| p.set(None));
    }
}

/// A lost belief of P. In `decide` its row has the fields of a lost belief of IPF + RTS (`rts.rs`) and says what was missing; an episode ends
/// as it does there; `range` stops with an error. With two simulations, the fewest that try
/// an action, and no patience it happens at once; with the usual patience never.
fn lost_beliefs() -> Check {
    for (domain, horizon) in [(TIGER, 3), (UAV, 3), (NEAR, 4)] {
        let physics = make_physics(domain)?;
        let problem = problem(domain, 2, horizon, 2)?;
        let (mut rows, mut games, mut runs) = (0, 0, 0);
        for seed in 0..20 {
            let flags = args(&format!("--planner intmcp --intmcp-nested {P} --budget 2 --seed {seed}"));
            belief::reset();
            let usual = whole_decision(problem.clone(), &flags)?;
            ensure(usual.contains_key("policy") && !usual.contains_key("failure"), || format!("{domain}, seed {seed}: lost with the usual patience"))?;
            let _impatient = Impatient::new();
            belief::reset();
            let row = whole_decision(problem.clone(), &flags)?;
            let sum = |name: &str| -> u64 {
                let one = |v: &J| v.as_u64().unwrap_or_else(|| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).sum());
                one(&row["work"]["last"][name]) + one(&row["work"]["before"][name])
            };
            if row.contains_key("failure") {
                let fields: Vec<&str> = row.keys().map(String::as_str).skip_while(|k| *k != "points").skip(1).collect();
                ensure(fields == ["failure", "loss", "failed_in", "failed_cpu_seconds", "work", "total_cpu_seconds"], || format!("{domain}: a lost belief with {fields:?}"))?;
                ensure(row["failure"] == LOST && row["loss"].is_null() && row["failed_in"] == "updates", || format!("{domain}: another failure"))?;
                ensure(row["failed_cpu_seconds"].as_f64().is_some_and(|s| s >= 0.0), || format!("{domain}: no clock"))?;
                ensure(sum("lost") > 0 && sum("made") == 0 && sum("missing") == sum("asked"), || format!("{domain}: the row counts {}", row["work"]))?;
                rows += 1;
            } else {
                ensure(sum("lost") == 0, || format!("{domain}, seed {seed}: lost without a word"))?;
            }

            let game = episode_of(2, domain, horizon, &format!("--intmcp-nested {P}"), 900_001 + seed)?;
            if let Some(at) = game.iter().position(|row| row.get("collapsed").is_some()) {
                ensure(game[at]["collapsed"] == "update" && game.len() == STEPS + 1 && at < STEPS, || format!("{domain}: another end of the game"))?;
                for row in &game[at + 1..] {
                    ensure(fields_of(row) == ["step", "status", "reward_i", "cum_reward_i"] && row["status"] == "Collapsed", || format!("{domain}: {:?} after a lost belief", fields_of(row)))?;
                }
                games += 1;
            }

            // In four steps of NEAR nobody sees anything new; in six of the study's own game the chaser loses its belief about every fourth time.
            let (game, who, steps) = if domain == NEAR { (make_physics("pe-r2-c26")?, CHASER, 6) } else { (physics.clone(), 0, horizon) };
            match super::sample_run(&game, who, steps, 2, seed) {
                Ok(_) => {}
                Err(text) if text.contains("is lost") => runs += 1,
                Err(text) => return Err(text),
            }
        }
        ensure(rows > 0 && games > 0 && runs > 0, || format!("{domain}: lost in {rows} rows, {games} games, {runs} sample runs"))?;
    }
    Ok(())
}

pub const CHECKS: &[(&str, fn() -> Check)] = &[
    ("rows_side_by_side", rows_side_by_side),
    ("measured_only_when_asked", measured_only_when_asked),
    ("words_stand_once_and_alone", words_stand_once_and_alone),
    ("batch_as_decide", batch_as_decide),
    ("clocks_count_the_same_work", clocks_count_the_same_work),
    ("contradicting_shares", contradicting_shares),
    ("episodes_as_single_decisions", episodes_as_single_decisions),
    ("episode_fields", episode_fields),
    ("lost_beliefs", lost_beliefs),
];
