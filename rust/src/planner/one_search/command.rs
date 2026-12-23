//! The row of `decide --planner one-search`.
//!
//! - `--budget N`: stop after the first round at which the work (`Counts::work`) reaches N, and return the leader with its certified regret.
//! - `--marks N,N,...`: note in one run what a run with each of these budgets would return, for the budgets that the work reaches.
//! - `--trace`: one line for the state before the first round and after every round, so that one run holds the whole curve.
//! - `--again`: after a proven decision everything but the physics and the tables over physical states is forgotten, and the same decision is made
//!   once more, as a later decision with the same tables would be. It has to come out the same, with no product for tables.
//! - `--top pair|upper|both`, `--inside RULE,...` (levels 1, 2, ...; also `threat`), `--half`, `--own-first`, `--branch`, `--settle`, `--eager`, `--no-share`, `--shared`, `--no-merge`,
//!   `--reuse`, `--proven`, `--single`, `--joint`, `--open-past`, `--set`: see `Config`.
//! - `--from-start`: the search begins at the start of the game and also does the work of agent i's own updates; `past_products` and
//!   `past_work` are the parts done before the first round of the decision.
//! - `--limit N`, `--memory-kib N` (or `--memory N`): give the decision up, anywhere inside a search, when the work and the making of the tables together reach N
//!   products, or the process this size. The row then says `proven: false` and holds the counts and the certified regret reached, null if the
//!   decision itself had not begun.
//! - `--replay search|exact|both`: the sets of best actions behind agent i's own updates come from this search (the default) or from the exact
//!   solver; with `both` the two beliefs must be the same to the last bit. This work is in no count of the decision.
//! - `--proof FILE`, for one problem and with `--from-start`: afterwards the proof of the decision is written there (`proof.rs`). It changes nothing in
//!   the row. Without a proven decision there is no file, and a line on the error stream says so.
//! - `--sizes`: what the searches hold at the end, and the memory of the process then and at its largest.
//! - `--batch`: the decision by whole models, in rounds (`batch.rs`): the method, `--threshold N` with N = 4. Another form is named by `--likeliest`, by
//!   `--share N` (the search by width, `Config::part` = 1/N; with it `--paid` and `--on-the-way`), by `--every-level`, or by a control: `--settle`,
//!   `--settle-late`, and this with `--look-again` or `--look-again --one-by-one`. `--last N`: models of level 1 are looked up and solved by `LevelOne`, which
//!   works out the last N of their steps once for all of them (not with `--no-share` and `--shared`). Of the switches above all go with `--batch` that name no
//!   other search; `--proof` not with `--every-level`. The search is given up as soon as its work reaches the budget or a cap, anywhere inside a round, and
//!   what it returns then is the answer of the last pass. `--trace`: one line for the end of every round, with the interval
//!   of each action's value, the models solved on the way, and how the batch was chosen. `--widths`: the largest width of every model that was open in a
//!   round.
//! - `--game`, with `--batch`: a whole game. Agent i decides at every belief from the start of the recorded history to its end and makes every update of
//!   its belief itself. The tables are made once, and a model that has been solved stays solved. The row holds the numbers of the whole game, and `game`
//!   for each decision the same numbers, of this decision and of the update before it alone, and its verdict; only `everything_so_far` and
//!   `models_settled_so_far` are from the start of the game on.
//!   `--limit` and `--memory-kib` are for the whole game; the decision that they stop is the last one in `game`, not proven.
//! - `--known FILE`: the beliefs that must not be run; the command refuses them, and a whole game if any of its beliefs is one. Only `--registered` lifts
//!   this.
//! - `--clock`: CPU seconds in the row and in the trace. Without it no clock is read.

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::rc::Rc;

use serde_json::{json, Map, Value as J};

use super::batch::{Decided, Standing};
use super::proof::Own;
use super::{bits, replayed, Cap, Config, Counts, Minds, Order, Tree, Verdict, LEVELS};
use crate::belief::{self, Error, Model};
use crate::exact::{self, Exact};
use crate::physics::Physics;
use crate::planner::level_one;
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

/// Agent i's nested belief after `history` with the exact solver's sets of best actions, the check of `replayed`.
pub fn replayed_exactly(physics: &Rc<dyn Physics>, level: usize, horizon: usize, history: &[(usize, u32)]) -> Result<Rc<Model>, Error> {
    let mut exact = Exact::new(physics.clone(), horizon, GAMMA, exact::REFERENCE_BRANCHES, usize::MAX);
    history.iter().try_fold(exact::build(physics, level), |model, &(a, o)| belief::advance(&mut exact, &model, a, o, Some(false)))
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
    (c.settle_first, c.merge, c.eager) = (args.has("settle"), !args.has("no-merge"), args.has("eager"));
    (c.joint, c.open_past, c.shared) = (args.has("joint"), args.has("open-past"), args.has("shared"));
    (c.batch, c.every_level, c.settle_late) = (args.has("batch"), args.has("every-level"), args.has("settle-late"));
    (c.look_again, c.one_by_one) = (args.has("look-again"), args.has("one-by-one"));
    c.record = c.batch && (args.has("trace") || args.has("widths"));
    c.last = numbers(args, "last")?.pop().map(|last| last as usize);
    (c.on_the_way, c.paid, c.likeliest) = (args.has("on-the-way"), args.has("paid"), args.has("likeliest"));
    if let Some(share) = numbers(args, "share")?.pop() {
        if share < 2 {
            return Err("--share N, the part 1/N of the open widths, needs an N from 2 on".into());
        }
        c.part = 1.0 / share as f64;
    }
    if let Some(part) = numbers(args, "threshold")?.pop() {
        if part < 2 {
            return Err("--threshold N, by which a probability is divided from round to round, needs an N from 2 on".into());
        }
        c.threshold = Some(part as u32);
    } else if c.batch && !["settle", "settle-late", "every-level", "on-the-way", "paid", "share", "widths", "likeliest"].iter().any(|flag| args.has(flag)) {
        c.threshold = Some(4);
    }
    if c.shared && !c.share {
        return Err("--shared needs the shared graph of level-1 beliefs".into());
    }
    let others = ["top", "inside", "half", "own-first", "branch", "eager", "no-merge", "reuse", "proven", "single", "joint", "open-past", "sizes"];
    if let Some(flag) = others.iter().find(|flag| c.batch && args.has(flag)) {
        return Err(format!("--{flag} does not go with --batch"));
    }
    if !c.batch && (c.every_level || c.settle_late || c.last.is_some() || ["widths", "on-the-way", "paid", "share", "likeliest", "threshold"].iter().any(|flag| args.has(flag))) {
        return Err("--every-level, --settle-late, --last, --share, --paid, --on-the-way, --likeliest, --threshold and --widths need --batch".into());
    }
    let batches = ["settle", "settle-late", "every-level", "on-the-way", "paid", "share", "widths"];
    if let Some(flag) = batches.iter().find(|flag| (c.likeliest || c.threshold.is_some()) && args.has(flag)) {
        return Err(format!("--{flag} does not go with --likeliest and --threshold"));
    }
    if c.likeliest && c.threshold.is_some() {
        return Err("only one of --likeliest and --threshold".into());
    }
    if args.has("game") && !c.batch {
        return Err("--game needs --batch".into());
    }
    if let Some(flag) = ["again", "from-start", "proof", "budget", "marks", "trace", "widths"].iter().find(|flag| args.has("game") && args.has(flag)) {
        return Err(format!("--{flag} does not go with --game"));
    }
    if c.last.is_some() && (c.shared || !c.share) {
        return Err("--last goes with none of --shared and --no-share".into());
    }
    if c.every_level && args.has("proof") {
        return Err("--proof does not go with --every-level".into());
    }
    if args.has("proof") {
        // The mass of every history is asked for afterwards.
        c.hold = usize::MAX;
    }
    if (c.look_again && !c.settle_late) || (c.one_by_one && !c.look_again) {
        return Err("--look-again goes with --settle-late, and --one-by-one with both".into());
    }
    if [c.settle_first, c.settle_late, c.every_level].iter().filter(|&&x| x).count() > 1 {
        return Err("only one of --settle, --settle-late and --every-level".into());
    }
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
    let kinds: [(&str, &[u64; LEVELS]); 16] = [
        ("rows", &c.rows),
        ("updates", &c.updates),
        ("vectors", &c.vectors),
        ("lookups", &c.lookups),
        ("reads", &c.reads),
        ("scaled", &c.scaled),
        ("equal", &c.equal),
        ("opened", &c.opened),
        ("histories", &c.nodes),
        ("rounds", &c.rounds),
        ("models_met", &c.met),
        ("models_looked_at", &c.looked),
        ("models_by_tables", &c.by_tables),
        ("models_worked_on", &c.worked),
        ("models_settled", &c.settled),
        ("models_settled_by_others", &c.by_others),
    ];
    let mut out = Map::new();
    out.insert("work".into(), J::from(c.work()));
    out.insert("products".into(), J::from(c.products()));
    // What the searches read to choose, to sum up, to compare and to renew their plans, as far as it is no part of a product: no work.
    out.insert("bookkeeping".into(), J::from(c.all() - c.work()));
    for (kind, by_level) in kinds {
        out.insert(kind.into(), J::from(by_level[1..=level].to_vec()));
    }
    out
}

impl Minds {
    /// The models of the other agent that are not settled at the end: their number, and by step of agent i's lower policy the probability
    /// that the other agent then has one of them. "free" are those that may still take every action.
    fn left_open(&self, t: &Tree, leader: usize) -> J {
        let all = (1 << self.side[1 - t.agent].n) - 1;
        let models = self.items.iter().filter(|x| x.level + 1 == t.level && x.agent != t.agent && !x.done);
        let (open, free) = models.fold((0, 0), |(open, free), x| (open + 1, free + (x.possible == all) as u64));
        let mut by_step = vec![[0.0; 2]; self.horizon];
        let whole = self.reach(t).1;
        let mut found = |r: usize, item: u32, mass: f64| {
            let item = &self.items[item as usize];
            if !item.done {
                // What is open at one step stays open at all later ones.
                for later in &mut by_step[self.horizon - r..] {
                    later[0] += mass / whole;
                    later[1] += if item.possible == all { mass / whole } else { 0.0 };
                }
            }
        };
        // Of mass that waits in the past at most what the agent's observations since can leave of it.
        t.past.waiting().for_each(|late| found(self.horizon, late.item, late.ends[1]));
        for (n, _, weight) in Self::plan(t, leader, false, 1.0) {
            let node = &t.nodes[n as usize];
            node.entries.iter().for_each(|entry| found(node.r, entry.item, weight * entry.mass.iter().map(|x| x.1).sum::<f64>()));
        }
        let column = |k: usize| by_step.iter().map(|x| x[k]).collect::<Vec<f64>>();
        json!({"models": open, "free_models": free, "probability_by_step": column(0), "free_probability_by_step": column(1)})
    }
}

/// All options of the command.
pub(super) const OPTIONS: [&str; 45] = [
    "again", "batch", "branch", "budget", "clock", "eager", "every-level", "from-start", "game", "half", "inside", "joint", "known", "last", "likeliest",
    "limit", "look-again", "marks", "memory", "memory-kib", "no-merge", "no-share", "on-the-way", "one-by-one", "open-past", "out", "own-first", "paid", "proof",
    "proven", "registered", "replay", "reuse", "set", "settings", "settle", "settle-late", "share", "shared", "single", "sizes", "threshold", "top", "trace",
    "widths",
];

/// `ipomcp one-search PROBLEM.json ... [--out FILE.jsonl]` with the flags of `decide`: one row for each file, whose domain may also be a
/// variant of `variants.rs`. A problem that fails gives a row with its error, and the next one runs. With `--settings " FLAGS;FLAGS;..."`
/// each problem is decided once for each group of flags, every time from nothing, and the row names the group. An option that the command does not know is
/// refused, since the row would be of another run than the one that was asked for.
pub fn main(argv: &[String]) -> Result<(), String> {
    let args = Args::parse(argv);
    let within = args.get("settings").unwrap_or_default().replace(';', " ");
    let within = Args::parse(&within.split_whitespace().map(String::from).collect::<Vec<_>>());
    if let Some(name) = args.names().chain(within.names()).find(|name| !OPTIONS.contains(name)) {
        return Err(format!("unknown option --{name}"));
    }
    // If any of the groups is a whole game, all beliefs that it decides at are looked up in the list.
    let game = args.has("game") || within.has("game");
    let run = || -> Result<(), String> {
        let mut out: Box<dyn Write> = match args.get("out") {
            Some(path) => Box::new(OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("{path}: {e}"))?),
            None => Box::new(std::io::stdout()),
        };
        let settings: Vec<Option<&str>> = args.get("settings").map_or(vec![None], |text| text.split(';').map(Some).collect());
        if args.has("proof") && (args.words.len() > 1 || args.has("settings")) {
            return Err("--proof FILE is for one decision".into());
        }
        for path in &args.words {
            belief::reset();
            let stem = Path::new(path).file_stem().map(|x| x.to_string_lossy().into_owned());
            let start = super::super::variants::load(Path::new(path)).and_then(|problem| Ok((Start::new(&problem, &args, game)?, problem)));
            for &setting in &settings {
                let words = setting.map(|text| argv.iter().cloned().chain(text.split_whitespace().map(String::from)).collect::<Vec<_>>());
                let args = words.map_or_else(|| Args::parse(argv), |words| Args::parse(&words));
                let row = start.as_ref().map_err(String::clone).and_then(|(start, problem)| search(problem, start, &args));
                let mut row = row.unwrap_or_else(|error| Map::from_iter([("error".to_string(), J::from(error))]));
                if args.has("sizes") {
                    row.insert("peak_kib".into(), J::from(peak_kib()));
                }
                row.insert("problem".into(), J::from(stem.clone()));
                row.insert("setting".into(), J::from(setting));
                writeln!(out, "{}", J::Object(row)).and_then(|_| out.flush()).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    };
    if args.has("batch") && args.str_or("replay", "search") == "search" {
        // In the thread of the program itself, as every other command: another one asks the system for its memory page by page.
        return run();
    }
    // Exact replays and the search without `--batch` recurse as deep as the horizon times the level.
    std::thread::scope(|scope| std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, run).expect("a thread").join())
        .map_err(|_| "a decision panicked".to_string())?
}

pub fn decide(problem: &Problem, args: &Args) -> Result<Map<String, J>, String> {
    let clock = args.has("clock");
    let started = if clock { cpu_seconds() } else { 0.0 };
    let start = Start::new(problem, args, args.has("game"))?;
    let replayed = if clock { cpu_seconds() - started } else { 0.0 };
    let mut row = search(problem, &start, args)?;
    if clock {
        row.insert("history_cpu_seconds".into(), J::from(replayed));
    }
    Ok(row)
}

/// Agent i's exact belief at the decision, if it may be run, whose sets of best actions made it, and the work behind that.
struct Start {
    model: Rc<Model>,
    replay: String,
    work: u64,
}

impl Start {
    fn new(problem: &Problem, args: &Args, game: bool) -> Result<Start, String> {
        let (physics, level, horizon, history) = (&problem.physics, problem.level, problem.horizon, &problem.history);
        let replay = args.str_or("replay", "search").to_string();
        let failed = |e: Error| format!("unfinished in the replay: {e}");
        let (model, work) = match replay.as_str() {
            "exact" => (replayed_exactly(physics, level, horizon, history).map_err(failed)?, 0),
            "search" | "both" => {
                let (model, counts) = replayed(physics, level, horizon, GAMMA, history, cap(args)?, args.has("batch")).map_err(failed)?;
                (model, counts.work())
            }
            _ => return Err(format!("--replay is search, exact or both, not {replay:?}")),
        };
        if replay == "both" {
            // One object per content: the same atoms in the same order, every probability to the last bit.
            let exact = replayed_exactly(physics, level, horizon, history).map_err(failed)?;
            if exact.cid != model.cid {
                return Err("the two replays of the history lead to different beliefs".into());
            }
        }
        let digest = belief::digest_of(model.belief.as_ref().ok_or("a level-0 agent decides nothing")?);
        if problem.json["digest"].as_str() != Some(&*digest) {
            return Err(format!("the history leads to the belief {digest}, not to the problem's"));
        }
        if !args.has("registered") {
            let path = args.get("known").ok_or("--known FILE is required: the list of beliefs that must not be run")?;
            let known = known_digests(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)?;
            refuse_known(&digest, &known)?;
            // A whole game decides at all its beliefs.
            for steps in 0..if game { history.len() } else { 0 } {
                let before = replayed(physics, level, horizon, GAMMA, &history[..steps], Cap::NONE, true).map_err(failed)?.0;
                refuse_known(&belief::digest_of(before.belief.as_ref().unwrap()), &known).map_err(|e| format!("{e}, after {steps} steps of the game"))?;
            }
        }
        Ok(Start { model, replay, work })
    }
}

/// The largest size that the process has had.
fn peak_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status.lines().find_map(|line| line.strip_prefix("VmHWM:")?.split_whitespace().next()?.parse().ok()).unwrap_or(0)
}

/// `--limit`, and `--memory-kib` or `--memory`, as `search` calls it.
fn cap(args: &Args) -> Result<Cap, String> {
    let one = |flag: &str| Ok::<u64, String>(numbers(args, flag)?.pop().unwrap_or(u64::MAX));
    Ok(Cap { products: one("limit")?, memory_kib: one("memory-kib")?.min(one("memory")?) })
}

fn search(problem: &Problem, start: &Start, args: &Args) -> Result<Map<String, J>, String> {
    let config = config(args)?;
    if args.has("proof") && (!args.has("from-start") || config.joint || args.has("again") || args.has("clock")) {
        return Err("--proof needs --from-start and goes with none of --joint, --again and --clock".into());
    }
    let budget = numbers(args, "budget")?.pop().unwrap_or(u64::MAX);
    let mut row = row_head(problem, "one-search", if budget == u64::MAX { -1 } else { budget as i64 }, 0, 0, 0);
    let inside: Vec<&str> = config.inside[1..problem.level.max(2)].iter().map(|&o| name(o)).collect();
    row.insert(
        "options".into(),
        json!({"top": name(config.top), "inside": inside, "half": config.half, "own_first": config.own_first, "branch": config.branch,
               "settle": config.settle_first, "eager": config.eager, "share": config.share, "shared": config.shared, "merge": config.merge, "reuse": config.reuse, "proven": config.proven,
               "single": config.single, "joint": config.joint, "open_past": config.open_past, "set": config.set}),
    );
    if config.batch {
        row.insert(
            "options".into(),
            json!({"batch": true, "settle": config.settle_first, "settle_late": config.settle_late, "every_level": config.every_level, "last": config.last, "part": config.part, "paid": config.paid, "on_the_way": config.on_the_way, "likeliest": config.likeliest, "threshold": config.threshold,
                   "share": config.share, "shared": config.shared, "set": config.set}),
        );
        if config.look_again {
            row["options"]["look_again"] = json!({"one_by_one": config.one_by_one});
        }
    }
    row.insert("replay".into(), J::from(start.replay.as_str()));
    row.insert("replay_work".into(), J::from(start.work));
    let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, config);
    minds.cap = cap(args)?;
    if args.has("game") {
        row.extend(game(&mut minds, problem, args.has("clock"))?);
        return Ok(row);
    }
    let first = decision(&mut minds, problem, &start.model, args, budget)?;
    if args.has("again") && first["proven"] == true {
        // It has no limits of its own: it does what the first one did within them. As it begins with all that the first one has made, a limit could
        // stop it all the same, before it has done as much.
        let mut later = minds.later(&problem.physics);
        later.cap = Cap::NONE;
        let again = decision(&mut later, problem, &start.model, args, budget)?;
        let made = |key: &str| matches!(key, "table_products" | "made" | "everything" | "level_one" | "cpu_seconds" | "marks" | "trace");
        let own = |row: &Map<String, J>| row.iter().filter(|x| !made(x.0)).map(|x| x.1.clone()).collect::<Vec<J>>();
        if own(&again) != own(&first) || again["table_products"] != json!([0, 0]) || again.get("made").is_some_and(|made| *made != 0) {
            return Err("the same decision came out in another way with the tables of the first".into());
        }
        row.insert("again".into(), J::Object(again));
    }
    row.extend(first);
    Ok(row)
}

/// `--game`: the numbers of a whole game, and for each decision what it and the update before it have added to them.
fn game(minds: &mut Minds, problem: &Problem, clock: bool) -> Result<Map<String, J>, String> {
    let (physics, level) = (&problem.physics, problem.level);
    minds.batch.clock = if clock { Some(cpu_seconds) } else { None };
    let (tables, looked_up) = (minds.table_products(), minds.looked_up());
    let begun = Decided { standing: None, counts: Counts::default(), made: minds.made(), clock: minds.batch.clock.map(|read| read()) };
    let mut decided = Vec::new();
    let stopped = match minds.play(&exact::build(physics, level), &problem.history, &mut decided) {
        Ok(()) => None,
        Err(Error::Budget(what)) => Some(what),
        Err(e) => return Err(e.to_string()),
    };
    let between = |before: &Decided, now: &Decided| {
        let (counted, made) = (now.counts.since(&before.counts), now.made - before.made);
        let mut line = counts(&counted, level);
        line.insert("made".into(), J::from(made));
        line.insert("everything".into(), J::from(counted.all() + made));
        if let (Some(before), Some(now)) = (before.clock, now.clock) {
            line.insert("cpu_seconds".into(), J::from(now - before));
        }
        line
    };
    let names = |set: u32| J::from(bits(set).map(|a| physics.action_name(0, a)).collect::<Vec<_>>());
    let mut row = between(&begun, decided.last().expect("a decision at the start"));
    row.insert("proven".into(), J::Bool(stopped.is_none()));
    row.insert("end".into(), J::from(stopped.as_ref().map_or("game".into(), |what| format!("unfinished: {what}"))));
    row.insert("stopped_by".into(), J::from(stopped.as_ref().and_then(|what| what.split(',').next())));
    let now = minds.table_products();
    row.insert("table_products".into(), J::from([0, 1].map(|k| now[k] - tables[k]).to_vec()));
    if minds.config.last.is_some() {
        row.insert("level_one".into(), looked_up_since(&looked_up, &minds.looked_up()));
    }
    let lines = decided.iter().enumerate().map(|(t, now)| {
        let mut line = between(if t == 0 { &begun } else { &decided[t - 1] }, now);
        let verdict = now.standing.map_or(Verdict { possible: (1 << physics.n_actions(0)) - 1, certain: 0 }, |s| s.verdict);
        line.insert("proven".into(), J::Bool(stopped.is_none() || t + 1 < decided.len()));
        line.insert("returned_action".into(), now.standing.map_or(J::Null, |s| J::from(physics.action_name(0, s.leader))));
        line.insert("best_actions".into(), names(verdict.certain));
        line.insert("possible_actions".into(), names(verdict.possible));
        line.insert("models_settled_so_far".into(), J::from(now.counts.settled[1..=level].to_vec()));
        line.insert("everything_so_far".into(), J::from(now.counts.all() + now.made - begun.made));
        J::Object(line)
    });
    row.insert("game".into(), lines.collect());
    Ok(row)
}

/// The numbers behind a flag, separated by commas; none without the flag.
fn numbers(args: &Args, flag: &str) -> Result<Vec<u64>, String> {
    let Some(text) = args.get(flag) else { return Ok(Vec::new()) };
    text.split(',').map(|x| x.parse::<u64>().map_err(|_| format!("bad --{flag} {text}"))).collect()
}

/// The same for `--batch`.
fn in_batches(minds: &mut Minds, problem: &Problem, model: &Model, args: &Args, budget: u64) -> Result<Map<String, J>, String> {
    let (physics, from_start) = (&problem.physics, args.has("from-start"));
    let mut marks = numbers(args, "marks")?;
    marks.sort_unstable();
    let clock: Option<fn() -> f64> = if args.has("clock") { Some(cpu_seconds) } else { None };
    let now = || clock.map(|read| read());
    let started = now();
    let (tables, made, looked_up) = (minds.table_products(), minds.made(), minds.looked_up());
    (minds.batch.marks, minds.batch.clock) = (marks.clone(), clock);
    minds.batch.budget = if budget == u64::MAX { None } else { Some(budget) };
    let decided = if from_start { minds.decide_in_batches(&exact::build(physics, problem.level), &problem.history) } else { minds.decide_in_batches(model, &[]) };
    let ended = now();
    let names = |set: u32| J::from(bits(set).map(|a| physics.action_name(0, a)).collect::<Vec<_>>());
    let state = |counted: &Counts, made_now: u64, standing: Option<Standing>, read: Option<f64>| {
        let mut line = Map::new();
        line.insert("returned_action".into(), standing.map_or(J::Null, |s| J::from(physics.action_name(0, s.leader))));
        line.insert("regret".into(), standing.map_or(J::Null, |s| J::from(s.loss)));
        line.extend(counts(counted, problem.level));
        // What was made from the physics alone, which a later decision finds; with it, everything that is counted.
        line.insert("made".into(), J::from(made_now - made));
        line.insert("everything".into(), J::from(counted.all() + made_now - made));
        if let (Some(read), Some(started)) = (read, started) {
            line.insert("cpu_seconds".into(), J::from(read - started));
        }
        line
    };
    let standing = minds.batch.standing;
    // As the command `search` names it.
    let stopped = match &decided {
        Err(Error::Budget(what)) => J::from(what.split(',').next().unwrap()),
        _ => J::Null,
    };
    let end = match decided {
        Ok(v) if v.certain == v.possible => "set".to_string(),
        Ok(_) => "decision".to_string(),
        Err(Error::Budget(what)) if standing.is_none() => format!("unfinished before the decision: {what}"),
        Err(Error::Budget(what)) => format!("unfinished: {what}"),
        Err(e) => return Err(e.to_string()),
    };
    let mut row = state(&minds.counts, minds.made(), standing, ended);
    let now = minds.table_products();
    let verdict = standing.map_or(Verdict { possible: (1 << physics.n_actions(0)) - 1, certain: 0 }, |s| s.verdict);
    row.insert("proven".into(), J::Bool(!end.starts_with("unfinished")));
    row.insert("end".into(), J::from(end));
    row.insert("stopped_by".into(), stopped);
    row.insert("best_actions".into(), names(verdict.certain));
    row.insert("possible_actions".into(), names(verdict.possible));
    row.insert("loss".into(), standing.map_or(J::Null, |s| loss(&**physics, &[(s.leader, 1.0)], &problem.q)));
    row.insert("table_products".into(), J::from([0, 1].map(|k| now[k] - tables[k]).to_vec()));
    if minds.config.last.is_some() {
        row.insert("level_one".into(), looked_up_since(&looked_up, &minds.looked_up()));
    }
    let open = minds.items.iter().filter(|x| x.level + 1 == problem.level && !x.done).count();
    row.insert("open_at_the_end".into(), if row["proven"] == true { json!({"models": open}) } else { J::Null });
    if from_start {
        row.insert("past_products".into(), J::from(minds.batch.past.0));
        row.insert("past_work".into(), J::from(minds.batch.past.1));
    }
    if args.has("trace") {
        let rounds = minds.batch.rounds.iter().map(|round| {
            let mut line = state(&round.counts, round.made, Some(round.standing), round.clock);
            line.insert("values".into(), J::Object(round.values.iter().enumerate().map(|(a, v)| (physics.action_name(0, a).to_string(), json!([v.0, v.1]))).collect()));
            line.insert("on_the_way".into(), J::from(round.on_the_way));
            if let Some(likely) = round.likely {
                line.insert("threshold".into(), J::from(likely));
            }
            if let Some(b) = &round.batch {
                let batch = json!({"gap": b.gap, "room": b.room, "own": b.own, "open": b.open, "level": b.level, "narrowest": b.narrowest, "few": b.few, "solved": b.solved, "models": b.models});
                line.insert("batch".into(), batch);
            }
            J::Object(line)
        });
        row.insert("trace".into(), rounds.collect());
    }
    if args.has("widths") {
        let mut widest: Vec<f64> = minds.batch.widest.values().copied().collect();
        widest.sort_by(|p, q| q.partial_cmp(p).unwrap());
        row.insert("widths".into(), J::from(widest));
    }
    if !marks.is_empty() {
        let marked = minds.batch.marked.iter().map(|m| {
            let mut line = state(&m.counts, m.made, m.standing, m.clock);
            line.insert("mark".into(), J::from(m.mark));
            J::Object(line)
        });
        row.insert("marks".into(), marked.collect());
    }
    if let Some(path) = args.get("proof") {
        write_proof(minds, Own::Pass, problem, standing.filter(|_| row["proven"] == true).map(|s| s.leader), path)?;
    }
    Ok(row)
}

/// What `LevelOne` has counted between two moments: what it made once, the reading, which is part of the counts of level 1 as well, and some numbers.
fn looked_up_since(before: &[(level_one::Counts, u64); 2], now: &[(level_one::Counts, u64); 2]) -> J {
    let of = |number: fn(&level_one::Counts) -> u64| [0, 1].map(|k| number(&now[k].0) - number(&before[k].0)).iter().sum::<u64>();
    json!({"made": of(|c| c.making()), "same": of(|c| c.same), "law": of(|c| c.law), "upper": of(|c| c.upper), "lower": of(|c| c.lower), "vectors": of(|c| c.vectors),
           "compared": of(|c| c.compared), "products": of(|c| c.products), "lookups": of(|c| c.lookups), "reads": of(|c| c.reads), "looked_at": of(|c| c.looked),
           "solved": of(|c| c.solved), "solved_apart": now[0].1 + now[1].1 - before[0].1 - before[1].1, "beliefs": of(|c| c.beliefs), "nodes": of(|c| c.nodes),
           "followed": of(|c| c.followed), "told": of(|c| c.told), "vectors_kept": of(|c| c.kept)})
}

/// `--proof`, when the row is complete: what follows is in none of its counts.
fn write_proof(minds: &mut Minds, own: Own, problem: &Problem, proven: Option<usize>, path: &str) -> Result<(), String> {
    let domain = problem.json["domain"].as_str().ok_or("a problem without a domain")?;
    let text = match proven {
        Some(action) => minds.proof(own, &exact::build(&problem.physics, problem.level), &problem.history, action, &*problem.physics, domain).map_err(|e| e.to_string()),
        None => Err("the decision is not proven".to_string()),
    };
    match text {
        Ok(text) => std::fs::write(path, text).map_err(|e| format!("{path}: {e}"))?,
        Err(why) => eprintln!("no proof in {path}: {why}"),
    }
    Ok(())
}

/// One decision and its counts.
fn decision(minds: &mut Minds, problem: &Problem, model: &Model, args: &Args, budget: u64) -> Result<Map<String, J>, String> {
    if minds.config.batch {
        return in_batches(minds, problem, model, args, budget);
    }
    let (clock, tracing, from_start) = (args.has("clock"), args.has("trace"), args.has("from-start"));
    let mut marks = numbers(args, "marks")?;
    marks.sort_unstable();
    let started = if clock { cpu_seconds() } else { 0.0 };
    let tables = minds.table_products();
    let held = if args.has("sizes") { super::resident_kib() } else { 0 };
    let action = |a: usize| problem.physics.action_name(0, a);
    let names = |set: u32| J::from(bits(set).map(action).collect::<Vec<_>>());
    let tree = if from_start { minds.root_since(&exact::build(&problem.physics, problem.level), &problem.history) } else { minds.root_of(model) };
    let mut tree = match tree {
        Ok(tree) => tree,
        Err(Error::Budget(what)) => {
            // Given up while the models of the belief or of the past were settled: nothing is known about the decision.
            let mut row = counts(&minds.counts, problem.level);
            let made = minds.table_products();
            for key in ["returned_action", "regret", "loss", "open_at_the_end"] {
                row.insert(key.into(), J::Null);
            }
            row.insert("proven".into(), J::Bool(false));
            row.insert("end".into(), J::from(format!("unfinished before the decision: {what}")));
            row.insert("best_actions".into(), names(0));
            row.insert("possible_actions".into(), names((1 << problem.physics.n_actions(0)) - 1));
            row.insert("table_products".into(), J::from([0, 1].map(|k| made[k] - tables[k]).to_vec()));
            if clock {
                row.insert("cpu_seconds".into(), J::from(cpu_seconds() - started));
            }
            return Ok(row);
        }
        Err(e) => return Err(e.to_string()),
    };
    let past = (minds.counts.products(), minds.counts.work());
    let state = |minds: &Minds, (leader, regret): (usize, f64)| {
        let mut line = Map::new();
        line.insert("returned_action".into(), J::from(action(leader)));
        line.insert("regret".into(), J::from(regret));
        line.extend(counts(&minds.counts, problem.level));
        if clock {
            line.insert("cpu_seconds".into(), J::from(cpu_seconds() - started));
        }
        line
    };
    let (mut trace, mut marked, mut reached) = (Vec::new(), Vec::new(), 0);
    let finished = minds.run(&mut tree, budget, |minds, tree| {
        if tracing {
            let standing = minds.standing(tree);
            trace.push(J::Object(state(minds, standing)));
        }
        while marks.get(reached).is_some_and(|&mark| minds.counts.work() >= mark) {
            let standing = minds.standing(tree);
            let mut line = state(minds, standing);
            line.insert("mark".into(), J::from(marks[reached]));
            marked.push(J::Object(line));
            reached += 1;
        }
    });
    // Given up at the cap: what was proven before the last step stays proven.
    let end = match finished {
        Ok(true) if tree.verdict.certain == tree.verdict.possible => "set".to_string(),
        Ok(true) => "decision".to_string(),
        Ok(false) => "unfinished: budget".to_string(),
        Err(Error::Budget(what)) => format!("unfinished: {what}"),
        Err(e) => return Err(e.to_string()),
    };
    let standing = minds.last_standing(&mut tree);
    let (leader, mut row) = (standing.0, state(minds, standing));
    let proven = !end.starts_with("unfinished");
    row.insert("proven".into(), J::Bool(proven));
    row.insert("end".into(), J::from(end));
    row.insert("best_actions".into(), names(tree.verdict.certain));
    row.insert("possible_actions".into(), names(tree.verdict.possible));
    row.insert("loss".into(), loss(&*problem.physics, &[(leader, 1.0)], &problem.q));
    let made = minds.table_products();
    row.insert("table_products".into(), J::from([0, 1].map(|k| made[k] - tables[k]).to_vec()));
    if minds.config.shared {
        // A part of the work with a column of its own.
        let kept = [0, 1].map(|k| minds.floor[k].solved());
        row.insert("sharing".into(), json!({"models_kept": kept, "products": minds.counts.plans[1], "lookups": minds.counts.asked[1]}));
    }
    // A search that was given up may have stopped in the middle of a step: then only what was proven before it is told, the leader, its regret
    // and the two sets above.
    row.insert("open_at_the_end".into(), if proven { minds.left_open(&tree, leader) } else { J::Null });
    if from_start {
        row.insert("past_products".into(), J::from(past.0));
        row.insert("past_work".into(), J::from(past.1));
    }
    if args.has("sizes") {
        let trees = minds.items.iter().filter_map(|x| if let super::Kind::Tree(Some(t)) = &x.kind { Some(Minds::sizes(t)) } else { None });
        let trees = trees.fold([0; 5], |sum, x| [0, 1, 2, 3, 4].map(|k| sum[k] + x[k]));
        row.insert("sizes".into(), json!({"own": Minds::sizes(&tree), "models_above_1": trees, "level_1": [minds.floor[0].sizes(), minds.floor[1].sizes()], "items": minds.items.len()}));
        row.insert("resident_kib_before".into(), J::from(held));
        row.insert("resident_kib".into(), J::from(super::resident_kib()));
    }
    if tracing {
        row.insert("trace".into(), J::Array(trace));
    }
    if !marks.is_empty() {
        row.insert("marks".into(), J::Array(marked));
    }
    if let Some(path) = args.get("proof") {
        write_proof(minds, Own::Tree(&mut tree), problem, proven.then_some(leader), path)?;
    }
    Ok(row)
}
