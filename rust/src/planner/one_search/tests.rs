//! The search against the exact solver, at every round of every decision: the margins, the intervals, the set of every model, and at the end
//! every history. The problems are made here, on the variants of the domains, so no belief of a study can occur.
//!
//! `ONE_SEARCH_CHECK="DOMAIN LEVEL HORIZON STEPS SEEDS;..."` (SEEDS as FIRST-LAST) runs other problems with `cargo test ... more_problems`.

use super::command::{known_digests, refuse_known};
use super::*;
use crate::belief::{self, Ctx};
use crate::exact::{build, Exact, REFERENCE_BRANCHES};
use crate::planner::variants;
use crate::rng::PyRandom;
use crate::run::GAMMA;

/// A decision of agent i after some steps.
struct Case {
    model: Rc<Model>,
    history: Vec<(usize, u32)>,
    /// The probability of what i saw, given its actions.
    probability: f64,
}

/// `steps` steps of agent i: its own actions uniform, its observations drawn from its own belief, no episode that has ended.
fn played(physics: &Rc<dyn Physics>, level: usize, horizon: usize, steps: usize, seed: u64) -> Option<Case> {
    let mut rng = PyRandom::from_text(&format!("one-search/{}/{level}/{horizon}/{steps}/{seed}", physics.name()));
    let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX);
    'again: for _ in 0..50 {
        let mut case = Case { model: build(physics, level), history: Vec::new(), probability: 1.0 };
        for _ in 0..steps {
            let action = rng.choice(physics.n_actions(0));
            // A nested model may hold an observation impossible that i's belief allows; such a history is no problem.
            let Ok(branches) = exact.branches(&case.model, action) else { continue 'again };
            if branches.successors.is_empty() {
                continue 'again;
            }
            let weights: Vec<f64> = branches.successors.iter().map(|s| s.1).collect();
            let (observation, p, next) = branches.successors[rng.choices(&weights, 1)[0]].clone();
            case.history.push((action, observation));
            case.probability *= p;
            case.model = next;
        }
        return Some(case);
    }
    None
}

/// The exact solver beside a search.
struct Judge {
    exact: Exact,
    physics: Rc<dyn Physics>,
    /// By item: the model it stands for and its exact set of best actions.
    items: Vec<(Rc<Model>, u32)>,
    /// The state of every item when it was checked last.
    seen: Vec<u32>,
    checks: u64,
}

const EPS: f64 = 1e-8;

impl Judge {
    fn new(physics: &Rc<dyn Physics>, horizon: usize) -> Judge {
        let exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX);
        Judge { exact, physics: physics.clone(), items: Vec::new(), seen: Vec::new(), checks: 0 }
    }

    fn model(&self, agent: usize, level: usize, atoms: impl IntoIterator<Item = (u32, Rc<Model>, f64)>) -> Rc<Model> {
        belief::model(&belief::frame(agent, level, &self.physics), Some(belief::from_rows(atoms).unwrap()))
    }

    fn learn_items(&mut self, minds: &Minds) -> Result<(), String> {
        while self.items.len() < minds.items.len() {
            let x = self.items.len() as u32;
            let item = &minds.items[x as usize];
            let model = match &item.kind {
                Kind::Random => belief::model(&belief::frame(item.agent, 0, &self.physics), None),
                Kind::Point { belief, .. } => {
                    let random = self.items[minds.random[1 - item.agent] as usize].0.clone();
                    let support = minds.floor[item.agent].support(*belief);
                    self.model(item.agent, 1, support.iter().map(|&(s, p)| (s, random.clone(), p)))
                }
                Kind::Tree(_) if item.after.is_some() => {
                    let (before, action, observation) = item.after.unwrap();
                    let before = self.items[before as usize].0.clone();
                    belief::advance(&mut self.exact, &before, action, observation, Some(false)).map_err(|e| e.to_string())?
                }
                Kind::Tree(_) => {
                    let atoms = minds.trees.values().flatten().find(|found| found.0 == x).expect("the atoms of an item").1.clone();
                    self.model(item.agent, item.level, atoms.iter().map(|&(s, m, w)| (s, self.items[m as usize].0.clone(), w)))
                }
            };
            let set = if item.level == 0 {
                (1 << self.physics.n_actions(item.agent)) - 1
            } else {
                self.exact.policy(&model).map_err(|e| e.to_string())?.iter().fold(0, |m, &(a, _)| m | 1 << a)
            };
            self.items.push((model, set));
            self.seen.push(u32::MAX);
        }
        Ok(())
    }

    /// Everything that the search claims now, `q` being the exact values of the root's actions and `scale` the probability of the past.
    fn check(&mut self, minds: &Minds, t: &Tree, q: &[f64], scale: f64) -> Result<(), String> {
        self.learn_items(minds)?;
        let n = q.len();
        let (least, most) = minds.reach(t);
        if least > scale * (1.0 + 1e-9) || most < scale * (1.0 - 1e-9) {
            return Err(format!("the past has probability {scale}, not between {least} and {most}"));
        }
        let best = q[argmax(q.iter().copied()).unwrap()];
        let set = (0..n).filter(|&a| q[a] >= best - TIE_TOLERANCE * max(1.0, best.abs())).fold(0u32, |m, a| m | 1 << a);
        let eps = EPS * max(1.0, best.abs());
        for x in 0..n {
            for b in (0..n).filter(|&b| b != x) {
                for (name, margins) in [("margin", &t.margin), ("latest margin", &t.latest)] {
                    if margins[x * n + b] > (q[x] - q[b] + eps) * scale {
                        return Err(format!("{name} of {x} over {b} is {} and the exact difference {} times {scale}", margins[x * n + b], q[x] - q[b]));
                    }
                }
            }
            // While mass waits in the past the root's intervals hold the rest alone.
            if !Minds::waits(t) && (t.nodes[0].lo[x] > (q[x] + eps) * scale || t.nodes[0].up[x] < (q[x] - eps) * scale) {
                return Err(format!("the interval [{}, {}] of action {x} does not hold {}", t.nodes[0].lo[x], t.nodes[0].up[x], q[x]));
            }
        }
        if t.verdict.certain & !set != 0 || set & !t.verdict.possible != 0 {
            return Err(format!("the verdict {:?} against the best actions {set:b} of {q:?}", t.verdict));
        }
        let (leader, regret) = minds.standing(t);
        if best - q[leader] > regret + eps {
            return Err(format!("the leader {leader} loses {} and its certified regret is {regret}", best - q[leader]));
        }
        for (x, item) in minds.items.iter().enumerate() {
            if self.seen[x] == item.version {
                continue;
            }
            self.seen[x] = item.version;
            let (set, possible) = (self.items[x].1, item.possible);
            if set & !possible != 0 || (item.done && set != possible) {
                return Err(format!("item {x} of level {} holds {possible:b} (final: {}) and its best actions are {set:b}", item.level, item.done));
            }
        }
        self.checks += 1;
        Ok(())
    }

    /// The intervals of every history of the decision's own search and of every search inside a model.
    fn check_histories(&mut self, minds: &Minds, t: &Tree) -> Result<(), String> {
        self.learn_items(minds)?;
        self.check_tree(t)?;
        for x in &minds.items {
            if let Kind::Tree(Some(inner)) = &x.kind {
                self.check_tree(inner)?;
            }
        }
        Ok(())
    }

    /// Against the exact values of the mass that arrived at each history.
    fn check_tree(&mut self, t: &Tree) -> Result<(), String> {
        for (n, node) in t.nodes.iter().enumerate() {
            let atoms: Vec<(u32, Rc<Model>, f64)> =
                node.entries.iter().filter(|e| e.since == tree::NOW).flat_map(|e| e.mass.iter().map(|&(s, w)| (s, self.items[e.item as usize].0.clone(), w))).collect();
            if atoms.is_empty() {
                continue;
            }
            let total: f64 = atoms.iter().map(|x| x.2).sum();
            let model = self.model(t.agent, t.level, atoms);
            let q = self.exact.q_values(&model, node.r).map_err(|e| e.to_string())?;
            for (a, q) in q.iter().enumerate() {
                let eps = EPS * max(1.0, q.abs());
                if node.lo[a] > q * total + eps || node.up[a] < q * total - eps {
                    return Err(format!("history {n}, action {a}: [{}, {}] does not hold {}", node.lo[a], node.up[a], q * total));
                }
            }
        }
        Ok(())
    }
}

/// One decision with every check, from i's belief or from the start of the game. The rounds checked, or what is wrong.
fn examine(physics: &Rc<dyn Physics>, horizon: usize, case: &Case, config: &Config, from_start: bool) -> Result<u64, String> {
    let mut judge = Judge::new(physics, horizon);
    let q = judge.exact.q_values(&case.model, horizon).map_err(|e| e.to_string())?;
    let mut minds = Minds::new(physics, horizon, GAMMA, config.clone());
    let tree = if from_start { minds.root_since(&build(physics, case.model.frame.level), &case.history) } else { minds.root_of(&case.model) };
    let mut tree = tree.map_err(|e| e.to_string())?;
    let scale = if from_start { case.probability } else { 1.0 };
    let mut wrong = None;
    let finished = minds.run(&mut tree, u64::MAX, |minds, tree| {
        if wrong.is_none() {
            wrong = judge.check(minds, tree, &q, scale).err();
        }
    });
    if let Some(wrong) = wrong {
        return Err(wrong);
    }
    if !finished.map_err(|e| e.to_string())? {
        return Err("the search stopped without a proof".into());
    }
    if config.set && tree.verdict.certain != tree.verdict.possible {
        return Err("the whole set was asked for".into());
    }
    judge.check_histories(&minds, &tree)?;
    Ok(judge.checks)
}

/// The settings that the checks go through in turn: every order at every place, every switch, and mixtures.
fn settings() -> Vec<Config> {
    let mut out = Vec::new();
    for (k, &top) in [Order::Pair, Order::Upper, Order::Both].iter().enumerate() {
        for (j, &low) in [Order::Upper, Order::Pair, Order::Both].iter().enumerate() {
            let mut inside = [[Order::Pair, Order::Both, Order::Upper][(k + j) % 3]; LEVELS];
            inside[1] = low;
            out.push(Config {
                top,
                inside,
                set: (k + j) % 2 == 1,
                half: k == 1,
                own_first: j == 2,
                branch: (k + 2 * j) % 4 == 3,
                single: (2 * k + j) % 4 == 1,
                settle_first: k == 2 && j == 2,
                share: k != 2 || j == 0,
                merge: j != k,
                reuse: j == 1,
                proven: (k + j) % 3 == 1,
                joint: (2 * k + j) % 3 == 1,
                open_past: (k + j) % 2 == 0,
            });
        }
    }
    out.insert(0, Config::default());
    out
}

fn examine_all(domain: &str, level: usize, horizon: usize, steps: usize, seeds: impl Iterator<Item = u64>) -> (u64, u64, Vec<String>) {
    let (settings, mut problems, mut rounds, mut wrong) = (settings(), 0, 0, Vec::new());
    for seed in seeds {
        belief::reset();
        let physics = variants::physics(domain).unwrap();
        let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
        problems += 1;
        // The default on every problem, one of the others in turn, and one of them from the start of the game with the past open.
        let other = &settings[1 + (seed as usize + steps + level) % (settings.len() - 1)];
        let open = Config { open_past: true, ..settings[(seed as usize + 2 * steps + level) % settings.len()].clone() };
        for (config, from_start) in [(&settings[0], false), (other, seed % 2 == 0), (&open, true)] {
            match examine(&physics, horizon, &case, config, from_start) {
                Ok(checked) => rounds += checked,
                Err(text) => wrong.push(format!("{domain} level {level} H {horizon} steps {steps} seed {seed} from start {from_start} {config:?}: {text}")),
            }
        }
    }
    (problems, rounds, wrong)
}

/// Runs lines "DOMAIN LEVEL HORIZON STEPS FIRST-LAST" and panics at the end if anything was wrong.
fn run_lines(lines: &[&str]) {
    let lines: Vec<String> = lines.iter().map(|x| x.to_string()).collect();
    let run = move || {
        let (mut all, mut all_rounds, mut all_wrong) = (0, 0, Vec::new());
        for line in &lines {
            let words: Vec<&str> = line.split_whitespace().collect();
            let number = |k: usize| words[k].parse::<usize>().unwrap();
            let (first, last) = words[4].split_once('-').unwrap();
            let seeds = first.parse::<u64>().unwrap()..=last.parse::<u64>().unwrap();
            let (problems, rounds, wrong) = examine_all(words[0], number(1), number(2), number(3), seeds);
            println!("{line}: {problems} problems, {rounds} rounds checked, {} wrong", wrong.len());
            for text in wrong.iter().take(3) {
                println!("  WRONG {}", text.chars().take(600).collect::<String>());
            }
            all += problems;
            all_rounds += rounds;
            all_wrong.extend(wrong);
        }
        println!("in all: {all} problems, {all_rounds} rounds checked, {} wrong", all_wrong.len());
        assert!(all > 0 && all_wrong.is_empty(), "{} decisions are wrong, the first: {}", all_wrong.len(), all_wrong.first().map_or("", |x| x));
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap();
}

#[test]
fn small_problems_of_every_domain() {
    run_lines(&[
        "tiger-joint-v1 1 3 1 0-5",
        "tiger-joint-v1 2 1 2 0-5",
        "tiger-joint-v2 2 2 1 0-7",
        "tiger-joint-v3 2 2 2 0-7",
        "tiger-joint-v4 2 3 1 0-3",
        "tiger-joint-v1 3 2 1 0-3",
        "uav-v1 1 2 1 0-3",
        "uav-v3 2 1 1 0-3",
        "uav-v4 2 2 1 0-2",
        "rc-cap4-v1 1 4 1 0-3",
        "rc-cap4-v1 2 3 1 0-5",
        "rc-cap4-v2 2 4 2 0-5",
        "pe-r2-v1 2 2 1 0-3",
        "pe-r23-v2 2 3 2 0-3",
        "wumpus3-v1 2 1 1 0-1",
    ]);
}

#[test]
fn more_problems() {
    let Some(text) = std::env::var("ONE_SEARCH_CHECK").ok().filter(|x| !x.is_empty()) else { return };
    run_lines(&text.split(';').map(str::trim).filter(|x| !x.is_empty()).collect::<Vec<_>>());
}

#[test]
fn a_known_belief_is_refused() {
    let (free, known) = ("0".repeat(64), "00cb".repeat(16));
    let line = |digest: &str| format!("pe-r2-c26\t2\t6\t{digest}\tlists/a.tsv,lists/b.tsv");
    let list = format!("{}\n{}\n", line(&"ab12".repeat(16)), line(&known));
    let digests = known_digests(&list).unwrap();
    assert_eq!(digests.len(), 2, "the first line counts: the list has no header");
    assert!(refuse_known(&known, &digests).is_err());
    assert!(refuse_known(&free, &digests).is_ok());
    assert!(refuse_known("6", &digests).is_err(), "a horizon is no digest");
    // Lists of another form are no guard.
    assert!(known_digests("").is_err());
    assert!(known_digests(&format!("domain\tlevel\thorizon\tdigest\tsources\n{list}")).is_err());
    assert!(known_digests(&format!("pe-r2-c26\t2\t{known}\t6\tlists/a.tsv\n")).is_err());
}

#[test]
fn a_verdict_keeps_ties_and_drops_the_rest() {
    let of = |lo: &[f64], up: &[f64]| {
        let top = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        verdict(lo.len(), |x, b| lo[x] - up[b], top(lo), top(up), 1e-12)
    };
    assert_eq!(of(&[1.0, 1.0, 0.0], &[1.0, 1.0, 0.5]), Verdict { possible: 0b011, certain: 0b011 });
    assert_eq!(of(&[1.0, 0.0, 0.0], &[3.0, 1.5, 0.5]), Verdict { possible: 0b011, certain: 0 });
    assert_eq!(of(&[2.0, 0.0, 0.0], &[3.0, 1.5, 0.5]), Verdict { possible: 0b001, certain: 0b001 });
    // Equal within the exact solver's tolerance, and just outside it.
    assert_eq!(of(&[100.0, 100.0 - 5e-8], &[100.0, 100.0 - 5e-8]), Verdict { possible: 0b11, certain: 0b11 });
    assert_eq!(of(&[100.0, 100.0 - 2e-7], &[100.0, 100.0 - 2e-7]), Verdict { possible: 0b01, certain: 0b01 });
}

/// The masses of a search with an open past carry the probability of what agent i has seen, which may be tiny. Neither the verdicts nor the
/// order of the work depend on it.
#[test]
fn the_scale_of_the_past_changes_nothing() {
    let mut shown = 0;
    for (domain, level, horizon, steps) in [("tiger-joint-v1", 2, 3, 3), ("tiger-joint-v3", 2, 2, 5), ("tiger-joint-v2", 3, 2, 2), ("uav-v2", 2, 2, 2), ("rc-cap4-v1", 2, 4, 3)] {
        for seed in 0..5 {
            belief::reset();
            let physics = variants::physics(domain).unwrap();
            let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
            let run = |factor: f64, set: bool| {
                let mut minds = Minds::new(&physics, horizon, GAMMA, Config { open_past: true, set, ..Config::default() });
                let atoms = minds.atoms_of(&build(&physics, level)).unwrap();
                let scaled = |mass: Vec<(u32, f64)>| mass.into_iter().map(|(s, w)| (s, w * factor)).collect();
                let mass = by_item(atoms).1.into_iter().map(|(item, mass)| (steps, item, scaled(mass))).collect();
                let mut tree = minds.plant_later(0, level, case.history.clone(), mass).unwrap();
                let mut lines = Vec::new();
                minds.run(&mut tree, u64::MAX, |minds, tree| lines.push((minds.counts.clone(), minds.standing(tree).0, tree.verdict))).unwrap();
                lines
            };
            // A power of two moves no digit: every round is the same.
            for set in [false, true] {
                let whole = run(1.0, set);
                shown += (whole.len() > 5) as u32;
                for power in [-20, -30, -43] {
                    assert!(run(2f64.powi(power), set) == whole, "{domain} level {level} seed {seed}: another search at the scale 2^{power}");
                }
            }
            // Other factors change last digits, by which equal widths are ordered; the set of best actions stays.
            let q = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX).q_values(&case.model, horizon).unwrap();
            let best = q[argmax(q.iter().copied()).unwrap()];
            let exact = (0..q.len()).filter(|&a| q[a] >= best - TIE_TOLERANCE * max(1.0, best.abs())).fold(0u32, |m, a| m | 1 << a);
            for factor in [1.0, 1e-6, 1e-9, 1e-13] {
                let verdict = run(factor, true).pop().unwrap().2;
                assert_eq!(verdict, Verdict { possible: exact, certain: exact }, "{domain} level {level} seed {seed} at the scale {factor}: {q:?}");
            }
        }
    }
    assert!(shown > 10, "too few searches with several rounds");
}

/// The replay with this search's sets of best actions gives the exact solver's belief to the last bit.
#[test]
fn a_replay_without_the_exact_solver() {
    let mut replayed_problems = 0;
    let shapes = [("tiger-joint-v1", 2, 3, 3), ("tiger-joint-v3", 2, 2, 6), ("tiger-joint-v2", 3, 2, 2), ("uav-v2", 2, 2, 3), ("rc-cap4-v1", 2, 4, 5), ("pe-r23-v2", 2, 3, 2), ("wumpus3-v1", 2, 1, 1)];
    for (domain, level, horizon, steps) in shapes {
        for seed in 0..4 {
            belief::reset();
            let physics = variants::physics(domain).unwrap();
            let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
            let exact = super::command::replayed_exactly(&physics, level, horizon, &case.history).unwrap();
            let model = replayed(&physics, level, horizon, GAMMA, &case.history, Cap::NONE).unwrap().0;
            let atoms = |m: &Model| m.belief.as_ref().unwrap().mass.iter().map(|(s, other, w)| (*s, other.cid, w.to_bits())).collect::<Vec<_>>();
            assert!(atoms(&exact) == atoms(&model), "{domain} level {level} seed {seed}: another belief");
            assert_eq!(belief::digest_of(exact.belief.as_ref().unwrap()), belief::digest_of(model.belief.as_ref().unwrap()));
            replayed_problems += 1;
        }
    }
    assert!(replayed_problems > 20, "too few problems: {replayed_problems}");
}

/// A search given up at its cap, anywhere inside: what it says of the decision holds, and it says no more than it has proven.
#[test]
fn a_cap_leaves_what_is_proven() {
    let (mut stopped, mut inside) = (0, 0);
    for (domain, level, horizon, steps) in [("tiger-joint-v4", 2, 3, 2), ("tiger-joint-v2", 3, 2, 2), ("uav-v2", 2, 2, 2), ("rc-cap4-v1", 2, 4, 2)] {
        for seed in 0..4 {
            belief::reset();
            let physics = variants::physics(domain).unwrap();
            let Some(case) = played(&physics, level, horizon, steps, seed) else { continue };
            let q = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX).q_values(&case.model, horizon).unwrap();
            let best = q[argmax(q.iter().copied()).unwrap()];
            let exact = (0..q.len()).filter(|&a| q[a] >= best - TIE_TOLERANCE * max(1.0, best.abs())).fold(0u32, |m, a| m | 1 << a);
            let run = |cap: Cap, open_past: bool| {
                let mut minds = Minds::new(&physics, horizon, GAMMA, Config { open_past, set: true, ..Config::default() });
                minds.cap = cap;
                let tree = if open_past { minds.root_since(&build(&physics, level), &case.history) } else { minds.root_of(&case.model) };
                // The cap may be reached before there is a decision to speak of.
                let mut tree = match tree {
                    Err(Error::Budget(_)) => return None,
                    tree => tree.unwrap(),
                };
                let finished = match minds.run(&mut tree, u64::MAX, |_, _| ()) {
                    Ok(finished) => finished,
                    Err(Error::Budget(_)) => false,
                    Err(e) => panic!("{e}"),
                };
                Some((finished, minds.standing(&tree), tree.verdict, minds.counts.work() + minds.table_products().iter().sum::<u64>()))
            };
            for open_past in [false, true] {
                let whole = run(Cap::NONE, open_past).unwrap();
                assert!(whole.0 && whole.2 == Verdict { possible: exact, certain: exact });
                for part in [0, 1, 3, 10, 30, 60, 90, 99] {
                    let limit = whole.3 * part / 100;
                    let Some((finished, (leader, regret), verdict, _)) = run(Cap { products: limit, ..Cap::NONE }, open_past) else { continue };
                    assert!(best - q[leader] <= regret + 1e-8 * max(1.0, best.abs()), "{domain} seed {seed}: the leader loses more than {regret}");
                    assert!(exact & !verdict.possible == 0 && verdict.certain & !exact == 0, "{domain} seed {seed}: {verdict:?} against {exact:b}");
                    stopped += !finished as u32;
                    inside += (!finished && verdict.possible.count_ones() < q.len() as u32) as u32;
                }
                // Any process is larger than 1 KiB.
                assert!(run(Cap { memory_kib: 1, ..Cap::NONE }, open_past).is_none_or(|x| !x.0 || whole.3 == x.3));
            }
        }
    }
    assert!(stopped > 40 && inside > 5, "too few searches were given up: {stopped}, {inside} of them with an action excluded");
}

/// One run with marks notes what runs with these budgets return, and a later decision with the same tables is the same decision.
#[test]
fn marks_and_a_later_decision() {
    let run = |json: &serde_json::Map<String, serde_json::Value>, flags: &str| {
        belief::reset();
        let path = std::env::temp_dir().join(format!("one_search_marks_{}.json", std::process::id()));
        std::fs::write(&path, serde_json::Value::Object(json.clone()).to_string()).unwrap();
        let problem = variants::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let words: Vec<String> = flags.split_whitespace().map(String::from).collect();
        super::command::decide(&problem, &crate::run::Args::parse(&words)).unwrap()
    };
    let (mut reached, mut problems) = (0, 0);
    for (domain, horizon, steps) in [("tiger-joint-v1", 3, 1), ("tiger-joint-v4", 3, 2), ("uav-v2", 2, 1), ("rc-cap7-v2", 5, 1)] {
        for seed in 0..4 {
            belief::reset();
            let physics = variants::physics(domain).unwrap();
            let Some(case) = played(&physics, 2, horizon, steps, seed) else { continue };
            problems += 1;
            let history: Vec<serde_json::Value> = case.history.iter().map(|&(a, o)| serde_json::json!([physics.action_name(0, a), physics.obs_value(o).to_json()])).collect();
            // As the command makes it: another way to the same belief differs in last digits.
            let model = replayed(&physics, 2, horizon, GAMMA, &case.history, Cap::NONE).unwrap().0;
            let digest = belief::digest_of(model.belief.as_ref().unwrap()).to_string();
            let json = serde_json::json!({"domain": domain, "level": 2, "horizon": horizon, "steps": steps, "seed": seed, "history": history, "digest": digest});
            let json = json.as_object().unwrap();
            // The belief is made here, so no list of known ones is needed.
            let whole = run(json, "--registered --again --marks 0,50,1000,5000,20000,1000000000000");
            assert_eq!(whole["again"]["returned_action"], whole["returned_action"]);
            assert_eq!(whole["again"]["table_products"], serde_json::json!([0, 0]));
            for line in whole["marks"].as_array().unwrap() {
                let stopped = run(json, &format!("--registered --budget {}", line["mark"]));
                for (key, value) in line.as_object().unwrap().iter().filter(|x| x.0 != "mark") {
                    assert_eq!(&stopped[key], value, "{domain} seed {seed}, budget {}: {key}", line["mark"]);
                }
                reached += 1;
            }
            assert_eq!(whole["marks"].as_array().unwrap().len(), [0, 50, 1000, 5000, 20000].iter().filter(|&&m| whole["work"].as_u64().unwrap() >= m).count());
        }
    }
    assert!(problems > 10 && reached > 2 * problems, "too few marks reached: {reached} in {problems} problems");
}

/// A budget stops after the first round that reaches it, where the trace of the whole run has the same line.
#[test]
fn a_budget_gives_the_line_of_the_trace() {
    belief::reset();
    let physics = variants::physics("tiger-joint-v1").unwrap();
    let run = |model: &Model, budget: u64| {
        let mut minds = Minds::new(&physics, 3, GAMMA, Config::default());
        let mut tree = minds.root_of(model).unwrap();
        let mut lines = Vec::new();
        minds.run(&mut tree, budget, |minds, tree| lines.push((minds.counts.clone(), minds.standing(tree)))).unwrap();
        lines
    };
    let mut shown = 0;
    for model in (0..20).filter_map(|seed| played(&physics, 2, 3, 1, seed)).map(|case| case.model) {
        let whole = run(&model, u64::MAX);
        if whole.len() < 10 {
            continue;
        }
        shown += 1;
        assert!(whole.windows(2).all(|w| w[0].1.1 >= w[1].1.1), "the certified regret only falls");
        let middle = whole[whole.len() / 2].0.work();
        for budget in [0, 1, middle, middle + 1, u64::MAX] {
            let stop = whole.iter().position(|line| line.0.work() >= budget).unwrap_or(whole.len() - 1);
            assert!(run(&model, budget) == whole[..=stop], "budget {budget}");
        }
    }
    assert!(shown > 0, "no decision with enough rounds");
}
