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

/// Agent i's belief after `steps` steps: its own actions uniform, its observations drawn from its own belief, no episode that has ended.
fn played(physics: &Rc<dyn Physics>, level: usize, horizon: usize, steps: usize, seed: u64) -> Option<Rc<Model>> {
    let mut rng = PyRandom::from_text(&format!("one-search/{}/{level}/{horizon}/{steps}/{seed}", physics.name()));
    let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX);
    'again: for _ in 0..50 {
        let mut model = build(physics, level);
        for _ in 0..steps {
            let action = rng.choice(physics.n_actions(0));
            // A nested model may hold an observation impossible that i's belief allows; such a history is no problem.
            let Ok(branches) = exact.branches(&model, action) else { continue 'again };
            if branches.successors.is_empty() {
                continue 'again;
            }
            let weights: Vec<f64> = branches.successors.iter().map(|s| s.1).collect();
            model = branches.successors[rng.choices(&weights, 1)[0]].2.clone();
        }
        return Some(model);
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

    /// Everything that the search claims now, `q` being the exact values of the root's actions.
    fn check(&mut self, minds: &Minds, t: &Tree, q: &[f64]) -> Result<(), String> {
        self.learn_items(minds)?;
        let n = q.len();
        let best = q[argmax(q.iter().copied()).unwrap()];
        let set = (0..n).filter(|&a| q[a] >= best - TIE_TOLERANCE * max(1.0, best.abs())).fold(0u32, |m, a| m | 1 << a);
        let eps = EPS * max(1.0, best.abs());
        for x in 0..n {
            for b in (0..n).filter(|&b| b != x) {
                for (name, margins) in [("margin", &t.margin), ("latest margin", &t.latest)] {
                    if margins[x * n + b] > q[x] - q[b] + eps {
                        return Err(format!("{name} of {x} over {b} is {} and the exact difference {}", margins[x * n + b], q[x] - q[b]));
                    }
                }
            }
            if t.nodes[0].lo[x] > q[x] + eps || t.nodes[0].up[x] < q[x] - eps {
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
                node.entries.iter().flat_map(|e| e.mass.iter().map(|&(s, w)| (s, self.items[e.item as usize].0.clone(), w))).collect();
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

/// One decision with every check. The rounds checked, or what is wrong.
fn examine(physics: &Rc<dyn Physics>, horizon: usize, model: &Rc<Model>, config: &Config) -> Result<u64, String> {
    let mut judge = Judge::new(physics, horizon);
    let q = judge.exact.q_values(model, horizon).map_err(|e| e.to_string())?;
    let mut minds = Minds::new(physics, horizon, GAMMA, config.clone());
    let mut tree = minds.root_of(model).map_err(|e| e.to_string())?;
    let mut wrong = None;
    let finished = minds.run(&mut tree, u64::MAX, |minds, tree| {
        if wrong.is_none() {
            wrong = judge.check(minds, tree, &q).err();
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
                share: k != 2 || j == 0,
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
        let Some(model) = played(&physics, level, horizon, steps, seed) else { continue };
        problems += 1;
        // The default on every problem, one of the others in turn.
        for config in [&settings[0], &settings[1 + (seed as usize + steps + level) % (settings.len() - 1)]] {
            match examine(&physics, horizon, &model, config) {
                Ok(checked) => rounds += checked,
                Err(text) => wrong.push(format!("{domain} level {level} H {horizon} steps {steps} seed {seed} {config:?}: {text}")),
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
    for model in (0..20).filter_map(|seed| played(&physics, 2, 3, 1, seed)) {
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
