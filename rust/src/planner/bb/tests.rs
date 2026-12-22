//! Checks of the searches against the exact solver and our planner. Made problems only: variants of the domains and small random domains.
//! `KNOWN_BELIEFS=LIST cargo test --release` also looks every belief up in the list of beliefs that may not be used.
//! The long run: `cargo test --release two_thousand -- --ignored`, in parts with `PART=1/4`.

use super::super::{made, variants, Planner};
use super::*;
use crate::belief::Belief;
use crate::domains::{Joint, Native};
use crate::exact::{build, Exact};
use crate::pyval::V;
use crate::rng::PyRandom;

const LADDER: [&str; 8] = ["bb", "s1", "s1r", "s2", "s3", "s4", "s5", "planner"];
const OTHERS: [&str; 5] = ["bb-repeat", "bb-shifted", "hsvi", "hsvi-sequences", "exact"];

// ---------------------------------------------------------------- small random domains

const NAMES: &[&str] = &["a", "b", "c"];

/// Random moves with one or two next states, a terminal state in half of the domains, observations that may be impossible, and rewards of both
/// signs: whole numbers in half of the domains, so that ties occur.
struct Random {
    seed: i64,
    states: usize,
    observations: usize,
    actions: [usize; 2],
    ends: bool,
    moves: Vec<Vec<(u8, f64)>>,
    seen: Vec<Vec<f64>>,
    rewards: Vec<[f64; 2]>,
}

impl Random {
    fn new(seed: i64) -> Random {
        let mut rng = PyRandom::from_text(&format!("domain/{seed}"));
        let (states, observations) = (2 + rng.choice(3), 1 + rng.choice(3));
        let actions = [2 + rng.choice(2), 2 + rng.choice(2)];
        let (ends, whole) = (states > 2 && rng.choice(2) == 0, rng.choice(2) == 0);
        let joints = actions[0] * actions[1];
        let law = |rng: &mut PyRandom, n: usize| {
            let mut parts: Vec<f64> = (0..n).map(|_| rng.choice(5) as f64).collect();
            parts[rng.choice(n)] += 1.0;
            let total: f64 = parts.iter().sum();
            parts.into_iter().map(|p| p / total).collect::<Vec<f64>>()
        };
        let moves = (0..states * joints).map(|_| {
            let (a, b) = (rng.choice(states), rng.choice(states));
            let p = [0.25, 0.5, 0.75][rng.choice(3)];
            if a == b { vec![(a as u8, 1.0)] } else { vec![(a as u8, p), (b as u8, 1.0 - p)] }
        });
        let moves = moves.collect();
        let seen = (0..2 * states * joints).map(|_| law(&mut rng, observations)).collect();
        let reward = |rng: &mut PyRandom| if whole { rng.choice(9) as f64 - 4.0 } else { 20.0 * rng.random() - 10.0 };
        let rewards = (0..states * joints * states).map(|_| [reward(&mut rng), reward(&mut rng)]).collect();
        Random { seed, states, observations, actions, ends, moves, seen, rewards }
    }
    fn row(&self, state: u8, joint: Joint) -> usize {
        (state as usize * self.actions[0] + joint[0]) * self.actions[1] + joint[1]
    }
}

impl Native for Random {
    type S = u8;
    fn identity(&self) -> (&'static str, &'static str, V) {
        ("tests", "Random", V::Int(self.seed))
    }
    fn actions(&self, agent: usize) -> &'static [&'static str] {
        &NAMES[..self.actions[agent]]
    }
    fn initial(&self) -> Vec<(u8, f64)> {
        let n = self.states - self.ends as usize;
        (0..n).map(|k| (k as u8, 1.0 / n as f64)).collect()
    }
    fn transition(&self, state: &u8, joint: Joint) -> Vec<(u8, f64)> {
        self.moves[self.row(*state, joint)].clone()
    }
    fn observation(&self, following: &u8, joint: Joint, agent: usize) -> Vec<(V, f64)> {
        let law = &self.seen[2 * self.row(*following, joint) + agent];
        law.iter().enumerate().filter(|x| *x.1 > 0.0).map(|(o, &p)| (V::Int(o as i64), p)).collect()
    }
    fn reward(&self, state: &u8, joint: Joint, following: &u8, agent: usize) -> f64 {
        self.rewards[self.row(*state, joint) * self.states + *following as usize][agent]
    }
    fn terminal(&self, state: &u8) -> bool {
        self.ends && *state as usize == self.states - 1
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        let all = || self.rewards.iter().map(|r| r[agent]);
        (all().fold(f64::INFINITY, min), all().fold(f64::NEG_INFINITY, max))
    }
    fn all_observations(&self, _agent: usize) -> Vec<V> {
        (0..self.observations).map(|o| V::Int(o as i64)).collect()
    }
    fn value(&self, state: &u8) -> V {
        V::Int(*state as i64)
    }
}

fn random(seed: i64) -> Rc<dyn Physics> {
    Rc::new(crate::physics::Tables::new(Random::new(seed), &format!("random-{seed}")))
}

// ---------------------------------------------------------------- problems

struct Case {
    name: String,
    physics: Rc<dyn Physics>,
    level: usize,
    horizon: usize,
    history: Vec<(usize, u32)>,
}

fn known() -> Option<made::Known> {
    std::env::var("KNOWN_BELIEFS").ok().map(|path| made::Known::load(std::path::Path::new(&path)).unwrap())
}

/// The first `want` different beliefs after `steps` steps. A listed belief stops the test: none of these physics is the study's.
fn cases(name: &str, physics: &Rc<dyn Physics>, level: usize, horizon: usize, steps: usize, want: usize) -> Vec<Case> {
    let known = known();
    let mut bank = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 200_000);
    let start = build(physics, level);
    let other = start.belief.as_ref().unwrap().mass[0].1.clone();
    let (mut met, mut out) = (FxHashSet::default(), Vec::new());
    for seed in 0..20 * want as i64 {
        if out.len() == want {
            break;
        }
        let Some(history) = made::history(&mut bank, other.clone(), steps, seed).unwrap() else { continue };
        let m = match history.iter().try_fold(start.clone(), |m, &(a, o)| belief::advance(&mut bank, &m, a, o, Some(false))) {
            Err(Error::Unsupported(_)) if level > 2 => continue,
            m => m.unwrap(),
        };
        if met.insert(m.cid) {
            if let Some(known) = &known {
                known.refuse(&belief::digest_of(m.belief.as_ref().unwrap())).unwrap();
            }
            let name = format!("{name} level {level} horizon {horizon} steps {steps} seed {seed}");
            out.push(Case { name, physics: physics.clone(), level, horizon, history });
        }
    }
    out
}

fn engine(case: &Case, method: &str) -> (Engine, Rc<Model>) {
    let mut e = Engine::new(case.physics.clone(), case.level, case.horizon, Rules::named(method).unwrap(), u64::MAX);
    let m = e.replay(&build(&case.physics, case.level), &case.history).unwrap();
    e.restart(true);
    (e, m)
}

/// i's search; `look` sees the tree after the first bounds and after every round.
fn search(e: &mut Engine, m: &Rc<Model>, mut look: impl FnMut(&Tree)) -> Tree {
    let mut t = e.plant(m, e.rules.whole_set).unwrap();
    look(&t);
    while !e.ended(&t).unwrap() {
        let before = t.nodes.len();
        e.visit(&mut t, 0).unwrap();
        t.rounds += 1;
        assert!(t.rounds < 1_000_000, "a search without an end");
        if e.rules.one_branch && e.rules.late_beliefs {
            assert!(t.nodes.len() <= before + 1, "more than one new history in a round");
        }
        look(&t);
    }
    e.finish(&t);
    t
}

/// The actions within the tie tolerance of the best.
fn best_of(q: &[f64]) -> Vec<bool> {
    let set = greedy_policy(&q.iter().copied().enumerate().collect::<Vec<_>>(), TIE_TOLERANCE);
    (0..q.len()).map(|a| set.iter().any(|x| x.0 == a)).collect()
}

fn inside(x: f64, (lo, hi): (f64, f64)) -> bool {
    let slack = 1e-10 * max(1.0, x.abs());
    lo - slack <= x && x <= hi + slack
}

/// A history's intervals and dropped actions against the exact values of its belief.
fn check_history(h: &History, exact: &mut Exact, what: &str) {
    let q = exact.q_values(&h.model, h.r).unwrap();
    let best = best_of(&q);
    assert!(inside(max_first(&q), (h.lo, h.hi)), "{what}: value {} outside [{}, {}] with {} steps to go", max_first(&q), h.lo, h.hi, h.r);
    for a in 0..q.len() {
        assert!(inside(q[a], h.q[a]), "{what}: value {} of action {a} outside {:?} with {} steps to go", q[a], h.q[a], h.r);
        assert!(!(h.dropped[a] && best[a]), "{what}: a best action was dropped with {} steps to go: {q:?}", h.r);
    }
}

/// The histories of the whole tree and the actions opened in it.
fn whole_tree(exact: &mut Exact, m: &Rc<Model>, r: usize) -> (usize, usize) {
    let (mut histories, mut openings) = (1, 0);
    for a in 0..exact.physics.n_actions(m.frame.agent) {
        openings += 1;
        if r > 1 {
            for (_, _, next) in &exact.branches(m, a).unwrap().successors {
                let (h, o) = whole_tree(exact, next, r - 1);
                (histories, openings) = (histories + h, openings + o);
            }
        }
    }
    (histories, openings)
}

/// Every claim about one problem. With `deep`, at every history of i's tree and in the search of every model of j as well. False if the exact
/// solver has no answer: from level 3 on i can act against j's model of it, and an update of j is then undefined where observations tell it.
fn check(case: &Case, methods: &[&str], deep: bool) -> bool {
    let mut exact = Exact::new(case.physics.clone(), case.horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
    let m = case.history.iter().fold(build(&case.physics, case.level), |m, &(a, o)| belief::advance(&mut exact, &m, a, o, Some(false)).unwrap());
    exact.forget();
    let q = match exact.q_values(&m, case.horizon) {
        Err(Error::Unsupported(_)) if case.level > 2 => return false,
        q => q.unwrap(),
    };
    let (best, updates) = (best_of(&q), exact.filter.sizes().0);
    let mut rows: FxHashMap<&str, u64> = FxHashMap::default();
    for &method in methods {
        let what = format!("{} {method}", case.name);
        let (mut e, start) = engine(case, method);
        assert_eq!(start.cid, m.cid, "{what}: the replay ends in another belief");
        if method == "exact" {
            let (end, bounds, _) = e.decide(&start, None);
            end.unwrap();
            assert!(bounds.iter().zip(q.iter()).all(|(b, x)| b.0.to_bits() == x.to_bits() && b.1.to_bits() == x.to_bits()), "{what}: {bounds:?} is not {q:?}");
            assert_eq!(e.work.iter().map(|w| w.updates).sum::<u64>(), updates as u64, "{what}: updates of models");
            assert_eq!(e.spent, e.work.iter().flat_map(|w| w.rows).sum::<u64>());
            rows.insert(method, e.spent);
            continue;
        }
        let t = search(&mut e, &start, |t| {
            for a in 0..q.len() {
                assert!(inside(q[a], t.nodes[0].q[a]), "{what}: round {}: value {} of action {a} outside {:?}", t.rounds, q[a], t.nodes[0].q[a]);
                assert!(!(t.nodes[0].dropped[a] && best[a]), "{what}: round {}: a best action was dropped: {q:?}", t.rounds);
            }
        });
        rows.insert(method, e.spent);
        assert_eq!(e.spent, e.work.iter().flat_map(|w| w.rows).sum::<u64>());
        let root = &t.nodes[0];
        let (certain, plausible) = plausible_sets(&root.q, TIE_TOLERANCE, e.plans[0].rounding).unwrap();
        let leader = argmax(root.q.iter().map(|x| x.0)).unwrap();
        assert!(best[leader], "{what}: the leader {leader} is not a best action of {q:?}");
        if e.rules.whole_set {
            assert!(certain == plausible || root.solved, "{what}: an end without a proof");
            assert_eq!(plausible, best, "{what}: the set of best actions of {q:?} from {:?}", root.q);
        } else {
            assert!(root.solved && root.hi - root.lo <= e.plans[0].epsilon, "{what}: an end with an open value");
        }
        if method == "planner" {
            check_planner(case, &e, &t, &m, &what);
        }
        if deep {
            for h in &t.nodes {
                check_history(h, &mut exact, &what);
            }
        }
        check_laws(&mut e, &t, &mut exact, &what, deep);
    }
    if deep && methods.contains(&"bb") && whole_tree(&mut exact, &m, case.horizon).0 < 100_000 {
        check_without_dropping(case, &mut exact, &m, &q, rows["bb"]);
    }
    true
}

/// The actions of every model of j that a search asked for, against the exact solver; with `deep` a second search of each, history by history.
fn check_laws(e: &mut Engine, t: &Tree, exact: &mut Exact, what: &str, deep: bool) {
    let mut models: IndexMap<u32, Rc<Model>> = IndexMap::new();
    let mut open: Vec<Rc<Belief>> = t.nodes.iter().map(|h| h.model.belief.clone().unwrap()).collect();
    while let Some(b) = open.pop() {
        for (_, other, _) in b.mass.iter().filter(|x| x.1.frame.level > 0) {
            if models.insert(other.cid, other.clone()).is_none() {
                open.push(other.belief.clone().unwrap());
            }
        }
    }
    for (cid, other) in &models {
        let Some(law) = e.store.laws.get(cid).cloned() else { continue };
        let right = belief::action_distribution(exact, other).unwrap();
        assert_eq!(law[..], right[..], "{what}: the actions of a model of j at level {}", other.frame.level);
        if deep && !e.rules.exact_models {
            let tree = e.search(other, true).unwrap();
            tree.nodes.iter().for_each(|h| check_history(h, exact, what));
        }
    }
}

/// Without dropping, `bb` makes the whole tree and nothing else, and its values are the exact ones; with dropping it never does more.
fn check_without_dropping(case: &Case, exact: &mut Exact, m: &Rc<Model>, q: &[f64], rows_with_dropping: u64) {
    let (mut e, start) = engine(case, "bb-tree");
    let t = search(&mut e, &start, |_| {});
    let whole = whole_tree(exact, m, case.horizon);
    assert_eq!((t.nodes.len(), t.nodes.iter().map(|h| h.opened.iter().filter(|&&x| x).count()).sum()), whole, "{}: the whole tree", case.name);
    let root = &t.nodes[0];
    assert!(q.iter().zip(&root.q).all(|(&x, b)| inside(x, *b) && b.1 - b.0 <= 1e-9 * max(1.0, x.abs())), "{}: {:?} is not {q:?}", case.name, root.q);
    let (mut b, start) = engine(case, "bb");
    let cut = search(&mut b, &start, |_| {});
    assert!(cut.nodes.len() <= t.nodes.len() && rows_with_dropping <= e.spent, "{}: more than the whole tree", case.name);
    for (w, all) in b.work.iter().zip(&e.work) {
        assert!(w.histories <= all.histories && w.openings <= all.openings && w.rounds <= all.rounds && w.met.len() <= all.met.len(), "{}: more than the whole tree", case.name);
    }
}

/// `planner` against our planner itself: the same tree, the same bounds to the last bit, the same stores and the same counts.
fn check_planner(case: &Case, e: &Engine, t: &Tree, m: &Rc<Model>, what: &str) {
    let mut p = Planner::new(case.physics.clone(), case.level, case.horizon, 1_000_000, 1_000_000, 0, 0, false).unwrap();
    for &(a, o) in &case.history {
        p.update(a, o).unwrap();
    }
    assert_eq!(p.model.cid, m.cid, "{what}: another belief");
    p.bank.forget();
    p.take_searches();
    let (policy, settled, _, tree) = p.decide().unwrap();
    assert!(settled && p.bank.unresolved.is_empty(), "{what}: our planner did not finish");
    let (_, plausible) = plausible_sets(&t.nodes[0].q, TIE_TOLERANCE, e.plans[0].rounding).unwrap();
    assert!((0..plausible.len()).all(|a| plausible[a] == policy.iter().any(|x| x.0 == a)), "{what}: {policy:?} is not {plausible:?}");
    assert_eq!(tree.nodes.len(), t.nodes.len(), "{what}: histories");
    assert_eq!(tree.runs as u64, t.rounds.max(1), "{what}: rounds");
    let bits = |x: f64| x.to_bits();
    let mut pairs = vec![(0, 0)];
    while let Some((theirs, mine)) = pairs.pop() {
        let (c, h) = (tree.nodes[theirs].cert.as_ref().unwrap(), &t.nodes[mine]);
        assert_eq!((bits(c.lo.unwrap()), bits(c.hi.unwrap())), (bits(h.lo), bits(h.hi)), "{what}: value");
        for a in 0..h.q.len() {
            assert_eq!((bits(c.q_lo[a]), bits(c.q_hi[a])), (bits(h.q[a].0), bits(h.q[a].1)), "{what}: action {a} with {} steps to go", h.r);
        }
        assert_eq!((&c.pruned, c.solved), (&h.dropped, h.solved), "{what}: dropped and solved");
        for (a, branches) in h.branches.iter().enumerate() {
            for b in branches {
                assert_eq!(tree.child(theirs, a, b.observation).is_some(), b.child.is_some(), "{what}: children");
                if let Some(child) = b.child {
                    pairs.push((tree.child(theirs, a, b.observation).unwrap(), child));
                }
            }
        }
    }
    let bank = &p.bank;
    assert_eq!(bank.solves, e.store.laws.len() as u64, "{what}: models solved");
    for level in 1..case.level {
        let rows: Vec<[u64; 4]> = bank.searches.iter().filter(|x| x.0.0 == level).map(|x| *x.1).collect();
        let w = &e.work[level];
        assert_eq!(rows.iter().map(|r| r[0]).sum::<u64>(), w.by_tables + w.searched, "{what}: searches at level {level}");
        assert_eq!(rows.iter().map(|r| r[1]).sum::<u64>(), w.rounds + w.at_start, "{what}: rounds at level {level}");
    }
    for (cid, entry) in &bank.policies {
        assert_eq!(entry.policy[..], e.store.laws[cid][..], "{what}: the actions of a model");
    }
    assert_eq!(bank.filter.sizes().0, e.store.successors.len(), "{what}: nested beliefs formed");
    assert_eq!(bank.rewards.values().map(|r| r.len()).sum::<usize>(), e.store.rewards.len(), "{what}: rewards");
    assert_eq!(bank.laws.len(), e.store.outlooks.len(), "{what}: observation probabilities");
    for ((cid, a), law) in &bank.laws {
        let mine = &e.store.outlooks[&(*cid, *a)];
        assert!(law.len() == mine.len() && law.iter().zip(mine.iter()).all(|(x, y)| x.0 == y.0 && bits(x.1) == bits(y.1)), "{what}: observation probabilities");
    }
    for agent in 0..2 {
        let (theirs, mine) = (&bank.frontier[agent], &e.base.frontier[agent]);
        assert_eq!((theirs.kernels.len(), theirs.qbar.len(), theirs.alpha.len()), (mine.kernels.len(), mine.qbar.len(), mine.alpha.len()), "{what}: tables");
        for (key, nb) in &theirs.nodes {
            let start = &e.store.starts[key];
            assert!((0..nb.q_lo.len()).all(|a| bits(nb.q_lo[a]) == bits(start.q[a].0) && bits(nb.q_hi[a]) == bits(start.q[a].1)), "{what}: first bounds");
        }
    }
    assert_eq!(bank.frontier.iter().map(|f| f.nodes.len()).sum::<usize>(), e.store.starts.len(), "{what}: first bounds");
}

// ---------------------------------------------------------------- the checks

#[test]
fn small_random_domains() {
    let mut checked = [0; 4];
    for seed in 0..60 {
        let physics = random(seed);
        for (level, horizon) in [(1, 1), (1, 3), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2)] {
            for steps in 0..2 {
                for case in cases(physics.name(), &physics, level, horizon, steps, 2) {
                    checked[level] += check(&case, &[&LADDER[..], &OTHERS[..]].concat(), true) as usize;
                }
            }
        }
        belief::reset();
    }
    println!("problems checked by level: {:?}", &checked[1..]);
    assert!(checked[1..].iter().all(|&n| n > 50), "{checked:?}");
}

#[test]
fn a_few_of_every_domain() {
    for (name, level, horizon, steps, want) in [
        ("tiger-joint-v1", 1, 3, 1, 3),
        ("tiger-joint-v2", 2, 2, 2, 3),
        ("tiger-joint-v3", 2, 3, 1, 2),
        ("tiger-joint-v4", 3, 2, 1, 2),
        ("uav-v1", 1, 3, 2, 3),
        ("uav-v3", 2, 2, 1, 3),
        ("rc-cap4-v1", 1, 5, 1, 3),
        ("rc-cap4-v2", 2, 5, 1, 3),
        ("rc-cap7-v1", 2, 6, 2, 3),
        ("uav-v2", 3, 1, 1, 2),
        ("pe-r2-v1", 2, 4, 2, 2),
        ("pe-r56-v2", 1, 5, 3, 2),
    ] {
        let mut checked = 0;
        for case in cases(name, &variants::physics(name).unwrap(), level, horizon, steps, want) {
            checked += check(&case, &[&LADDER[..], &OTHERS[..]].concat(), true) as usize;
        }
        assert!(checked > 0, "no problem of {name} at level {level} was checked");
        belief::reset();
    }
}
