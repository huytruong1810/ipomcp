//! Checks of the searches against the exact solver and our planner. Made problems only: variants of the domains and small random domains.
//! `KNOWN_BELIEFS=LIST cargo test --release` also looks every belief up in the list of beliefs that may not be used.
//! The long run: `cargo test --release two_thousand -- --ignored`, in parts with `PART=1/4`.

use std::collections::BTreeSet;

use super::super::state_tables::tests::random;
use super::super::{made, variants, Planner};
use super::*;
use crate::belief::Belief;
use crate::domains::Joint;
use crate::exact::{build, Exact};

const LADDER: [&str; 9] = ["bb", "s1", "s1r", "s2", "s3", "s4", "s5", "planner-timed", "planner"];
const OTHERS: [&str; 13] =
    ["bb-repeat", "bb-shifted", "bb-early", "bb-early-sequences", "bb-early-free", "bb-apart", "bb-repeat-apart", "bb-early-apart", "hsvi", "hsvi-sequences", "hsvi-early", "hsvi-apart", "exact"];

/// Problems on which an early end needed more products than the late one.
static LONGER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// ---------------------------------------------------------------- problems

/// Whether the planner of this program makes the observation probabilities of an action when it first follows it, as the timed program does. Before,
/// it made those of all actions. The lines `planner-timed` and `planner` are the two; the one that is this program's planner must agree with it in all.
const TIMED: bool = true;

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

impl Engine {
    fn level_of(&self, cid: u32) -> usize {
        self.store.first[&cid].frame.level
    }
}

fn engine(case: &Case, method: &str) -> (Engine, Rc<Model>) {
    let mut e = Engine::new(case.physics.clone(), case.level, case.horizon, Rules::named(method).unwrap(), u64::MAX);
    let m = e.replay(&build(&case.physics, case.level), &case.history).unwrap();
    e.restart(Forget::Everything);
    (e, m)
}

/// i's search; `look` sees the tree after the first bounds and after every round.
fn search(e: &mut Engine, m: &Rc<Model>, look: impl FnMut(&Tree)) -> Tree {
    let whole_set = e.rules.whole_set;
    follow(e, m, whole_set, look)
}

fn follow(e: &mut Engine, m: &Rc<Model>, whole_set: bool, mut look: impl FnMut(&Tree)) -> Tree {
    let mut t = e.plant(m, whole_set).unwrap();
    look(&t);
    while !e.ended(&t).unwrap() {
        let before = t.nodes.len();
        e.round(&mut t).unwrap();
        if e.rules.one_branch && e.rules.late_beliefs {
            assert!(t.nodes.len() <= before + 1, "more than one new history in a round");
        }
        assert!(t.moved);
        look(&t);
    }
    e.finish(&t).unwrap();
    t
}

/// What the bounds of a root prove, written a second time and without the allowance for rounding: one best action, the set of best actions.
fn proves(q: &[(f64, f64)], whole_set: bool) -> bool {
    let over = |b: usize| (0..q.len()).filter(|&a| a != b).all(|a| q[b].0 >= q[a].1);
    if !whole_set {
        return (0..q.len()).any(over);
    }
    let least = q.iter().map(|x| x.0).fold(f64::NEG_INFINITY, max);
    let most = q.iter().map(|x| x.1).fold(f64::NEG_INFINITY, max);
    let below = |a: usize| q[a].1 < least - 2e-9 * max(1.0, max(least.abs(), most.abs()));
    let kept: Vec<usize> = (0..q.len()).filter(|&a| !below(a)).collect();
    kept.len() == 1 || kept.iter().all(|&a| q[a].0 >= most)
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

/// Numbers for models: two have the same if their beliefs agree in every probability up to rounding, the models inside told apart in the same way.
#[derive(Default)]
struct Kinds {
    of: FxHashMap<u32, usize>,
    alike: FxHashMap<(usize, usize, Vec<(u32, usize)>), Vec<(Vec<f64>, usize)>>,
    many: usize,
}

impl Kinds {
    fn of(&mut self, m: &Rc<Model>) -> usize {
        if let Some(&kind) = self.of.get(&m.cid) {
            return kind;
        }
        // The same atom twice: models that differ by rounding only.
        let mut atoms: std::collections::BTreeMap<(u32, usize), f64> = Default::default();
        for (s, other, p) in m.belief.iter().flat_map(|b| b.mass.iter()) {
            *atoms.entry((*s, self.of(other))).or_default() += p;
        }
        let (places, mine): (Vec<_>, Vec<f64>) = atoms.into_iter().unzip();
        let alike = self.alike.entry((m.frame.agent, m.frame.level, places)).or_default();
        let near = |x: &&(Vec<f64>, usize)| x.0.iter().zip(&mine).all(|(p, q)| (p - q).abs() <= 1e-12);
        let kind = alike.iter().find(near).map(|x| x.1).unwrap_or_else(|| {
            alike.push((mine.clone(), self.many));
            self.many += 1;
            self.many - 1
        });
        self.of.insert(m.cid, kind);
        kind
    }
}

/// The histories of the whole tree and the actions opened in it; `different` gets every belief with its steps to go.
fn whole_tree(exact: &mut Exact, m: &Rc<Model>, r: usize, different: &mut FxHashMap<(u32, usize), Rc<Model>>) -> (usize, usize) {
    different.insert((m.cid, r), m.clone());
    let (mut histories, mut openings) = (1, 0);
    for a in 0..exact.physics.n_actions(m.frame.agent) {
        openings += 1;
        if r > 1 {
            for (_, _, next) in &exact.branches(m, a).unwrap().successors {
                let (h, o) = whole_tree(exact, next, r - 1, different);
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
        let early = e.rules.early;
        let mut proven = false;
        let t = search(&mut e, &start, |t| {
            assert!(!(early && proven), "{what}: round {} came after the proof", t.rounds);
            let root = &t.nodes[t.root];
            proven = proves(&root.q, t.whole_set);
            for a in 0..q.len() {
                assert!(inside(q[a], root.q[a]), "{what}: round {}: value {} of action {a} outside {:?}", t.rounds, q[a], root.q[a]);
                assert!(!(root.dropped[a] && best[a]), "{what}: round {}: a best action was dropped: {q:?}", t.rounds);
            }
        });
        rows.insert(method, e.spent);
        assert_eq!(e.spent, e.work.iter().flat_map(|w| w.rows).sum::<u64>());
        let root = &t.nodes[t.root];
        let (certain, plausible) = plausible_sets(&root.q, TIE_TOLERANCE, e.plans[0].rounding).unwrap();
        let leader = leader(&root.q);
        assert!(best[leader], "{what}: the leader {leader} is not a best action of {q:?}");
        if early {
            let slack = 2e-9 * max(1.0, root.q[leader].0.abs());
            assert!((0..q.len()).all(|a| a == leader || root.q[a].1 <= root.q[leader].0 + slack), "{what}: an end without a proof: {:?}", root.q);
        } else if e.rules.whole_set {
            assert!(certain == plausible || root.solved, "{what}: an end without a proof");
            assert_eq!(plausible, best, "{what}: the set of best actions of {q:?} from {:?}", root.q);
        } else {
            assert!(root.solved && root.hi - root.lo <= e.plans[0].epsilon, "{what}: an end with an open value");
        }
        check_counts(case, &e, &t, &what);
        if method == "planner" || method == "planner-timed" {
            check_planner(case, &e, &t, &m, &what);
        }
        if deep {
            for h in &t.nodes {
                check_history(h, &mut exact, &what);
            }
        }
        check_laws(case, &e, &t, &mut exact, &what, deep);
    }
    // A free table changes the search in nothing.
    if let (Some(x), Some(y)) = (rows.get("bb-early-free"), rows.get("bb-early-sequences")) {
        assert_eq!(x, y, "{}: a free table", case.name);
    }
    // The timed program does the same with fewer products.
    if let (Some(x), Some(y)) = (rows.get("planner-timed"), rows.get("planner")) {
        assert!(x <= y, "{}: the timed program needs {x} products, the one before {y}", case.name);
    }
    // An early end cuts a search short, so it saves products if each search stands alone: i's own at level 1, those of models that are solved exactly,
    // and all of them if they are kept apart. Searches that share their histories go on from what the one before has left, so they may take other ways
    // and need more.
    for (early, late, alone) in [("bb-early", "bb-repeat", false), ("bb-early-sequences", "bb", false), ("bb-early-apart", "bb-repeat-apart", true), ("hsvi-early", "hsvi", true)] {
        if let (Some(x), Some(y)) = (rows.get(early), rows.get(late)) {
            assert!(x <= y || !alone && case.level > 1, "{}: {early} needs {x} products, {late} {y}", case.name);
            LONGER.fetch_add((x > y) as usize, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if deep && methods.contains(&"bb") && whole_tree(&mut exact, &m, case.horizon, &mut FxHashMap::default()).0 < 100_000 {
        check_without_dropping(case, &mut exact, &m, &q, rows["bb"]);
    }
    true
}

/// The counters of i's own level against its tree, and the models met against the beliefs of i that were formed.
fn check_counts(case: &Case, e: &Engine, t: &Tree, what: &str) {
    let (w, m) = (&e.work[case.level], &t.nodes[t.root].model);
    if e.rules.merge {
        for (level, graph) in e.graphs.iter().enumerate().take(case.level).skip(1) {
            assert_eq!(e.work[level].histories, if e.rules.exact_models { e.store.values.keys().filter(|x| e.level_of(x.0) == level).count() } else { graph.nodes.len() } as u64, "{what}: histories at level {level}");
        }
        let mut kinds = Kinds::default();
        let models: FxHashMap<u32, Rc<Model>> = e.store.first.values().map(|x| (x.cid, x.clone())).collect();
        assert_eq!(models.values().map(|x| kinds.of(x)).collect::<FxHashSet<_>>().len(), models.len(), "{what}: two beliefs that are one");
        // The models met are those in the beliefs of the histories one level up, whatever these beliefs were formed for.
        for level in (2..=case.level).filter(|_| !e.rules.exact_models && !e.rules.two_steps) {
            let nodes = if level == case.level { &t.nodes } else { &e.graphs[level].nodes };
            let met: FxHashSet<u32> = nodes.iter().flat_map(|h| h.model.belief.as_ref().unwrap().mass.iter().map(|x| x.1.cid)).collect();
            assert_eq!(met, e.work[level - 1].met, "{what}: models met at level {}", level - 1);
        }
    }
    let opened: usize = t.nodes.iter().map(|h| h.opened.iter().filter(|&&x| x).count()).sum();
    assert_eq!((w.histories, w.openings, w.rounds), (t.nodes.len() as u64, opened as u64, t.rounds), "{what}: histories, openings, rounds");
    assert_eq!(e.spent, e.work.iter().flat_map(|w| w.rows).sum::<u64>(), "{what}: products");
    assert_eq!(e.looks, e.work.iter().map(|w| w.lookups).sum::<u64>(), "{what}: look-ups");
    let formed = e.store.opened.values().flat_map(|x| x.iter().map(|y| &y.2)).chain(e.store.successors.values());
    let own: Vec<&Rc<Model>> = formed.filter(|x| x.frame.level == case.level).collect();
    let different: FxHashSet<u32> = own.iter().map(|x| x.cid).collect();
    assert!(w.beliefs as usize >= different.len() && w.updates == 0, "{what}: beliefs");
    if case.level == 2 {
        let met: FxHashSet<u32> = own.iter().copied().chain([m]).flat_map(|x| x.belief.as_ref().unwrap().mass.iter().map(|y| y.1.cid)).collect();
        assert_eq!(met, e.work[1].met, "{what}: models met");
        assert!(e.store.laws.keys().all(|cid| met.contains(cid)), "{what}: a model was solved that no belief holds");
    }
    assert_eq!(e.work[1..case.level].iter().map(|w| w.by_tables + w.searched).sum::<u64>(), e.store.laws.len() as u64, "{what}: models solved");
}

/// The actions of every model of j that a search asked for, against the exact solver; with `deep` also every history of their searches, and a search of
/// each on its own.
fn check_laws(case: &Case, e: &Engine, t: &Tree, exact: &mut Exact, what: &str, deep: bool) {
    let mut models: IndexMap<u32, Rc<Model>> = IndexMap::new();
    let mut open: Vec<Rc<Belief>> = t.nodes.iter().map(|h| h.model.belief.clone().unwrap()).collect();
    while let Some(b) = open.pop() {
        for (_, other, _) in b.mass.iter().filter(|x| x.1.frame.level > 0) {
            if models.insert(other.cid, other.clone()).is_none() {
                open.push(other.belief.clone().unwrap());
            }
        }
    }
    let first: Vec<(u64, u64)> = e.work.iter().map(|w| (w.by_tables, w.searched)).collect();
    let mut again = vec![(0, 0); first.len()];
    for (cid, other) in &models {
        let Some(law) = e.store.laws.get(cid).cloned() else { continue };
        let right = belief::action_distribution(exact, other).unwrap();
        assert_eq!(law[..], right[..], "{what}: the actions of a model of j at level {}", other.frame.level);
        if deep && !e.rules.exact_models {
            let new = || Engine::new(case.physics.clone(), case.level, case.horizon, e.rules, u64::MAX);
            let mut alone = new();
            let start = alone.plant(other, true).unwrap();
            let level = other.frame.level;
            if alone.ended(&start).unwrap() && !start.nodes[start.root].opened.contains(&true) { again[level].0 += 1 } else { again[level].1 += 1 }
            let (early, mut proven) = (e.rules.early, false);
            let tree = follow(&mut new(), other, true, |t| {
                assert!(!(early && proven), "{what}: round {} at a model of j came after the proof", t.rounds);
                proven = proves(&t.nodes[t.root].q, true);
            });
            tree.nodes.iter().for_each(|h| check_history(h, exact, what));
        }
    }
    if deep {
        e.graphs.iter().flat_map(|graph| &graph.nodes).for_each(|h| check_history(h, exact, what));
    }
    // The beliefs of the last two steps are no histories of the tree when both are solved at once: their models are not seen here.
    let all = e.store.laws.keys().all(|cid| models.contains_key(cid));
    for level in 1..first.len() - 1 {
        if deep && !e.rules.exact_models {
            assert!(again[level].0 <= first[level].0 && again[level].1 <= first[level].1, "{what}: settled by tables or searched at level {level}");
            assert!(!all || again[level] == first[level], "{what}: settled by tables or searched at level {level}: {again:?} is not {first:?}");
        }
    }
}

/// Without dropping, `bb` makes the whole tree and nothing else, once for every different belief unless equal histories are kept apart, and its values
/// are the exact ones; with dropping it never does more.
fn check_without_dropping(case: &Case, exact: &mut Exact, m: &Rc<Model>, q: &[f64], rows_with_dropping: u64) {
    let (mut all, mut kinds) = (FxHashMap::default(), Kinds::default());
    let whole = whole_tree(exact, m, case.horizon, &mut all);
    let different: FxHashSet<(usize, usize)> = all.iter().map(|(&(_, r), m)| (kinds.of(m), r)).collect();
    for (method, all) in [("bb-whole", (different.len(), different.len() * q.len())), ("bb-whole-apart", whole)] {
        let (mut e, start) = engine(case, method);
        let t = search(&mut e, &start, |_| {});
        assert_eq!((t.nodes.len(), t.nodes.iter().map(|h| h.opened.iter().filter(|&&x| x).count()).sum()), all, "{} {method}: the whole tree", case.name);
        let root = &t.nodes[t.root];
        assert!(q.iter().zip(&root.q).all(|(&x, b)| inside(x, *b) && b.1 - b.0 <= 1e-9 * max(1.0, x.abs())), "{}: {:?} is not {q:?}", case.name, root.q);
        let (mut b, start) = engine(case, if method == "bb-whole" { "bb" } else { "bb-apart" });
        let cut = search(&mut b, &start, |_| {});
        assert!(cut.nodes.len() <= t.nodes.len() && rows_with_dropping <= e.spent, "{}: more than the whole tree", case.name);
        for (w, all) in b.work.iter().zip(&e.work) {
            assert!(w.histories <= all.histories && w.openings <= all.openings && w.rounds <= all.rounds && w.met.len() <= all.met.len(), "{} {method}: more than the whole tree", case.name);
        }
    }
}

/// `planner` and `planner-timed` against our planner itself: the same tree, the same bounds to the last bit, the same stores and the same counts.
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
    let (theirs, mine) = (bank.laws.len(), e.store.outlooks.len());
    let right = match (e.rules.all_outlooks, TIMED) {
        (true, true) => theirs <= mine,
        (false, false) => theirs >= mine,
        _ => theirs == mine,
    };
    assert!(right, "{what}: {mine} observation probabilities, our planner has {theirs}");
    if !e.rules.all_outlooks {
        // Those of the actions that were followed, at the root also of those that the bounds closed.
        let own: FxHashSet<u32> = t.nodes.iter().map(|h| h.model.cid).collect();
        let closed = |k: usize, a: usize| k == t.root && t.nodes[k].solved && t.nodes[k].q[a].1 - t.nodes[k].q[a].0 <= e.plans[0].epsilon;
        let read: FxHashSet<(u32, usize)> = (0..t.nodes.len()).flat_map(|k| (0..e.plans[0].n).filter(move |&a| t.nodes[k].opened[a] || closed(k, a)).map(move |a| (t.nodes[k].model.cid, a))).collect();
        assert!(e.store.outlooks.keys().all(|k| !own.contains(&k.0) || read.contains(k)), "{what}: observation probabilities that our planner does not read");
    }
    for (key, mine) in &e.store.outlooks {
        let Some(law) = bank.laws.get(key) else {
            assert!(e.rules.all_outlooks && TIMED, "{what}: observation probabilities that our planner has not made");
            continue;
        };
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

/// Every method on small random domains at levels 1 to 3, in four parts.
fn random_domains(part: i64) {
    let mut checked = [0; 4];
    for seed in (0..60).filter(|seed| seed % 4 == part) {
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
    assert!(checked[1..].iter().all(|&n| n > 12), "{checked:?}");
}

#[test]
fn small_random_domains_1() {
    random_domains(0);
}

#[test]
fn small_random_domains_2() {
    random_domains(1);
}

#[test]
fn small_random_domains_3() {
    random_domains(2);
}

#[test]
fn small_random_domains_4() {
    random_domains(3);
}

/// Domain, level, horizon, steps of history, beliefs.
fn a_few(groups: &[(&str, usize, usize, usize, usize)]) {
    for &(name, level, horizon, steps, want) in groups {
        let mut checked = 0;
        for case in cases(name, &variants::physics(name).unwrap(), level, horizon, steps, want) {
            checked += check(&case, &[&LADDER[..], &OTHERS[..]].concat(), true) as usize;
        }
        assert!(checked > 0, "no problem of {name} at level {level} was checked");
        belief::reset();
    }
}

#[test]
fn a_few_of_tiger_and_uav() {
    a_few(&[
        ("tiger-joint-v1", 1, 3, 1, 3),
        ("tiger-joint-v2", 2, 2, 2, 3),
        ("tiger-joint-v3", 2, 3, 1, 2),
        ("tiger-joint-v4", 3, 2, 1, 2),
        ("uav-v1", 1, 3, 2, 3),
        ("uav-v3", 2, 2, 1, 3),
        ("uav-v2", 3, 1, 1, 2),
    ]);
}

#[test]
fn a_few_of_runner_chaser_and_pursuit_evasion() {
    a_few(&[
        ("rc-cap4-v1", 1, 5, 1, 3),
        ("rc-cap4-v2", 2, 5, 1, 3),
        ("rc-cap7-v1", 2, 6, 2, 3),
        ("pe-r2-v1", 2, 4, 2, 2),
        ("pe-r56-v2", 1, 5, 3, 2),
    ]);
}

/// Two thousand problems over the five domains at levels 1 to 3 and horizons 1 to the study's. PART=k/n takes every n-th of them.
#[test]
#[ignore]
fn two_thousand_problems() {
    let part = std::env::var("PART").unwrap_or("1/1".into());
    let (k, n) = part.split_once('/').map(|(k, n)| (k.parse::<usize>().unwrap(), n.parse::<usize>().unwrap())).unwrap();
    assert!(known().is_some(), "KNOWN_BELIEFS=LIST is needed here");
    let names = |base: &str, last: usize| (1..=last).map(|v| format!("{base}-v{v}")).collect::<Vec<_>>();
    let pe: Vec<String> = [2, 5, 23, 54, 56, 59].iter().flat_map(|r| names(&format!("pe-r{r}"), 2)).collect();
    // Domain, its variants, level, horizons, steps, beliefs for each.
    let mut groups: Vec<(&str, Vec<String>, usize, Vec<usize>, Vec<usize>, usize)> = Vec::new();
    let mut add = |domain, names: Vec<String>, level, horizons: std::ops::RangeInclusive<usize>, steps: std::ops::RangeInclusive<usize>, want| {
        groups.push((domain, names, level, horizons.collect(), steps.collect(), want));
    };
    add("tiger", names("tiger-joint", 4), 1, 1..=3, 0..=3, 4);
    add("tiger", names("tiger-joint", 4), 2, 1..=3, 0..=2, 4);
    add("tiger", names("tiger-joint", 4), 3, 1..=2, 0..=1, 3);
    add("tiger", names("tiger-joint", 2), 3, 3..=3, 0..=1, 1);
    add("uav", names("uav", 4), 1, 1..=3, 0..=3, 4);
    add("uav", names("uav", 4), 2, 1..=2, 0..=2, 4);
    add("uav", names("uav", 4), 2, 3..=3, 0..=1, 2);
    add("uav", names("uav", 4), 3, 1..=1, 0..=1, 2);
    add("uav", names("uav", 2), 3, 2..=2, 0..=0, 1);
    add("rc", names("rc-cap4", 2), 1, 1..=9, 0..=4, 3);
    add("rc", names("rc-cap7", 8), 1, 1..=9, 0..=4, 2);
    add("rc", names("rc-cap4", 2), 2, 1..=9, 0..=3, 3);
    add("rc", names("rc-cap7", 8), 2, 1..=9, 0..=3, 2);
    add("rc", names("rc-cap4", 2), 3, 1..=9, 0..=1, 2);
    add("rc", names("rc-cap7", 4), 3, 1..=9, 0..=1, 1);
    add("pe", pe.clone(), 1, 1..=6, 0..=3, 2);
    add("pe", pe.clone(), 2, 1..=6, 0..=3, 2);
    add("pe", pe, 3, 1..=6, 0..=1, 1);
    add("wumpus", names("wumpus3", 2), 1, 1..=2, 0..=3, 5);
    add("wumpus", names("wumpus3", 2), 2, 1..=2, 1..=3, 3);
    let (mut checked, mut left_out, mut index) = (std::collections::BTreeMap::new(), std::collections::BTreeMap::new(), 0);
    for (domain, names, level, horizons, steps, want) in groups {
        for name in names {
            for &horizon in &horizons {
                for &steps in &steps {
                    index += 1;
                    if index % n != k % n {
                        continue;
                    }
                    for case in cases(&name, &variants::physics(&name).unwrap(), level, horizon, steps, want) {
                        // The whole tree tells whether a second look at every history can be afforded.
                        let (mut e, m) = engine(&case, "exact");
                        e.limit = 150_000;
                        let small = e.decide(&m, None).0.is_ok();
                        // On the larger ones without the variants that only repeat the work of another method.
                        let repeats = |name: &str| name.ends_with("-apart") || name == "hsvi-sequences" || name == "bb-early-free";
                        let methods: Vec<&str> = LADDER.iter().chain(&OTHERS).copied().filter(|name| small || !repeats(name)).collect();
                        let done = check(&case, &methods, small);
                        *(if done { &mut checked } else { &mut left_out }).entry((domain, level)).or_insert(0) += 1;
                    }
                    belief::reset();
                }
            }
        }
    }
    println!("part {part}: problems checked by domain and level {checked:?}, in all {}; no exact answer {left_out:?}; an early end needed more products on {LONGER:?}", checked.values().sum::<i32>());
}

/// The example of the dissertation (Figure 5.4): the order of the steps under the printed bounds of three actions.
#[test]
fn order_of_the_steps_in_the_published_example() {
    let physics = variants::physics("tiger-joint-v1").unwrap();
    let e = Engine::new(physics.clone(), 2, 3, Rules::named("bb").unwrap(), u64::MAX);
    let plan = e.plans[0];
    let mut b0 = History {
        model: build(&physics, 2),
        r: 3,
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
        q: vec![(150.0, 300.0), (100.0, 175.0), (200.0, 250.0)],
        dropped: vec![false; 3],
        solved: false,
        branches: vec![],
        opened: vec![false; 3],
        complete: vec![false; 3],
        round: 0,
    };
    let step = |b0: &mut History, values, dropped: [bool; 3], next: usize| {
        e.drop(&plan, b0).unwrap();
        e.close(&plan, b0).unwrap();
        assert_eq!(((b0.lo, b0.hi), &b0.dropped[..], b0.solved), (values, &dropped[..], false));
        assert_eq!((e.choose(b0, true).unwrap(), e.choose(b0, false).unwrap()), (next, next));
    };
    step(&mut b0, (200.0, 300.0), [false, true, false], 0);
    b0.q[0] = (175.0, 225.0);
    step(&mut b0, (200.0, 250.0), [false, true, false], 2);
    b0.q[2] = (230.0, 240.0);
    step(&mut b0, (230.0, 240.0), [true, true, false], 2);
    b0.q[2] = (236.0, 236.0);
    e.close(&plan, &mut b0).unwrap();
    assert!(b0.solved && (b0.lo, b0.hi) == (236.0, 236.0));
}

/// The ends at given bounds: what they prove for one best action of i and for the set of best actions of a model.
#[test]
fn ends_at_given_bounds() {
    let physics = variants::physics("tiger-joint-v1").unwrap();
    // Bounds of three actions; does the published end, does the early end, for one action and for the set?
    for (q, one, set) in [
        ([(1.0, 9.0), (0.0, 0.5), (0.0, 1.0)], true, false),
        ([(1.0, 9.0), (0.0, 0.5), (0.0, 0.9)], true, true),
        ([(1.0, 9.0), (0.0, 1.1), (0.0, 0.9)], false, false),
        ([(1.0, 9.0), (0.0, 0.9), (0.0, 1.1)], false, false),
        ([(5.0, 5.0), (5.0, 5.0), (0.0, 1.0)], true, true),
        ([(5.0, 5.0), (4.0, 5.0), (0.0, 1.0)], true, false),
        ([(5.0, 5.0), (5.0, 6.0), (0.0, 1.0)], true, false),
        ([(5.0, 5.0), (4.0, 5.0 - 5e-10), (0.0, 1.0)], true, false),
        ([(5.0, 5.0), (4.0, 5.0 - 5e-8), (0.0, 1.0)], true, true),
        ([(5.0, 5.0), (5.0 - 5e-10, 5.0 - 5e-10), (0.0, 1.0)], true, true),
        ([(2.0, 3.0), (2.0, 3.0), (2.0, 3.0)], false, false),
    ] {
        for method in ["bb-early", "bb-repeat"] {
            let e = Engine::new(physics.clone(), 2, 3, Rules::named(method).unwrap(), u64::MAX);
            for whole_set in [false, true] {
                let mut root = History {
                    model: build(&physics, 2),
                    r: 3,
                    lo: f64::NEG_INFINITY,
                    hi: f64::INFINITY,
                    q: q.to_vec(),
                    dropped: vec![false; 3],
                    solved: false,
                    branches: vec![],
                    opened: vec![false; 3],
                    complete: vec![false; 3],
                    round: 0,
                };
                e.drop(&e.plans[0], &mut root).unwrap();
                e.close(&e.plans[0], &mut root).unwrap();
                let closed = root.solved;
                let end = e.ended(&Tree { nodes: vec![root], whole_set, rounds: 1, ..Tree::default() }).unwrap();
                let expected = match (method, whole_set) {
                    ("bb-early", false) => one,
                    ("bb-early", true) => set,
                    // As published: the value is closed; for the set all that may be best is closed too.
                    (_, false) => closed,
                    _ => closed && set,
                };
                assert_eq!(end, expected, "{method}, whole set {whole_set}: {q:?}");
            }
        }
    }
}

/// The tables bound every value of every history with rewards of both signs, for each action of one's own; the printed ones do so only after the
/// smallest reward has been taken off every step.
#[test]
fn tables_bound_values_of_any_sign() {
    let mut broken = 0;
    for seed in 100..160 {
        let physics = random(seed);
        let mut exact = Exact::new(physics.clone(), 3, GAMMA, REFERENCE_BRANCHES, 200_000);
        let start = build(&physics, 2);
        let mut histories = vec![(start, 3)];
        let mut k = 0;
        while k < histories.len() {
            let (m, r) = histories[k].clone();
            k += 1;
            for a in 0..physics.n_actions(0) {
                if r > 1 {
                    histories.extend(exact.branches(&m, a).unwrap().successors.iter().map(|x| (x.2.clone(), r - 1)));
                }
            }
        }
        for method in ["bb", "bb-repeat", "bb-shifted", "bb-printed", "s1", "s1r"] {
            let mut e = Engine::new(physics.clone(), 2, 3, Rules::named(method).unwrap(), u64::MAX);
            for (m, r) in &histories {
                let (q, start) = (exact.q_values(m, *r).unwrap(), e.start(m, *r).unwrap());
                let holds = (0..q.len()).all(|a| inside(q[a], start.q[a]));
                if method == "bb-printed" {
                    broken += !holds as usize;
                } else {
                    assert!(holds, "random-{seed} {method}: {q:?} outside {:?} with {r} steps to go", start.q);
                }
            }
        }
        belief::reset();
    }
    assert!(broken > 0, "the printed tables should fail for values below zero");
}

/// The tables by their definitions, written a second time without a store: `low` is the value of one sequence of own actions, `high` of one first
/// action. `known`: the other agent acts uniformly.
struct Definition {
    physics: Rc<dyn Physics>,
    tables: Tables,
    /// What is taken off every reward.
    shift: f64,
}

impl Definition {
    fn reward(&self, s: u32, a: usize, b: usize) -> f64 {
        self.physics.transition(s, [a, b]).iter().map(|t| t.p * t.r[0]).sum()
    }
    /// The probabilities of the next states: all of them, the other agent acting `b`.
    fn next(&self, s: u32, a: usize, b: usize, to: u32) -> f64 {
        self.physics.transition(s, [a, b]).iter().filter(|t| t.to == to).map(|t| t.p).sum()
    }
    fn seen(&self, to: u32, a: usize, b: usize, o: u32) -> f64 {
        self.physics.observe(to, [a, b], 0).iter().filter(|x| x.0 == o).map(|x| x.1).sum()
    }
    fn states(&self, s: u32, a: usize) -> Vec<u32> {
        let mut out: Vec<u32> = (0..self.physics.n_actions(1)).flat_map(|b| self.physics.transition(s, [a, b]).iter().map(|t| t.to).collect::<Vec<_>>()).collect();
        out.sort_unstable();
        out.dedup();
        out
    }
    /// The value of zero rewards for `r` more steps after the end, once the shift is taken off.
    fn ended(&self, r: usize) -> f64 {
        (0..r).map(|k| -self.shift * GAMMA.powi(k as i32)).sum()
    }
    fn others(&self) -> std::ops::Range<usize> {
        0..self.physics.n_actions(1)
    }
    fn low(&self, s: u32, line: &[usize], known: bool) -> f64 {
        let Some((&a, rest)) = line.split_first() else { return 0.0 };
        if self.physics.terminal(s) {
            return if known || self.tables == Tables::Joint { 0.0 } else { self.ended(line.len()) };
        }
        let with = |b: usize| self.reward(s, a, b) + GAMMA * self.states(s, a).into_iter().map(|to| self.next(s, a, b, to) * self.low(to, rest, known)).sum::<f64>();
        if known {
            return self.others().map(with).sum::<f64>() / self.others().len() as f64;
        }
        if self.tables == Tables::Joint {
            return self.others().map(with).fold(f64::INFINITY, min);
        }
        let worst = self.others().map(|b| self.reward(s, a, b)).fold(f64::INFINITY, min) - self.shift;
        let least = |to| self.others().map(|b| self.next(s, a, b, to)).fold(f64::INFINITY, min);
        worst + GAMMA * self.states(s, a).into_iter().map(|to| least(to) * self.low(to, rest, known)).sum::<f64>()
    }
    fn high(&self, s: u32, a: usize, r: usize, known: bool) -> f64 {
        if r == 0 {
            return 0.0;
        }
        if self.physics.terminal(s) {
            return if known || self.tables == Tables::Joint { 0.0 } else { self.ended(r) };
        }
        // For each observation the best next action, given the weight of every next state.
        let later = |weight: &dyn Fn(u32, u32) -> f64| -> f64 {
            let alive: Vec<u32> = self.states(s, a).into_iter().filter(|&to| !self.physics.terminal(to)).collect();
            let each = |o: u32, k: usize| alive.iter().map(|&to| weight(to, o) * self.high(to, k, r - 1, known)).sum::<f64>();
            self.physics.all_observations(0).iter().map(|&o| (0..self.physics.n_actions(0)).map(|k| each(o, k)).fold(f64::NEG_INFINITY, max)).sum()
        };
        let both = |b: usize, to: u32, o: u32| self.next(s, a, b, to) * self.seen(to, a, b, o);
        let n = self.others().len() as f64;
        if known {
            let reward = self.others().map(|b| self.reward(s, a, b)).sum::<f64>() / n;
            return reward + GAMMA * later(&|to, o| self.others().map(|b| both(b, to, o)).sum::<f64>() / n);
        }
        if self.tables == Tables::Joint {
            return self.others().map(|b| self.reward(s, a, b) + GAMMA * later(&|to, o| both(b, to, o))).fold(f64::NEG_INFINITY, max);
        }
        let most = |f: &dyn Fn(usize) -> f64| self.others().map(f).fold(f64::NEG_INFINITY, max);
        let over: f64 = self.states(s, a).into_iter().filter(|&to| self.physics.terminal(to)).map(|to| most(&|b| self.next(s, a, b, to)) * self.ended(r - 1)).sum();
        most(&|b| self.reward(s, a, b)) - self.shift + GAMMA * (over + later(&|to, o| most(&|b| self.next(s, a, b, to)) * most(&|b| self.seen(to, a, b, o))))
    }
}

#[test]
fn tables_by_their_definitions() {
    let near = |x: f64, y: f64| (x - y).abs() <= 1e-9 * max(1.0, x.abs());
    let mut compared = 0;
    for seed in 200..225 {
        let physics = random(seed);
        let n = physics.n_actions(0);
        let states: Vec<u32> = physics.initial().iter().map(|x| x.0).collect();
        // Unequal weights; half of the states also hold a part whose other agent is at level 0.
        let mut mass: Mass = Vec::new();
        for (k, &s) in states.iter().enumerate() {
            mass.push(((s, false), (k + 1) as f64));
            if k % 2 == 0 {
                mass.push(((s, true), 0.5));
            }
        }
        let total: f64 = mass.iter().map(|x| x.1).sum();
        mass.iter_mut().for_each(|x| x.1 /= total);
        for method in ["bb", "bb-repeat", "bb-shifted", "bb-printed"] {
            let mut e = Engine::new(physics.clone(), 2, 3, Rules::named(method).unwrap(), u64::MAX);
            let shift = if method == "bb-shifted" { min(0.0, physics.reward_bounds(0).0) } else { 0.0 };
            let d = Definition { physics: physics.clone(), tables: e.rules.tables, shift };
            for r in 1..=3 {
                let back = |known: bool| if known || d.tables == Tables::Joint { 0.0 } else { -d.ended(r) };
                let bounds = e.by_tables(2, 0, r, &mass).unwrap();
                for a in 0..n {
                    let lines: Vec<Vec<usize>> = if method == "bb-repeat" {
                        vec![vec![a; r]]
                    } else {
                        (0..n.pow(r as u32 - 1)).map(|k| (0..r).map(|t| if t == 0 { a } else { k / n.pow(t as u32 - 1) % n }).collect()).collect()
                    };
                    let value = |line: &Vec<usize>| mass.iter().map(|&((s, known), w)| w * (d.low(s, line, known) + back(known))).sum::<f64>();
                    let (x, y) = (lines.iter().map(value).fold(f64::NEG_INFINITY, max), mass.iter().map(|&((s, known), w)| w * (d.high(s, a, r, known) + back(known))).sum::<f64>());
                    assert!(near(bounds[a].0, x) && near(bounds[a].1, y), "random-{seed} {method}: action {a} with {r} steps: {:?} is not ({x}, {y})", bounds[a]);
                    compared += 1;
                }
            }
        }
    }
    println!("tables compared at {compared} actions");
}

/// The products of a decision counted a second time, from what it computed and by the definition in words.
#[test]
fn products_counted_twice() {
    for (name, level, horizon, steps) in [("tiger-joint-v3", 2, 3, 1), ("tiger-joint-v1", 3, 2, 0), ("uav-v4", 2, 2, 1), ("rc-cap4-v2", 2, 6, 1), ("pe-r5-v1", 2, 4, 2)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps, 2) {
            for method in LADDER.iter().chain(&OTHERS) {
                let (mut e, m) = engine(&case, method);
                e.decide(&m, None).0.unwrap();
                let m = e.whole(&m).unwrap();
                assert_eq!(count_again(&e, &m), e.spent, "{} {method}: products", case.name);
                let read = e.work.iter().map(|w| w.bookkeeping.get()).sum::<u64>();
                assert!(read > 0, "{} {method}: numbers read", case.name);
                if *method == "exact" {
                    assert_eq!(read, read_by_enumeration(&e), "{}: numbers read", case.name);
                }
                if !e.rules.habits && *method != "exact" {
                    assert_eq!(lookups_again(&e, &m), e.looks, "{} {method}: look-ups", case.name);
                }
            }
        }
        belief::reset();
    }
}

fn count_again(e: &Engine, start: &Rc<Model>) -> u64 {
    let mut models: FxHashMap<u32, Rc<Model>> = FxHashMap::default();
    let mut open = vec![start.clone()];
    open.extend(e.store.successors.values().cloned());
    open.extend(e.store.opened.values().flat_map(|x| x.iter().map(|y| y.2.clone())));
    while let Some(m) = open.pop() {
        if models.insert(m.cid, m.clone()).is_none() {
            open.extend(m.belief.iter().flat_map(|b| b.mass.iter().map(|x| x.1.clone())));
        }
    }
    // Every (action of j, next state) of an atom of `m` under `a`: what follows it.
    let sum = |cid: &u32, a: usize, ended: bool, each: &dyn Fn(u32, Joint, usize, bool) -> usize| -> u64 {
        let m = &models[cid];
        let me = m.frame.agent;
        let mut n = 0;
        for (state, other, _) in &m.belief.as_ref().unwrap().mass {
            let law = if other.frame.level == 0 { e.uniform[1 - me].clone() } else { e.store.laws[&other.cid].clone() };
            for &(b, _) in law.iter() {
                let joint = joint(me, a, b);
                let next = e.physics.transition(*state, joint);
                n += if ended { 1 } else { next.iter().filter(|t| !e.physics.terminal(t.to)).map(|t| each(t.to, joint, me, other.frame.level > 0)).sum::<usize>() };
            }
        }
        n as u64
    };
    let seen = |to, joint, agent| e.physics.observe(to, joint, agent);
    let rewards = e.store.rewards.keys().map(|(cid, a)| sum(cid, *a, true, &|_, _, _, _| 0)).sum::<u64>();
    let outlooks = e.store.outlooks.keys().map(|(cid, a)| sum(cid, *a, false, &|to, j, me, _| seen(to, j, me).len())).sum::<u64>();
    let opened = e.store.opened.keys().map(|(cid, a)| sum(cid, *a, false, &|to, j, me, deep| seen(to, j, me).len() * if deep { seen(to, j, 1 - me).len() } else { 1 })).sum::<u64>();
    let single = e.store.successors.keys().filter(|(cid, a, _)| !e.store.opened.contains_key(&(*cid, *a)) || e.rules.enumerate);
    let single = single.map(|(cid, a, o)| sum(cid, *a, false, &|to, j, me, deep| 1 + if deep && seen(to, j, me).iter().any(|x| x.0 == *o) { seen(to, j, 1 - me).len() } else { 0 }));
    rewards + outlooks + opened + single.sum::<u64>()
}

/// The numbers that an enumeration reads beside its products: the values of all actions of every child, and those of every model at its best actions.
fn read_by_enumeration(e: &Engine) -> u64 {
    let n = |cid: u32, r: usize| e.store.values[&(cid, r)].len();
    let children = |cid: u32, r: usize| -> usize {
        e.store.opened.iter().filter(|x| x.0.0 == cid).flat_map(|x| x.1.iter()).map(|x| n(x.2.cid, r - 1)).sum()
    };
    let inner = e.store.values.keys().filter(|x| x.1 > 1).map(|&(cid, r)| children(cid, r)).sum::<usize>();
    (inner + e.store.laws.keys().map(|&cid| n(cid, e.horizon)).sum::<usize>()) as u64
}

/// The numbers read in the first round of the published method, by hand: an action is opened at the root and nothing else happens.
#[test]
fn numbers_read_in_one_round() {
    let physics = variants::physics("tiger-joint-v1").unwrap();
    for method in ["bb-apart", "bb"] {
        let mut e = Engine::new(physics.clone(), 1, 3, Rules::named(method).unwrap(), u64::MAX);
        let n = e.plans[0].n;
        let mut t = e.plant(&build(&physics, 1), false).unwrap();
        // The sums of all sequences are compared where a mass lies at several states, once for each belief.
        let sums = |t: &Tree, histories: std::ops::RangeInclusive<usize>| -> usize {
            let beliefs: FxHashMap<u32, &History> = histories.map(|k| (t.nodes[k].model.cid, &t.nodes[k])).collect();
            beliefs.values().filter(|h| h.r > 1 && h.model.belief.as_ref().unwrap().mass.len() > 1).map(|h| n.pow(h.r as u32)).sum()
        };
        // A new history: both ends of every action to see what may be dropped, and again for its value.
        let new = 4 * n;
        let before = e.work[1].bookkeeping.get() as usize;
        assert_eq!(before, new + sums(&t, 0..=0), "{method}: the first bounds");
        e.round(&mut t).unwrap();
        // Equal children are one history if they are not kept apart.
        let (children, histories) = (t.nodes[0].branches.iter().map(|x| x.len()).sum::<usize>(), t.nodes.len() - 1);
        assert!(histories > 1 && if e.rules.merge { histories < children } else { histories == children });
        // The root's choice; the new histories; the action's interval from its children; what may be dropped at the root, and its value.
        let renewed = 2 * children + 4 * n;
        let mut round = 4 * n + histories * new + sums(&t, 1..=histories) + renewed;
        if e.rules.merge {
            // The root is brought up to date once more, in case other ways have led to its children.
            round += renewed;
        }
        assert_eq!(e.work[1].bookkeeping.get() as usize - before, round, "{method}: a round with {children} new histories");
    }
}

/// When a round comes to a history that other ways lead to as well, its open actions first take over what their children know by then.
#[test]
fn a_round_brings_its_histories_up_to_date() {
    let mut behind = 0;
    for (name, level, horizon, steps) in [("tiger-joint-v1", 1, 3, 0), ("tiger-joint-v3", 2, 3, 1), ("uav-v1", 2, 3, 1), ("rc-cap4-v2", 2, 6, 1), ("pe-r2-v1", 2, 4, 1)] {
        for case in cases(name, &variants::physics(name).unwrap(), level, horizon, steps, 2) {
            for method in ["bb", "bb-repeat", "s1", "s2", "s3", "bb-early", "hsvi"] {
                let (mut e, m) = engine(&case, method);
                let mut t = e.plant(&m, false).unwrap();
                while !e.ended(&t).unwrap() {
                    // Before the round: what the children of every open action give.
                    let mut fresh = Vec::new();
                    for (k, h) in t.nodes.iter().enumerate() {
                        for a in (0..h.q.len()).filter(|&a| h.opened[a] && !h.dropped[a] && !h.branches[a].is_empty()) {
                            let reward = e.reward(&h.model, a).unwrap();
                            let ends = |b: &Branch| b.child.map_or((b.lo, b.hi), |c| (b.p * t.nodes[c].lo, b.p * t.nodes[c].hi));
                            let sum = |end: fn((f64, f64)) -> f64| reward + GAMMA * fsum(h.branches[a].iter().map(|b| end(ends(b))));
                            fresh.push((k, a, h.q[a], (sum(|x| x.0), sum(|x| x.1))));
                        }
                    }
                    e.round(&mut t).unwrap();
                    let gap = e.plans[0].gap;
                    for (k, a, old, new) in fresh.into_iter().filter(|x| t.nodes[x.0].round == t.stamp) {
                        let q = t.nodes[k].q[a];
                        behind += (old.0 < new.0 - gap || new.1 < old.1 - gap) as usize;
                        assert!(new.0 - gap <= q.0 && q.1 <= new.1 + gap, "{} {method}: action {a} of history {k} has {q:?} after a round, its children gave {new:?} before", case.name);
                    }
                }
            }
        }
        belief::reset();
    }
    println!("actions that were behind their children when a round came: {behind}");
    assert!(behind > 10);
}

/// The look-ups behind the first bounds of all histories: for each state of a mass the entries by first action, or by whole sequence where the mass
/// lies at several states, and those of the upper table unless both hold the same numbers; before them, with j's modeled actions, every first step.
fn lookups_again(e: &Engine, start: &Rc<Model>) -> u64 {
    let mut models: FxHashMap<u32, Rc<Model>> = FxHashMap::default();
    let mut open = vec![start.clone()];
    open.extend(e.store.successors.values().cloned());
    open.extend(e.store.opened.values().flat_map(|x| x.iter().map(|y| y.2.clone())));
    while let Some(m) = open.pop() {
        if models.insert(m.cid, m.clone()).is_none() {
            open.extend(m.belief.iter().flat_map(|b| b.mass.iter().map(|x| x.1.clone())));
        }
    }
    let entries = |agent: usize, r: usize, mass: &BTreeSet<(u32, bool)>| -> usize {
        let n = e.physics.n_actions(agent);
        let low = if e.rules.sequences && !e.rules.free && mass.len() > 1 { n.pow(r as u32) } else { n };
        mass.len() * if r == 1 && mass.iter().all(|x| x.1) { n } else { low + n }
    };
    let mut looks = 0;
    for &(cid, r) in e.store.starts.keys() {
        let (m, me) = (&models[&cid], models[&cid].frame.agent);
        let mass = &m.belief.as_ref().unwrap().mass;
        if !e.rules.modeled_step {
            looks += entries(me, r, &mass.iter().map(|x| (x.0, x.1.frame.level == 0)).collect());
            continue;
        }
        if r == 1 {
            continue;
        }
        // j's action as such, or as drawn from level 0's law: then the first steps of its actions are averaged.
        let mut behind: BTreeSet<(u32, Option<usize>)> = BTreeSet::new();
        for (s, other, _) in mass {
            if other.frame.level == 0 {
                behind.insert((*s, None));
            } else {
                behind.extend(e.store.laws[&other.cid].iter().map(|&(b, _)| (*s, Some(b))));
            }
        }
        for a in 0..e.physics.n_actions(me) {
            let mut after: FxHashMap<u32, BTreeSet<(u32, bool)>> = FxHashMap::default();
            for &(s, b) in &behind {
                let mut steps = BTreeSet::new();
                for b in b.map_or(0..e.physics.n_actions(1 - me), |b| b..b + 1) {
                    for t in e.physics.transition(s, joint(me, a, b)).iter().filter(|t| t.p > 0.0 && !e.physics.terminal(t.to)) {
                        steps.extend(e.physics.observe(t.to, joint(me, a, b), me).iter().filter(|x| x.1 > 0.0).map(|x| (x.0, t.to)));
                    }
                }
                looks += steps.len();
                steps.into_iter().for_each(|(o, to)| {
                    after.entry(o).or_default().insert((to, b.is_none()));
                });
            }
            looks += after.values().map(|mass| entries(me, r - 1, mass)).sum::<usize>();
        }
    }
    looks as u64
}

/// The products behind the table of sequences: for each state with more than one step to go, own action and law of the next state one for every
/// sequence of the later actions and every next state. The best line of one state is the best of all its lines.
#[test]
fn sequences_counted_a_second_time() {
    let mut cases: Vec<(Rc<dyn Physics>, usize)> = (0..100).map(|seed| (random(seed), 4)).collect();
    for (name, horizon) in [("tiger-joint-v1", 4), ("uav-v1", 3), ("rc-cap4-v2", 6), ("pe-r5-v1", 4)] {
        cases.push((variants::physics(name).unwrap(), horizon));
    }
    for (physics, horizon) in cases {
        for (agent, known) in [(0, false), (0, true), (1, false), (1, true)] {
            let (mut side, mut published) = (Side::new(&physics, agent, GAMMA, horizon), Published::new(0.0));
            let (n, others) = (side.n, side.others);
            let mut needed: BTreeSet<(usize, u32)> = BTreeSet::new();
            let mut open: Vec<(usize, u32)> = physics.initial().iter().map(|x| (horizon, x.0)).collect();
            for &(r, s) in &open {
                let lines = published.lines(&mut side, r, s, known);
                assert_eq!((lines.all.len(), lines.best.len()), (n.pow(r as u32), n));
                assert!((0..n).all(|a| lines.best[a] == lines.all[a * n.pow(r as u32 - 1)..(a + 1) * n.pow(r as u32 - 1)].iter().copied().fold(f64::NEG_INFINITY, max)));
                let repeated = side.repeated(r, s, known);
                assert!((0..n).all(|a| repeated[a] <= lines.best[a] + 1e-9));
            }
            let mut products = 0;
            while let Some((r, s)) = open.pop() {
                if r == 1 || !needed.insert((r, s)) {
                    continue;
                }
                for a in 0..n {
                    let law = |b: usize| -> std::collections::BTreeMap<u32, f64> {
                        physics.transition(s, joint(agent, a, b)).iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)).map(|t| (t.to, t.p)).collect()
                    };
                    let laws: Vec<_> = (0..others).map(law).collect();
                    open.extend(laws.iter().flat_map(|x| x.keys().map(|&to| (r - 1, to))));
                    let sizes: usize = if known {
                        laws.iter().flat_map(|x| x.keys()).collect::<BTreeSet<_>>().len()
                    } else {
                        (0..others).filter(|&b| laws.iter().position(|x| *x == laws[b]) == Some(b)).map(|b| laws[b].len()).sum()
                    };
                    products += sizes * n.pow(r as u32 - 1);
                }
            }
            assert_eq!(published.made, products as u64, "{} agent {agent}, level 0 {known}", physics.name());
        }
    }
}

/// The trace: one line for the first bounds and one after every round; its regret is never below the true one, no counter falls, the last line holds
/// the counts of the decision (`planner-timed` values its root once more after it), and a decision without it does the same work.
#[test]
fn traces_follow_the_search() {
    for (name, level, horizon, steps) in [("tiger-joint-v2", 2, 3, 1), ("tiger-joint-v4", 3, 2, 0), ("uav-v1", 2, 2, 1), ("rc-cap7-v3", 2, 7, 1)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps, 2) {
            for method in LADDER.iter().chain(&OTHERS[..OTHERS.len() - 1]) {
                let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
                let (mut plain, m) = engine(&case, method);
                let q = exact.q_values(&m, horizon).unwrap();
                let (_, bounds, rounds) = plain.decide(&m, None);
                let (mut e, m) = engine(&case, method);
                let mut lines = Vec::new();
                assert_eq!(e.decide(&m, Some(&mut lines)).1, bounds);
                assert_eq!((lines.len() as u64, plain.spent, work_json(&plain.work)), (rounds + 1, e.spent, work_json(&e.work)), "{} {method}", case.name);
                let sum = |line: &J, key: &str| line[key].as_array().map_or_else(|| line[key].as_u64().unwrap(), |x| x.iter().map(|y| y.as_u64().unwrap()).sum());
                for (k, line) in lines.iter().enumerate() {
                    let leader = (0..q.len()).find(|&a| physics.action_name(0, a) == line["leader"].as_str().unwrap()).unwrap();
                    assert!(line["round"].as_u64() == Some(k as u64) && line["regret"].as_f64().unwrap() >= max_first(&q) - q[leader] - 1e-9, "{} {method}: {line}", case.name);
                    for key in ["rows", "lookups", "models_met", "models_by_tables", "models_searched", "beliefs", "histories", "openings"] {
                        assert!(k == 0 || sum(&lines[k - 1], key) <= sum(line, key), "{} {method}: {key} falls in round {k}", case.name);
                    }
                }
                let (last, own) = (lines.last().unwrap(), &e.work[level]);
                assert_eq!(sum(last, "lookups"), e.work.iter().map(|w| w.lookups).sum::<u64>());
                assert!(sum(last, "rows") == e.spent || *method == "planner-timed" && sum(last, "rows") < e.spent, "{} {method}: products", case.name);
                assert_eq!((last["histories"][level - 1].as_u64(), last["openings"][level - 1].as_u64()), (Some(own.histories), Some(own.openings)));
            }
        }
        belief::reset();
    }
}

/// What reaches the limit of all products together or the limit of memory is shown as unfinished, by every method.
#[test]
fn a_limit_ends_every_method() {
    let physics = variants::physics("tiger-joint-v2").unwrap();
    let case = &cases("tiger-joint-v2", &physics, 2, 3, 1, 1)[0];
    for method in LADDER.iter().chain(&OTHERS) {
        let (mut e, m) = engine(case, method);
        e.decide(&m, None).0.unwrap();
        let tables = if e.rules.habits { 0 } else { e.table_making() };
        assert_eq!((e.looks == 0, e.table_making() == 0), (*method == "exact", *method == "exact"), "{method}");
        let all = e.spent + e.looks + tables;
        for limit in [all, all - 1, all / 2, 100] {
            let mut e = Engine::new(physics.clone(), 2, 3, Rules::named(method).unwrap(), limit);
            let end = e.decide(&m, None).0;
            assert_eq!(end.is_ok(), limit == all, "{method}: {all} products under a limit of {limit}");
            assert!(limit == all || matches!(end, Err(Error::Budget(what)) if what == "products"));
        }
        for memory in [1, 1 << 40] {
            let mut e = Engine::new(physics.clone(), 2, 3, Rules::named(method).unwrap(), u64::MAX);
            e.memory = memory;
            let end = e.decide(&m, None).0;
            assert_eq!(end.is_ok(), memory > 1, "{method}: {memory} KiB");
            assert!(end.is_ok() || matches!(end, Err(Error::Budget(what)) if what == "memory"));
        }
    }
    assert!(resident_kib() > 1000 && resident_kib() < 100_000_000);
}

/// From level 3 on an update of j can be undefined, since i's search also follows actions of i that j's model does not expect. The error says which update.
#[test]
fn an_undefined_update_is_named() {
    let physics = variants::physics("rc-cap4-v1").unwrap();
    let case = Case { name: "rc-cap4-v1 level 3 horizon 5".into(), physics, level: 3, horizon: 5, history: Vec::new() };
    for method in ["exact", "bb", "bb-early"] {
        let (mut e, m) = engine(&case, method);
        let Err(Error::Unsupported(text)) = e.decide(&m, None).0 else { panic!("{method}: an update of j has an answer") };
        assert_eq!(text, "a model of agent j at level 2 gives probability 0 to observation 50 after its own action N", "{method}");
    }
}

/// With the tables of a first decision the same decision comes out the same, with the same work and nothing to make.
#[test]
fn a_later_decision_makes_no_tables() {
    for (name, level, horizon, steps) in [("tiger-joint-v1", 2, 3, 2), ("tiger-joint-v2", 3, 2, 1), ("uav-v2", 2, 3, 1), ("rc-cap4-v1", 2, 7, 1), ("pe-r23-v1", 2, 4, 1)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps, 1) {
            for method in LADDER.iter().chain(&OTHERS) {
                let (mut e, m) = engine(&case, method);
                let decide = |e: &mut Engine| {
                    let mut lines = Vec::new();
                    let (end, bounds, rounds) = e.decide(&m, Some(&mut lines));
                    end.unwrap();
                    (bounds, rounds, e.spent, e.looks, work_json(&e.work), lines)
                };
                let first = decide(&mut e);
                let made = e.table_making();
                e.restart(Forget::Beliefs);
                let again = decide(&mut e);
                assert_eq!(first, again, "{} {method}: a later decision", case.name);
                assert_eq!((made == 0, e.table_making()), (*method == "exact", 0), "{} {method}: tables made", case.name);
                e.restart(Forget::Everything);
                assert_eq!(decide(&mut e), first);
                assert_eq!(e.table_making(), made, "{} {method}: a cold decision makes all of them", case.name);
            }
        }
        belief::reset();
    }
}

/// What the later timing asks of the commands of all methods: the first decision finds nothing of the replay, a later one the laws of the physics and the
/// tables over physical states, each with a clock of its own, and the row is the one without the second decision.
#[test]
fn every_command_makes_a_later_decision() {
    use crate::run::{Args, Problem};
    let words = |text: String| Args::parse(&text.split(' ').map(str::to_string).collect::<Vec<_>>());
    let without_clocks = |mut row: Map<String, J>| {
        let later = row.remove("again").map_or(0.0, |x| x["cpu_seconds"].as_f64().unwrap());
        row.retain(|key, _| !key.ends_with("cpu_seconds"));
        (row, later)
    };
    // Problems that belong to no study (`tests::MADE`).
    for (domain, horizon, seed, steps) in [("uav", 3, 993000, 5), ("wumpus3", 2, 993201, 3)] {
        belief::reset();
        let solve = |more: &str| crate::exact::reference_command(&words(format!("--domain {domain} --level 2 --horizon {horizon} --seed {seed} --steps {steps} --cold{more}"))).unwrap();
        let (plain, twice) = (solve(""), solve(" --again"));
        let ((row, _), (same, later)) = (without_clocks(plain.clone()), without_clocks(twice));
        assert!(row == same && later > 0.0, "{domain}: the exact solver");
        let problem = Problem::from_json(plain.clone()).unwrap();
        let plan = |more: &str| crate::planner::decide(&problem, &words(format!("--planner mcts --budget 25000 --modeled 70000 --particles 64 --profile certified --seed 5 --cold{more}"))).unwrap();
        let ((row, _), (same, later)) = (without_clocks(plan("")), without_clocks(plan(" --again")));
        assert!(row == same && later > 0.0, "{domain}: our planner with solved models");
        // The check of the belief after the replay reads the texts of its states; the decision itself reads none.
        let one = |replay: &str| {
            let row = crate::planner::one_search::decide(&problem, &words(format!("--registered --clock --again --replay {replay}"))).unwrap();
            assert!(row["cpu_seconds"].as_f64().unwrap() > 0.0 && row["again"]["cpu_seconds"].as_f64().unwrap() > 0.0);
            problem.physics.laws_stored()
        };
        let read = one("search");
        assert!(read[0] > 0 && read[1] > 0 && read[2] == 0 && one("exact") == read, "{domain}: the new search finds what its replay has read");
        let known = made::Known::read(&words("--known none".into())).unwrap();
        for method in ["bb", "bb-early", "hsvi-early"] {
            let bb = |shared: bool| {
                let how = command::How { limit: u64::MAX, memory: u64::MAX, cold: true, trace: false, again: true, shared, clock: true };
                let row = command::decision(&problem, method, Rules::named(method).unwrap(), how, &known).unwrap();
                assert!(row["cpu_seconds"].as_f64().unwrap() > 0.0 && row["again"]["cpu_seconds"].as_f64().unwrap() > 0.0);
                problem.physics.laws_stored()
            };
            let (after_one, after_own) = (bb(true), bb(false));
            let mut e = Engine::new(problem.physics.clone(), problem.level, problem.horizon, Rules::named(method).unwrap(), u64::MAX);
            let m = e.replay(&build(&problem.physics, problem.level), &problem.history).unwrap();
            problem.physics.forget_laws();
            e.restart(Forget::Everything);
            assert!(e.decide(&m, None).0.is_ok());
            let alone = problem.physics.laws_stored();
            assert!(after_one == alone && after_own == alone, "{domain} {method}: a decision finds laws that its replay has read");
        }
    }
}

// ---------------------------------------------------------------- the made problems

/// A listed belief is refused before i's decision: by the digest in the file, by the digest after the replay, and by the maker of problems.
#[test]
fn listed_beliefs_are_refused() {
    let folder = std::env::temp_dir().join(format!("bb-2017-listed-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let write = |name: &str, text: &str| {
        let path = folder.join(name);
        std::fs::write(&path, text).unwrap();
        path.display().to_string()
    };
    let words = |text: String| text.split(' ').map(str::to_string).collect::<Vec<_>>();
    let other = "0".repeat(64);
    let free = write("free.tsv", &format!("uav\t2\t3\t{other}\tstudy\n"));
    let make = |list: &str, name: &str| {
        let to = folder.join(name);
        std::fs::create_dir_all(&to).unwrap();
        main(&words(format!("--make --domain tiger-joint-v1 --level 2 --horizon 2 --steps 1 --seed 1 --tries 9 --want 1 --known {list} --folder {}", to.display()))).unwrap();
        std::fs::read_dir(&to).unwrap().map(|f| f.unwrap().path()).collect::<Vec<_>>()
    };
    let files = make(&free, "a");
    // The same file without the exact values.
    main(&words(format!("--make --no-values --domain tiger-joint-v1 --level 2 --horizon 2 --steps 1 --seed 1 --tries 9 --want 1 --known {free} --folder {}", folder.display()))).unwrap();
    let whole: Map<String, J> = serde_json::from_str(&std::fs::read_to_string(&files[0]).unwrap()).unwrap();
    let plain: Map<String, J> = serde_json::from_str(&std::fs::read_to_string(folder.join(files[0].file_name().unwrap())).unwrap()).unwrap();
    assert!(whole.contains_key("q") && plain.iter().eq(whole.iter().filter(|x| x.0 != "q")), "{plain:?}");
    let file = files[0].display().to_string();
    let text = std::fs::read_to_string(&file).unwrap();
    let problem: Map<String, J> = serde_json::from_str(&text).unwrap();
    let digest = problem["digest"].as_str().unwrap().to_string();
    // The list names another level and horizon: a belief counts whatever they are.
    let listed = write("listed.tsv", &format!("uav\t2\t3\t{other}\tstudy\ntiger-joint\t3\t9\t{digest}\tgate\n"));
    let run = |file: &str, list: &str| main(&words(format!("{file} --method bb,exact --known {list} --out {}", folder.join("rows").display())));
    run(&file, &free).unwrap();
    main(&words(format!("{file} --method bb-early --again --known {free} --out {}", folder.join("again").display()))).unwrap();
    let row: J = serde_json::from_str(&std::fs::read_to_string(folder.join("again")).unwrap()).unwrap();
    assert!(row["proven"] == true && row["again"]["proven"] == true && row["again"]["rows"] == row["rows"] && row["again"]["lookups"] == row["lookups"]);
    assert!(row["again"]["table_making"] == 0 && row["table_making"].as_u64().unwrap() > 0);
    // With the clock the same row and two times more.
    main(&words(format!("{file} --method bb-early --again --clock --known {free} --out {}", folder.join("clock").display()))).unwrap();
    let mut timed: J = serde_json::from_str(&std::fs::read_to_string(folder.join("clock")).unwrap()).unwrap();
    for part in ["", "/again"] {
        let seconds = timed.pointer_mut(part).unwrap().as_object_mut().unwrap().remove("cpu_seconds").unwrap();
        assert!(seconds.as_f64().unwrap() > 0.0);
    }
    assert_eq!(timed, row);
    // The one replay for every method leads to the same belief and the same decision; its work stands apart.
    main(&words(format!("{file} --method bb,exact --replay shared --known {free} --out {}", folder.join("shared").display()))).unwrap();
    let mine = std::fs::read_to_string(folder.join("rows")).unwrap();
    for (line, own) in std::fs::read_to_string(folder.join("shared")).unwrap().lines().zip(mine.lines()) {
        let [mut x, mut y] = [line, own].map(|line| serde_json::from_str::<Map<String, J>>(line).unwrap());
        assert!(x["replay"]["by"] == "one-search" && x["replay"]["work"].as_u64().unwrap() > 0);
        (x.remove("replay"), y.remove("replay"));
        assert_eq!(x, y);
    }
    let early = main(&words(format!("{file} --method bb --replay shared --limit 0 --known {free} --out {}", folder.join("early").display())));
    assert!(early.is_ok() && std::fs::read_to_string(folder.join("early")).unwrap().contains("unfinished in the replay"));
    assert!(run(&file, &format!("{free} --replay other")).unwrap_err().contains("--replay"));
    // One product less than it needs, then less than the replay needs: both leave a row with the counts reached.
    let sum = |row: &J| ["rows", "lookups", "table_making"].iter().map(|key| row[key].as_u64().unwrap()).sum::<u64>();
    let whole: J = serde_json::from_str(std::fs::read_to_string(folder.join("rows")).unwrap().lines().nth(1).unwrap()).unwrap();
    for (k, limit) in [sum(&whole) - 1, 60].into_iter().enumerate() {
        main(&words(format!("{file} --method exact --limit {limit} --known {free} --out {}", folder.join("limited").display()))).unwrap();
        let text = std::fs::read_to_string(folder.join("limited")).unwrap();
        let row: J = serde_json::from_str(text.lines().nth(k).unwrap()).unwrap();
        assert!(row["proven"] == false && row["stopped_by"] == "products" && sum(if k == 0 { &row } else { &row["replay"] }) > limit, "{row}");
    }
    let rows = std::fs::read_to_string(folder.join("rows")).unwrap();
    assert_eq!(rows.lines().count(), 2);
    assert!(!rows.contains("second") && !rows.contains("elapsed") && !rows.contains("time"), "a row holds a time");
    assert!(run(&file, &listed).unwrap_err().contains("KNOWN"));
    // A file that states another digest is refused after its replay, before the decision.
    let renamed = write("renamed.json", &text.replace(&digest, &"1".repeat(64)));
    assert!(run(&renamed, &listed).unwrap_err().contains("KNOWN"));
    assert!(run(&renamed, &format!("{listed} --replay shared")).unwrap_err().contains("KNOWN"));
    assert!(run(&renamed, &free).unwrap_err().contains("not in the one of the file"));
    assert_eq!(std::fs::read_to_string(folder.join("rows")).unwrap(), rows, "a refused belief left a row");
    assert!(make(&listed, "b").iter().all(|f| f.file_name() != files[0].file_name()), "the maker wrote a listed belief");
    // A list of another form is no list.
    for (name, bad) in [
        ("header", format!("domain\tlevel\thorizon\tdigest\tsources\nuav\t2\t3\t{digest}\tstudy\n")),
        ("order", format!("uav\t2\t{digest}\t3\tstudy\n")),
        ("fields", format!("uav\t2\t3\t{digest}\n")),
        ("empty", String::new()),
    ] {
        assert!(run(&file, &write(name, &bad)).is_err(), "a list with a wrong {name} was taken");
    }
    assert!(main(&words(format!("{file} --method bb"))).unwrap_err().contains("--known"));
    std::fs::remove_dir_all(&folder).unwrap();
}

/// The variants keep the size and the structure of their domains; every start is another one than the study's.
#[test]
fn variants_keep_the_structure() {
    let mut names: Vec<(String, String)> = Vec::new();
    for (base, last) in [("tiger-joint", 4), ("uav", 4), ("wumpus3", 2), ("rc-cap4", 2), ("rc-cap7", 8)] {
        names.extend((1..=last).map(|v| (format!("{base}-v{v}"), base.to_string())));
    }
    for r in [2, 5, 23, 54, 56, 59] {
        names.extend((1..=2).map(|v| (format!("pe-r{r}-v{v}"), format!("pe-r{r}-c26"))));
    }
    let mut identities = FxHashSet::default();
    for (name, base) in &names {
        let (made, study) = (variants::physics(name).unwrap(), variants::physics(base).unwrap());
        assert_eq!(made.name(), name);
        assert!(identities.insert(made.identity().1.clone()) && made.identity() != study.identity(), "{name}");
        let (starts, theirs) = (made.initial(), study.initial());
        assert_eq!(starts.len(), theirs.len(), "{name}: states at the start");
        assert!((fsum(starts.iter().map(|x| x.1)) - 1.0).abs() < 1e-12 && starts.iter().all(|x| !made.terminal(x.0)), "{name}");
        assert_eq!(starts.iter().map(|x| x.0).collect::<FxHashSet<_>>().len(), starts.len(), "{name}: a state twice");
        for agent in 0..2 {
            assert_eq!(made.reward_bounds(agent), study.reward_bounds(agent), "{name}");
            assert_eq!(made.n_actions(agent), study.n_actions(agent), "{name}");
            let texts = |p: &Rc<dyn Physics>| p.all_observations(agent).iter().map(|&o| p.obs_value(o).repr()).collect::<Vec<_>>();
            assert_eq!(texts(&made), texts(&study), "{name}: observations");
        }
        for &(state, _) in starts.iter() {
            for a in 0..made.n_actions(0) {
                for b in 0..made.n_actions(1) {
                    for t in made.transition(state, [a, b]).iter() {
                        for agent in 0..2 {
                            assert!((fsum(made.observe(t.to, [a, b], agent).iter().map(|x| x.1)) - 1.0).abs() < 1e-12, "{name}");
                        }
                    }
                }
            }
        }
    }
    assert!(variants::physics("uav-v9").is_err() && variants::physics("pe-r2-v3").is_err() && variants::physics("pe-r3-v1").is_err());
}

/// A made history is the one that `reference` draws for its seed, with the same belief and the same values.
#[test]
fn histories_are_those_of_reference() {
    let Some(known) = known() else { return };
    let mut compared = 0;
    for (name, horizon, steps) in [("tiger-joint", 3, 3), ("rc-cap7", 9, 6), ("pe-r2-c26", 6, 5)] {
        for seed in 940_000..940_004 {
            belief::reset();
            let physics = variants::physics(name).unwrap();
            let mut bank = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 200_000);
            let start = build(&physics, 2);
            let other = start.belief.as_ref().unwrap().mass[0].1.clone();
            let Some(history) = made::history(&mut bank, other, steps, seed).unwrap() else { continue };
            let m = history.iter().fold(start, |m, &(a, o)| belief::advance(&mut bank, &m, a, o, Some(false)).unwrap());
            let digest = belief::digest_of(m.belief.as_ref().unwrap()).to_string();
            if known.refuse(&digest).is_err() {
                continue;
            }
            let flags = format!("--domain {name} --level 2 --horizon {horizon} --steps {steps} --seed {seed}");
            let row = crate::exact::reference_command(&crate::run::Args::parse(&flags.split(' ').map(str::to_string).collect::<Vec<_>>())).unwrap();
            let mine: Vec<J> = history.iter().map(|&(a, o)| json!([physics.action_name(0, a), physics.obs_value(o).to_json()])).collect();
            assert_eq!((&row["history"], row["digest"].as_str().unwrap()), (&J::Array(mine), &digest[..]), "{flags}");
            let q = bank.q_values(&m, horizon).unwrap();
            assert!(q.iter().enumerate().all(|(a, x)| row["q"][physics.action_name(0, a)].as_f64().unwrap().to_bits() == x.to_bits()), "{flags}");
            compared += 1;
        }
    }
    assert!(compared >= 6, "only {compared} histories compared");
}
