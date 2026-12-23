//! Checks of the searches against the exact solver and our planner. Made problems only: variants of the domains and small random domains.
//! `KNOWN_BELIEFS=LIST cargo test --release` also looks every belief up in the list of beliefs that may not be used.
//! The long run: `cargo test --release two_thousand -- --ignored`, in parts with `PART=1/4`.

use std::collections::{BTreeMap, BTreeSet};

use indexmap::IndexMap;

use super::super::state_tables::tests::{layers, random};
use super::super::{made, variants, Planner};
use super::lists::Pay;
use super::*;
use crate::belief::Groups;
use crate::domains::Joint;
use crate::exact::{build, Exact};
use crate::rng::PyRandom;
use crate::run::{Args, Problem};

const LADDER: [&str; 9] = ["bb", "s1", "s1r", "s2", "s3", "s4", "s5", "planner-timed", "planner"];
const OTHERS: [&str; 14] = [
    "bb-repeat", "bb-shifted", "bb-early", "bb-early-sequences", "bb-early-free", "bb-apart", "bb-repeat-apart", "bb-early-apart", "hsvi", "hsvi-sequences", "hsvi-early", "s3-early",
    "hsvi-apart", "exact",
];
/// Those that ask `level_one.rs` about models of level 1.
const ASKING: [&str; 7] = ["bb-early-last0", "bb-early-last1", "bb-early-last2", "hsvi-early-last1", "hsvi-early-last3", "s3-early-last0", "s3-early-last2"];
/// Those that work out again what several products have in common.
const PLAIN: [&str; 5] = ["bb-plain", "bb-early-last1-plain", "hsvi-plain", "hsvi-early-last1-plain", "s3-early-plain"];
/// Those that ask what is known by now before they solve models.
const AGAIN: [&str; 7] = ["bb-early-again", "bb-early-again-last1", "bb-early-again-last3", "hsvi-early-again", "hsvi-early-again-last2", "s3-early-again", "s3-early-again-last1"];

fn every_method() -> impl Iterator<Item = &'static str> {
    LADDER.into_iter().chain(ASKING).chain(OTHERS).chain(PLAIN).chain(AGAIN)
}

/// Problems on which an early end needed more products than the late one.
static LONGER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static DOUBT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// What `best_sequence` was asked for and has to take, by its definition: masses, values that are read, sums that are compared.
    static SEARCHED: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// While `DOUBT` is set every model of level 1 counts as one with close actions.
pub(super) fn doubted(x: level_one::Solved) -> level_one::Solved {
    level_one::Solved { close: x.close || DOUBT.get(), ..x }
}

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
    /// i's model after it.
    model: Rc<Model>,
}

fn known() -> Option<made::Known> {
    std::env::var("KNOWN_BELIEFS").ok().map(|path| made::Known::load(std::path::Path::new(&path)).unwrap())
}

/// The first `want` different beliefs after `steps` steps that are not listed.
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
        let listed = known.as_ref().is_some_and(|known| known.refuse(&belief::digest_of(m.belief.as_ref().unwrap())).is_err());
        if met.insert(m.cid) && !listed {
            let name = format!("{name} level {level} horizon {horizon} steps {steps} seed {seed}");
            out.push(Case { name, physics: physics.clone(), level, horizon, history, model: m });
        }
    }
    out
}

type Law = Rc<[(usize, f64)]>;

impl Tree {
    fn of(&self, k: usize, a: usize) -> &[Branch] {
        &self.branches[self.nodes[k].branches[a].range()]
    }
}

/// The answer of `best_sequence` by its definition. All beginnings of the sequences with `a` at first stand in the order of their bounds, of equal ones the
/// one that comes first, then the shorter one. The search ends at the first of them that is a whole sequence or of which one sequence is the best of every
/// state. Each of those before it was prolonged by every action. No other sequence is worth more.
pub(super) fn is_the_best(lines: &[(f64, Rc<published::Lines>)], n: usize, a: usize, answer: (usize, usize)) {
    let worth = |of: &dyn Fn(&[f64]) -> f64| lines.iter().fold(0.0, |sum, (w, x)| sum + w * of(&x.all));
    let rest = lines[0].1.all.len() / n;
    let (mut beginnings, mut width) = (Vec::new(), rest);
    while width > 0 {
        for from in (a * rest..(a + 1) * rest).step_by(width) {
            let best = |x: &[f64]| (from..from + width).fold(from, |best, k| if x[k] > x[best] { k } else { best });
            let places: BTreeSet<usize> = lines.iter().map(|x| best(&x.1.all)).collect();
            beginnings.push((worth(&|x| x[best(x)]), from, std::cmp::Reverse(width), places));
        }
        width /= n;
    }
    beginnings.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap().then((x.1, x.2).cmp(&(y.1, y.2))));
    let end = beginnings.iter().position(|x| x.3.len() == 1).unwrap();
    assert_eq!(answer, (*beginnings[end].3.first().unwrap(), if end == 0 { 1 } else { end * n }), "the best of {rest} sequences for {} states, and the sums for it", lines.len());
    assert!((a * rest..(a + 1) * rest).all(|k| worth(&|x| x[k]) <= worth(&|x| x[answer.0])), "a sequence is worth more than the best one");
    let sums = answer.1 as u64;
    SEARCHED.with(|x| x.set([x.get()[0] + (a == 0) as u64, x.get()[1] + lines.len() as u64 * sums, x.get()[2] + if sums > 1 { sums } else { 0 }]));
}

/// Whether a sequence beats another one: it is worth as much at every state, and comes first if both are worth the same everywhere.
fn beats(lines: &[Rc<published::Lines>], x: usize, y: usize) -> bool {
    x != y && lines.iter().all(|l| l.all[x] >= l.all[y]) && (x < y || lines.iter().any(|l| l.all[x] > l.all[y]))
}

/// The sequences that are left for a list of states, by the definition: none of them is beaten, and each of the others is.
pub(super) fn none_beats_them(lines: &[Rc<published::Lines>], n: usize, a: usize, kept: &[usize]) {
    let rest = lines[0].all.len() / n;
    let beaten = |y: usize| kept.iter().any(|&x| beats(lines, x, y));
    assert!((a * rest..(a + 1) * rest).all(|y| kept.contains(&y) != beaten(y)), "{} of {rest} sequences are left for {} states, others should be", kept.len(), lines.len());
}

/// What an engine knows, by the content numbers of `belief.rs`.
impl Engine {
    /// The belief in `x` made a second time by `belief.rs`, from the same products: the same atoms in the same order, equal in every bit.
    pub(super) fn compare(&mut self, level: usize, k: u32, x: &Scratch, o: u32, as_exact: bool) {
        let mut groups = Groups::new();
        for (state, next, weight) in x.weights(o, as_exact) {
            groups.add(state, &self.object(Id { level: level - 1, k: next }), weight);
        }
        let b = belief::from_groups(groups).unwrap();
        let equal = |x: &Atom, y: &(u32, Rc<Model>, f64)| x.state == y.0 && x.mass.to_bits() == y.2.to_bits() && self.object(Id { level: level - 1, k: x.other }).cid == y.1.cid;
        assert!(b.mass.len() == x.atoms.len() && x.atoms.iter().zip(&b.mass).all(|(x, y)| equal(x, y)), "another belief than that of belief.rs");
        let m = belief::model(&belief::frame(self.levels[level].agent, level, &self.physics), Some(b));
        let merge = self.rules.merge;
        let known = self.levels[level].minds[k as usize].model.get_or_insert_with(|| m.clone());
        // (The object that a replay hands over has a number of its own: `Engine::model`.)
        let atoms = |m: &Rc<Model>| m.belief.as_ref().unwrap().mass.iter().map(|x| (x.0, x.1.cid, x.2.to_bits())).collect::<Vec<_>>();
        assert!(known.cid == m.cid || merge || atoms(known) == atoms(&m), "two beliefs under one number");
    }

    /// What goes by a list of states is made a second time here from the atoms one by one. The reward: equal in every bit, with the same products, the
    /// equal ones as often as they occur.
    pub(super) fn pays(&mut self, m: Id, a: usize, x: f64, pay: &Pay) {
        let (right, rows) = self.paid(m, a).unwrap();
        assert_eq!((x.to_bits(), pay.all()), (right.to_bits(), rows), "another reward than that of the atoms");
        self.mind_mut(m).by_list[0] |= 1 << a;
        self.lists.used[0] += 1;
    }

    /// The products of an opening.
    pub(super) fn poured(&mut self, m: Id, a: usize, laid: &Move) -> Scratch {
        let (mut x, me) = (Scratch::default(), self.agent(m));
        self.pour(&mut x, m, a, None).unwrap();
        assert_eq!(x.split(&self.steps[me].seen, self.levels[m.level].observations), laid.all(), "products behind the observations");
        self.mind_mut(m).by_list[1] |= 1 << a;
        assert_eq!(x.seen, laid.afters.iter().map(|x| x.seen).collect::<Vec<_>>(), "observations that can occur");
        x
    }

    /// The probability of an observation, the belief after it, and the list of states of that belief.
    pub(super) fn follows(&mut self, x: &mut Scratch, o: u32, (next, p, atoms): (Id, f64, &[Atom])) {
        let right = x.belief(o, false).unwrap();
        assert!(p.to_bits() == right.to_bits() && atoms.len() == x.atoms.len(), "another probability, or other states behind an observation");
        assert!((p - x.probability(o)).abs() <= 1e-14 * p, "the masses of a belief do not add up to the probability of its observation");
        assert!(atoms.iter().zip(&x.atoms).all(|(x, y)| (x.state, x.other, x.mass.to_bits()) == (y.state, y.other, y.mass.to_bits())), "another belief than that of the atoms");
        self.compare(next.level, next.k, x, o, false);
        let mind = self.mind(next);
        assert!(mind.list == NONE || self.lists.states(mind.list).iter().eq(mind.atoms.iter().map(|x| &x.state)), "another list of states");
        self.lists.used[1] += 1;
    }

    /// The bounds by the tables, with their look-ups.
    pub(super) fn looked_up(&mut self, m: Id, r: usize, bounds: &Bounds, looks: u64) {
        let mass: Mass = self.mind(m).atoms.iter().map(|x| (x.state, x.mass)).collect();
        let before = (self.work[m.level].clone(), self.looks, self.table_making());
        let limit = std::mem::replace(&mut self.limit, u64::MAX);
        let right = self.by_tables(m.level, r, true, &mass).unwrap();
        self.limit = limit;
        assert_eq!((looks, before.2), (self.looks - before.1, self.table_making()), "look-ups");
        assert_eq!(before.0.bookkeeping, self.work[m.level].bookkeeping, "numbers read");
        (self.work[m.level], self.looks) = (before.0, before.1);
        let bits = |x: &Bounds| x.map(|x| (x.0.to_bits(), x.1.to_bits()));
        assert_eq!(bits(bounds), bits(&right), "other bounds than those of the atoms");
        self.lists.used[2] += 1;
    }

    /// The bounds by the sequences that are left: up to rounding those of the best of all sequences, and no table is made for them.
    pub(super) fn left_to(&mut self, m: Id, r: usize, bounds: &Bounds) {
        let mass: Mass = self.mind(m).atoms.iter().map(|x| (x.state, x.mass)).collect();
        let (made, searched, limit) = (self.table_making(), SEARCHED.get(), std::mem::replace(&mut self.limit, u64::MAX));
        let before = (self.work[m.level].clone(), self.looks);
        let right = self.by_tables(m.level, r, true, &mass).unwrap();
        ((self.work[m.level], self.looks), self.limit) = (before, limit);
        SEARCHED.set(searched);
        assert_eq!(made, self.table_making(), "tables made for the sequences that are left");
        let near = |x: f64, y: f64| (x - y).abs() <= 1e-13 * max(1.0, x.abs());
        assert!(bounds.iter().zip(&right).all(|(x, y)| near(x.0, y.0) && x.1.to_bits() == y.1.to_bits()), "other bounds than those of all sequences: {bounds:?}, {right:?}");
        self.lists.used[3] += 1;
    }

    /// `Rules::again`: as models are solved, no history of the plan has anything new to say, and every child in it has a belief. The plan: the best action
    /// of the root, that of every history behind it, and so on. What it takes to ask all of it once more: one number for each history that waits, both ends
    /// of every branch.
    pub(super) fn nothing_is_new(&self, t: &Tree) -> u64 {
        let (mut open, mut seen, mut read) = (vec![t.root], FxHashSet::default(), 0);
        while let Some(k) = open.pop() {
            let h = &t.nodes[k];
            if !seen.insert(k) || h.solved {
                continue;
            }
            // At the root an action whose value is known is not followed any more, though it may be the best one.
            let plan = &self.plans[self.agent(h.model)];
            let known = |a: usize| h.dropped >> a & 1 == 1 || k == t.root && h.q[a].1 - h.q[a].0 <= plan.epsilon;
            assert!(!h.moved && (0..plan.n).all(|a| known(a) || h.q[a].1 <= h.q[h.choice as usize].1), "another action is the best: {:?}", &h.q[..plan.n]);
            if let Some(x) = t.waits.get(&(k as u32)).filter(|x| !x.open.is_empty()) {
                assert!(x.open.iter().all(|&other| self.levels[h.model.level - 1].minds[other as usize].law == 0), "a history waits for models that are solved");
                read += 1;
            } else if h.opened >> h.choice & 1 == 1 && h.r > 1 {
                assert!(h.stale >> h.choice & 1 == 0, "a child has moved");
                let branches = t.of(k, h.choice as usize);
                read += 2 * branches.len() as u64;
                assert!(branches.iter().all(|b| b.child != NONE || b.hi <= b.lo), "a child without a belief");
                open.extend(branches.iter().filter(|b| b.child != NONE).map(|b| b.child as usize));
            }
        }
        read
    }

    /// i's model after its history.
    fn replayed(&mut self, start: &Rc<Model>, history: &[(usize, u32)]) -> Rc<Model> {
        let path = self.replay(start, history).unwrap();
        self.model(path[history.len()], &mut FxHashMap::default())
    }

    /// How many sequences are left for a list of states, by the definition, and how many of them have to be compared: not one that is alone.
    fn left(&mut self, states: &[u32], r: usize) -> [u64; 2] {
        let (agent, n) = (self.levels[1].agent, self.levels[1].n);
        let lines: Vec<_> = states.iter().map(|&s| self.published[agent].lines(&mut self.side[agent], r, s, true)).collect();
        let rest = n.pow(r as u32 - 1);
        let left = (0..n).map(|a| {
            let mut all: Vec<usize> = (a * rest..(a + 1) * rest).collect();
            // What is worth much somewhere is asked first whether it beats a sequence: this order makes no difference to the answer.
            all.sort_by(|&x, &y| lines[0].all[y].partial_cmp(&lines[0].all[x]).unwrap());
            all.iter().filter(|&&y| !all.iter().any(|&x| beats(&lines, x, y))).count() as u64
        });
        left.fold([0; 2], |sum, x| [sum[0] + x, sum[1] + if x > 1 { x } else { 0 }])
    }

    /// What the sequences that are left take in a first decision: the masses that were compared by them, the values read, the sums compared, and the values
    /// read before to find them. So many beliefs have to ask for them first as for the layouts (`OFTEN`), here two.
    fn by_what_is_left(&mut self) -> [u64; 4] {
        let mut out = [0; 4];
        if !self.rules.sequences || self.rules.free || self.rules.modeled_step || self.rules.exact_models {
            return out;
        }
        let mut asked: FxHashMap<(Vec<u32>, usize), u64> = FxHashMap::default();
        for &(k, r) in self.starts[1].keys().filter(|x| x.1 > 1) {
            *asked.entry((self.levels[1].minds[k as usize].atoms.iter().map(|x| x.state).collect(), r as usize)).or_default() += 1;
        }
        for ((states, r), masses) in asked.into_iter().filter(|x| x.0.0.len() > 1 && x.1 > 1) {
            let ([all, compared], size) = (self.left(&states, r), states.len() as u64);
            let each = [1, size * all, compared].map(|x| x * (masses - 1));
            out = [out[0] + each[0], out[1] + each[1], out[2] + each[2], out[3] + size * (self.levels[1].n as u64).pow(r as u32)];
        }
        out
    }

    /// Reads the children of `a` once more where the search did not, without counting it: none may have moved unnoticed.
    pub(super) fn stands(&mut self, t: &Tree, k: usize, a: usize) {
        let (h, level) = (&t.nodes[k], t.nodes[k].model.level);
        if h.branches[a].known() {
            let before = self.work[level].bookkeeping.get();
            let (q, complete, widest) = self.summed(t, k, a).unwrap();
            self.work[level].bookkeeping.set(before);
            assert_eq!((q, complete), (h.q[a], h.complete & 1 << a != 0), "a child has moved and the history above it was not told");
            assert!(!self.rules.one_branch || widest == h.widest[a], "a child has moved and the widest branch is an old one");
        }
    }

    /// The same for the bounds of a history's actions.
    pub(super) fn settled(&self, h: &History, whole_set: bool) {
        let (plan, x) = (&self.plans[self.agent(h.model)], &self.work[h.model.level].bookkeeping);
        let mut again = History { dropped: h.dropped, complete: h.complete, solved: h.solved, ..History::new(h.model, h.r, (h.lo, h.hi), h.q) };
        let before = x.get();
        let values = self.drop(plan, &mut again).unwrap();
        self.close(plan, &mut again, values).and_then(|_| self.look_ahead(plan, &mut again, whole_set)).unwrap();
        x.set(before);
        assert_eq!((again.values(), again.dropped, again.end), (h.values(), h.dropped, h.end), "bounds have moved and the history has not");
        let over = if h.r == self.horizon { h.end } else { h.solved };
        assert!(over || again.choice == h.choice, "bounds have moved and the choice is an old one");
    }

    /// The object of a model of level 1 that was put together by its own module.
    pub(super) fn copy(&mut self, k: u32) {
        let (agent, nobody) = (self.levels[1].agent, self.object(Id { level: 0, k: 0 }));
        let mut groups = Groups::new();
        self.levels[1].minds[k as usize].atoms.iter().for_each(|x| groups.add(x.state, &nobody, x.mass));
        let m = belief::model(&belief::frame(agent, 1, &self.physics), Some(belief::from_groups(groups).unwrap()));
        self.levels[1].minds[k as usize].model.get_or_insert(m);
    }

    fn object(&self, m: Id) -> Rc<Model> {
        if m.level == 0 {
            return belief::model(&belief::frame(self.levels[0].agent, 0, &self.physics), None);
        }
        self.mind(m).model.clone().unwrap()
    }

    /// Something that only a test asks for: it does not count.
    fn aside<T>(&mut self, ask: impl FnOnce(&mut Engine) -> T) -> T {
        let before = (self.work.clone(), self.spent, self.looks);
        let answer = ask(self);
        (self.work, self.spent, self.looks) = before;
        answer
    }

    /// The number of a model from elsewhere.
    fn number(&mut self, m: &Rc<Model>) -> Id {
        self.aside(|e| e.enter(m, &mut FxHashMap::default()).unwrap().0)
    }

    fn all(&self) -> Vec<Id> {
        (1..self.levels.len()).flat_map(|level| (0..self.levels[level].minds.len()).map(move |k| Id { level, k: k as u32 })).collect()
    }

    /// Something that is known of a model, for all of them.
    fn known<K: std::hash::Hash + Eq, V>(&self, mut each: impl FnMut(Id, u32, &mut FxHashMap<K, V>)) -> FxHashMap<K, V> {
        let mut out = FxHashMap::default();
        self.all().into_iter().for_each(|m| each(m, self.object(m).cid, &mut out));
        out
    }

    fn uniform(&self, agent: usize) -> Law {
        let n = self.physics.n_actions(agent);
        (0..n).map(|a| (a, 1.0 / n as f64)).collect()
    }

    fn laws(&self) -> FxHashMap<u32, Law> {
        self.known(|m, cid, out| {
            let law = self.mind(m).law;
            if law != 0 {
                out.insert(cid, bits(law).map(|a| (a, share(law))).collect());
            }
        })
    }

    fn rewards(&self) -> FxHashMap<(u32, usize), f64> {
        self.known(|m, cid, out| out.extend((0..MOST).map(|a| ((cid, a), self.mind(m).rewards[a])).filter(|x| !x.1.is_nan())))
    }

    /// What was found of own observations that tell the same: by model and action for each observation the first one of its kind.
    fn firsts(&self) -> FxHashMap<(u32, usize), FxHashMap<u32, u32>> {
        self.known(|m, cid, out| {
            let (agent, mind) = (self.agent(m), self.mind(m));
            let names = self.physics.all_observations(agent);
            let first = |told: u32| (0..names.len() as u32).map(|o| (names[o as usize], names[self.alike[agent].first(told, o) as usize])).collect();
            out.extend((0..MOST).filter(|&a| mind.told[a] != NONE).map(|a| ((cid, a), first(mind.told[a]))));
        })
    }

    /// The beliefs whose masses of physical state and other agent's action were added up.
    fn paired(&self) -> FxHashSet<u32> {
        self.all().into_iter().filter(|&m| self.mind(m).pairs.known()).map(|m| self.object(m).cid).collect()
    }

    fn outlooks(&self) -> FxHashMap<(u32, usize), Vec<(u32, f64)>> {
        self.known(|m, cid, out| {
            let (level, names) = (&self.levels[m.level], self.physics.all_observations(self.agent(m)));
            let lists = (0..MOST).map(|a| ((cid, a), self.mind(m).outlook[a])).filter(|x| x.1.known());
            out.extend(lists.map(|(key, list)| (key, level.outlooks[list.range()].iter().map(|x| (names[x.0 as usize], x.1)).collect())));
        })
    }

    fn opened(&self) -> FxHashMap<(u32, usize), Vec<(u32, f64, Rc<Model>)>> {
        self.known(|m, cid, out| {
            let (level, names) = (&self.levels[m.level], self.physics.all_observations(self.agent(m)));
            let lists = (0..MOST).map(|a| ((cid, a), self.mind(m).opened[a])).filter(|x| x.1.known());
            let each = |x: &After| (names[x.seen as usize], x.p, self.object(Id { level: m.level, k: x.next }));
            out.extend(lists.map(|(key, list)| (key, level.afters[list.range()].iter().map(each).collect())));
        })
    }

    /// The models after single observations, also those of whole openings, which the exact solver keeps apart.
    fn successors(&self) -> FxHashMap<(u32, usize, u32), Rc<Model>> {
        let mut all = self.known(|m, cid, out| {
            let (level, names) = (&self.levels[m.level], self.physics.all_observations(self.agent(m)));
            for a in (0..MOST).filter(|&a| self.mind(m).nexts[a] != NONE) {
                let block = &level.nexts[self.mind(m).nexts[a] as usize..][..level.observations];
                let each = block.iter().enumerate().filter(|x| *x.1 != NONE);
                out.extend(each.map(|(o, &k)| ((cid, a, names[o]), self.object(Id { level: m.level, k }))));
            }
        });
        if !self.rules.enumerate {
            for ((cid, a), list) in self.opened() {
                list.into_iter().for_each(|(o, _, next)| {
                    all.insert((cid, a, o), next);
                });
            }
        }
        all
    }

    fn first_bounds(&self) -> FxHashMap<(u32, usize), Rc<Start>> {
        (1..self.levels.len()).flat_map(|level| self.starts[level].iter().map(move |(x, start)| ((self.object(Id { level, k: x.0 }).cid, x.1 as usize), start.clone()))).collect()
    }

    fn exact_values(&self) -> FxHashMap<(u32, usize), [f64; MOST]> {
        (1..self.levels.len()).flat_map(|level| self.values[level].iter().map(move |(x, q)| ((self.object(Id { level, k: x.0 }).cid, x.1 as usize), *q))).collect()
    }

    fn met(&self, level: usize) -> FxHashSet<u32> {
        self.all().into_iter().filter(|&m| m.level == level && self.mind(m).met).map(|m| self.object(m).cid).collect()
    }
}

/// i's history played again: the belief at its end is the exact filter's.
fn engine(case: &Case, method: &str) -> (Engine, Rc<Model>) {
    let mut e = Engine::new(case.physics.clone(), case.level, case.horizon, Rules::named(method).unwrap(), u64::MAX);
    let m = e.replayed(&build(&case.physics, case.level), &case.history);
    let digest = |m: &Rc<Model>| belief::digest_of(m.belief.as_ref().unwrap());
    assert_eq!(digest(&m), digest(&case.model), "{} {method}: the replay ends in another belief", case.name);
    e.restart(Forget::Everything);
    (e, case.model.clone())
}

/// i's search; `look` sees the tree after the first bounds and after every round.
fn search(e: &mut Engine, m: &Rc<Model>, look: impl FnMut(&Tree)) -> Tree {
    let whole_set = e.rules.whole_set;
    follow(e, m, whole_set, look)
}

fn planted(e: &mut Engine, m: &Rc<Model>, whole_set: bool) -> Tree {
    let (m, _) = e.enter(m, &mut FxHashMap::default()).unwrap();
    e.plant(m, whole_set).unwrap()
}

fn follow(e: &mut Engine, m: &Rc<Model>, whole_set: bool, mut look: impl FnMut(&Tree)) -> Tree {
    let mut t = planted(e, m, whole_set);
    look(&t);
    while !e.ended(&t).unwrap() {
        let before = t.nodes.len();
        e.round(&mut t).unwrap();
        if e.rules.one_branch && e.rules.late_beliefs && !e.rules.again {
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
fn check_history(e: &Engine, h: &History, exact: &mut Exact, what: &str) {
    let q = exact.q_values(&e.object(h.model), h.r).unwrap();
    let best = best_of(&q);
    assert!(inside(max_first(&q), (h.lo, h.hi)), "{what}: value {} outside [{}, {}] with {} steps to go", max_first(&q), h.lo, h.hi, h.r);
    for a in 0..q.len() {
        assert!(inside(q[a], h.q[a]), "{what}: value {} of action {a} outside {:?} with {} steps to go", q[a], h.q[a], h.r);
        assert!(!(h.dropped & 1 << a != 0 && best[a]), "{what}: a best action was dropped with {} steps to go: {q:?}", h.r);
    }
}

/// Numbers for models: two have the same if their beliefs agree in every probability up to rounding, the models inside told apart in the same way.
struct Kinds {
    physics: Rc<dyn Physics>,
    /// Whether states that lead on in the same way are one (`Rules::places`).
    places: bool,
    of: FxHashMap<u32, usize>,
    alike: FxHashMap<(usize, usize, Vec<(u64, usize)>), Vec<(Vec<f64>, usize)>>,
    many: usize,
}

/// What stands for a state in a belief of a level: from level 2 on one thing for all states that lead on in the same way.
fn place(physics: &dyn Physics, level: usize, s: u32) -> u64 {
    let way = if level > 1 { level_one::onward(physics, s) } else { None };
    way.map_or(s as u64, |way| way | 1 << 63)
}

impl Kinds {
    fn new(physics: &Rc<dyn Physics>, places: bool) -> Kinds {
        Kinds { physics: physics.clone(), places, of: Default::default(), alike: Default::default(), many: 0 }
    }

    fn of(&mut self, m: &Rc<Model>) -> usize {
        if let Some(&kind) = self.of.get(&m.cid) {
            return kind;
        }
        // The same atom twice: models that differ by rounding only, or states that lead on in the same way.
        let mut atoms: std::collections::BTreeMap<(u64, usize), f64> = Default::default();
        for (s, other, p) in m.belief.iter().flat_map(|b| b.mass.iter()) {
            *atoms.entry((place(&*self.physics, if self.places { m.frame.level } else { 0 }, *s), self.of(other))).or_default() += p;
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
    let m = case.model.clone();
    let q = match exact.q_values(&m, case.horizon) {
        Err(Error::Unsupported(_)) if case.level > 2 => return false,
        q => q.unwrap(),
    };
    let (best, updates) = (best_of(&q), exact.filter.sizes().0);
    let mut rows: FxHashMap<&str, u64> = FxHashMap::default();
    for &method in methods {
        let what = format!("{} {method}", case.name);
        let (mut e, start) = engine(case, method);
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
            proven = proves(&root.q[..q.len()], t.whole_set);
            for a in 0..q.len() {
                assert!(inside(q[a], root.q[a]), "{what}: round {}: value {} of action {a} outside {:?}", t.rounds, q[a], root.q[a]);
                assert!(!(root.dropped & 1 << a != 0 && best[a]), "{what}: round {}: a best action was dropped: {q:?}", t.rounds);
            }
        });
        rows.insert(method, e.spent);
        assert_eq!(e.spent, e.work.iter().flat_map(|w| w.rows).sum::<u64>());
        let root = &t.nodes[t.root];
        let (certain, plausible) = plausible_sets(&root.q[..q.len()], TIE_TOLERANCE, e.plans[0].rounding).unwrap();
        let leader = leader(&root.q[..q.len()]);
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
                check_history(&e, h, &mut exact, &what);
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
    let (w, m) = (&e.work[case.level], e.object(t.nodes[t.root].model));
    if e.rules.merge {
        for (level, graph) in e.graphs.iter().enumerate().take(case.level).skip(1) {
            assert_eq!(e.work[level].histories, if e.rules.exact_models { e.values[level].len() } else { graph.nodes.len() } as u64, "{what}: histories at level {level}");
        }
        // Where a model of level 1 is asked for in `level_one.rs` and two of its actions are close, a search here goes on from records of its own.
        let (of_module, own): (Vec<Id>, Vec<Id>) = e.all().into_iter().partition(|&m| e.mind(m).one != NONE);
        assert!(e.one.is_some() || of_module.is_empty());
        for all in [of_module, own] {
            let mut kinds = Kinds::new(&case.physics, e.rules.places);
            assert_eq!(all.iter().map(|&m| kinds.of(&e.object(m))).collect::<FxHashSet<_>>().len(), all.len(), "{what}: two beliefs that are one");
        }
        // The models met are those in the beliefs of the histories one level up, whatever these beliefs were formed for.
        for level in (2..=case.level).filter(|_| !e.rules.exact_models && !e.rules.two_steps) {
            let nodes = if level == case.level { &t.nodes } else { &e.graphs[level].nodes };
            let met: FxHashSet<u32> = nodes.iter().flat_map(|h| e.object(h.model).belief.as_ref().unwrap().mass.iter().map(|x| x.1.cid).collect::<Vec<_>>()).collect();
            assert_eq!((met.len() as u64, met), (e.work[level - 1].met, e.met(level - 1)), "{what}: models met at level {}", level - 1);
        }
    }
    let opened: u32 = t.nodes.iter().map(|h| h.opened.count_ones()).sum();
    assert_eq!((w.histories, w.openings, w.rounds), (t.nodes.len() as u64, opened as u64, t.rounds), "{what}: histories, openings, rounds");
    assert_eq!(e.spent, e.work.iter().flat_map(|w| w.rows).sum::<u64>(), "{what}: products");
    assert_eq!(e.looks, e.work.iter().map(|w| w.lookups).sum::<u64>(), "{what}: look-ups");
    let formed = e.opened().into_values().flat_map(|x| x.into_iter().map(|y| y.2)).chain(e.successors().into_values());
    let own: Vec<Rc<Model>> = formed.filter(|x| x.frame.level == case.level).collect();
    let laws = e.laws();
    let different: FxHashSet<u32> = own.iter().map(|x| x.cid).collect();
    assert!(w.beliefs as usize >= different.len() && w.updates == 0, "{what}: beliefs");
    if case.level == 2 {
        let met: FxHashSet<u32> = own.iter().chain([&m]).flat_map(|x| x.belief.as_ref().unwrap().mass.iter().map(|y| y.1.cid)).collect();
        assert_eq!((met.len() as u64, &met), (e.work[1].met, &e.met(1)), "{what}: models met");
        assert!(laws.keys().all(|cid| met.contains(cid)), "{what}: a model was solved that no belief holds");
    }
    let close = if e.one.is_some() { e.work[1].by_tables + e.work[1].searched } else { 0 };
    assert_eq!(e.work[1..case.level].iter().map(|w| w.by_module + w.by_tables + w.searched).sum::<u64>(), laws.len() as u64, "{what}: models solved");
    assert!(e.one.as_ref().map_or(e.work[1].by_module == 0, |one| e.work[1].by_module + close == one.counts.solved), "{what}: models solved by their module");
}

/// The actions of every model of j that a search asked for, against the exact solver; with `deep` also every history of their searches, and a search of
/// each on its own.
fn check_laws(case: &Case, e: &Engine, t: &Tree, exact: &mut Exact, what: &str, deep: bool) {
    let mut models: IndexMap<u32, Rc<Model>> = IndexMap::new();
    let mut open: Vec<Rc<belief::Belief>> = t.nodes.iter().map(|h| e.object(h.model).belief.clone().unwrap()).collect();
    let laws = e.laws();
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
        let Some(law) = laws.get(cid).cloned() else { continue };
        let right = belief::action_distribution(exact, other).unwrap();
        assert_eq!(law[..], right[..], "{what}: the actions of a model of j at level {}", other.frame.level);
        let asked = other.frame.level == 1 && e.one.is_some();
        if deep && !e.rules.exact_models && !asked {
            let new = || Engine::new(case.physics.clone(), case.level, case.horizon, e.rules, u64::MAX);
            let (early, mut proven) = (e.rules.early, false);
            let (mut alone, n) = (new(), case.physics.n_actions(other.frame.agent));
            let tree = follow(&mut alone, other, true, |t| {
                assert!(!(early && proven), "{what}: round {} at a model of j came after the proof", t.rounds);
                proven = proves(&t.nodes[t.root].q[..n], true);
            });
            let by_tables = tree.nodes[tree.root].opened == 0;
            assert!(!by_tables || tree.rounds == 0 || e.rules.again, "{what}: a round that has opened nothing");
            if by_tables { again[other.frame.level].0 += 1 } else { again[other.frame.level].1 += 1 }
            tree.nodes.iter().for_each(|h| check_history(&alone, h, exact, what));
        }
    }
    if deep {
        e.graphs.iter().flat_map(|graph| &graph.nodes).for_each(|h| check_history(e, h, exact, what));
    }
    // The beliefs of the last two steps are no histories of the tree when both are solved at once: their models are not seen here.
    let all = laws.keys().all(|cid| models.contains_key(cid));
    for level in 1 + e.one.is_some() as usize..first.len() - 1 {
        if deep && !e.rules.exact_models {
            assert!(again[level].0 <= first[level].0 && again[level].1 <= first[level].1, "{what}: settled by tables or searched at level {level}");
            assert!(!all || again[level] == first[level], "{what}: settled by tables or searched at level {level}: {again:?} is not {first:?}");
        }
    }
}

/// Without dropping, `bb` makes the whole tree and nothing else, once for every different belief unless equal histories are kept apart, and its values
/// are the exact ones; with dropping it never does more.
fn check_without_dropping(case: &Case, exact: &mut Exact, m: &Rc<Model>, q: &[f64], rows_with_dropping: u64) {
    let (mut all, mut kinds) = (FxHashMap::default(), Kinds::new(&case.physics, true));
    let whole = whole_tree(exact, m, case.horizon, &mut all);
    let different: FxHashSet<(usize, usize)> = all.iter().map(|(&(_, r), m)| (kinds.of(m), r)).collect();
    for (method, all) in [("bb-whole", (different.len(), different.len() * q.len())), ("bb-whole-apart", whole)] {
        let (mut e, start) = engine(case, method);
        let t = search(&mut e, &start, |_| {});
        assert_eq!((t.nodes.len(), t.nodes.iter().map(|h| h.opened.count_ones() as usize).sum()), all, "{} {method}: the whole tree", case.name);
        let root = &t.nodes[t.root];
        assert!(q.iter().zip(&root.q).all(|(&x, b)| inside(x, *b) && b.1 - b.0 <= 1e-9 * max(1.0, x.abs())), "{}: {:?} is not {q:?}", case.name, root.q);
        let (mut b, start) = engine(case, if method == "bb-whole" { "bb" } else { "bb-apart" });
        let cut = search(&mut b, &start, |_| {});
        assert!(cut.nodes.len() <= t.nodes.len() && rows_with_dropping <= e.spent, "{}: more than the whole tree", case.name);
        for (w, all) in b.work.iter().zip(&e.work) {
            assert!(w.histories <= all.histories && w.openings <= all.openings && w.rounds <= all.rounds && w.met <= all.met, "{} {method}: more than the whole tree", case.name);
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
    let n = e.plans[0].n;
    let (_, plausible) = plausible_sets(&t.nodes[0].q[..n], TIE_TOLERANCE, e.plans[0].rounding).unwrap();
    let names = case.physics.all_observations(0);
    assert!((0..plausible.len()).all(|a| plausible[a] == policy.iter().any(|x| x.0 == a)), "{what}: {policy:?} is not {plausible:?}");
    assert_eq!(tree.nodes.len(), t.nodes.len(), "{what}: histories");
    assert_eq!(tree.runs as u64, t.rounds.max(1), "{what}: rounds");
    let bits = |x: f64| x.to_bits();
    let mut pairs = vec![(0, 0)];
    while let Some((theirs, mine)) = pairs.pop() {
        let (c, h) = (tree.nodes[theirs].cert.as_ref().unwrap(), &t.nodes[mine]);
        assert_eq!((bits(c.lo.unwrap()), bits(c.hi.unwrap())), (bits(h.lo), bits(h.hi)), "{what}: value");
        for a in 0..n {
            assert_eq!((bits(c.q_lo[a]), bits(c.q_hi[a])), (bits(h.q[a].0), bits(h.q[a].1)), "{what}: action {a} with {} steps to go", h.r);
        }
        assert_eq!((c.pruned.clone(), c.solved), ((0..n).map(|a| h.dropped & 1 << a != 0).collect(), h.solved), "{what}: dropped and solved");
        for a in (0..n).filter(|&a| h.branches[a].known()) {
            for b in t.of(mine, a) {
                let o = names[b.seen as usize];
                assert_eq!(tree.child(theirs, a, o).is_some(), b.child != NONE, "{what}: children");
                if b.child != NONE {
                    pairs.push((tree.child(theirs, a, o).unwrap(), b.child as usize));
                }
            }
        }
    }
    let bank = &p.bank;
    let (laws, outlooks, starts) = (e.laws(), e.outlooks(), e.first_bounds());
    assert_eq!(bank.solves, laws.len() as u64, "{what}: models solved");
    for level in 1..case.level {
        let rows: Vec<[u64; 4]> = bank.searches.iter().filter(|x| x.0.0 == level).map(|x| *x.1).collect();
        let w = &e.work[level];
        assert_eq!(rows.iter().map(|r| r[0]).sum::<u64>(), w.by_tables + w.searched, "{what}: searches at level {level}");
        assert_eq!(rows.iter().map(|r| r[1]).sum::<u64>(), w.rounds + w.at_start, "{what}: rounds at level {level}");
    }
    for (cid, entry) in &bank.policies {
        assert_eq!(entry.policy[..], laws[cid][..], "{what}: the actions of a model");
    }
    assert_eq!(bank.filter.sizes().0, e.successors().len(), "{what}: nested beliefs formed");
    assert_eq!(bank.rewards.values().map(|r| r.len()).sum::<usize>(), e.rewards().len(), "{what}: rewards");
    let (theirs, mine) = (bank.laws.len(), outlooks.len());
    let right = match (e.rules.all_outlooks, TIMED) {
        (true, true) => theirs <= mine,
        (false, false) => theirs >= mine,
        _ => theirs == mine,
    };
    assert!(right, "{what}: {mine} observation probabilities, our planner has {theirs}");
    if !e.rules.all_outlooks {
        // Those of the actions that were followed, at the root also of those that the bounds closed.
        let own: FxHashSet<u32> = t.nodes.iter().map(|h| e.object(h.model).cid).collect();
        let closed = |k: usize, a: usize| k == t.root && t.nodes[k].solved && t.nodes[k].q[a].1 - t.nodes[k].q[a].0 <= e.plans[0].epsilon;
        let read: FxHashSet<(u32, usize)> = (0..t.nodes.len()).flat_map(|k| (0..e.plans[0].n).filter(move |&a| t.nodes[k].opened & 1 << a != 0 || closed(k, a)).map(move |a| (e.object(t.nodes[k].model).cid, a))).collect();
        assert!(outlooks.keys().all(|k| !own.contains(&k.0) || read.contains(k)), "{what}: observation probabilities that our planner does not read");
    }
    for (key, mine) in &outlooks {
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
            let start = &starts[key];
            assert!((0..nb.q_lo.len()).all(|a| bits(nb.q_lo[a]) == bits(start.q[a].0) && bits(nb.q_hi[a]) == bits(start.q[a].1)), "{what}: first bounds");
        }
    }
    assert_eq!(bank.frontier.iter().map(|f| f.nodes.len()).sum::<usize>(), starts.len(), "{what}: first bounds");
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
                    checked[level] += check(&case, &every_method().collect::<Vec<_>>(), true) as usize;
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

/// A model of level 1 whose actions are close is solved by the search here. No made one is met by chance, so here all are.
#[test]
fn close_actions_are_left_to_the_search_here() {
    DOUBT.set(true);
    let mut left = 0;
    for (name, level, horizon, steps) in [("tiger-joint-v2", 2, 3, 1), ("tiger-joint-v1", 3, 2, 1), ("uav-v3", 2, 2, 1), ("pe-r2-v1", 2, 4, 2)] {
        for case in cases(name, &variants::physics(name).unwrap(), level, horizon, steps, 2) {
            assert!(check(&case, &["bb-early", "bb-early-last1", "hsvi-early-last1", "s3-early-last2"], true));
            for method in ["bb-early", "hsvi-early", "s3-early"] {
                let (mut e, m) = engine(&case, &format!("{method}-last1"));
                e.decide(&m, None).0.unwrap();
                let (x, module) = (&e.work[1], &e.one.as_ref().unwrap().counts);
                assert_eq!((x.by_module, x.by_tables + x.searched), (0, module.solved), "{} {method}", case.name);
                // Such a model is looked for once more among the beliefs of the search here, and so is every belief that this search forms.
                let models: usize = e.levels[1].minds.iter().filter(|x| x.one != NONE && x.law != 0).map(|x| x.atoms.len()).sum();
                assert_eq!(x.equal - module.equal, models as u64 + (x.scaled - module.scaled) / 2, "{} {method}: masses compared", case.name);
                left += module.solved;
            }
        }
        belief::reset();
    }
    DOUBT.set(false);
    assert!(left > 300, "{left}");
}

/// Domain, level, horizon, steps of history, beliefs.
fn a_few(groups: &[(&str, usize, usize, usize, usize)]) {
    for &(name, level, horizon, steps, want) in groups {
        let mut checked = 0;
        for case in cases(name, &variants::physics(name).unwrap(), level, horizon, steps, want) {
            checked += check(&case, &every_method().collect::<Vec<_>>(), true) as usize;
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

/// The lists of states are used; our planner and the exact solver do without. That the numbers are those of the atoms one by one is checked at every use.
/// A later decision keeps the layouts, as it keeps the tables; a cold one begins without.
#[test]
fn lists_of_states_are_used() {
    for (name, level, horizon) in [("tiger-joint-v1", 2, 3), ("uav-v1", 2, 2), ("pe-r2-v1", 2, 4)] {
        for case in cases(name, &variants::physics(name).unwrap(), level, horizon, 2, 1) {
            let lists = [("bb-early", [true, true, true, false]), ("bb", [true, true, false, true]), ("bb-early-free", [true, true, false, false]),
                ("hsvi-early", [true, true, false, false]), ("s3-early", [true, false, false, false]), ("s3-early-last1", [false; 4])];
            for (method, used) in lists.into_iter().chain([("planner-timed", [false; 4]), ("exact", [false; 4])]) {
                let (mut e, m) = engine(&case, method);
                e.decide(&m, None).0.unwrap();
                assert_eq!(e.lists.used.map(|n| n > 0), used, "{} {method}: {:?}", case.name, e.lists.used);
                let before = e.lists.used;
                e.restart(Forget::Beliefs);
                assert_eq!(e.lists.used, before);
                e.restart(Forget::Everything);
                assert_eq!(e.lists.used, [0; 4]);
            }
        }
        belief::reset();
    }
}

/// Every history above one whose values move hears of it, on every way and once for each, also where another way to it brings tighter bounds; bounds that
/// bring nothing are told to nobody. Each one that is told is one number read.
#[test]
fn every_way_hears_of_a_move() {
    let case = &cases("uav-v1", &variants::physics("uav-v1").unwrap(), 2, 3, 2, 1)[0];
    let ways = |t: &Tree, k: usize| -> BTreeSet<(usize, u8)> {
        std::iter::successors(t.ways.get(t.nodes[k].above as usize), |way| t.ways.get(way.2 as usize)).map(|way| (way.0 as usize, way.1)).collect()
    };
    let told = |t: &Tree| -> BTreeSet<(usize, u8)> { t.nodes.iter().enumerate().flat_map(|(k, h)| bits(h.stale).map(move |a| (k, a as u8))).collect() };
    let (mut tried, mut several) = (0, 0);
    for method in ["bb", "bb-early", "s5", "hsvi-early"] {
        let (mut e, m) = engine(case, method);
        e.decide(&m, None).0.unwrap();
        for level in 1..=case.level {
            let mut t = std::mem::take(&mut e.graphs[level]);
            for k in 0..t.nodes.len() {
                let (model, r, lo, hi, ways) = (t.nodes[k].model, t.nodes[k].r, t.nodes[k].lo, t.nodes[k].hi, ways(&t, k));
                if t.nodes[k].solved || ways.is_empty() {
                    continue;
                }
                t.nodes.iter_mut().for_each(|h| h.stale = 0);
                let before = e.work[level].bookkeeping.get();
                assert_eq!(e.begin(&mut t, model, r, (lo - 1.0, hi + 1.0)).unwrap(), k as u32);
                assert_eq!((told(&t), e.work[level].bookkeeping.get()), (BTreeSet::new(), before), "{method}: bounds that bring nothing");
                let tighter = (lo + (hi - lo) / 4.0, hi - (hi - lo) / 4.0);
                assert_eq!(e.begin(&mut t, model, r, tighter).unwrap(), k as u32);
                assert_eq!((t.nodes[k].lo, t.nodes[k].hi), tighter);
                assert_eq!((told(&t), e.work[level].bookkeeping.get()), (ways.clone(), before + ways.len() as u64), "{method}: a move is not told as it should be");
                (tried, several) = (tried + 1, several + (ways.len() > 1) as usize);
            }
        }
    }
    assert!(tried >= 50 && several >= 5, "{tried} histories, {several} of them behind more than one way");
}

/// A state whose probability is too small for a number drops out of a belief, and an observation that only it explains has none: whichever way the belief
/// is formed.
#[test]
fn a_belief_may_lose_a_state() {
    let physics = &variants::physics("pe-r2-v1").unwrap();
    // Some states after four steps, in pairs: some differ in the own cell, some in the other player's.
    let next = |state: u32| (0..16).flat_map(move |k| physics.transition(state, [k / 4, k % 4]).iter().map(|t| t.to).collect::<Vec<_>>());
    let step = |states: BTreeSet<u32>| -> BTreeSet<u32> { states.into_iter().flat_map(&next).collect() };
    let some: Vec<u32> = (0..4).fold(BTreeSet::from([physics.initial()[0].0]), |states, _| step(states)).into_iter().step_by(5).take(12).collect();
    let pairs = some.iter().flat_map(|&x| some.iter().filter(move |&&y| y > x).map(move |&y| [x, y]));
    type Afters = Vec<(u32, u64, Vec<(u32, u64)>)>;
    let after = |states: [u32; 2], before: Option<f64>, last: f64, a: usize| {
        let mut e = Engine::new(physics.clone(), 1, 2, Rules::named("bb-early").unwrap(), u64::MAX);
        let mut open = |x: f64| -> Result<Afters, String> {
            let atoms = [1.0 - x, x].iter().zip(&states).map(|(&mass, &state)| Atom { state, other: 0, mass }).collect::<Vec<_>>();
            let m = Id { level: 1, k: e.levels[1].one(&atoms, true) };
            let list = e.open(m, a, HISTORY).map_err(|e| format!("{e:?}"))?;
            let level = &e.levels[1];
            let atoms = |k: u32| level.minds[k as usize].atoms.iter().map(|x| (x.state, x.mass.to_bits())).collect();
            Ok(level.afters[list.range()].iter().map(|x| (x.seen, x.p.to_bits(), atoms(x.next))).collect())
        };
        let _ = before.map(&mut open);
        (open(last), e.lists.used[1])
    };
    let (mut fewer, mut none) = (0, 0);
    for states in pairs {
        for (a, tiny) in (0..physics.n_actions(0)).flat_map(|a| [5e-324, 1e-320, 1e-300].map(|x| (a, x))) {
            let ((right, by_list), (x, _)) = (after(states, None, tiny, a), after(states, Some(0.25), tiny, a));
            assert_eq!((&x, by_list), (&right, 0), "action {a}, probability {tiny}");
            let size = |x: &Afters| x.iter().map(|x| x.2.len()).sum::<usize>();
            match x {
                Ok(x) => fewer += (size(&x) < size(&after(states, None, 0.5, a).0.unwrap())) as usize,
                Err(_) => none += 1,
            }
        }
    }
    assert!(fewer > 0 && none > 0, "{fewer} beliefs lost a state, {none} observations have no belief");
}

/// Two thousand problems at levels 1 to 3 and horizons 1 to the study's. PART=k/n takes every n-th of them, DOMAINS=tiger,uav,pe those of these domains
/// alone, TIMES=2 twice as many beliefs of each kind.
#[test]
#[ignore]
fn two_thousand_problems() {
    let part = std::env::var("PART").unwrap_or("1/1".into());
    let (k, n) = part.split_once('/').map(|(k, n)| (k.parse::<usize>().unwrap(), n.parse::<usize>().unwrap())).unwrap();
    let domains = std::env::var("DOMAINS").unwrap_or("tiger,uav,wumpus,rc,pe".into());
    let times = std::env::var("TIMES").map_or(1, |x| x.parse::<usize>().unwrap());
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
                    if index % n != k % n || !domains.split(',').any(|x| x == domain) {
                        continue;
                    }
                    for case in cases(&name, &variants::physics(&name).unwrap(), level, horizon, steps, want * times) {
                        // The whole tree tells whether a second look at every history can be afforded.
                        let (mut e, m) = engine(&case, "exact");
                        e.limit = 150_000;
                        let small = e.decide(&m, None).0.is_ok();
                        // On the larger ones without the variants that only repeat the work of another method.
                        let repeats = |name: &str| name.ends_with("-apart") || name == "hsvi-sequences" || name == "bb-early-free";
                        let methods: Vec<&str> = every_method().filter(|name| small || !repeats(name)).collect();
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

/// A history of i with three steps to go and these bounds on its actions.
fn with_bounds(q: &[(f64, f64)]) -> History {
    let mut all = [(f64::NAN, f64::NAN); MOST];
    all[..q.len()].copy_from_slice(q);
    let (lo, hi) = (f64::NEG_INFINITY, f64::INFINITY);
    History::new(Id { level: 2, k: 0 }, 3, (lo, hi), all)
}

/// The example of the dissertation (Figure 5.4): the order of the steps under the printed bounds of three actions.
#[test]
fn order_of_the_steps_in_the_published_example() {
    let physics = variants::physics("tiger-joint-v1").unwrap();
    let e = Engine::new(physics.clone(), 2, 3, Rules::named("bb").unwrap(), u64::MAX);
    let plan = e.plans[0];
    let mut b0 = with_bounds(&[(150.0, 300.0), (100.0, 175.0), (200.0, 250.0)]);
    let step = |b0: &mut History, values, dropped: u8, next: usize| {
        let read = e.drop(&plan, b0).unwrap();
        e.close(&plan, b0, read).unwrap();
        assert_eq!(((b0.lo, b0.hi), b0.dropped, b0.solved), (values, dropped, false));
        assert_eq!((e.choose(b0, true).unwrap(), e.choose(b0, false).unwrap()), (next, next));
    };
    step(&mut b0, (200.0, 300.0), 0b010, 0);
    b0.q[0] = (175.0, 225.0);
    step(&mut b0, (200.0, 250.0), 0b010, 2);
    b0.q[2] = (230.0, 240.0);
    step(&mut b0, (230.0, 240.0), 0b011, 2);
    b0.q[2] = (236.0, 236.0);
    let read = e.drop(&plan, &mut b0).unwrap();
    e.close(&plan, &mut b0, read).unwrap();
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
                let mut root = with_bounds(&q);
                let read = e.drop(&e.plans[0], &mut root).unwrap();
                e.close(&e.plans[0], &mut root, read).unwrap();
                e.look_ahead(&e.plans[0], &mut root, whole_set).unwrap();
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

/// The two sets of actions are those of `plausible_sets`, also where intervals touch, cross zero or cross each other.
#[test]
fn sets_of_actions_are_those_of_the_planner() {
    let (mut rng, mut counts) = (PyRandom::from_int(8), [0; 3]);
    for k in 0..200_000 {
        let n = 1 + (rng.random() * MOST as f64) as usize;
        let base = [0.0, 1.0, -30.0, 1e6][k % 4];
        let mut number = || base + [0.0, 1e-9, 2e-9, 1e-3, 1.0][(rng.random() * 5.0) as usize] * (rng.random() * 6.0 - 3.0).round();
        let mut q: Vec<(f64, f64)> = (0..n).map(|_| (number(), number())).map(|(x, y)| (min(x, y), max(x, y))).collect();
        if k % 50 == 0 {
            q[0].0 = q[0].1 + 2e-9;
        }
        let rounding = [0.0, 1e-9, 1e-12][k % 3];
        match (plausible_sets(&q, TIE_TOLERANCE, rounding), plausible(&q, ends(&q), rounding)) {
            (Err(_), Err(_)) => counts[0] += 1,
            (Ok((sure, open)), Ok(set)) => {
                let as_flags = |set: u8| (0..n).map(|a| set & 1 << a != 0).collect::<Vec<_>>();
                assert_eq!((as_flags(certain(&q, set, rounding)), as_flags(set)), (sure.clone(), open.clone()), "{q:?} {rounding}");
                counts[1 + (sure == open) as usize] += 1;
            }
            (x, y) => panic!("{q:?}: {x:?}, {y:?}"),
        }
    }
    println!("bounds that cross, sets that differ, sets that agree: {counts:?}");
    assert!(counts.iter().all(|&x| x > 1000));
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
                let k = e.number(m);
                let (q, start) = (exact.q_values(m, *r).unwrap(), e.start(k, *r).unwrap());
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
        // Unequal weights.
        let mut mass: Mass = states.iter().enumerate().map(|(k, &s)| (s, (k + 1) as f64)).collect();
        let total: f64 = mass.iter().map(|x| x.1).sum();
        mass.iter_mut().for_each(|x| x.1 /= total);
        for method in ["bb", "bb-repeat", "bb-shifted", "bb-printed"] {
            let mut e = Engine::new(physics.clone(), 2, 3, Rules::named(method).unwrap(), u64::MAX);
            let shift = if method == "bb-shifted" { min(0.0, physics.reward_bounds(0).0) } else { 0.0 };
            let d = Definition { physics: physics.clone(), tables: e.rules.tables, shift };
            // The other agent may do anything, or it is at level 0.
            for (r, known) in (1..=3).flat_map(|r| [(r, false), (r, true)]) {
                let back = if known || d.tables == Tables::Joint { 0.0 } else { -d.ended(r) };
                let bounds = e.by_tables(2, r, known, &mass).unwrap();
                for a in 0..n {
                    let lines: Vec<Vec<usize>> = if method == "bb-repeat" {
                        vec![vec![a; r]]
                    } else {
                        (0..n.pow(r as u32 - 1)).map(|k| (0..r).map(|t| if t == 0 { a } else { k / n.pow(t as u32 - 1) % n }).collect()).collect()
                    };
                    let value = |line: &Vec<usize>| mass.iter().map(|&(s, w)| w * (d.low(s, line, known) + back)).sum::<f64>();
                    let (x, y) = (lines.iter().map(value).fold(f64::NEG_INFINITY, max), mass.iter().map(|&(s, w)| w * (d.high(s, a, r, known) + back)).sum::<f64>());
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
    let mut left = 0;
    for (name, level, horizon, steps) in [("tiger-joint-v3", 2, 3, 1), ("tiger-joint-v1", 3, 2, 0), ("uav-v4", 2, 2, 1), ("rc-cap4-v2", 2, 6, 1), ("pe-r5-v1", 2, 4, 2)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps, 2) {
            for method in LADDER.iter().chain(&OTHERS).chain(PLAIN.iter().filter(|x| !x.contains("-last"))) {
                let (mut e, m) = engine(&case, method);
                SEARCHED.set([0; 3]);
                e.decide(&m, None).0.unwrap();
                let (by_beginnings, by_lists) = (SEARCHED.get(), e.by_what_is_left());
                assert_eq!(count_again(&mut e, &m), e.spent, "{} {method}: products", case.name);
                assert_eq!(finished_again(&mut e, &m), e.work.iter().map(|w| [w.scaled, w.equal]).collect::<Vec<_>>(), "{} {method}: what it takes to finish beliefs", case.name);
                let m = e.number(&m);
                let m = e.object(m);
                let read = e.work.iter().map(|w| w.bookkeeping.get()).sum::<u64>();
                assert!(read > 0, "{} {method}: numbers read", case.name);
                if *method == "exact" {
                    assert_eq!(read, read_by_enumeration(&e), "{}: numbers read", case.name);
                }
                if !e.rules.habits && *method != "exact" {
                    let (looks, several) = lookups_again(&e, &m);
                    let (masses, values) = if e.rules.free { (0, 0) } else { (by_beginnings[0] + by_lists[0], by_beginnings[1] + by_lists[1]) };
                    assert_eq!((looks + values, several), (e.looks, masses), "{} {method}: look-ups, masses with several sequences", case.name);
                    assert_eq!((e.lists.used[3] as u64, e.lists.made), (by_lists[0], by_lists[3]), "{} {method}: by the sequences that are left", case.name);
                    left += by_lists[0];
                }
            }
        }
        belief::reset();
    }
    println!("masses whose best sequences were looked for among those that are left: {left}");
    assert!(left > 1000);
}

/// A belief as it may come from outside: half of one mass stands on a model that differs from its own by rounding alone.
fn with_a_twin(m: &Rc<Model>) -> Rc<Model> {
    let another = |of: &Rc<Model>, mass: Vec<(u32, Rc<Model>, f64)>| belief::model(&of.frame, Some(belief::from_rows(mass).unwrap()));
    let rows = &m.belief.as_ref().unwrap().mass;
    // Scaled to total 1 the first mass of a model may be the same as before; one of a few others is not.
    let twins = rows.iter().enumerate().flat_map(|(at, (_, other, _))| (1..5).map(move |k| (at, other, 1.0 + k as f64 * f64::EPSILON)));
    let twins = twins.map(|(at, other, more)| {
        let mass = other.belief.as_ref().unwrap().mass.iter().enumerate().map(|(k, x)| (x.0, x.1.clone(), if k == 0 { x.2 * more } else { x.2 }));
        (at, another(other, mass.collect()))
    });
    let (at, twin) = twins.into_iter().find(|(at, twin)| rows.iter().all(|x| x.1.cid != twin.cid) && rows[*at].1.cid != twin.cid).expect("another model");
    let mut mass = rows.clone();
    mass[at].2 /= 2.0;
    mass.push((mass[at].0, twin, mass[at].2));
    another(m, mass)
}

/// Models that differ by rounding alone become one when a belief comes from outside, and their masses are added up: that counts, and the belief is put
/// together again. Where no two beliefs are taken for one they stay two.
#[test]
fn a_belief_from_outside_is_put_together_again() {
    for (name, level, horizon, steps) in [("tiger-joint-v1", 2, 3, 2), ("uav-v2", 2, 2, 2), ("tiger-joint-v3", 3, 2, 1)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps, 2) {
            let m = with_a_twin(&case.model);
            let n = m.belief.as_ref().unwrap().mass.len() as u64;
            for method in LADDER.iter().chain(&OTHERS).chain(PLAIN.iter().filter(|x| !x.contains("-last"))) {
                let what = format!("{} {method}", case.name);
                let (mut e, _) = engine(&case, method);
                let (before, again) = (e.work[level].rows[HISTORY], entered_again(&mut e, &m)[level]);
                // At level 3 more of them may be one, with the models inside.
                assert!(if e.rules.merge { again[0] > 1 && again[1] < n && again[1] == again[2] } else { again == [0, 0, n] }, "{what}: two models are one: {again:?}");
                e.restart(Forget::Everything);
                assert_eq!((before, e.work[level].rows[HISTORY]), (0, 0));
                e.enter(&m, &mut FxHashMap::default()).unwrap();
                assert_eq!([e.work[level].rows[HISTORY], e.work[level].scaled / 2, e.work[level].equal], again, "{what}: what it takes to enter the belief");
                e.restart(Forget::Everything);
                e.decide(&m, None).0.unwrap();
                assert_eq!(count_again(&mut e, &m), e.spent, "{what}: products");
                assert_eq!(finished_again(&mut e, &m), e.work.iter().map(|w| [w.scaled, w.equal]).collect::<Vec<_>>(), "{what}: what it takes to finish beliefs");
            }
        }
        belief::reset();
    }
}

/// The tables that our planner keeps for itself, counted a second time from the transitions and observations behind every entry.
#[test]
fn tables_of_our_planner_counted_a_second_time() {
    for (name, level, horizon, steps) in [("tiger-joint-v3", 2, 3, 1), ("uav-v4", 2, 2, 1), ("rc-cap4-v2", 2, 6, 1), ("pe-r5-v1", 2, 4, 2)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps, 2) {
            let (mut e, m) = engine(&case, "planner-timed");
            e.decide(&m, None).0.unwrap();
            let mut again = 0;
            for (agent, f) in e.base.frontier.iter().enumerate() {
                let (n, others) = (physics.n_actions(agent), physics.n_actions(1 - agent));
                // The next states, the observations and both together after one own action and some of the other agent.
                let behind = |s: u32, a: usize, by: std::ops::Range<usize>| {
                    let mut sets = (FxHashSet::default(), FxHashSet::default(), FxHashSet::default());
                    for joint in by.map(|b| joint(agent, a, b)) {
                        for t in physics.transition(s, joint).iter().filter(|t| !physics.terminal(t.to)) {
                            sets.0.insert(t.to);
                            physics.observe(t.to, joint, agent).iter().for_each(|x| {
                                sets.1.insert(x.0);
                                sets.2.insert((x.0, t.to));
                            });
                        }
                    }
                    [sets.0.len(), sets.1.len(), sets.2.len()]
                };
                // Under a law that is known one entry stands for all actions of the other agent, else each has its own.
                let laws = |known: bool| -> Vec<std::ops::Range<usize>> { if known { vec![0..others] } else { (0..others).map(|b| b..b + 1).collect() } };
                let each = |s: u32, known: bool| (0..n).flat_map(|a| laws(known).into_iter().map(move |by| (a, by))).map(|(a, by)| behind(s, a, by)).filter(|x| x[0] > 0).collect::<Vec<_>>();
                again += f.qbar.keys().filter(|x| x.0 > 1).flat_map(|x| each(x.1, x.2)).map(|[_, seen, both]| n * both + seen + 1).sum::<usize>();
                again += f.alpha.keys().filter(|x| x.0 > 1).flat_map(|x| each(x.1, x.2)).map(|[next, ..]| next + 1).sum::<usize>();
                again += f.kernels.iter().map(|(&(s, a, b), kernel)| match b {
                    // The last step reads the expected reward alone.
                    LEVEL0 if kernel.successors.get().is_none() => others,
                    _ if kernel.successors.get().is_none() => 1,
                    LEVEL0 => (0..others).map(|b| behind(s, a, b..b + 1)).map(|[next, _, both]| 1 + next + both).sum::<usize>(),
                    _ => 1 + behind(s, a, b..b + 1)[2],
                }).sum::<usize>();
            }
            assert!(again > 0 && e.table_making() == again as u64, "{}: {} for the tables, {again} by their entries", case.name, e.table_making());
        }
        belief::reset();
    }
}

/// Probabilities added up first change neither the search nor what it finds, up to rounding, and save more products than they add numbers.
#[test]
fn observations_that_lead_to_the_same_model_are_one() {
    let (mut saved, mut steps, mut exact) = (FxHashMap::<&str, u64>::default(), [0; 2], [0; 2]);
    for (name, level, horizon, steps_before) in [("tiger-joint-v1", 2, 3, 2), ("tiger-joint-v3", 3, 2, 1), ("uav-v2", 2, 3, 1), ("uav-v1", 3, 2, 0), ("pe-r5-v1", 2, 4, 2)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps_before, 2) {
            for method in ["bb", "bb-early", "s2", "s5", "hsvi", "hsvi-early", "s3-early", "s3-early-last1"] {
                let what = format!("{} {method}", case.name);
                let (rules, (mut e, m)) = (Rules::named(method).unwrap(), engine(&case, method));
                let mut apart = Engine::new(physics.clone(), level, horizon, Rules { together: false, ..rules }, u64::MAX);
                let ((end, x, rounds), (other, y, its_rounds)) = (e.decide(&m, None), apart.decide(&m, None));
                assert!(end.is_ok() && other.is_ok());
                assert!(leader(&x) == leader(&y) && x.iter().zip(&y).all(|(x, y)| (x.0 - y.0).abs() < 1e-9 && (x.1 - y.1).abs() < 1e-9 || rounds != its_rounds), "{what}: {x:?} is not {y:?}");
                steps[(rounds != its_rounds) as usize] += 1;
                // The numbers added up: once for each model, action and law, all observations that share their next model with another one.
                let mut added = 0;
                for (level, x) in e.levels.iter().enumerate().take(level).skip(1) {
                    for (&(key, law), ways) in &x.by_law {
                        let (k, b, agent) = (key / MOST as u32, key as usize % MOST, x.agent);
                        let from = &e.steps[1 - agent].seen[law as usize..];
                        let next = |o: u32| {
                            let mind = &x.minds[k as usize];
                            let o = if mind.told[b] == NONE { o } else { e.alike[agent].first(mind.told[b], o) };
                            if mind.opened[b].known() { x.find(mind.opened[b], o, &mut 0).unwrap().next } else { x.nexts[(mind.nexts[b] + o) as usize] }
                        };
                        // The law ends where its probabilities make 1.
                        let mut whole = 0.0;
                        let all: Vec<(u32, f64)> = from.iter().take_while(|x| { let open = whole < 1.0 - 1e-9; whole += x.1; open }).map(|x| (next(x.0), x.1)).collect();
                        let mut models: Vec<u32> = all.iter().map(|x| x.0).collect();
                        models.sort_unstable();
                        models.dedup();
                        let ways = &x.ways[ways.range()];
                        assert!(ways.len() == models.len() && (ways.iter().map(|x| x.1).sum::<f64>() - 1.0).abs() < 1e-12, "{what}: level {level}");
                        for &(model, p) in ways {
                            let same: Vec<f64> = all.iter().filter(|x| x.0 == model).map(|x| x.1).collect();
                            assert!((same.iter().sum::<f64>() - p).abs() < 1e-15);
                            added += if same.len() > 1 { same.len() as u64 } else { 0 };
                        }
                    }
                }
                let sums = |e: &Engine, above: usize| -> [u64; 2] { [e.work[above..].iter().flat_map(|w| w.rows).sum(), e.work[above..].iter().map(|w| w.bookkeeping.get()).sum()] };
                let (with, without) = (sums(&e, 2), sums(&apart, 2));
                if rounds == its_rounds && e.work.iter().zip(&apart.work).all(|(x, y)| x.rounds == y.rounds && x.histories == y.histories) {
                    // By chance of rounding a value moves on one side and not on the other; then a few numbers more or less are read.
                    exact[(with[1] != without[1] + added) as usize] += 1;
                    assert!(with[1].abs_diff(without[1] + added) <= 2 + without[1] / 50, "{what}: numbers read {} and {added} added up, not {}", without[1], with[1]);
                    assert!(with[0] + with[1] <= without[0] + without[1], "{what}: more work than before: {with:?}, {without:?}");
                    assert_eq!((e.work[1].rows, e.looks), (apart.work[1].rows, apart.looks), "{what}: the work of level 1");
                }
                *saved.entry(name.split('-').next().unwrap()).or_default() += without[0] - with[0].min(without[0]);
            }
        }
        belief::reset();
    }
    println!("products saved {saved:?}; decisions with as many rounds, with others {steps:?}; numbers read as expected, others {exact:?}");
    assert!(saved["tiger"] > 1000 && saved["uav"] > 1000 && steps[0] > 4 * steps[1] && exact[0] > 4 * exact[1]);
}

/// A decision with everything since the start of the game is the one at the belief behind the history; i's own updates are counted with it, and no table
/// is made twice.
#[test]
fn decisions_since_the_start_of_the_game() {
    let mut searches = [0; 2];
    for (name, level, horizon, steps) in [("tiger-joint-v1", 2, 3, 3), ("tiger-joint-v3", 3, 2, 1), ("uav-v2", 2, 3, 2), ("uav-v1", 3, 2, 1), ("pe-r5-v1", 2, 4, 3)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps, 2) {
            for method in ["bb", "bb-early", "hsvi", "hsvi-early", "s3-early", "exact", "hsvi-early-plain", "bb-early-last1", "hsvi-early-last2", "s3-early-last1"] {
                let what = format!("{} {method}", case.name);
                let ((mut alone, m), (mut since, _)) = (engine(&case, method), engine(&case, method));
                let start = build(&physics, level);
                let ((end, x, rounds), (other, y, its_rounds)) = (alone.decide(&m, None), since.decide_since(&start, &case.history, None));
                assert!(end.is_ok() && other.is_ok());
                agree(&x, &y, &what);
                if since.one.is_none() {
                    assert_eq!(count_again(&mut since, &start), since.spent, "{what}: products");
                    assert_eq!(finished_again(&mut since, &start), since.work.iter().map(|w| [w.scaled, w.equal]).collect::<Vec<_>>(), "{what}: what it takes to finish beliefs");
                }
                let near = x.iter().zip(&y).all(|(x, y)| (x.0 - y.0).abs() < 1e-9 && (x.1 - y.1).abs() < 1e-9);
                let same = near && rounds == its_rounds;
                searches[!same as usize] += 1;
                if same {
                    assert!(since.spent > alone.spent && since.table_making() >= alone.table_making(), "{what}: less than the decision alone");
                    assert!(since.work[level].beliefs >= alone.work[level].beliefs + steps as u64, "{what}: i's own updates");
                }
                // With no history it is the decision alone.
                let (mut again, m) = engine(&case, method);
                let (_, z, _) = again.decide_since(&m, &[], None);
                assert!(x == z && again.spent == alone.spent && again.table_making() == alone.table_making());
            }
        }
        belief::reset();
    }
    println!("decisions with the same search as at the belief alone, with another {searches:?}");
    assert!(searches[0] > 2 * searches[1]);
}

/// Two searches of one decision: the bounds of every action overlap, and the action that one takes may be best by the bounds of the other.
fn agree(x: &[(f64, f64)], y: &[(f64, f64)], what: &str) {
    assert!(x.iter().zip(y).all(|(x, y)| max(x.0, y.0) <= min(x.1, y.1) + 1e-9), "{what}: {x:?} and {y:?} exclude each other");
    for (x, y) in [(x, y), (y, x)] {
        assert!(y[leader(x)].1 >= ends(y).0 - 1e-9, "{what}: the action {} of {x:?} is not best in {y:?}", leader(x));
    }
}

/// A belief above level 1 holds one state for all that lead on in the same way, each model once with it. This changes nothing that the search finds and
/// makes less of everything in Pursuit-Evasion, nothing otherwise where no two states are one in this way.
#[test]
fn a_belief_holds_one_state_of_each_kind() {
    let (mut work, mut joined, mut searches) = (FxHashMap::<&str, [u64; 2]>::default(), 0, [0; 2]);
    for (name, level, horizon, steps_before) in [("tiger-joint-v1", 2, 3, 2), ("uav-v2", 2, 3, 1), ("uav-v1", 3, 2, 0), ("pe-r5-v1", 2, 4, 2), ("pe-r23-v2", 2, 5, 1), ("pe-r2-v1", 3, 2, 1)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps_before, 2) {
            for method in ["bb", "bb-early", "s2", "s5", "hsvi", "hsvi-early", "s3-early", "s3-early-last1", "bb-early-last1"] {
                let what = format!("{} {method}", case.name);
                let rules = Rules::named(method).unwrap();
                let [mut e, mut apart] = [true, false].map(|places| Engine::new(physics.clone(), level, horizon, Rules { places, ..rules }, u64::MAX));
                let ((end, x, rounds), (other, y, its_rounds)) = (e.decide(&case.model, None), apart.decide(&case.model, None));
                assert!(end.is_ok() && other.is_ok());
                agree(&x, &y, &what);
                for m in e.all().into_iter().filter(|m| m.level > 1) {
                    let atoms = e.mind(m).atoms.clone();
                    let kinds: FxHashSet<(Option<u64>, u32, u32)> = atoms.iter().map(|x| level_one::onward(&*physics, x.state)).zip(atoms.iter()).map(|(way, x)| (way, way.map_or(x.state, |_| 0), x.other)).collect();
                    assert_eq!(kinds.len(), atoms.len(), "{what}: a model twice with states that lead on in the same way");
                    let agent = e.agent(m);
                    assert!(atoms.iter().all(|x| e.side[agent].first(x.state) == x.state), "{what}: another state than the first of its kind");
                }
                // By rounding another one of several actions with the same bounds may be followed first.
                let near = x.iter().zip(&y).all(|(x, y)| (x.0 - y.0).abs() < 1e-9 && (x.1 - y.1).abs() < 1e-9);
                let same = near && rounds == its_rounds && e.work.iter().zip(&apart.work).all(|(x, y)| x.rounds == y.rounds);
                searches[!same as usize] += 1;
                let of = |e: &Engine| -> Vec<[u64; 9]> {
                    e.work[2..].iter().map(|w| [w.met, w.histories, w.openings, w.beliefs, w.rows.iter().sum(), w.lookups, w.bookkeeping.get(), w.scaled, w.equal]).collect()
                };
                let (with, without) = (of(&e), of(&apart));
                if !name.starts_with("pe") {
                    assert_eq!(with, without, "{what}: other work");
                    assert_eq!(e.table_making(), apart.table_making(), "{what}: other tables");
                } else if same {
                    assert!(with.iter().flatten().zip(without.iter().flatten()).all(|(x, y)| x <= y), "{what}: more work: {with:?}, before {without:?}");
                }
                let sums = work.entry(name.split('-').next().unwrap()).or_default();
                let all = |x: &[[u64; 9]]| x.iter().map(|x| x[4..].iter().sum::<u64>()).sum::<u64>();
                (sums[0], sums[1]) = (sums[0] + all(&with), sums[1] + all(&without));
                joined += (with != without) as usize;
            }
        }
        belief::reset();
    }
    println!("all work above level 1 with this and without {work:?}; decisions with less work {joined}; with the same search, with another {searches:?}");
    assert!(10 * work["pe"][0] < 9 * work["pe"][1] && joined > 20 && searches[0] > 2 * searches[1]);
}

/// Own observations that tell the same are found (`count_again` holds them against their definition), and to take them for one costs less than it saves.
/// Every decision is one that the search without this allows for: the bounds of every action overlap, and the action taken is best in both.
#[test]
fn own_observations_that_tell_the_same_are_one() {
    let (mut work, mut searches) = (FxHashMap::<&str, [u64; 2]>::default(), [0; 2]);
    for (name, level, horizon, steps_before) in [("tiger-joint-v1", 2, 3, 2), ("tiger-joint-v3", 3, 2, 1), ("uav-v2", 2, 3, 1), ("uav-v1", 3, 2, 0), ("pe-r5-v1", 2, 4, 2)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps_before, 2) {
            for method in ["bb", "bb-early", "s2", "s5", "hsvi", "hsvi-early", "s3-early", "s3-early-last1"] {
                let what = format!("{} {method}", case.name);
                let rules = Rules { paying: false, ..Rules::named(method).unwrap() };
                let [mut e, mut apart] = [true, false].map(|alike| Engine::new(physics.clone(), level, horizon, Rules { alike, ..rules }, u64::MAX));
                let m = case.model.clone();
                let ((end, x, rounds), (other, y, its_rounds)) = (e.decide(&m, None), apart.decide(&m, None));
                assert!(end.is_ok() && other.is_ok());
                agree(&x, &y, &what);
                assert!(apart.alike.iter().all(|x| x.made == 0) && !(name.starts_with("pe") && e.alike.iter().any(|x| x.made > 0)), "{what}: looked for with no need");
                assert_eq!([0, 1].map(|agent| looks_for_the_same(&mut e, agent)), [0, 1].map(|agent| e.alike[agent].made), "{what}: what it takes to find them");
                let same = rounds == its_rounds && e.work.iter().zip(&apart.work).all(|(x, y)| x.rounds == y.rounds && x.histories == y.histories);
                searches[!same as usize] += 1;
                // All work above level 1, with what it takes to find the observations.
                let above = |e: &Engine| {
                    let of = |w: &Work| w.rows.iter().sum::<u64>() + w.lookups + w.bookkeeping.get() + w.scaled + w.equal;
                    e.work[2..].iter().map(of).sum::<u64>() + e.alike.iter().map(|x| x.made).sum::<u64>()
                };
                assert!(!same || above(&e) <= above(&apart) + e.alike.iter().map(|x| x.made).sum::<u64>(), "{what}: more work than before");
                let sums = work.entry(name.split('-').next().unwrap()).or_default();
                (sums[0], sums[1]) = (sums[0] + above(&e), sums[1] + above(&apart));
            }
        }
        belief::reset();
    }
    println!("all work above level 1 with this and without {work:?}; decisions with the same search, with another {searches:?}");
    assert!(10 * work["tiger"][0] < 8 * work["tiger"][1] && 10 * work["uav"][0] < 8 * work["uav"][1] && work["pe"][0] == work["pe"][1] && searches[0] > searches[1]);
}

/// The masses added up first change neither the search nor what it finds, up to rounding. The rewards and the probabilities of observations take fewer
/// products from them, all together.
#[test]
fn masses_are_added_up_once() {
    let (mut saved, mut steps) = (FxHashMap::<&str, [u64; 2]>::default(), [0; 2]);
    for (name, level, horizon, steps_before) in [("tiger-joint-v1", 2, 3, 2), ("tiger-joint-v3", 3, 2, 1), ("uav-v2", 2, 3, 1), ("uav-v1", 3, 2, 0), ("pe-r5-v1", 2, 4, 2)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps_before, 2) {
            for method in ["bb", "bb-early", "s2", "s5", "hsvi", "hsvi-early", "s3-early", "s3-early-last1"] {
                let what = format!("{} {method}", case.name);
                let rules = Rules { alike: false, paying: false, ..Rules::named(method).unwrap() };
                let [mut e, mut apart] = [true, false].map(|pooled| Engine::new(physics.clone(), level, horizon, Rules { pooled, ..rules }, u64::MAX));
                let m = case.model.clone();
                let ((end, x, rounds), (other, y, its_rounds)) = (e.decide(&m, None), apart.decide(&m, None));
                assert!(end.is_ok() && other.is_ok());
                assert!(leader(&x) == leader(&y) && x.iter().zip(&y).all(|(x, y)| (x.0 - y.0).abs() < 1e-9 && (x.1 - y.1).abs() < 1e-9 || rounds != its_rounds), "{what}: {x:?} is not {y:?}");
                let same = rounds == its_rounds && e.work.iter().zip(&apart.work).all(|(x, y)| x.rounds == y.rounds && x.histories == y.histories);
                steps[!same as usize] += 1;
                let rows = |e: &Engine, kinds: &[usize]| e.work[2..].iter().flat_map(|w| kinds.iter().map(|&k| w.rows[k])).sum::<u64>();
                // The tables after the first step ask for these masses too, those of `apart` for each number of steps.
                let [with, without] = [&e, &apart].map(|e| rows(e, &[REWARD, OUTLOOK, PAIR]));
                assert!(rules.modeled_step || rows(&apart, &[PAIR]) == 0);
                if same {
                    // At worst a belief asks for the reward of one action alone: then the masses cost at most as many products as they save.
                    assert!(with <= 2 * without, "{what}: {with} products behind the rewards and observations, {without} before");
                    assert_eq!(rows(&e, &[HISTORY, MODEL, STATE]), rows(&apart, &[HISTORY, MODEL, STATE]), "{what}: other products");
                    if rules.late_beliefs {
                        assert!(with <= without, "{what}: {with} products behind the rewards and observations, {without} before");
                    }
                }
                let x = saved.entry(name.split('-').next().unwrap()).or_default();
                (x[0], x[1]) = (x[0] + with, x[1] + without);
            }
        }
        belief::reset();
    }
    println!("products behind rewards and observations with the masses and without {saved:?}; decisions with the same search, with another {steps:?}");
    assert!(saved["tiger"][0] < saved["tiger"][1] && saved["uav"][0] < saved["uav"][1] && saved["pe"][0] <= saved["pe"][1] && steps[0] > 4 * steps[1]);
}

/// An expected reward above level 1 takes a product for each transition with a reward of its own, from every physical state with an action of the other
/// agent, by the definition of the rewards, and none for the others. Which of them pay is looked for once for each list of them, a look for every one of
/// the list, and only where anything pays nothing. Nothing else changes, to the last bit.
#[test]
fn rewards_take_only_what_pays() {
    let mut products = FxHashMap::<&str, [u64; 2]>::default();
    for (name, level, horizon, steps_before) in [("tiger-joint-v3", 3, 2, 1), ("uav-v2", 2, 3, 1), ("uav-v1", 3, 2, 0), ("uav-v3", 3, 3, 1), ("pe-r5-v1", 2, 4, 2)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps_before, 2) {
            for method in ["bb", "bb-early", "s5", "hsvi", "hsvi-early", "hsvi-early-last1", "s3-early-last1"] {
                let (what, (mut e, m)) = (format!("{} {method}", case.name), engine(&case, method));
                let mut whole = Engine::new(physics.clone(), level, horizon, Rules { paying: false, ..e.rules }, u64::MAX);
                let (x, y) = (e.decide(&m, None), whole.decide(&m, None));
                assert!(x.0.is_ok() && y.0.is_ok());
                let bits = |q: &[(f64, f64)]| q.iter().map(|x| [x.0.to_bits(), x.1.to_bits()]).collect::<Vec<_>>();
                assert_eq!((bits(&x.1), x.2), (bits(&y.1), y.2), "{what}: another search");
                let rest = |e: &Engine| e.work.iter().map(|w| (w.rows[REWARD + 1..].to_vec(), w.lookups, w.bookkeeping.get(), w.scaled, w.histories, w.openings)).collect::<Vec<_>>();
                assert_eq!(rest(&e), rest(&whole), "{what}: other work");
                // The lists of physical states and actions of the other agent that were looked for, once for each belief.
                let listed = |e: &Engine, level: usize| e.all().into_iter().filter(|&m| m.level == level && e.mind(m).possible != NONE).map(|m| e.mind(m).pairs.len() as u64).sum::<u64>();
                for at in 1..=level {
                    assert_eq!(e.work[at].equal - listed(&e, at), whole.work[at].equal - listed(&whole, at), "{what}: other beliefs at level {at}");
                }
                assert_eq!(e.work[1].rows, whole.work[1].rows, "{what}: other work at level 1");
                let (laws, models): (_, FxHashMap<u32, Rc<Model>>) = (e.laws(), e.known(|m, cid, out| {
                    out.insert(cid, e.object(m));
                }));
                let (mut products_of, mut looks, mut lists) = (vec![0; level + 1], [0; 2], FxHashSet::default());
                for (cid, a) in e.rewards().into_keys().filter(|x| models[&x.0].frame.level > 1) {
                    let (me, at, all) = (models[&cid].frame.agent, models[&cid].frame.level, held(&models[&cid], &laws));
                    let n = all.len() as u64;
                    products_of[at] += all.iter().map(|&(s, b)| paying(&e, me, s, a, b).len() as u64).sum::<u64>();
                    if e.steps[me].unpaid && lists.insert((me, a, all)) {
                        looks[me] += n;
                    }
                }
                for at in 2..=level {
                    assert_eq!([&e, &whole].map(|e| e.work[at].rows[REWARD]), [products_of[at]; 2], "{what}: products behind the rewards of level {at}");
                }
                assert_eq!([0, 1].map(|k| e.alike[k].made - whole.alike[k].made), looks, "{what}: looks for what pays");
                let sums = products.entry(name.split('-').next().unwrap()).or_default();
                *sums = [sums[0] + products_of.iter().sum::<u64>(), sums[1] + looks[0] + looks[1]];
            }
        }
        belief::reset();
    }
    println!("products behind the rewards above level 1, looks for what pays: {products:?}");
    assert!(products.values().all(|x| x[0] > 0) && ["tiger", "pe"].iter().all(|x| products[x][1] == 0) && products["uav"][1] > 0);
}

/// With `level_one.rs` the search above level 1 is the same and does no more than without it. Its reading is all the work of level 1 and its making a
/// part of the tables, but for the models that are left to the search here.
#[test]
fn models_of_level_1_by_their_module() {
    let (mut same, mut fewer, mut close, mut others) = ([0; 2], 0, 0, 0);
    for (name, level, horizon, steps) in [("tiger-joint-v1", 2, 3, 2), ("tiger-joint-v3", 3, 2, 1), ("uav-v2", 2, 3, 1), ("uav-v1", 3, 2, 0), ("pe-r5-v1", 2, 4, 2), ("pe-r56-v2", 2, 5, 1)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps, 2) {
            for method in ["bb-early", "hsvi-early", "s3-early"] {
                let (mut plain, m) = engine(&case, method);
                let (end, bounds, rounds) = plain.decide(&m, None);
                end.unwrap();
                let entered = entered_again(&mut plain, &m);
                for last in 0..4 {
                    let what = format!("{} {method}-last{last}", case.name);
                    let (mut e, m) = engine(&case, &format!("{method}-last{last}"));
                    let (end, again, its_rounds) = e.decide(&m, None);
                    end.unwrap();
                    agree(&bounds, &again, &what);
                    // By rounding another one of several actions with the same bounds may be followed first, in one place or another.
                    let near = bounds.iter().zip(&again).all(|(x, y)| (x.0 - y.0).abs() < 1e-9 && (x.1 - y.1).abs() < 1e-9);
                    if !near || rounds != its_rounds || e.work[2..].iter().zip(&plain.work[2..]).any(|(x, y)| x.rounds != y.rounds) {
                        others += 1;
                        continue;
                    }
                    let work = |w: &Work| [w.met, w.rounds, w.histories, w.openings, w.beliefs, w.rows.iter().sum(), w.lookups, w.bookkeeping.get(), w.scaled, w.equal];
                    for above in 2..=level {
                        let (with, without) = (work(&e.work[above]), work(&plain.work[above]));
                        // Whether a bound has moved can hang on rounding: a little more bookkeeping. A belief that holds models of the module is always
                        // put together again when it is entered.
                        let more = |k: usize| [without[7] / 100, 2 * (entered[above][2] - entered[above][1])].get(k.wrapping_sub(7)).copied().unwrap_or(0);
                        assert!((0..with.len()).all(|k| with[k] <= without[k] + more(k)), "{what}: more work at level {above}: {with:?}, without the module {without:?}");
                        same[(0..with.len()).any(|k| k != 8 && with[k] != without[k]) as usize] += 1;
                    }
                    assert!(e.work[1].met <= plain.work[1].met);
                    fewer += (e.work[1].met < plain.work[1].met) as usize;
                    // A belief that nobody asks for is not formed here either.
                    let products = |e: &Engine| e.work[1].rows.iter().sum::<u64>();
                    assert!(products(&e) <= products(&plain), "{what}: more products behind the beliefs of level 1");
                    let (one, w) = (e.one.as_ref().unwrap(), &e.work[1]);
                    let counted = [one.counts.products, one.counts.lookups, one.counts.reads, one.counts.scaled, one.counts.equal];
                    let booked = [w.rows.iter().sum::<u64>(), w.lookups, w.bookkeeping.get(), w.scaled, w.equal];
                    let here = w.by_tables + w.searched;
                    if here == 0 {
                        assert_eq!(counted, booked, "{what}: the work of level 1");
                    } else {
                        assert!(counted.iter().zip(&booked).all(|(x, y)| x <= y) && counted != booked, "{what}: the work of level 1");
                        close += here;
                    }
                    let tables = e.averaging + e.side.iter().map(|x| x.table_products()).sum::<u64>() + e.alike.iter().map(|x| x.made).sum::<u64>();
                    assert_eq!(e.table_making(), tables + one.counts.making(), "{what}: tables");
                    let [making, reading] = one.counts.json(&e.one_before);
                    let sum = |x: &J, keys: &[&str]| keys.iter().map(|&key| x[key].as_u64().unwrap()).sum::<u64>();
                    assert_eq!(sum(&reading, &["products", "lookups", "bookkeeping", "scaled", "equal"]), one.counts.reading());
                    assert_eq!(sum(&making, &["finding_places", "averaged_law", "joined", "upper_table", "lower_table", "vectors", "comparisons"]), one.counts.making());
                }
            }
        }
        belief::reset();
    }
    println!("searches above level 1 with the same work and with less {same:?}, others {others}; decisions that met fewer models {fewer}; models with close actions {close}");
    assert!(same[0] > 100 && fewer > 0 && 10 * others < same[0] + same[1]);
    // Not for the methods that solve models by a program of their own.
    assert!(["exact-last1", "planner-last1", "bb-apart-last1", "bb-last10", "bb-last", "bb-again", "exact-again", "bb-early-again-apart", "bb-early-apart-again"].iter().all(|name| Rules::named(name).is_none()));
    // The name says how many steps come from the vectors, and nothing else is different.
    for (name, k) in ["bb", "bb-early", "s3-early", "hsvi-early"].iter().flat_map(|name| (0..4).map(move |k| (name, k))) {
        let rules = Rules::named(&format!("{name}-last{k}")).unwrap();
        assert!(rules.last == Some(k) && Rules { last: None, ..rules } == Rules::named(name).unwrap(), "{name}-last{k}: {rules:?}");
    }
}

/// The own observations after `a` at `m` by their definition, each with the first one of those whose probabilities have the same ratio to its own
/// wherever `m` can lead: nothing here is read off what the search has found, but for the actions of the models.
fn first_alike(e: &Engine, m: &Rc<Model>, a: usize, laws: &FxHashMap<u32, Law>) -> FxHashMap<u32, u32> {
    let (me, names) = (m.frame.agent, e.physics.all_observations(m.frame.agent));
    let mut by: FxHashMap<(u32, usize), FxHashMap<u32, f64>> = FxHashMap::default();
    if e.rules.merge && e.rules.pooled && e.rules.alike && m.frame.level > 1 {
        for (s, other, _) in &m.belief.as_ref().unwrap().mass {
            for &(b, _) in laws[&other.cid].iter() {
                for t in e.physics.transition(*s, joint(me, a, b)).iter().filter(|t| !e.physics.terminal(t.to)) {
                    by.entry((t.to, b)).or_insert_with(|| e.physics.observe(t.to, joint(me, a, b), me).iter().copied().collect());
                }
            }
        }
    }
    let p = |law: &FxHashMap<u32, f64>, o: u32| law.get(&o).copied().unwrap_or(0.0);
    let alike = |x: u32, y: u32| -> bool {
        let all: [f64; 2] = [x, y].map(|o| by.values().map(|law| p(law, o)).sum());
        all[0] > 0.0 && all[1] > 0.0 && by.values().all(|law| (p(law, x) / all[0] - p(law, y) / all[1]).abs() < 1e-12)
    };
    names.iter().map(|&o| (o, names.iter().copied().take_while(|&x| x != o).find(|&x| alike(x, o)).unwrap_or(o))).collect()
}

/// The physical states and actions of the other agent that a belief above level 1 holds possible.
fn held(m: &Model, laws: &FxHashMap<u32, Law>) -> BTreeSet<(u32, usize)> {
    m.belief.as_ref().unwrap().mass.iter().flat_map(|(s, other, _)| laws[&other.cid].iter().map(|x| (*s, x.0))).collect()
}

/// What it takes to find the own observations that tell the same, counted a second time: for each list and own action that was asked for every law read
/// off a transition; for each set of laws every probability compared, two observations law by law until their ratio is another one, and every probability
/// that is added to another one. Nothing where a next state shows one observation only.
fn looks_for_the_same(e: &mut Engine, agent: usize) -> u64 {
    let (laws, asked, names) = (e.laws(), e.firsts(), e.physics.all_observations(agent).len() as u32);
    let models: FxHashMap<u32, Rc<Model>> = e.known(|m, cid, out| {
        out.insert(cid, e.object(m));
    });
    let (mut lists, mut sets, mut n) = (FxHashSet::default(), FxHashSet::default(), 0);
    let p = |law: &[(u32, f64)], o: u32| law.iter().find(|x| x.0 == o).map_or(0.0, |x| x.1);
    let (steps, own) = (&mut e.steps[agent], |cid: u32| models[&cid].frame.agent == agent && models[&cid].frame.level > 1);
    let several = steps.several;
    for (cid, a) in asked.into_keys().filter(|x| several && own(x.0)) {
        let held = held(&models[&cid], &laws);
        if !lists.insert((a, held.clone())) {
            continue;
        }
        // The laws in the order in which they were first met.
        let mut met: BTreeMap<usize, Vec<(u32, f64)>> = BTreeMap::new();
        for (s, b) in held {
            for k in steps.after(s, a, b).range() {
                let own = steps.steps[k].own.range();
                met.insert(own.start, steps.seen[own].to_vec());
                n += 1;
            }
        }
        if !sets.insert(met.keys().copied().collect::<Vec<_>>()) {
            continue;
        }
        let mut kinds: Vec<Vec<u32>> = Vec::new();
        for o in (0..names).filter(|&o| met.values().any(|law| p(law, o) > 0.0)) {
            let same = kinds.iter().position(|kind| {
                let mut ratio = None;
                met.values().all(|law| {
                    n += 1;
                    let (x, y) = (p(law, kind[0]), p(law, o));
                    let first = *ratio.get_or_insert(if x > 0.0 { y / x } else { 1.0 });
                    if x == 0.0 {
                        ratio = None;
                    }
                    (x > 0.0) == (y > 0.0) && (x == 0.0 || (y / x / first - 1.0).abs() < 1e-12)
                })
            });
            match same {
                Some(k) => kinds[k].push(o),
                None => kinds.push(vec![o]),
            }
        }
        if kinds.iter().any(|kind| kind.len() > 1) {
            let added = |law: &Vec<(u32, f64)>, kind: &Vec<u32>| Some(kind.iter().filter(|&&o| p(law, o) > 0.0).count() as u64).filter(|&many| many > 1).unwrap_or(0);
            n += met.values().map(|law| kinds.iter().map(|kind| added(law, kind)).sum::<u64>()).sum::<u64>();
        }
    }
    n
}

/// What it takes to enter `start` with all models inside, each once, counted a second time: by level the masses that are added up because models or states
/// have become one, those of the beliefs that are put together again for this, and those of all beliefs.
fn entered_again(e: &mut Engine, start: &Rc<Model>) -> Vec<[u64; 3]> {
    let (mut out, mut open, mut met) = (vec![[0; 3]; e.levels.len()], vec![start.clone()], FxHashSet::default());
    while let Some(m) = open.pop() {
        let level = m.frame.level;
        if level == 0 || !met.insert(m.cid) {
            continue;
        }
        let (mut together, mut moved, all) = (FxHashMap::<(u32, u32), u64>::default(), false, &m.belief.as_ref().unwrap().mass);
        for (state, other, _) in all {
            let (first, k) = (e.first(level, *state), e.number(other));
            moved |= first != *state || k.level > 0 && e.object(k).cid != other.cid;
            *together.entry((first, k.k)).or_default() += 1;
            open.push(other.clone());
        }
        let n = together.len() as u64;
        assert!(moved || n == all.len() as u64);
        let joined: u64 = together.into_values().filter(|&n| n > 1).sum();
        out[level] = [out[level][0] + joined, out[level][1] + if moved { n } else { 0 }, out[level][2] + n];
    }
    out
}

/// What it takes to finish beliefs, counted a second time by level: two for each mass of a belief that was put together, as all are added up and divided by
/// their sum; one for each mass of every belief that was looked for among the known ones, and one for each physical state with an action of the other agent
/// of every belief whose list of these was looked for.
fn finished_again(e: &mut Engine, start: &Rc<Model>) -> Vec<[u64; 2]> {
    let mut out: Vec<[u64; 2]> = entered_again(e, start).into_iter().map(|[_, again, all]| [2 * again, all]).collect();
    let (opened, successors) = (e.opened(), e.successors());
    let single = successors.into_iter().filter(|((cid, a, _), _)| e.rules.enumerate || !opened.contains_key(&(*cid, *a))).map(|x| x.1);
    let all: Vec<Rc<Model>> = opened.values().flat_map(|x| x.iter().map(|y| y.2.clone())).collect();
    for next in all.into_iter().chain(single) {
        let (level, n) = (next.frame.level, next.belief.as_ref().unwrap().mass.len() as u64);
        out[level] = [out[level][0] + 2 * n, out[level][1] + n];
    }
    let laws = e.laws();
    for m in e.all().into_iter().filter(|&m| e.mind(m).possible != NONE) {
        out[m.level][1] += held(&e.object(m), &laws).len() as u64;
    }
    out
}

/// The transitions after a physical state and an action of each agent that pay or cost `me` anything.
fn paying(e: &Engine, me: usize, state: u32, a: usize, b: usize) -> Vec<(f64, f64)> {
    e.physics.transition(state, joint(me, a, b)).iter().map(|t| (t.p, t.r[me])).filter(|x| x.0 * x.1 != 0.0).collect()
}

/// The products behind the reward of `a` and behind all its observations for a belief about level 0, equal ones once for each power of two in the number of
/// times that they occur: those of one state with one probability and one reward, and those of one state, next state, observation and both probabilities.
fn different(e: &Engine, m: &Model, a: usize) -> [u64; 2] {
    let (me, physics, mut out) = (m.frame.agent, &e.physics, [0; 2]);
    for (state, other, _) in &m.belief.as_ref().unwrap().mass {
        assert_eq!(other.frame.level, 0);
        let (mut rewards, mut nexts) = (BTreeMap::<_, u32>::new(), BTreeMap::<_, u32>::new());
        for b in 0..physics.n_actions(1 - me) {
            paying(e, me, *state, a, b).iter().for_each(|x| *rewards.entry((x.0.to_bits(), x.1.to_bits())).or_default() += 1);
            for t in physics.transition(*state, joint(me, a, b)).iter().filter(|t| !physics.terminal(t.to)) {
                let seen = physics.observe(t.to, joint(me, a, b), me);
                seen.iter().filter(|x| x.1 != 0.0).for_each(|x| *nexts.entry((t.to, x.0, t.p.to_bits(), x.1.to_bits())).or_default() += 1);
            }
        }
        out = [out[0] + rewards.values().map(|n| n.count_ones() as u64).sum::<u64>(), out[1] + nexts.values().map(|n| n.count_ones() as u64).sum::<u64>()];
    }
    out
}

fn count_again(e: &mut Engine, start: &Rc<Model>) -> u64 {
    let entered: u64 = entered_again(e, start).iter().map(|x| x[0]).sum();
    let start = e.number(start);
    let (e, start) = (&*e, e.object(start));
    let mut models: FxHashMap<u32, Rc<Model>> = FxHashMap::default();
    let mut open = vec![start.clone()];
    open.extend(e.successors().into_values());
    open.extend(e.opened().into_values().flat_map(|x| x.into_iter().map(|y| y.2)));
    while let Some(m) = open.pop() {
        if models.insert(m.cid, m.clone()).is_none() {
            open.extend(m.belief.iter().flat_map(|b| b.mass.iter().map(|x| x.1.clone())));
        }
    }
    let (laws, opened, successors) = (e.laws(), e.opened(), e.successors());
    // The observations that tell the same as another one, and what was found of this.
    let first: FxHashMap<(u32, usize), FxHashMap<u32, u32>> =
        opened.keys().copied().chain(successors.keys().map(|x| (x.0, x.1))).chain(e.outlooks().keys().copied()).map(|(cid, a)| ((cid, a), first_alike(e, &models[&cid], a, &laws))).collect();
    for (key, mine) in e.firsts() {
        assert!(first.get(&key).is_none_or(|first| *first == mine), "observations that tell the same: {mine:?} is not {:?}", first[&key]);
    }
    // Observations of the other agent that lead it to the same model are one.
    let ways = |other: u32, to: u32, joint: Joint, agent: usize| -> usize {
        let law = e.physics.observe(to, joint, agent);
        let next = |o: u32| successors[&(other, joint[agent], first[&(other, joint[agent])][&o])].cid;
        if e.rules.merge && e.rules.together { law.iter().map(|x| next(x.0)).collect::<FxHashSet<_>>().len() } else { law.len() }
    };
    let law = |other: &Model| if other.frame.level == 0 { e.uniform(other.frame.agent) } else { laws[&other.cid].clone() };
    // Every (action of j, next state) of an atom of `m` under `a`: what follows it, the last argument the atom's model if it is above level 0.
    let sum = |cid: &u32, a: usize, each: &dyn Fn(u32, Joint, usize, Option<u32>) -> usize| -> u64 {
        let m = &models[cid];
        let me = m.frame.agent;
        let mut n = 0;
        for (state, other, _) in &m.belief.as_ref().unwrap().mass {
            for &(b, _) in law(other).iter() {
                let joint = joint(me, a, b);
                let next = e.physics.transition(*state, joint);
                n += next.iter().filter(|t| !e.physics.terminal(t.to)).map(|t| each(t.to, joint, me, Some(other.cid).filter(|_| other.frame.level > 0))).sum::<usize>();
            }
        }
        n as u64
    };
    // The own observations at a next state, those that tell the same as one.
    let seen = |key: (u32, usize), to, joint, agent| -> FxHashSet<u32> { e.physics.observe(to, joint, agent).iter().map(|x| first[&key][&x.0]).collect() };
    // From how many atoms the mass of a physical state with an action of the other agent comes.
    let pairs = |cid: &u32| -> FxHashMap<(u32, usize), u64> {
        let mut out = FxHashMap::default();
        for (state, other, _) in &models[cid].belief.as_ref().unwrap().mass {
            laws[&other.cid].iter().for_each(|&(b, _)| *out.entry((*state, b)).or_default() += 1);
        }
        out
    };
    let pooled = |cid: &u32| e.pooled(models[cid].frame.level);
    let masses = e.paired().iter().map(|cid| pairs(cid).values().filter(|&&n| n > 1).sum::<u64>()).sum::<u64>();
    let pays = |cid: &u32, a: usize, s: u32, b: usize| paying(e, models[cid].frame.agent, s, a, b).len() as u64;
    let of_pairs = |cid: &u32, a: usize| pairs(cid).keys().map(|x| pays(cid, a, x.0, x.1)).sum::<u64>();
    let of_atoms = |cid: &u32, a: usize| -> u64 {
        let of = |x: &(u32, Rc<Model>, f64)| law(&x.1).iter().map(|y| pays(cid, a, x.0, y.0)).sum::<u64>();
        models[cid].belief.as_ref().unwrap().mass.iter().map(of).sum()
    };
    // Where equal products are worked out once: what went by a layout for a list of states.
    let by_list = e.known(|m, cid, out| out.extend((0..MOST).map(|a| ((cid, a), e.mind(m).by_list.map(|set| set >> a & 1 == 1)))));
    let rewards = e.rewards();
    let rewards = rewards.keys().map(|key @ (cid, a)| match pooled(cid) {
        true => of_pairs(cid, *a),
        false if by_list[key][0] => different(e, &models[cid], *a)[0],
        false => of_atoms(cid, *a),
    });
    let rewards = rewards.sum::<u64>();
    let known = e.outlooks();
    let outlooks = known.keys().map(|(cid, a)| {
        if !pooled(cid) {
            return sum(cid, *a, &|to, j, me, _| seen((*cid, *a), to, j, me).len());
        }
        let me = models[cid].frame.agent;
        let after = |s: u32, b: usize| e.physics.transition(s, joint(me, *a, b)).iter().filter(|t| !e.physics.terminal(t.to)).map(|t| seen((*cid, *a), t.to, joint(me, *a, b), me).len() as u64).sum::<u64>();
        pairs(cid).keys().map(|&(s, b)| after(s, b)).sum()
    });
    let outlooks = outlooks.sum::<u64>();
    let whole = opened.keys().map(|key @ (cid, a)| match by_list[key][1] {
        true => different(e, &models[cid], *a)[1],
        false => sum(cid, *a, &|to, j, me, other| seen((*cid, *a), to, j, me).len() * other.map_or(1, |x| ways(x, to, j, 1 - me))),
    });
    let whole = whole.sum::<u64>();
    let single = successors.keys().filter(|(cid, a, _)| !opened.contains_key(&(*cid, *a)) || e.rules.enumerate);
    // One observation: one for each next state that shows it, above level 1 one for each next model there.
    let single = single.map(|(cid, a, o)| sum(cid, *a, &|to, j, me, other| if seen((*cid, *a), to, j, me).contains(o) { other.map_or(1, |x| ways(x, to, j, 1 - me)) } else { 0 }));
    // The masses are made for the beliefs of which a reward or anything about observations was asked for, and for no other.
    let mut asked: FxHashSet<u32> = e.rewards().keys().chain(e.outlooks().keys()).map(|x| x.0).filter(|cid| pooled(cid)).collect();
    if e.rules.alike {
        asked.extend(first.keys().map(|x| x.0).filter(|cid| pooled(cid)));
    }
    assert_eq!(asked, e.paired(), "beliefs whose masses were added up");
    // The probabilities of observations are read off the beliefs after them and take nothing. The exact solver has one for each, and where they are added up
    // apart above level 1 a whole opening has the same transitions as in `outlooks`.
    let deep = |cid: &u32| models[cid].frame.level > 1;
    let after = opened.iter().map(|((cid, a), after)| match e.rules {
        Rules { enumerate: true, .. } => after.len() as u64,
        Rules { read_off: false, .. } if deep(cid) => sum(cid, *a, &|to, j, me, _| seen((*cid, *a), to, j, me).len()),
        _ => 0,
    });
    let after = after.sum::<u64>();
    // For the first bounds of a history above level 1 the masses that lie at the same physical state, those of the other agent's action apart if the
    // tables begin after the first step.
    let at_state = |cid: &u32| -> u64 {
        let mut out = FxHashMap::<u32, u64>::default();
        models[cid].belief.as_ref().unwrap().mass.iter().for_each(|x| *out.entry(x.0).or_default() += 1);
        out.into_values().filter(|&n| n > 1).sum()
    };
    let bounds = e.first_bounds();
    let bounds = bounds.keys().filter(|x| deep(&x.0)).map(|(cid, r)| match e.rules.modeled_step {
        false => at_state(cid),
        true if *r > 1 && !pooled(cid) => pairs(cid).values().filter(|&&n| n > 1).sum(),
        true => 0,
    });
    entered + masses + rewards + outlooks + whole + single.sum::<u64>() + after + bounds.sum::<u64>()
}

/// The numbers that an enumeration reads beside its products: the values of all actions of every child and the best of them for the sum, the reward in
/// that sum, and the values of every model at its best actions.
fn read_by_enumeration(e: &Engine) -> u64 {
    let (values, opened, laws) = (e.exact_values(), e.opened(), e.laws());
    let agents: FxHashMap<u32, usize> = e.known(|m, cid, out| {
        out.insert(cid, e.agent(m));
    });
    let n = |cid: u32, r: usize| if values.contains_key(&(cid, r)) { e.physics.n_actions(agents[&cid]) } else { panic!("a value that was read and is not known") };
    let children = |cid: u32, r: usize| -> usize {
        opened.iter().filter(|x| x.0.0 == cid).flat_map(|x| x.1.iter()).map(|x| n(x.2.cid, r - 1) + 1).sum()
    };
    let inner = values.keys().filter(|x| x.1 > 1).map(|&(cid, r)| children(cid, r) + n(cid, r)).sum::<usize>();
    (inner + laws.keys().map(|&cid| n(cid, e.horizon)).sum::<usize>()) as u64
}

/// A new engine at the start of the game, with two steps to go: the belief there, and every (physical state, action of the other agent) of its atoms.
fn at_the_start(name: &str, level: usize, method: &str) -> (Engine, Id, Vec<(u32, usize)>) {
    let physics = variants::physics(name).unwrap();
    let mut e = Engine::new(physics.clone(), level, 2, Rules::named(method).unwrap(), u64::MAX);
    let m = e.enter(&build(&physics, level), &mut FxHashMap::default()).unwrap().0;
    let mut pairs = Vec::new();
    for x in e.mind(m).atoms.clone().iter() {
        let law = e.law(Id { level: level - 1, k: x.other }).unwrap();
        pairs.extend(bits(law).map(|b| (x.state, b)));
    }
    (e, m, pairs)
}

/// What the belief after one observation takes, by hand: a product for each of its weights, whatever the number of its factors. A next state that does not
/// show the observation takes none, and above level 1 a transition takes none beside those of its next models.
#[test]
fn one_observation_takes_a_product_for_each_weight() {
    let mut hidden = [0; 2];
    for (name, level) in [("tiger-joint-v1", 1), ("uav-v1", 1), ("pe-r2-v1", 1), ("tiger-joint-v1", 2), ("uav-v1", 2), ("pe-r2-v1", 2), ("tiger-joint-v1", 3)] {
        for method in ["hsvi", "hsvi-early", "s3-early", "s3-early-plain", "exact"] {
            let (mut e, m, pairs) = at_the_start(name, level, method);
            let (me, observations) = (e.agent(m), e.levels[level].observations as u32);
            for (a, o) in (0..e.levels[level].n).flat_map(|a| (0..observations).map(move |o| (a, o))) {
                let told = e.told(m, a).unwrap();
                if e.alike[me].first(told, o) != o {
                    continue;
                }
                let mut x = Scratch::default();
                let products = e.pour(&mut x, m, a, Some(o)).unwrap();
                let (weights, shown) = if x.seen.is_empty() { (0, 0) } else { (x.weights(o, false).len(), x.behind(o) as usize) };
                assert_eq!(products, weights as u64, "{name} level {level} {method}, action {a}, observation {o}");
                hidden[(level > 1) as usize] += pairs.iter().map(|&(s, b)| e.steps[me].after(s, a, b).len()).sum::<usize>() - shown;
            }
        }
    }
    assert!(hidden.iter().all(|&n| n > 100), "next states that do not show the observation, at level 1 and above: {hidden:?}");
}

/// Nothing is added up for the probability of an observation: it is what the masses of the belief after it add up to, and no search asks for it before it
/// has that belief. The probabilities are those that are added up apart, the observations are the same ones, and the decision is the same. The exact solver
/// has one for each belief that it forms.
#[test]
fn probabilities_are_read_off_the_beliefs() {
    let (mut read, mut unread, mut steps) = (0, 0, [0; 2]);
    for (name, level, horizon, steps_before) in [("tiger-joint-v1", 2, 3, 2), ("tiger-joint-v3", 3, 2, 1), ("uav-v2", 2, 3, 1), ("uav-v1", 3, 2, 0), ("pe-r5-v1", 2, 4, 2)] {
        for case in cases(name, &variants::physics(name).unwrap(), level, horizon, steps_before, 2) {
            for method in ["bb", "bb-early-last1", "s4", "hsvi", "hsvi-early", "hsvi-early-last1", "s3-early", "s3-early-last1"] {
                let (what, (mut e, m)) = (format!("{} {method}", case.name), engine(&case, method));
                let mut apart = Engine::new(case.physics.clone(), level, horizon, Rules { read_off: false, ..e.rules }, u64::MAX);
                let ((end, x, rounds), (other, y, its_rounds)) = (e.decide(&m, None), apart.decide(&m, None));
                assert!(end.is_ok() && other.is_ok());
                agree(&x, &y, &what);
                let same = rounds == its_rounds && e.work.iter().zip(&apart.work).all(|(x, y)| x.rounds == y.rounds && x.histories == y.histories);
                steps[!same as usize] += 1;
                let of = |e: &Engine| e.work.iter().map(|w| w.rows[OUTLOOK]).sum::<u64>();
                // Without a round nothing is asked about observations, however their probabilities are found.
                assert!(of(&e) == 0 && e.outlooks().is_empty() && (of(&apart) > 0 || rounds == 0), "{what}: products for the probabilities of observations");
                if same {
                    let rest = |e: &Engine| e.work.iter().map(|w| (w.rows.iter().sum::<u64>() - w.rows[OUTLOOK], w.lookups, w.scaled, w.equal)).collect::<Vec<_>>();
                    assert_eq!((rest(&e), e.alike.iter().map(|x| x.made).sum::<u64>()), (rest(&apart), apart.alike.iter().map(|x| x.made).sum()), "{what}: other work");
                    // An interval that moves by rounding alone is told to the histories above, so that what is read can differ a little.
                    let [x, y] = [&e, &apart].map(|e| e.work.iter().map(|w| w.bookkeeping.get()).sum::<u64>() as f64);
                    assert!((x - y).abs() <= 0.02 * x, "{what}: {x} and {y} numbers read");
                }
                let t = std::mem::take(&mut e.graphs[level]);
                for (h, a) in t.nodes.iter().flat_map(|h| (0..MOST).filter(|&a| h.branches[a].known()).map(move |a| (h, a))) {
                    let list = e.aside(|e| e.outlook(h.model, a).unwrap());
                    let (right, mine) = (&e.levels[level].outlooks[list.range()], &t.branches[h.branches[a].range()]);
                    assert!(right.iter().map(|x| x.0).eq(mine.iter().map(|x| x.seen)), "{what}: other observations");
                    for (x, (_, p)) in mine.iter().zip(right) {
                        assert!(if x.child == NONE { x.p.is_nan() } else { (x.p - p).abs() <= 1e-13 * p }, "{what}: the probability {} and not {p}", x.p);
                        *if x.child == NONE { &mut unread } else { &mut read } += 1;
                    }
                }
            }
            let (mut e, m) = engine(&case, "exact");
            e.decide(&m, None).0.unwrap();
            assert_eq!(e.work.iter().map(|w| w.rows[OUTLOOK]).sum::<u64>(), e.opened().values().map(|x| x.len() as u64).sum::<u64>(), "{} exact", case.name);
        }
        belief::reset();
    }
    println!("probabilities read {read}, observations without a belief {unread}; decisions with the same search, with another {steps:?}");
    assert!(read > 500 && unread > 20 && steps[0] > 9 * steps[1]);
}

/// What an expected reward takes, by hand: a product for each transition with a reward of its own, from every atom with every action of the other agent.
/// Above level 1 the masses of one physical state with one action of the other agent are one, but in the forms without this. Some moves have several such
/// transitions.
#[test]
fn a_reward_takes_a_product_for_each_transition_that_pays() {
    let mut several = 0;
    for (name, level) in [("tiger-joint-v1", 1), ("uav-v1", 1), ("pe-r2-v1", 1), ("tiger-joint-v1", 2), ("uav-v1", 2), ("pe-r2-v1", 2)] {
        for method in ["bb", "bb-early", "s3-early-plain", "exact"] {
            let (mut e, m, mut pairs) = at_the_start(name, level, method);
            if e.pooled(level) {
                pairs.sort_unstable();
                pairs.dedup();
            }
            for a in 0..e.levels[level].n {
                let before = e.work[level].rows[REWARD];
                e.reward(m, a).unwrap();
                let products: Vec<usize> = pairs.iter().map(|&(s, b)| paying(&e, e.agent(m), s, a, b).len()).collect();
                assert_eq!(e.work[level].rows[REWARD] - before, products.iter().sum::<usize>() as u64, "{name} level {level} {method}, action {a}");
                several += products.iter().filter(|&&n| n > 1).count();
            }
        }
    }
    assert!(several > 20, "{several} moves with more than one transition that pays");
}

/// Where a list of states has a layout, products that are equal whatever the masses are count once for each power of two in the number of times that they
/// occur: those of a reward and those of an update, by hand from the physics.
#[test]
fn equal_products_count_once_by_a_list_of_states() {
    let mut sums = BTreeMap::<&str, [[u64; 2]; 2]>::default();
    for name in ["tiger-joint-v1", "uav-v1", "pe-r2-v1"] {
        let cases = cases(name, &variants::physics(name).unwrap(), 2, 3, 2, 2);
        for (case, method) in cases.iter().flat_map(|x| ["bb", "bb-early"].map(|y| (x, y))) {
            let (mut e, m) = engine(case, method);
            e.decide(&m, None).0.unwrap();
            for m in e.all().into_iter().filter(|m| m.level == 1) {
                let (object, by_list, list) = (e.object(m), e.mind(m).by_list, e.list(m));
                for a in 0..e.levels[1].n {
                    let (pay, after) = (e.lists.pay(list, a, &mut e.steps[1]), e.lists.after(list, a, &mut e.steps[1]));
                    let laid = [pay.map(|x| [x.products, x.all()]), after.map(|x| [x.products, x.all()])];
                    for (k, want) in different(&e, &object, a).into_iter().enumerate().filter(|x| by_list[x.0] >> a & 1 == 1) {
                        let [once, all] = laid[k].unwrap();
                        assert_eq!(once, want, "{} {method}, action {a}", case.name);
                        let sum = &mut sums.entry(name).or_default()[k];
                        *sum = [sum[0] + once, sum[1] + all];
                    }
                }
            }
        }
        belief::reset();
    }
    println!("products of rewards and of updates by the layouts, equal ones once and as often as they occur: {sums:?}");
    assert!(sums.values().all(|x| x[1][0] > 0 && x.iter().all(|x| x[0] <= x[1])) && ["tiger-joint-v1", "uav-v1"].iter().all(|x| sums[x].iter().all(|x| x[0] < x[1])));
}

/// The numbers read in the first round of the published method, by hand: an action is opened at the root and nothing else happens. The sums of sequences
/// that are compared come from `is_the_best` and `by_what_is_left`.
#[test]
fn numbers_read_in_one_round() {
    let mut compared = 0;
    for (name, method) in ["tiger-joint-v1", "uav-v1", "pe-r2-v1"].iter().flat_map(|x| ["bb-apart", "bb"].map(|y| (x, y))) {
        let physics = variants::physics(name).unwrap();
        let mut e = Engine::new(physics.clone(), 1, 3, Rules::named(method).unwrap(), u64::MAX);
        let (n, what) = (e.plans[0].n, format!("{name} {method}"));
        SEARCHED.set([0; 3]);
        let mut t = planted(&mut e, &build(&physics, 1), false);
        // Where a mass lies at several states sums of sequences are compared, once for each belief.
        let sums = |e: &mut Engine| (SEARCHED.get()[2] + e.by_what_is_left()[2]) as usize;
        // Both ends of every action to see what may be dropped, and again for the history's value; where equal histories are one, one reading does for all.
        let read = if e.rules.merge { 2 * n } else { 4 * n };
        let before = e.work[1].bookkeeping.get() as usize;
        let first = sums(&mut e);
        assert_eq!(before, read + first, "{what}: the first bounds");
        e.round(&mut t).unwrap();
        // Equal children are one history if they are not kept apart.
        let (children, histories) = (t.branches.len(), t.nodes.len() - 1);
        assert!(if e.rules.merge { histories < children || !name.starts_with("tiger") } else { histories == children }, "{what}: {children} children, {histories} histories");
        // The root's choice, if it is not known from the reading before; the new histories; the action's interval from its reward and its children; what may
        // be dropped at the root, and its value. The root is not read once more at the end, since no other way has led to its children.
        let choice = if e.rules.merge { 0 } else { 4 * n };
        let round = choice + histories * read + sums(&mut e) - first + 1 + 2 * children + read;
        assert_eq!(e.work[1].bookkeeping.get() as usize - before, round, "{what}: a round with {children} new histories");
        compared += SEARCHED.get()[2];
    }
    assert!(compared > 100, "{compared} sums compared");
}

/// Once enough beliefs with a list of states have asked for the best sequences, the next one goes by those that are left: every value is one product with
/// a mass, and the sums are compared where an action has more than one.
#[test]
fn a_further_belief_reads_what_is_left() {
    let (mut told, mut laid_out) = (BTreeMap::<(&str, usize), [u64; 3]>::new(), 0);
    for (name, horizon) in [("tiger-joint-v1", 3), ("uav-v1", 3), ("pe-r2-v1", 4)] {
        let case = &cases(name, &variants::physics(name).unwrap(), 2, horizon, 2, 1)[0];
        let (mut e, m) = engine(case, "bb");
        e.decide(&m, None).0.unwrap();
        let (n, mut left) = (e.levels[1].n as u64, FxHashMap::default());
        for (m, r) in e.all().into_iter().filter(|m| m.level == 1).flat_map(|m| (2..=horizon).map(move |r| (m, r))) {
            let states: Vec<u32> = e.mind(m).atoms.iter().map(|x| x.state).collect();
            if states.len() == 1 {
                continue;
            }
            e.outside(m, r).unwrap();
            let making = e.tables();
            e.outside(m, r).unwrap();
            // The second one that asks takes out the sequences that are beaten. For that it reads every sequence at every state, a part of the making of tables.
            let laid = e.tables() - making;
            assert!(laid == 0 || laid == states.len() as u64 * n.pow(r as u32), "{name}, {r} steps, {states:?}: {laid} numbers read");
            laid_out += (laid > 0) as u64;
            let before = (e.looks, e.work[1].bookkeeping.get());
            e.outside(m, r).unwrap();
            let [all, compared] = *left.entry((states.clone(), r)).or_insert_with(|| e.left(&states, r));
            assert_eq!((e.looks - before.0, e.work[1].bookkeeping.get() - before.1), (states.len() as u64 * (all + n), compared), "{name}, {r} steps, {states:?}");
            let sum = told.entry((name, r)).or_default();
            *sum = [sum[0] + 1, sum[1] + all, sum[2] + compared];
        }
        belief::reset();
    }
    println!("by domain and steps to go: beliefs, sequences left, of them compared: {told:?}; lists laid out here {laid_out}");
    assert!(laid_out > 10, "{laid_out}");
    assert!(told.values().all(|x| x[0] > 0) && told.values().filter(|x| x[2] > 0).count() > 3);
}

/// After how many own observations of `a` the game goes on: the other agent plays what its models are found to play, at level 0 everything.
fn outcomes(e: &Engine, m: Id, a: usize) -> usize {
    let (me, physics) = (e.agent(m), &e.physics);
    let mut seen = FxHashSet::default();
    for atom in e.mind(m).atoms.iter() {
        for b in bits(e.mind(Id { level: m.level - 1, k: atom.other }).law) {
            let joint = joint(me, a, b);
            for t in physics.transition(atom.state, joint).iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)) {
                seen.extend(physics.observe(t.to, joint, me).iter().filter(|x| x.1 > 0.0).map(|x| x.0));
            }
        }
    }
    seen.len()
}

/// The same where the tables begin after the first step: for one round of the search that opens every child, of the one that follows the widest, and of
/// the one that solves the last two steps at once. Above level 1 every observation is taken by itself, as in the forms without the repairs. With two steps
/// to go the children have their last one: its rewards are exact, and the best of them is read.
#[test]
fn numbers_read_in_one_round_after_the_modeled_step() {
    let (mut last_steps, mut sharp) = (0, FxHashMap::default());
    // (At level 1 the tables are exact for one step, so that `s3` goes to no last step there.)
    let two = [(1, "s1r", 2), (2, "s1r-plain", 2), (2, "s3-plain", 2)];
    let three = [(1, "s1r", 3), (1, "s3", 3), (2, "s1r-plain", 3), (2, "s3-plain", 3), (2, "s4-plain", 3)];
    for name in ["tiger-joint-v1", "uav-v1", "pe-r2-v1"] {
        for &(level, method, horizon) in two.iter().chain(&three) {
            let physics = variants::physics(name).unwrap();
            let mut e = Engine::new(physics.clone(), level, horizon, Rules::named(method).unwrap(), u64::MAX);
            let (n, one, told) = (e.plans[0].n, e.rules.one_branch, format!("{name}, level {level}, horizon {horizon}, {method}"));
            let mut t = planted(&mut e, &build(&physics, level), false);
            // For every action its reward, and for every observation the best of the n values below and of those above, each a part of a sum. Then one reading.
            let first = |e: &Engine, m: Id| (0..n).map(|a| 1 + (2 * n + 2) * outcomes(e, m, a)).sum::<usize>() + 2 * n;
            let before = e.work[level].bookkeeping.get() as usize;
            assert_eq!(before, first(&e, t.nodes[0].model), "{told}: the first bounds");
            let (a, old) = (t.nodes[0].choice as usize, t.nodes[0].q);
            e.round(&mut t).unwrap();
            let (root, children) = (&t.nodes[0], outcomes(&e, t.nodes[0].model, a));
            assert_eq!(root.branches[a].len(), children);
            // Which child is the widest; for every child that is made what its parent says about it, below and above, divided by its probability.
            let made = root.branches[a].range().filter(|&x| t.branches[x].child != NONE).count();
            assert!(if one { made <= 1 } else { made == children }, "{told}: {made} of {children} children");
            let mut want = if one { 2 * children } else { 0 } + 2 * made;
            for h in &t.nodes[1..] {
                want += if horizon > 2 { first(&e, h.model) } else { n };
                // The last two steps: for every action that is left the best reward behind every observation, a part of the sum, and its own reward.
                let steps = if e.rules.two_steps { h.opened } else { 0 };
                want += bits(steps).map(|a| 1 + (n + 1) * outcomes(&e, h.model, a)).sum::<usize>();
                last_steps += steps.count_ones();
            }
            // The action is brought up to date, and if it has moved or is solved now, its history is read once more.
            want += 1 + 2 * children + if root.q[a] != old[a] || root.complete >> a & 1 == 1 { 2 * n } else { 0 };
            // Where a child is a history that is there already, what its parent says can move it: then the one way that leads there is told.
            let (read, there) = (e.work[level].bookkeeping.get() as usize - before, made - (t.nodes.len() - 1));
            assert!(want <= read && read <= want + there, "{told}: a round reads {read} numbers, by hand {want}; {there} of the children were there");
            *sharp.entry((level, method, horizon)).or_insert(false) |= there < n * (t.nodes.len() - 1);
        }
    }
    // For every form somewhere more numbers are read for the new children than those that were there can hide.
    assert!(sharp.values().all(|&x| x), "{sharp:?}");
    assert!(last_steps >= 6, "{last_steps} actions with their last two steps solved");
}

/// The forms without the repairs have none of them.
#[test]
fn plain_forms_repeat_everything() {
    for method in PLAIN {
        let x = Rules::named(method).unwrap();
        assert!(![x.together, x.pooled, x.alike, x.paying, x.places, x.read_off].contains(&true), "{method}");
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
                let mut t = planted(&mut e, &m, false);
                while !e.ended(&t).unwrap() {
                    // Before the round: what the children of every open action give.
                    let mut fresh = Vec::new();
                    for (k, h) in t.nodes.iter().enumerate() {
                        for a in bits(h.opened & !h.dropped).filter(|&a| h.branches[a].known() && h.branches[a].len() > 0) {
                            let reward = e.reward(h.model, a).unwrap();
                            let ends = |b: &Branch| if b.child == NONE { (b.lo, b.hi) } else { (b.p * t.nodes[b.child as usize].lo, b.p * t.nodes[b.child as usize].hi) };
                            let sum = |end: fn((f64, f64)) -> f64| reward + GAMMA * fsum(t.of(k, a).iter().map(|b| end(ends(b))));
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

/// The look-ups behind the first bounds of all histories: for each state of a mass the entries by first action, and those of the upper table unless both
/// hold the same numbers; before them, with j's modeled actions, every first step. Where the best of several sequences was looked for, because the mass
/// lies at several states, its entries of the lower table are not among them: the second number is that of these masses.
fn lookups_again(e: &Engine, start: &Rc<Model>) -> (u64, u64) {
    let mut models: FxHashMap<u32, Rc<Model>> = FxHashMap::default();
    let mut open = vec![start.clone()];
    open.extend(e.successors().into_values());
    open.extend(e.opened().into_values().flat_map(|x| x.into_iter().map(|y| y.2)));
    while let Some(m) = open.pop() {
        if models.insert(m.cid, m.clone()).is_none() {
            open.extend(m.belief.iter().flat_map(|b| b.mass.iter().map(|x| x.1.clone())));
        }
    }
    let laws = e.laws();
    // States that lead on in the same way are one where a belief of level 2 and above holds them.
    let place = |level: usize, s: u32| place(&*e.physics, if e.rules.merge && e.rules.places { level } else { 0 }, s);
    let several = std::cell::Cell::new(0);
    let entries = |agent: usize, r: usize, mass: &BTreeSet<(u64, bool)>| -> usize {
        let n = e.physics.n_actions(agent);
        let searched = e.rules.sequences && !e.rules.free && mass.len() > 1 && r > 1;
        several.set(several.get() + searched as u64);
        mass.len() * if searched || r == 1 && mass.iter().all(|x| x.1) { n } else { 2 * n }
    };
    let mut looks = 0;
    for &(cid, r) in e.first_bounds().keys() {
        let (m, me) = (&models[&cid], models[&cid].frame.agent);
        let mass = &m.belief.as_ref().unwrap().mass;
        if !e.rules.modeled_step {
            looks += entries(me, r, &mass.iter().map(|x| (place(m.frame.level, x.0), x.1.frame.level == 0)).collect());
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
                behind.extend(laws[&other.cid].iter().map(|&(b, _)| (*s, Some(b))));
            }
        }
        for a in 0..e.physics.n_actions(me) {
            let first = first_alike(e, m, a, &laws);
            let mut after: FxHashMap<u32, BTreeSet<(u64, bool)>> = FxHashMap::default();
            for &(s, b) in &behind {
                let mut steps = BTreeSet::new();
                for b in b.map_or(0..e.physics.n_actions(1 - me), |b| b..b + 1) {
                    for t in e.physics.transition(s, joint(me, a, b)).iter().filter(|t| t.p > 0.0 && !e.physics.terminal(t.to)) {
                        steps.extend(e.physics.observe(t.to, joint(me, a, b), me).iter().filter(|x| x.1 > 0.0).map(|x| (first[&x.0], t.to)));
                    }
                }
                looks += steps.len();
                steps.into_iter().for_each(|(o, to)| {
                    after.entry(o).or_default().insert((place(m.frame.level, to), b.is_none()));
                });
            }
            looks += after.values().map(|mass| entries(me, r - 1, mass)).sum::<usize>();
        }
    }
    (looks as u64, several.get())
}

/// The products behind the table of sequences: for each state with more than one step to go, own action and law of the next state one for every
/// sequence of the later actions and every next state, and one for the reward. The best line of one state is the best of all its lines.
#[test]
fn sequences_counted_a_second_time() {
    let (mut numbers, mut sums) = (PyRandom::from_int(5), [0; 3]);
    let mut cases: Vec<(Rc<dyn Physics>, usize)> = (0..100).map(|seed| (random(seed), 4)).collect();
    for (name, horizon) in [("tiger-joint-v1", 4), ("uav-v1", 3), ("rc-cap4-v2", 6), ("pe-r5-v1", 4)] {
        cases.push((variants::physics(name).unwrap(), horizon));
    }
    for (physics, horizon) in cases {
        for (agent, known) in [(0, false), (0, true), (1, false), (1, true)] {
            let (mut side, mut published) = (Side::new(&physics, agent, GAMMA, horizon), Published::new(0.0));
            let (n, others) = (side.n, side.others);
            let mut needed: BTreeSet<(usize, u32)> = BTreeSet::new();
            // Of the states that lead on in the same way one stands for all.
            let mut ones: FxHashMap<u64, u32> = FxHashMap::default();
            let mut one = |s: u32| level_one::onward(&*physics, s).map_or(s, |way| *ones.entry(way).or_insert(s));
            let mut open: Vec<(usize, u32)> = physics.initial().iter().map(|x| (horizon, one(x.0))).collect();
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
                        physics.transition(s, joint(agent, a, b)).iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)).map(|t| (one(t.to), t.p)).collect()
                    };
                    let laws: Vec<_> = (0..others).map(law).collect();
                    open.extend(laws.iter().flat_map(|x| x.keys().map(|&to| (r - 1, to))));
                    let with_reward = |n: usize| if n > 0 { n + 1 } else { 0 };
                    let sizes: usize = if known {
                        with_reward(laws.iter().flat_map(|x| x.keys()).collect::<BTreeSet<_>>().len())
                    } else {
                        (0..others).filter(|&b| laws.iter().position(|x| *x == laws[b]) == Some(b)).map(|b| with_reward(laws[b].len())).sum()
                    };
                    products += sizes * n.pow(r as u32 - 1);
                }
            }
            assert_eq!(published.made, products as u64, "{} agent {agent}, level 0 {known}", physics.name());
            // For any masses the best sequence is found, by beginnings and among those that are left (`is_the_best` and `none_beats_them` hold the definitions).
            let states: Vec<u32> = physics.initial().iter().map(|x| x.0).collect();
            for r in 2..=horizon {
                let some: Vec<u32> = (0..2 + numbers.choice(3)).map(|_| states[numbers.choice(states.len())]).collect();
                let lines: Vec<(f64, Rc<published::Lines>)> = some.iter().map(|&s| ([0.0, 1e-17, 0.25, 0.5, numbers.random()][numbers.choice(5)], published.lines(&mut side, r, s, known))).collect();
                let all: Vec<Rc<published::Lines>> = lines.iter().map(|x| x.1.clone()).collect();
                let worth = |k: usize| lines.iter().fold(0.0, |sum, (w, x)| sum + w * x.all[k]);
                for a in 0..n {
                    let (best, left) = (best_sequence(&lines, n, a, &mut Vec::new()), published::not_beaten(&all, n, a));
                    is_the_best(&lines, n, a, best);
                    none_beats_them(&all, n, a, &left);
                    assert_eq!(left.iter().map(|&k| worth(k)).fold(f64::NEG_INFINITY, max), worth(best.0));
                    (sums[0], sums[1], sums[2]) = (sums[0] + n.pow(r as u32 - 1), sums[1] + best.1, sums[2] + left.len());
                }
            }
        }
    }
    println!("sequences {}, sums to find the best by beginnings {}, sequences left {}", sums[0], sums[1], sums[2]);
    assert!(sums[1] < sums[0] && sums[2] < sums[0]);
    // Nothing is made for a state that has been made for another one that leads on in the same way, whoever asks.
    let (physics, horizon) = (variants::physics("pe-r2-v1").unwrap(), 4);
    let layers = layers(&physics, horizon);
    for (agent, known) in [(0, false), (0, true), (1, false), (1, true)] {
        let mut side = Side::new(&physics, agent, GAMMA, horizon);
        let (mut all, mut few, mut others) = (Published::new(0.0), Published::new(0.0), 0);
        for (r, &s) in (1..=horizon).rev().flat_map(|r| layers[r].iter().map(move |s| (r, s))) {
            let first = side.first(s);
            others += (first != s) as usize;
            assert_eq!(all.lines(&mut side, r, s, known).all, few.lines(&mut side, r, first, known).all);
            if !known {
                assert_eq!(all.printed(&mut side, &physics, r, s).low.all, few.printed(&mut side, &physics, r, first).low.all);
            }
        }
        assert!(all.made == few.made && others > 100, "agent {agent}: {} products, {} for one state of each kind, {others} others", all.made, few.made);
    }
}

/// The trace: one line for the first bounds and one after every round; its regret is never below the true one, no counter falls, the last line holds
/// the counts of the decision (`planner-timed` values its root once more after it), and a decision without it does the same work.
#[test]
fn traces_follow_the_search() {
    for (name, level, horizon, steps) in [("tiger-joint-v2", 2, 3, 1), ("tiger-joint-v4", 3, 2, 0), ("uav-v1", 2, 2, 1), ("rc-cap7-v3", 2, 7, 1)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps, 2) {
            for method in every_method().filter(|&name| name != "exact") {
                let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
                let (mut plain, m) = engine(&case, method);
                let q = exact.q_values(&m, horizon).unwrap();
                let (_, bounds, rounds) = plain.decide(&m, None);
                let (mut e, m) = engine(&case, method);
                let mut lines = Vec::new();
                assert_eq!(e.decide(&m, Some(&mut lines)).1, bounds);
                assert_eq!((lines.len() as u64, plain.spent, work_json(&plain.work, true)), (rounds + 1, e.spent, work_json(&e.work, true)), "{} {method}", case.name);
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
                assert!(sum(last, "rows") == e.spent || method == "planner-timed" && sum(last, "rows") < e.spent, "{} {method}: products", case.name);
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
    for method in every_method() {
        let (mut e, m) = engine(case, method);
        e.decide(&m, None).0.unwrap();
        let tables = if e.rules.habits { 0 } else { e.table_making() };
        assert_eq!((e.looks == 0, e.table_making() == 0), (method == "exact", method == "exact"), "{method}");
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
    let model = build(&physics, 3);
    let case = Case { name: "rc-cap4-v1 level 3 horizon 5".into(), physics, level: 3, horizon: 5, history: Vec::new(), model };
    for method in ["exact", "bb", "bb-early", "bb-early-last1"] {
        let (mut e, m) = engine(&case, method);
        let Err(Error::Unsupported(text)) = e.decide(&m, None).0 else { panic!("{method}: an update of j has an answer") };
        assert_eq!(text, "a model of agent j at level 2 gives probability 0 to observation 50 after its own action N", "{method}");
    }
}

/// With the tables of a first decision the same decision comes out the same, with the same work and nothing to make. Where the lowest level has layouts for
/// lists of states, they are there from the beginning and save some products and look-ups at this level.
#[test]
fn a_later_decision_makes_no_tables() {
    let mut fewer = 0;
    for (name, level, horizon, steps) in [("tiger-joint-v1", 2, 3, 2), ("tiger-joint-v2", 3, 2, 1), ("uav-v2", 2, 3, 1), ("rc-cap4-v1", 2, 7, 1), ("pe-r23-v1", 2, 4, 1)] {
        let physics = variants::physics(name).unwrap();
        for case in cases(name, &physics, level, horizon, steps, 1) {
            for method in every_method() {
                let (mut e, m) = engine(&case, method);
                // Products, look-ups and numbers read, and apart from them the decision with all the rest of its work. Where the lowest level has layouts for
                // lists of states, what it takes there stands with the first alone.
                let decide = |e: &mut Engine| {
                    let mut lines = Vec::new();
                    let (end, bounds, rounds) = e.decide(&m, Some(&mut lines));
                    end.unwrap();
                    let (sums, mut levels) = work_json(&e.work, true);
                    let mut counts = vec![e.spent, e.looks, sums[2]];
                    assert_eq!(counts, sums[..3]);
                    if e.listed(1) {
                        let lowest = levels.as_array_mut().unwrap().last_mut().unwrap().as_object_mut().unwrap();
                        ["rows", "rows_by_kind", "lookups", "bookkeeping"].iter().for_each(|&key| assert!(lowest.remove(key).is_some()));
                        for line in lines.iter_mut().map(|x| x.as_object_mut().unwrap()) {
                            counts.extend(["rows", "lookups"].map(|key| line.remove(key).unwrap().as_u64().unwrap()));
                        }
                    }
                    (counts, (bounds, rounds, sums[3], sums[4], levels, lines))
                };
                let first = decide(&mut e);
                let made = e.table_making();
                e.restart(Forget::Beliefs);
                let again = decide(&mut e);
                assert_eq!(first.1, again.1, "{} {method}: a later decision", case.name);
                assert!(first.0.iter().zip(&again.0).all(|(x, y)| if e.listed(1) { x >= y } else { x == y }), "{} {method}: more work than before: {:?}, {:?}", case.name, first.0, again.0);
                fewer += (first.0 != again.0) as usize;
                assert_eq!((made == 0, e.table_making()), (method == "exact", 0), "{} {method}: tables made", case.name);
                // Nor does the module tell the making of the first decision again.
                let of_the_module = e.one.as_ref().map(|one| one.counts.json(&e.one_before)[0].clone());
                assert!(of_the_module.iter().flat_map(|x| x.as_object().unwrap().values()).all(|x| x == 0), "{} {method}: {of_the_module:?}", case.name);
                e.restart(Forget::Everything);
                assert_eq!(decide(&mut e), first);
                assert_eq!(e.table_making(), made, "{} {method}: a cold decision makes all of them", case.name);
            }
        }
        belief::reset();
    }
    assert!(fewer > 10, "{fewer} later decisions with less work");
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
                let how = command::How { limit: u64::MAX, memory: u64::MAX, trace: false, again: true, from_start: false, game: false, shared, clock: true };
                let row = command::decision(&problem, method, Rules::named(method).unwrap(), how, &known).unwrap();
                assert!(row["cpu_seconds"].as_f64().unwrap() > 0.0 && row["again"]["cpu_seconds"].as_f64().unwrap() > 0.0);
                problem.physics.laws_stored()
            };
            let (after_one, after_own) = (bb(true), bb(false));
            let mut e = Engine::new(problem.physics.clone(), problem.level, problem.horizon, Rules::named(method).unwrap(), u64::MAX);
            let m = e.replayed(&build(&problem.physics, problem.level), &problem.history);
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
    assert!(row["proven"] == true && row["again"]["proven"] == true && row["again"]["leader"] == row["leader"]);
    assert!(row["again"]["table_making"] == 0 && row["table_making"].as_u64().unwrap() > 0);
    // With the module for level 1: its tables and vectors are not made again, its reading is the same.
    main(&words(format!("{file} --method s3-early-last2 --again --known {free} --out {}", folder.join("module").display()))).unwrap();
    let asked: J = serde_json::from_str(&std::fs::read_to_string(folder.join("module")).unwrap()).unwrap();
    let making = |row: &J| row["level_one_making"].as_object().unwrap().values().map(|x| x.as_u64().unwrap()).sum::<u64>();
    assert!(asked["proven"] == true && making(&asked) > 0 && making(&asked["again"]) == 0 && asked["again"]["table_making"] == 0);
    assert!(asked["level_one"] == asked["again"]["level_one"] && asked["level_one"]["solved"] == asked["levels"][1]["models_by_module"] && row.get("level_one").is_none());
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
    for (name, more) in [("whole", ""), ("whole-shared", " --replay shared")] {
        main(&words(format!("{file} --method bb-early-last1 --game --known {free} --out {}{more}", folder.join(name).display()))).unwrap();
    }
    let [mut own, mut shared] = ["whole", "whole-shared"].map(|name| serde_json::from_str::<Map<String, J>>(std::fs::read_to_string(folder.join(name)).unwrap().trim()).unwrap());
    let (replay, one) = (own.remove("replay").unwrap(), shared.remove("replay").unwrap());
    assert!(own == shared && own["game"].as_array().unwrap().len() > 1 && replay["rows"].as_u64().unwrap() > 0 && one["by"] == "one-search" && one["work"].as_u64().unwrap() > 0);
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
    // An option of another command, or of a later program.
    assert!(run(&file, &format!("{free} --last 1")).unwrap_err().contains("unknown option --last"));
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

/// Bounds by their definition where only some models of a belief are solved. The first step of these goes by their actions: the reward, and behind every
/// observation the best own action by the upper table. The others are free from the first step on, state by state. Below the action is repeated.
fn partly_by_definition(e: &mut Engine, m: Id, r: usize) -> Vec<(f64, f64)> {
    let (me, physics, atoms) = (e.agent(m), e.physics.clone(), e.mind(m).atoms.clone());
    let one = |e: &mut Engine, a: usize| {
        let (mut q, mut behind) = ((0.0, 0.0), BTreeMap::<(u32, u32), f64>::new());
        for x in atoms.iter() {
            let law = e.levels[m.level - 1].minds[x.other as usize].law;
            if law == 0 {
                q.0 += x.mass * e.side[me].repeated(r, x.state, false)[a];
                q.1 += x.mass * e.side[me].best(r, x.state, false)[a];
            }
            for b in bits(law) {
                let joint = joint(me, a, b);
                for t in physics.transition(x.state, joint).iter() {
                    let w = x.mass * share(law) * t.p;
                    q = (q.0 + w * t.r[me], q.1 + w * t.r[me]);
                    if r > 1 && !physics.terminal(t.to) {
                        physics.observe(t.to, joint, me).iter().for_each(|&(o, l)| *behind.entry((o, t.to)).or_insert(0.0) += w * l);
                    }
                }
            }
        }
        let mut best = BTreeMap::<u32, [f64; MOST]>::new();
        for (&(o, s), w) in &behind {
            q.0 += e.gamma * w * e.side[me].repeated(r - 1, s, false)[a];
            let high = e.side[me].best(r - 1, s, false);
            best.entry(o).or_insert([0.0; MOST]).iter_mut().zip(high.iter()).for_each(|(x, y)| *x += w * y);
        }
        let n = e.levels[m.level].n;
        q.1 += e.gamma * best.values().map(|x| x[..n].iter().copied().fold(f64::NEG_INFINITY, max)).sum::<f64>();
        q
    };
    (0..e.levels[m.level].n).map(|a| one(e, a)).collect()
}

/// As soon as some models of a belief are solved, the first step of its bounds goes by their actions. One model after the other is solved: the bounds are
/// those of the definition, they hold the exact values and get no wider, and they end as those that the forms without `again` begin with. Counted by hand.
/// Before, a history knows only what the one above it says, and reads one number.
#[test]
fn bounds_go_by_the_models_that_are_solved() {
    let mut partly = 0;
    for (name, level, horizon, steps) in [("tiger-joint-v1", 2, 3, 2), ("uav-v2", 2, 3, 1), ("pe-r5-v1", 2, 4, 2), ("tiger-joint-v3", 3, 2, 1), ("uav-v1", 3, 2, 1)] {
        let case = &cases(name, &variants::physics(name).unwrap(), level, horizon, steps, 1)[0];
        let mut exact = Exact::new(case.physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
        for r in 1..=horizon {
            let (mut e, start) = engine(case, "s3-early-again");
            let (m, what) = (e.enter(&start, &mut FxHashMap::default()).unwrap().0, format!("{}, {r} steps to go", case.name));
            let (n, models) = (e.levels[level].n, e.models(m));
            let counts = |e: &Engine| { let w = &e.work[level]; [w.rows.iter().sum(), w.lookups, w.bookkeeping.get(), w.scaled + w.equal] };
            let since = |e: &Engine, before: [u64; 4]| { let now = counts(e); [0, 1, 2, 3].map(|k| now[k] - before[k]) };
            let before = counts(&e);
            let (mut last, waits) = e.first_asked(m, r).unwrap();
            let waits = waits.unwrap();
            assert!(waits.open == models && waits.solved == 0 && since(&e, before) == [0, 0, 1, 0], "{what}: nothing is solved");
            let values = exact.q_values(&e.object(m), r).unwrap();
            assert!((0..n).all(|a| inside(values[a], last[a])), "{what}: {last:?} without any model");
            let mut tree = if r == horizon { Some(e.plant(m, false).unwrap()) } else { None };
            for (k, &other) in models.iter().enumerate() {
                e.law(Id { level: level - 1, k: other }).unwrap();
                let (minds, before) = (e.levels[level].minds.len(), counts(&e));
                let (q, waits) = e.first_asked(m, r).unwrap();
                let taken = since(&e, before);
                assert_eq!((e.levels[level].minds.len(), waits.map_or(vec![], |x| x.open)), (minds, models[k + 1..].to_vec()), "{what}: models that are open");
                let right = partly_by_definition(&mut e, m, r);
                let near = |x: f64, y: f64| (x - y).abs() <= 1e-9 * max(1.0, y.abs());
                for a in 0..n {
                    assert!(near(q[a].1, right[a].1) && (near(q[a].0, right[a].0) || k + 1 == models.len() && q[a].0 >= right[a].0), "{what}: {q:?} is not {right:?}");
                    assert!(inside(values[a], q[a]) && q[a].0 >= last[a].0 - 1e-9 && q[a].1 <= last[a].1 + 1e-9, "{what}: {:?} after {:?} for {}", q[a], last[a], values[a]);
                }
                last = q;
                if k + 1 < models.len() {
                    // The bounds of the solved part as if it stood alone. For the others the masses at one state are added up, then both ends of every action
                    // are read off the tables. Repeating an action is a sum over the observations and the reward, and either end one over two parts.
                    let (solved, open): (Vec<Atom>, Vec<Atom>) = e.mind(m).atoms.iter().partition(|x| e.levels[level - 1].minds[x.other as usize].law != 0);
                    let part = Id { level, k: e.levels[level].push(&solved) };
                    let before = counts(&e);
                    let alone = e.stepped(part, r).unwrap();
                    let mut want = since(&e, before);
                    e.levels[level].drop_last(part.k);
                    let states: Vec<usize> = open.iter().map(|x| open.iter().filter(|y| y.state == x.state).count()).collect();
                    want[0] += states.iter().filter(|&&x| x > 1).count() as u64;
                    want[1] += (2 * n) as u64 * open.iter().map(|x| x.state).collect::<FxHashSet<_>>().len() as u64;
                    want[2] += (1 + models.len() + 4 * n + alone.branches.iter().map(|x| x.len() + 1).sum::<usize>()) as u64;
                    assert_eq!(taken, want, "{what}: counts with {} of {} models", k + 1, models.len());
                    if let Some(t) = &mut tree {
                        // A history that waits reads the models that are open there, not all of them, and then both ends of every action if one has moved.
                        let before = counts(&e);
                        want[2] = want[2] + (models.len() - k) as u64 - models.len() as u64 + if e.ask_history(t, t.root).unwrap() { 2 * n as u64 } else { 0 };
                        assert_eq!(since(&e, before), want, "{what}: a history is asked with {} of {} models", k + 1, models.len());
                        assert!((0..n).all(|a| near(t.nodes[t.root].q[a].0, last[a].0) && near(t.nodes[t.root].q[a].1, last[a].1)), "{what}: {:?} is not {last:?}", t.nodes[t.root].q);
                        let before = counts(&e);
                        assert!(!e.ask_history(t, t.root).unwrap() && since(&e, before) == [0, 0, 1, 0], "{what}: nothing is new");
                    }
                    partly += 1;
                }
            }
            assert_eq!(last[..n], e.start(m, r).unwrap().q[..n], "{what}: all models are solved");
        }
    }
    assert!(partly > 80, "bounds with a part of the models: {partly}");
}

/// Before a search solves models it asks all histories of its plan that wait: `Engine::nothing_is_new` looks at every place where models are solved. Asked once
/// more it moves nothing, takes no product, and reads what is counted by hand. A model that is solved for one history is not solved for another one in vain: in
/// this decision of the UAV two of 33 models stay open.
#[test]
fn the_plan_is_asked_before_models_are_solved() {
    let mut asked = [0; 2];
    for (name, level, horizon, steps) in [("tiger-joint-v1", 2, 3, 2), ("uav-v2", 2, 3, 2), ("pe-r5-v1", 2, 4, 2), ("tiger-joint-v2", 3, 2, 1), ("uav-v3", 3, 2, 2)] {
        let case = &cases(name, &variants::physics(name).unwrap(), level, horizon, steps, 1)[0];
        for method in ["bb-early-again-last1", "hsvi-early-again", "s3-early-again-last1"] {
            let (mut e, start) = engine(case, method);
            let mut t = planted(&mut e, &start, false);
            while !e.ended(&t).unwrap() {
                e.round(&mut t).unwrap();
                let root = t.root;
                while !e.ended(&t).unwrap() {
                    if !e.ask_plan(&mut t, root, &mut FxHashSet::default()).unwrap() {
                        let counts = |e: &Engine| e.work.iter().map(|w| [w.rows.iter().sum(), w.lookups, w.bookkeeping.get(), w.scaled + w.equal]).collect::<Vec<[u64; 4]>>();
                        let (mut want, reads) = (counts(&e), e.nothing_is_new(&t));
                        want[level][2] += reads;
                        assert!(!e.ask_plan(&mut t, root, &mut FxHashSet::default()).unwrap());
                        assert_eq!(counts(&e), want, "{} {method}: the plan once more", case.name);
                        asked = [asked[0] + 1, asked[1] + reads];
                        break;
                    }
                }
            }
        }
    }
    assert!(asked[0] > 80 && asked[1] > 200, "times that a plan had nothing new, numbers read: {asked:?}");
    let physics = variants::physics("uav-v4").unwrap();
    for method in ["bb-early", "hsvi-early", "s3-early"] {
        for (name, solved) in [(format!("{method}-last1"), 33), (format!("{method}-again-last1"), 31)] {
            let mut e = Engine::new(physics.clone(), 2, 3, Rules::named(&name).unwrap(), u64::MAX);
            let m = e.replayed(&build(&physics, 2), &[(4, 2)]);
            e.restart(Forget::Everything);
            let (end, q, _) = e.decide(&m, None);
            assert!(end.is_ok() && leader(&q) == 2 && e.levels[1].solved == solved, "{name}: {} models solved", e.levels[1].solved);
        }
    }
}

/// What draws a round to a branch: the probability times the gap of its child, or what the history above it says as long as there is none. A child that is
/// solved draws nobody, whatever rounding has left open there.
#[test]
fn a_solved_child_has_no_gap() {
    let mut t = Tree::default();
    t.branches = vec![Branch { seen: 0, child: 0, p: 0.25, lo: 1.0, hi: 4.0 }];
    for (nodes, gap) in [(vec![], 3.0), (vec![false], 0.125), (vec![true], 0.0)] {
        t.nodes = nodes.into_iter().map(|solved| History { solved, ..History::new(Id { level: 1, k: 0 }, 1, (0.0, 0.5), [(0.0, 0.0); MOST]) }).collect();
        assert_eq!(t.gap(0), gap);
    }
}

/// The sum of two rows of counts, number by number.
fn added(x: &J, y: &J) -> J {
    match (x, y) {
        (J::Array(x), J::Array(y)) => x.iter().zip(y).map(|(x, y)| added(x, y)).collect(),
        (J::Object(x), J::Object(y)) => y.iter().map(|(key, y)| (key.clone(), if key == "level" { y.clone() } else { added(&x[key], y) })).collect(),
        _ => J::from(x.as_u64().unwrap() + y.as_u64().unwrap()),
    }
}

/// Counts without the longest search of each level.
fn additive(x: &J) -> J {
    match x {
        J::Array(x) => x.iter().map(additive).collect(),
        J::Object(x) => x.iter().filter(|x| x.0 != "longest_search").map(|(key, x)| (key.clone(), additive(x))).collect(),
        _ => x.clone(),
    }
}

/// A whole game by its command. The first decision has the numbers of the decision alone at the start; every one proves an action that is best by
/// enumeration, as the decision alone at its belief does; the parts add up to the whole; no model is solved a second time; and the last decision once more
/// takes nothing at all. A game with a listed belief on its way is refused, and a limit ends it where it is reached.
#[test]
fn a_game_keeps_what_has_been_solved() {
    let folder = std::env::temp_dir().join(format!("bb-2017-game-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let words = |text: String| Args::parse(&text.split(' ').map(str::to_string).collect::<Vec<_>>());
    let listed = |digest: &str| {
        std::fs::write(folder.join("list"), format!("uav\t2\t3\t{digest}\tstudy\n")).unwrap();
        made::Known::load(&folder.join("list")).unwrap()
    };
    let free = listed(&"0".repeat(64));
    let (mut cheaper, mut decisions, mut limited) = (0, 0, 0);
    for (domain, level, horizon, steps) in [("tiger-joint-v1", 2, 3, 4), ("uav-v2", 2, 3, 2), ("pe-r5-v1", 2, 4, 3), ("tiger-joint-v3", 3, 2, 2), ("uav-v1", 3, 2, 2)] {
        let case = &cases(domain, &variants::physics(domain).unwrap(), level, horizon, steps, 1)[0];
        let start = build(&case.physics, level);
        // The problem after so many steps of the game. All of them share the physics: which of several states stands for the others hangs on the order in which
        // they were met, and the tables on that.
        let problem = |steps: usize| {
            let model = engine(case, "bb-early").0.replayed(&start, &case.history[..steps]);
            let json = json!({"domain": domain, "steps": steps, "digest": belief::digest_of(model.belief.as_ref().unwrap()).to_string()});
            Problem { json: json.as_object().unwrap().clone(), physics: case.physics.clone(), level, horizon, q: None, history: case.history[..steps].to_vec() }
        };
        let row = |problem: &Problem, method: &str, more: &str, known: &made::Known| {
            let args = words(format!("x{more}"));
            let how = command::How { limit: args.int("limit", i64::MAX) as u64, memory: u64::MAX, trace: false, again: false, from_start: false, game: args.has("game"), clock: false, shared: false };
            belief::reset();
            command::decision(problem, method, Rules::named(method).unwrap(), how, known).map(J::Object)
        };
        let problems: Vec<Problem> = (0..=steps).map(problem).collect();
        let truth: Vec<J> = problems.iter().map(|x| row(x, "exact", "", &free).unwrap()["bounds"].clone()).collect();
        for method in ["bb", "bb-early", "bb-early-last1", "hsvi-early-last2", "s3-early-last1", "s3-early", "bb-early-again-last1", "hsvi-early-again", "s3-early-again-last2"] {
            let what = format!("{} {method}", case.name);
            let whole = row(&problems[steps], method, " --game", &free).unwrap();
            let game = whole["game"].as_array().unwrap();
            assert_eq!((game.len(), &whole["proven"]), (steps + 1, &J::Bool(true)), "{what}");
            let counts = |x: &J| J::Object(game[0]["so_far"].as_object().unwrap().keys().map(|key| (key.clone(), x[key].clone())).collect());
            assert_eq!(game[steps]["so_far"], counts(&whole), "{what}: the whole");
            assert_eq!(whole["rounds"], game.iter().map(|x| x["rounds"].as_u64().unwrap()).sum::<u64>(), "{what}: the rounds");
            let mut sum = additive(&game[0]["decision"]);
            for (t, line) in game.iter().enumerate() {
                let alone = row(&problems[t], method, "", &free).unwrap();
                assert_eq!((&line["steps"], &line["digest"], &line["support"], &line["models"]), (&J::from(t), &alone["digest"], &alone["support"], &alone["models"]), "{what}");
                if t == 0 {
                    let keys: Vec<&String> = line["decision"].as_object().unwrap().keys().filter(|&key| key != "everything").collect();
                    keys.iter().for_each(|&key| assert_eq!(line["decision"][key], additive(&alone[key]), "{what}: the first decision, {key}"));
                    assert!(["leader", "may_be_best", "bounds", "end", "proven", "rounds"].iter().all(|&key| line[key] == alone[key]), "{what}: the first verdict");
                } else {
                    sum = added(&sum, &line["decision"]);
                }
                assert_eq!(sum, additive(&line["so_far"]), "{what}: the first {} parts", t + 1);
                let columns = ["rows", "vector_rows", "lookups", "table_making", "bookkeeping", "scaled", "equal"];
                let everything = |x: &J| columns.iter().map(|&key| x[key].as_u64().unwrap()).sum::<u64>();
                assert_eq!(line["decision"]["everything"], everything(&line["decision"]), "{what}: all columns");
                let value = |a: &J| truth[t][a.as_str().unwrap()][0].as_f64().unwrap();
                let best = truth[t].as_object().unwrap().values().map(|x| x[0].as_f64().unwrap()).fold(f64::NEG_INFINITY, max);
                for x in [line, &alone] {
                    assert!(x["proven"] == true && best - value(&x["leader"]) < 1e-9, "{what}: after {t} steps {} is not best", x["leader"]);
                    assert!(x["bounds"].as_object().unwrap().iter().all(|(a, x)| inside(value(&J::from(a.as_str())), (x[0].as_f64().unwrap(), x[1].as_f64().unwrap()))), "{what}: bounds after {t} steps");
                }
                decisions += (t > 0) as u64;
                cheaper += (t > 0 && everything(&line["decision"]) < everything(&alone)) as u64;
            }
            // The same game without the command: equal counts, and every model whose actions are known has been solved once.
            let (mut e, _) = engine(case, method);
            let mut at = e.enter(&start, &mut FxHashMap::default()).map(|x| x.0);
            for t in 0..=steps {
                at = if t == 0 { at } else { e.after(at.unwrap(), case.history[t - 1]) };
                e.decide_at(Ok(*at.as_ref().unwrap()), None).0.unwrap();
                assert_eq!(game[t]["so_far"], J::Object(command::all_counted(&e)), "{what}: the game by hand, {t} steps");
            }
            for level in 1..level {
                let line = &whole["levels"][whole["levels"].as_array().unwrap().len() - level];
                let solved: u64 = ["models_by_tables", "models_searched", "models_by_module"].iter().filter_map(|&key| line.get(key)).map(|x| x.as_u64().unwrap()).sum();
                assert_eq!(solved, e.levels[level].minds.iter().filter(|x| x.law != 0).count() as u64, "{what}: models of level {level}");
            }
            let before = (work_json(&e.work, true).0, e.table_making());
            let (end, _, rounds) = e.decide_at(at, None);
            assert!(end.is_ok() && rounds == 0 && (work_json(&e.work, true).0, e.table_making()) == before, "{what}: the last decision once more");
            // One product less than the game takes, and as many as its first decision takes.
            let taken = |x: &J| ["rows", "lookups", "table_making"].iter().map(|&key| x[key].as_u64().unwrap()).sum::<u64>();
            for (limit, last) in [(taken(&whole) - 1, steps), (taken(&game[0]["decision"]), 1)] {
                let short = row(&problems[steps], method, &format!(" --game --limit {limit}"), &free).unwrap();
                let Some(lines) = short["game"].as_array() else {
                    assert_eq!(short["end"], "unfinished in the replay");
                    continue;
                };
                limited += 1;
                // Where the last decision takes no product the one before it is the last that can be stopped.
                assert!(lines.len() <= last + 1 && short["proven"] == false && short["stopped_by"] == "products", "{what}: a limit of {limit}");
                assert!(lines[..lines.len() - 1].iter().zip(game).all(|(x, y)| x == y) && lines[lines.len() - 1]["proven"] == false, "{what}: a limit of {limit}");
            }
        }
        for t in 0..=steps {
            let digest = problems[t].json["digest"].as_str().unwrap().to_string();
            let told = row(&problems[steps], "bb-early", " --game", &listed(&digest)).unwrap_err();
            assert!(told.contains("KNOWN") && told.contains(&digest), "{told}");
        }
        belief::reset();
    }
    println!("later decisions of a game: {decisions}, {cheaper} of them take less than the same decision alone; games that a limit ends: {limited}");
    assert!(4 * cheaper > 3 * decisions && limited > 10);
    std::fs::remove_dir_all(&folder).unwrap();
}

/// A row tells under each name what its engine has counted, by level and all together. The later decision in it does the same, but for the work at the
/// lowest level that the layouts of the first one save it, and no limit stops it: the first one was made within them.
#[test]
fn rows_tell_what_was_counted() {
    let folder = std::env::temp_dir().join(format!("bb-2017-rows-{}", std::process::id()));
    let words = |text: String| text.split(' ').map(str::to_string).collect::<Vec<_>>();
    std::fs::create_dir_all(&folder).unwrap();
    let list = folder.join("free.tsv");
    std::fs::write(&list, format!("uav\t2\t3\t{}\tstudy\n", "0".repeat(64))).unwrap();
    let mut saved = BTreeMap::<&str, u64>::new();
    for (domain, horizon) in [("tiger-joint-v1", 3), ("uav-v2", 3), ("pe-r5-v1", 4)] {
        let to = folder.join(domain);
        std::fs::create_dir_all(&to).unwrap();
        main(&words(format!("--make --domain {domain} --level 2 --horizon {horizon} --steps 2 --seed 1 --tries 9 --want 2 --known {} --folder {}", list.display(), to.display()))).unwrap();
        for file in std::fs::read_dir(&to).unwrap().map(|f| f.unwrap().path()) {
            for method in ["bb", "bb-early", "s1", "hsvi-early", "s3-early", "bb-early-last1", "s3-early-last2", "planner-timed", "exact"] {
                let out = folder.join(format!("{domain}-{method}-{}", saved.len()));
                let run = |more: &str| {
                    let _ = std::fs::remove_file(&out);
                    main(&words(format!("{} --method {method} --again --known {} --out {}{more}", file.display(), list.display(), out.display()))).unwrap();
                    serde_json::from_str::<J>(&std::fs::read_to_string(&out).unwrap()).unwrap()
                };
                let row = run("");
                belief::reset();
                let problem = variants::load(&file).unwrap();
                let mut e = Engine::new(problem.physics.clone(), problem.level, problem.horizon, Rules::named(method).unwrap(), u64::MAX);
                let m = e.replayed(&build(&problem.physics, problem.level), &problem.history);
                e.restart(Forget::Everything);
                let what = format!("{domain} {method}");
                for (part, level_by_level) in [("", &row["levels"]), ("again", &row["again"]["levels"])] {
                    let row = if part.is_empty() { &row } else { &row[part] };
                    e.decide(&m, None).0.unwrap();
                    // What the module takes to finish its beliefs is counted a second time in its own tests.
                    let finished = if e.one.is_some() { e.work.iter().map(|w| [w.scaled, w.equal]).collect() } else { finished_again(&mut e, &m) };
                    let of = |w: &Work, finished: &[u64; 2]| [w.rows.iter().sum(), w.lookups, w.bookkeeping.get(), finished[0], finished[1]];
                    let mut all = [0; 5];
                    for level in (1..e.work.len()).rev() {
                        let counts = of(&e.work[level], &finished[level]);
                        let told = ["rows", "lookups", "bookkeeping", "scaled", "equal"].map(|key| level_by_level[e.work.len() - 1 - level][key].as_u64().unwrap());
                        assert_eq!(told, counts, "{what} {part}: level {level}");
                        all.iter_mut().zip(counts).for_each(|(x, y)| *x += y);
                    }
                    assert_eq!(["rows", "lookups", "bookkeeping", "scaled", "equal"].map(|key| row[key].as_u64().unwrap()), all, "{what} {part}: all levels");
                    assert_eq!(row["table_making"].as_u64().unwrap(), e.table_making(), "{what} {part}: making");
                    assert!(row["proven"] == true && (row["scaled"].as_u64() > row["equal"].as_u64() || method == "s3-early"), "{what} {part}");
                    e.restart(Forget::Beliefs);
                }
                let sum = |row: &J| ["rows", "lookups", "bookkeeping"].iter().map(|&key| row[key].as_u64().unwrap()).sum::<u64>();
                *saved.entry(method).or_default() += sum(&row) - sum(&row["again"]);
                // The first decision within a limit that it just reaches, and the later one after it.
                let limit: u64 = ["rows", "lookups", "table_making"].iter().map(|&key| row[key].as_u64().unwrap()).sum();
                let mut within = run(&format!(" --limit {limit}"));
                assert_eq!(within.as_object_mut().unwrap().remove("limit"), Some(J::from(limit)));
                assert_eq!(within, row, "{what}: within its limit");
            }
        }
    }
    println!("what the layouts save a later decision: {saved:?}");
    assert!(saved.iter().all(|(&method, &n)| (n > 0) == ["bb", "bb-early", "hsvi-early", "s1", "s3-early"].contains(&method)), "{saved:?}");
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
            let row = crate::exact::reference_command(&Args::parse(&flags.split(' ').map(str::to_string).collect::<Vec<_>>())).unwrap();
            let mine: Vec<J> = history.iter().map(|&(a, o)| json!([physics.action_name(0, a), physics.obs_value(o).to_json()])).collect();
            assert_eq!((&row["history"], row["digest"].as_str().unwrap()), (&J::Array(mine), &digest[..]), "{flags}");
            let q = bank.q_values(&m, horizon).unwrap();
            assert!(q.iter().enumerate().all(|(a, x)| row["q"][physics.action_name(0, a)].as_f64().unwrap().to_bits() == x.to_bits()), "{flags}");
            compared += 1;
        }
    }
    assert!(compared >= 6, "only {compared} histories compared");
}
