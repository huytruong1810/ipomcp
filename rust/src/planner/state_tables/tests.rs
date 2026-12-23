//! The tables against `Frontier` and against sums written out, at every state that can be met.

use std::cell::RefCell;
use std::collections::BTreeSet;

use rustc_hash::FxHashMap;

use super::super::{variants, Frontier, LEVEL0};
use super::*;
use crate::domains::{Joint, Native, PE_CHASER_STARTS, PE_RUNNER_STARTS};
use crate::num::argmax;
use crate::pyval::V;
use crate::rng::PyRandom;
use crate::run::GAMMA;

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

pub(in crate::planner) fn random(seed: i64) -> Rc<dyn Physics> {
    Rc::new(crate::physics::Tables::new(Random::new(seed), &format!("random-{seed}")))
}

// ---------------------------------------------------------------- the numbers

/// By steps to go: the states that any actions of both agents can reach from the start of the game.
pub(in crate::planner) fn layers(physics: &Rc<dyn Physics>, horizon: usize) -> Vec<BTreeSet<u32>> {
    let mut out = vec![BTreeSet::new(); horizon + 1];
    out[horizon] = physics.initial().iter().filter(|x| x.1 > 0.0).map(|x| x.0).collect();
    for r in (1..horizon).rev() {
        for &s in &out[r + 1].clone() {
            for joint in (0..physics.n_actions(0)).flat_map(|a| (0..physics.n_actions(1)).map(move |b| [a, b])) {
                out[r].extend(physics.transition(s, joint).iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)).map(|t| t.to));
            }
        }
    }
    out
}

fn frontier(physics: &Rc<dyn Physics>, agent: usize) -> Frontier {
    let others = physics.n_actions(1 - agent);
    let level0 = Some((0..others).map(|b| (b, 1.0 / others as f64)).collect());
    Frontier { agent, level0, kernels: Default::default(), qbar: Default::default(), alpha: Default::default(), nodes: Default::default() }
}

/// Every table of both agents at every state and number of steps to go; the number of entries compared.
fn compare(physics: &Rc<dyn Physics>, horizon: usize) -> usize {
    let mut compared = 0;
    let layers = layers(physics, horizon);
    for agent in 0..2 {
        let (mut side, mut f) = (Side::new(physics, agent, GAMMA, horizon), frontier(physics, agent));
        let (n, others) = (side.n, side.others);
        let (lo, hi) = physics.reward_bounds(agent);
        let mut returns = 0.0;
        for r in 1..=horizon {
            returns = 1.0 + GAMMA * returns;
            let slack = 1e-12 * max(1.0, max(lo.abs(), hi.abs()) * returns);
            let mut check = |new: f64, old: f64, up: bool| {
                compared += 1;
                let outward = if up { new - old } else { old - new };
                assert!(if r == 1 { new == old } else { 0.0 <= outward && outward <= slack }, "{} agent {agent}, {r} steps to go, upper {up}: {new} is not {old}", physics.name());
            };
            for &s in &layers[r] {
                for known in [false, true] {
                    let (best, repeated) = (side.best(r, s, known), side.repeated(r, s, known));
                    let (up, low) = (f.qbar(&**physics, GAMMA, r, s, known), f.alpha_lo(&**physics, GAMMA, r, s, known));
                    for a in 0..n {
                        check(best[a], up[a], true);
                        check(repeated[a], low[a], false);
                    }
                    let same = if known { (side.known(r, s).0.into(), side.known(r, s).1.into()) } else { (side.below(r, s), side.above(r, s)) };
                    assert_eq!(same, (repeated, best));
                }
                let pair = side.pair(r, s);
                assert_eq!((pair.up.len(), pair.lo.len()), (n * others, n * others));
                for (a, b) in (0..n).flat_map(|a| (0..others).map(move |b| (a, b))) {
                    let kernel = f.kernel_with_successors(&**physics, s, a, b);
                    // No step follows the last one.
                    let mut row = |upper: bool, to: u32| match r {
                        1 => vec![0.0; n].into(),
                        _ if upper => f.qbar(&**physics, GAMMA, r - 1, to, false),
                        _ => f.alpha_lo(&**physics, GAMMA, r - 1, to, false),
                    };
                    let mut groups = Vec::new();
                    for (_, rows) in kernel.successors().groups() {
                        let next: Vec<(f64, Rc<[f64]>)> = rows.iter().map(|&(to, w)| (w, row(true, to))).collect();
                        let by_action: Vec<f64> = (0..n).map(|k| fsum(next.iter().map(|(w, q)| w * q[k]))).collect();
                        groups.push(by_action[argmax(by_action.iter().copied()).unwrap()]);
                    }
                    check(pair.up[a * others + b], kernel.reward + GAMMA * fsum(groups), true);
                    let worst: Vec<f64> = kernel.successors().alive.iter().map(|&(to, p)| p * row(false, to)[a]).collect();
                    check(pair.lo[a * others + b], kernel.reward + GAMMA * fsum(worst), false);
                }
            }
        }
        // Whatever is asked for again is there.
        let made = side.table_products();
        for r in 1..=horizon {
            for &s in &layers[r] {
                side.pair(r, s);
                side.known(r, s);
            }
        }
        assert_eq!(side.table_products(), made);
        check_physics(physics, &mut side, &mut f, &layers);
    }
    compared
}

/// Events, averages and the laws that an own action can lead to, against the kernels.
fn check_physics(physics: &Rc<dyn Physics>, side: &mut Side, f: &mut Frontier, layers: &[BTreeSet<u32>]) {
    let near = |x: f64, y: f64| (x - y).abs() <= 1e-14 * max(1.0, y.abs());
    for &s in layers.iter().flatten().collect::<BTreeSet<_>>() {
        for a in 0..side.n {
            let mut laws: Vec<(f64, FxHashMap<u32, f64>)> = Vec::new();
            for b in 0..side.others {
                let (event, kernel) = (side.event(s, a, b), f.kernel_with_successors(&**physics, s, a, b));
                let mut rows: Vec<(u32, u32, f64)> = event.next.iter().flat_map(|x| x.own.iter().map(|&(o, l)| (o, x.to, x.p * l))).filter(|x| x.2 > 0.0).collect();
                let mut theirs: Vec<(u32, u32, f64)> = kernel.successors().groups().flat_map(|(o, g)| g.iter().map(move |&(to, p)| (o, to, p))).filter(|x| x.2 > 0.0).collect();
                rows.sort_by(|x, y| x.partial_cmp(y).unwrap());
                theirs.sort_by(|x, y| x.partial_cmp(y).unwrap());
                assert_eq!((event.reward, &rows), (kernel.reward, &theirs));
                assert_eq!(event.own, 1 + event.next.iter().map(|x| x.own.len() as u64).sum::<u64>());
                assert_eq!(event.both, 1 + event.next.iter().map(|x| (x.own.len() * x.other.len()) as u64).sum::<u64>());
                let mut law: FxHashMap<u32, f64> = FxHashMap::default();
                kernel.successors().alive.iter().for_each(|&(to, p)| *law.entry(side.first(to)).or_default() += p);
                match laws.iter_mut().find(|x| x.1 == law) {
                    Some(x) => x.0 = min(x.0, kernel.reward),
                    None => laws.push((kernel.reward, law)),
                }
            }
            let mut moves: Vec<(f64, FxHashMap<u32, f64>)> = side.moves(s, a, false).into_iter().map(|(x, law)| (x, law.iter().copied().collect())).collect();
            assert_eq!(moves.len(), laws.len(), "{}: laws of the next state", physics.name());
            for (x, law) in laws {
                let k = moves.iter().position(|y| y.1 == law).unwrap();
                assert_eq!(moves.swap_remove(k).0, x);
            }
            let (average, kernel) = (side.average(s, a), f.kernel_with_successors(&**physics, s, a, LEVEL0));
            let mut theirs: Vec<(u32, u32, f64)> = kernel.successors().groups().flat_map(|(o, g)| g.iter().map(move |&(to, p)| (o, to, p))).filter(|x| x.2 > 0.0).collect();
            theirs.sort_unstable_by_key(|x| (x.0, x.1));
            assert!(near(average.reward, kernel.reward) && average.rows.len() == theirs.len());
            assert!(average.rows.iter().zip(&theirs).all(|(x, y)| (x.0, x.1) == (y.0, y.1) && near(x.2, y.2)));
            // The same next state behind the same observation under several actions of the other agent: these probabilities are added up.
            let mut ways: FxHashMap<(u32, u32), usize> = FxHashMap::default();
            for b in 0..side.others {
                let event = side.event(s, a, b);
                event.next.iter().flat_map(|x| x.own.iter().filter(|o| x.p * o.1 > 0.0).map(|o| (o.0, x.to))).for_each(|key| *ways.entry(key).or_default() += 1);
            }
            assert_eq!(average.own, (0..side.others).map(|b| side.event(s, a, b).own).sum::<u64>() + ways.values().map(|&n| all_of(n)).sum::<u64>());
        }
    }
}

/// Sums of three terms and more: the same number as `fsum`, to the last bit, with terms that cancel, that lie far apart and that are halves of
/// the last place.
#[test]
fn sums_of_fsum() {
    let mut rng = PyRandom::from_text("state_tables/sums");
    for round in 0..400_000 {
        let mut terms: Vec<f64> = (0..3 + rng.choice(8)).map(|_| (rng.random() - 0.5) * [1.0, 1e-9, 1e16, 40.0][rng.choice(if round % 2 == 0 { 1 } else { 4 })]).collect();
        match round % 5 {
            1 => terms.iter_mut().for_each(|x| *x = (*x * 8.0).round() / 8.0),
            2 => {
                let twin = -terms[rng.choice(terms.len())];
                terms.push(twin);
            }
            3 => {
                let big = 2f64.powi(rng.choice(60) as i32 - 30);
                terms = vec![big, big * f64::EPSILON / 2.0, [0.0, 1.0, -1.0][rng.choice(3)] * big * f64::EPSILON * f64::EPSILON];
            }
            4 => terms.iter_mut().for_each(|x| *x = [0.0, -0.0, *x][rng.choice(3)]),
            _ => {}
        }
        let (sum, known) = (total(terms.len(), |k| terms[k]), fsum(terms.iter().copied()));
        assert_eq!(sum.to_bits(), known.to_bits(), "{terms:?}");
    }
}

#[test]
fn numbers_of_the_planner() {
    let mut compared = 0;
    for (name, horizon) in [("tiger-joint", 5), ("uav", 4), ("rc-cap7", 9), ("pe-r2-c26", 6), ("pe-r59-c35", 6), ("wumpus3", 2), ("tiger-joint-v3", 5), ("uav-v2", 4), ("rc-cap4-v1", 9), ("pe-r23-v2", 6)] {
        let physics = variants::physics(name).unwrap();
        compared += compare(&physics, horizon);
    }
    println!("entries compared on the domains: {compared}");
}

#[test]
fn numbers_on_random_domains() {
    println!("entries compared on random domains: {}", (0..300).map(|seed| compare(&random(seed), 4)).sum::<usize>());
}

// ---------------------------------------------------------------- the count

/// The products behind the entries that some questions need, counted a second time: beliefs told apart by their probabilities to 12 digits.
struct Count<'a> {
    side: &'a Side,
    frontier: Frontier,
    /// The states looked at, and of those that lead on in the same way the one that stands for all.
    looked: RefCell<BTreeSet<u32>>,
    one: RefCell<FxHashMap<u64, u32>>,
    /// Entries needed: (steps to go, state, own action or none for the upper ones, known).
    needed: BTreeSet<(usize, u32, usize, bool)>,
}

impl Count<'_> {
    fn one(&self, s: u32) -> u32 {
        let Some(way) = onward(&*self.side.physics, s) else { return s };
        self.looked.borrow_mut().insert(s);
        *self.one.borrow_mut().entry(way).or_insert(s)
    }

    fn law(&self, s: u32, a: usize, entry: usize, known: bool) -> Vec<(u32, f64)> {
        let mut law: FxHashMap<u32, f64> = FxHashMap::default();
        for b in if known { 0..self.side.others } else { entry..entry + 1 } {
            for t in self.side.physics.transition(s, self.side.joint(a, b)).iter().filter(|t| t.p > 0.0 && !self.side.physics.terminal(t.to)) {
                *law.entry(self.one(t.to)).or_default() += t.p;
            }
        }
        let mut law: Vec<(u32, f64)> = law.into_iter().map(|(to, p)| (to, (p * 1e12).round())).collect();
        law.sort_unstable_by_key(|x| x.0);
        law
    }

    /// The next own actions that need a sum over these states with `r` steps to go: none of them is as good as another one everywhere.
    fn kept(&mut self, r: usize, states: &[u32], known: bool) -> usize {
        let physics = self.side.physics.clone();
        let q: Vec<Rc<[f64]>> = states.iter().map(|&s| self.frontier.qbar(&*physics, GAMMA, r, s, known)).collect();
        let mut kept: Vec<usize> = Vec::new();
        for a in 0..self.side.n {
            let as_good = |x: usize, y: usize| q.iter().all(|q| q[x] >= q[y] - 1e-13 * max(1.0, q[y].abs()));
            if !(a + 1..self.side.n).chain(kept.iter().copied()).any(|k| as_good(k, a)) {
                kept.push(a);
            }
        }
        kept.len()
    }

    /// In how many ways each next state comes about: those with several are added up.
    fn ways(&self, s: u32, a: usize, entry: usize, known: bool) -> u64 {
        let mut ways: FxHashMap<u32, usize> = FxHashMap::default();
        for b in if known { 0..self.side.others } else { entry..entry + 1 } {
            let law = self.side.physics.transition(s, self.side.joint(a, b));
            law.iter().filter(|t| t.p > 0.0 && !self.side.physics.terminal(t.to)).for_each(|t| *ways.entry(self.one(t.to)).or_default() += 1);
        }
        ways.into_values().map(all_of).sum()
    }

    /// For each entry of an own action: the states given away and the different beliefs over several states, with their weights; the products, and the
    /// probabilities that are added up: ways to one state behind one observation, observations that leave the same belief or the same one state.
    fn later(&self, s: u32, a: usize, entry: usize, known: bool) -> (Vec<(u32, u64)>, BTreeSet<Vec<(u32, u64)>>, [u64; 2]) {
        let mut seen: FxHashMap<u32, FxHashMap<u32, f64>> = FxHashMap::default();
        let mut ways: FxHashMap<(u32, u32), usize> = FxHashMap::default();
        let mut products = 0;
        for b in if known { 0..self.side.others } else { entry..entry + 1 } {
            let joint = self.side.joint(a, b);
            for t in self.side.physics.transition(s, joint).iter().filter(|t| t.p > 0.0 && !self.side.physics.terminal(t.to)) {
                for &(o, l) in self.side.physics.observe(t.to, joint, self.side.agent).iter() {
                    products += 1;
                    if l > 0.0 {
                        *seen.entry(o).or_default().entry(self.one(t.to)).or_default() += t.p * l;
                        *ways.entry((o, self.one(t.to))).or_default() += 1;
                    }
                }
            }
        }
        let (mut alone, mut shared): (FxHashMap<u32, (f64, usize)>, FxHashMap<Vec<(u32, u64)>, (f64, usize)>) = Default::default();
        let also = |known: &mut (f64, usize), weight: f64| *known = (known.0 + weight, known.1 + 1);
        for belief in seen.values() {
            let weight: f64 = belief.values().sum();
            if belief.len() == 1 {
                also(alone.entry(*belief.keys().next().unwrap()).or_default(), weight);
            } else {
                let mut key: Vec<(u32, u64)> = belief.iter().map(|(&to, p)| (to, (p / weight * 1e12).round() as u64)).collect();
                key.sort_unstable();
                also(shared.entry(key).or_default(), weight);
            }
        }
        let twice = ways.into_values().map(all_of).sum::<u64>() + alone.values().map(|x| all_of(x.1)).sum::<u64>();
        let twice = twice + shared.iter().map(|(key, x)| key.len() as u64 * all_of(x.1)).sum::<u64>();
        let mut alone: Vec<(u32, u64)> = alone.into_iter().map(|(to, x)| (to, (x.0 * 1e12).round() as u64)).collect();
        alone.sort_unstable();
        let shared = shared.into_iter().map(|(mut key, (w, _))| {
            key.push((u32::MAX, (w * 1e12).round() as u64));
            key
        });
        (alone, shared.collect(), [products, twice])
    }

    fn need(&mut self, r: usize, s: u32, a: usize, known: bool) {
        let s = self.one(s);
        if r == 0 || !self.needed.insert((r, s, a, known)) || r == 1 {
            return;
        }
        for own in if a == usize::MAX { 0..self.side.n } else { a..a + 1 } {
            for b in 0..self.side.others {
                for t in self.side.physics.transition(s, self.side.joint(own, b)).iter().filter(|t| t.p > 0.0 && !self.side.physics.terminal(t.to)) {
                    self.need(r - 1, t.to, a, known);
                }
            }
        }
    }

    /// The products, and the numbers that are added up besides.
    fn products(&mut self) -> [u64; 2] {
        let (n, others) = (self.side.n, self.side.others);
        let states = |known: bool, least: usize| self.needed.iter().filter(|x| x.0 >= least && (!known || x.3)).map(|x| x.1).collect::<BTreeSet<u32>>();
        // Rewards by both actions at every state, and once more where they are averaged; then the likelihoods at states with a later step, and
        // the probabilities of the next states where they are averaged.
        let mut products = ((states(false, 1).len() + states(true, 1).len()) * n * others) as u64;
        let mut added = 0;
        for known in [false, true] {
            let entries = if known { 1 } else { others };
            for s in self.needed.iter().filter(|x| x.0 > 1 && x.3 == known).map(|x| x.1).collect::<BTreeSet<u32>>() {
                for (a, entry) in (0..n).flat_map(|a| (0..entries).map(move |e| (a, e))) {
                    added += self.ways(s, a, entry, known);
                    if self.law(s, a, entry, known).len() > 1 {
                        let [new, twice] = self.later(s, a, entry, known).2;
                        products += new;
                        added += twice;
                    }
                    if known {
                        products += (0..others).map(|b| self.law(s, a, b, false).len() as u64).sum::<u64>();
                    }
                }
            }
        }
        for (r, s, a, known) in self.needed.clone().into_iter().filter(|x| x.0 > 1) {
            let entries = if known { 1 } else { others };
            // The reward and what comes later, where the game may go on.
            let own = if a == usize::MAX { 0..n } else { a..a + 1 };
            added += 2 * own.flat_map(|a| (0..entries).map(move |e| (a, e))).filter(|&(a, e)| !self.law(s, a, e, known).is_empty()).count() as u64;
            if a == usize::MAX {
                let mut different = BTreeSet::new();
                for (own, entry) in (0..n).flat_map(|a| (0..entries).map(move |e| (a, e))) {
                    let (alone, shared, _) = self.later(s, own, entry, known);
                    different.insert((alone, shared));
                }
                for (alone, shared) in different {
                    products += alone.len() as u64;
                    // What is best behind each of several beliefs is one of the numbers added up.
                    added += if alone.len() + shared.len() > 1 { shared.len() as u64 } else { 0 };
                    for belief in shared {
                        let states: Vec<u32> = belief[..belief.len() - 1].iter().map(|x| x.0).collect();
                        products += (self.kept(r - 1, &states, known) * states.len()) as u64;
                    }
                }
            } else {
                let mut laws: Vec<Vec<(u32, f64)>> = Vec::new();
                for law in (0..entries).map(|entry| self.law(s, a, entry, known)) {
                    if !laws.contains(&law) {
                        products += law.len() as u64;
                        laws.push(law);
                    }
                }
            }
        }
        [products + self.looked.borrow().len() as u64, added]
    }
}

/// One question for each kind of entry, on random domains and on two of the study's: what was made is what the questions need, no product more.
#[test]
fn products_counted_a_second_time() {
    let mut cases: Vec<(Rc<dyn Physics>, usize)> = (0..200).map(|seed| (random(seed), 4)).collect();
    for (name, horizon) in [("tiger-joint-v1", 4), ("uav-v1", 3), ("rc-cap4-v2", 7), ("pe-r5-v1", 4), ("pe-r23-v2", 5)] {
        cases.push((variants::physics(name).unwrap(), horizon));
    }
    for (physics, horizon) in cases {
        for (agent, state) in (0..2).flat_map(|k| physics.initial().iter().map(move |x| (k, x.0)).collect::<Vec<_>>()) {
            for question in 0..4 {
                let mut side = Side::new(&physics, agent, GAMMA, horizon);
                let mut asked = Vec::new();
                if question != 1 {
                    side.best(horizon, state, question == 3);
                    asked.push((usize::MAX, question == 3));
                }
                if question != 0 {
                    side.repeated(horizon, state, question == 3);
                    asked.extend((0..side.n).map(|a| (a, question == 3)));
                }
                let made = side.made;
                let mut count = Count { side: &side, frontier: frontier(&physics, agent), looked: Default::default(), one: Default::default(), needed: BTreeSet::new() };
                asked.iter().for_each(|&(a, known)| count.need(horizon, state, a, known));
                assert_eq!([made.products, made.added], count.products(), "{} agent {agent}, question {question}", physics.name());
                assert_eq!(side.table_products(), made.products + made.added + made.compared);
            }
        }
    }
}

/// The work for both kinds of tables, fixed: products, numbers added up, numbers compared. Whoever changes it has to look at it.
#[test]
fn work_is_as_it_was() {
    let mut found = Vec::new();
    for (name, horizon) in [("tiger-joint-v1", 4), ("uav-v1", 3), ("pe-r5-v1", 4), ("random-3", 4), ("random-7", 4)] {
        let physics = name.strip_prefix("random-").map_or_else(|| variants::physics(name).unwrap(), |seed| random(seed.parse().unwrap()));
        for agent in 0..2 {
            let made = [false, true].map(|known| {
                let mut side = Side::new(&physics, agent, GAMMA, horizon);
                for &(s, _) in physics.initial().iter() {
                    side.best(horizon, s, known);
                    side.repeated(horizon, s, known);
                }
                [side.made.products, side.made.added, side.made.compared]
            });
            found.push((name, agent, made));
        }
    }
    let right = [
        ("tiger-joint-v1", 0, [[366, 420, 396], [490, 398, 362]]),
        ("tiger-joint-v1", 1, [[366, 420, 396], [490, 398, 362]]),
        ("uav-v1", 0, [[1850, 2216, 6792], [6006, 2538, 5378]]),
        ("uav-v1", 1, [[1958, 2600, 6322], [5746, 2674, 4934]]),
        ("pe-r5-v1", 0, [[2610, 1818, 5844], [5484, 906, 1785]]),
        ("pe-r5-v1", 1, [[2658, 1914, 5412], [5532, 906, 1725]]),
        ("random-3", 0, [[429, 275, 428], [410, 218, 465]]),
        ("random-3", 1, [[305, 279, 257], [328, 195, 224]]),
        ("random-7", 0, [[936, 593, 1251], [942, 339, 636]]),
        ("random-7", 1, [[1003, 579, 1251], [958, 346, 706]]),
    ];
    assert_eq!(found, right, "the work has changed");
}

/// The same domain with every state an entry of its own.
struct Apart(Rc<dyn Physics>);

impl Physics for Apart {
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
        self
    }
    fn states_known(&self) -> usize {
        self.0.states_known()
    }
    fn forget_laws(&self) {
        self.0.forget_laws()
    }
    fn laws_stored(&self) -> [usize; 3] {
        self.0.laws_stored()
    }
}

/// Every start of the study and every variant: with one entry for the states that lead on in the same way both tables tell of every state, with any number
/// of steps to go, for every action of one agent and of both, the same returns to the last bit as with an entry for each state. Against level 0 alone,
/// where three moves of four can lead to one entry, 0.75 v is rounded once more than three times 0.25 v: there up to two units in the last place for each
/// step, of the 64 that a bound is moved outward. Where there are no such states, nothing is made otherwise either. Nothing is made for a state that has
/// been made for the first of its kind, and what is seen on arrival is what the state itself shows, not the first of its kind.
#[test]
fn one_entry_for_all_that_lead_on_alike() {
    let mut names: Vec<(String, usize)> = PE_RUNNER_STARTS.iter().flat_map(|r| PE_CHASER_STARTS.map(|c| (format!("pe-r{r}-c{c}"), 6))).collect();
    names.extend(PE_RUNNER_STARTS.iter().flat_map(|r| [1, 2].map(|v| (format!("pe-r{r}-v{v}"), 6))));
    for (name, horizon) in [("tiger-joint", 4), ("uav", 4)] {
        names.push((name.into(), horizon));
        names.extend((1..=4).map(|v| (format!("{name}-v{v}"), horizon)));
    }
    let (mut compared, mut rounded, mut furthest, mut fewer) = (0, 0, 0.0, [0; 2]);
    for (name, horizon) in names {
        let physics = variants::physics(&name).unwrap();
        let (apart, layers): (Rc<dyn Physics>, _) = (Rc::new(Apart(physics.clone())), layers(&physics, horizon));
        for agent in 0..2 {
            let (mut one, mut each) = (Side::new(&physics, agent, GAMMA, horizon), Side::new(&apart, agent, GAMMA, horizon));
            let mut few = Side::new(&physics, agent, GAMMA, horizon);
            let mut same = |x: &[f64], y: &[f64], what: &str, r: usize, s: u32, known: bool| {
                assert_eq!(x.len(), y.len());
                for (x, y) in x.iter().zip(y).map(|(&x, &y)| (x, y)) {
                    compared += 1;
                    if x.to_bits() != y.to_bits() {
                        rounded += 1;
                        furthest = max(furthest, (x - y).abs() / (f64::EPSILON * y.abs()));
                        let few = (x - y).abs() <= 2.0 * r as f64 * f64::EPSILON * y.abs();
                        assert!(known && few, "{name}, agent {agent}, {r} steps to go, {what} at {}: {x:?} is not {y:?}", physics.state_text(s).0);
                    }
                }
            };
            // The state with most steps to go first, as a search asks.
            for r in (1..=horizon).rev() {
                for &s in &layers[r] {
                    for known in [false, true] {
                        same(&one.best(r, s, known), &each.best(r, s, known), "the most", r, s, known);
                        same(&one.repeated(r, s, known), &each.repeated(r, s, known), "the least", r, s, known);
                        same(one.rewards(s, known), each.rewards(s, known), "the reward", r, s, false);
                    }
                    let (x, y) = (one.pair(r, s), each.pair(r, s));
                    same(x.up, y.up, "the most by both actions", r, s, false);
                    same(x.lo, y.lo, "the least by both actions", r, s, false);
                    let first = one.first(s);
                    for known in [false, true] {
                        few.best(r, first, known);
                        few.repeated(r, first, known);
                        few.rewards(first, known);
                    }
                    few.pair(r, first);
                }
            }
            let looked = |side: &Side| side.firsts.iter().filter(|&&x| x > 0).count() as u64 * name.starts_with("pe") as u64;
            assert_eq!(one.table_products() - looked(&one), few.table_products() - looked(&few), "{name}: products for a state whose kind was known");
            let made = [one.table_products(), each.table_products()];
            assert!(if name.starts_with("pe") { 2 * made[0] < made[1] } else { made[0] == made[1] }, "{name}: {made:?} products");
            fewer[0] += made[0];
            fewer[1] += made[1];
            let (n, others) = (one.n, one.others);
            for (&s, x) in layers.iter().flatten().flat_map(|s| (0..n * others).map(move |x| (s, x))) {
                let (a, b) = (x / others, x % others);
                one.laws(s, a, b, false);
                let mut right = Vec::new();
                for t in physics.transition(s, one.joint(a, b)).iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)) {
                    let to = one.first(t.to);
                    right.extend(physics.observe(t.to, one.joint(a, b), agent).iter().map(|&(o, l)| (o, to, t.p * l)));
                }
                one.sights(a, false, true);
                assert_eq!(one.paper.rows, right, "{name}: what is seen on arrival");
            }
        }
    }
    println!("{compared} numbers compared, {rounded} rounded otherwise, by at most {furthest} units; products {fewer:?}");
}
