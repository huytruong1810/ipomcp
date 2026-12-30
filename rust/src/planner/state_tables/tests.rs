//! The tables against `Frontier` and against sums written out, at every state that can be met.

use std::collections::BTreeSet;

use rustc_hash::FxHashMap;

use super::super::one_search::aims;
use super::super::{variants, Frontier, LEVEL0};
use super::*;
use crate::domains::{Joint, Native};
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
fn layers(physics: &Rc<dyn Physics>, horizon: usize) -> Vec<BTreeSet<u32>> {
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
                    let kernel = f.kernel(&**physics, s, a, b);
                    let mut groups = Vec::new();
                    for (_, rows) in kernel.groups() {
                        let next: Vec<(f64, Rc<[f64]>)> = rows.iter().map(|&(to, w)| (w, f.qbar(&**physics, GAMMA, r - 1, to, false))).collect();
                        let by_action: Vec<f64> = (0..n).map(|k| fsum(next.iter().map(|(w, q)| w * q[k]))).collect();
                        groups.push(by_action[argmax(by_action.iter().copied()).unwrap()]);
                    }
                    check(pair.up[a * others + b], kernel.reward + GAMMA * fsum(groups), true);
                    let worst: Vec<f64> = kernel.alive.iter().map(|&(to, p)| p * f.alpha_lo(&**physics, GAMMA, r - 1, to, false)[a]).collect();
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
                let (event, kernel) = (side.event(s, a, b), f.kernel(&**physics, s, a, b));
                let mut rows: Vec<(u32, u32, f64)> = event.next.iter().flat_map(|x| x.own.iter().map(|&(o, l)| (o, x.to, x.p * l))).filter(|x| x.2 > 0.0).collect();
                let mut theirs: Vec<(u32, u32, f64)> = kernel.groups().flat_map(|(o, g)| g.iter().map(move |&(to, p)| (o, to, p))).filter(|x| x.2 > 0.0).collect();
                rows.sort_by(|x, y| x.partial_cmp(y).unwrap());
                theirs.sort_by(|x, y| x.partial_cmp(y).unwrap());
                assert_eq!((event.reward, &rows), (kernel.reward, &theirs));
                assert_eq!(event.own, 1 + event.next.iter().map(|x| x.own.len() as u64).sum::<u64>());
                assert_eq!(event.both, 1 + event.next.iter().map(|x| (x.own.len() * x.other.len()) as u64).sum::<u64>());
                let mut law: FxHashMap<u32, f64> = FxHashMap::default();
                kernel.alive.iter().for_each(|&(to, p)| *law.entry(to).or_default() += p);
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
            let (average, kernel) = (side.average(s, a), f.kernel(&**physics, s, a, LEVEL0));
            let mut theirs: Vec<(u32, u32, f64)> = kernel.groups().flat_map(|(o, g)| g.iter().map(move |&(to, p)| (o, to, p))).filter(|x| x.2 > 0.0).collect();
            theirs.sort_unstable_by_key(|x| (x.0, x.1));
            assert!(near(average.reward, kernel.reward) && average.rows.len() == theirs.len());
            assert!(average.rows.iter().zip(&theirs).all(|(x, y)| (x.0, x.1) == (y.0, y.1) && near(x.2, y.2)));
            assert_eq!(average.own, (0..side.others).map(|b| side.event(s, a, b).own).sum::<u64>());
            // The same next state behind the same observation under several actions of the other agent: these probabilities are added up.
            let mut ways: FxHashMap<(u32, u32), usize> = FxHashMap::default();
            for b in 0..side.others {
                let event = side.event(s, a, b);
                let seen = event.next.iter().flat_map(|x| x.own.iter().filter(|o| x.p * o.1 > 0.0).map(|o| (o.0, x.to)));
                seen.for_each(|key| *ways.entry(key).or_default() += 1);
            }
            assert_eq!(average.added, ways.values().map(|&n| all_of(n)).sum::<u64>());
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
    /// Entries needed: (steps to go, state, own action or none for the upper ones, known).
    needed: BTreeSet<(usize, u32, usize, bool)>,
}

impl Count<'_> {
    fn law(&self, s: u32, a: usize, entry: usize, known: bool) -> Vec<(u32, f64)> {
        let mut law: FxHashMap<u32, f64> = FxHashMap::default();
        for b in if known { 0..self.side.others } else { entry..entry + 1 } {
            for t in self.side.physics.transition(s, self.side.joint(a, b)).iter().filter(|t| t.p > 0.0 && !self.side.physics.terminal(t.to)) {
                *law.entry(t.to).or_default() += t.p;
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
            law.iter().filter(|t| t.p > 0.0 && !self.side.physics.terminal(t.to)).for_each(|t| *ways.entry(t.to).or_default() += 1);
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
                        *seen.entry(o).or_default().entry(t.to).or_default() += t.p * l;
                        *ways.entry((o, t.to)).or_default() += 1;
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
        [products, added]
    }
}

/// One question for each kind of entry, on random domains and on two of the study's: what was made is what the questions need, no product more, and
/// what was added up is counted.
#[test]
fn products_counted_a_second_time() {
    let mut cases: Vec<(Rc<dyn Physics>, usize)> = (0..200).map(|seed| (random(seed), 4)).collect();
    for (name, horizon) in [("tiger-joint-v1", 4), ("uav-v1", 3), ("rc-cap4-v2", 7), ("pe-r5-v1", 4)] {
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
                let made = [side.made, side.more.added];
                let mut count = Count { side: &side, frontier: frontier(&physics, agent), needed: BTreeSet::new() };
                asked.iter().for_each(|&(a, known)| count.need(horizon, state, a, known));
                assert_eq!(made, count.products(), "{} agent {agent}, question {question}", physics.name());
            }
        }
    }
}

/// States that lead on in the same way as one, in the games of pursuit with one exit, with any exit and with several aims: the first of a kind leads to
/// the same places with the same rewards and shows the same as every other of its kind, and the tables say the same of every state, to the last bit. Only
/// against level 0, where three moves of four can lead to one place, 0.75 v is rounded once more than three times 0.25 v. The tables take less than half
/// as much, and where no two states lead on in the same way there is nothing to be joined.
#[test]
fn states_that_lead_on_alike_are_one() {
    assert!(["tiger-joint-v1", "uav-v1+own+post02x5", "rc-cap4-v2"].iter().all(|name| aims::alike(&aims::physics(name).unwrap()).is_none()));
    let (mut compared, mut rounded, mut counts) = (0, 0, [0; 2]);
    let games = ["pe-r5-v1", "pe-r2-v2", "pe-r23-c35", "pe-r54-v2-exits", "pe-r5-v1+own+fear2", "pe-r2-v1-exits+fear,cost,exit56x200+rest3,own"];
    for (name, horizon) in games.iter().flat_map(|&name| [(name, 4), (name, 6)]) {
        let physics = aims::physics(name).unwrap();
        let (alike, layers) = (aims::alike(&physics).expect("states that lead on in the same way"), layers(&physics, horizon));
        // The physics begin with the first aim; an aim never changes.
        let aims = physics.as_any().downcast_ref::<aims::Aims>().map_or(1, |x| x.count()) as u32;
        for agent in 0..2 {
            let mut each = Side::new(&physics, agent, GAMMA, horizon);
            let mut one = Side::new(&physics, agent, GAMMA, horizon);
            one.alike = Some(alike.clone());
            let (n, others) = (one.n, one.others);
            let mut same = |x: &[f64], y: &[f64], r: usize, known: bool| {
                assert_eq!(x.len(), y.len());
                for (&x, &y) in x.iter().zip(y) {
                    compared += 1;
                    if x.to_bits() != y.to_bits() {
                        rounded += 1;
                        assert!(known && (x - y).abs() <= 2.0 * r as f64 * f64::EPSILON * y.abs(), "{name}, agent {agent}, {r} steps to go: {x:?} is not {y:?}");
                    }
                }
            };
            for r in (1..=horizon).rev() {
                for s in layers[r].iter().flat_map(|&s| s..s + aims) {
                    let first = one.onto(s);
                    assert!(!physics.terminal(first) && one.onto(first) == first && first % aims == s % aims);
                    for known in [false, true] {
                        same(&one.best(r, first, known), &each.best(r, s, known), r, known);
                        same(&one.repeated(r, first, known), &each.repeated(r, s, known), r, known);
                        same(one.rewards(first, known), each.rewards(s, known), r, false);
                    }
                    let (x, y) = (one.pair(r, first), each.pair(r, s));
                    same(x.up, y.up, r, false);
                    same(x.lo, y.lo, r, false);
                    // What is seen on arrival is what the state itself shows.
                    for a in 0..n {
                        let (x, y) = (one.average(first, a), each.average(s, a));
                        let mut rows: Vec<(u32, u32, f64)> = y.rows.iter().map(|&(o, to, w)| (o, one.onto(to), w)).collect();
                        rows.sort_unstable_by_key(|x| (x.0, x.1));
                        let rows: Vec<_> = rows.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)).map(|x| (x[0].0, x[0].1, x.iter().map(|x| x.2).sum::<f64>())).collect();
                        assert!(x.reward == y.reward && x.rows[..] == rows[..], "{name}: {:?} {rows:?}", x.rows);
                        for b in 0..others {
                            let (x, y) = (one.event(first, a, b), each.event(s, a, b));
                            assert!(x.reward == y.reward && x.next.len() == y.next.len());
                            assert!(x.next.iter().zip(&y.next).all(|(x, y)| x.to == one.onto(y.to) && (x.p, &x.own, &x.other) == (y.p, &y.own, &y.other)));
                        }
                    }
                }
            }
            counts[0] += one.table_counts();
            counts[1] += each.table_counts();
        }
    }
    assert!(2 * counts[0] < counts[1], "{counts:?}");
    println!("{compared} numbers compared, {rounded} rounded otherwise; tables {counts:?}");
}

/// What both kinds of tables took, fixed: products, numbers added up, numbers compared. Whoever changes it has to look at it.
#[test]
fn work_is_as_it_was() {
    let mut found = Vec::new();
    // The last one with states that lead on in the same way as one.
    for (name, horizon) in [("tiger-joint-v1", 4), ("uav-v1", 3), ("pe-r5-v1", 4), ("random-3", 4), ("random-7", 4), ("pe-r5-v1 ", 4)] {
        let physics = name.strip_prefix("random-").map_or_else(|| variants::physics(name.trim()).unwrap(), |seed| random(seed.parse().unwrap()));
        for agent in 0..2 {
            let made = [false, true].map(|known| {
                let mut side = Side::new(&physics, agent, GAMMA, horizon);
                side.alike = aims::alike(&physics).filter(|_| name.ends_with(' '));
                for &(s, _) in physics.initial().iter() {
                    side.best(horizon, s, known);
                    side.repeated(horizon, s, known);
                }
                assert_eq!(side.table_counts(), side.table_products() + side.more.added + side.more.compared);
                [side.made, side.more.added, side.more.compared]
            });
            found.push((name, agent, made));
        }
    }
    let right = [
        ("tiger-joint-v1", 0, [[366, 420, 396], [490, 398, 362]]),
        ("tiger-joint-v1", 1, [[366, 420, 396], [490, 398, 362]]),
        ("uav-v1", 0, [[1850, 2216, 6792], [6006, 2538, 5378]]),
        ("uav-v1", 1, [[1958, 2600, 6322], [5746, 2674, 4934]]),
        ("pe-r5-v1", 0, [[6444, 2298, 11520], [13398, 648, 3033]]),
        ("pe-r5-v1", 1, [[6444, 2298, 11520], [13398, 648, 3027]]),
        ("random-3", 0, [[429, 275, 428], [410, 218, 465]]),
        ("random-3", 1, [[305, 279, 257], [328, 195, 224]]),
        ("random-7", 0, [[936, 593, 1251], [942, 339, 636]]),
        ("random-7", 1, [[1003, 579, 1251], [958, 346, 706]]),
        ("pe-r5-v1 ", 0, [[2607, 1818, 5844], [5481, 906, 1785]]),
        ("pe-r5-v1 ", 1, [[2655, 1914, 5412], [5529, 906, 1725]]),
    ];
    assert_eq!(found, right, "the work has changed");
}

/// Beliefs that are the same up to rounding need not go in pairs: two of one list can be like the same one of the other list, and then something else is left there.
#[test]
fn beliefs_go_in_pairs() {
    let (one, near, other) = ([(0u32, 0.25), (1, 0.75)], [(0, 0.25), (1, 0.75 * (1.0 + 2.0 * f64::EPSILON))], [(0, 0.5), (1, 0.5)]);
    let asked = |x: [[(u32, f64); 2]; 2], y: [[(u32, f64); 2]; 2]| {
        let (x, y, mut pairs) = (x.concat(), y.concat(), Pairs::default());
        let of = |shared| Beliefs { alone: &[], shared, ends: &[2, 4] };
        (of(&x).same(of(&y), &mut More::default()), of(&x).one_for_each(of(&y), &mut pairs), pairs.asked, pairs.refused)
    };
    assert_eq!(asked([one, near], [one, other]), (true, false, 1, 1));
    assert_eq!(asked([one, other], [other, near]), (true, true, 1, 0));
    assert_eq!(asked([one, near], [near, one]), (true, true, 1, 0));
}
