//! Minds of level 1 against the exact solver: variants of the domains and small random domains, never a problem of the study (of its domains only the
//! laws of motion are looked at).
//! The long run: `cargo test --release many_minds -- --ignored`, in parts with `PART=1/4`.

use std::collections::BTreeMap;

use rustc_hash::FxHashSet;

use super::super::state_tables::{tests::random, Side};
use super::super::{made, variants};
use super::*;
use crate::belief::{self, Groups, Model};
use crate::domains::{PE_CHASER_STARTS, PE_RUNNER_STARTS};
use crate::exact::{max_first, Exact, REFERENCE_BRANCHES};
use crate::num::argmax;
use crate::rng::PyRandom;
use crate::run::{greedy_policy, GAMMA};

const VARIANTS: [(&str, usize); 16] = [
    ("tiger-joint-v1", 4),
    ("tiger-joint-v2", 4),
    ("tiger-joint-v3", 4),
    ("tiger-joint-v4", 4),
    ("uav-v1", 3),
    ("uav-v2", 3),
    ("uav-v3", 3),
    ("uav-v4", 3),
    ("pe-r2-v1", 4),
    ("pe-r23-v2", 4),
    ("pe-r56-v2", 4),
    ("pe-r59-v1", 4),
    ("wumpus3-v1", 3),
    ("wumpus3-v2", 3),
    ("rc-cap4-v1", 3),
    ("rc-cap7-v3", 3),
];

/// The model of level 1 with this belief.
fn model(physics: &Rc<dyn Physics>, agent: usize, belief: &[(u32, f64)]) -> Rc<Model> {
    let partner = belief::model(&belief::frame(1 - agent, 0, physics), None);
    let mut groups = Groups::new();
    belief.iter().for_each(|&(state, w)| groups.add(state, &partner, w));
    belief::model(&belief::frame(agent, 1, physics), Some(belief::from_groups(groups).unwrap()))
}

fn states(m: &Model) -> Vec<(u32, f64)> {
    m.belief.as_ref().unwrap().mass.iter().map(|x| (x.0, x.2)).collect()
}

/// The mind after `steps` moves from the start of the game, moves and observations drawn at random. The game is not over.
fn reached(exact: &mut Exact, agent: usize, steps: usize, rng: &mut PyRandom) -> Rc<Model> {
    let physics = exact.physics.clone();
    let mut m = model(&physics, agent, &physics.initial());
    for _ in 0..steps {
        let branches = exact.branches(&m, rng.choice(physics.n_actions(agent))).unwrap();
        if !branches.successors.is_empty() {
            m = branches.successors[rng.choice(branches.successors.len())].2.clone();
        }
    }
    m
}

/// A belief that no game leads to: any weights on some of the states that others have named.
fn invented(physics: &Rc<dyn Physics>, agent: usize, among: &[u32], rng: &mut PyRandom) -> Rc<Model> {
    let many = 1 + rng.choice(among.len().min(6));
    let mut chosen: Vec<u32> = (0..many).map(|_| among[rng.choice(among.len())]).collect();
    chosen.sort_unstable();
    chosen.dedup();
    let weights: Vec<(u32, f64)> = chosen.into_iter().map(|state| (state, 0.05 + rng.random())).collect();
    model(physics, agent, &weights)
}

/// Beliefs between two minds that move differently: where the first of them changes its move, so that two moves are best, and beside it, where they
/// differ by about the tolerance, by less than `CLOSE` and by more. None if all minds move alike.
fn edges(exact: &mut Exact, agent: usize, horizon: usize, minds: &[Rc<Model>], rng: &mut PyRandom) -> Vec<Rc<Model>> {
    let physics = exact.physics.clone();
    let mut first = |m: &Rc<Model>| argmax(exact.q_values(m, horizon).unwrap().iter().copied()).unwrap();
    let moves: Vec<usize> = minds.iter().map(&mut first).collect();
    let Some(other) = moves.iter().position(|&a| a != moves[0]) else { return vec![] };
    let between = |w: f64| {
        let part = |m: &Rc<Model>, w: f64| states(m).into_iter().map(move |x| (x.0, w * x.1)).filter(|x| x.1 > 0.0).collect::<Vec<_>>();
        model(&physics, agent, &[part(&minds[0], 1.0 - w), part(&minds[other], w)].concat())
    };
    let (mut here, mut there) = (0.0, 1.0);
    for _ in 0..52 {
        let w = 0.5 * (here + there);
        if first(&between(w)) == moves[0] { here = w } else { there = w }
    }
    let mut all = vec![between(here), between(there)];
    all.extend((6..=12).map(|k| between(max(0.0, here - (0.3 + rng.random()) * 10f64.powi(-k)))));
    all
}

fn near_to(x: f64, y: f64) -> bool {
    (x - y).abs() <= 2e-11 * max(1.0, max(x.abs(), y.abs()))
}

fn set_of(q: &[f64]) -> u32 {
    greedy_policy(&q.iter().copied().enumerate().collect::<Vec<_>>(), TIE_TOLERANCE).iter().fold(0, |set, x| set | 1 << x.0)
}

/// The return of the plan that `best` and `after` tell, worked out from the exact filter alone.
fn plan(one: &mut LevelOne, exact: &mut Exact, m: &Rc<Model>, mind: u32, first: Option<usize>, r: usize) -> f64 {
    if r == 0 {
        return 0.0;
    }
    let a = first.unwrap_or_else(|| one.best(mind, r).unwrap());
    let branches = exact.branches(m, a).unwrap();
    let after = one.after(mind, a).unwrap();
    assert_eq!(after.len(), branches.successors.len(), "other observations than those of the filter");
    let mut x = branches.reward;
    for (o, p, next) in &branches.successors {
        let place = one.observations[o];
        let mind = after.iter().find(|x| x.0 == place).unwrap().1;
        x += GAMMA * p * plan(one, exact, next, mind, None, r - 1);
    }
    x
}

/// Every claim about some minds of one agent, with up to `most` of the last steps from vectors; how many had a tie.
fn check(exact: &mut Exact, agent: usize, horizon: usize, most: usize, minds: &[Rc<Model>], what: &str) -> usize {
    let (physics, n) = (exact.physics.clone(), exact.physics.n_actions(agent));
    let right: Vec<Rc<[f64]>> = minds.iter().map(|m| exact.q_values(m, horizon).unwrap()).collect();
    let mut side = Side::new(&physics, agent, GAMMA, horizon);
    for last in 0..=horizon.min(most) {
        let what = format!("{what}, agent {agent}, {horizon} steps, {last} from vectors");
        let mut one = LevelOne::new(&physics, agent, GAMMA, horizon, last);
        let mut before: Vec<Solved> = Vec::new();
        for round in 0..2 {
            let start = one.counts;
            let numbers: Vec<u32> = minds.iter().map(|m| one.mind(&states(m))).collect();
            for (k, ((m, q), &mind)) in minds.iter().zip(&right).zip(&numbers).enumerate() {
                let best = max_first(q);
                for (a, (lo, up)) in one.look(mind).unwrap()[..n].iter().enumerate() {
                    let slack = 1e-11 * max(1.0, q[a].abs());
                    assert!(lo - slack <= q[a] && q[a] <= up + slack, "{what}: the value {} of move {a} lies outside [{lo}, {up}]", q[a]);
                    let mut tables = (0.0, 0.0);
                    for (state, w) in states(m) {
                        let (known_lo, known_up) = side.known(horizon, state);
                        tables = (tables.0 + w * known_lo[a], tables.1 + w * known_up[a]);
                    }
                    // A belief that was worked on before has better upper values.
                    let fresh = before.is_empty() && k == 0;
                    assert!(near_to(*lo, tables.0) && (near_to(*up, tables.1) || !fresh && *up < tables.1), "{what}: [{lo}, {up}] is not {tables:?}");
                }
                let x = one.solve(mind).unwrap();
                assert_eq!((x.possible, x.certain), (set_of(q), set_of(q)), "{what}: another set of best moves, {:?} and {q:?}", x.values);
                for a in 0..n {
                    if x.exact >> a & 1 == 1 {
                        assert!(near_to(x.values[a], q[a]), "{what}: the value of move {a} is {}, not {}", x.values[a], q[a]);
                    } else {
                        assert!(q[a] <= x.values[a] + 1e-11 * max(1.0, q[a].abs()) && x.values[a] < best - 0.5 * TIE_TOLERANCE * max(1.0, best.abs()), "{what}: move {a}");
                    }
                }
                assert!(x.exact & x.possible == x.possible);
                // Moves that differ by more than rounding and less than `CLOSE` are told; at the two ends of this stretch rounding decides.
                let apart = |a: usize| best - q[a];
                assert!(x.close || (0..n).all(|a| apart(a) <= 1.1 * one.rounding || apart(a) >= 0.999 * CLOSE), "{what}: close moves are not told: {q:?}");
                assert!(!x.close || (0..n).any(|a| apart(a) >= 0.9 * one.rounding && (apart(a) <= 1.001 * CLOSE || x.exact >> a & 1 == 0)), "{what}: no close moves: {q:?}");
                if round == 0 {
                    before.push(x);
                } else {
                    assert_eq!(before[k], x, "{what}: another answer when it is asked again");
                }
            }
            if round == 0 {
                // What follows from the physics is made once.
                one.forget();
            } else {
                assert_eq!(one.counts.making(), start.making(), "{what}: something was made twice");
                assert_eq!(one.counts.reading(), 2 * start.reading(), "{what}: other reading for the same questions");
            }
        }
        for (m, q) in minds.iter().zip(&right) {
            let mind = one.mind(&states(m));
            let values = one.values(mind).unwrap();
            (0..n).for_each(|a| assert!(near_to(values[a], q[a]), "{what}: the value of move {a} is {}, not {}", values[a], q[a]));
        }
    }
    // The plan of a mind, begun with any move, returns what is said of it.
    let mut one = LevelOne::new(&physics, agent, GAMMA, horizon, horizon.min(1));
    for (m, q) in minds.iter().zip(&right).take(2) {
        let mind = one.mind(&states(m));
        for a in 0..n {
            let x = plan(&mut one, exact, m, mind, Some(a), horizon);
            assert!(near_to(x, q[a]), "{what}: the plan that begins with {a} returns {x}, not {}", q[a]);
        }
    }
    right.iter().filter(|q| !set_of(q).is_power_of_two()).count()
}

/// Minds of both agents: some that a game leads to and some that none does.
fn some(exact: &mut Exact, agent: usize, steps: usize, each: usize, rng: &mut PyRandom, known: Option<&made::Known>) -> Vec<Rc<Model>> {
    let physics = exact.physics.clone();
    let mut minds: Vec<Rc<Model>> = (0..each).map(|k| reached(exact, agent, k % (steps + 1), rng)).collect();
    let mut among: Vec<u32> = minds.iter().flat_map(|m| states(m)).map(|x| x.0).collect();
    among.sort_unstable();
    among.dedup();
    minds.extend((0..each).map(|_| invented(&physics, agent, &among, rng)));
    if let Some(known) = known {
        minds.iter().for_each(|m| known.refuse(&belief::digest_of(m.belief.as_ref().unwrap())).unwrap());
    }
    minds
}

fn known() -> Option<made::Known> {
    std::env::var("KNOWN_BELIEFS").ok().map(|path| made::Known::load(std::path::Path::new(&path)).unwrap())
}

#[test]
fn minds_of_the_variants_are_those_of_the_exact_solver() {
    let (known, mut ties) = (known(), 0);
    for (name, longest) in VARIANTS {
        let physics = variants::physics(name).unwrap();
        let mut rng = PyRandom::from_text(&format!("level one/{name}"));
        for agent in 0..2 {
            for horizon in 1..=longest {
                let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
                let mut minds = some(&mut exact, agent, 3, 4, &mut rng, known.as_ref());
                if horizon <= 2 {
                    minds.extend(edges(&mut exact, agent, horizon, &minds, &mut rng));
                }
                ties += check(&mut exact, agent, horizon, if name.starts_with("tiger") { 4 } else { 2 }, &minds, name);
            }
        }
        belief::reset();
    }
    assert!(ties > 60, "only {ties} minds with a tie");
}

#[test]
fn minds_of_random_domains_are_those_of_the_exact_solver() {
    let mut ties = 0;
    for seed in 0..400 {
        let physics = random(seed);
        let mut rng = PyRandom::from_text(&format!("level one/{seed}"));
        for agent in 0..2 {
            let horizon = 1 + (seed as usize + agent) % 5;
            let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
            let mut minds = some(&mut exact, agent, 3, 3, &mut rng, None);
            if seed % 3 == 0 {
                minds.extend(edges(&mut exact, agent, horizon, &minds, &mut rng));
            }
            ties += check(&mut exact, agent, horizon, 3, &minds, &format!("domain {seed}"));
        }
        belief::reset();
    }
    assert!(ties > 200, "only {ties} minds with a tie");
}

/// A few hundred minds of every variant with the horizon of the study.
#[test]
#[ignore]
fn many_minds() {
    let part = std::env::var("PART").unwrap_or("1/1".into());
    let (part, parts) = part.split_once('/').map(|x| (x.0.parse::<usize>().unwrap() - 1, x.1.parse::<usize>().unwrap())).unwrap();
    let (known, mut checked) = (known(), 0);
    for (k, (name, _)) in VARIANTS.iter().enumerate().take(12).filter(|x| x.0 % parts == part) {
        let (physics, horizon) = (variants::physics(name).unwrap(), if k < 8 { 3 } else { 6 });
        for agent in 0..2 {
            let mut rng = PyRandom::from_text(&format!("many minds/{name}/{agent}"));
            for _ in 0..if k < 8 { 20 } else { 5 } {
                let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
                let mut minds = some(&mut exact, agent, 5, 5, &mut rng, known.as_ref());
                if k < 8 {
                    minds.extend(edges(&mut exact, agent, horizon, &minds, &mut rng));
                }
                check(&mut exact, agent, horizon, if k < 4 { 3 } else { 2 }, &minds, name);
                checked += minds.len();
                belief::reset();
            }
        }
    }
    println!("minds checked: {checked}");
}

/// Of many vectors the kept ones are as high as all together at every belief: whole numbers, any numbers, and numbers that differ by less than a millionth.
/// On one place one is kept, on two none that is not needed.
#[test]
fn vectors_that_are_left_out_are_not_missed() {
    let physics = variants::physics("tiger-joint-v1").unwrap();
    let mut rng = PyRandom::from_text("vectors");
    for round in 0..3000 {
        let (m, many, kind) = (1 + round % 5, 1 + rng.choice(12), rng.choice(3));
        let numbers: Vec<f64> = (0..m * many).map(|_| match kind { 0 => rng.choice(4) as f64, 1 => 4.0 * rng.random(), _ => rng.choice(2) as f64 + 1e-7 * rng.random() }).collect();
        let mut one = LevelOne::new(&physics, 1, GAMMA, 3, 0);
        let kept = one.useful(numbers.clone(), m);
        let all = Vectors { width: m, numbers };
        assert!(kept.each().all(|x| all.each().any(|y| x == y)));
        for k in 0..60 {
            // The corners, points between two of them, any others.
            let mut w: Vec<f64> = if k < m { (0..m).map(|i| (i == k) as u8 as f64).collect() } else { (0..m).map(|_| if rng.choice(2) == 0 { rng.random() } else { 0.0 }).collect() };
            w[rng.choice(m)] += 1e-3;
            assert!((best(&kept, &w) - best(&all, &w)).abs() <= 1e-13, "{all:?} without the vectors that are not in {kept:?}", all = all.numbers, kept = kept.numbers);
        }
        if m == 1 {
            assert_eq!(kept.len(), 1);
        } else if m == 2 && kind == 1 {
            for k in 0..kept.len() {
                let rest = Vectors { width: 2, numbers: kept.each().enumerate().filter(|x| x.0 != k).flat_map(|x| x.1.to_vec()).collect() };
                let missed = |w: f64| rest.len() == 0 || times(kept.each().nth(k).unwrap(), &[1.0 - w, w]) > best(&rest, &[1.0 - w, w]);
                assert!((0..=4000).any(|i| missed(i as f64 / 4000.0)) || many > 8, "a vector that nobody misses: {:?}", kept.numbers);
            }
        }
    }
    // Three vectors on three places: nine numbers added up, 3 times 2 comparisons to sort the sums, one that shows (2, 0, 0) to be needed, three for (0, 0, 0).
    let mut one = LevelOne::new(&physics, 1, GAMMA, 3, 0);
    assert_eq!(one.useful(vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3).numbers, [1.0, 1.0, 1.0, 2.0, 0.0, 0.0]);
    assert_eq!((one.counts.compared, one.counts.kept), (9 + 6 + 1 + 3, 2));
}

/// Plans behind a move are put together one group of observations after the other. Every number of them is a sum of two, and both count.
#[test]
fn sums_of_crossed_plans_are_counted() {
    let physics = variants::physics("tiger-joint-v1").unwrap();
    let [mut one, mut by_hand] = [0, 1].map(|_| LevelOne::new(&physics, 1, GAMMA, 3, 2));
    let list = one.list(vec![0, 1, 2]);
    // On three places two plans behind one group and three behind another one, each of them the best one somewhere.
    let (two, three) = (vec![4.0, 0.0, 0.0, 0.0, 4.0, 0.0], vec![0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 0.0, 2.0, 1.0]);
    let open = [&two, &three].map(|x| Vectors { width: 3, numbers: x.clone() }).into();
    one.returns.insert((list, 0, 2), Rc::new(Returns { fixed: vec![0.5, 0.0, 0.0], open }));
    let plans = one.plans_with(list, 0, 2).unwrap();
    let first = by_hand.useful(vec![4.5, 0.0, 0.0, 0.5, 4.0, 0.0], 3);
    let crossed: Vec<f64> = first.each().flat_map(|x| three.chunks_exact(3).flat_map(move |y| x.iter().zip(y).map(|(x, y)| x + y))).collect();
    assert_eq!((first.len(), crossed.len()), (2, 18));
    assert_eq!(plans.numbers, by_hand.useful(crossed, 3).numbers);
    // Two vectors of three numbers, then six.
    assert_eq!(one.counts.compared, by_hand.counts.compared + 2 * (2 * 3 + 6 * 3));
    assert_eq!(one.counts.kept, by_hand.counts.kept);
}

/// The work that the stores show: every number in them was worked out once. Six sums: the averaged law; the probabilities added up for it; both tables
/// and the vectors; the beliefs; what was read with a belief to solve minds; the probabilities of the beliefs formed behind others.
fn recount(one: &LevelOne) -> [u64; 6] {
    let (physics, n, others) = (one.physics.clone(), one.n, one.others);
    let (mut law, mut joined, mut tables, mut products, mut lookups, mut masses) = (0, 0, 0, 0, 0, 0);
    let joint = |one: &LevelOne, a: usize, b: usize| one.joint(a, b);
    // Of numbers added up to one all count, of one alone none.
    let several = |n: usize| if n > 1 { n } else { 0 };
    for (k, place) in one.places.iter().enumerate() {
        law += if place.rewards.is_some() { n * others } else { 0 };
        for a in (0..n).filter(|&a| place.news[a].is_some()) {
            // By observation and next place in how many ways it comes about.
            let mut ways: BTreeMap<u32, BTreeMap<u32, usize>> = BTreeMap::new();
            for b in 0..others {
                let next = physics.transition(place.state, joint(one, a, b));
                for t in next.iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)) {
                    for x in physics.observe(t.to, joint(one, a, b), one.agent).iter().filter(|x| x.1 > 0.0) {
                        law += 1;
                        *ways.entry(one.observations[&x.0]).or_default().entry(one.place_of[t.to as usize]).or_default() += 1;
                    }
                }
            }
            joined += ways.values().map(|x| several(x.len()) + x.values().map(|&n| several(n)).sum::<usize>()).sum::<usize>();
            // Each observation is held against one after the other of those that differ until now, whose probabilities are added up for it.
            let (news, mut sizes) = (place.news[a].as_ref().unwrap(), Vec::new());
            for o in ways.keys() {
                let kind = news.iter().position(|x| x.seen.iter().any(|x| x.0 == *o)).unwrap();
                joined += sizes.iter().take(kind + 1).map(|&n| several(n)).sum::<usize>();
                if kind == sizes.len() { sizes.push(1) } else { sizes[kind] += 1 }
            }
            joined += news.iter().map(|x| several(x.seen.len()) * x.next.len()).sum::<usize>();
            if place.flows[a].is_some() {
                let mut to: BTreeMap<u32, usize> = BTreeMap::new();
                news.iter().flat_map(|x| x.next.iter()).for_each(|x| *to.entry(x.0).or_default() += 1);
                joined += to.values().map(|&n| several(n)).sum::<usize>();
            }
        }
        for r in 2..=one.horizon {
            if let Some(entry) = one.uppers[r].get(k).and_then(|x| x.as_ref()) {
                for (a, behind) in entry.behind.iter().enumerate().take(n) {
                    let news = place.news[a].as_ref().unwrap();
                    assert_eq!(news.len(), behind.len());
                    tables += several(1 + news.len());
                    tables += news.iter().zip(behind.iter()).map(|(x, y)| x.next.len() * y.by_move.iter().filter(|v| !v.is_nan()).count()).sum::<usize>();
                    tables += behind.iter().map(|x| x.read.count_ones() as usize).sum::<usize>();
                }
            }
            if let Some((_, set)) = one.lowers[r].get(k as u32) {
                tables += (0..n).filter(|a| set >> a & 1 == 1).map(|a| several(1 + place.flows[a].as_ref().unwrap().len())).sum::<usize>();
            }
        }
    }
    // What the other moves lack at a place, once a belief has read it.
    let lack = |r: usize, place: u32| n - one.uppers[r][place as usize].as_ref().unwrap().set.count_ones() as usize;
    for (r, uppers) in one.uppers.iter().enumerate() {
        tables += (0..).zip(uppers).filter(|x| x.1.as_ref().is_some_and(|x| x.read)).map(|x| lack(r, x.0)).sum::<usize>();
    }
    for &(list, a, r) in one.aheads.keys() {
        let (places, groups, told) = (&one.lists[list as usize].places, one.lists[list as usize].groups[a as usize].as_ref().unwrap(), &one.told[&(list, a, r)]);
        for (group, _) in groups.iter().zip(told.iter()).filter(|x| *x.1 == (0, false)) {
            let parts = places.iter().zip(&group.news).filter(|x| x.1.0 != NONE && x.1.1 != 1.0);
            tables += parts.map(|(&place, news)| n - one.uppers[r as usize][place as usize].as_ref().unwrap().behind[a as usize][news.0 as usize].set.count_ones() as usize).sum::<usize>();
        }
    }
    for list in &one.lists {
        for (a, group) in list.groups.iter().enumerate().flat_map(|(a, x)| x.iter().flat_map(move |x| x.iter().map(move |x| (a, x)))) {
            for (i, &(news, _)) in group.news.iter().enumerate().filter(|x| x.1.0 != NONE && x.1.1 != 1.0) {
                law += group.terms.iter().filter(|x| x.0 == i as u32).count();
                // Its part of the news there: two sums and a division.
                let news = &one.places[list.places[i] as usize].news[a].as_ref().unwrap()[news as usize];
                joined += several(group.seen.len()) + several(news.seen.len()) + 1;
            }
        }
    }
    for &(list, a, k) in one.returns.keys().filter(|x| x.2 > 1) {
        let (groups, told) = (one.lists[list as usize].groups[a as usize].as_ref().unwrap(), &one.told[&(list, a, k)]);
        for (group, &told) in groups.iter().zip(told.iter()) {
            let parts = group.news.iter().filter(|x| x.0 != NONE && x.1 != 1.0).count();
            tables += match k as usize {
                _ if told.1 => parts,
                2 => n * parts,
                k => one.plans[&(group.next, k as u8 - 1)].len() * group.terms.len(),
            };
        }
    }
    for b in &one.beliefs {
        for (a, &from) in b.opened.iter().enumerate().filter(|x| *x.1 != NONE) {
            let groups = one.lists[b.list as usize].groups[a].as_ref().unwrap();
            for (group, _) in groups.iter().zip(&one.branches[from as usize..]).filter(|x| x.1.1 != NONE) {
                products += group.terms.len();
                masses += one.lists[group.next as usize].places.len();
            }
        }
    }
    for node in &one.nodes {
        let (Belief { list, from, .. }, r) = (one.beliefs[node.belief as usize], node.r as usize);
        let places = &one.lists[list as usize].places;
        if r > 1 && r <= one.last {
            lookups += (0..n).map(|a| one.plans_with[&(list, a as u8, r as u8)].numbers.len()).sum::<usize>();
            continue;
        }
        lookups += places.iter().map(|&place| 1 + lack(r, place)).sum::<usize>();
        // Of every way as many terms as leave it above the best one before.
        let read = |ways: &Ways| {
            let (mut least, mut terms) = (f64::NEG_INFINITY, 0);
            for way in ways {
                let sums: Vec<f64> = way.iter().scan(0.0, |x, y| { *x += one.weights[(from + y.0) as usize] * y.1; Some(*x) }).collect();
                terms += sums.iter().position(|&x| x <= least).map_or(sums.len(), |k| k + 1);
                least = max(least, sums.last().copied().unwrap_or(0.0));
            }
            terms
        };
        for a in (0..n).filter(|&a| node.ahead[a] != NONE) {
            let key = (list, a as u8, r as u8);
            lookups += one.aheads[&key].ways.iter().map(|x| read(&x.1)).sum::<usize>();
            if r > 2 && r <= one.last + 1 && node.exact >> a & 1 == 1 {
                lookups += places.len() + one.shorts[&key].open.iter().map(read).sum::<usize>();
            }
        }
    }
    [law, joined, tables, products, lookups, masses].map(|x| x as u64)
}

/// The numbers read, told from what is in the stores afterwards; none if beliefs behind a move were opened or if a move was followed twice.
fn read_again(one: &LevelOne) -> Option<u64> {
    let (n, mut found, mut exact) = (one.n, 0, 0);
    let several = |n: usize| if n > 1 { n } else { 0 };
    for node in &one.nodes {
        let (list, r) = (one.beliefs[node.belief as usize].list, node.r as usize);
        found += n;
        if r > 1 && r <= one.last {
            found += (0..n).map(|a| one.plans_with[&(list, a as u8, r as u8)].len()).sum::<usize>();
            continue;
        }
        let lacks = |a: usize| one.lists[list as usize].places.iter().any(|&place| one.uppers[r][place as usize].as_ref().unwrap().set >> a & 1 == 0);
        found += (0..n).filter(|&a| lacks(a)).count();
        exact += if r > 1 { node.exact.count_ones() as u64 } else { 0 };
        for a in (0..n).filter(|&a| node.ahead[a] != NONE) {
            let (key, parts) = ((list, a as u8, r as u8), &one.looks[node.ahead[a] as usize].1);
            if parts.iter().any(|x| x.node != NONE) {
                return None;
            }
            found += several(1 + parts.iter().filter(|x| x.less != 0.0).count());
            found += one.aheads[&key].ways.iter().map(|x| x.1.len()).sum::<usize>();
            if r > 2 && node.exact >> a & 1 == 1 {
                found += one.shorts[&key].open.iter().map(|x| 1 + x.len()).sum::<usize>();
            }
        }
    }
    (exact == one.counts.followed).then_some(found as u64 + n as u64 * exact)
}

/// Another domain in which every second move is the one before it but for some ten-thousandths of its reward.
struct Pairs(Rc<dyn Physics>);

impl Physics for Pairs {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn n_actions(&self, agent: usize) -> usize {
        self.0.n_actions(agent)
    }
    fn action_name(&self, agent: usize, action: usize) -> &'static str {
        self.0.action_name(agent, action)
    }
    fn initial(&self) -> crate::physics::Law {
        self.0.initial()
    }
    fn transition(&self, state: u32, joint: [usize; 2]) -> Rc<[Trans]> {
        let more = |agent: usize| 1e-4 * ((state as usize + joint[agent] * (2 + joint[1 - agent])) % 5) as f64;
        self.0.transition(state, joint.map(|a| a / 2 * 2)).iter().cloned().map(|mut t| {
            t.r = [t.r[0] + more(0), t.r[1] + more(1)];
            t
        }).collect()
    }
    fn observe(&self, following: u32, joint: [usize; 2], agent: usize) -> crate::physics::Law {
        self.0.observe(following, joint.map(|a| a / 2 * 2), agent)
    }
    fn terminal(&self, state: u32) -> bool {
        self.0.terminal(state)
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        let (lo, hi) = self.0.reward_bounds(agent);
        (lo, hi + 4e-4)
    }
    fn all_observations(&self, agent: usize) -> Rc<[u32]> {
        self.0.all_observations(agent)
    }
    fn obs_value(&self, obs: u32) -> crate::pyval::V {
        self.0.obs_value(obs)
    }
    fn obs_id(&self, value: &crate::pyval::V) -> u32 {
        self.0.obs_id(value)
    }
    fn state_text(&self, state: u32) -> Rc<(String, String)> {
        self.0.state_text(state)
    }
    fn state_value(&self, state: u32) -> crate::pyval::V {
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

/// Every start of the study and every variant: two states are one place just when all moves of both lead from them to the same states, with the same
/// probabilities and rewards for both agents.
#[test]
fn states_of_one_place_lead_on_in_the_same_way() {
    let mut names: Vec<String> = VARIANTS.iter().map(|x| x.0.to_string()).filter(|x| !x.starts_with("wumpus")).collect();
    names.extend(["tiger-joint", "uav"].map(String::from));
    names.extend(PE_RUNNER_STARTS.iter().flat_map(|r| PE_CHASER_STARTS.map(|c| format!("pe-r{r}-c{c}"))));
    let mut fewer = 0;
    for name in names {
        let physics = variants::physics(&name).or_else(|_| crate::physics::make_physics(&name)).unwrap();
        let mut one = LevelOne::new(&physics, 1, GAMMA, 3, 1);
        // All states that can be reached within the horizon of the study and those that end the game, which nobody asks for.
        let mut all: Vec<u32> = physics.initial().iter().map(|x| x.0).collect();
        let (mut known, mut from) = (all.iter().copied().collect::<FxHashSet<u32>>(), 0);
        for _ in 0..7 {
            let to = all.len();
            for k in from..to {
                for joint in (0..physics.n_actions(0)).flat_map(|a| (0..physics.n_actions(1)).map(move |b| [a, b])) {
                    all.extend(physics.transition(all[k], joint).iter().map(|t| t.to).filter(|&s| known.insert(s)));
                }
            }
            from = to;
        }
        let (mut by_place, mut by_ways) = (FxHashMap::default(), FxHashMap::default());
        for &s in &all {
            let joints = (0..physics.n_actions(0)).flat_map(|a| (0..physics.n_actions(1)).map(move |b| [a, b]));
            let ways: Vec<Vec<(u32, u64, [u64; 2])>> = joints.map(|joint| physics.transition(s, joint).iter().map(|t| (t.to, t.p.to_bits(), t.r.map(f64::to_bits))).collect()).collect();
            let place = one.place(s);
            assert_eq!(*by_place.entry(place).or_insert_with(|| ways.clone()), ways, "{name}: state {}", physics.state_text(s).0);
            assert_eq!(*by_ways.entry(ways).or_insert(place), place, "{name}: state {}", physics.state_text(s).0);
        }
        let looked = if name.starts_with("pe") { all.len() } else { 0 };
        assert_eq!((one.places.len(), one.counts.same), (by_place.len(), looked as u64), "{name}: every state is looked at once, or none");
        assert!((looked > 0) == (by_place.len() < all.len()), "{name}: {} places of {} states", by_place.len(), all.len());
        fewer += all.len() - by_place.len();
    }
    assert!(fewer > 50_000, "{fewer}");
}

/// Moves that return nearly the same are not taken for equally good ones.
#[test]
fn moves_that_are_nearly_as_good_are_told_apart() {
    for seed in 600..700 {
        let physics: Rc<dyn Physics> = Rc::new(Pairs(random(seed)));
        let mut rng = PyRandom::from_text(&format!("pairs/{seed}"));
        for agent in 0..2 {
            let horizon = 2 + seed as usize % 3;
            let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
            let minds = some(&mut exact, agent, 2, 4, &mut rng, None);
            check(&mut exact, agent, horizon, 3, &minds, &format!("pairs of domain {seed}"));
        }
        belief::reset();
    }
}

/// One observation leads to the mind that `after` names for it, and only the belief behind it is formed.
#[test]
fn a_single_observation() {
    let (mut fewer, mut none) = (0, 0);
    for (name, horizon) in [("tiger-joint-v2", 3), ("uav-v2", 3), ("pe-r23-v2", 4), ("rc-cap4-v1", 3)] {
        let physics = variants::physics(name).unwrap();
        let mut rng = PyRandom::from_text(&format!("single/{name}"));
        for agent in 0..2 {
            let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
            let (mut all, mut single) = (LevelOne::new(&physics, agent, GAMMA, horizon, 1), LevelOne::new(&physics, agent, GAMMA, horizon, 1));
            for m in some(&mut exact, agent, 3, 4, &mut rng, None) {
                for a in 0..physics.n_actions(agent) {
                    all.forget();
                    let mind = all.mind(&states(&m));
                    let after = all.after(mind, a).unwrap();
                    for o in 0..single.observations.len() as u32 {
                        single.forget();
                        let mind = single.mind(&states(&m));
                        let before = single.counts;
                        let next = single.next(mind, a, o).unwrap();
                        let (right, products) = (after.iter().find(|x| x.0 == o).map(|x| x.1), single.counts.products - before.products);
                        let (x, y) = (next.map_or(vec![], |x| single.belief(x)), right.map_or(vec![], |x| all.belief(x)));
                        assert!(next.is_some() == right.is_some() && x.len() == y.len() && x.iter().zip(&y).all(|(x, y)| x.0 == y.0 && (x.1 - y.1).abs() <= 2.0 * SAME), "{name}, agent {agent}, move {a}, observation {o}");
                        let groups = single.lists[single.beliefs[mind as usize].list as usize].groups[a].clone().unwrap();
                        let terms = |group: &Group| group.terms.len() as u64;
                        assert_eq!(products, groups.iter().find(|x| x.seen.contains(&o)).map_or(0, terms));
                        fewer += (next.is_some() && products < groups.iter().map(terms).sum()) as usize;
                        none += next.is_none() as usize;
                        assert_eq!((single.next(mind, a, o).unwrap(), single.counts.products), (next, before.products + products), "a belief is formed once");
                    }
                }
            }
        }
        belief::reset();
    }
    assert!(fewer > 100 && none > 100, "{fewer} beliefs for fewer products than all, {none} observations that cannot be made");
}

/// The work for some minds, fixed: whoever changes it has to look at it. The rows: making, products of beliefs, look-ups, numbers read, probabilities scaled
/// and compared, beliefs, moves followed.
#[test]
fn work_is_as_it_was() {
    let mut found = Vec::new();
    for (name, horizon) in [("tiger-joint-v1", 3), ("uav-v1", 3), ("pe-r23-v2", 6), ("random-33", 2)] {
        let physics = name.strip_prefix("random-").map_or_else(|| variants::physics(name).unwrap(), |seed| random(seed.parse().unwrap()));
        let mut rng = PyRandom::from_text(&format!("work/{name}"));
        let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
        let minds: Vec<_> = some(&mut exact, 1, 3, 6, &mut rng, None).iter().map(|m| states(m)).collect();
        for last in 0..3 {
            let mut one = LevelOne::new(&physics, 1, GAMMA, horizon, last);
            for m in &minds {
                let mind = one.mind(m);
                one.solve(mind).unwrap();
            }
            let c = one.counts;
            found.push((name, last, [c.making(), c.products, c.lookups, c.reads, c.scaled, c.equal, c.beliefs, c.followed]));
        }
        belief::reset();
    }
    let right = [
        ("tiger-joint-v1", 0, [986, 84, 298, 683, 128, 64, 23, 26]),
        ("tiger-joint-v1", 1, [986, 84, 298, 683, 128, 64, 23, 26]),
        ("tiger-joint-v1", 2, [1397, 0, 120, 146, 40, 20, 7, 7]),
        ("uav-v1", 0, [24456, 324, 1098, 1823, 508, 254, 40, 104]),
        ("uav-v1", 1, [24456, 324, 1098, 1823, 508, 254, 40, 104]),
        ("uav-v1", 2, [113599, 0, 542, 456, 122, 61, 11, 27]),
        ("pe-r23-v2", 0, [81379, 1470, 763, 1694, 1534, 767, 51, 172]),
        ("pe-r23-v2", 1, [81379, 1470, 763, 1694, 1534, 767, 51, 172]),
        ("pe-r23-v2", 2, [81379, 1470, 763, 1694, 1534, 767, 51, 172]),
        ("random-33", 0, [353, 0, 87, 97, 64, 32, 11, 11]),
        ("random-33", 1, [353, 0, 87, 97, 64, 32, 11, 11]),
        ("random-33", 2, [620, 0, 87, 66, 64, 32, 11, 0]),
    ];
    assert_eq!(found, right, "the work has changed");
}

#[test]
fn counts_are_those_of_the_stores() {
    let mut all: Vec<(Rc<dyn Physics>, usize)> = ["tiger-joint-v1", "tiger-joint-v3", "uav-v1", "uav-v3", "pe-r2-v1", "pe-r56-v2"].iter().map(|x| (variants::physics(x).unwrap(), 3)).collect();
    all.extend((0..60).map(|seed| (random(seed), 1 + seed as usize % 4)));
    let (mut shared, mut twice) = (0, 0);
    for (physics, horizon) in all {
        let mut rng = PyRandom::from_text(&format!("counts/{}", physics.name()));
        for agent in 0..2 {
            let mut exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 1_000_000);
            let minds: Vec<_> = some(&mut exact, agent, 3, 6, &mut rng, None).iter().map(|m| states(m)).collect();
            for last in 0..=horizon.min(2) {
                let what = format!("{}, agent {agent}, {horizon} steps, {last} from vectors", physics.name());
                let mut one = LevelOne::new(&physics, agent, GAMMA, horizon, last);
                let numbers: std::collections::BTreeSet<u32> = minds.iter().map(|m| one.mind(m)).collect();
                for &m in &numbers {
                    one.solve(m).unwrap();
                }
                let (c, read) = (one.counts, read_again(&one));
                let shown = recount(&one);
                assert_eq!([c.law, c.joined, c.upper + c.lower + c.vectors, c.products, c.lookups], shown[..5], "{what}");
                assert_eq!(c.lower, 0, "{what}: the lower table is made only for a look");
                // Every belief, those from outside too, is added up, divided and compared.
                let outside = minds.iter().map(|m| { let mind = one.mind(m); one.places_of(mind).0.len() as u64 }).sum::<u64>();
                assert_eq!((c.scaled, c.equal), (2 * (shown[5] + outside), shown[5] + outside), "{what}: beliefs");
                assert_eq!((one.counts.scaled, one.counts.equal), (c.scaled + 2 * outside, c.equal + outside), "{what}: a belief that is known is compared again");
                // States of one place are added up.
                let one_place = |m: &&Vec<(u32, f64)>| {
                    let mut at: BTreeMap<u32, u64> = BTreeMap::new();
                    m.iter().filter(|x| x.1 > 0.0).for_each(|x| *at.entry(one.place_of[x.0 as usize]).or_default() += 1);
                    at.values().filter(|&&n| n > 1).sum::<u64>()
                };
                let at_one_place = minds.iter().map(|m| one_place(&m)).sum::<u64>();
                assert_eq!(one.counts.reads, c.reads + at_one_place, "{what}: states of one place");
                shared += at_one_place;
                assert!(read.is_none_or(|x| c.reads == x + at_one_place), "{what}: {} numbers read, {read:?} in the stores", c.reads);
                twice += read.is_some() as usize;
                let c = one.counts;
                // A look after that reads the lower table, and the upper one if the values came from vectors alone.
                for &m in &numbers {
                    one.look(m).unwrap();
                }
                let tables = if horizon == 1 { 0 } else if horizon <= last { 2 } else { 1 };
                let entries = numbers.iter().map(|&m| one.n * one.places_of(m).0.len()).sum::<usize>() as u64;
                assert_eq!(one.counts.lookups, c.lookups + tables * entries, "{what}: look-ups of a look");
                let shown = recount(&one);
                assert_eq!([one.counts.law, one.counts.joined, one.counts.upper + one.counts.lower + one.counts.vectors], shown[..3], "{what}: after a look");
                let met = if physics.name().starts_with("pe") { one.place_of.iter().filter(|&&place| place != NONE).count() as u64 } else { 0 };
                assert!(one.counts.same >= met && (one.counts.same > met || horizon == 1 || one.observations.len() == 1), "{what}: finding places and news");
            }
        }
        belief::reset();
    }
    assert!(shared > 0, "no belief with two states of one place");
    assert!(twice > 200, "the numbers read were counted twice in {twice} cases only");
}
