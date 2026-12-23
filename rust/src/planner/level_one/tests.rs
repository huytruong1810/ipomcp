//! Minds of level 1 against the exact solver: variants of the domains and small random domains, never a problem of the study.
//! The long run: `cargo test --release many_minds -- --ignored`, in parts with `PART=1/4`.

use super::super::state_tables::{tests::random, Side};
use super::super::{made, variants};
use super::*;
use crate::belief::{self, Groups, Model};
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
            ties += check(&mut exact, agent, horizon, 4, &minds, &format!("domain {seed}"));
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

/// Of many vectors the kept ones are as high as all together at every belief. On one place one is kept, on two none that is not needed.
#[test]
fn vectors_that_are_left_out_are_not_missed() {
    let physics = variants::physics("tiger-joint-v1").unwrap();
    let mut rng = PyRandom::from_text("vectors");
    for round in 0..3000 {
        let (m, many, whole) = (1 + round % 5, 1 + rng.choice(12), rng.choice(2) == 0);
        let numbers: Vec<f64> = (0..m * many).map(|_| if whole { rng.choice(4) as f64 } else { 4.0 * rng.random() }).collect();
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
        } else if m == 2 && !whole {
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

/// The work that the stores show: every number in them was worked out once. Four sums: the averaged law; both tables and the vectors; the beliefs; what
/// was read with a belief to solve minds.
fn recount(one: &LevelOne) -> [u64; 4] {
    let (physics, n, others) = (one.physics.clone(), one.n, one.others);
    let (mut law, mut tables, mut products, mut lookups) = (0, 0, 0, 0);
    let joint = |one: &LevelOne, a: usize, b: usize| one.joint(a, b);
    for (k, place) in one.places.iter().enumerate() {
        law += if place.rewards.is_some() { n * others } else { 0 };
        for a in (0..n).filter(|&a| place.news[a].is_some()) {
            for b in 0..others {
                let next = physics.transition(place.state, joint(one, a, b));
                for t in next.iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)) {
                    law += physics.observe(t.to, joint(one, a, b), one.agent).iter().filter(|x| x.1 > 0.0).count();
                }
            }
        }
        for r in 2..=one.horizon {
            if let Some(entry) = one.uppers[r].get(k).and_then(|x| x.as_ref()) {
                for (a, behind) in entry.behind.iter().enumerate().take(n) {
                    let news = place.news[a].as_ref().unwrap();
                    assert_eq!(news.len(), behind.len());
                    tables += news.iter().zip(behind.iter()).map(|(x, y)| x.next.len() * y.by_move.iter().filter(|v| !v.is_nan()).count()).sum::<usize>();
                }
            }
            if let Some((_, set)) = one.lowers[r].get(k as u32) {
                tables += (0..n).filter(|a| set >> a & 1 == 1).map(|a| place.flows[a].as_ref().unwrap().len()).sum::<usize>();
            }
        }
    }
    for list in &one.lists {
        for group in list.groups.iter().flatten().flat_map(|x| x.iter()) {
            let parts = group.news.iter().enumerate().filter(|x| x.1.0 != NONE && x.1.1 != 1.0).map(|x| x.0 as u32);
            law += parts.map(|i| group.terms.iter().filter(|x| x.0 == i).count()).sum::<usize>();
        }
    }
    for &(list, a, k) in one.returns.keys().filter(|x| x.2 > 1) {
        let (groups, told) = (one.lists[list as usize].groups[a as usize].as_ref().unwrap(), &one.told[&(list, a, k)]);
        for (group, &told) in groups.iter().zip(told.iter()) {
            let parts = group.news.iter().filter(|x| x.0 != NONE && x.1 != 1.0).count();
            tables += match k as usize {
                _ if told => parts,
                k if k > one.last + 1 => 0,
                2 => n * parts,
                k => one.plans[&(group.next, k as u8 - 1)].len() * group.terms.len(),
            };
        }
    }
    for b in &one.beliefs {
        for (a, &from) in b.opened.iter().enumerate().filter(|x| *x.1 != NONE) {
            let groups = one.lists[b.list as usize].groups[a].as_ref().unwrap();
            products += groups.iter().zip(&one.branches[from as usize..]).filter(|x| x.1.1 != NONE).map(|x| x.0.terms.len()).sum::<usize>();
        }
    }
    for node in &one.nodes {
        let (list, r) = (one.beliefs[node.belief as usize].list, node.r as usize);
        let m = one.lists[list as usize].places.len();
        if r > 1 && r <= one.last {
            lookups += (0..n).map(|a| one.plans_with[&(list, a as u8, r as u8)].numbers.len()).sum::<usize>();
            continue;
        }
        lookups += n * m;
        lookups += node.fixed.iter().filter(|x| !x.is_nan()).count() * m;
        for a in (0..n).filter(|a| r > 1 && r == one.last + 1 && node.exact >> a & 1 == 1) {
            if !one.told[&(list, a as u8, r as u8)].iter().all(|&x| x) {
                let returns = &one.returns[&(list, a as u8, r as u8)];
                lookups += m + returns.open.iter().map(|x| x.numbers.len()).sum::<usize>();
            }
        }
    }
    [law, tables, products, lookups].map(|x| x as u64)
}

/// Three of every state of another domain, with the same law. The second pays the first agent more.
struct Triplets(Rc<dyn Physics>);

impl Physics for Triplets {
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
        self.0.initial().iter().map(|x| (3 * x.0 + x.0 % 3, x.1)).collect()
    }
    fn transition(&self, state: u32, joint: [usize; 2]) -> Rc<[Trans]> {
        let more = if state % 3 == 1 { 0.75 } else { 0.0 };
        let to = |to: u32| 3 * to + (to + state / 3 + joint[0] as u32) % 3;
        self.0.transition(state / 3, joint).iter().map(|t| Trans { to: to(t.to), p: t.p, r: [t.r[0] + more, t.r[1]] }).collect()
    }
    fn observe(&self, following: u32, joint: [usize; 2], agent: usize) -> crate::physics::Law {
        self.0.observe(following / 3, joint, agent)
    }
    fn terminal(&self, state: u32) -> bool {
        self.0.terminal(state / 3)
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        let (lo, hi) = self.0.reward_bounds(agent);
        (lo, hi + 0.75)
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
        Rc::new((state.to_string(), state.to_string()))
    }
    fn state_value(&self, state: u32) -> crate::pyval::V {
        self.0.state_value(state / 3)
    }
    fn identity(&self) -> &(String, String) {
        self.0.identity()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn states_known(&self) -> usize {
        3 * self.0.states_known()
    }
}

/// States with the same law are one place for an agent that they pay the same, and two for one that they do not.
#[test]
fn states_with_other_rewards_are_other_places() {
    let mut apart = 0;
    for seed in 500..540 {
        let physics: Rc<dyn Physics> = Rc::new(Triplets(random(seed)));
        let mut rng = PyRandom::from_text(&format!("triplets/{seed}"));
        for agent in 0..2 {
            let mut exact = Exact::new(physics.clone(), 3, GAMMA, REFERENCE_BRANCHES, 1_000_000);
            let mut one = LevelOne::new(&physics, agent, GAMMA, 3, 1);
            let going: Vec<u32> = physics.initial().iter().map(|x| x.0 / 3).filter(|&s| !physics.terminal(3 * s)).collect();
            for &s in &going {
                let [x, y, z] = [0, 1, 2].map(|k| one.place(3 * s + k));
                assert!(x == z && (x == y) == (agent == 1), "domain {seed}, agent {agent}, state {s}");
                apart += (x != y) as usize;
            }
            let all: Vec<u32> = going.iter().flat_map(|s| [3 * s, 3 * s + 1, 3 * s + 2]).collect();
            let minds: Vec<_> = (0..5).map(|_| invented(&physics, agent, &all, &mut rng)).collect();
            check(&mut exact, agent, 3, 2, &minds, &format!("triplets of domain {seed}"));
        }
        belief::reset();
    }
    assert!(apart > 60, "{apart}");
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

/// The work for some minds, fixed: whoever changes it has to look at it. The rows: making, products of beliefs, look-ups, numbers read, beliefs, moves followed.
#[test]
fn work_is_as_it_was() {
    let mut found = Vec::new();
    for (name, horizon) in [("tiger-joint-v1", 3), ("uav-v1", 3), ("pe-r23-v2", 6)] {
        let physics = variants::physics(name).unwrap();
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
            found.push((name, last, [c.making(), c.products, c.lookups, c.reads, c.beliefs, c.followed]));
        }
        belief::reset();
    }
    let right = [
        ("tiger-joint-v1", 0, [520, 188, 386, 327, 49, 26]),
        ("tiger-joint-v1", 1, [542, 84, 386, 295, 23, 26]),
        ("tiger-joint-v1", 2, [889, 0, 128, 82, 7, 7]),
        ("uav-v1", 0, [14373, 2365, 4654, 1394, 117, 115]),
        ("uav-v1", 1, [19090, 369, 3357, 1197, 43, 115]),
        ("uav-v1", 2, [119952, 0, 1424, 378, 11, 25]),
        ("pe-r23-v2", 0, [150819, 3752, 5971, 1724, 81, 268]),
        ("pe-r23-v2", 1, [150819, 3752, 5971, 1724, 81, 268]),
        ("pe-r23-v2", 2, [157462, 2368, 5941, 1718, 69, 268]),
    ];
    assert_eq!(found, right, "the work has changed");
}

#[test]
fn counts_are_those_of_the_stores() {
    let mut all: Vec<(Rc<dyn Physics>, usize)> = ["tiger-joint-v1", "tiger-joint-v3", "uav-v1", "uav-v3", "pe-r2-v1", "pe-r56-v2"].iter().map(|x| (variants::physics(x).unwrap(), 3)).collect();
    all.extend((0..60).map(|seed| (random(seed), 1 + seed as usize % 4)));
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
                let c = one.counts;
                let shown = recount(&one);
                assert_eq!([c.law, c.upper + c.lower + c.vectors, c.products, c.lookups], shown, "{what}");
                assert_eq!(c.lower, 0, "{what}: the lower table is made only for a look");
                // A look after that reads the lower table, and the upper one if the values came from vectors alone.
                for &m in &numbers {
                    one.look(m).unwrap();
                }
                let tables = if horizon == 1 { 0 } else if horizon <= last { 2 } else { 1 };
                let entries = numbers.iter().map(|&m| one.n * one.places_of(m).0.len()).sum::<usize>() as u64;
                assert_eq!(one.counts.lookups, c.lookups + tables * entries, "{what}: look-ups of a look");
                let shown = recount(&one);
                assert_eq!((one.counts.law, one.counts.upper + one.counts.lower + one.counts.vectors), (shown[0], shown[1]), "{what}: after a look");
                // The first of the states of each place, each move of both, each next state.
                let met: Vec<u32> = (0..one.place_of.len() as u32).filter(|&s| one.place_of[s as usize] != NONE).collect();
                let ways: usize = met.iter().map(|&s| (0..one.n).map(|a| (0..one.others).map(|b| one.event(s, a, b).len()).sum::<usize>()).sum::<usize>()).sum();
                assert!(one.counts.same >= ways as u64 && (one.counts.same > ways as u64 || horizon == 1 || one.observations.len() == 1), "{what}: finding places");
            }
        }
        belief::reset();
    }
}
