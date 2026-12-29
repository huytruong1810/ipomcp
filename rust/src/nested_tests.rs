//! Checks of `nested.rs`. Every check is also run with each planted mistake; `every_planted_mistake_is_found` prints which checks find it.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use super::*;
use crate::belief;
use crate::domains::PursuitEvasion;
use crate::exact;
use crate::intmcp::{Agent as OldAgent, Options};
use crate::intmcp_pe::{chaser_observation, PeModel, PursuitAgent, CHASER, RUNNER};
use crate::nested_run::{distance, game_of, variation, Mind};
use crate::physics::{make_physics, Physics};

pub type Check = Result<(), String>;

const GAMMA: f64 = 0.95;
const TIGER: &str = "tiger-g70-c80";
const UAV: &str = "uav-u70-t70";
const PURSUIT: &str = "pex-r3-c28-g56+59-h1";
/// The runner starts at 17; the goal at 56 is six moves away (25, 33, 41, 49, 57, 56), the one at 23 ten.
pub const NEAR: &str = "pex-r17-c46-g56+23-h1";
const C: &str = "paper,c=100";
/// The two candidates of the third set (THIRD_SET_RULE.md); P with a round c. Q has the end token in UAV.
pub const P: &str = "paper,c=100,know=reach";
pub const Q: &str = "code,know=reach,count=fill,streams=one";
pub const Q_UAV: &str = "code,ended=token,know=reach,count=fill,streams=one";

fn agent(domain: &str, reading: &str, level: usize, sims: usize, horizon: usize, seed: i64) -> Nested {
    let game = game_of(&make_physics(domain).unwrap());
    let ego = if matches!(game, Game::Pursuit(_)) { CHASER } else { 0 };
    let mut agent = Nested::new(Points::parse(reading).unwrap(), game, ego, level, sims, horizon, GAMMA, seed).unwrap();
    agent.begin(first_obs(domain, ego));
    agent
}

/// The first observation of agent `ego`.
fn first_obs(domain: &str, ego: usize) -> u32 {
    let mut game = game_of(&make_physics(domain).unwrap());
    if !matches!(game, Game::Pursuit(_)) {
        return NULL_OBS;
    }
    assert_eq!(ego, CHASER);
    let of_runner = game.first(CHASER, 0, &mut PyRandom::from_int(1)).1;
    game.first(RUNNER, of_runner, &mut PyRandom::from_int(1)).1
}

pub fn ensure(ok: bool, text: impl Fn() -> String) -> Check {
    if ok { Ok(()) } else { Err(text()) }
}

/// A history of i (kernel numbers) with random actions of both agents in which the episode goes on.
pub fn history(physics: &Rc<dyn Physics>, steps: usize, seed: i64) -> Vec<(usize, u32)> {
    let mut rng = PyRandom::from_int(seed);
    'again: loop {
        let initial = physics.initial();
        let mut state = initial[rng.choice(initial.len())].0;
        let mut out = vec![];
        for _ in 0..steps {
            let joint = [rng.choice(physics.n_actions(0)), rng.choice(physics.n_actions(1))];
            let law = physics.transition(state, joint);
            state = law[rng.choices(&law.iter().map(|t| t.p).collect::<Vec<_>>(), 1)[0]].to;
            if physics.terminal(state) {
                continue 'again;
            }
            let law = physics.observe(state, joint, 0);
            out.push((joint[0], law[rng.choices(&law.iter().map(|x| x.1).collect::<Vec<_>>(), 1)[0]].0));
        }
        return out;
    }
}

/// The first observation of the top agent, and its later steps, in the numbers of the game. In Pursuit-Evasion the first comes with the
/// briefing step of our kernels.
fn history_of(problem: &crate::run::Problem) -> (u32, Vec<(usize, u32)>) {
    if !matches!(game_of(&problem.physics), Game::Pursuit(_)) {
        return (NULL_OBS, problem.history.clone());
    }
    let mut steps = problem.history.iter().map(|&(a, o)| (a, chaser_observation(&problem.physics.obs_value(o))));
    let first = steps.next().expect("the briefing").1;
    (first, steps.collect())
}

/// With every point as in the public code: values, decisions and shares equal those of `intmcp.rs`, bit for bit.
fn same_as_old() -> Check {
    let mut searches = 0;
    for (domain, level, horizon, steps, token) in [
        ("tiger-joint", 2, 3, 4, false),
        ("tiger-joint", 3, 3, 3, false),
        ("tiger-joint", 1, 2, 2, false),
        ("uav", 2, 3, 4, false),
        ("uav", 2, 3, 4, true),
        ("uav", 3, 2, 3, true),
        ("rc-cap3", 2, 4, 3, false),
        ("wumpus3", 2, 3, 2, false),
        ("wumpus3", 2, 3, 2, true),
    ] {
        for seed in 0..3 {
            let physics = make_physics(domain)?;
            let options = Options { end_token: token, end_diag: false };
            let mut old = OldAgent::new(physics.clone(), level, 200, horizon, GAMMA, seed, options);
            let points = Points::parse(if token { "code,ended=token" } else { "code" })?;
            let mut new = Nested::new(points, game_of(&physics), 0, level, 200, horizon, GAMMA, seed)?;
            new.begin(NULL_OBS);
            let history = history(&physics, steps, seed);
            for t in 0..=steps {
                if t > 0 {
                    old.update_root(history[t - 1].0, history[t - 1].1);
                    new.update(history[t - 1].0, history[t - 1].1);
                }
                old.search();
                let returned = new.search();
                searches += 1;
                ensure(old.values == new.values() && old.returned == Some(returned), || format!("{domain} level {level} seed {seed} step {t}: not the old values"))?;
            }
        }
    }
    for rollouts in ["random", "published"] {
        for (domain, level) in [("pe-r2-c26", 2), ("pe-r23-c35", 3)] {
            for seed in 0..3 {
                let physics = make_physics(domain)?;
                let mut old = PursuitAgent::new(physics.clone(), level, 200, 5, seed, rollouts)?;
                let points = Points::parse(if rollouts == "random" { "code" } else { "code,know=stale" })?;
                let mut new = Nested::new(points, game_of(&physics), CHASER, level, 200, 5, GAMMA, seed)?;
                for (t, &(a, o)) in history(&physics, 5, seed).iter().enumerate() {
                    old.update_root(a, o);
                    let obs = chaser_observation(&physics.obs_value(o));
                    if t == 0 { new.begin(obs) } else { new.update(a, obs) }
                    old.search();
                    let returned = new.search();
                    searches += 1;
                    ensure(old.agent.values == new.values() && old.agent.returned == Some(returned), || format!("{domain} {rollouts} level {level} seed {seed} step {t}: not the old values"))?;
                }
            }
        }
    }
    ensure(searches == 168, || format!("{searches} searches compared"))
}

type Cell = (u32, u8, u32);

/// Exact law of (next state, the other agent's action, its observation) after one own step from weighted grains of tree k, given the own
/// observation and that the episode goes on; the other agent acts by `law`.
fn posterior(a: &mut Nested, k: usize, from: &[(Grain, f64)], action: u8, obs: u32) -> BTreeMap<(u32, Cell), f64> {
    let ego = a.trees[k].ego;
    let mut out = BTreeMap::new();
    for &(grain, p) in from {
        let law = if k + 1 < a.trees.len() { a.law(k + 1, grain.other) } else { vec![1.0 / a.game.actions(1 - ego) as f64; a.game.actions(1 - ego)] };
        for (other, q) in law.into_iter().enumerate() {
            let mut joint = [0; 2];
            (joint[ego], joint[1 - ego]) = (action as usize, other);
            for (out_, r) in outcomes(&mut a.game, grain.state, joint) {
                if out_.obs[ego] == obs && !out_.done {
                    let cell = if k + 1 < a.trees.len() { (grain.other, other as u8, out_.obs[1 - ego]) } else { (0, 0, 0) };
                    *out.entry((out_.to, cell)).or_insert(0.0) += p * q * r;
                }
            }
        }
    }
    let total: f64 = out.values().sum();
    out.into_iter().map(|(cell, p)| (cell, p / total)).collect()
}

/// Every outcome of a step with its probability.
fn outcomes(game: &mut Game, state: u32, joint: [usize; 2]) -> Vec<(Out, f64)> {
    match game {
        Game::Pursuit(_) => vec![(game.step(state, joint, &mut PyRandom::from_int(0)), 1.0)],
        Game::Kernels(k) => {
            let physics = k.physics();
            let mut out = vec![];
            for t in physics.transition(state, joint).iter() {
                for &(o0, p0) in physics.observe(t.to, joint, 0).iter() {
                    for &(o1, p1) in physics.observe(t.to, joint, 1).iter() {
                        out.push((Out { to: t.to, obs: [o0, o1], r: t.r, done: physics.terminal(t.to) }, t.p * p0 * p1));
                    }
                }
            }
            out
        }
    }
}

/// Whether draws follow an exact law: chi-square, five standard deviations allowed; a draw of probability 0 fails.
fn follows(cells: &[(u32, Cell)], law: &BTreeMap<(u32, Cell), f64>) -> Check {
    let n = cells.len() as f64;
    let mut counts: BTreeMap<(u32, Cell), f64> = BTreeMap::new();
    for c in cells {
        ensure(law.contains_key(c), || format!("a particle of probability 0: {c:?}"))?;
        *counts.entry(*c).or_insert(0.0) += 1.0;
    }
    // Cells with few expected draws are taken together.
    let (mut chi, mut df, mut rare) = (0.0, -1.0f64, (0.0, 0.0));
    for (cell, p) in law {
        let (seen, expected) = (counts.get(cell).copied().unwrap_or(0.0), p * n);
        if expected < 10.0 {
            rare = (rare.0 + seen, rare.1 + expected);
            continue;
        }
        chi += (seen - expected).powi(2) / expected;
        df += 1.0;
    }
    if rare.1 > 5.0 {
        chi += (rare.0 - rare.1).powi(2) / rare.1;
        df += 1.0;
    }
    ensure(df >= 1.0, || "one cell only".into())?;
    ensure(chi < df + 5.0 * (2.0 * df).sqrt(), || format!("chi-square {chi:.1} for {df} degrees of freedom"))
}

/// The cell of a grain in tree k: its state, and how the other agent's history grew.
fn cell(a: &Nested, k: usize, g: &Grain) -> (u32, Cell) {
    if k + 1 == a.trees.len() {
        return (g.state, (0, 0, 0));
    }
    let n = a.trees[k + 1].nodes[g.other as usize];
    (g.state, (n.parent, n.action, n.obs))
}

/// New particles, and those of the search, follow P(w given h) under the law of the tree below: at the first step from b0, at the second
/// from the particles of the first, and from b0 again where the node between is bare.
fn particles_follow_the_exact_law() -> Check {
    for (domain, sims, horizon) in [(TIGER, 300, 2), (UAV, 300, 2), (PURSUIT, 300, 3)] {
        let mut a = agent(domain, C, 2, sims, horizon, 5);
        a.search();
        let physics = make_physics(domain)?;
        for step in 0..2 {
            for k in 0..2 {
                // In the tree below: one of its histories that the top tree holds now.
                let from_node = if k == 0 { a.root } else { a.grains(0, a.root, 1)[0].other };
                let from: Vec<(Grain, f64)> = if a.draws_prior(k, from_node) {
                    prior(&mut a, k, from_node)
                } else {
                    let list = a.grains(k, from_node, 0);
                    ensure(!list.is_empty(), || format!("{domain} step {step}: an empty node"))?;
                    let p = 1.0 / list.len() as f64;
                    list.into_iter().map(|g| (g, p)).collect()
                };
                // The most likely observation after action 0.
                let ego = a.trees[k].ego;
                let mut seen: BTreeMap<u32, f64> = BTreeMap::new();
                for (g, p) in &from {
                    for other in 0..a.game.actions(1 - ego) {
                        let joint = if ego == 0 { [0, other] } else { [other, 0] };
                        for (o, q) in outcomes(&mut a.game, g.state, joint) {
                            if !o.done {
                                *seen.entry(o.obs[ego]).or_insert(0.0) += p * q;
                            }
                        }
                    }
                }
                let obs = *seen.iter().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
                let law = posterior(&mut a, k, &from, 0, obs);
                let node = a.trees[k].child(&a.game, from_node, 0, obs);
                if k == 0 && step == 0 {
                    // The particles of a longer search, before any refill: their node belongs to the first search, so the law is that of now.
                    let mut b = agent(domain, C, 2, 6000, horizon, 6);
                    b.search();
                    let node = b.trees[0].child(&b.game, b.root, 0, obs);
                    let start = b.root;
                    let from = prior(&mut b, 0, start);
                    let law = posterior(&mut b, 0, &from, 0, obs);
                    let own: Vec<(u32, Cell)> = b.grains(0, node, 0).iter().map(|g| cell(&b, 0, g)).collect();
                    ensure(own.len() > 100, || format!("{domain}: {} particles of the search", own.len()))?;
                    if law.len() > 1 {
                        follows(&own, &law).map_err(|e| format!("{domain}, particles of the search: {e}"))?;
                    }
                }
                let before = a.trees[k].nodes[node as usize].size as usize;
                a.refilling = true;
                a.refill_back(k, node, 20_000);
                a.refilling = false;
                let made: Vec<(u32, Cell)> = a.grains(k, node, 0)[before..].iter().map(|g| cell(&a, k, g)).collect();
                ensure(made.len() == 20_000, || format!("{} made", made.len()))?;
                if law.len() > 1 {
                    follows(&made, &law).map_err(|e| format!("{domain}, tree {k}, step {}, new particles: {e}", step + 1))?;
                } else {
                    ensure(made.iter().all(|c| law.contains_key(c)), || format!("{domain}, tree {k}: a particle of probability 0"))?;
                }
            }
            let (action, obs) = history_step(&physics, &mut a);
            a.update(action, obs);
            a.search();
        }
    }
    Ok(())
}

/// b0 of tree k's agent as weighted grains.
fn prior(a: &mut Nested, k: usize, node: u32) -> Vec<(Grain, f64)> {
    let mut counts: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    let initial = match &a.game {
        Game::Kernels(g) => g.physics().initial().to_vec(),
        Game::Pursuit(_) => vec![],
    };
    if !initial.is_empty() {
        let other = a.first(k, NULL_OBS).other;
        return initial.iter().map(|&(state, p)| (Grain { state, other }, p)).collect();
    }
    // Pursuit-Evasion: b0 is uniform over the goals (one goal for the runner itself).
    for _ in 0..200 {
        let g = a.first(k, a.trees[k].nodes[node as usize].obs);
        counts.insert((g.state, g.other), 1.0);
    }
    let p = 1.0 / counts.len() as f64;
    counts.into_keys().map(|(state, other)| (Grain { state, other }, p)).collect()
}

/// A real step that the top agent can meet: action 0 and what it most often saw after it.
fn history_step(_physics: &Rc<dyn Physics>, a: &mut Nested) -> (usize, u32) {
    let tree = &a.trees[0];
    let n = tree.nodes.iter().filter(|n| n.parent == a.root && n.action == 0).max_by_key(|n| (n.size, n.obs)).expect("a tried action");
    (0, n.obs)
}

/// From b0 along two known steps when the node between them is bare: exact law by enumeration of both steps.
fn from_further_back() -> Check {
    let mut a = agent(TIGER, C, 2, 300, 2, 7);
    a.search();
    let root = a.root;
    let obs = a.trees[0].nodes.iter().find(|n| n.parent == root && n.action == 0).unwrap().obs;
    let first = a.trees[0].child(&a.game, root, 0, obs);
    // The law that meets the exact one: both steps by enumeration.
    let from = prior(&mut a, 0, root);
    let once = posterior(&mut a, 0, &from, 0, obs);
    let middle: Vec<(Grain, f64)> = once.into_iter().map(|((state, (parent, action, o)), p)| (Grain { state, other: a.trees[1].child(&a.game, parent, action, o) }, p)).collect();
    let law = posterior(&mut a, 0, &middle, 0, obs);
    a.trees[0].belief(first).clear();
    a.trees[0].nodes[first as usize].size = 0;
    let second = a.trees[0].child(&a.game, first, 0, obs);
    a.refill_back(0, second, 20_000);
    ensure(a.now().back == 20_000, || "not from further back".into())?;
    let made: Vec<(u32, Cell)> = a.grains(0, second, 0).iter().map(|g| cell(&a, 0, g)).collect();
    follows(&made, &law)
}

/// An own action and an observation after it that cannot come if the other agent takes `only`, and can come if it takes another action.
fn needs_another_action(a: &mut Nested, from: &[(Grain, f64)], only: usize) -> Option<(u8, u32)> {
    let ego = a.trees[0].ego;
    for action in 0..a.game.actions(ego) {
        let (mut with, mut without) = (BTreeSet::new(), BTreeSet::new());
        for &(grain, _) in from {
            for other in 0..a.game.actions(1 - ego) {
                let joint = if ego == 0 { [action, other] } else { [other, action] };
                for (out, _) in outcomes(&mut a.game, grain.state, joint) {
                    if !out.done {
                        let seen = if other == only { &mut with } else { &mut without };
                        seen.insert(out.obs[ego]);
                    }
                }
            }
        }
        if let Some(&obs) = without.difference(&with).next() {
            return Some((action as u8, obs));
        }
    }
    None
}

/// UCB1 of the paper sees completed simulations only. Two actions with 2 and 1 visits, N(h) = 4, the more visited one ahead by 0.36 c: its bound
/// is the higher one at 4 visits and the lower one at 5. The third action is hopeless. The code counts a history as soon as it is reached, but
/// its starting root afterwards.
fn choices_see_completed_visits() -> Check {
    for (words, first, second) in [(P, 0, 0), (Q, 0, 1)] {
        for seed in 0..20 {
            let mut a = agent(TIGER, words, 1, 50, 2, seed);
            let set = |a: &mut Nested, node: u32| {
                (0..3).for_each(|x| a.trees[0].add_action(node, x));
                let at = a.trees[0].nodes[node as usize].block as usize * 3;
                a.trees[0].tried[at..at + 3].copy_from_slice(&[2, 1, 1]);
                let c = a.trees[0].c;
                a.trees[0].value[at..at + 3].copy_from_slice(&[0.36 * c, 0.0, -1e9]);
                a.trees[0].nodes[node as usize].visits = 4;
            };
            let root = a.root;
            set(&mut a, root);
            let seen: BTreeSet<u32> = (0..a.game.actions(1)).flat_map(|other| [0, 1].map(|state| (state, other))).flat_map(|(state, other)| outcomes(&mut a.game, state, [0, other])).map(|(out, _)| out.obs[0]).collect();
            let below: Vec<u32> = seen.iter().map(|&o| a.trees[0].child(&a.game, root, 0, o)).collect();
            below.iter().for_each(|&node| set(&mut a, node));
            a.simulation(0);
            let tried = |node: u32| [0, 1, 2].map(|x| a.trees[0].action(node, x).0);
            let after = |x: usize| { let mut t = [2, 1, 1]; t[x] += 1; t };
            ensure(tried(root) == after(first) && a.trees[0].nodes[root as usize].visits == 5, || format!("{words}: {:?} at the root", tried(root)))?;
            let gone: Vec<u32> = below.iter().copied().filter(|&node| tried(node) != [2, 1, 1]).collect();
            ensure(gone.len() == 1 && tried(gone[0]) == after(second) && a.trees[0].nodes[gone[0] as usize].visits == 5, || format!("{words}: {:?} below the root", gone.iter().map(|&n| tried(n)).collect::<Vec<_>>()))?;
        }
    }
    Ok(())
}

/// The visits of the runner lie on one action, so that its law gives the others probability 0, and the chaser sees what only another action
/// brings about. P then has no particle: none by equally likely actions, none that was not checked; the belief is lost.
fn nothing_takes_the_place_of_a_particle() -> Check {
    let mut tried = 0;
    for domain in ["pex-r27-c33-g56+63-h1", "pex-r17-c33-g56+23-h1", "pex-r17-c26-g56+23-h1"] {
        for only in 0..4 {
            let mut a = agent(domain, P, 2, 300, 4, 17);
            a.search();
            let root = a.root;
            let from = prior(&mut a, 0, root);
            let Some((action, obs)) = needs_another_action(&mut a, &from, only) else { continue };
            for (grain, _) in &from {
                if a.trees[1].nodes[grain.other as usize].block == NONE {
                    a.expand(1, grain.other);
                }
                let below = &mut a.trees[1];
                let at = below.nodes[grain.other as usize].block as usize * below.actions;
                (0..below.actions).for_each(|x| below.tried[at + x] = if x == only { 1_000_000 } else { 0 });
                below.nodes[grain.other as usize].visits = 1_000_000;
            }
            // The search itself went there with other visits below.
            let node = a.trees[0].child(&a.game, root, action, obs);
            a.trees[0].belief(node).clear();
            a.trees[0].nodes[node as usize].size = 0;
            a.patience = [50, 2_000];
            a.refill_back(0, node, 100);
            let size = a.trees[0].nodes[node as usize].size;
            let t = a.now().clone();
            ensure(size == 0 && t.made[0] == 0, || format!("{domain}: {size} particles that the law of the runner does not give"))?;
            ensure(t.asked[0] == 100 && t.missing[0] == 100, || format!("{domain}: {} asked, {} missing", t.asked[0], t.missing[0]))?;
            ensure(t.lost == 1 && a.lost, || format!("{domain}: the belief is not called lost"))?;
            tried += 1;
        }
    }
    ensure(tried > 0, || "no observation that needs another action".into())
}

/// When the attempts end early, what is missing is counted, the particles that are there stay, and the search goes on with them.
fn missing_particles_are_counted() -> Check {
    let (mut part, mut searched) = (0, 0);
    let physics = make_physics(TIGER)?;
    for seed in 0..40 {
        let mut a = agent(TIGER, P, 2, 300, 2, seed);
        a.search();
        let root = a.root;
        let (action, obs) = history_step(&physics, &mut a);
        let from = prior(&mut a, 0, root);
        let law = posterior(&mut a, 0, &from, action as u8, obs);
        let node = a.trees[0].child(&a.game, root, action as u8, obs);
        let before = a.trees[0].nodes[node as usize].size as u64;
        a.patience = [1, 1];
        a.refill_back(0, node, 1_000);
        let made = a.trees[0].nodes[node as usize].size as u64 - before;
        let t = a.now().clone();
        ensure((t.asked[0], t.made[0], t.missing[0]) == (1_000, made, 1_000 - made), || format!("seed {seed}: {made} made, the row says {t:?}"))?;
        ensure(before > 0 && t.lost == 0 && !a.lost, || format!("seed {seed}: lost with {before} particles"))?;
        let new = a.grains(0, node, 0)[before as usize..].to_vec();
        ensure(new.iter().all(|g| law.contains_key(&cell(&a, 0, g))), || format!("seed {seed}: a particle of probability 0"))?;
        part += (0 < made && made < 1_000) as usize;

        let mut b = agent(TIGER, P, 2, 300, 2, seed);
        b.search();
        b.patience = [3, 3];
        b.update(action, obs);
        let missing: u64 = b.now().missing.iter().sum();
        ensure(b.lost == (b.now().lost > 0), || format!("seed {seed}: the flag and the number of lost beliefs differ"))?;
        if missing > 0 && !b.lost {
            b.search();
            ensure(!b.values().is_empty(), || format!("seed {seed}: no values after a refill that fell short"))?;
            searched += 1;
        }
    }
    ensure(part > 0 && searched > 0, || format!("{part} partial refills, {searched} searches after one"))
}

/// Each node with X > 0 gets ceil(K X) new particles (one at least), every other node none; X by Eq. 1, computed here a second time.
fn as_many_as_the_paper_says() -> Check {
    for (domain, level, sims, reading) in [(TIGER, 3, 800, C), (UAV, 2, 800, C), (PURSUIT, 2, 800, C), (TIGER, 2, 250, C), (NEAR, 2, 800, P)] {
        let mut a = agent(domain, &format!("{reading},prune=never"), level, sims, 3, 11);
        let physics = make_physics(domain)?;
        for step in 0..2 {
            a.search();
            let sizes: Vec<Vec<u32>> = a.trees.iter().map(|t| t.nodes.iter().map(|n| n.size).collect()).collect();
            let (action, obs) = history_step(&physics, &mut a);
            a.update(action, obs);
            let mut x: BTreeMap<u32, f64> = BTreeMap::from([(a.root, 1.0)]);
            for k in 0..level {
                let size = |k: usize, n: usize| sizes[k].get(n).copied().unwrap_or(0);
                // The nodes two steps back are cleared by the public code's `_prune`.
                let len = a.trees[k].nodes[*x.keys().next().unwrap() as usize].len;
                for n in 1..a.trees[k].nodes.len() {
                    let node = a.trees[k].nodes[n];
                    let expected = match x.get(&(n as u32)) {
                        Some(&x) => ((x * sims as f64 / 16.0 - 1e-9).ceil() as u32).max(1) + size(k, n),
                        None if len >= 4 && node.len == len - 2 => 0,
                        None => size(k, n),
                    };
                    ensure(node.size == expected, || format!("{domain}, tree {k}, step {step}, node {n}: {} particles, {expected} expected", node.size))?;
                }
                let mut next = BTreeMap::new();
                for (&n, &p) in &x {
                    let list = a.grains(k, n, 0);
                    for g in &list {
                        *next.entry(g.other).or_insert(0.0) += p / list.len() as f64;
                    }
                }
                x = next;
            }
        }
    }
    Ok(())
}

/// No particle whose episode is over, and none that contradicts what its agent saw (own cell of the target; walls, sight, hearing, goal).
fn no_impossible_particle() -> Check {
    for (domain, level, reading) in [(UAV, 2, C), (UAV, 3, C), (PURSUIT, 2, C), (PURSUIT, 3, C), (NEAR, 2, P)] {
        let mut a = agent(domain, reading, level, 400, 3, 13);
        let physics = make_physics(domain)?;
        for step in 0..3 {
            a.search();
            for updated in [false, true] {
                if updated {
                    let (action, obs) = history_step(&physics, &mut a);
                    a.update(action, obs);
                }
                for k in 0..level {
                    for n in 1..a.trees[k].nodes.len() as u32 {
                        let node = a.trees[k].nodes[n as usize];
                        if node.len == 1 {
                            continue;
                        }
                        for g in a.grains(k, n, 0) {
                            let (over, misfit) = match &a.game {
                                Game::Kernels(game) => {
                                    let physics = game.physics();
                                    let ego = a.trees[k].ego;
                                    // UAV: an observation of positive probability after some joint action.
                                    let seen = (0..5).any(|other| {
                                        let joint = if ego == 0 { [node.action as usize, other] } else { [other, node.action as usize] };
                                        physics.observe(g.state, joint, ego).iter().any(|x| x.0 == node.obs)
                                    });
                                    (physics.terminal(g.state), !seen)
                                }
                                Game::Pursuit(game) => {
                                    let (runner, chaser, goal) = (g.state & 63, g.state >> 6 & 63, g.state >> 16 & 63);
                                    let ego = a.trees[k].ego;
                                    let obs = game.model.observations(g.state);
                                    (runner == chaser || runner == goal || obs[CHASER] >> 4 & 1 == 1, obs[ego] != node.obs)
                                }
                            };
                            ensure(!over, || format!("{domain}, tree {k}, step {step}: a particle whose episode is over"))?;
                            ensure(!misfit, || format!("{domain}, tree {k}, step {step}: a particle that contradicts its history"))?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Taking histories with X = 0 out changes no decision and no value; every reference still meets its node.
fn pruning_changes_nothing() -> Check {
    let by_paper = [(TIGER, 2, ""), (TIGER, 3, ""), (UAV, 2, ",look=own"), (PURSUIT, 2, ""), (PURSUIT, 3, ",count=fill"), (TIGER, 2, ",law=root,misfit=force,start=stored"), (PURSUIT, 2, ",leaf=marked")];
    let as_in_the_code = [(TIGER, 2, "code"), (TIGER, 3, "code"), (UAV, 2, "code,ended=token"), (PURSUIT, 2, "code"), (PURSUIT, 2, "code,know=stale"), (PURSUIT, 3, "code,know=stale")];
    let readings = by_paper.map(|(d, l, more)| (d, l, format!("{C}{more}"))).into_iter().chain(as_in_the_code.map(|(d, l, text)| (d, l, text.to_string())));
    for (domain, level, text) in readings {
        let physics = make_physics(domain)?;
        // Marks that matter lie deep: Pursuit-Evasion as in the study, six steps ahead.
        let (sims, horizon) = if domain == PURSUIT && (text.starts_with("code") || text.ends_with("marked")) { (1000, 6) } else { (300, 3) };
        let mut a = agent(domain, &format!("{text},prune=real"), level, sims, horizon, 17);
        let mut b = agent(domain, &format!("{text},prune=never"), level, sims, horizon, 17);
        for step in 0..4 {
            if step > 0 {
                let (action, obs) = history_step(&physics, &mut b);
                a.update(action, obs);
                b.update(action, obs);
            }
            ensure(a.search() == b.search() && a.values() == b.values(), || format!("{domain}, level {level}, {text}, step {step}: pruning changes the decision"))?;
            for k in 0..level {
                let tree = &a.trees[k];
                for (id, n) in tree.nodes.iter().enumerate().skip(1) {
                    let found = tree.find(n.parent, n.action, n.obs) == Some(id as u32) && n.len == tree.nodes[n.parent as usize].len + 1;
                    ensure(found, || format!("{domain}, tree {k}: node {id} is lost"))?;
                }
                for id in 1..a.trees[k].nodes.len() as u32 {
                    let len = a.trees[k].nodes[id as usize].len;
                    if k + 1 < level && len > 1 {
                        let list = a.grains(k, id, 0);
                        ensure(list.iter().all(|g| a.trees[k + 1].nodes[g.other as usize].len == len), || format!("{domain}, tree {k}: a particle refers to a history of another length"))?;
                    }
                }
            }
        }
        ensure(a.trees[0].nodes.len() < b.trees[0].nodes.len(), || "nothing was pruned".into())?;
    }
    Ok(())
}

/// Returns by hand; the steps of a simulation; the constant of each agent; one step ahead the means are the expected rewards.
fn returns_and_steps() -> Check {
    let mut a = agent(TIGER, C, 2, 100, 3, 19);
    let nodes: Vec<u32> = (0..3).map(|o| a.trees[0].child(&a.game, a.root, 0, 90 + o)).collect();
    for own in [false, true] {
        a.trees[0].window = own.then_some(2);
        a.path = nodes.iter().map(|&n| (n, 1)).collect();
        a.rewards = vec![1.0, 2.0, 4.0];
        for &n in &nodes {
            if a.trees[0].nodes[n as usize].block == NONE {
                (0..3).for_each(|x| a.trees[0].add_action(n, x));
            }
            let at = a.trees[0].nodes[n as usize].block as usize * 3 + 1;
            (a.trees[0].tried[at], a.trees[0].value[at]) = (0, 0.0);
        }
        a.backup(0);
        let got: Vec<f64> = nodes.iter().map(|&n| a.trees[0].action(n, 1).1).collect();
        let want = if own { [1.0 + 0.95 * 2.0, 2.0 + 0.95 * 4.0, 4.0] } else { [1.0 + 0.95 * (2.0 + 0.95 * 4.0), 2.0 + 0.95 * 4.0, 4.0] };
        ensure(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-12), || format!("returns {got:?}, not {want:?}"))?;
    }
    for (look, below) in [("shared", 3), ("own", 5)] {
        let mut a = agent(TIGER, &format!("{C},look={look}"), 2, 100, 3, 19);
        a.search();
        ensure(a.now().search == [300, 100 * below], || format!("look={look}: {:?} steps", a.tally[0].search))?;
    }
    for (domain, want) in [(UAV, [1.0, 2.0, 1.0]), (PURSUIT, [2.0, 1.0, 2.0])] {
        let a = agent(domain, "paper,c=1:2", 3, 10, 2, 1);
        let got: Vec<f64> = a.trees.iter().map(|t| t.c).collect();
        ensure(got == want, || format!("{domain}: constants {got:?}"))?;
    }
    // UAV pays its agents differently: values of both trees against expected rewards under the law of the tree below.
    let mut a = agent(UAV, C, 2, 20_000, 1, 23);
    a.search();
    for k in 0..2 {
        let node = if k == 0 { a.root } else { a.first(0, NULL_OBS).other };
        let ego = a.trees[k].ego;
        let from = prior(&mut a, k, node);
        for action in 0..5 {
            let mut mean = 0.0;
            for &(g, p) in &from {
                let law = if k == 0 { a.law(1, g.other) } else { vec![0.2; 5] };
                for (other, q) in law.into_iter().enumerate() {
                    let joint = if ego == 0 { [action, other] } else { [other, action] };
                    mean += outcomes(&mut a.game, g.state, joint).iter().map(|(o, r)| p * q * r * o.r[ego]).sum::<f64>();
                }
            }
            let (n, value) = a.trees[k].action(node, action);
            // Returns lie within 55 (agent i) and 50 (agent j): five standard errors.
            ensure((value - mean).abs() < 5.0 * 27.5 / (n as f64).sqrt(), || format!("tree {k}, action {action}: {value} after {n} trials, expected {mean}"))?;
        }
    }
    Ok(())
}

/// Two steps ahead, one tree: the best value and the best action of the exact solver for an agent of level 1.
fn values_of_one_tree() -> Check {
    for domain in [TIGER, UAV] {
        let physics = make_physics(domain)?;
        let mut bank = exact::Exact::new(physics.clone(), 2, GAMMA, usize::MAX, 100_000);
        let q = bank.q_values(&exact::build(&physics, 1), 2).map_err(|e| e.to_string())?;
        let mut a = agent(domain, "paper,c=20", 1, 200_000, 2, 29);
        let returned = a.search();
        let best = exact::max_first(&q);
        ensure(q[returned] > best - 1e-9, || format!("{domain}: action {returned} of values {q:?}"))?;
        let value = a.trees[0].action(a.root, returned).1;
        ensure((value - best).abs() < 0.5, || format!("{domain}: value {value}, exact {best}"))?;
    }
    Ok(())
}

/// The law of the other agent by its formula: search and refill alike, at the node of the present history.
fn softmax_by_its_formula() -> Check {
    let mut a = agent(TIGER, P, 2, 50, 2, 31);
    let mut node = a.first(0, NULL_OBS).other;
    let mut nodes = vec![];
    for counts in [[9, 4, 3], [30, 60, 10]] {
        (0..3).for_each(|x| a.trees[1].add_action(node, x));
        let at = a.trees[1].nodes[node as usize].block as usize * 3;
        a.trees[1].tried[at..at + 3].copy_from_slice(&counts);
        a.trees[1].nodes[node as usize].visits = counts.iter().sum();
        let root = (counts.iter().sum::<u32>() as f64).sqrt();
        let weights = counts.map(|n| (n as f64 / root).exp());
        nodes.push((node, weights.map(|w| w / weights.iter().sum::<f64>())));
        node = a.trees[1].child(&a.game, node, 0, 1);
    }
    for (node, law) in nodes {
        for refilling in [false, true] {
            a.refilling = refilling;
            let n = 30_000;
            let mut counts = [0; 3];
            (0..n).for_each(|_| counts[a.other_action(0, node, Act::Soft)] += 1);
            for (c, p) in counts.iter().zip(law) {
                let sigma = (n as f64 * p * (1.0 - p)).sqrt();
                ensure((*c as f64 - n as f64 * p).abs() < 5.0 * sigma, || format!("{counts:?} draws for the law {law:?}, refill {refilling}"))?;
            }
        }
    }
    Ok(())
}

/// The first simulation from a history without actions, in the top tree and in the tree below. P, as Algorithm 1: the history gets its actions
/// and a rollout, no action has a count or a value, no child is there, and the start has its one visit; the law of the other agent is uniform
/// there. The second simulation takes one action. Q, as the code: the first simulation takes an action already.
fn start_without_actions() -> Check {
    for (domain, words, first, k) in [(TIGER, P, 0, 0), (UAV, P, 0, 0), (NEAR, P, 0, 0), (TIGER, P, 0, 1), (UAV, P, 0, 1), (TIGER, Q, 1, 0), (UAV, Q_UAV, 1, 0), (TIGER, Q, 1, 1)] {
        let place = || format!("{domain}, {words}, tree {k}");
        let uniform = domain == TIGER && k == 1 && first == 0;
        let mut law = [0; 3];
        for seed in 0..if uniform { 30 } else { 5 } {
            let mut a = agent(domain, words, 2, 50, 3, seed);
            let node = if k == 0 { a.root } else { a.first(0, NULL_OBS).other };
            ensure(a.trees[k].nodes[node as usize].visits == 0 && a.trees[k].nodes[node as usize].block == NONE, || format!("{}: the start is not empty", place()))?;
            for simulation in 1..=2 {
                a.simulation(k);
                let tree = &a.trees[k];
                let n = tree.nodes[node as usize];
                let trials: u32 = (0..tree.actions).map(|x| tree.action(node, x).0).sum();
                let children = tree.nodes.iter().enumerate().filter(|(at, n)| *at != node as usize && n.parent == node).count();
                let want = first + simulation - 1;
                ensure((n.order & 15) as usize == tree.actions && !a.rewards.is_empty(), || format!("{}: {} actions, rewards {:?}", place(), n.order & 15, a.rewards))?;
                ensure(trials == want && n.visits == simulation && a.path.is_empty() == (want == 0), || format!("{}: {trials} trials and {} visits after simulation {simulation}", place(), n.visits))?;
                if want == 0 {
                    ensure(children == 0 && (0..tree.actions).all(|x| tree.action(node, x).1 == 0.0), || format!("{}: {children} children after the first simulation", place()))?;
                    if uniform {
                        (0..1000).for_each(|_| law[a.other_action(0, node, Act::Soft)] += 1);
                    }
                }
            }
        }
        ensure(!uniform || law.iter().all(|&c| (c as f64 - 10_000.0).abs() < 5.0 * (30_000.0 * 2.0 / 9.0f64).sqrt()), || format!("{}: {law:?} draws, not uniform", place()))?;
    }
    Ok(())
}

/// An untried action is taken at random: the first one, where no action is tried yet, and the one after it, so that each action is as often
/// the one that is left. The first simulation from the empty start is a rollout.
fn no_action_comes_first() -> Check {
    for sims in [1, 2] {
        let mut counts = [0; 3];
        for seed in 0..900 {
            let mut a = agent(TIGER, C, 1, sims + 1, 1, seed);
            a.search();
            let tried = [0, 1, 2].map(|x| a.trees[0].action(a.root, x).0);
            ensure(tried.iter().sum::<u32>() == sims as u32 && tried.iter().all(|&n| n < 2), || format!("{tried:?} after {} simulations", sims + 1))?;
            counts[tried.iter().position(|&n| n == (sims == 1) as u32).unwrap()] += 1;
        }
        ensure(counts.iter().all(|c| (*c as f64 - 300.0).abs() < 5.0 * 200f64.sqrt()), || format!("{counts:?} after {} simulations", sims + 1))?;
    }
    Ok(())
}

/// The runner's knowledge: initial counts are part of N(h); its cell, from its own history, is the true one; rollouts leave from there.
fn knowledge_of_the_runner() -> Check {
    let mut a = agent(PURSUIT, C, 2, 2000, 4, 37);
    a.search();
    let physics = make_physics(PURSUIT)?;
    for step in 0..3 {
        if step > 0 {
            let (action, obs) = history_step(&physics, &mut a);
            a.update(action, obs);
            a.search();
        }
        for n in 1..a.trees[0].nodes.len() as u32 {
            for g in a.grains(0, n, 5) {
                let tag = a.trees[1].nodes[g.other as usize].tag;
                ensure(a.game.walk(RUNNER, tag).unwrap().0 == (g.state & 63) as i64, || "the runner's own history gives another cell".into())?;
            }
        }
    }
    let mut a = agent(PURSUIT, C, 2, 500, 4, 41);
    a.search();
    let below = a.first(0, a.trees[0].nodes[a.root as usize].obs).other;
    let tried: u32 = (0..4).map(|x| a.trees[1].action(below, x).0).sum();
    // One visit more than its actions have: the first simulation from there is a rollout.
    ensure(a.trees[1].nodes[below as usize].visits == tried + 1, || format!("N(h) is {}, its actions hold {tried}", a.trees[1].nodes[below as usize].visits))?;
    // One rollout step from a node two steps on: the runner's moves against the shortest-path law from its true cell.
    let grain = {
        let nodes: Vec<u32> = (1..a.trees[0].nodes.len() as u32).filter(|&n| a.trees[0].nodes[n as usize].len == 3).collect();
        let list: Vec<Grain> = nodes.into_iter().flat_map(|n| a.grains(0, n, 0)).collect();
        *list.iter().find(|g| (g.state & 63) as i64 != a.game.start_of(RUNNER)).ok_or("the runner never left its start")?
    };
    let node = (1..a.trees[0].nodes.len() as u32).find(|&n| a.trees[0].nodes[n as usize].len == 3).unwrap();
    let (cell, before) = a.game.walk(RUNNER, a.trees[1].nodes[grain.other as usize].tag).unwrap();
    let law = a.game.shortest(cell, before, grain.state);
    let mut counts = BTreeMap::new();
    let n = 20_000;
    for _ in 0..n {
        a.rewards.clear();
        let limit = a.trees[0].steps;
        // A chaser that steps onto the runner keeps it from moving; the direction of its last move stands in the state.
        let last = a.rollout(0, node, grain, limit - 1);
        *counts.entry((last >> 12 & 3) as usize).or_insert(0) += 1;
    }
    for x in 0..4 {
        let p = (law[x] - if x > 0 { law[x - 1] } else { 0.0 }) / law[3];
        let seen = counts.get(&x).copied().unwrap_or(0) as f64;
        ensure((seen - n as f64 * p).abs() <= 5.0 * (n as f64 * p * (1.0 - p)).sqrt(), || format!("rollout moves {counts:?} for the law {law:?}"))?;
    }
    Ok(())
}

/// `old=fresh` counts anew at every search and keeps the particles; `keep` adds to the counts.
fn fresh_statistics() -> Check {
    let physics = make_physics(TIGER)?;
    for fresh in [true, false] {
        let mut a = agent(TIGER, &format!("{C},old={}", if fresh { "fresh" } else { "keep" }), 2, 600, 3, 43);
        a.search();
        let (action, obs) = history_step(&physics, &mut a);
        a.update(action, obs);
        let root = a.trees[0].nodes[a.root as usize];
        ensure(root.size > 38 && fresh == (root.visits == 0), || format!("fresh {fresh}: {} particles, {} visits", root.size, root.visits))?;
        a.search();
        let visits = a.trees[0].nodes[a.root as usize].visits;
        ensure(fresh == (visits == 600), || format!("fresh {fresh}: {visits} visits"))?;
        let histories: std::collections::BTreeSet<u32> = a.grains(0, a.root, 0).iter().map(|g| g.other).collect();
        let below: u32 = histories.iter().map(|&h| a.trees[1].nodes[h as usize].visits).sum();
        ensure(fresh == (below == 600), || format!("fresh {fresh}: {below} visits below"))?;
    }
    Ok(())
}

/// The table-driven game equals the authors' step, for every pair of cells, every goal, every pair of moves.
fn pursuit_steps() -> Check {
    let model = PeModel::of(PursuitEvasion::changed(3, 28, vec![56, 59], 1));
    let mut game = game_of(&make_physics(PURSUIT)?);
    let mut rng = PyRandom::from_int(0);
    let free: Vec<u32> = (0..64).filter(|c| !crate::domains::PE_BLOCKED.contains(&(*c as i64))).collect();
    let mut heard = 0;
    for &runner in &free {
        for &chaser in &free {
            for goal in [56, 59] {
                for joint in (0..16).map(|k| [k % 4, k / 4]) {
                    let state = runner | chaser << 6 | goal << 16;
                    let (to, obs, r, done) = model.step(state, joint);
                    heard += obs[CHASER] >> 5 & 1;
                    ensure(game.step(state, joint, &mut rng) == Out { to, obs, r, done }, || format!("{runner} {chaser} {goal} {joint:?}"))?;
                }
            }
        }
    }
    ensure(heard > 0, || "never heard".into())
}

// ---------------------------------------------------------------- the third set: the rule on the knowledge (`know=reach`), P and Q

/// Moves to a goal from every free cell, worked out a second time: each cell takes the least number of its neighbors and one more, until
/// nothing changes.
fn moves_to(goal: i64) -> [i64; 64] {
    let free = |c: i64| !crate::domains::PE_BLOCKED.contains(&c);
    let mut far = [99i64; 64];
    far[goal as usize] = 0;
    for _ in 0..64 {
        for cell in (0..64).filter(|&c| free(c) && c != goal) {
            let (row, column) = (cell / 8, cell % 8);
            let mut least = 98i64;
            for (there, next) in [(row > 0, cell - 8), (row < 7, cell + 8), (column < 7, cell + 1), (column > 0, cell - 1)] {
                if there && free(next) {
                    least = least.min(far[next as usize]);
                }
            }
            far[cell as usize] = least + 1;
        }
    }
    far
}

/// The goal in a state.
fn goal_in(state: u32) -> u32 {
    state >> 16 & 63
}

/// A particle of the start with this goal.
fn start_with(a: &mut Nested, goal: u32) -> Grain {
    let seen = a.trees[0].nodes[a.root as usize].obs;
    loop {
        let g = a.first(0, seen);
        if goal_in(g.state) == goal {
            return g;
        }
    }
}

/// A particle of the top tree one step on, and whether its episode is over. The runner moves by `action`; the chaser goes north, where
/// cell 46 has a wall, so it stays there.
fn one_on(a: &mut Nested, g: Grain, action: usize) -> (Grain, bool) {
    let mut joint = [0; 2];
    joint[RUNNER] = action;
    let out = a.game.step(g.state, joint, &mut PyRandom::from_int(0));
    let other = a.trees[1].child(&a.game, g.other, action as u8, out.obs[RUNNER]);
    (Grain { state: out.to, other }, out.done)
}

/// First counts and values of the runner's actions: by hand at four histories; then at every history of up to three moves that has none yet,
/// for both goals and with distances worked out a second time; and the same after a real step, from where the steps are counted anew.
fn first_values_only_in_reach() -> Check {
    ensure([17usize, 25, 9, 26, 24, 56].map(|c| moves_to(56)[c]) == [6, 5, 7, 6, 6, 0] && moves_to(23)[17] == 10, || "distances by hand".into())?;
    // At 17 the goal is seven moves away over 9 in the north, five over 25 in the south; a wall counts as the cell itself and two more. The
    // weights are 1 - (moves - least) / (most - least) = 1 - (moves - 5) / 3. N_init is 10 times the weight without its fraction, V_init is
    // 90 - 228 (1 - weight). At 25, reached from 17, the way back counts as a wall: 7 moves in the north, 4 in the south, 6 east and west.
    let nothing: [(u32, f64); 4] = [(0, 0.0); 4];
    for reading in [P, Q] {
        for (horizon, action, want) in [
            (6, None, [(3, -62.0), (10, 90.0), (0, -138.0), (0, -138.0)]),
            (6, Some(1), [(0, -138.0), (10, 90.0), (3, -62.0), (3, -62.0)]),
            // A bump against the wall in the west: still six moves, but five steps left.
            (6, Some(3), nothing),
            (5, None, nothing),
        ] {
            let mut a = agent(NEAR, reading, 2, 50, horizon, 67);
            let g = start_with(&mut a, 56);
            let g = match action {
                Some(action) => one_on(&mut a, g, action).0,
                None => g,
            };
            a.expand(1, g.other);
            let got = [0usize, 1, 2, 3].map(|x| a.trees[1].action(g.other, x));
            let same = got.iter().zip(&want).all(|(g, w)| g.0 == w.0 && (g.1 - w.1).abs() < 1e-9);
            ensure(same, || format!("{reading}, H = {horizon}, move {action:?}: {got:?}, by hand {want:?}"))?;
        }
    }
    let physics = make_physics(NEAR)?;
    for reading in [P, Q] {
        for real in [false, true] {
            // After a real step to 25 the goal at 56 is five moves away, and five steps are left again.
            let horizon = if real { 5 } else { 6 };
            let mut a = agent(NEAR, reading, 2, 150, horizon, 71);
            let mut line = vec![start_with(&mut a, 56), start_with(&mut a, 23)];
            if real {
                a.search();
                let (action, obs) = history_step(&physics, &mut a);
                a.update(action, obs);
                let root = a.root;
                line = a.grains(0, root, 0).into_iter().map(|g| (g.other, g)).collect::<BTreeMap<u32, Grain>>().into_values().collect();
            }
            let (mut equal, mut one_more) = (0, 0);
            for simulated in 0..4 {
                let mut next = vec![];
                for g in line {
                    let n = a.trees[1].nodes[g.other as usize];
                    let cell = (g.state & 63) as i64;
                    ensure(a.game.walk(RUNNER, n.tag).unwrap().0 == cell, || format!("{reading}: the history gives another cell than {cell}"))?;
                    if n.block == NONE {
                        let (far, left) = (moves_to(goal_in(g.state) as i64)[cell as usize], horizon as i64 - simulated);
                        a.expand(1, g.other);
                        let got = [0usize, 1, 2, 3].map(|x| a.trees[1].action(g.other, x));
                        let known = a.game.known(RUNNER, n.tag, n.obs).unwrap();
                        let want = if far <= left { [0usize, 1, 2, 3].map(|x| (known[x].1, known[x].0)) } else { nothing };
                        ensure(got == want, || format!("{reading}, real step {real}: {got:?} at cell {cell}, {far} moves from the goal, {left} steps left"))?;
                        equal += (far == left) as usize;
                        one_more += (far == left + 1) as usize;
                    }
                    for action in 0..4 {
                        let (on, over) = one_on(&mut a, g, action);
                        if !over {
                            next.push(on);
                        }
                    }
                }
                line = next;
            }
            ensure(equal > 0 && one_more > 0, || format!("{reading}, real step {real}: {equal} histories at the limit, {one_more} one move beyond"))?;
        }
    }
    Ok(())
}

/// Where the runner stands in a state and how it came there.
fn runner_at(state: u32) -> (u32, Cell) {
    (state & 63 | (state >> 12 & 3) << 6, (0, 0, 0))
}

/// The law of the runner's last cell after a rollout of so many steps, by enumeration: the chaser moves at random; the runner by the
/// shortest-path law from its true cell where its goal lies within the steps that are left, at random elsewhere.
fn rollout_law(game: &mut Game, state: u32, before: i64, steps: i64) -> BTreeMap<(u32, Cell), f64> {
    let far = moves_to(goal_in(state) as i64);
    let mut rng = PyRandom::from_int(0);
    let mut now: BTreeMap<(u32, i64), f64> = BTreeMap::from([((state, before), 1.0)]);
    let mut last = BTreeMap::new();
    for left in (1..=steps).rev() {
        let mut next = BTreeMap::new();
        for ((state, before), p) in now {
            let cell = (state & 63) as i64;
            let sums = game.shortest(cell, before, state);
            for runner in 0..4 {
                let known = sums[runner] - if runner > 0 { sums[runner - 1] } else { 0.0 };
                let share = if far[cell as usize] <= left { known } else { 0.25 };
                if share <= 0.0 {
                    continue;
                }
                for chaser in 0..4 {
                    let mut joint = [0; 2];
                    (joint[RUNNER], joint[CHASER]) = (runner, chaser);
                    let out = game.step(state, joint, &mut rng);
                    if out.done || left == 1 {
                        *last.entry(runner_at(out.to)).or_insert(0.0) += p * share / 4.0;
                    } else {
                        *next.entry((out.to, cell)).or_insert(0.0) += p * share / 4.0;
                    }
                }
            }
        }
        now = next;
    }
    last
}

/// Rollouts of P and Q in both trees against that law. From the start with six steps left (the goal is six moves away), with five, and for the
/// particle with the other goal; after one move, five moves from the goal, with four, five and six steps left. With six left the rule has to
/// be asked again after a step to the side: six moves are then needed and five are left.
fn rollouts_ask_at_each_step() -> Check {
    for reading in [P, Q] {
        let mut a = agent(NEAR, reading, 2, 50, 6, 61);
        let (near, other_goal) = (start_with(&mut a, 56), start_with(&mut a, 23));
        let later = one_on(&mut a, near, 1).0;
        for (g, before, steps) in [(near, -1, 6), (near, -1, 5), (other_goal, -1, 6), (later, 17, 4), (later, 17, 5), (later, 17, 6)] {
            let law = rollout_law(&mut a.game, g.state, before, steps);
            for k in 0..2 {
                let (node, from) = if k == 0 { (a.root, g) } else { (g.other, Grain { state: g.state, other: NONE }) };
                let mut seen = vec![];
                for _ in 0..4000 {
                    a.rewards.clear();
                    seen.push(runner_at(a.rollout(k, node, from, (6 - steps) as usize)));
                }
                follows(&seen, &law).map_err(|e| format!("{reading}, tree {k}, goal {}, {steps} steps left: {e}", goal_in(g.state)))?;
            }
        }
    }
    Ok(())
}

/// Decisions and values of two readings along the same histories of the top agent, compared bit for bit.
fn alike(domain: &str, one: &str, two: &str, level: usize, horizon: usize, steps: usize, seed: i64) -> Result<bool, String> {
    let physics = make_physics(domain)?;
    let pursuit = domain.starts_with("pex-");
    // The first entry of a history of Pursuit-Evasion is the briefing.
    let line = history(&physics, steps + pursuit as usize, seed);
    let mut found = vec![];
    for text in [one, two] {
        let mut a = Nested::new(Points::parse(text)?, game_of(&physics), if pursuit { CHASER } else { 0 }, level, 300, horizon, GAMMA, seed)?;
        let mut line = line.iter().map(|&(x, o)| (x, if pursuit { chaser_observation(&physics.obs_value(o)) } else { o }));
        a.begin(if pursuit { line.next().unwrap().1 } else { NULL_OBS });
        let mut out = vec![(a.search(), a.values())];
        for (x, o) in line {
            a.update(x, o);
            out.push((a.search(), a.values()));
        }
        found.push(out);
    }
    Ok(found[0] == found[1])
}

/// `know=reach` is bit for bit the same as no knowledge in tiger, in UAV, and in Pursuit-Evasion while no goal can be reached (from cell 3 the
/// nearest is ten moves away; four steps ahead, three real steps). Where one can be reached it differs from both, no knowledge and knowledge
/// everywhere, so the comparison can fail.
fn same_where_no_goal_is_in_reach() -> Check {
    ensure(moves_to(56)[3] == 10 && moves_to(59)[3] == 11, || "distances from cell 3".into())?;
    let p = |know: &str| format!("paper,c=100,know={know}");
    let q = |know: &str, domain: &str| format!("code,{}know={know},count=fill,streams=one", if domain == UAV { "ended=token," } else { "" });
    ensure(p("reach") == P && q("reach", TIGER) == Q && q("reach", UAV) == Q_UAV, || "other readings than P and Q".into())?;
    for seed in 0..3 {
        for (domain, level, horizon) in [(TIGER, 2, 3), (TIGER, 3, 2), (UAV, 2, 3), (PURSUIT, 2, 4)] {
            ensure(alike(domain, P, &p("none"), level, horizon, 3, seed)?, || format!("P, {domain}, level {level}, seed {seed}: not as without knowledge"))?;
            ensure(alike(domain, &q("reach", domain), &q("none", domain), level, horizon, 3, seed)?, || format!("Q, {domain}, level {level}, seed {seed}: not as without knowledge"))?;
        }
    }
    for (one, two) in [(P.to_string(), p("none")), (P.to_string(), p("right")), (Q.to_string(), q("none", NEAR)), (Q.to_string(), q("right", NEAR))] {
        ensure(!alike(NEAR, &one, &two, 2, 6, 1, 3)?, || format!("{one} and {two} are the same with a goal in reach"))?;
    }
    Ok(())
}

/// F1, for P and Q: the runner's cell by its own history is its true cell, at every particle of every history. Q goes on with finished episodes
/// (F4), where a caught runner stays though its history has it move; so they are dropped here.
fn cell_by_its_own_history() -> Check {
    let physics = make_physics(NEAR)?;
    for reading in [P.to_string(), format!("{Q},ended=drop,misfit=back")] {
        let mut a = agent(NEAR, &reading, 2, 1000, 6, 79);
        let mut moved = 0;
        for step in 0..3 {
            if step > 0 {
                let (action, obs) = history_step(&physics, &mut a);
                a.update(action, obs);
            }
            a.search();
            for k in 0..2 {
                for n in 1..a.trees[k].nodes.len() as u32 {
                    for g in a.grains(k, n, 5) {
                        let tag = if k == 0 { a.trees[1].nodes[g.other as usize].tag } else { a.trees[1].nodes[n as usize].tag };
                        let cell = a.game.walk(RUNNER, tag).unwrap().0;
                        ensure(cell == (g.state & 63) as i64, || format!("{reading}, tree {k}, step {step}: {cell} by the history, {} in the state", g.state & 63))?;
                        moved += (cell != 17) as usize;
                    }
                }
            }
        }
        ensure(moved > 1000, || format!("{reading}: only {moved} particles away from the start"))?;
    }
    Ok(())
}

/// F2, for Q: after a real step each history with X > 0 holds ceil((M + K) X) particles, or as many as it had if these were more; every other
/// one as many as before. X by Eq. 1, computed here a second time. By hand: with M = 16 and K = 1 the new root, X = 1, holds 17.
fn filled_up_once() -> Check {
    for (domain, reading, sims) in [(TIGER, Q, 16), (TIGER, Q, 800), (UAV, Q_UAV, 800), (PURSUIT, Q, 800), (NEAR, Q, 250)] {
        let mut a = agent(domain, reading, 2, sims, 3, 11);
        let full = (sims + sims.div_ceil(16)) as f64;
        let mut some = 0;
        for step in 0..3 {
            a.search();
            let sizes: Vec<Vec<u32>> = a.trees.iter().map(|t| t.nodes.iter().map(|n| n.size).collect()).collect();
            // Action 0 and what the particles saw most often after it, but no end of the episode.
            let next = a.trees[0].nodes.iter().filter(|n| n.parent == a.root && n.action == 0 && n.obs != ENDED_OBS).max_by_key(|n| (n.size, n.obs));
            let obs = next.ok_or("action 0 was never tried")?.obs;
            a.update(0, obs);
            let len = a.trees[0].nodes[a.root as usize].len;
            let root = a.trees[0].nodes[a.root as usize].size;
            ensure(sims != 16 || step > 0 || root == 17, || format!("{root} particles at the root, 17 by hand"))?;
            let mut x: BTreeMap<u32, f64> = BTreeMap::from([(a.root, 1.0)]);
            for k in 0..2 {
                for n in 1..a.trees[k].nodes.len() {
                    let node = a.trees[k].nodes[n];
                    let before = sizes[k].get(n).copied().unwrap_or(0);
                    // A sum of shares can miss a whole number by a rounding error, to either side.
                    let right = match x.get(&(n as u32)) {
                        Some(&x) => [-1e-9, 1e-9].map(|e| ((x * full + e).ceil() as u32).max(before)).contains(&node.size),
                        // The nodes two steps back are cleared by the public code's `_prune`.
                        None if len >= 4 && node.len == len - 2 => node.size == 0,
                        None => node.size == before,
                    };
                    some += (x.contains_key(&(n as u32)) && before > 0 && node.size > before) as usize;
                    ensure(right, || format!("{domain}, M = {sims}, tree {k}, step {step}, node {n}: {} particles, {before} before, X {:?}", node.size, x.get(&(n as u32))))?;
                }
                let mut next = BTreeMap::new();
                for (&n, &p) in &x {
                    let list = a.grains(k, n, 0);
                    for g in &list {
                        *next.entry(g.other).or_insert(0.0) += p / list.len() as f64;
                    }
                }
                x = next;
            }
        }
        ensure(some > 0, || format!("{domain}, M = {sims}: no history had some particles and got more"))?;
    }
    Ok(())
}

/// F5, for P: a history has all of its actions or none. One that only the tree above has met has none, so its first own visit gives it all of
/// them and a rollout.
fn all_actions_or_none() -> Check {
    for (domain, level) in [(TIGER, 3), (UAV, 2), (NEAR, 2)] {
        let physics = make_physics(domain)?;
        let mut a = agent(domain, P, level, 400, 4, 73);
        for step in 0..3 {
            if step > 0 {
                let (action, obs) = history_step(&physics, &mut a);
                a.update(action, obs);
            }
            a.search();
            let mut bare = 0;
            for (k, tree) in a.trees.iter().enumerate() {
                for n in tree.nodes.iter().skip(1) {
                    let count = (n.order & 15) as usize;
                    let right = if n.block == NONE { 0 } else { tree.actions };
                    ensure(count == right, || format!("{domain}, tree {k}, step {step}: a history with {count} of {} actions", tree.actions))?;
                    bare += (k > 0 && n.block == NONE) as usize;
                }
            }
            ensure(bare > 0, || format!("{domain}, step {step}: the trees above met no new history"))?;
        }
    }
    Ok(())
}

/// O1, for P and Q: tree and game draw from one stream. For many seeds, one rollout step from a drawn state of tiger: the first state, the next
/// one and the reward follow their exact law. With two streams of the same start one number would give a move and the new place of the tiger.
fn one_stream() -> Check {
    for (domain, reading) in [(TIGER, P), (TIGER, Q), (UAV, P), (UAV, Q_UAV), (PURSUIT, P), (PURSUIT, Q)] {
        ensure(agent(domain, reading, 2, 20, 3, 1).game_rng.is_none(), || format!("{domain}, {reading}: the game has a stream of its own"))?;
    }
    let cell = |from: u32, to: u32, r: f64| -> (u32, Cell) { (to, (from, 0, (r * 8.0) as i64 as u32)) };
    let mut a = agent(TIGER, P, 2, 1, 3, 0);
    let root = a.root;
    let mut law: BTreeMap<(u32, Cell), f64> = BTreeMap::new();
    for (g, p) in prior(&mut a, 0, root) {
        for joint in (0..9).map(|x| [x / 3, x % 3]) {
            for (out, q) in outcomes(&mut a.game, g.state, joint) {
                *law.entry(cell(g.state, out.to, out.r[0])).or_insert(0.0) += p * q / 9.0;
            }
        }
    }
    for reading in [P, Q] {
        let mut seen = vec![];
        for seed in 0..2000 {
            let mut a = agent(TIGER, reading, 2, 1, 3, seed);
            let root = a.root;
            let g = a.draw(0, root);
            a.rewards.clear();
            let last = a.rollout(0, root, g, 2);
            seen.push(cell(g.state & !MISFIT, last, a.rewards[0]));
        }
        follows(&seen, &law).map_err(|e| format!("{reading}: {e}"))?;
    }
    Ok(())
}

// ---------------------------------------------------------------- the measuring program

/// The measuring program on beliefs that are known: when the tree below holds the exact policy, many new particles give the exact belief,
/// so every distance is small; a half-and-half law against a certain one is 0.5 away.
fn distances_of_known_beliefs() -> Check {
    let a = BTreeMap::from([("x", 0.5), ("y", 0.5)]);
    let b = BTreeMap::from([("y", 1.0)]);
    ensure(variation(&a, &b) == 0.5 && variation(&b, &a) == 0.5 && variation(&a, &a) == 0.0, || "variation".into())?;
    // 20,000 particles in each of hundreds of nodes would fill the memory; other checks find this mistake.
    if planted(4) {
        return Ok(());
    }
    for (domain, horizon, steps) in [("tiger-g80-c80", 2, 2), ("uav-u75-t70", 2, 2), ("pex-r9-c28-g56+59+54-h1", 3, 4)] {
        let words: Vec<String> = format!("--domain {domain} --level 2 --horizon {horizon} --seed 7480600003 --steps {steps} --no-limits").split(' ').map(str::to_string).collect();
        let row = crate::made::made(&crate::run::Args::parse(&words))?;
        ensure(!row.contains_key("ended"), || format!("{domain}: another seed is needed"))?;
        belief::reset();
        let problem = crate::run::Problem::from_json(row)?;
        let game = game_of(&problem.physics);
        let ego = if matches!(game, Game::Pursuit(_)) { CHASER } else { 0 };
        let mut a = Nested::new(Points::parse("paper,c=100,k=1")?, game, ego, 2, 20_000, horizon, GAMMA, 47)?;
        let (first, later) = history_of(&problem);
        a.begin(first);
        for step in 0..=later.len() {
            if step > 0 {
                a.update(later[step - 1].0, later[step - 1].1);
            }
            // The softmax of these counts is the exact policy, but for e^-70.
            let mut mind = Mind::new(&problem.physics, horizon);
            let histories: std::collections::BTreeSet<u32> = a.grains(0, a.root, 5_000).iter().map(|g| g.other).collect();
            for h in histories {
                let model = mind.at(&a, h)?.ok_or("an impossible history")?;
                let policy = belief::action_distribution(&mut mind.bank, &model).map_err(|e| e.to_string())?;
                let tree = &mut a.trees[1];
                (0..tree.actions).for_each(|x| tree.add_action(h, x));
                let at = tree.nodes[h as usize].block as usize * tree.actions;
                policy.iter().for_each(|&(x, _)| tree.tried[at + x] = 10_000);
                tree.nodes[h as usize].visits = 10_000 * policy.len() as u32;
            }
        }
        let found = distance(&problem, &mut a)?;
        let value = |name: &str| found[name].as_f64().unwrap();
        ensure(value("known") > 0.999 && value("law") < 1e-9 && value("impossible") == 0.0, || format!("{domain}: {found:?}"))?;
        // Noise of 20,000 draws: over at most 50 pairs; over some 250 histories below with up to 9 states each, about 0.1.
        for (name, most) in [("state", 0.02), ("pair", 0.04), ("below", 0.12)] {
            ensure(value(name) < most, || format!("{domain}: {name} in {found:?}"))?;
        }
        if ego != CHASER {
            continue;
        }
        // A quarter of the particles gets a history of the runner in which its goal changes: it cannot happen.
        let list = a.trees[0].belief(a.root).clone();
        let changed = list.len() / 4;
        let mut quarter = 0.0;
        for (k, g) in list.iter().enumerate().take(changed) {
            let node = a.trees[1].nodes[g.other as usize];
            let goal = if node.obs >> 6 & 63 == 56 { 59 } else { 56 };
            let other = a.trees[1].child(&a.game, node.parent, node.action, node.obs & 63 | goal << 6);
            a.trees[0].belief(a.root)[k].other = other;
            quarter += 1.0 / list.len() as f64;
        }
        let again = distance(&problem, &mut a)?;
        let value = |name: &str| again[name].as_f64().unwrap();
        ensure((value("impossible") - quarter).abs() < 1e-9 && again["state"] == found["state"] && value("law") < 1e-9, || format!("{domain}: {again:?}"))?;
        for (name, most) in [("pair", 0.04), ("below", 0.12)] {
            ensure(value(name) > quarter - 0.01 && value(name) < quarter + most, || format!("{domain}: {name} in {again:?}, impossible {quarter}"))?;
        }
    }
    // The version that keeps particles whose episode is over has such histories; without them it has none.
    for (reading, some) in [("code,know=stale", true), ("code,know=stale,ended=drop,misfit=back", false)] {
        let mut most: f64 = 0.0;
        for seed in 0..12 {
            let words: Vec<String> = format!("--domain pex-r55-c37-g54+56-h1 --level 2 --horizon 4 --seed {} --steps 3 --no-limits", 7_480_600_003_i64 + seed).split(' ').map(str::to_string).collect();
            let row = crate::made::made(&crate::run::Args::parse(&words))?;
            if row.contains_key("ended") {
                continue;
            }
            belief::reset();
            let problem = crate::run::Problem::from_json(row)?;
            let mut a = Nested::new(Points::parse(reading)?, game_of(&problem.physics), CHASER, 2, 250, 4, GAMMA, 53 + seed)?;
            let (first, later) = history_of(&problem);
            a.begin(first);
            a.search();
            for (action, obs) in later {
                a.update(action, obs);
                a.search();
            }
            let found = distance(&problem, &mut a)?;
            let value = |name: &str| found[name].as_f64().unwrap();
            ensure(value("pair") >= value("impossible") - 1e-9 && value("below") >= value("impossible") - 1e-9, || format!("{reading}: {found:?}"))?;
            most = crate::num::max(most, value("impossible"));
        }
        ensure(some == (most > 0.0), || format!("{reading}: up to {most} impossible"))?;
    }
    Ok(())
}

const CHECKS: &[(&str, fn() -> Check)] = &[
    ("same_as_old", same_as_old),
    ("particles_follow_the_exact_law", particles_follow_the_exact_law),
    ("from_further_back", from_further_back),
    ("nothing_takes_the_place_of_a_particle", nothing_takes_the_place_of_a_particle),
    ("missing_particles_are_counted", missing_particles_are_counted),
    ("as_many_as_the_paper_says", as_many_as_the_paper_says),
    ("no_impossible_particle", no_impossible_particle),
    ("pruning_changes_nothing", pruning_changes_nothing),
    ("returns_and_steps", returns_and_steps),
    ("values_of_one_tree", values_of_one_tree),
    ("softmax_by_its_formula", softmax_by_its_formula),
    ("choices_see_completed_visits", choices_see_completed_visits),
    ("start_without_actions", start_without_actions),
    ("no_action_comes_first", no_action_comes_first),
    ("knowledge_of_the_runner", knowledge_of_the_runner),
    ("fresh_statistics", fresh_statistics),
    ("pursuit_steps", pursuit_steps),
    ("first_values_only_in_reach", first_values_only_in_reach),
    ("rollouts_ask_at_each_step", rollouts_ask_at_each_step),
    ("same_where_no_goal_is_in_reach", same_where_no_goal_is_in_reach),
    ("cell_by_its_own_history", cell_by_its_own_history),
    ("filled_up_once", filled_up_once),
    ("all_actions_or_none", all_actions_or_none),
    ("one_stream", one_stream),
    ("distances_of_known_beliefs", distances_of_known_beliefs),
];

const MISTAKES: &[(u32, &str)] = &[
    (1, "the refill accepts particles that contradict the observation"),
    (2, "the refill accepts particles whose episode is over"),
    (3, "the refill draws the other agent with the root of the visits"),
    (4, "K new particles for every node, whatever its weight"),
    (5, "the softmax divides by N instead of its root"),
    (6, "untried actions in the order of the list"),
    (7, "no discount"),
    (8, "simulations one step too long"),
    (9, "the other agent's law from its history one step ago"),
    (10, "pruning does not rename the references of the tree above"),
    (11, "every history of the tree below has the same weight"),
    (12, "rollouts start from the runner's first cell"),
    (13, "initial counts do not enter N(h)"),
    (14, "ended particles are kept in the search"),
    (15, "weights from before the refill"),
    (18, "rewards of the other agent"),
    (19, "the constant of the other agent"),
    (20, "distances: the other agent's exact belief without its actions"),
    (21, "distances: the directions of runner and chaser exchanged"),
    (22, "distances: the sum of differences not halved"),
    (23, "distances: the law of the history one step before"),
    (24, "distances: lower nodes without their weights"),
    (25, "distances: shares of the wrong total"),
    (26, "pruning forgets the nodes that carry only a mark"),
    (27, "distances: impossible histories do not count in the pairs"),
    (28, "distances: impossible histories do not count below"),
    (29, "know=reach: a goal exactly as far as the steps left does not count"),
    (30, "know=reach: first values count the steps from the start of the game"),
    (31, "know=reach: rollouts always use the knowledge"),
    (32, "know=reach: first values always use the knowledge"),
    (33, "know=reach: the first goal of the game is asked, not the particle's own"),
    (34, "know=reach: a rollout goes on with the number of steps left at its start"),
    (35, "F1: the runner's cell moves twice in each step of a rollout"),
    (36, "F2: the particles that are there are subtracted twice"),
    (37, "O1: tree and game draw from two streams with the same start"),
    (38, "F5: a history that the tree above has met gets one action"),
    (39, "episode: the words are not read, the choices of the public code are played"),
    (40, "an old flag beside the words is passed over (--intmcp-uct-c)"),
    (41, "cpu_seconds holds all searches, not the last alone"),
    (42, "history_cpu_seconds holds the last search too"),
    (43, "total_cpu_seconds holds what only measures"),
    (44, "forced_share: a particle whose earlier history contradicts the real one is not counted"),
    (45, "--intmcp-variant nested,WORDS plays other words"),
    (46, "cpu_seconds at the start of an episode is without the first belief"),
    (47, "episode: one more field in the rows of its steps"),
    (48, "episode: one more field in the file"),
    (49, "P: at the end of the refill the other agent acts by equal chances"),
    (50, "P: a particle that was not checked takes the place of a lost belief"),
    (51, "P: the row does not say how many particles are missing"),
    (52, "episode: a lost belief is an error of the program, not an end of the game"),
    (53, "range: a lost belief is passed over"),
    (54, "P: a history counts its visit before the next choice"),
    (55, "P: the starting history gets its actions before the simulation, and no rollout"),
];

fn checks() -> impl Iterator<Item = &'static (&'static str, fn() -> Check)> {
    CHECKS.iter().chain(crate::nested_run::tests::CHECKS)
}

fn failures() -> Vec<(&'static str, String)> {
    let run = |check: fn() -> Check| match std::panic::catch_unwind(check) {
        Ok(result) => result,
        Err(panic) => Err(format!("panic: {}", panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())),
    };
    checks().filter_map(|&(name, check)| run(check).err().map(|e| (name, e))).collect()
}

#[test]
fn all_checks_pass() {
    let failures = failures();
    assert!(failures.is_empty(), "{failures:#?}");
    println!("{} checks pass", checks().count());
}

#[test]
fn every_planted_mistake_is_found() {
    std::panic::set_hook(Box::new(|_| {}));
    // A check that fails without a mistake finds nothing.
    let already = failures();
    assert!(already.is_empty(), "{already:#?}");
    let mut found = 0;
    for &(number, text) in MISTAKES {
        FAULT.with(|f| f.set(number));
        let failures = failures();
        FAULT.with(|f| f.set(0));
        found += !failures.is_empty() as usize;
        println!("{number:>2} {text}: found by {}", failures.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(", "));
        for (name, e) in &failures {
            println!("      {name}: {}", e.chars().take(160).collect::<String>());
        }
    }
    println!("{found} of {} planted mistakes found", MISTAKES.len());
    assert_eq!(found, MISTAKES.len());
}
