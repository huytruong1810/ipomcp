//! `ipomcp density`: decisions of an agent i that believes in a density over infinitely many models of the other one (`cells.rs`).
//!
//! - `ipomcp density make FOLDER --domain NAME --corners K --steps T --count N [--from SEED]` writes problems. Agent i holds the domain's own
//!   belief over physical states. It knows that j knows its own place, and believes that j's belief about i's place is a mixture of K places,
//!   the true one and those nearest to it, every mixture equally likely; in the tiger problem, of the two places of the tiger. The steps so
//!   far are drawn: j is drawn from the density and acts optimally, i's actions are random among those that cannot end the episode. The first
//!   N different histories in the order of the seeds are kept.
//! - `ipomcp density FILE.json ... [--out FILE.jsonl]` decides them from the start of the game with models of the past left open. An action is
//!   returned once its loss is proven to be at most 1e-6 of the largest return that i can have. `--limit N`: a decision is given up at N products.
//!   `--settle`: the control, every cell is cut and solved until no part above 1e-7 of the prior is open.
//!   `--points N`: the density is replaced by N single models for each of its parts, drawn anew for each of the numbers `--draw FIRST-LAST`; with
//!   `--even` they lie evenly, all moved by one draw. `--grid M`: they are the points of a grid with M steps between two corners. `--mean`: the one in
//!   the middle takes the place of all. `--noise`: no model at all. Agent i is itself of level 1 and holds every action of the other agent for equally
//!   likely in every step.
//!   `--values`: how much worse the other actions are, up to `--width` (1e-4) of the largest return, from a search of its own with a limit of its own
//!   (`worse`). `--map`: what is known about the first actions of the other agent, to be drawn.
//!   `--unknown P`: with probability P the other agent is one of which nothing is known. It may do anything, now and later, whatever its goals
//!   and however deep it reasons. An action is proven if it is best whatever that agent does. Without a proof the search ends when nothing more
//!   is to be learned about the other models.
//!   `--threshold C`: another choice of the next work, by probability alone. Every part of the density that the plans of the two best actions meet
//!   with at least the probability p is worked on, until what it does is known or its pieces are less likely than p; then p falls to the largest
//!   probability of an open part, divided by C. A part that makes no difference to the two plans is passed over; with `--every` it is not.
//!   `--at-once`: where the weights of aims are unknown, the other agent's problem is solved for all of them at once (`cells/fronts.rs`), and with
//!   `--vectors K` the last K steps for all beliefs with the same places as well.
//!   `--joined`: the search of `joined.rs`, in which solved models that act alike are one. It solves models by the falling probability of `--threshold C
//!   [--every]` (4 if none is given), or with `--settle` every model that it meets. Models are joined from `--joined-steps J` (3) steps to go on, where at least
//!   `--joined-least M` (2) of them meet. With `--settle`, `--joined-open all|widest|cheapest` says which histories go on in a round (`Opening`). With
//!   `--earliest` only those of the likely models are solved in a round that the two plans meet first, with `--leader-first` those of the rival's plan only if
//!   the leader's plan has none.
//! - Whole games: `density/whole.rs`.
//!
//! "Solved" counts the beliefs at which the other agent's problem was solved, for every first action. No clock is read.

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::rc::Rc;

use rustc_hash::FxHashMap;
use serde_json::{json, Map, Value as J};

use super::aims::{self, Aims};
use super::cells::{vertex, Given, Place};
use super::guards::{above, times};
use super::joined::{Joined, Rule, Shape};
use super::tree::Fall;
use super::{bits, undecided, Atom, Cap, Config, Item, Kind, Minds, Tree};
use crate::belief::Error;
use crate::num::{argmin, max, min};
use crate::physics::Physics;
use crate::pyval::V;
use crate::rng::PyRandom;
use crate::run::{Args, GAMMA};

pub mod whole;

/// The loss up to which an action counts as best, as a part of the largest return that i can have. Two equally good actions could not be told
/// apart at the tolerance of the single models, since cells that are too small to be cut stay open.
pub const LOSS: f64 = 1e-6;
pub const IMPOSSIBLE: &str = "what the agent has seen is impossible with these models";

/// (state, probability), sorted by state.
type Support = Vec<(u32, f64)>;

/// Models of j that are equally likely for each of these states: every mixture of the corners.
pub struct Family {
    pub prior: Support,
    pub corners: Vec<Support>,
}

pub struct Problem {
    pub name: String,
    pub physics: Rc<dyn Physics>,
    pub horizon: usize,
    pub families: Vec<Family>,
    pub history: Vec<(usize, u32)>,
    /// The part of i's belief that goes to an agent of which nothing is known.
    pub unknown: f64,
}

fn text(value: &V) -> String {
    serde_json::to_string(&value.to_json()).expect("a value")
}

/// Every state that can be reached, by its text.
fn states(physics: &dyn Physics) -> FxHashMap<String, u32> {
    let mut found: Vec<u32> = aims_of(physics).map_or_else(|| physics.initial().iter().map(|x| x.0).collect(), Aims::starts);
    let mut out: FxHashMap<String, u32> = found.iter().map(|&s| (text(&physics.state_value(s)), s)).collect();
    while let Some(s) = found.pop() {
        if physics.terminal(s) {
            continue;
        }
        for a in 0..physics.n_actions(0) {
            for b in 0..physics.n_actions(1) {
                for next in physics.transition(s, [a, b]).iter().filter(|t| t.p > 0.0) {
                    if out.insert(text(&physics.state_value(next.to)), next.to).is_none() {
                        found.push(next.to);
                    }
                }
            }
        }
    }
    out
}

fn aims_of(physics: &dyn Physics) -> Option<&Aims> {
    physics.as_any().downcast_ref()
}

/// The horizon of the study's decisions in this domain.
fn horizon(name: &str) -> usize {
    match name.split('-').next() {
        Some("rc") => 9,
        Some("pe") => 6,
        _ => 3,
    }
}

/// i's belief at the start (see above).
pub fn families(physics: &dyn Physics, name: &str, k: usize) -> Result<Vec<Family>, String> {
    if let Some(aims) = aims_of(physics) {
        if k != aims.count() {
            return Err(format!("{name}: a corner for each aim"));
        }
        let family = |prior: Support| Family { corners: (0..k).map(|k| mixture(&[prior.iter().map(|&(s, p)| (aims.with(s, k), p)).collect()], &[1.0])).collect(), prior };
        let start: Support = physics.initial().to_vec();
        // j knows both places at the start, but not that of the tiger.
        return Ok(if name.starts_with("tiger") { vec![family(start)] } else { start.into_iter().map(|x| family(vec![x])).collect() });
    }
    if name.starts_with("tiger") {
        let prior: Support = physics.initial().to_vec();
        let corners: Vec<Support> = prior.iter().map(|x| vec![(x.0, 1.0)]).collect();
        return if k == corners.len() { Ok(vec![Family { prior, corners }]) } else { Err("the tiger has two places".into()) };
    }
    let all = states(physics);
    let pair = |s: u32| match physics.state_value(s).to_json() {
        J::Array(v) if v.len() == 2 => Ok((v[0].clone(), v[1].clone())),
        _ => Err(format!("{name}: a state is no pair of places")),
    };
    let mut out = Vec::new();
    for &(s, w) in physics.initial().iter() {
        let (own, other) = pair(s)?;
        let at = |place: &J| all.get(&json!([place, other]).to_string()).copied().filter(|&s| !physics.terminal(s));
        // i's places by the number of moves from the true one, then by their text.
        let mut places = vec![own.clone()];
        let mut front = vec![own];
        while places.len() < k && !front.is_empty() {
            let mut next: Vec<J> = Vec::new();
            for place in &front {
                let Some(from) = at(place) else { continue };
                for a in 0..physics.n_actions(0) {
                    for b in 0..physics.n_actions(1) {
                        for t in physics.transition(from, [a, b]).iter() {
                            next.push(pair(t.to)?.0);
                        }
                    }
                }
            }
            next.sort_by_key(|x| x.to_string());
            next.dedup();
            next.retain(|x| !places.contains(x) && at(x).is_some());
            places.extend(next.iter().cloned());
            front = next;
        }
        if places.len() < k {
            return Err(format!("{name}: fewer than {k} places"));
        }
        out.push(Family { prior: vec![(s, w)], corners: places[..k].iter().map(|x| vec![(at(x).unwrap(), 1.0)]).collect() });
    }
    Ok(out)
}

pub fn mixture(corners: &[Support], x: &[f64]) -> Support {
    let mut out: Support = corners.iter().zip(x).flat_map(|(c, w)| c.iter().map(move |&(s, p)| (s, w * p))).collect();
    out.sort_by_key(|v| v.0);
    out.dedup_by(|next, last| {
        let same = next.0 == last.0;
        if same {
            last.1 += next.1;
        }
        same
    });
    let total: f64 = out.iter().map(|v| v.1).sum();
    out.iter_mut().for_each(|v| v.1 /= total);
    out
}

/// A point of a simplex with K corners, all equally likely.
pub fn anywhere(rng: &mut PyRandom, k: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..k).map(|_| -(1.0 - rng.random()).ln()).collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|v| v / total).collect()
}

/// The actions and observations of i over `steps` steps. None if the drawn game cannot go on that long.
pub fn play(physics: &Rc<dyn Physics>, horizon: usize, families: &[Family], steps: usize, rng: &mut PyRandom) -> Result<Option<Vec<(usize, u32)>>, Error> {
    let mut minds = Minds::new(physics, horizon, GAMMA, Config::default());
    let weights: Vec<f64> = families.iter().map(|f| f.prior.iter().map(|x| x.1).sum()).collect();
    let family = &families[rng.choices(&weights, 1)[0]];
    let mut state = family.prior[rng.choices(&family.prior.iter().map(|x| x.1).collect::<Vec<_>>(), 1)[0]].0;
    let x = anywhere(rng, family.corners.len());
    let mut model = minds.point_item(1, mixture(&family.corners, &x));
    let mut history = Vec::new();
    for _ in 0..steps {
        minds.close(model)?;
        let best: Vec<usize> = bits(minds.items[model as usize].possible).collect();
        let b = best[rng.choice(best.len())];
        let safe: Vec<usize> = (0..physics.n_actions(0)).filter(|&a| physics.transition(state, [a, b]).iter().all(|t| t.p <= 0.0 || !physics.terminal(t.to))).collect();
        if safe.is_empty() {
            return Ok(None);
        }
        let a = safe[rng.choice(safe.len())];
        let law = physics.transition(state, [a, b]);
        state = law[rng.choices(&law.iter().map(|t| t.p).collect::<Vec<_>>(), 1)[0]].to;
        let seen = [0, 1].map(|k| {
            let law = physics.observe(state, [a, b], k);
            law[rng.choices(&law.iter().map(|o| o.1).collect::<Vec<_>>(), 1)[0]].0
        });
        history.push((a, seen[0]));
        model = minds.advance(model, b, seen[1])?;
    }
    Ok(Some(history))
}

fn to_json(problem: &Problem) -> J {
    let physics = &*problem.physics;
    let support = |x: &Support| x.iter().map(|&(s, p)| json!([physics.state_value(s).to_json(), p])).collect::<Vec<J>>();
    let families: Vec<J> = problem.families.iter().map(|f| json!({"prior": support(&f.prior), "corners": f.corners.iter().map(support).collect::<Vec<_>>()})).collect();
    let history: Vec<J> = problem.history.iter().map(|&(a, o)| json!([physics.action_name(0, a), physics.obs_value(o).to_json()])).collect();
    json!({"domain": problem.name, "level": 2, "horizon": problem.horizon, "families": families, "history": history})
}

fn from_json(json: &J) -> Result<Problem, String> {
    let name = json["domain"].as_str().ok_or("no domain")?.to_string();
    let physics = aims::physics(&name)?;
    let known = states(&*physics);
    let support = |x: &J| -> Result<Support, String> {
        let mut out = Vec::new();
        for pair in x.as_array().ok_or("no list of states")? {
            let state = text(&V::from_json(&pair[0]));
            out.push((*known.get(&state).ok_or_else(|| format!("{state} is no state of {name}"))?, pair[1].as_f64().ok_or("no probability")?));
        }
        out.sort_by_key(|x| x.0);
        Ok(out)
    };
    let mut families = Vec::new();
    for f in json["families"].as_array().ok_or("no families")? {
        let corners = f["corners"].as_array().ok_or("no corners")?.iter().map(support).collect::<Result<Vec<_>, _>>()?;
        families.push(Family { prior: support(&f["prior"])?, corners });
    }
    let mut history = Vec::new();
    for step in json["history"].as_array().ok_or("no history")? {
        let a = step[0].as_str().and_then(|a| physics.action_index(0, a)).ok_or("an unknown action")?;
        history.push((a, physics.obs_id(&V::from_json(&step[1]))));
    }
    let horizon = json["horizon"].as_u64().ok_or("no horizon")? as usize;
    Ok(Problem { name, physics, horizon, families, history, unknown: 0.0 })
}

/// `density make`.
fn make(args: &Args) -> Result<(), String> {
    let folder = Path::new(args.words.get(1).ok_or("density make FOLDER")?);
    let name = args.get("domain").ok_or("--domain NAME")?;
    let (corners, steps, count) = (args.int("corners", 2) as usize, args.int("steps", 0) as usize, args.int("count", 1) as usize);
    let physics = aims::physics(name)?;
    let horizon = args.int("horizon", horizon(name) as i64) as usize;
    let mut seen = HashSet::new();
    let mut seed = args.int("from", 0);
    // So many seeds in a row without a new history mean that there are no more.
    let mut barren = 0;
    while seen.len() < count && barren < 200 {
        let families = families(&*physics, name, corners)?;
        let mut rng = PyRandom::from_text(&format!("density/{name}/{corners}/{steps}/{seed}"));
        let history = play(&physics, horizon, &families, steps, &mut rng).map_err(|e| e.to_string())?;
        barren += 1;
        if let Some(history) = history.filter(|h| !seen.contains(h)) {
            barren = 0;
            seen.insert(history.clone());
            let problem = Problem { name: name.into(), physics: physics.clone(), horizon, families, history, unknown: 0.0 };
            let path = folder.join(format!("d_{name}_k{corners}_h{horizon}_s{steps}_{seed}.json"));
            std::fs::write(&path, format!("{}\n", to_json(&problem))).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        seed += 1;
    }
    println!("{name}, {corners} corners, {steps} steps: {} problems, seeds up to {}", seen.len(), seed - 1);
    Ok(())
}

/// N places in a simplex with K corners that lie more evenly than drawn ones, all moved by one draw: N steps of equal length between two corners,
/// else the additive recurrence of the generalized golden ratio in K - 1 dimensions, sorted, whose gaps are the parts of the corners.
pub fn evenly(rng: &mut PyRandom, k: usize, points: usize) -> Vec<Vec<f64>> {
    let shift: Vec<f64> = (1..k).map(|_| rng.random()).collect();
    let mut ratio = 2.0_f64;
    (0..100).for_each(|_| ratio = (1.0 + ratio).powf(1.0 / k as f64));
    let step = |d: usize| if k == 2 { 1.0 / points as f64 } else { ratio.powi(-(d as i32 + 1)) };
    let place = |i: usize| {
        let mut at: Vec<f64> = (0..k - 1).map(|d| if k == 2 { (i as f64 + shift[0]) * step(0) } else { (shift[d] + i as f64 * step(d)).fract() }).collect();
        at.sort_by(f64::total_cmp);
        at.push(1.0);
        (0..k).map(|c| at[c] - if c == 0 { 0.0 } else { at[c - 1] }).collect()
    };
    (0..points).map(place).collect()
}

/// All places in a simplex with K corners whose parts are multiples of 1 / STEPS.
pub fn grid(k: usize, steps: usize) -> Vec<Vec<f64>> {
    let mut out = vec![Vec::new()];
    for _ in 1..k {
        out = out.into_iter().flat_map(|x: Vec<usize>| (0..=steps - x.iter().sum::<usize>()).map(move |n| [&x[..], &[n]].concat())).collect();
    }
    let part = |n: usize| n as f64 / steps as f64;
    out.iter().map(|x| x.iter().map(|&n| part(n)).chain([part(steps - x.iter().sum::<usize>())]).collect()).collect()
}

/// Single models instead of a density, the same number for each family.
#[derive(Clone, Copy)]
pub enum Points {
    /// So many, in this draw.
    Drawn(usize, usize),
    /// The same, lying evenly.
    Even(usize, usize),
    /// Those of a grid with so many steps from corner to corner.
    Grid(usize),
    /// The one in the middle.
    Mean,
    /// No model: the other agent is noise, every action of it equally likely in every step.
    Noise,
}

impl Points {
    /// Where the models of family `f` with `k` corners lie.
    pub fn places(self, f: usize, k: usize) -> Vec<Vec<f64>> {
        let rng = |count, draw| PyRandom::from_text(&format!("points/{f}/{count}{}", if draw == 0 { String::new() } else { format!("/{draw}") }));
        match self {
            Points::Drawn(count, draw) => {
                let mut rng = rng(count, draw);
                (0..count).map(|_| anywhere(&mut rng, k)).collect()
            }
            Points::Even(count, draw) => evenly(&mut rng(count, draw), k, count),
            Points::Grid(steps) => grid(k, steps),
            Points::Mean => vec![vec![1.0 / k as f64; k]],
            Points::Noise => unreachable!("noise has no place among the models"),
        }
    }
}

/// The item of all models of a family, or of those in `places` alone, each a simplex whose corners are one.
pub(super) fn whole(minds: &mut Minds, family: &Family, places: Option<Vec<Vec<f64>>>) -> Result<u32, Error> {
    let (n, k) = (minds.side[1].n, family.corners.len());
    family.corners.iter().for_each(|belief| minds.counts.finished(1, belief.len()));
    let given: Given = family.corners.iter().map(|belief| (minds.floor[1].model(belief.clone(), n), 1.0)).collect();
    let simplices = match &places {
        None => vec![((0..k).map(|c| vertex(k, c)).collect(), 1.0)],
        Some(places) => {
            let part = 1.0 / places.len() as f64;
            places.iter().map(|x| (vec![Place::from(x.clone()); k], part)).collect()
        }
    };
    let exact = minds.exact_start(1, &family.corners);
    let item = minds.region(1, given, exact, simplices)?;
    minds.starts(item, exact, k, places.as_deref());
    Ok(item)
}

/// An agent of which nothing is known: every action is possible, now and later, and there is nothing to be worked on.
fn anybody(minds: &mut Minds, agent: usize) -> u32 {
    let possible = (1 << minds.side[agent].n) - 1;
    minds.items.push(Item { agent, level: 1, possible, certain: 0, done: false, version: 0, worked: false, after: None, parts: None, kind: Kind::Set, next: FxHashMap::default() });
    minds.items.len() as u32 - 1
}

/// Agent i's belief at the start of the game: by item its mass over the states.
fn believed(minds: &mut Minds, problem: &Problem, points: Option<Points>) -> Result<Vec<(u32, Support)>, Error> {
    minds.side[0].inputs.start(problem.families.iter().flat_map(|f| f.prior.iter().map(|x| x.1)));
    let mut atoms: Vec<Atom> = Vec::new();
    for (f, family) in problem.families.iter().enumerate() {
        match points {
            Some(Points::Noise) => {
                let item = minds.random[1];
                atoms.extend(family.prior.iter().map(|&(s, w)| (s, item, w)));
            }
            Some(points) if minds.config.at_once => {
                let item = whole(minds, family, Some(points.places(f, family.corners.len())))?;
                atoms.extend(family.prior.iter().map(|&(s, w)| (s, item, w)));
            }
            Some(points) => {
                // These models have no certificate. The commands ask for them only where there are no aims.
                let places = points.places(f, family.corners.len());
                minds.guards.on_bounds += places.len() as u64;
                for x in &places {
                    minds.counts.updates[1] += family.corners.iter().map(|belief| belief.len()).sum::<usize>() as u64;
                    let item = minds.point_item(1, mixture(&family.corners, x));
                    atoms.extend(family.prior.iter().map(|&(s, w)| (s, item, w / places.len() as f64)));
                }
            }
            None => {
                let item = whole(minds, family, None)?;
                atoms.extend(family.prior.iter().map(|&(s, w)| (s, item, w)));
            }
        }
    }
    if problem.unknown > 0.0 {
        atoms.iter_mut().for_each(|x| x.2 *= 1.0 - problem.unknown);
        let item = anybody(minds, 1);
        atoms.extend(problem.families.iter().flat_map(|f| f.prior.iter()).map(|&(s, w)| (s, item, w * problem.unknown)));
    }
    minds.counts.updates[2] += if points.is_some() || problem.unknown > 0.0 { atoms.len() as u64 } else { 0 };
    minds.guards.adds(3 * atoms.len());
    Ok(minds.gathered(2, atoms).1)
}

/// The search for this problem, before its first round.
pub fn begin(minds: &mut Minds, problem: &Problem, points: Option<Points>) -> Result<Tree, Error> {
    let mass = believed(minds, problem, points)?.into_iter().map(|(item, mass)| (problem.history.len(), item, mass)).collect();
    minds.plant_later(0, 2, problem.history.clone(), mass)
}

/// The search with joined models (`joined.rs`) at the start of the game, before agent i's first move.
pub fn begin_joined(minds: &mut Minds, problem: &Problem, points: Option<Points>, rule: Rule, shape: Shape) -> Result<Joined, Error> {
    assert!(problem.unknown == 0.0, "an agent of which nothing is known has no place among joined models");
    let belief = believed(minds, problem, points)?;
    Joined::new(minds, rule, shape, belief)
}

pub fn config(settle: bool) -> Config {
    // The tests of densities ask for the other solver by a name in the environment.
    let vectors = if cfg!(test) { std::env::var("AT_ONCE").ok().and_then(|x| x.parse().ok()) } else { None };
    Config { shared: true, open_past: true, settle_first: settle, eager: true, last: true, alike: true, at_once: vectors.is_some(), vectors: vectors.unwrap_or(0), ..Config::default() }
}

/// The search that the command asks for.
pub fn asked(args: &Args) -> Config {
    let config = config(args.has("settle"));
    Config { at_once: config.at_once || args.has("at-once"), vectors: args.int("vectors", config.vectors as i64) as usize, ..config }
}

/// Works until an action is proven to lose at most `LOSS`, and returns it with what it can lose (see there). Only if the search ends by this test the end is
/// `Ok`. `look` sees every round.
pub fn decide(minds: &mut Minds, t: &mut Tree, start: &[(u32, f64)], mut look: impl FnMut(&mut Minds, &Tree)) -> (usize, f64, Result<(), Error>) {
    let mut end = minds.settle(t).map(|_| minds.freshen(t, true));
    loop {
        let mut refused = false;
        look(minds, t);
        if end.is_err() {
            minds.catch_up(t);
        }
        // The margins that are kept say when to look, those worked out afresh whether it is true.
        let left: Vec<usize> = bits(t.verdict.possible).collect();
        if left.is_empty() || minds.reach(t).1 <= 0.0 {
            // This happens only with single models in the place of the density.
            return (0, f64::INFINITY, Err(Error::Unsupported(IMPOSSIBLE.into())));
        }
        let x = left[argmin(left.iter().map(|&x| loss(minds, t, &t.margin, x))).expect("an action")];
        if end.is_err() || loss(minds, t, &t.margin, x) <= LOSS {
            minds.audit(t, x);
            let proven = loss(minds, t, &t.proven, x);
            if end.is_err() {
                return (x, proven, end);
            }
            if proven <= LOSS {
                let sure = surely(minds, t, start, x);
                if minds.guards.rivals.says(sure <= LOSS, sure, || format!("after {} moves own action {x} can lose {sure:e}, not {proven:e}", t.past.steps.len())) {
                    t.loss = sure;
                    return (x, proven, minds.charged(t.past.steps.len()));
                }
                refused = true;
            }
        }
        // A search that has found what it looks for has no other step to do.
        end = minds.step(t, true, true, None).and_then(|finished| if finished && refused { Err(undecided()) } else { Ok(()) });
    }
}

/// `loss` of own action `x` by the margins that were proven, each less what could be wrong about it then (`Tree::sure`), and with the parts of the density
/// outside the certified cells, which may do the worst in both plans. An action that is out has to be worse than another one by more than that as well. A margin
/// that is no number says nothing, and with a value that is none nobody knows which ones were compared.
fn surely(minds: &mut Minds, t: &Tree, start: &[(u32, f64)], x: usize) -> f64 {
    minds.guards.rivals.work += (2 * t.nodes.iter().map(|node| node.lo.len()).sum::<usize>() + 2 * minds.side[0].others * t.past.waiting().count()) as u64;
    if t.nodes.iter().any(|node| node.lo.iter().chain(&node.up).any(|v| v.is_nan())) {
        return f64::INFINITY;
    }
    let (n, lost, moves) = (minds.side[0].n, minds.lost(start, &t.past.steps), t.past.steps.len());
    let charge = times(4.0 * minds.largest[0], lost);
    let behind = |b: usize| (0..n).any(|x| x != b && t.sure[x * n + b] > charge);
    if (0..n).any(|b| t.verdict.possible >> b & 1 == 0 && !behind(b)) {
        return f64::INFINITY;
    }
    let short = bits(t.verdict.possible).filter(|&b| b != x && t.sure[x * n + b] < charge).fold(0.0, |m, b| max(m, (charge - t.sure[x * n + b]).next_up()));
    minds.losing(short, minds.late_afresh(t, None).0.0, lost, moves)
}

/// Agent i's belief about the states at the start of the game.
pub fn states_at_first(problem: &Problem) -> Support {
    let mut all: Support = problem.families.iter().flat_map(|f| f.prior.iter().copied()).collect();
    all.sort_by_key(|x| x.0);
    all
}

/// What own action `x` can lose at most, by these margins, as a part of the largest return. An action that is out is worse than another one, and nobody works out its margins.
fn loss(minds: &Minds, t: &Tree, margin: &[f64], x: usize) -> f64 {
    // Margins carry the probability of what the agent has seen, which is known up to an interval that may begin at 0.
    let (n, (least, most)) = (minds.side[0].n, minds.reach(t));
    let charge = minds.rounding[0] * most;
    let short = bits(t.verdict.possible).filter(|&b| b != x).fold(0.0, |m, b| max(m, charge - margin[x * n + b]));
    if short > 0.0 { short / least / minds.largest[0] } else { 0.0 }
}

fn points_of(args: &Args, draw: usize) -> Option<Points> {
    if args.has("noise") {
        return Some(Points::Noise);
    }
    match (args.int("points", 0) as usize, args.int("grid", 0) as usize) {
        (0, 0) => args.has("mean").then_some(Points::Mean),
        (0, steps) => Some(Points::Grid(steps)),
        (count, _) if args.has("even") => Some(Points::Even(count, draw)),
        (count, _) => Some(Points::Drawn(count, draw)),
    }
}

/// The decision of the search in `tree.rs`, and what this search alone can tell. The returned action if it is proven.
fn searched(minds: &mut Minds, problem: &Problem, args: &Args, points: Option<Points>, out: &mut Map<String, J>) -> Result<Option<usize>, String> {
    let mut tree = begin(minds, problem, points).map_err(|e| e.to_string())?;
    tree.fall = args.get("threshold").map(|_| Fall::new(args.float("threshold", 0.0), args.has("every")));
    let (leader, loss, end) = decide(minds, &mut tree, &states_at_first(problem), |_, _| {});
    let action = |a: usize| problem.physics.action_name(0, a);
    let names = |set: u32| J::from(bits(set).map(action).collect::<Vec<_>>());
    let (arrived, n) = (tree.arrived, minds.side[0].n);
    // What a search says that did not end by its own test is no result.
    let proven = end.is_ok() && loss <= LOSS;
    let told = |x: J| if proven { x } else { J::Null };
    out.insert("proven".into(), J::from(proven));
    let end = match end {
        Ok(()) => "decision".into(),
        Err(e) if problem.unknown > 0.0 && e.to_string() == undecided().to_string() => "nothing more is to be learned about the models".into(),
        Err(e) => e.to_string(),
    };
    out.insert("end".into(), J::from(end));
    out.insert("returned_action".into(), told(J::from(action(leader))));
    out.insert("loss".into(), told(J::from(loss)));
    out.insert("possible_actions".into(), told(names(tree.verdict.possible)));
    let margin = bits(tree.verdict.possible).filter(|&b| b != leader).map(|b| tree.proven[leader * n + b]).fold(f64::INFINITY, crate::num::min);
    out.insert("margin".into(), told(J::from(margin / minds.reach(&tree).1)));
    out.insert("guards".into(), minds.guarded(if proven { tree.loss } else { f64::INFINITY }));
    // The part whose cells or models are still open: of the mass that has come to a history, and of the mass of the past.
    let waits = |item: u32, mass: &[(u32, f64)]| if minds.items[item as usize].done { 0.0 } else { mass.iter().map(|x| x.1).sum() };
    let open = |h: usize| -> f64 { tree.nodes[h].entries.iter().map(|e| waits(e.item, &e.mass)).sum() };
    out.insert("open_now".into(), J::from(open(0) / arrived));
    out.insert("open_in_the_past".into(), J::from(tree.past.waiting().map(|late| waits(late.item, &late.mass)).sum::<f64>()));
    let mut by_step = vec![0.0; problem.horizon];
    for (h, _, weight) in Minds::plan(&tree, leader, false, 1.0) {
        let mass = weight * open(h as usize) / arrived;
        by_step[problem.horizon - tree.nodes[h as usize].r..].iter_mut().for_each(|x| *x += mass);
    }
    out.insert("open_by_step".into(), J::from(by_step));
    out.insert("histories".into(), J::from(tree.nodes.len()));
    Ok(proven.then_some(leader))
}

/// How much worse the other own actions are than `leader`, from a search of its own that rules none out and has the limit of the row for itself. All numbers are
/// returns, not parts of the largest one.
///
/// `worse_by`: by rival the smallest and the largest difference, as this search says. `values`: how it ended, and with `every difference`
/// - `charge`: by so much both ends of `worse_by` may be off, with all that can be wrong about them;
/// - `loss`: for every own action, the leader too, what it loses at least and at most against the best one. If one of these numbers is missing, `complete` is
///   false, and there are none at all;
/// - `largest`: the largest return;
/// - `on_bounds`, and what the guards let pass and refused in this search.
fn worse(problem: &Problem, args: &Args, points: Option<Points>, leader: usize, cap: Cap) -> Map<String, J> {
    let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, Config { all: true, settle_first: false, ..asked(args) });
    minds.cap = cap;
    let (n, moves) = (minds.side[0].n, problem.history.len());
    let mut found = Vec::new();
    let mut end = begin(&mut minds, problem, points).and_then(|mut tree| {
        for b in (0..n).filter(|&b| b != leader) {
            let ends = minds.difference(&mut tree, leader, b, args.float("width", 1e-4))?;
            if !(ends.0 <= ends.1) {
                return Err(Error::Unsupported("a difference that is no number".into()));
            }
            found.push((b, ends, minds.both_ends(&mut tree, leader, b)));
        }
        minds.charged(moves)
    });
    // By own action the difference to the leader, least and most, and by how much this is more than what the search says.
    let lost = minds.lost(&states_at_first(problem), &problem.history);
    let (off, fixed) = (above([minds.rounding[0], minds.beyond(), minds.slips(moves)]), times(4.0 * minds.largest[0], lost));
    let (mut by, mut charge) = (vec![(0.0, 0.0); n], 0.0);
    for &(b, ends, (over, back, (least, most))) in found.iter().filter(|_| end.is_ok()) {
        let off = above([times(off, most), fixed]);
        let seen = (minds.surely_seen(least, lost, moves), min(1.0, above([times(most, 1.0 + 2.0 * minds.part(moves)), lost])));
        let Some(proven) = divided(((over - off).next_down(), (off - back).next_up()), seen) else {
            end = Err(Error::Unsupported("a difference has no bound: the part of the density without a certificate is as large as what is left, or a margin is no number".into()));
            break;
        };
        by[b] = proven;
        charge = max(charge, max((ends.0 - proven.0).next_up(), (proven.1 - ends.1).next_up()));
    }
    let complete = end.is_ok() && found.len() + 1 == n;
    let told = |x: J| if complete { x } else { J::Null };
    let name = |b: usize| problem.physics.action_name(0, b);
    let loss = losses(&by).iter().enumerate().map(|(a, (least, most))| json!([name(a), least, most])).collect();
    let values = json!({"end": end.map_or_else(|e| e.to_string(), |_| "every difference".into()), "complete": complete, "charge": told(J::from(charge)), "loss": told(loss),
                        "largest": minds.largest[0], "on_bounds": minds.guards.on_bounds, "guards": minds.guarded(f64::INFINITY)});
    Map::from_iter([("worse_by".to_string(), told(found.iter().map(|&(b, ends, _)| json!([name(b), ends.0, ends.1])).collect())), ("values".to_string(), values)])
}

/// What each action loses at least and at most against the best one, if one of them returns more than each by something between these two numbers: the largest
/// difference between it and another one, or 0. That one may lose something itself.
pub(super) fn losses(by: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let behind = |a: usize, less: &dyn Fn(usize) -> f64| (0..by.len()).filter(|&b| b != a).map(less).fold(0.0, max);
    let most = |a: usize, b: usize| if by[a].1 == by[b].0 { 0.0 } else { (by[a].1 - by[b].0).next_up() };
    (0..by.len()).map(|a| (behind(a, &|b| (by[a].0 - by[b].1).next_down()), behind(a, &|b| most(a, b)))).collect()
}

/// The least and the most that x / p can be, for x between two numbers and p between two that are above 0. None if there is no bound.
pub(super) fn divided((low, high): (f64, f64), (least, most): (f64, f64)) -> Option<(f64, f64)> {
    let ends = ((low / if low < 0.0 { least } else { most }).next_down(), (high / if high < 0.0 { most } else { least }).next_up());
    (least > 0.0 && least <= most && low <= high && ends.0.is_finite() && ends.1.is_finite()).then_some(ends)
}

/// Where a search gives up (`--limit`).
fn capped(args: &Args) -> Result<Cap, String> {
    args.get("limit").map_or(Ok(Cap::NONE), |limit| Ok(Cap { products: limit.parse().map_err(|_| format!("bad --limit {limit}"))?, ..Cap::NONE }))
}

/// Single models take the place of a density as its cells do, each with a certificate, and there is none without `Config::at_once`. Where there are no aims
/// nothing has a certificate, and the row says so (`Guards::on_bounds`).
fn certified(problem: &Problem, args: &Args, points: Option<Points>) -> Result<(), String> {
    let models = points.is_some_and(|points| !matches!(points, Points::Noise));
    if models && aims_of(&*problem.physics).is_some() && !asked(args).at_once { Err("single models have no certificate without --at-once (--points, --grid, --mean)".into()) } else { Ok(()) }
}

/// One decision and its counts.
pub(super) fn row(problem: &Problem, args: &Args, draw: usize) -> Result<Map<String, J>, String> {
    let points = points_of(args, draw);
    certified(problem, args, points)?;
    let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, asked(args));
    minds.cap = capped(args)?;
    let mut out = Map::new();
    let leader: Option<usize> = if args.has("joined") { whole::decision(&mut minds, problem, args, points, &mut out)? } else { searched(&mut minds, problem, args, points, &mut out)? };
    out.insert("solved".into(), J::from(minds.floor[1].solved() as u64 + minds.cells[1].fronts.solved));
    let cells = |done: bool| minds.items.iter().filter(|x| matches!(x.kind, Kind::Cell(_)) && x.parts.is_none() && x.done == done).count();
    out.insert("cells_closed".into(), J::from(cells(true)));
    out.insert("cells_open".into(), J::from(cells(false)));
    out.insert("cuts".into(), J::from(minds.cells[1].cuts));
    let c = &minds.counts;
    out.insert("models_met".into(), J::from(c.met[1]));
    out.insert("models_worked_on".into(), J::from(c.worked[1]));
    out.insert("products".into(), J::from(c.products()));
    out.insert("work".into(), J::from(c.work()));
    out.insert("reads".into(), J::from(c.reads.iter().sum::<u64>()));
    // The rule of counting of the comparisons: the work, the bookkeeping, what neither holds, and the making of the tables over physical states.
    out.insert("everything".into(), J::from(c.all() + minds.table_counts().iter().sum::<u64>()));
    out.insert("table_products".into(), J::from(minds.table_products().to_vec()));
    out.insert("table_counts".into(), J::from(minds.table_counts().to_vec()));
    // Every counter by itself, by level of the agent whose problem it is.
    let kinds = [("rows", c.rows), ("updates", c.updates), ("vectors", c.vectors), ("plans", c.plans), ("lookups", c.lookups), ("asked", c.asked), ("reads", c.reads), ("scaled", c.scaled), ("equal", c.equal), ("added", c.added), ("rounds", c.rounds)];
    out.insert("counted".into(), J::Object(kinds.iter().map(|(name, by_level)| (name.to_string(), J::from(by_level.to_vec()))).collect()));
    if args.has("map") {
        // By family: where it stands, and what is known about the first actions of the other agent over its mixtures.
        let theirs = |set: u32| bits(set).map(|b| problem.physics.action_name(1, b)).collect::<Vec<_>>();
        let mut maps = Vec::new();
        for family in &problem.families {
            let item = whole(&mut minds, family, None).map_err(|e| e.to_string())?;
            let (simplices, solved) = minds.picture(item);
            let simplices: Vec<J> = simplices.iter().map(|(done, set, corners)| json!([done, theirs(*set), corners.iter().map(|c| c.to_vec()).collect::<Vec<_>>()])).collect();
            let at: Vec<J> = family.prior.iter().map(|x| problem.physics.state_value(x.0).to_json()).collect();
            maps.push(json!({"at": at, "simplices": simplices, "solved": solved.iter().map(|x| x.to_vec()).collect::<Vec<_>>()}));
        }
        out.insert("map".into(), J::from(maps));
    }
    if args.has("values") {
        // Without a proven action there is nothing to compare the others with.
        out.extend(leader.map_or_else(|| Map::from_iter([("worse_by".to_string(), J::Null)]), |leader| worse(problem, args, points, leader, minds.cap)));
    }
    Ok(out)
}

pub fn main(argv: &[String]) -> Result<(), String> {
    let run = || -> Result<(), String> {
        let args = Args::parse(argv);
        match args.words.first().map(String::as_str) {
            Some("make") => return make(&args),
            Some("games") => return whole::make(&args),
            _ => {}
        }
        let mut out: Box<dyn Write> = match args.get("out") {
            Some(path) => Box::new(OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("{path}: {e}"))?),
            None => Box::new(std::io::stdout()),
        };
        let draw = args.get("draw").unwrap_or("0");
        let (first, last) = draw.split_once('-').unwrap_or((draw, draw));
        let number = |x: &str| x.parse::<usize>().map_err(|_| format!("bad --draw {draw}"));
        let (first, last) = (number(first)?, number(last)?);
        for (path, draw) in args.words.iter().flat_map(|path| (first..=last).map(move |draw| (path, draw))) {
            let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            let problem = serde_json::from_str::<J>(&text).map_err(|e| format!("{path}: {e}")).and_then(|x| from_json(&x));
            let unknown = args.float("unknown", 0.0);
            let problem = problem.map(|p| Problem { unknown, ..p });
            let found = problem.and_then(|p| if args.has("game") { whole::row(p, &args, points_of(&args, draw)) } else { row(&p, &args, draw) });
            let mut found = found.unwrap_or_else(|e| Map::from_iter([("error".to_string(), J::from(e))]));
            if unknown > 0.0 {
                found.insert("unknown".into(), J::from(unknown));
            }
            found.insert("problem".into(), J::from(Path::new(path).file_stem().map(|x| x.to_string_lossy().into_owned())));
            let threshold = args.get("threshold").map(|by| format!("threshold {by}{}", if args.has("every") { ", every part" } else { "" }));
            let setting = if args.has("settle") { "settle" } else { threshold.as_deref().unwrap_or("") };
            found.insert("setting".into(), J::from(if args.has("at-once") { format!("{setting}, all weights at once") } else { setting.into() }));
            if args.has("joined") {
                found.insert("joined".into(), whole::shape_of(&args));
            }
            found.insert("points".into(), J::from(args.get("points")));
            found.insert("grid".into(), J::from(args.get("grid")));
            found.insert("mean".into(), J::from(args.has("mean")));
            if args.has("noise") {
                found.insert("noise".into(), J::from(true));
            }
            found.insert("draw".into(), J::from(args.get("points").map(|_| draw)));
            writeln!(out, "{}", J::Object(found)).and_then(|_| out.flush()).map_err(|e| e.to_string())?;
        }
        Ok(())
    };
    std::thread::scope(|scope| std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, run).expect("a thread").join())
        .map_err(|_| "a decision panicked".to_string())?
}
