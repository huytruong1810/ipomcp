//! Decisions against infinitely many models (`cells.rs`), on the variants of the domains and on small domains made at random:
//!
//! - One model of the density is followed through its cells: at every history exactly one simplex holds it, what it believes there is what
//!   the cell says, and its exact set of best actions is what a closed cell claims, or inside what an open one leaves possible.
//! - A simplex has the part of the prior that its corners span, and the parts of a cell add up to it.
//! - Between two or three beliefs of the other agent the simplices of all cells, over all its histories, divide the line or the triangle into
//!   pieces on which a model does the same in every history. So the exact solver with one model for each piece has the exact values of the
//!   density: every round is held against them.
//! - Where a part of the belief goes to an agent of which nothing is known, this agent is in truth one of several: every round has to be right for
//!   each of them.
//! - Single models in the place of the density go to the exact solver as they are.
//! - The search with joined models (`joined.rs`) decides after every move, in many forms: every comparison of two own actions is held against the
//!   exact values, and so is the probability of what the agent has seen.
//!
//! `DENSITY_CHECK="DOMAIN CORNERS HORIZON STEPS SEEDS [UNKNOWN [POINTS [THRESHOLD]]];..."` (SEEDS as FIRST-LAST, POINTS as drawn:5, even:5, grid:4 or
//! mean:1, all for the density itself, THRESHOLD as the factor by which it falls) runs other problems with `cargo test ... more_densities`, and with
//! `cargo test ... more_joined_models` for the search with joined models, which reads no further than POINTS.

use super::super::aims::Aims;
use super::super::cells::{vertex, Given, Simplex};
use super::super::tree::Fall;
use super::super::density::{anywhere, begin, begin_joined, config, decide, families, mixture, play, Family, Points, Problem, IMPOSSIBLE, LOSS};
use super::super::joined::{Joined, Opening, Rule, Shape};
use super::*;

mod cases;
mod exact;
mod guards;
mod whole;

/// The horizon-H problem of the other agent, solved exactly at single beliefs.
struct Others {
    exact: Exact,
    random: Rc<Model>,
    physics: Rc<dyn Physics>,
}

impl Others {
    fn new(physics: &Rc<dyn Physics>, horizon: usize) -> Others {
        let exact = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX);
        Others { exact, random: belief::model(&belief::frame(0, 0, physics), None), physics: physics.clone() }
    }

    fn model(&self, support: &[(u32, f64)]) -> Rc<Model> {
        belief::model(&belief::frame(1, 1, &self.physics), Some(belief::from_rows(support.iter().map(|&(s, p)| (s, self.random.clone(), p))).unwrap()))
    }

    fn best(&mut self, model: &Rc<Model>) -> u32 {
        self.exact.policy(model).unwrap().iter().fold(0, |m, &(a, _)| m | 1 << a)
    }
}

/// Families for a small domain: beliefs made at random as corners. Every state has a family, and one of its corners allows the state.
fn random_families(physics: &dyn Physics, corners: usize, rng: &mut PyRandom) -> Vec<Family> {
    let states: Vec<u32> = physics.initial().iter().map(|x| x.0).collect();
    let mut groups = vec![Vec::new(); 1 + rng.choice(2)];
    for &s in &states {
        let at = rng.choice(groups.len());
        groups[at].push((s, 0.2 + rng.random()));
    }
    groups.retain(|g| !g.is_empty());
    let total: f64 = groups.iter().flatten().map(|x| x.1).sum();
    let mut out = Vec::new();
    for mut prior in groups {
        prior.iter_mut().for_each(|x| x.1 /= total);
        let corners = (0..corners)
            .map(|c| {
                let pure = rng.choice(3) == 0;
                let weights: Vec<f64> = states.iter().enumerate().map(|(k, _)| if pure { (k == c % states.len()) as u8 as f64 } else { rng.random() }).collect();
                let mut row: Vec<(u32, f64)> = states.iter().copied().zip(weights).collect();
                if c == 0 {
                    // Nothing that happens is impossible for a model inside.
                    row.iter_mut().for_each(|x| x.1 += 0.05);
                }
                let total: f64 = row.iter().map(|x| x.1).sum();
                row.retain(|x| x.1 > 0.0);
                row.iter().map(|&(s, w)| (s, w / total)).collect()
            })
            .collect();
        out.push(Family { prior, corners });
    }
    out
}

/// A small domain in which the other agent's first two actions leave the state as it is and pay the same, but only the first one shows anything.
/// So both are equally good for it where its next action does not depend on what it sees, on a part of its beliefs, and elsewhere the first one is
/// better.
fn blind(seed: u64) -> Small {
    let mut small = Small::new(seed);
    small.seed += 1 << 40;
    for state in 0..small.states as u8 {
        for own in 0..small.actions[0] {
            let (first, second) = (small.row(state, [own, 0]), small.row(state, [own, 1]));
            small.moves[first] = vec![(state, 1.0)];
            small.moves[second] = vec![(state, 1.0)];
            small.rewards[second][1] = small.rewards[first][1];
            small.seen[2 * second + 1] = vec![1.0 / small.observations as f64; small.observations];
        }
    }
    small
}

/// A small domain in which agent i's last observation tells that the other agent has just played its last action, so what an open model does can be seen
/// that no solved one can cause; and in which most of what agent i gets is above 0, so what follows is worth something.
fn telling(seed: u64) -> Small {
    let mut small = Small::new(seed);
    small.seed += 1 << 41;
    let (last, others) = (small.observations - 1, small.actions[1]);
    for row in 0..small.rewards.len() {
        small.rewards[row][0] += 4.0;
        let law = &mut small.seen[2 * row];
        law[last] = if row % others + 1 == others { max(law[last], 0.5) } else { 0.0 };
        if law.iter().sum::<f64>() <= 0.0 {
            law[0] = 1.0;
        }
        let total: f64 = law.iter().sum();
        law.iter_mut().for_each(|p| *p /= total);
    }
    small
}

fn problem_of(domain: &str, corners: usize, horizon: usize, steps: usize, seed: u64) -> Option<Problem> {
    let physics: Rc<dyn Physics> = match domain {
        "blind" => Rc::new(crate::physics::Tables::new(blind(seed), &format!("blind-{seed}"))),
        "telling" => Rc::new(crate::physics::Tables::new(telling(seed), &format!("telling-{seed}"))),
        _ => physics_of(domain, seed),
    };
    for attempt in 0..20 {
        let mut rng = PyRandom::from_text(&format!("density-test/{domain}/{corners}/{horizon}/{steps}/{seed}/{attempt}"));
        let starts: Vec<u32> = physics.initial().iter().map(|x| x.0).collect();
        let families = if domain == "blind" && starts.len() == corners {
            // Each corner is sure of one state. Whatever the agent sees, it stays so, and the cells after all histories share their tiles.
            vec![Family { prior: physics.initial().to_vec(), corners: starts.iter().map(|&s| vec![(s, 1.0)]).collect() }]
        } else if ["small", "blind", "telling"].contains(&domain) || !domain.contains('+') && rng.choice(2) == 0 && domain.starts_with("tiger") {
            random_families(&*physics, corners, &mut rng)
        } else {
            families(&*physics, domain, corners).ok()?
        };
        if let Ok(Some(history)) = play(&physics, horizon, &families, steps, &mut rng) {
            return Some(Problem { name: domain.into(), physics, horizon, families, history, unknown: 0.0 });
        }
    }
    None
}

/// The parts of the corners in a point of the simplex, by its place; None if the simplex is flat.
fn parts_at(simplex: &Simplex, place: &[f64]) -> Option<Vec<f64>> {
    let k = simplex.corners.len();
    let mut m: Vec<Vec<f64>> = (0..k).map(|d| simplex.corners.iter().map(|c| c.place[d]).chain([place[d]]).collect()).collect();
    for c in 0..k {
        let pivot = (c..k).max_by(|&x, &y| m[x][c].abs().total_cmp(&m[y][c].abs())).unwrap();
        m.swap(c, pivot);
        if m[c][c].abs() < 1e-13 {
            return None;
        }
        for r in (0..k).filter(|&r| r != c) {
            let f = m[r][c] / m[c][c];
            for x in c..=k {
                m[r][x] -= f * m[c][x];
            }
        }
    }
    Some((0..k).map(|c| m[c][k] / m[c][c]).collect())
}

fn spanned(simplex: &Simplex) -> f64 {
    let k = simplex.corners.len();
    let mut m: Vec<Vec<f64>> = simplex.corners.iter().map(|c| c.place.to_vec()).collect();
    let mut out = 1.0;
    for c in 0..k {
        let pivot = (c..k).max_by(|&x, &y| m[x][c].abs().total_cmp(&m[y][c].abs())).unwrap();
        m.swap(c, pivot);
        out *= m[c][c].abs();
        if m[c][c] == 0.0 {
            return 0.0;
        }
        for r in c + 1..k {
            let f = m[r][c] / m[c][c];
            for x in c..k {
                m[r][x] -= f * m[c][x];
            }
        }
    }
    out
}

/// Every simplex has the part of the prior that its corners span, and what takes the place of a cell adds up to it.
fn check_volumes(minds: &Minds) -> Result<(), String> {
    let cells = &minds.cells[1];
    for (x, item) in minds.items.iter().enumerate() {
        let Kind::Cell(id) = item.kind else { continue };
        for simplex in cells.simplices(id) {
            let spanned = spanned(simplex);
            if (spanned - simplex.volume).abs() > 1e-9 {
                return Err(format!("item {x}: a simplex of volume {} spans {spanned}", simplex.volume));
            }
        }
        if let Some(parts) = &item.parts {
            let sum: f64 = parts.iter().map(|p| p.1).sum();
            if (sum - 1.0).abs() > 1e-9 {
                return Err(format!("item {x}: its parts add up to {sum}"));
            }
        }
    }
    Ok(())
}

/// One model of the density through its cells. The number of cells it was seen in.
fn follow(minds: &mut Minds, others: &mut Others, problem: &Problem, rng: &mut PyRandom) -> Result<u64, String> {
    let family = &problem.families[rng.choice(problem.families.len())];
    let place = anywhere(rng, family.corners.len());
    let mut model = others.model(&mixture(&family.corners, &place));
    let mut item = whole(minds, family)?;
    let mut seen = 0;
    // A model whose belief does not change any more comes after itself.
    while seen < 8 {
        // To the part that holds the model.
        let mut inside: Option<Given> = None;
        loop {
            if let Some(parts) = minds.items[item as usize].parts.clone() {
                let found: Vec<u32> = parts.iter().map(|p| p.0).filter(|&p| within(minds, p, &place)).collect();
                if found.len() != 1 {
                    return Err(format!("{} parts of item {item} hold the model at {place:?}", found.len()));
                }
                item = found[0];
                continue;
            }
            if let Kind::Cell(id) = minds.items[item as usize].kind {
                if !minds.cells[1].simplices(id).iter().any(|s| parts_at(s, &place).is_some_and(|p| p.iter().all(|&v| v >= -1e-12))) {
                    return Err(format!("no simplex of item {item} holds the model at {place:?}"));
                }
                inside = Some(minds.cells[1].given(id).clone());
            }
            break;
        }
        // What it believes.
        let mut row: Vec<(u32, f64)> = Vec::new();
        match (&inside, &minds.items[item as usize].kind) {
            (Some(given), _) => {
                for (g, x) in given.iter().zip(&place).filter(|x| x.0.1 > 0.0) {
                    row.extend(minds.floor[1].support(g.0).iter().map(|&(s, p)| (s, x * g.1 * p)));
                }
            }
            (None, &Kind::Point { belief, .. } | &Kind::Met(Met::Belief(belief))) => row.extend(minds.floor[1].support(belief).iter()),
            _ => return Err(format!("item {item} is neither a cell nor a model")),
        }
        let total: f64 = row.iter().map(|x| x.1).sum();
        let mut left: FxHashMap<u32, f64> = FxHashMap::default();
        // States that lead on alike are one in the cells (Pursuit-Evasion), but not in the model.
        let side = &mut minds.side[1];
        let mut one = |s: u32| side.onto(s);
        row.iter().for_each(|&(s, w)| *left.entry(one(s)).or_default() += w / total);
        model.belief.as_ref().unwrap().mass.iter().for_each(|x| *left.entry(one(x.0)).or_default() -= x.2);
        if left.values().any(|d| d.abs() > 1e-9) {
            return Err(format!("item {item}: the cell gives the model at {place:?} another belief, by {left:?}"));
        }
        // What it does.
        let (best, claimed, done) = (others.best(&model), minds.items[item as usize].possible, minds.items[item as usize].done);
        if done && best != claimed || best & !claimed != 0 {
            return Err(format!("item {item} (closed: {done}) claims {claimed:b}, the model at {place:?} does {best:b}"));
        }
        seen += 1;
        if !done {
            return Ok(seen);
        }
        let acts: Vec<usize> = bits(best).collect();
        let action = acts[rng.choice(acts.len())];
        let branches = others.exact.branches(&model, action).map_err(|e| e.to_string())?;
        if branches.successors.is_empty() {
            return Ok(seen);
        }
        let (observation, _, next) = branches.successors[rng.choice(branches.successors.len())].clone();
        // Only where the search has been.
        let Some(&after) = minds.items[item as usize].next.get(&(action, observation)) else { return Ok(seen) };
        (item, model) = (after, next);
    }
    Ok(seen)
}

/// Whether one of the simplices of an item, or of what has taken its place, holds a place.
fn within(minds: &Minds, item: u32, place: &[f64]) -> bool {
    if let Some(parts) = &minds.items[item as usize].parts {
        return parts.iter().any(|p| within(minds, p.0, place));
    }
    let Kind::Cell(id) = minds.items[item as usize].kind else { return true };
    minds.cells[1].simplices(id).iter().any(|s| parts_at(s, place).is_some_and(|p| p.iter().all(|&v| v >= 0.0)))
}

/// The part of a convex polygon (of a line, with two corners) where a linear function is not negative.
fn clipped(polygon: &[Vec<f64>], value: impl Fn(&[f64]) -> f64) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    for (k, p) in polygon.iter().enumerate() {
        let q = &polygon[(k + 1) % polygon.len()];
        let (v, w) = (value(p), value(q));
        if v >= 0.0 {
            out.push(p.clone());
        }
        if (v > 0.0 && w < 0.0 || v < 0.0 && w > 0.0) && (polygon.len() > 2 || k == 0) {
            out.push(p.iter().zip(q).map(|(x, y)| x + v / (v - w) * (y - x)).collect());
        }
    }
    out
}

/// The part of all mixtures of two or three beliefs that lies in a line or a polygon.
fn part_of_all(polygon: &[Vec<f64>]) -> f64 {
    if polygon.len() < polygon.first().map_or(1, |p| p.len()) {
        return 0.0;
    }
    if polygon[0].len() == 2 {
        return (polygon[0][0] - polygon[1][0]).abs();
    }
    let cross = |p: &[f64], q: &[f64]| p[0] * q[1] - p[1] * q[0];
    (0..polygon.len()).map(|k| cross(&polygon[k], &polygon[(k + 1) % polygon.len()])).sum::<f64>().abs()
}

/// The simplices of an item, or of what has taken its place; None if it is one model.
fn simplices_of(minds: &Minds, item: u32) -> Option<Vec<Simplex>> {
    if let Some(parts) = &minds.items[item as usize].parts {
        return Some(parts.iter().flat_map(|p| simplices_of(minds, p.0).unwrap()).collect());
    }
    let Kind::Cell(id) = minds.items[item as usize].kind else { return None };
    Some(minds.cells[1].simplices(id).to_vec())
}

/// Pieces on which a model does the same after every history: a mixture inside, and the part of all mixtures.
type Pieces = Vec<(Vec<f64>, f64)>;

/// By family: the pieces into which all cells divide the mixtures, over every history of the other agent up to the last step that counts. And
/// the volume of the cells that stay open, too small to be cut, with what rounding loses.
fn all_pieces(problem: &Problem) -> Result<(Vec<Pieces>, f64), String> {
    let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, config(true));
    let (mut out, mut open) = (Vec::new(), 0.0);
    for family in &problem.families {
        let corners = family.corners.len();
        let mut pieces = vec![(0..corners).map(|k| vertex(corners, k).to_vec()).collect::<Vec<_>>()];
        let mut todo = vec![(whole(&mut minds, family)?, problem.history.len() + problem.horizon)];
        let mut seen: FxHashMap<u32, usize> = FxHashMap::default();
        while let Some((x, left)) = todo.pop() {
            if left == 0 || seen.get(&x).is_some_and(|&l| l >= left) {
                continue;
            }
            seen.insert(x, left);
            minds.meet_parts(x).map_err(|e| e.to_string())?;
            if let Some(simplices) = simplices_of(&minds, x) {
                // What came before has divided the mixtures already, so a piece lies in these simplices or outside.
                let inside = |piece: Vec<Vec<f64>>| {
                    let within = |s: &Simplex| (0..corners).fold(piece.clone(), |p, k| clipped(&p, |place| parts_at(s, place).map_or(-1.0, |w| w[k])));
                    let parts: Vec<_> = simplices.iter().map(within).filter(|p| part_of_all(p) > 1e-13).collect();
                    let found: f64 = parts.iter().map(|p| part_of_all(p)).sum();
                    if found < 0.5 * part_of_all(&piece) { vec![piece] } else { parts }
                };
                pieces = pieces.into_iter().flat_map(inside).collect();
            }
            let mut parts = vec![x];
            while let Some(x) = parts.pop() {
                let item = &minds.items[x as usize];
                if let Some(next) = &item.parts {
                    parts.extend(next.iter().map(|p| p.0));
                } else if !item.done {
                    open += simplices_of(&minds, x).iter().flatten().map(|s| s.volume).sum::<f64>();
                } else {
                    for a in bits(item.possible) {
                        // This makes all that can come after `a`; no observation has this name.
                        let _ = minds.advance(x, a, u32::MAX);
                        todo.extend(minds.items[x as usize].next.iter().filter(|x| x.0.0 == a).map(|x| (*x.1, left - 1)));
                    }
                }
            }
        }
        let middle = |p: &Vec<Vec<f64>>| (0..corners).map(|d| p.iter().map(|c| c[d]).sum::<f64>() / p.len() as f64).collect();
        let pieces: Pieces = pieces.iter().map(|p| (middle(p), part_of_all(p))).collect();
        open += (1.0 - pieces.iter().map(|p| p.1).sum::<f64>()).abs();
        out.push(pieces);
    }
    Ok((out, open))
}

/// The item of all models of a family.
fn whole(minds: &mut Minds, family: &Family) -> Result<u32, String> {
    let (n, k) = (minds.side[1].n, family.corners.len());
    let given: Given = family.corners.iter().map(|b| (minds.floor[1].model(b.clone(), n), 1.0)).collect();
    let exact = minds.exact_start(1, &family.corners);
    minds.region(1, given, exact, vec![((0..k).map(|c| vertex(k, c)).collect(), 1.0)]).map_err(|e| e.to_string())
}

/// What an agent of which nothing is known may be in truth: 0 acts at random, all others plan with some belief, in a domain with several aims
/// also about their aim.
fn somebody(problem: &Problem, others: &Others, which: usize) -> Rc<Model> {
    if which == 0 {
        return belief::model(&belief::frame(1, 0, &problem.physics), None);
    }
    let mut rng = PyRandom::from_text(&format!("somebody/{which}"));
    let starts = problem.physics.as_any().downcast_ref().map_or_else(|| problem.physics.initial().iter().map(|x| x.0).collect(), Aims::starts);
    let raw: Vec<(u32, f64)> = starts.into_iter().map(|s| (s, 0.01 + rng.random().powi(4))).collect();
    let total: f64 = raw.iter().map(|x| x.1).sum();
    others.model(&raw.into_iter().map(|(s, w)| (s, w / total)).collect::<Vec<_>>())
}

/// How the message begins if a decision has no exact values: a model has met an observation that it holds impossible, or what the agent has seen
/// is impossible with these models. With single models in the place of a density this may happen, since each belief stands for itself alone.
const NO_VALUES: &str = "no exact values: ";
const NOT_SEEN: &str = "the history is impossible";

/// The exact values of the own actions at the decision and the probability of what the agent has seen, from one model for each piece, by family,
/// and from `somebody` in the place of an unknown agent.
fn exact_values(problem: &Problem, pieces: &[Pieces], which: usize) -> Result<(Vec<f64>, f64), String> {
    let none = |e: Error| if matches!(e, Error::Unsupported(_)) { format!("{NO_VALUES}{e}") } else { e.to_string() };
    let mut others = Others::new(&problem.physics, problem.horizon);
    let mut rows = Vec::new();
    if problem.unknown > 0.0 {
        let model = somebody(problem, &others, which);
        rows.extend(problem.families.iter().flat_map(|f| f.prior.iter()).map(|&(s, w)| (s, model.clone(), w * problem.unknown)));
    }
    for (family, pieces) in problem.families.iter().zip(pieces) {
        for (place, part) in pieces {
            let model = others.model(&mixture(&family.corners, place));
            rows.extend(family.prior.iter().map(|&(s, w)| (s, model.clone(), w * part * (1.0 - problem.unknown))));
        }
    }
    let mut own = belief::model(&belief::frame(0, 2, &problem.physics), Some(belief::from_rows(rows).unwrap()));
    let mut probability = 1.0;
    for &(a, o) in &problem.history {
        let branches = others.exact.branches(&own, a).map_err(none)?;
        let next = branches.successors.iter().find(|x| x.0 == o).ok_or_else(|| format!("{NO_VALUES}{NOT_SEEN}"))?;
        (own, probability) = (next.2.clone(), probability * next.1);
    }
    let q = others.exact.q_values(&own, problem.horizon).map_err(none)?;
    Ok((q.to_vec(), probability))
}

/// Searches that ended without a proof after a guard had refused something.
static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The action that is proven; none if an unknown agent has too much of the belief for a proof, or if a guard has refused something. Between beliefs that are no aims a guard does not
/// let several actions pass that are only level up to rounding.
fn run(
    problem: &Problem,
    points: Option<Points>,
    settle: bool,
    fall: Option<Fall>,
    look: impl FnMut(&mut Minds, &Tree),
) -> Result<(Minds, Option<usize>), String> {
    let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, config(settle));
    let mut tree = begin(&mut minds, problem, points).map_err(|e| e.to_string())?;
    tree.fall = fall;
    let end = decide(&mut minds, &mut tree, &super::super::density::states_at_first(problem), look);
    minds.check_corners(1).map_err(|e| format!("settled {settle}: {e}"))?;
    match end {
        (x, loss, Ok(())) if loss <= LOSS => Ok((minds, Some(x))),
        (_, loss, Err(_)) if problem.unknown > 0.0 && loss.is_finite() => Ok((minds, None)),
        (_, _, Err(_)) if minds.refused() > 0 => {
            REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok((minds, None))
        }
        (_, loss, Err(e)) => Err(format!("given up at a loss of {loss}: {e}")),
        _ => unreachable!("it ends with a proof or an error"),
    }
}

/// The checks of one problem: models followed through cells, and rounds held against the exact values.
fn examine_density(problem: &Problem, points: Option<Points>, fall: Option<Fall>, seed: u64) -> Result<(u64, u64, u64), String> {
    let (mut seen, mut rounds, mut proven) = (0, 0, 0);
    let (pieces, left_open) = if let Some(points) = points {
        let pieces = |(f, family): (usize, &Family)| -> Pieces {
            let places = points.places(f, family.corners.len());
            let part = 1.0 / places.len() as f64;
            places.into_iter().map(|place| (place, part)).collect()
        };
        (problem.families.iter().enumerate().map(pieces).collect(), 0.0)
    } else {
        let mut others = Others::new(&problem.physics, problem.horizon);
        let mut rng = PyRandom::from_text(&format!("follow/{seed}"));
        for settle in [true, false] {
            let (mut minds, _) = run(problem, None, settle, fall, |_, _| {})?;
            check_volumes(&minds)?;
            for _ in 0..40 {
                seen += follow(&mut minds, &mut others, problem, &mut rng)?;
            }
        }
        if problem.families[0].corners.len() > 3 {
            return Ok((seen, rounds, proven));
        }
        all_pieces(problem)?
    };
    let truths = (0..if problem.unknown > 0.0 { 4 } else { 1 }).map(|which| exact_values(problem, &pieces, which)).collect::<Result<Vec<_>, _>>()?;
    let pieces: usize = pieces.iter().map(|p| p.len()).sum();
    for settle in [true, false] {
        let mut wrong = None;
        let largest = Minds::new(&problem.physics, problem.horizon, GAMMA, config(settle)).largest[0];
        let (_, chosen) = run(problem, points, settle, fall, |minds, tree| {
            // What the search keeps from round to round is what a new start finds.
            if wrong.is_none() {
                wrong = minds.check_kept(tree).err().map(|e| format!("settled {settle}: {e}"));
            }
            // The pieces do not tell what the models do in the cells that stay open.
            let slack = EPS * largest + 4.0 * largest * left_open;
            for (which, (q, probability)) in truths.iter().enumerate() {
                let n = q.len();
                for x in 0..n {
                    for b in (0..n).filter(|&b| b != x) {
                        let (claimed, true_one) = (tree.margin[x * n + b], (q[x] - q[b]) * probability);
                        if claimed > true_one + slack && wrong.is_none() {
                            wrong = Some(format!("settled {settle}: margin of {x} over {b} is {claimed}, but only {true_one} is true ({pieces} pieces, truth {which})"));
                        }
                    }
                    let root = &tree.nodes[0];
                    if !Minds::waits(tree) && wrong.is_none() {
                        let value = q[x] * probability;
                        if root.lo[x] > value + slack || root.up[x] < value - slack {
                            wrong = Some(format!("settled {settle}: action {x} is worth {value}, not between {} and {} (truth {which})", root.lo[x], root.up[x]));
                        }
                    }
                }
                let best = q.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
                for a in bits(tree.verdict.certain) {
                    if q[a] < best - 1e-9 * best.abs().max(1.0) - EPS && wrong.is_none() {
                        wrong = Some(format!("settled {settle}: action {a} is called best and is not: {q:?}"));
                    }
                }
            }
            rounds += 1;
        })?;
        if let Some(wrong) = wrong {
            return Err(wrong);
        }
        let Some(chosen) = chosen else { continue };
        proven += 1;
        for (q, probability) in &truths {
            let best = q.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
            if best - q[chosen] > LOSS * largest + EPS * largest / probability {
                return Err(format!("settled {settle}: action {chosen} loses {}", best - q[chosen]));
            }
        }
    }
    Ok((seen, rounds, proven))
}

/// Forms of the search with joined models: the one that the paper uses, both kinds of solving everything, and others that change with the seed.
fn joined_forms(seed: u64) -> Vec<(Rule, Shape)> {
    let shape = |j: usize| {
        let k = seed as usize + j;
        Shape { steps: 1 + k % 3, least: 1 + k / 3 % 3, opening: [Opening::Cheapest, Opening::All, Opening::Widest][k % 3], earliest: k % 2 == 1, leader_first: k % 5 < 2 }
    };
    let falling = |by, every| Rule::Falling { by, every };
    let standard = Shape { steps: 3, least: 2, opening: Opening::Cheapest, earliest: false, leader_first: false };
    vec![
        (falling(4.0, false), standard),
        (falling(1e300, true), standard),
        (Rule::Met, standard),
        (falling(4.0, false), shape(1)),
        (falling(1e300, seed % 2 == 0), Shape { earliest: true, ..shape(2) }),
        (falling(2.0, seed % 3 == 0), shape(3)),
        (Rule::Met, shape(4)),
    ]
}

/// The comparisons of the last decision: nowhere is an own action called better than another one by more than it is, and the probability of what the agent has
/// seen lies between its ends. `slack` as a part of the largest return.
fn check_joined(search: &Joined, q: &[f64], probability: f64, largest: f64, slack: f64) -> Result<(), String> {
    for (round, (x, margins, (least, most))) in search.all.iter().enumerate() {
        if *least > probability + slack || *most < probability - slack {
            return Err(format!("comparison {round}: what was seen has the probability {probability}, not between {least} and {most}"));
        }
        for (b, claimed) in margins {
            let true_one = (q[*x] - q[*b]) * probability;
            if *claimed > true_one + slack * largest {
                return Err(format!("comparison {round}: margin of {x} over {b} is {claimed}, but only {true_one} is true"));
            }
        }
    }
    Ok(())
}

/// The search with joined models on one problem: agent i decides at the start and after every move with one store, and it decides after all moves alone. The
/// number of comparisons and of proofs.
fn examine_joined(problem: &Problem, points: Option<Points>, seed: u64) -> Result<(u64, u64), String> {
    let (pieces, left_open) = match points {
        Some(points) => {
            let pieces = |(f, family): (usize, &Family)| -> Pieces {
                let places = points.places(f, family.corners.len());
                let part = 1.0 / places.len() as f64;
                places.into_iter().map(|place| (place, part)).collect()
            };
            (problem.families.iter().enumerate().map(pieces).collect(), 0.0)
        }
        None => all_pieces(problem)?,
    };
    let after = |steps: usize| Problem {
        name: problem.name.clone(),
        physics: problem.physics.clone(),
        horizon: problem.horizon,
        families: problem.families.iter().map(|f| Family { prior: f.prior.clone(), corners: f.corners.clone() }).collect(),
        history: problem.history[..steps].to_vec(),
        unknown: 0.0,
    };
    let truths: Vec<_> = (0..=problem.history.len()).map(|steps| exact_values(&after(steps), &pieces, 0)).collect();
    let (mut comparisons, mut proven) = (0, 0);
    let forms = joined_forms(seed).into_iter().enumerate().flat_map(|x| [(x, false), (x, true)]).filter(|x| !x.1 || !problem.history.is_empty());
    for ((form, (rule, shape)), alone) in forms {
        let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, config(rule == Rule::Met));
        let largest = minds.largest[0];
        let mut search = begin_joined(&mut minds, problem, points, rule, shape).map_err(|e| e.to_string())?;
        for (steps, truth) in truths.iter().enumerate() {
            let told = |text: String| format!("form {form} of joined models after {steps} moves{}: {text}", if alone { " alone" } else { "" });
            let moved = if steps == 0 { Ok(()) } else { search.step(&mut minds, problem.history[steps - 1].0, problem.history[steps - 1].1) };
            if alone && steps < problem.history.len() {
                moved.map_err(|e| told(e.to_string()))?;
                continue;
            }
            let end = moved.and_then(|_| search.decide(&mut minds, LOSS));
            let (q, probability) = match truth {
                Ok(truth) => truth,
                // With single models what was seen may be impossible, for the agent or for one of them. The search may not have met it.
                Err(e) if points.is_some() && e.starts_with(NO_VALUES) => break,
                Err(e) => return Err(e.clone()),
            };
            check_joined(&search, q, *probability, largest, EPS + 4.0 * left_open).map_err(told)?;
            comparisons += search.all.len() as u64;
            let best = q.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
            match end {
                Ok((x, loss)) if loss <= LOSS && best - q[x] <= LOSS * largest + (EPS + 4.0 * left_open) * largest / probability => proven += 1,
                Ok((x, loss)) => return Err(told(format!("action {x} is returned with a loss of {loss} and loses {}", best - q[x]))),
                Err(Error::Unsupported(why)) if why == IMPOSSIBLE && *probability < EPS => break,
                Err(_) if minds.refused() > 0 => {
                    REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    break;
                }
                Err(e) => return Err(told(e.to_string())),
            }
        }
    }
    Ok((comparisons, proven))
}

/// Runs lines "DOMAIN CORNERS HORIZON STEPS FIRST-LAST [UNKNOWN [POINTS [THRESHOLD [every]]]]" and panics at the end if anything was wrong.
fn run_densities(lines: &[&str]) {
    run_lines(lines, false);
}

/// The same lines for the search with joined models.
fn run_joined(lines: &[&str]) {
    run_lines(lines, true);
}

fn run_lines(lines: &[&str], joined: bool) {
    let lines: Vec<String> = lines.iter().map(|x| x.to_string()).collect();
    let all = move || {
        let (mut problems, mut wrong) = (0, Vec::new());
        for line in &lines {
            let words: Vec<&str> = line.split_whitespace().collect();
            let number = |k: usize| words[k].parse::<usize>().unwrap();
            let (first, last) = words[4].split_once('-').unwrap();
            let fall = words.get(7).map(|x| Fall::new(x.parse().unwrap(), words.len() > 8));
            let points = words.get(6).filter(|&&x| x != "all").map(|x| {
                let (kind, count) = x.split_once(':').unwrap();
                let count = count.parse().unwrap();
                match kind {
                    "drawn" => Points::Drawn(count, 0),
                    "even" => Points::Even(count, 0),
                    "grid" => Points::Grid(count),
                    _ => Points::Mean,
                }
            });
            let (mut here, mut seen, mut rounds, mut proven, mut none) = (0, 0, 0, 0, 0);
            for seed in first.parse::<u64>().unwrap()..=last.parse::<u64>().unwrap() {
                belief::reset();
                let Some(mut problem) = problem_of(words[0], number(1), number(2), number(3), seed) else { continue };
                problem.unknown = words.get(5).map_or(0.0, |x| x.parse().unwrap());
                here += 1;
                let found = if joined { examine_joined(&problem, points, seed).map(|(rounds, proven)| (0, rounds, proven)) } else { examine_density(&problem, points, fall, seed) };
                match found {
                    Ok((s, r, p)) => (seen, rounds, proven) = (seen + s, rounds + r, proven + p),
                    Err(text) if points.is_some() && text.starts_with(NO_VALUES) => none += 1,
                    Err(text) => wrong.push(format!("{line}, seed {seed}: {text}")),
                }
            }
            let refused = REFUSED.swap(0, std::sync::atomic::Ordering::Relaxed);
            println!("{line}: {here} problems, models seen in {seen} cells, {rounds} rounds, {proven} proofs, {refused} searches without one after a refusal, {none} without exact values, {} wrong so far", wrong.len());
            problems += here - none;
        }
        for text in wrong.iter().take(8) {
            println!("  WRONG {}", text.chars().take(700).collect::<String>());
        }
        assert!(problems > 0 && wrong.is_empty(), "{} of {problems} are wrong, the first: {}", wrong.len(), wrong.first().map_or("", |x| x));
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(all).unwrap().join().unwrap();
}

#[test]
fn densities_between_beliefs() {
    run_densities(&["small 2 2 1 0-59", "small 2 2 1 922-922", "small 2 2 1 1356-1356", "small 3 2 0 7-7", "small 3 2 1 0-14", "tiger-joint-v1 2 3 0 0-1", "tiger-joint-v3 2 2 2 0-3", "tiger-joint-v2 3 2 1 0-3"]);
}

#[test]
fn densities_where_two_actions_are_equally_good() {
    run_densities(&["blind 2 2 0 0-30", "blind 3 2 0 31-31", "blind 2 3 1 0-20", "blind 2 2 1 0-9 0.05"]);
}

#[test]
fn densities_where_an_observation_tells_what_the_other_agent_did() {
    run_densities(&["telling 2 2 1 0-39", "telling 2 3 0 0-9", "telling 2 2 1 0-19 0 all 4", "telling 2 2 1 0-19 0 all 1e300 every"]);
}

#[test]
fn densities_between_aims() {
    run_densities(&["tiger-joint-v1+own+friend 2 2 1 0-1", "uav-v4+own,post00x10+own,post22x10 2 2 1 0-1", "rc-cap4-v2+own,post0x10+own,post7x10 2 4 1 0-1", "rc-cap4-v1+own+post0x10+post7x10 3 3 1 0-0", "pe-r5-v1-exits+fear,cost,exit56x200+fear,cost,exit59x200 2 3 1 0-0"]);
}

#[test]
fn an_unknown_agent_beside_a_density() {
    run_densities(&[
        "small 2 2 0 0-19 0.05",
        "small 2 2 1 0-39 0.02",
        "small 3 2 0 0-4 0.1",
        "tiger-joint-v1 2 3 0 0-0 0.2",
        "tiger-joint-v3 2 2 2 0-3 0.05",
        "tiger-joint-v1+gain+fear 2 2 1 0-1 0.1",
        "uav-v4+own,post00x10+own,post22x10 2 2 0 0-0 0.05",
        "uav-v4+own,post00x10+own,post22x10 2 2 1 0-1 0.05",
    ]);
}

/// The unknown agent gets its part of the belief, the given models the rest, and no state gets more than before.
#[test]
fn the_belief_is_shared_with_an_unknown_agent() {
    for name in ["tiger-joint-v1", "tiger-joint-v1+gain+fear", "uav-v4+own,post00x10+own,post22x10", "pe-r2-v2-exits+fear,cost+cost"] {
        let mut problem = problem_of(name, 2, 3, 0, 0).unwrap();
        let states = |problem: &Problem| {
            let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, config(false));
            let tree = begin(&mut minds, problem, None).unwrap();
            let (mut unknown, mut by_state) = (0.0, std::collections::BTreeMap::new());
            for entry in &tree.nodes[0].entries {
                for &(s, w) in &entry.mass {
                    unknown += if matches!(minds.items[entry.item as usize].kind, Kind::Set) { w } else { 0.0 };
                    *by_state.entry(s).or_insert(0.0) += w;
                }
            }
            (unknown, by_state)
        };
        let (none, before) = states(&problem);
        assert!(none == 0.0 && (before.values().sum::<f64>() - 1.0).abs() < 1e-12, "{name}: {before:?}");
        for share in [0.05, 0.3] {
            problem.unknown = share;
            let (unknown, now) = states(&problem);
            assert!((unknown - share).abs() < 1e-12, "{name}: the unknown agent has {unknown} in the place of {share}");
            assert!(now.len() == before.len() && now.iter().zip(&before).all(|(x, y)| x.0 == y.0 && (x.1 - y.1).abs() < 1e-12), "{name}: {now:?} is not {before:?}");
        }
    }
}

#[test]
fn single_models_in_the_place_of_a_density() {
    run_densities(&[
        "small 2 2 1 0-60 0 drawn:6",
        "small 3 2 1 0-10 0 grid:3",
        "blind 2 2 1 0-30 0 drawn:5",
        "tiger-joint-v1 2 3 0 0-3 0 drawn:8",
        "tiger-joint-v3 2 3 2 0-3 0 even:7",
        "uav-v1 2 2 1 0-1 0 grid:4",
        "tiger-joint-v1 2 3 1 0-3 0.05 drawn:4",
        "uav-v4+own,post00x10+own,post22x10 2 2 1 0-1 0 grid:5",
        "tiger-joint-v1+gain+fear 2 2 1 0-1 0 mean:1",
    ]);
}

#[test]
fn a_threshold_in_the_place_of_the_widest_part() {
    run_densities(&[
        "small 2 2 1 0-59 0 all 4",
        "small 2 2 1 60-89 0 all 2",
        "small 3 2 1 0-9 0 all 4",
        "blind 2 2 1 0-9 0.05 all 4",
        "blind 2 3 1 0-9 0 all 8",
        "tiger-joint-v1 2 3 0 0-1 0 all 4",
        "tiger-joint-v3 2 2 2 0-3 0 all 4",
        "tiger-joint-v1+own+friend 2 2 1 0-1 0 all 4",
        "uav-v4+own,post00x10+own,post22x10 2 2 1 0-1 0 all 4",
        "uav-v4+own,post00x10+own,post22x10 2 2 1 0-1 0 grid:5 4",
        "tiger-joint-v3 2 3 2 0-3 0 even:7 4",
    ]);
}

#[test]
fn a_threshold_for_every_part() {
    run_densities(&[
        "small 2 2 1 0-59 0 all 4 every",
        "small 3 2 1 0-9 0 all 4 every",
        "blind 2 2 1 0-9 0.05 all 4 every",
        "blind 2 3 1 0-9 0 all 8 every",
        "tiger-joint-v1 2 3 0 0-1 0 all 4 every",
        "tiger-joint-v3 2 2 2 0-3 0 all 4 every",
        "tiger-joint-v1+gain+fear 2 2 1 0-1 0.1 all 4 every",
        "uav-v4+own,post00x10+own,post22x10 2 2 1 0-1 0 all 4 every",
        "uav-v4+own,post00x10+own,post22x10 2 2 1 0-1 0 grid:5 4 every",
        "tiger-joint-v3 2 3 2 0-3 0 even:7 4 every",
    ]);
}

#[test]
fn joined_models() {
    run_joined(&[
        "small 2 2 1 0-59",
        // Here a mistake shows that the others do not notice: open mass with different possible actions taken for the same.
        "small 2 2 1 182-182",
        "small 2 2 1 271-271",
        "small 2 2 1 351-351",
        "small 2 3 2 0-9",
        "small 3 2 1 0-9",
        "blind 2 2 0 0-19",
        "blind 2 3 1 0-14",
        "telling 2 2 1 0-39",
        "telling 2 3 0 0-14",
        "tiger-joint-v1 2 3 0 0-1",
        "tiger-joint-v3 2 2 2 0-3",
        "tiger-joint-v1+own+friend 2 2 1 0-1",
        "tiger-joint-v2+gain,cost+fear,cost 2 3 1 0-1",
        "uav-v4+own,post00x10+own,post22x10 2 2 1 0-1",
        "pe-r5-v1-exits+fear,cost,exit56x200+fear,cost,exit59x200 2 3 1 0-0",
    ]);
}

#[test]
fn joined_models_where_single_ones_take_the_place_of_a_density() {
    run_joined(&["small 2 2 1 0-60 0 drawn:6", "small 2 3 2 0-9 0 even:5", "small 3 2 1 0-10 0 grid:3", "blind 2 2 1 0-30 0 drawn:5", "tiger-joint-v1 2 3 1 0-3 0 drawn:8", "tiger-joint-v1+gain+fear 2 2 1 0-1 0 mean:1",
                 "uav-v4+own,post00x10+own,post22x10 2 2 1 0-1 0 grid:5"]);
}

/// Every number that bounds unsolved models by a plan's worst return, made again from the definition; also after observations that no solved model can cause.
#[test]
fn a_plan_returns_what_its_definition_says() {
    use crate::planner::one_search::joined::definition::{COMPARE, COMPARED, UNFORESEEN};
    use std::sync::atomic::Ordering::Relaxed;
    COMPARE.store(true, Relaxed);
    for line in ["telling 2 2 1 0-39", "telling 2 3 0 0-9", "small 2 2 1 0-9", "small 2 3 2 0-2", "blind 2 3 1 0-3", "tiger-joint-v3 2 2 2 0-0",
                 "uav-v4+own,post00x10+own,post22x10 2 2 1 0-0", "pe-r5-v1-exits+fear,cost,exit56x200+fear,cost,exit59x200 2 4 1 0-0"] {
        let before = (COMPARED.load(Relaxed), UNFORESEEN.load(Relaxed));
        run_joined(&[line]);
        let (compared, unforeseen) = (COMPARED.load(Relaxed) - before.0, UNFORESEEN.load(Relaxed) - before.1);
        println!("{line}: {compared} returns compared, {unforeseen} unforeseen observations");
        assert!(compared > 0 && (unforeseen > 0 || !line.starts_with("telling")), "{line}");
    }
    COMPARE.store(false, Relaxed);
}

#[test]
fn more_joined_models() {
    let Ok(lines) = std::env::var("DENSITY_CHECK") else { return };
    run_joined(&lines.split(';').collect::<Vec<_>>());
}

#[test]
fn more_densities() {
    let Ok(lines) = std::env::var("DENSITY_CHECK") else { return };
    run_densities(&lines.split(';').collect::<Vec<_>>());
}
