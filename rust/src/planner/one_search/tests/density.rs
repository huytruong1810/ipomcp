//! Decisions against infinitely many models (`cells.rs`), on the variants of the domains and on small domains made at random:
//!
//! - One model of the density is followed through its cells: at every history exactly one simplex holds it, what it believes there is what
//!   the corners say, and its exact set of best actions is what a closed cell claims, or inside what an open one leaves possible.
//! - A simplex has the part of the prior that its corners span, and the parts of a cell add up to it.
//! - Between two beliefs of the other agent the ends of all cells, over all its histories, divide the line into pieces on which a model
//!   does the same in every history. So the exact solver with one model for each piece has the exact values of the density: every round is held against them.
//!
//! `DENSITY_CHECK="DOMAIN CORNERS HORIZON STEPS SEEDS;..."` (SEEDS as FIRST-LAST) runs other problems with `cargo test ... more_densities`.

use super::super::cells::{Corner, Simplex};
use super::super::density::{anywhere, begin, config, decide, families, mixture, play, Family, Problem, LOSS};
use super::*;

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

fn problem_of(domain: &str, corners: usize, horizon: usize, steps: usize, seed: u64) -> Option<Problem> {
    let physics = physics_of(domain, seed);
    for attempt in 0..20 {
        let mut rng = PyRandom::from_text(&format!("density-test/{domain}/{corners}/{horizon}/{steps}/{seed}/{attempt}"));
        let families = if domain == "small" || rng.choice(2) == 0 && domain.starts_with("tiger") {
            random_families(&*physics, corners, &mut rng)
        } else {
            families(&*physics, domain, corners).ok()?
        };
        if let Ok(Some(history)) = play(&physics, horizon, &families, steps, &mut rng) {
            return Some(Problem { name: domain.into(), physics, horizon, families, history });
        }
    }
    None
}

/// The parts of the corners in a point of the simplex, by its place; None if the simplex is flat.
fn parts_at(simplex: &Simplex, place: &[f64]) -> Option<Vec<f64>> {
    let k = simplex.corners.len();
    let mut m: Vec<Vec<f64>> = (0..k).map(|d| simplex.corners.iter().map(|c| c.place[1 + d]).chain([place[1 + d]]).collect()).collect();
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
    let mut m: Vec<Vec<f64>> = simplex.corners.iter().map(|c| c.place[1..].to_vec()).collect();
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
    let f = rng.choice(problem.families.len());
    let family = &problem.families[f];
    let k = family.corners.len();
    let x = anywhere(rng, k);
    let place: Vec<f64> = std::iter::once(f as f64).chain(x.iter().copied()).collect();
    let mut model = others.model(&mixture(&family.corners, &x));
    let mut item = whole(minds, f, family)?;
    let mut seen = 0;
    // A model whose belief does not change any more comes after itself.
    while seen < 8 {
        // To the part that holds the model.
        let mut inside = None;
        loop {
            let holds = |minds: &Minds, item: u32| match minds.items[item as usize].kind {
                Kind::Cell(id) => minds.cells[1].simplices(id).iter().find_map(|s| parts_at(s, &place).filter(|p| p.iter().all(|&v| v >= -1e-12)).map(|p| (s.clone(), p))),
                _ => None,
            };
            if let Some(parts) = minds.items[item as usize].parts.clone() {
                let found: Vec<u32> = parts.iter().map(|p| p.0).filter(|&p| within(minds, p, &place)).collect();
                if found.len() != 1 {
                    return Err(format!("{} parts of item {item} hold the model at {place:?}", found.len()));
                }
                item = found[0];
                continue;
            }
            if let Kind::Cell(_) = minds.items[item as usize].kind {
                inside = Some(holds(minds, item).ok_or_else(|| format!("no simplex of item {item} holds the model at {place:?}"))?);
            }
            break;
        }
        // What it believes.
        let mut row: Vec<(u32, f64)> = Vec::new();
        match (&inside, &minds.items[item as usize].kind) {
            (Some((simplex, parts)), _) => {
                for (corner, part) in simplex.corners.iter().zip(parts).filter(|x| x.0.weight > 0.0) {
                    row.extend(minds.floor[1].support(corner.belief).iter().map(|&(s, p)| (s, part * corner.weight * p)));
                }
            }
            (None, &Kind::Point { belief, .. }) => row.extend(minds.floor[1].support(belief).iter()),
            _ => return Err(format!("item {item} is neither a cell nor a model")),
        }
        let total: f64 = row.iter().map(|x| x.1).sum();
        let mut left: FxHashMap<u32, f64> = FxHashMap::default();
        row.iter().for_each(|&(s, w)| *left.entry(s).or_default() += w / total);
        model.belief.as_ref().unwrap().mass.iter().for_each(|x| *left.entry(x.0).or_default() -= x.2);
        if left.values().any(|d| d.abs() > 1e-9) {
            return Err(format!("item {item}: the corners give the model at {place:?} another belief, by {left:?}"));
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

/// By family: the ends of all cells between two corners, over every history of the other agent up to the last step that counts. And the
/// volume of the cells that stay open, too small to be cut.
fn all_ends(problem: &Problem) -> Result<(Vec<Vec<f64>>, f64), String> {
    let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, config(true));
    let mut ends = vec![vec![0.0, 1.0]; problem.families.len()];
    let mut todo: Vec<(u32, usize)> = Vec::new();
    for (f, family) in problem.families.iter().enumerate() {
        todo.push((whole(&mut minds, f, family)?, problem.history.len() + problem.horizon));
    }
    let (mut seen, mut open): (FxHashMap<u32, usize>, f64) = (FxHashMap::default(), 0.0);
    while let Some((x, left)) = todo.pop() {
        if left == 0 || seen.get(&x).is_some_and(|&l| l >= left) {
            continue;
        }
        seen.insert(x, left);
        minds.close(x).map_err(|e| e.to_string())?;
        if let Some(parts) = minds.items[x as usize].parts.clone() {
            todo.extend(parts.iter().map(|p| (p.0, left)));
            continue;
        }
        if let Kind::Cell(id) = minds.items[x as usize].kind {
            if !minds.items[x as usize].done {
                open += minds.cells[1].simplices(id).iter().map(|s| s.volume).sum::<f64>();
            }
            for corner in minds.cells[1].simplices(id).iter().flat_map(|s| &s.corners) {
                ends[corner.place[0].round() as usize].push(corner.place[2]);
            }
        }
        if minds.items[x as usize].done {
            for a in bits(minds.items[x as usize].possible) {
                // This makes all that can come after `a`; no observation has this name.
                let _ = minds.advance(x, a, u32::MAX);
                todo.extend(minds.items[x as usize].next.iter().filter(|x| x.0.0 == a).map(|x| (*x.1, left - 1)));
            }
        }
    }
    ends.iter_mut().for_each(|x| x.sort_by(f64::total_cmp));
    Ok((ends, open))
}

/// The item of all models of a family.
fn whole(minds: &mut Minds, f: usize, family: &Family) -> Result<u32, String> {
    let (n, k) = (minds.side[1].n, family.corners.len());
    let corners = family.corners.iter().enumerate().map(|(c, b)| Corner {
        belief: minds.floor[1].model(b.clone(), n),
        weight: 1.0,
        place: std::iter::once(f as f64).chain((0..k).map(|x| (x == c) as u8 as f64)).collect(),
    });
    let corners = corners.collect();
    minds.region(1, corners, 1.0).map_err(|e| e.to_string())
}

/// The exact values of the own actions at the decision and the probability of what the agent has seen, from one model for each piece of the
/// line between two corners; `ends` by family.
fn exact_values(problem: &Problem, ends: &[Vec<f64>]) -> Result<(Vec<f64>, f64, usize), String> {
    let mut others = Others::new(&problem.physics, problem.horizon);
    let (mut rows, mut pieces) = (Vec::new(), 0);
    for (family, ends) in problem.families.iter().zip(ends) {
        for pair in ends.windows(2).filter(|p| p[1] - p[0] > 1e-13) {
            let middle = (pair[0] + pair[1]) / 2.0;
            let model = others.model(&mixture(&family.corners, &[1.0 - middle, middle]));
            rows.extend(family.prior.iter().map(|&(s, w)| (s, model.clone(), w * (pair[1] - pair[0]))));
            pieces += 1;
        }
    }
    let mut own = belief::model(&belief::frame(0, 2, &problem.physics), Some(belief::from_rows(rows).unwrap()));
    let mut probability = 1.0;
    for &(a, o) in &problem.history {
        let branches = others.exact.branches(&own, a).map_err(|e| e.to_string())?;
        let next = branches.successors.iter().find(|x| x.0 == o).ok_or("the history is impossible")?;
        (own, probability) = (next.2.clone(), probability * next.1);
    }
    let q = others.exact.q_values(&own, problem.horizon).map_err(|e| e.to_string())?;
    Ok((q.to_vec(), probability, pieces))
}

fn run(problem: &Problem, settle: bool, look: impl FnMut(&mut Minds, &Tree)) -> Result<(Minds, usize), String> {
    let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, config(settle));
    let mut tree = begin(&mut minds, problem, None).map_err(|e| e.to_string())?;
    match decide(&mut minds, &mut tree, look) {
        (x, loss, _) if loss <= LOSS => Ok((minds, x)),
        (_, loss, Err(e)) => Err(format!("given up at a loss of {loss}: {e}")),
        _ => unreachable!("it ends with a proof or an error"),
    }
}

/// The checks of one problem: models followed through cells, and rounds held against the exact values.
fn examine_density(problem: &Problem, seed: u64) -> Result<(u64, u64), String> {
    let mut others = Others::new(&problem.physics, problem.horizon);
    let mut rng = PyRandom::from_text(&format!("follow/{seed}"));
    let (mut seen, mut rounds) = (0, 0);
    for settle in [true, false] {
        let (mut minds, _) = run(problem, settle, |_, _| {})?;
        check_volumes(&minds)?;
        for _ in 0..40 {
            seen += follow(&mut minds, &mut others, problem, &mut rng)?;
        }
    }
    if problem.families[0].corners.len() != 2 {
        return Ok((seen, rounds));
    }
    let (ends, left_open) = all_ends(problem)?;
    let (q, probability, pieces) = exact_values(problem, &ends)?;
    for settle in [true, false] {
        let mut wrong = None;
        let largest = Minds::new(&problem.physics, problem.horizon, GAMMA, config(settle)).largest[0];
        let (_, chosen) = run(problem, settle, |minds, tree| {
            let n = q.len();
            // What the thin layers may add is charged when the search concludes, so it is allowed here. The pieces do not tell what the
            // models do in the cells that stay open.
            let slack = EPS * largest + 4.0 * largest * (minds.cells[1].thin + left_open);
            for x in 0..n {
                for b in (0..n).filter(|&b| b != x) {
                    let (claimed, true_one) = (tree.margin[x * n + b], (q[x] - q[b]) * probability);
                    if claimed > true_one + slack && wrong.is_none() {
                        wrong = Some(format!("settled {settle}: margin of {x} over {b} is {claimed}, but only {true_one} is true ({pieces} pieces)"));
                    }
                }
                let root = &tree.nodes[0];
                if !Minds::waits(tree) && wrong.is_none() {
                    let value = q[x] * probability;
                    if root.lo[x] > value + slack || root.up[x] < value - slack {
                        wrong = Some(format!("settled {settle}: action {x} is worth {value}, not between {} and {}", root.lo[x], root.up[x]));
                    }
                }
            }
            let best = q.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
            for a in bits(tree.verdict.certain) {
                if q[a] < best - 1e-9 * best.abs().max(1.0) - EPS && wrong.is_none() {
                    wrong = Some(format!("settled {settle}: action {a} is called best and is not: {q:?}"));
                }
            }
            rounds += 1;
        })?;
        if let Some(wrong) = wrong {
            return Err(wrong);
        }
        let best = q.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
        if best - q[chosen] > LOSS * largest + EPS * largest / probability {
            return Err(format!("settled {settle}: action {chosen} loses {}", best - q[chosen]));
        }
    }
    Ok((seen, rounds))
}

/// Runs lines "DOMAIN CORNERS HORIZON STEPS FIRST-LAST" and panics at the end if anything was wrong.
fn run_densities(lines: &[&str]) {
    let lines: Vec<String> = lines.iter().map(|x| x.to_string()).collect();
    let all = move || {
        let (mut problems, mut wrong) = (0, Vec::new());
        for line in &lines {
            let words: Vec<&str> = line.split_whitespace().collect();
            let number = |k: usize| words[k].parse::<usize>().unwrap();
            let (first, last) = words[4].split_once('-').unwrap();
            let (mut here, mut seen, mut rounds) = (0, 0, 0);
            for seed in first.parse::<u64>().unwrap()..=last.parse::<u64>().unwrap() {
                belief::reset();
                let Some(problem) = problem_of(words[0], number(1), number(2), number(3), seed) else { continue };
                here += 1;
                match examine_density(&problem, seed) {
                    Ok((s, r)) => (seen, rounds) = (seen + s, rounds + r),
                    Err(text) => wrong.push(format!("{line}, seed {seed}: {text}")),
                }
            }
            println!("{line}: {here} problems, models seen in {seen} cells, {rounds} rounds, {} wrong so far", wrong.len());
            problems += here;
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
    run_densities(&["small 2 2 1 0-59", "small 2 2 1 922-922", "small 3 2 1 0-14", "tiger-joint-v1 2 3 0 0-1", "tiger-joint-v3 2 2 2 0-3", "tiger-joint-v2 3 2 1 0-3"]);
}

#[test]
fn more_densities() {
    let Ok(lines) = std::env::var("DENSITY_CHECK") else { return };
    run_densities(&lines.split(';').collect::<Vec<_>>());
}
