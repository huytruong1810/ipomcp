//! Whole games of an agent that holds a density (`density/whole.rs`). The same seed plays the same game. The actions that are called best are the best
//! ones by the exact values, and no other one is as good. A search that keeps its store proves one of them after every number of moves, whatever it
//! chooses to work on; its first decision counts what a decision by itself counts. And the best actions against single models are those of the exact
//! solver with the same models.

use super::super::super::density::whole::{played, row, TIE};
use super::*;
use crate::run::Args;
use serde_json::Value as J;
use std::collections::BTreeMap;

/// The same problem after this history. The numbers of the observations belong to one physics, so all of them share it.
fn later(start: &Problem, history: &[(usize, u32)]) -> Problem {
    let families = start.families.iter().map(|f| Family { prior: f.prior.clone(), corners: f.corners.clone() }).collect();
    Problem { name: start.name.clone(), physics: start.physics.clone(), horizon: start.horizon, families, history: history.to_vec(), unknown: 0.0 }
}

/// The row of a whole game. None: a guard refused something, and then a search ended without a proof. Every other end without one is an error.
fn row_of(problem: Problem, args: &Args, points: Option<Points>) -> Result<Option<J>, String> {
    let found = J::from(row(problem, args, points)?);
    match found["error"].as_str() {
        None => Ok(Some(found)),
        Some(_) if found["until_then"]["guards"]["refused"].as_u64().unwrap() > 0 => {
            REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(None)
        }
        Some(e) => Err(e.to_string()),
    }
}

/// One game of at most so many moves; the number of its decisions.
fn examine(name: &str, corners: usize, horizon: usize, most: usize, seed: u64) -> Result<usize, String> {
    let Some(start) = problem_of(name, corners, horizon, 0, seed) else { return Ok(0) };
    let after = |history: &[(usize, u32)]| later(&start, history);
    let play = || played(&mut after(&[]), most, &mut PyRandom::from_text(&format!("whole/{name}/{seed}")), &config(false), None).map_err(|e| e.to_string());
    let game = match play() {
        // Without aims the guards accept no tie of actions with different laws, and then no action is proven.
        Err(e) if name == "blind" && e.contains("the tolerance for ties itself") => {
            REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(0);
        }
        game => game?,
    };
    if game != play()? {
        return Err("the same seed plays another game".into());
    }
    let (n, largest) = (start.physics.n_actions(0), Minds::new(&start.physics, horizon, GAMMA, config(false)).largest[0]);
    let set = |actions: &[usize]| actions.iter().fold(0u32, |m, a| m | 1 << a);
    let mut truths = Vec::new();
    for (steps, (good, unsure)) in game.best.iter().enumerate() {
        let problem = after(&game.history[..steps]);
        let (pieces, open) = all_pieces(&problem)?;
        let (q, probability) = exact_values(&problem, &pieces, 0)?;
        let best = q.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
        let slack = (EPS + 4.0 * open) * largest / probability;
        for a in 0..n {
            let short = best - q[a];
            if set(good) >> a & 1 == 1 && short > (TIE + LOSS) * largest + slack {
                return Err(format!("after {steps} moves: action {a} is called best and loses {short}"));
            }
            if (set(good) | set(unsure)) >> a & 1 == 0 && short <= EPS {
                return Err(format!("after {steps} moves: action {a} is as good as the best one and nobody says so: {q:?}"));
            }
        }
        truths.push((q, best, LOSS * largest + slack));
    }
    let args = |text: &str| Args::parse(&text.split_whitespace().map(str::to_string).collect::<Vec<_>>());
    let joined = ["--joined", "--joined --threshold 2 --joined-steps 1", "--joined --threshold 1e300 --every --earliest", "--joined --threshold 1e300 --joined-least 1 --leader-first", "--joined --settle", "--joined --settle --joined-open widest"];
    let older = [("", false, None), ("--threshold 4", false, Some(Fall::new(4.0, false))), ("--threshold 1e300 --every", false, Some(Fall::new(1e300, true))), ("--settle", true, None)];
    for (text, settle, fall) in older.into_iter().chain(joined.map(|text| (text, false, None))) {
        let Some(found) = row_of(after(&game.history), &args(&format!("--game {text}")), None)? else { continue };
        let steps = found["game"].as_array().unwrap();
        if steps.len() != truths.len() {
            return Err(format!("{text}: {} decisions in the place of {}", steps.len(), truths.len()));
        }
        let mut before = 0;
        for (k, (step, (q, best, may))) in steps.iter().zip(&truths).enumerate() {
            let a = start.physics.action_index(0, step["returned_action"].as_str().unwrap()).unwrap();
            let now = step["everything"].as_u64().unwrap();
            if step["proven"] != true || best - q[a] > *may || now < before {
                return Err(format!("{text}, after {k} moves: {step}, the values are {q:?}"));
            }
            before = now;
        }
        if text.starts_with("--joined") {
            continue;
        }
        let (minds, _) = run(&start, None, settle, fall, |_, _| {})?;
        let alone = minds.counts.all() + minds.table_counts().iter().sum::<u64>();
        if steps[0]["everything"] != alone {
            return Err(format!("{text}: the first decision counts {}, by itself {alone}", steps[0]["everything"]));
        }
    }
    // With aims single models have a certificate only if all weights are worked out at once.
    let once = if name.contains('+') { " --at-once --vectors 2" } else { "" };
    for (text, points) in [("--mean", Points::Mean), ("--grid 1", Points::Grid(1)), ("--grid 3", Points::Grid(3)), ("--grid 3 --threshold 4", Points::Grid(3)), ("--mean --joined", Points::Mean), ("--grid 3 --joined", Points::Grid(3)), ("--grid 3 --joined --settle", Points::Grid(3))] {
        let text = &format!("{text}{once}");
        let mut truth = Vec::new();
        for steps in 0..game.best.len() {
            let problem = after(&game.history[..steps]);
            let pieces: Vec<Pieces> = (problem.families.iter().enumerate())
                .map(|(f, family)| {
                    let places = points.places(f, family.corners.len());
                    let part = 1.0 / places.len() as f64;
                    places.into_iter().map(|place| (place, part)).collect()
                })
                .collect();
            truth.push(exact_values(&problem, &pieces, 0));
        }
        let found = match row_of(after(&game.history), &args(&format!("--game --ties {text}")), Some(points)) {
            Ok(Some(found)) => found,
            Ok(None) => continue,
            // A tie at the tolerance itself, for the exact solver too.
            Err(e) if e.contains("Unsupported") && truth.iter().any(|x| x.as_ref().is_err_and(|e| e.starts_with(NO_VALUES))) => continue,
            Err(e) => return Err(format!("{text}: {e}")),
        };
        let steps = found["game"].as_array().unwrap();
        for (k, truth) in truth.into_iter().enumerate() {
            let (q, _) = match truth {
                Ok(truth) => truth,
                // Impossible for i: the row says so and ends. Impossible for one of the models: the search may not have met it, but it says nothing else.
                Err(e) if e.ends_with(NOT_SEEN) && (steps.len() != k + 1 || steps[k]["impossible"] != true) => {
                    return Err(format!("{text}, after {k} moves: nobody says that this is impossible, {} decisions", steps.len()))
                }
                Err(e) if e.starts_with(NO_VALUES) => break,
                Err(e) => return Err(e),
            };
            let step = steps.get(k).ok_or(format!("{text}: no decision after {k} moves"))?;
            if step["impossible"] == true {
                return Err(format!("{text}, after {k} moves: called impossible, the values are {q:?}"));
            }
            let best = q.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
            let index = |name: &J| start.physics.action_index(0, name.as_str().unwrap()).unwrap();
            let named = step["best"].as_array().unwrap().iter().fold(0u32, |m, name| m | 1 << index(name));
            let wrong = (0..n).find(|&a| if named >> a & 1 == 1 { best - q[a] > EPS * largest } else { best - q[a] < 1e-12 * largest });
            if step["proven"] != true || best - q[index(&step["returned_action"])] > (LOSS + EPS) * largest || wrong.is_some() {
                return Err(format!("{text}, after {k} moves: {step}, the values are {q:?}"));
            }
        }
    }
    Ok(game.best.len())
}

/// What agent i has seen can be impossible for the average goal. Both searches say so at the first decision where it is, and the row ends there.
#[test]
fn what_no_model_explains_is_told() {
    let all = || {
        let mut told = 0;
        for (name, seed) in ["uav-v1+own,post02x20+own,post22x20", "uav-v2+own,post00x20+own,post02x20"].into_iter().flat_map(|name| (0..30).map(move |seed| (name, seed))) {
            belief::reset();
            let start = problem_of(name, 2, 2, 0, seed).unwrap();
            let game = played(&mut later(&start, &[]), 5, &mut PyRandom::from_text(&format!("whole/{name}/{seed}")), &config(false), None).unwrap();
            let average: Vec<Pieces> = start.families.iter().enumerate().map(|(f, family)| Points::Mean.places(f, family.corners.len()).into_iter().map(|place| (place, 1.0)).collect()).collect();
            let impossible = |steps: &usize| exact_values(&later(&start, &game.history[..*steps]), &average, 0).is_err_and(|e| e.ends_with(NOT_SEEN));
            let first = (0..game.best.len()).find(impossible);
            for text in ["--game --mean", "--game --mean --settle", "--game --mean --joined", "--game --mean --joined --settle"] {
                let args = Args::parse(&format!("{text} --at-once --vectors 2").split_whitespace().map(str::to_string).collect::<Vec<_>>());
                let found = row_of(later(&start, &game.history), &args, Some(Points::Mean)).unwrap().unwrap();
                let steps = found["game"].as_array().unwrap();
                let says = steps.iter().position(|step| step["impossible"] == true);
                assert_eq!((says, steps.len()), (first, first.map_or(game.best.len(), |k| k + 1)), "{name}, seed {seed}, {text}");
            }
            told += first.is_some() as usize;
        }
        println!("{told} histories that the average goal cannot explain");
        assert!(told > 0);
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(all).unwrap().join().unwrap();
}

#[test]
fn whole_games_with_a_density() {
    let all = || {
        let (mut decisions, mut wrong) = (0, Vec::new());
        for (name, corners, horizon, most, seeds) in [
            ("small", 2, 2, 3, 0..30),
            ("small", 3, 2, 2, 0..4),
            ("blind", 2, 2, 3, 0..12),
            ("tiger-joint-v1", 2, 2, 3, 0..3),
            ("tiger-joint-v1+gain+fear", 2, 2, 2, 0..2),
            ("uav-v4+own,post00x10+own,post22x10", 2, 2, 2, 0..2),
            ("pe-r5-v1-exits+fear,cost,exit56x200+fear,cost,exit59x200", 2, 3, 2, 0..1),
        ] {
            for seed in seeds {
                belief::reset();
                match examine(name, corners, horizon, most, seed) {
                    Ok(count) => decisions += count,
                    Err(text) => {
                        println!("  WRONG {name}, seed {seed}: {}", text.chars().take(700).collect::<String>());
                        wrong.push(format!("{name}, seed {seed}: {text}"));
                    }
                }
            }
            let refused = REFUSED.swap(0, std::sync::atomic::Ordering::Relaxed);
            println!("{name}: {decisions} decisions so far, {} games wrong, {refused} rows without a proof after a refusal", wrong.len());
        }
        assert!(decisions > 60 && wrong.is_empty(), "{} games are wrong, the first: {}", wrong.len(), wrong.first().map_or("", |x| x));
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(all).unwrap().join().unwrap();
}

/// Agent i's values where every action of the other agent is equally likely in every step: plain look-ahead over what it believes about the states. The
/// belief need not add up to 1.
fn against_noise(physics: &dyn Physics, belief: &BTreeMap<u32, f64>, steps: usize) -> Vec<(f64, BTreeMap<u32, BTreeMap<u32, f64>>)> {
    let n = physics.n_actions(1);
    let act = |a: usize| {
        let (mut value, mut after) = (0.0, BTreeMap::<u32, BTreeMap<u32, f64>>::new());
        for ((&s, &w), b) in belief.iter().flat_map(|x| (0..n).map(move |b| (x, b))) {
            for t in physics.transition(s, [a, b]).iter() {
                let p = w * t.p / n as f64;
                value += p * t.r[0];
                if t.p > 0.0 && !physics.terminal(t.to) {
                    physics.observe(t.to, [a, b], 0).iter().for_each(|&(o, q)| *after.entry(o).or_default().entry(t.to).or_default() += p * q);
                }
            }
        }
        if steps > 1 {
            value += GAMMA * after.values().map(|b| against_noise(physics, b, steps - 1).iter().fold(f64::NEG_INFINITY, |m, x| m.max(x.0))).sum::<f64>();
        }
        (value, after)
    };
    (0..physics.n_actions(0)).map(act).collect()
}

#[test]
fn the_other_agent_as_noise() {
    let mut read = 0;
    for (domain, corners, horizon, steps, seeds) in [("small", 2, 3, 2, 12), ("blind", 2, 2, 1, 6), ("tiger-joint-v1", 2, 3, 3, 4), ("tiger-joint-v2+gain,cost+fear,cost", 2, 3, 3, 3), ("uav-v1+own,post00x10+own,post02x10", 2, 2, 2, 3), ("pe-r5-v1-exits+fear,cost,exit56x200+fear,cost,exit59x200", 2, 3, 2, 1)] {
        for seed in 0..seeds {
            let Some(problem) = problem_of(domain, corners, horizon, steps, seed) else { continue };
            let physics = problem.physics.clone();
            let mut belief: BTreeMap<u32, f64> = BTreeMap::new();
            problem.families.iter().flat_map(|f| f.prior.iter()).for_each(|&(s, w)| *belief.entry(s).or_default() += w);
            let history = problem.history.clone();
            let args = Args::parse(&"--game --noise --ties --threshold 4".split_whitespace().map(str::to_string).collect::<Vec<_>>());
            let found = row_of(problem, &args, Some(Points::Noise)).unwrap().unwrap();
            let game = found["game"].as_array().unwrap();
            assert!(game.len() == history.len() + 1, "{domain}, seed {seed}: {} decisions", game.len());
            for (t, step) in game.iter().enumerate() {
                let q = against_noise(&*physics, &belief, horizon);
                let whole: f64 = belief.values().sum();
                let best = q.iter().fold(f64::NEG_INFINITY, |m, x| m.max(x.0));
                let loss = |a: usize| (best - q[a].0) / whole;
                let named: Vec<usize> = step["best"].as_array().unwrap().iter().map(|x| physics.action_index(0, x.as_str().unwrap()).unwrap()).collect();
                let returned = physics.action_index(0, step["returned_action"].as_str().unwrap()).unwrap();
                assert!(step["proven"] == true && loss(returned) < 1e-3, "{domain}, seed {seed}, after {t} steps: action {returned} loses {}", loss(returned));
                for a in 0..q.len() {
                    // What lies between is a tie for one of the two and none for the other.
                    assert!(if named.contains(&a) { loss(a) < 1e-6 } else { loss(a) > 1e-10 }, "{domain}, seed {seed}, after {t} steps: action {a} loses {}, the best ones are {named:?}", loss(a));
                }
                read += 1;
                if let Some(&(a, o)) = history.get(t) {
                    belief = q[a].1[&o].clone();
                }
            }
        }
    }
    assert!(read > 60, "only {read} decisions");
}
