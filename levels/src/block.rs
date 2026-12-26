//! The lines of a problem, their checks and their files (annex 3, sections 2 and 3).

use std::collections::BTreeSet;
use std::path::Path;
use std::rc::Rc;

use rustc_hash::FxHashMap;
use serde_json::{Map, Value as J, json};

use crate::fault::fault;
use crate::game::{Domain, Game, Rules};
use crate::play::{Got, Planner, Real, Types, always_random};
use crate::solve::{Solver, Start};
use crate::whole::gcd;

pub const PLANNERS: [&str; 6] = ["full", "one", "one or noise", "zero", "noise", "random"];
/// The probability of level 1: its name in the files, numerator and denominator.
pub const WEIGHTS: [(&str, u64, u64); 6] = [("1", 1, 1), ("3/4", 3, 4), ("1/2", 1, 2), ("9/29", 9, 29), ("1/4", 1, 4), ("0", 0, 1)];
const RETURNS: f64 = 1e-6;
const PROBABILITIES: f64 = 1e-9;

/// The true weights of noise, level 0 and level 1: 2(1-w)/5, 3(1-w)/5 and w, in whole numbers.
pub fn true_types(w: usize) -> Types {
    let (_, n, d) = WEIGHTS[w];
    lowest([2 * (d - n), 3 * (d - n), 5 * n])
}

/// The weights that a planner gives them; None for the one that acts at random.
pub fn held_types(planner: &str, w: usize) -> Option<Types> {
    let [noise, zero, one] = true_types(w);
    Some(lowest(match planner {
        "full" => [noise, zero, one],
        "one" => [0, 0, 1],
        "one or noise" => [noise, 0, one],
        "zero" => [0, 1, 0],
        "noise" => [1, 0, 0],
        "random" => return None,
        _ => panic!("no such planner: {planner}"),
    }))
}

fn lowest(t: Types) -> Types {
    let g = gcd(gcd(t[0], t[1]), t[2]);
    t.map(|k| k / g)
}

fn shares(t: Types) -> [f64; 3] {
    let all: u64 = t.iter().sum();
    t.map(|k| k as f64 / all as f64)
}

/// One line. `gain` is what a rescue adds, summed up directly; it goes to a file of its own.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub planner: &'static str,
    pub w: usize,
    pub by_type: [f64; 3],
    pub got: Got,
    pub value: Option<f64>,
}

// ---------------------------------------------------------------- problems

pub struct Problem {
    pub id: String,
    pub physics: Rc<dyn ipomcp::physics::Physics>,
    pub game: Rc<Game>,
    pub start: Start,
}

/// The line of a problem in the file of the draw.
pub fn problem(line: &str) -> Problem {
    let j: J = serde_json::from_str(line).unwrap();
    let weights: Vec<u64> = j["weights"].as_array().unwrap().iter().map(|w| w.as_u64().unwrap()).collect();
    assert_eq!(weights.iter().sum::<u64>(), 1 << 53);
    assert_eq!(j["of"].as_u64(), Some(1 << 53));
    let states = j["states"].as_array().unwrap();
    let cell = |v: &J| { let (r, c) = v.as_str().unwrap().split_once(',').unwrap(); (r.parse::<i64>().unwrap(), c.parse::<i64>().unwrap()) };
    let (domain, states): (Domain, Vec<u32>) = match j["domain"].as_str().unwrap() {
        "tiger" => {
            let d = Domain::tiger();
            let all = states.iter().map(|s| d.tiger_state(match s.as_str().unwrap() { "TL" => 0, "TR" => 1, other => panic!("no such state: {other}") })).collect();
            (d, all)
        }
        "uav" => {
            let d = Domain::uav();
            let all = states.iter().map(|s| d.uav_state(cell(&j["uav"]), cell(s))).collect();
            (d, all)
        }
        "pe" => {
            let d = Domain::pursuit();
            let all = states.iter().map(|s| d.pursuit_state(j["chaser"].as_i64().unwrap(), j["runner"].as_i64().unwrap(), s.as_i64().unwrap())).collect();
            (d, all)
        }
        other => panic!("no such domain: {other}"),
    };
    // a state with weight 0 is left out of every sum
    let some: Vec<(u32, u64)> = states.into_iter().zip(weights).filter(|s| s.1 > 0).collect();
    let (game, start) = tables(&domain, &some);
    Problem { id: j["id"].as_str().unwrap().to_string(), physics: domain.physics, game, start }
}

/// The tables of a game and the start in their numbers.
pub fn tables(rules: &dyn Rules, states: &[(u32, u64)]) -> (Rc<Game>, Start) {
    let game = Rc::new(Game::new(rules, &states.iter().map(|s| s.0).collect::<Vec<_>>()));
    let known = states.iter().map(|s| rules.known(s.0)).collect();
    let start = Start { states: states.iter().map(|&(s, w)| (game.state(s), w)).collect(), known };
    (game, start)
}

// ---------------------------------------------------------------- lines

/// Works out one line after the other. `begin` gets the key before the work on it begins.
pub fn lines(solver: &mut Solver, start: &Start, variation: bool, ws: &[usize], mut begin: impl FnMut(&str, &str, &Solver)) -> Vec<Line> {
    let models = solver.types(start, variation);
    let single: Vec<Real> = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].into_iter().map(|t| Real::new(solver, start, &models, t)).collect();
    let mut kept: FxHashMap<Types, (Planner, [f64; 3])> = FxHashMap::default();
    let mut out = Vec::new();
    for planner in PLANNERS {
        for &w in ws {
            begin(planner, WEIGHTS[w].0, solver);
            let real = Real::new(solver, start, &models, true_types(w));
            let Some(types) = held_types(planner, w) else {
                let by_type = [0, 1, 2].map(|k| always_random(solver, &single[k]).mean);
                out.push(Line { planner, w, by_type, got: always_random(solver, &real), value: None });
                continue;
            };
            let (mut own, by_type) = kept.remove(&types).unwrap_or_else(|| {
                let mut own = Planner::new(solver, start, &models, types);
                let by_type = [0, 1, 2].map(|k| own.play(solver, &single[k]).mean);
                (own, by_type)
            });
            let mut got = own.play(solver, &real);
            if fault("agent 0 knows the level of j") {
                let parts = [0, 1, 2].map(|k| { let mut t = [0; 3]; t[k] = 1; Planner::new(solver, start, &models, t).play(solver, &single[k]) });
                got = weighted(&parts, shares(true_types(w)));
            }
            if fault("ties are broken for each hidden level by itself") {
                let parts = [0, 1, 2].map(|k| own.play(solver, &single[k]));
                got.ties = weighted(&parts, shares(true_types(w))).ties;
            }
            out.push(Line { planner, w, by_type, got, value: Some(own.value) });
            if types.iter().filter(|&&k| k > 0).count() == 1 {
                kept.insert(types, (own, by_type));          // the same planner stands in several rows
            }
        }
    }
    out
}

fn weighted(parts: &[Got; 3], w: [f64; 3]) -> Got {
    let mean = |of: fn(&Got) -> f64| (0..3).map(|k| w[k] * of(&parts[k])).sum();
    Got { mean: mean(|g| g.mean), ties: [mean(|g| g.ties[0]), mean(|g| g.ties[1])], rescue: mean(|g| g.rescue), lost: [mean(|g| g.lost[0]), mean(|g| g.lost[1])], gain: mean(|g| g.gain) }
}

// ---------------------------------------------------------------- checks

/// Checks 2 to 9 of annex 3, section 3. Check 1 is made at every step, check 10 at every decision near the limit of a tie. The number of comparisons, or the first that fails.
pub fn check(lines: &[Line], variation: bool) -> Result<usize, String> {
    let mut done = 0;
    let mut hold = |ok: bool, number: usize, line: &Line| { done += 1; if ok { Ok(()) } else { Err(format!("check {number}, {} at w = {}", line.planner, WEIGHTS[line.w].0)) } };
    let near = |a: f64, b: f64| (a - b).abs() <= RETURNS;
    let find = |planner: &str, w: usize| lines.iter().find(|l| l.planner == planner && l.w == w).unwrap();
    for l in lines {
        let (g, own) = (&l.got, shares(held_types(l.planner, l.w).unwrap_or([1, 1, 1])));
        let truth = shares(true_types(l.w));
        let numbers = l.by_type.iter().chain([&g.mean, &g.ties[0], &g.ties[1], &g.rescue, &g.lost[0], &g.lost[1]]).chain(l.value.as_ref());
        for x in numbers {
            hold(x.is_finite(), 0, l)?;
        }
        hold(l.value.is_none() == (l.planner == "random"), 0, l)?;
        if let Some(value) = l.value {
            let earns = match l.planner {
                "full" => g.mean,
                "one" => l.by_type[2],
                "zero" => l.by_type[1],
                "noise" => l.by_type[0],
                _ => own[0] * l.by_type[0] + own[2] * l.by_type[2],
            };
            hold(near(value, earns), 2, l)?;
        }
        hold(near(g.mean, (0..3).map(|k| truth[k] * l.by_type[k]).sum()), 3, l)?;
        let ceiling = find("full", l.w).value.unwrap();
        for x in [g.mean, g.ties[0], g.ties[1], g.rescue] {
            hold(x <= ceiling + RETURNS, 4, l)?;
        }
        hold(g.ties[0] <= g.mean + RETURNS && g.mean <= g.ties[1] + RETURNS, 5, l)?;
        if l.planner == "random" {
            hold(near(g.ties[0], g.mean) && near(g.ties[1], g.mean), 5, l)?;
        }
        let first = lines.iter().find(|k| k.planner == l.planner).unwrap();
        if ["one", "zero", "noise", "random"].contains(&l.planner) {
            hold((0..3).all(|k| near(l.by_type[k], first.by_type[k])), 7, l)?;
        }
        if ["full", "noise", "one or noise", "random"].contains(&l.planner) {
            hold(g.lost[0] == 0.0, 8, l)?;
        }
        if WEIGHTS[l.w].1 == 0 || variation {
            hold(g.lost[1] == 0.0, 8, l)?;
        }
        hold(g.lost.iter().all(|&p| (-PROBABILITIES..=1.0 + PROBABILITIES).contains(&p)), 1, l)?;
        hold(g.rescue >= g.mean - RETURNS && (g.lost[0] > 0.0 || near(g.rescue, g.mean)), 9, l)?;
    }
    let mut alike = |a: &Line, b: &Line| {
        let (value, g, h) = (near(a.value.unwrap(), b.value.unwrap()), &a.got, &b.got);
        let returns = (0..3).all(|k| near(a.by_type[k], b.by_type[k])) && near(g.mean, h.mean) && (0..2).all(|k| near(g.ties[k], h.ties[k])) && near(g.rescue, h.rescue);
        hold(value && returns && (0..2).all(|k| (g.lost[k] - h.lost[k]).abs() <= PROBABILITIES), 6, a)
    };
    if !variation {
        let (first, last) = (0, WEIGHTS.len() - 1);
        alike(find("one", first), find("full", first))?;
        alike(find("one or noise", first), find("full", first))?;
        alike(find("one or noise", last), find("noise", last))?;
    }
    Ok(done)
}

// ---------------------------------------------------------------- files

fn json_line(id: &str, horizon: usize, variation: bool, l: &Line) -> J {
    let g = &l.got;
    json!({"problem": id, "horizon": horizon, "variation": variation, "planner": l.planner, "w": WEIGHTS[l.w].0, "by_type": l.by_type,
           "mean": g.mean, "ties": g.ties, "lost": g.lost, "rescue": g.rescue, "value": l.value})
}

const FIELDS: [&str; 11] = ["problem", "horizon", "variation", "planner", "w", "by_type", "mean", "ties", "lost", "rescue", "value"];

/// Reads a file back: exactly the keys of the block, exactly the fields, and every number the same double as before.
fn read_back(text: &str, id: &str, horizon: usize, variation: bool, lines: &[Line], ws: &[usize]) -> Result<usize, String> {
    let mut left: BTreeSet<(String, String)> = PLANNERS.iter().flat_map(|p| ws.iter().map(|&w| (p.to_string(), WEIGHTS[w].0.to_string()))).collect();
    let mut n = 0;
    for text in text.lines() {
        let line: Map<String, J> = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if !line.keys().map(String::as_str).eq(FIELDS) {
            return Err("files: other fields".into());
        }
        let key = (line["planner"].as_str().ok_or("files: a type")?.to_string(), line["w"].as_str().ok_or("files: a type")?.to_string());
        if !left.remove(&key) {
            return Err("files: a key that is there twice or does not belong here".into());
        }
        let old = lines.iter().find(|l| l.planner == key.0 && WEIGHTS[l.w].0 == key.1).unwrap();
        let g = &old.got;
        let numbers = |v: &J| -> Option<Vec<u64>> { v.as_array()?.iter().map(|x| x.as_f64().map(f64::to_bits)).collect() };
        let bits = |v: &[f64]| Some(v.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        let one = |v: &J| v.as_f64().map(f64::to_bits);
        let same = line["problem"] == id && line["horizon"] == horizon && line["variation"] == variation
            && numbers(&line["by_type"]) == bits(&old.by_type) && numbers(&line["ties"]) == bits(&g.ties) && numbers(&line["lost"]) == bits(&g.lost)
            && one(&line["mean"]) == Some(g.mean.to_bits()) && one(&line["rescue"]) == Some(g.rescue.to_bits())
            && line["value"].is_null() == old.value.is_none() && one(&line["value"]) == old.value.map(f64::to_bits);
        if !same {
            return Err("files: a number that is read back as another one".into());
        }
        n += 1;
    }
    if left.is_empty() { Ok(n) } else { Err("files: a key is missing".into()) }
}

/// Writes a block under a name that ends in .part, reads it back, and only then gives it its name.
pub fn write(folder: &Path, id: &str, horizon: usize, variation: bool, lines: &[Line], ws: &[usize]) -> Result<usize, String> {
    let name = format!("{id}.{}.jsonl", if variation { "variation" } else { "base" });
    let mut text: Vec<String> = lines.iter().map(|l| json_line(id, horizon, variation, l).to_string() + "\n").collect();
    if fault("a line is there twice") {
        text.push(text.last().unwrap().clone());
    }
    if fault("a line is missing") {
        text.pop();
    }
    let part = folder.join(format!("{name}.part"));
    let say = |e: std::io::Error| format!("{name}: {e}");
    std::fs::write(&part, text.concat()).map_err(say)?;
    let n = read_back(&std::fs::read_to_string(&part).map_err(say)?, id, horizon, variation, lines, ws)?;
    // what a rescue adds, summed up where agent 0 gets lost: for the precision of the conditional numbers (annex 3, section 5)
    let direct: String = lines.iter().filter(|l| l.got.lost[0] > 0.0)
        .map(|l| json!({"problem": id, "horizon": horizon, "variation": variation, "planner": l.planner, "w": WEIGHTS[l.w].0, "lost": l.got.lost[0], "added": l.got.gain}).to_string() + "\n").collect();
    std::fs::write(folder.join(format!("{id}.{}.added", if variation { "variation" } else { "base" })), direct).map_err(say)?;
    std::fs::rename(&part, folder.join(&name)).map_err(say)?;
    Ok(n)
}
