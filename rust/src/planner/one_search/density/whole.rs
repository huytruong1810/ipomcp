//! Whole games of an agent i that holds a density over the models of the other one (`density.rs`). It decides at every step with one store, so
//! that nothing is solved twice, and performs one of its best actions.
//!
//! - `ipomcp density games FOLDER --domain NAME --corners K --count N [--from SEED] [--most 8] [--limit N] [--at-once [--vectors K]]` plays them, one for each seed. The other agent is
//!   drawn from the density and performs one of its best actions, i one of its own against the whole density; if several are best, each is as
//!   likely as the others. A game goes on until the domain ends it or until so many moves are made. The file holds the moves before the last
//!   decision, whether the domain ended the game, and the best actions of i at every step (`perhaps_best`: the question was given up).
//! - `ipomcp density FILE.json --game [options of a decision]` decides them again: the counts after every decision include all before it. With
//!   `--ties` also all best actions against the models that are kept (`--mean`, `--grid N`, `--points N`, `--noise`), from searches of their own that share one
//!   store and the limit of the row; where they end without an answer there is no `best`, and `ties_end` says why. If none of these models can explain what
//!   was seen, the row ends there (`impossible`).

use super::*;
use crate::planner::one_search::guards::TOO_MUCH;
use crate::planner::one_search::joined::{Opening, KINDS};

/// Actions whose difference is not told from 0 up to this part of the largest return are equally good.
pub const TIE: f64 = 1e-4;
/// Products spent on the question whether an action is as good as the one that is proven to be best. Without an answer it is not performed.
const ASKED: u64 = 200_000_000;

#[derive(PartialEq)]
pub struct Game {
    pub history: Vec<(usize, u32)>,
    /// Whether the last action ended the episode.
    pub ended: bool,
    /// By decision: the best actions of i, and those that may be as good.
    pub best: Vec<(Vec<usize>, Vec<usize>)>,
}

/// The actions that are as good as `x`, which a search has proven to be best and left with these margins, and those that may be.
fn as_good(problem: &Problem, x: usize, t: &Tree, base: &Config) -> Result<(Vec<usize>, Vec<usize>), Error> {
    let n = problem.physics.n_actions(0);
    let (mut good, mut open) = (vec![x], Vec::new());
    for b in (0..n).filter(|&b| b != x && t.verdict.possible >> b & 1 == 1 && t.proven[x * n + b] <= 0.0) {
        let mut all = Minds::new(&problem.physics, problem.horizon, GAMMA, Config { all: true, ..base.clone() });
        all.cap = Cap { products: ASKED, ..Cap::NONE };
        let mut tree = begin(&mut all, problem, None)?;
        match all.difference(&mut tree, x, b, TIE) {
            Ok((least, _)) if least <= 0.0 => good.push(b),
            Ok(_) => {}
            Err(_) => open.push(b),
        }
    }
    good.sort_unstable();
    Ok((good, open))
}

/// All best actions against finitely many models.
fn against(minds: &mut Minds, problem: &Problem, points: Points) -> Result<Vec<usize>, Error> {
    let mut tree = begin(minds, problem, Some(points))?;
    while !minds.step(&mut tree, false, true, None)? {}
    minds.charged(problem.history.len())?;
    if minds.beyond() > 0.0 { Err(Error::Unsupported(TOO_MUCH.into())) } else { Ok(bits(tree.verdict.certain).collect()) }
}

/// A game of at most so many moves, by the numbers that `rng` draws. How the searches work (`base`) changes nothing in it. It is given up when they
/// have made more than `limit` products and look-ups.
pub fn played(problem: &mut Problem, most: usize, rng: &mut PyRandom, base: &Config, limit: Option<u64>) -> Result<Game, Error> {
    let physics = problem.physics.clone();
    let mut single = Minds::new(&physics, problem.horizon, GAMMA, Config::default());
    let mut own = Minds::new(&physics, problem.horizon, GAMMA, base.clone());
    own.cap = limit.map_or(Cap::NONE, |products| Cap { products, ..Cap::NONE });
    let weights: Vec<f64> = problem.families.iter().map(|f| f.prior.iter().map(|x| x.1).sum()).collect();
    let family = &problem.families[rng.choices(&weights, 1)[0]];
    let mut state = family.prior[rng.choices(&family.prior.iter().map(|x| x.1).collect::<Vec<_>>(), 1)[0]].0;
    let x = anywhere(rng, family.corners.len());
    let mut model = single.point_item(1, mixture(&family.corners, &x));
    let mut best = Vec::new();
    loop {
        let mut tree = begin(&mut own, problem, None)?;
        tree.fall = Some(Fall::new(4.0, false));
        let (leader, _, end) = decide(&mut own, &mut tree, &states_at_first(problem), |_, _| {});
        end?;
        let mine = as_good(problem, leader, &tree, base)?;
        let a = mine.0[rng.choice(mine.0.len())];
        best.push(mine);
        single.close(model)?;
        let theirs: Vec<usize> = bits(single.items[model as usize].possible).collect();
        let b = theirs[rng.choice(theirs.len())];
        let law = physics.transition(state, [a, b]);
        state = law[rng.choices(&law.iter().map(|t| t.p).collect::<Vec<_>>(), 1)[0]].to;
        let ended = physics.terminal(state);
        if ended || best.len() == most {
            return Ok(Game { history: problem.history.clone(), ended, best });
        }
        let seen = [0, 1].map(|k| {
            let law = physics.observe(state, [a, b], k);
            law[rng.choices(&law.iter().map(|o| o.1).collect::<Vec<_>>(), 1)[0]].0
        });
        problem.history.push((a, seen[0]));
        model = single.advance(model, b, seen[1])?;
    }
}

fn named(physics: &dyn Physics, actions: &[usize]) -> J {
    J::from(actions.iter().map(|&a| physics.action_name(0, a)).collect::<Vec<_>>())
}

/// `density games`.
pub fn make(args: &Args) -> Result<(), String> {
    let folder = Path::new(args.words.get(1).ok_or("density games FOLDER")?);
    let name = args.get("domain").ok_or("--domain NAME")?;
    let (corners, count, from, most) = (args.int("corners", 2) as usize, args.int("count", 1), args.int("from", 0), args.int("most", 8) as usize);
    let physics = aims::physics(name)?;
    let horizon = args.int("horizon", horizon(name) as i64) as usize;
    let limit = args.get("limit").map(|x| x.parse().map_err(|_| format!("bad --limit {x}"))).transpose()?;
    for seed in from..from + count {
        let mut problem = Problem { name: name.into(), physics: physics.clone(), horizon, families: families(&*physics, name, corners)?, history: Vec::new(), unknown: 0.0 };
        let mut rng = PyRandom::from_text(&format!("density/games/{name}/{corners}/{horizon}/{seed}"));
        let path = folder.join(format!("g_{name}_k{corners}_h{horizon}_{seed}.json"));
        match played(&mut problem, most, &mut rng, &asked(args), limit) {
            Ok(game) => {
                let mut json = to_json(&Problem { history: game.history, ..problem });
                json["ended"] = J::from(game.ended);
                json["best"] = J::from(game.best.iter().map(|x| named(&*physics, &x.0)).collect::<Vec<_>>());
                json["perhaps_best"] = J::from(game.best.iter().map(|x| named(&*physics, &x.1)).collect::<Vec<_>>());
                std::fs::write(&path, format!("{json}\n")).map_err(|e| format!("{}: {e}", path.display()))?;
                println!("{name} {seed}: {} decisions{}", game.best.len(), if game.ended { ", ended by the domain" } else { "" });
            }
            Err(e) => println!("{name} {seed}: not played after {} moves: {e}", problem.history.len()),
        }
    }
    Ok(())
}

/// What `--joined` and its options ask for: which models are solved, and when they are joined.
pub fn joining(args: &Args) -> Result<(Rule, Shape), String> {
    if args.has("noise") {
        return Err("--joined has nothing to join where the other agent is noise (--noise)".into());
    }
    let rule = if args.has("settle") { Rule::Met } else { Rule::Falling { by: args.float("threshold", 4.0), every: args.has("every") } };
    let opening = match args.str_or("joined-open", "cheapest") {
        "all" => Opening::All,
        "widest" => Opening::Widest,
        "cheapest" => Opening::Cheapest,
        x => return Err(format!("bad --joined-open {x}")),
    };
    Ok((rule, Shape { steps: args.int("joined-steps", 3) as usize, least: args.int("joined-least", 2) as usize, opening, earliest: args.has("earliest"), leader_first: args.has("leader-first") }))
}

/// The same for the row.
pub fn shape_of(args: &Args) -> J {
    joining(args).map_or(J::Null, |(_, shape)| json!({"steps": shape.steps, "least": shape.least, "opening": format!("{:?}", shape.opening).to_lowercase(), "earliest": shape.earliest, "leader_first": shape.leader_first}))
}

/// What only the search with joined models has to tell: what the action of the last comparison can lose, by how much at least it is better than those that were
/// left, where agent i's own work went, and how much of its belief is open; and what the guards let pass and refused.
fn tell(search: &Joined, minds: &Minds, name: impl Fn(usize) -> String) -> Map<String, J> {
    let (now, past) = search.open_parts(minds);
    let (least, most) = search.last.2;
    let margins: Vec<J> = search.last.1.iter().map(|&(y, m)| json!([name(y), m / if m < 0.0 { least } else { most }])).collect();
    let own: Map<String, J> = KINDS.iter().zip(search.spent).map(|(k, v)| (k.to_string(), J::from(v))).collect();
    let told = json!({"loss": search.loss, "margins": margins, "own": own, "rounds": search.rounds, "layouts": search.layouts, "histories": search.histories(),
                      "open_now": now / most, "open_in_the_past": past / most, "guards": minds.guarded(search.proven)});
    told.as_object().unwrap().clone()
}

/// One decision of the search with joined models, by agent i that has decided nothing before: `density FILE --joined`. The returned action if it is proven.
pub fn decision(minds: &mut Minds, problem: &Problem, args: &Args, points: Option<Points>, out: &mut Map<String, J>) -> Result<Option<usize>, String> {
    if problem.unknown > 0.0 {
        return Err("--joined has no place for an agent of which nothing is known (--unknown)".into());
    }
    let (rule, shape) = joining(args)?;
    let mut search = begin_joined(minds, problem, points, rule, shape).map_err(|e| e.to_string())?;
    let moved = problem.history.iter().try_for_each(|&(a, o)| search.step(minds, a, o));
    let end = moved.and_then(|_| search.decide(minds, LOSS));
    let proven = end.is_ok() && search.loss <= LOSS;
    let name = |a: usize| problem.physics.action_name(0, a).to_string();
    let margin = search.last.1.iter().map(|x| x.1).fold(f64::INFINITY, crate::num::min) / search.last.2.1;
    out.extend(tell(&search, minds, name));
    out.insert("proven".into(), J::from(proven));
    out.insert("end".into(), J::from(end.map_or_else(|e| e.to_string(), |_| "decision".into())));
    out.insert("returned_action".into(), J::from(name(search.last.0)));
    out.insert("possible_actions".into(), J::from(bits(search.possible()).map(name).collect::<Vec<_>>()));
    out.insert("margin".into(), J::from(margin));
    if !proven {
        // What a search says that did not end by its own test is no result.
        for name in ["returned_action", "possible_actions", "margin", "margins", "loss"] {
            out.insert(name.into(), J::Null);
        }
    }
    Ok(proven.then_some(search.last.0))
}

/// `density FILE --game`: the whole game with one store. If a decision fails the row has the `error`, and `until_then` the decisions before it, all that was
/// counted up to the end, whether it was the `limit` that ended it, and what the guards found.
pub fn row(problem: Problem, args: &Args, points: Option<Points>) -> Result<Map<String, J>, String> {
    certified(&problem, args, points)?;
    let physics = problem.physics.clone();
    let mut minds = Minds::new(&physics, problem.horizon, GAMMA, asked(args));
    let mut sets = Minds::new(&physics, problem.horizon, GAMMA, Config { settle_first: false, ..asked(args) });
    (minds.cap, sets.cap) = (capped(args)?, capped(args)?);
    let mut joined = None;
    if args.has("joined") {
        let (rule, shape) = joining(args)?;
        joined = Some(begin_joined(&mut minds, &problem, points, rule, shape).map_err(|e| e.to_string())?);
    }
    let (history, mut now, mut game) = (problem.history.clone(), problem, Vec::new());
    let start = states_at_first(&now);
    for steps in 0..=history.len() {
        now.history = history[..steps].to_vec();
        let mut sure = f64::INFINITY;
        let (leader, loss, end) = if let Some(search) = &mut joined {
            // Agent i's belief goes on with every move; the older search works it out again from the start.
            let moved = now.history.last().map_or(Ok(()), |&(a, o)| search.step(&mut minds, a, o));
            match moved.and_then(|_| search.decide(&mut minds, LOSS)) {
                Ok((leader, loss)) => (leader, loss, Ok(())),
                Err(e) => (0, f64::INFINITY, Err(e)),
            }
        } else {
            match begin(&mut minds, &now, points) {
                Ok(mut tree) => {
                    tree.fall = args.get("threshold").map(|_| Fall::new(args.float("threshold", 0.0), args.has("every")));
                    let found = decide(&mut minds, &mut tree, &start, |_, _| {});
                    sure = if found.2.is_ok() { tree.loss } else { sure };
                    found
                }
                Err(e) => (0, f64::INFINITY, Err(e)),
            }
        };
        let impossible = matches!(&end, Err(Error::Unsupported(why)) if why == IMPOSSIBLE);
        let proven = end.is_ok() && loss <= LOSS;
        let (c, tables) = (&minds.counts, minds.table_counts());
        let everything = c.all() + tables.iter().sum::<u64>();
        if let Some(e) = end.err().filter(|_| !impossible) {
            let until = json!({"game": game, "everything": everything, "limit": matches!(e, Error::Budget(_)), "guards": minds.guarded(f64::INFINITY)});
            return Ok(Map::from_iter([("error".to_string(), J::from(format!("after {steps} steps: {e}"))), ("until_then".to_string(), until)]));
        }
        let of = |level: usize| [&c.rows, &c.updates, &c.vectors, &c.lookups, &c.plans, &c.asked, &c.reads, &c.scaled, &c.equal, &c.added].iter().map(|x| x[level]).sum::<u64>();
        let mut step = json!({"returned_action": physics.action_name(0, leader), "proven": proven, "solved": minds.floor[1].solved() as u64 + minds.cells[1].fronts.solved,
                              "everything": everything, "scaled": c.scaled.iter().sum::<u64>(), "equal": c.equal.iter().sum::<u64>(),
                              "levels": (1..5).map(of).collect::<Vec<u64>>(), "tables": tables.to_vec()});
        if let Some(search) = &joined {
            step.as_object_mut().unwrap().extend(tell(search, &minds, |y| physics.action_name(0, y).to_string()));
        } else {
            step["guards"] = minds.guarded(sure);
        }
        if !proven {
            step["returned_action"] = J::Null;
        }
        if impossible {
            step["impossible"] = J::from(true);
            game.push(step);
            break;
        }
        if let Some(points) = points.filter(|_| args.has("ties")) {
            match against(&mut sets, &now, points) {
                Ok(best) => step["best"] = named(&*physics, &best),
                Err(e) => (step["best"], step["ties_end"]) = (J::Null, J::from(e.to_string())),
            }
        }
        game.push(step);
    }
    Ok(Map::from_iter([("game".to_string(), J::from(game))]))
}
