//! One decision with a belief over all levels of the other agent, and its counts.

use serde_json::{json, Map, Value as J};

use super::tree::{is_next, Form, DEEPEST, PLANNING};
use super::{bits, Cap, Config, Kind, Minds, LEVELS};
use crate::belief::Error;
use crate::planner::depth::{Prior, Problem};
use crate::run::GAMMA;

/// How the search goes about the levels.
#[derive(Clone, Debug)]
pub struct Way {
    pub config: Config,
    /// All levels below this one are opened before the first round.
    pub first: usize,
    /// What stands for the levels that are not opened.
    pub form: Form,
}

impl Way {
    /// `demand`: a level is opened as soon as the stranger is the widest open part; `needed`: only when the levels opened so far can no longer decide between
    /// the leader and its rival; `fixed-K`: levels 0 to K at once, the others as with `demand`; `again`: when the levels opened so far can no longer decide,
    /// agent i's search begins anew with one level more; `plans`: the same, and what is not opened is held to plan, whatever it takes agent i for.
    /// `-settle`: every mind is solved as soon as it is met; `-past`: minds met at steps that are over need not be settled first.
    pub fn named(name: &str) -> Result<Way, String> {
        let mut way = Way { config: Config { refuted: true, ..Config::default() }, first: 0, form: Form::Split };
        let mut parts = name.split('-');
        match parts.next() {
            Some("demand") => {}
            Some("needed") => way.config.needed = true,
            Some("again") => way.form = Form::Again,
            Some("plans") => (way.form, way.first) = (Form::Planner, 1),
            Some("fixed") => way.first = 1 + parts.next().and_then(|k| k.parse::<usize>().ok()).ok_or_else(|| format!("no level in {name:?}"))?,
            _ => return Err(format!("unknown way {name:?}")),
        }
        for part in parts {
            match part {
                "settle" => way.config.settle_first = true,
                "past" => way.config.open_past = true,
                "needed" => way.config.needed = true,
                _ => return Err(format!("unknown way {name:?}")),
            }
        }
        Ok(way)
    }
}

/// The counts of the minds of one agent at one level: met, looked at, worked on, settled; steps of work on all of them, and the most on one.
fn minds_at(minds: &Minds, agent: usize, level: usize) -> Option<J> {
    let here: Vec<_> = minds.items.iter().filter(|x| x.agent == agent && x.level == level).collect();
    let count = |f: &dyn Fn(&super::Item) -> bool| here.iter().filter(|x| f(x)).count();
    (!here.is_empty()).then(|| {
        let (name, met, looked) = (["i", "j"][agent], here.len(), count(&|x| !matches!(x.kind, Kind::Met(_))));
        let (worked, settled) = (count(&|x| x.worked), count(&|x| x.done));
        let (steps, most) = (here.iter().map(|x| x.steps as u64).sum::<u64>(), here.iter().map(|x| x.steps).max());
        json!({"agent": name, "level": level, "met": met, "looked": looked, "worked": worked, "settled": settled, "steps": steps, "most_steps": most})
    })
}

/// Decides `problem` and tells what it took. An error of the domain is an error; a limit that was reached is a row without a proof.
pub fn decide(problem: &Problem, prior: &Prior, way: &Way, cap: Cap) -> Result<Map<String, J>, String> {
    let physics = &problem.physics;
    let mut minds = Minds::new(physics, problem.horizon, GAMMA, way.config.clone());
    minds.cap = cap;
    let mut row = Map::new();
    let mut end = "decision".to_string();
    let (mut first, mut by_level) = (way.first, Vec::new());
    let mut tree = loop {
        if first > DEEPEST + 1 {
            return Ok(Map::from_iter([("proven".into(), J::Bool(false)), ("end".into(), J::from(format!("unfinished: levels, {DEEPEST}")))]));
        }
        let planted = minds.root_of_depths(problem.start.clone(), prior.clone(), problem.view, &problem.history, first, way.form);
        let mut tree = match planted {
            Ok(tree) => tree,
            Err(Error::Budget(what)) => return Ok(Map::from_iter([("proven".into(), J::Bool(false)), ("end".into(), J::from(format!("before the decision: {what}")))])),
            Err(e) => return Err(e.to_string()),
        };
        let result = minds.run(&mut tree, u64::MAX, |_, _| {});
        if first > 0 {
            by_level.push(json!({"level": first - 1, "work": minds.counts.work(), "proven": matches!(result, Ok(true))}));
        }
        match result {
            Ok(true) => {}
            Ok(false) => unreachable!("no budget"),
            Err(e) if is_next(&e) => {
                first = prior.next(first).expect("a level that is not opened") + 1;
                continue;
            }
            Err(Error::Budget(what)) => end = format!("unfinished: {what}"),
            Err(e) => return Err(e.to_string()),
        }
        break tree;
    };
    let (leader, regret) = minds.last_standing(&mut tree);
    // The minds that stand for all levels that plan may have gone on to later histories, where their part is not told apart.
    let (left, share, parts) = if way.form == Form::Planner { (minds.unopened(), f64::NAN, Vec::new()) } else { minds.strange_part(&mut tree) };
    let n = physics.n_actions(0);
    let depths = minds.depths.as_ref().expect("a belief over levels");
    let action = |a: usize| physics.action_name(0, a);
    // The largest harm that what was never opened can do to the move, against each rival, for a weight of 1.
    let harm = |b: usize| if left > 0.0 && !parts.is_empty() { -parts[leader * n + b] / left } else { 0.0 };
    let gain = |b: usize| if left > 0.0 && !parts.is_empty() { -parts[b * n + leader] / left } else { 0.0 };
    row.insert("proven".into(), J::Bool(end == "decision"));
    row.insert("end".into(), J::from(end));
    row.insert("move".into(), J::from(action(leader)));
    row.insert("regret".into(), J::from(regret));
    row.insert("best_actions".into(), J::from(bits(tree.verdict.certain).map(action).collect::<Vec<_>>()));
    row.insert("deepest".into(), J::from(depths.deepest()));
    row.insert("deepest_looked_at".into(), J::from(minds.items.iter().filter(|x| x.agent == 1 && x.level < PLANNING && !matches!(x.kind, Kind::Met(_))).map(|x| x.level).max()));
    row.insert("deepest_worked_on".into(), J::from(minds.items.iter().filter(|x| x.agent == 1 && x.level < PLANNING && x.worked).map(|x| x.level).max()));
    row.insert("next_by_view".into(), J::from(depths.strangers.iter().map(|x| (x.view, x.next)).map(|(v, n)| json!([v, n])).collect::<Vec<_>>()));
    row.insert("opened".into(), J::from(depths.opened.iter().map(|(k, v)| json!([k, v])).collect::<Vec<_>>()));
    row.insert("unopened_weight".into(), J::from(left));
    row.insert("unopened_share".into(), J::from(share));
    row.insert("harm".into(), J::Object((0..n).filter(|&b| b != leader).map(|b| (action(b).to_string(), J::from(harm(b)))).collect()));
    // And the largest good; both together are the difference that it can make between the two moves.
    row.insert("good".into(), J::Object((0..n).filter(|&b| b != leader).map(|b| (action(b).to_string(), J::from(gain(b)))).collect()));
    row.insert("proven_lead".into(), J::Object((0..n).filter(|&b| b != leader).map(|b| (action(b).to_string(), J::from(tree.proven[leader * n + b]))).collect()));
    let c = &minds.counts;
    row.insert("work".into(), J::from(c.work()));
    row.insert("products".into(), J::from(c.products()));
    row.insert("lookups".into(), J::from(c.work() - c.products()));
    row.insert("tables".into(), J::from(minds.table_products().iter().sum::<u64>()));
    row.insert("bookkeeping".into(), J::from(c.reads.iter().sum::<u64>()));
    row.insert("by_level".into(), J::from(by_level));
    let by = |list: &[u64; LEVELS]| J::from(list.iter().enumerate().filter(|x| *x.1 > 0).map(|(k, x)| json!([k, x])).collect::<Vec<_>>());
    let products: [u64; LEVELS] = std::array::from_fn(|k| c.rows[k] + c.updates[k] + c.vectors[k] + c.plans[k]);
    let lookups: [u64; LEVELS] = std::array::from_fn(|k| c.lookups[k] + c.asked[k]);
    row.insert("products_by_level".into(), by(&products));
    row.insert("lookups_by_level".into(), by(&lookups));
    row.insert("bookkeeping_by_level".into(), by(&c.reads));
    row.insert("histories_by_level".into(), by(&c.nodes));
    row.insert("rounds".into(), J::from(c.rounds[LEVELS - 1]));
    row.insert("refuted".into(), J::from(minds.refuted));
    // What the bounds leave to all levels that plan, as the first move at the start by what the other agent sees.
    let moves = |x: u32| bits(minds.items[x as usize].possible).map(|b| physics.action_name(1, b)).collect::<Vec<_>>();
    row.insert("moves_left".into(), J::from(depths.strangers.iter().map(|x| json!([x.view, moves(x.item)])).collect::<Vec<_>>()));
    let planning = minds.items.iter().filter(|x| x.level == PLANNING);
    row.insert("planners".into(), J::from([planning.clone().count(), planning.clone().filter(|x| x.done).count(), planning.filter(|x| matches!(x.kind, Kind::Stranger)).count()].to_vec()));
    row.insert("minds".into(), J::from((0..PLANNING).flat_map(|level| [0, 1].map(|agent| (agent, level))).filter(|x| x.1 > 0).filter_map(|(agent, level)| minds_at(&minds, agent, level)).collect::<Vec<_>>()));
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::super::tree::Fault;
    use super::*;
    use crate::belief;
    use crate::num::max;
    use crate::planner::depth::{problems::{problem, LONG, PROBLEMS}, Filling, Judge, Nest};

    /// The claims of one search, at every round.
    struct Claims {
        /// By pair of own actions the largest lower end that any round gave for value(x) - value(b).
        margins: Vec<f64>,
        certain: u32,
        possible: u32,
        leader: usize,
        regret: f64,
        next: Vec<(u32, usize)>,
        rounds: u64,
    }

    /// None if the limit is reached before the decision itself.
    fn claims(problem: &Problem, prior: &Prior, way: &Way, fault: Option<Fault>) -> Option<Claims> {
        let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, way.config.clone());
        minds.fault = fault;
        minds.cap = Cap { products: 3_000_000, memory_kib: 1_000_000 };
        let n = problem.physics.n_actions(0);
        let (mut margins, mut first) = (vec![f64::NEG_INFINITY; n * n], if fault == Some(Fault::Every) { 0 } else { way.first });
        let mut tree = loop {
            let mut tree = match minds.root_of_depths(problem.start.clone(), prior.clone(), problem.view, &problem.history, first, way.form) {
                Err(Error::Budget(_)) => return None,
                tree => tree.unwrap(),
            };
            let done = minds.run(&mut tree, u64::MAX, |_, t| {
                for list in [&t.margin, &t.latest, &t.proven] {
                    margins.iter_mut().zip(list).for_each(|(m, x)| *m = max(*m, *x));
                }
            });
            match done {
                Err(e) if is_next(&e) && first <= DEEPEST => first += 1,
                // The heavy weights may leave more to the levels behind the last one that can be opened than the choice allows; what is claimed has to hold there too.
                Err(e) if is_next(&e) => break tree,
                Ok(true) | Err(Error::Budget(_)) => break tree,
                other => panic!("{} H {} seed {} {} {way:?}: {other:?}, level {} {:?} {:?} reach {:?} {:?} rounding {}", problem.domain, problem.horizon, problem.seed, prior.name, tree.level, tree.proven, tree.verdict, minds.reach(&tree), problem.history, minds.rounding[0]),
            }
        };
        let (leader, regret) = minds.last_standing(&mut tree);
        let next = minds.depths.as_ref().unwrap().strangers.iter().map(|x| (x.view, x.next)).collect();
        Some(Claims { margins, certain: tree.verdict.certain, possible: tree.verdict.possible, leader, regret, next, rounds: minds.counts.rounds.iter().sum() })
    }

    /// What is wrong with the claims if the levels that were not opened do what a filling says: the margins, the sets of best moves, the regret.
    fn wrong(claims: &Claims, q: &[f64]) -> Option<String> {
        let n = q.len();
        let best = q.iter().copied().fold(f64::NEG_INFINITY, max);
        let eps = 1e-8 * max(1.0, best.abs());
        for (x, b) in (0..n * n).map(|k| (k / n, k % n)).filter(|k| k.0 != k.1) {
            if claims.margins[x * n + b] > q[x] - q[b] + eps {
                return Some(format!("margin of {x} over {b}: {} and in truth {}", claims.margins[x * n + b], q[x] - q[b]));
            }
        }
        for a in 0..n {
            if (claims.certain >> a & 1 == 1 && q[a] < best - eps) || (claims.possible >> a & 1 == 0 && q[a] >= best) {
                return Some(format!("sets {:b} {:b} and the values {q:?}", claims.certain, claims.possible));
            }
        }
        (best - q[claims.leader] > claims.regret + eps).then(|| format!("regret {} and in truth {}", claims.regret, best - q[claims.leader]))
    }

    /// By kind: level 0, the first levels that were not opened, drawn policies, minds that plan and take agent i for a drawn policy. Only the last two and real
    /// levels are something that a mind above level 0 can do.
    fn fillings(form: Form, deeper: std::ops::RangeInclusive<usize>, drawn: u64, replies: u64) -> Vec<(usize, Filling)> {
        let mut out = Vec::new();
        if form != Form::Planner {
            out.push((0, Filling::Level(0)));
            out.extend((0..drawn).map(|k| (2, Filling::Drawn(k))));
        }
        out.extend(deeper.map(|level| (1, Filling::Level(level))));
        out.extend((0..if form == Form::Planner { replies } else { replies / 5 }).map(|k| (3, Filling::Reply(k))));
        out
    }

    /// Every problem of the list with some prior and way of `ways`; how many had a claim that a filling refutes, by kind of filling.
    fn examine(ways: &'static [&'static str], fault: Option<Fault>, drawn: u64) -> (usize, usize, [usize; 4], Vec<String>) {
        let run = move || {
            let (mut problems, mut bad, mut by, mut texts, mut checked, mut too_deep) = (0, 0, [0; 4], Vec::new(), 0, 0);
            let priors = ["poisson-1.5", "geometric-0.5", "heavy"].map(|name| Prior::named(name).unwrap());
            let ways: Vec<Way> = ways.iter().map(|name| Way::named(name).unwrap()).collect();
            for (domain, horizon, steps, seeds) in PROBLEMS {
                for seed in seeds {
                    if std::env::var("DEPTH_ONLY").is_ok_and(|only| only != format!("{domain},{horizon},{steps},{seed}")) {
                        continue;
                    }
                    belief::reset();
                    let Some(problem) = problem(domain, horizon, steps, seed) else { continue };
                    let (prior, way) = (&priors[seed as usize % 3], &ways[(seed / 3) as usize % ways.len()]);
                    let Some(claims) = claims(&problem, prior, way, fault) else {
                        too_deep += 1;
                        continue;
                    };
                    // Every mind plans the whole horizon at every step, so a mind at level k asks what those at level 1 do after (k - 1) * (H - 1) steps. There are
                    // soon too many histories of that length for the exact solver.
                    let last = (5 - steps) / (horizon - 1);
                    let deepest = claims.next.iter().map(|x| x.1).max().unwrap_or(1).max(1);
                    if deepest - 1 > last {
                        too_deep += 1;
                        continue;
                    }
                    (problems, checked) = (problems + 1, checked + claims.rounds);
                    let mut judge = Judge::new(&problem);
                    let next = |view: u32| Some(claims.next.iter().find(|x| x.0 == view).map_or(0, |x| x.1));
                    let mut found = [false; 4];
                    // On tiger agent i has 18 different steps, and what a mind holds of a drawn policy grows as many times with each.
                    let replies = if domain.starts_with("tiger") && steps > 1 { drawn / 10 } else { drawn };
                    for (kind, filling) in fillings(way.form, deepest..=last.min(deepest + 1), drawn, replies) {
                        let q = judge.filled(prior, &next, &filling).unwrap();
                        if let Some(text) = wrong(&claims, &q) {
                            if !found.contains(&true) {
                                texts.push(format!("{domain} H {horizon} steps {steps} seed {seed} {} {way:?} {filling:?}: {text}", prior.name));
                            }
                            found[kind] = true;
                        }
                    }
                    if std::env::var("DEPTH_LINES").is_ok() {
                        println!("{domain} H {horizon} steps {steps} seed {seed} {}: next levels {:?}, {} rounds, refuted {found:?}", prior.name, claims.next, claims.rounds);
                    }
                    bad += found.contains(&true) as usize;
                    by.iter_mut().zip(found).for_each(|(n, x)| *n += x as usize);
                }
            }
            println!("{:?} {fault:?}: {problems} problems, {too_deep} more with too many levels, {checked} rounds, {bad} refuted, by level 0, deeper levels, drawn policies, best replies: {by:?}", ways[0].form);
            texts.iter().take(3).for_each(|x| println!("  {}", x.chars().take(700).collect::<String>()));
            (problems, bad, by, texts)
        };
        std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap()
    }

    const SPLIT: [&str; 6] = ["demand", "needed", "fixed-2", "demand-past", "needed-past", "demand-settle"];
    const AGAIN: [&str; 3] = ["again", "again-past", "again-settle"];
    const PLANS: [&str; 3] = ["plans", "plans-past", "plans-settle"];

    /// The proof holds whatever the levels do that were not opened.
    #[test]
    fn any_behavior_of_the_deeper_levels() {
        for ways in [&SPLIT[..], &AGAIN[..]] {
            let (problems, bad, _, texts) = examine(ways, None, 50);
            assert!(problems > 80 && bad == 0, "{texts:?}");
        }
    }

    /// The same where they are held to plan: the next levels, and minds that take agent i for some drawn policy.
    #[test]
    fn any_plan_of_the_deeper_levels() {
        let (problems, bad, _, texts) = examine(&PLANS, None, 50);
        assert!(problems > 80 && bad == 0, "{texts:?}");
    }

    /// With all the weight on one level the search is the one that is told this level: the same counts to the last read number, the same bounds to the last bit.
    #[test]
    fn one_level_alone_is_the_search_that_knows_it() {
        let run = || {
            let (mut checked, mut refuted) = (0, 0);
            let settings = [Config::default(), Config { open_past: true, ..Config::default() }, Config { settle_first: true, ..Config::default() }];
            for (domain, horizon, steps, seeds) in PROBLEMS.into_iter().chain([LONG]) {
                for seed in seeds {
                    belief::reset();
                    let Some(problem) = problem(domain, horizon, steps, seed) else { continue };
                    let (level, config) = (1 + seed as usize % 3, &settings[(seed / 3) as usize % 3]);
                    let prior = Prior::named(&format!("only-{level}")).unwrap();
                    let new = |refuted: bool| {
                        let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, Config { refuted, ..config.clone() });
                        minds.cap = Cap { products: 3_000_000, memory_kib: 1_000_000 };
                        minds
                    };
                    let end = |minds: &mut Minds, tree: Result<super::super::tree::Tree, Error>, own: usize| {
                        let mut tree = tree.map_err(|e| e.to_string())?;
                        let done = minds.run(&mut tree, u64::MAX, |_, _| {}).map_err(|e| e.to_string());
                        let c = &minds.counts;
                        let lists = [c.rows, c.updates, c.vectors, c.lookups, c.plans, c.asked, c.reads, c.opened, c.nodes, c.rounds, c.met, c.looked, c.by_tables, c.worked, c.settled, c.by_others];
                        // The counts of agent i's own search come last.
                        let counts: Vec<Vec<u64>> = lists.iter().map(|x| (0..LEVELS).filter(|&k| k != own).chain([own]).map(|k| x[k]).filter(|&x| x > 0).collect()).collect();
                        let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        let bounds = [bits(&tree.margin), bits(&tree.latest), bits(&tree.proven)];
                        let (regret, seen) = (minds.last_standing(&mut tree), minds.reach(&tree).1 > 0.0);
                        Ok::<_, String>((done, counts, bounds, tree.verdict.possible, tree.verdict.certain, regret.0, regret.1.to_bits(), minds.items.len(), minds.table_products().to_vec(), seen))
                    };
                    let mut minds = new(true);
                    let tree = minds.root_of_depths(problem.start.clone(), prior, problem.view, &problem.history, 0, Form::Split);
                    let found = end(&mut minds, tree, LEVELS - 1);
                    // As it was, the search that is told the level does not know what to do if a mind, or agent i itself, has seen what it holds impossible.
                    let none = minds.refuted == 0 && found.as_ref().is_ok_and(|x| x.9);
                    refuted += !none as usize;
                    let mut nest = Nest::new(&problem.physics, &problem.start);
                    let rows: Vec<_> = problem.start.belief(0, problem.view).into_iter().map(|(s, view, p)| (s, nest.mind(1, level, view), p)).collect();
                    let model = belief::model(&belief::frame(0, level + 1, &problem.physics), Some(belief::belief_of(rows)));
                    for lenient in [true, false].into_iter().filter(|x| *x || none) {
                        let mut minds = new(lenient);
                        let tree = if problem.history.is_empty() { minds.root_of(&model) } else { minds.root_since(&model, &problem.history) };
                        let known = end(&mut minds, tree, level + 1);
                        assert_eq!(found, known, "{domain} H {horizon} steps {steps} seed {seed} level {level}");
                    }
                    checked += 1;
                }
            }
            println!("\n{checked} decisions with one level alone, {refuted} of them with a mind that is refuted");
            assert!(checked > 100);
        };
        std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap();
    }

    /// Each of the mistakes is found by the same check.
    #[test]
    fn mistakes_are_found() {
        for (ways, faults) in [(&SPLIT[..], &[Fault::Random, Fault::Lighter, Fault::Dropped][..]), (&AGAIN, &[Fault::Lighter, Fault::Dropped]), (&PLANS, &[Fault::Lighter, Fault::Dropped, Fault::Refuted])] {
            for &fault in faults {
                let (_, bad, _, _) = examine(ways, Some(fault), 50);
                assert!(bad > 0, "{fault:?} is not found");
            }
        }
    }
}
