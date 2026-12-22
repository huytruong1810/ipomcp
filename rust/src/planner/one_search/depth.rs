//! One decision with a belief over all levels of the other agent, and its counts.

use serde_json::{json, Map, Value as J};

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
}

impl Way {
    /// `demand`: a level is opened as soon as the stranger is the widest open part; `needed`: only when the levels opened so far can no longer decide between
    /// the leader and its rival; `fixed-K`: levels 0 to K at once, the others as with `demand`. `-settle`: every mind is solved as soon as it is met;
    /// `-past`: minds met at steps that are over need not be settled first.
    pub fn named(name: &str) -> Result<Way, String> {
        let mut way = Way { config: Config { refuted: true, ..Config::default() }, first: 0 };
        let mut parts = name.split('-');
        match parts.next() {
            Some("demand") => {}
            Some("needed") => way.config.needed = true,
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
    let here: Vec<_> = minds.items.iter().filter(|x| x.agent == agent && x.level == level && !matches!(x.kind, Kind::Stranger)).collect();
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
    let planted = minds.root_of_depths(problem.start.clone(), prior.clone(), problem.view, &problem.history, way.first);
    let mut row = Map::new();
    let mut end = "decision".to_string();
    let mut tree = match planted {
        Ok(tree) => tree,
        Err(Error::Budget(what)) => return Ok(Map::from_iter([("proven".into(), J::Bool(false)), ("end".into(), J::from(format!("before the decision: {what}")))])),
        Err(e) => return Err(e.to_string()),
    };
    let past = minds.counts.work();
    match minds.run(&mut tree, u64::MAX, |_, _| {}) {
        Ok(true) => {}
        Ok(false) => unreachable!("no budget"),
        Err(Error::Budget(what)) => end = format!("unfinished: {what}"),
        Err(e) => return Err(e.to_string()),
    }
    let (leader, regret) = minds.last_standing(&mut tree);
    let (left, share, parts) = minds.strange_part(&mut tree);
    let n = physics.n_actions(0);
    let depths = minds.depths.as_ref().expect("a belief over levels");
    let action = |a: usize| physics.action_name(0, a);
    // The largest harm that what was never opened can do to the move, against each rival, for a weight of 1.
    let harm = |b: usize| if left > 0.0 { -parts[leader * n + b] / left } else { 0.0 };
    row.insert("proven".into(), J::Bool(end == "decision"));
    row.insert("end".into(), J::from(end));
    row.insert("move".into(), J::from(action(leader)));
    row.insert("regret".into(), J::from(regret));
    row.insert("best_actions".into(), J::from(bits(tree.verdict.certain).map(action).collect::<Vec<_>>()));
    row.insert("deepest".into(), J::from(depths.deepest()));
    row.insert("deepest_looked_at".into(), J::from(minds.items.iter().filter(|x| x.agent == 1 && !matches!(x.kind, Kind::Stranger | Kind::Met(_))).map(|x| x.level).max()));
    row.insert("deepest_worked_on".into(), J::from(minds.items.iter().filter(|x| x.agent == 1 && x.worked).map(|x| x.level).max()));
    row.insert("next_by_view".into(), J::from(depths.strangers.iter().map(|x| (x.view, x.next)).map(|(v, n)| json!([v, n])).collect::<Vec<_>>()));
    row.insert("opened".into(), J::from(depths.opened.iter().map(|(k, v)| json!([k, v])).collect::<Vec<_>>()));
    row.insert("unopened_weight".into(), J::from(left));
    row.insert("unopened_share".into(), J::from(share));
    row.insert("harm".into(), J::Object((0..n).filter(|&b| b != leader).map(|b| (action(b).to_string(), J::from(harm(b)))).collect()));
    row.insert("proven_lead".into(), J::Object((0..n).filter(|&b| b != leader).map(|b| (action(b).to_string(), J::from(tree.proven[leader * n + b]))).collect()));
    let c = &minds.counts;
    row.insert("work".into(), J::from(c.work()));
    row.insert("products".into(), J::from(c.products()));
    row.insert("lookups".into(), J::from(c.work() - c.products()));
    row.insert("tables".into(), J::from(minds.table_products().iter().sum::<u64>()));
    row.insert("bookkeeping".into(), J::from(c.reads.iter().sum::<u64>()));
    row.insert("past_work".into(), J::from(past));
    row.insert("rounds".into(), J::from(c.rounds[LEVELS - 1]));
    row.insert("refuted".into(), J::from(minds.refuted));
    row.insert("minds".into(), J::from((0..LEVELS).flat_map(|level| [0, 1].map(|agent| (agent, level))).filter(|x| x.1 > 0).filter_map(|(agent, level)| minds_at(&minds, agent, level)).collect::<Vec<_>>()));
    Ok(row)
}
