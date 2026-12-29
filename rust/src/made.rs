//! `made`: a made problem for the experiments on I-NTMCP. It is the row of `reference` without its clock, with the exact belief written out,
//! and with the decision that i takes when the values of the search are exact but j's law is the one to which a reading of the paper tends.

use std::collections::BTreeMap;
use std::rc::Rc;

use rustc_hash::FxHashMap;
use serde_json::{Map, Value as J};

use crate::belief::{self, Model};
use crate::exact::{self, Exact, REFERENCE_BRANCHES, TIE_TOLERANCE};
use crate::rng::PyRandom;
use crate::run::{greedy_policy, loss, Args, Problem, GAMMA};

type Mass = Vec<(u32, Rc<Model>, f64)>;

const MOST_CACHED: usize = 50_000;

/// j's law while i looks ahead.
#[derive(Clone, Copy)]
struct Reading {
    /// j looks no further than i does (`Look::Shared`); otherwise always H steps, as in the reference.
    shared: bool,
    /// Of several best actions j plays one, drawn once for each belief with this number (the softmax of many visits); otherwise all alike.
    single: Option<i64>,
}

struct Limit<'a> {
    bank: &'a mut Exact,
    reading: Reading,
    laws: FxHashMap<(u32, usize), Rc<[(usize, f64)]>>,
}

impl Limit<'_> {
    fn law(&mut self, mind: &Rc<Model>, left: usize) -> Result<Rc<[(usize, f64)]>, String> {
        let steps = if self.reading.shared { left } else { self.bank.horizon };
        if let Some(law) = self.laws.get(&(mind.cid, steps)) {
            return Ok(law.clone());
        }
        let q = self.bank.q_values(mind, steps).map_err(|e| e.to_string())?;
        let mut law = greedy_policy(&q.iter().copied().enumerate().collect::<Vec<_>>(), TIE_TOLERANCE);
        if let Some(number) = self.reading.single
            && law.len() > 1
        {
            let digest = belief::digest_of(mind.belief.as_ref().unwrap());
            let k = PyRandom::from_text(&format!("tie/{number}/{digest}/{steps}")).choice(law.len());
            law = vec![(law[k].0, 1.0)];
        }
        let law: Rc<[(usize, f64)]> = law.into();
        self.laws.insert((mind.cid, steps), law.clone());
        Ok(law)
    }

    /// i's action values for the next `left` steps, times the total of `mass`. Written without the code of `exact.rs` for i's side.
    fn values(&mut self, mass: &Mass, left: usize) -> Result<Vec<f64>, String> {
        // Less memory; no value changes.
        if self.bank.filter.cached() > MOST_CACHED {
            self.bank.forget();
        }
        let physics = self.bank.physics.clone();
        let mut out = vec![];
        for a in 0..physics.n_actions(0) {
            let mut reward = 0.0;
            let mut after: BTreeMap<u32, BTreeMap<(u32, u32), (Rc<Model>, f64)>> = BTreeMap::new();
            for (state, mind, p) in mass {
                for &(b, pb) in self.law(mind, left)?.iter() {
                    for t in physics.transition(*state, [a, b]).iter() {
                        let p = p * pb * t.p;
                        reward += p * t.r[0];
                        if left == 1 || physics.terminal(t.to) {
                            continue;
                        }
                        for &(seen, q) in physics.observe(t.to, [a, b], 1).iter() {
                            let next = belief::advance(self.bank, mind, b, seen, Some(false)).map_err(|e| e.to_string())?;
                            for &(own, r) in physics.observe(t.to, [a, b], 0).iter() {
                                let slot = after.entry(own).or_default().entry((t.to, next.cid)).or_insert_with(|| (next.clone(), 0.0));
                                slot.1 += p * q * r;
                            }
                        }
                    }
                }
            }
            let mut value = reward;
            for atoms in after.into_values() {
                let mass: Mass = atoms.into_iter().map(|((state, _), (mind, p))| (state, mind, p)).collect();
                value += GAMMA * exact::max_first(&self.values(&mass, left - 1)?);
            }
            out.push(value);
        }
        Ok(out)
    }
}

/// i's exact belief after the history of a problem, with a bank of exact solvers that has room for `cache` values.
fn replay(row: &Map<String, J>, cache: usize) -> Result<(Exact, Mass, Problem), String> {
    // Nothing of an earlier replay is held here.
    belief::reset();
    let problem = Problem::from_json(row.clone())?;
    let mut bank = Exact::new(problem.physics.clone(), problem.horizon, GAMMA, REFERENCE_BRANCHES, cache);
    let mut agent = exact::build(&problem.physics, problem.level);
    for &(a, o) in &problem.history {
        let posterior = belief::update(&mut bank, &agent, a, o, Some(false)).map_err(|e| e.to_string())?;
        agent = belief::model(&agent.frame, Some(posterior.belief));
    }
    let mass = agent.belief.as_ref().unwrap().mass.clone();
    Ok((bank, mass, problem))
}

/// `--domain D --level 2 --horizon H --seed S --steps T`; `--no-limits`: the exact belief only, for every problem.
pub fn made(args: &Args) -> Result<Map<String, J>, String> {
    let mut row = exact::reference_command(args)?;
    row.remove("reference_cpu_seconds");
    if row.contains_key("ended") {
        return Ok(row);
    }
    if row["level"] != 2 {
        return Err("made problems are at level 2".into());
    }
    let q: Vec<f64> = row["q"].as_object().unwrap().values().map(|v| v.as_f64().unwrap()).collect();
    let (high, low) = (q.iter().copied().fold(f64::MIN, f64::max), q.iter().copied().fold(f64::MAX, f64::min));
    if high - low <= 1e-9 * high.abs().max(low.abs()) && !args.has("no-limits") {
        // No action is better than another: the caller leaves such a problem out.
        return Ok(row);
    }
    let cache = args.int("reference-cache", 200_000) as usize;
    let belief = written_out(&row, cache)?;
    if !args.has("no-limits") {
        let limits = limits(&row, cache, args.int("ties", 5))?;
        row.insert("limits".into(), limits);
    }
    row.insert("belief".into(), belief);
    Ok(row)
}

/// The exact belief: states, models of j (digest and exact policy), and [state, model, probability].
fn written_out(row: &Map<String, J>, cache: usize) -> Result<J, String> {
    let (mut bank, mass, problem) = replay(row, cache)?;
    let physics = problem.physics;
    let (mut states, mut minds, mut atoms) = (vec![], vec![], vec![]);
    let (mut state_of, mut mind_of) = (FxHashMap::default(), FxHashMap::default());
    for (state, mind, p) in &mass {
        let s = *state_of.entry(*state).or_insert_with(|| {
            states.push(J::from(physics.state_text(*state).1.clone()));
            states.len() - 1
        });
        let m = match mind_of.get(&mind.cid) {
            Some(&m) => m,
            None => {
                let mut law = vec![0.0; physics.n_actions(1)];
                for &(b, p) in belief::action_distribution(&mut bank, mind).map_err(|e| e.to_string())?.iter() {
                    law[b] = p;
                }
                let mut item = Map::new();
                item.insert("digest".into(), J::from(belief::digest_of(mind.belief.as_ref().unwrap()).to_string()));
                item.insert("law".into(), J::from(law));
                minds.push(J::Object(item));
                mind_of.insert(mind.cid, minds.len() - 1);
                minds.len() - 1
            }
        };
        atoms.push(J::Array(vec![J::from(s), J::from(m), J::from(*p)]));
    }
    let mut out = Map::new();
    out.insert("states".into(), J::Array(states));
    out.insert("minds".into(), J::Array(minds));
    out.insert("atoms".into(), J::Array(atoms));
    Ok(J::Object(out))
}

/// i's decision and its loss when the search is without noise but j's law is that of a reading.
fn limits(row: &Map<String, J>, cache: usize, ties: i64) -> Result<J, String> {
    let mut out = Map::new();
    for (name, shared, single) in [("reference", false, false), ("shared", true, false), ("single", false, true), ("both", true, true)] {
        let (mut losses, mut tables) = (vec![], vec![]);
        for number in 0..if single { ties } else { 1 } {
            let (mut bank, mass, problem) = replay(row, cache)?;
            let physics = problem.physics.clone();
            let mut limit = Limit { bank: &mut bank, reading: Reading { shared, single: single.then_some(number) }, laws: FxHashMap::default() };
            let q: Vec<(usize, f64)> = limit.values(&mass, problem.horizon)?.into_iter().enumerate().collect();
            losses.push(loss(&*physics, &greedy_policy(&q, TIE_TOLERANCE), &problem.q).as_f64().unwrap());
            if name == "reference" {
                // The same values by two programs.
                for (action, value) in problem.q.as_ref().unwrap() {
                    let other = q[physics.action_index(0, action).unwrap()].1;
                    if (other - value).abs() > 1e-9 * value.abs().max(1.0) {
                        return Err(format!("two exact values of {action}: {value} and {other}"));
                    }
                }
            }
            tables.push(crate::run::action_map(&*physics, &q));
        }
        if name == "reference" {
            continue;
        }
        let mut item = Map::new();
        item.insert("loss".into(), J::from(losses.iter().sum::<f64>() / losses.len() as f64));
        item.insert("losses".into(), J::from(losses));
        item.insert("q".into(), J::Array(tables));
        out.insert(name.into(), J::Object(item));
    }
    Ok(J::Object(out))
}
