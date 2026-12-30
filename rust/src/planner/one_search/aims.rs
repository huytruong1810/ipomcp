//! Domains in which nobody knows how much the other agent cares for each of its aims.
//!
//! `DOMAIN+AIM+AIM...` is the domain in which j's reward is the sum of what these aims pay, each times its weight. j knows its weights, they
//! never change, and nothing that anybody sees depends on them. An aim is one of these, or the sum of several (`own,post7x10`):
//! - `own`: what the domain pays;
//! - `gain`, `fear`, `cost`: the three parts of it, what it pays where that is more than nothing, where it is the least that it ever pays, and
//!   everywhere else; with a number behind (`cost20`) so many times as much. In Pursuit-Evasion: to arrive, to be seen, and a step more;
//! - `exit<place>x<pay>`: so much where the domain pays more than nothing and j stands at this place, for games with several exits (`exits.rs`);
//! - `post<place>x<pay>`: so much for each step after which j stands at this place (`post7x10`; in the UAV game row and column, `post02x10`);
//! - `rest<pay>`: so much less for each step that takes j to another place;
//! - `friend` and `foe`: what i gets, and its loss.
//!
//! What a plan returns is linear in the weights, as it is in a belief. So a mind with the weights g plans like one that believes with
//! probability g_k that the k-th aim alone counts, and that never learns more about it. A state here is a physical state with the number of an
//! aim, which no move changes and no observation shows, and all minds of j after one history are the mixtures of K beliefs that differ in the
//! aim alone. Agent i's problem does not depend on it: its states have the number 0.

use std::any::Any;
use std::cell::RefCell;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::super::state_tables::Alike;
use super::exits::AnyExit;
use crate::domains::{Joint, PeState, PursuitEvasion, NO_DIR};
use crate::num::{max, min};
use crate::physics::{Law, Physics, Tables, Trans};
use crate::pyval::{s, V};

#[derive(Clone)]
enum Part {
    Own,
    Gain(f64),
    Fear(f64),
    Cost(f64),
    Exit(String, f64),
    Post(String, f64),
    Rest(f64),
    /// What i gets, times this.
    Of(f64),
}

pub struct Aims {
    inner: Rc<dyn Physics>,
    name: String,
    aims: Vec<(String, Vec<Part>)>,
    identity: (String, String),
    laws: RefCell<FxHashMap<(u32, Joint), Rc<[Trans]>>>,
    texts: RefCell<FxHashMap<u32, Rc<(String, String)>>>,
}

/// The physics of a problem file: a variant of a domain, or one with several aims.
pub fn physics(name: &str) -> Result<Rc<dyn Physics>, String> {
    let domain = name.split('+').next().unwrap();
    let inner = match domain.strip_suffix("-exits") {
        Some(domain) => super::exits::physics(domain)?,
        None => super::super::variants::physics(domain)?,
    };
    over(inner, name)
}

/// A domain with the aims that stand in the name.
pub fn over(inner: Rc<dyn Physics>, name: &str) -> Result<Rc<dyn Physics>, String> {
    let parts = name.split('+').skip(1);
    let aim = |text: &str| text.split(',').map(part).collect::<Result<Vec<Part>, String>>();
    let aims = parts.map(|text| Ok((text.to_string(), aim(text)?))).collect::<Result<Vec<_>, String>>()?;
    if aims.is_empty() {
        return Ok(inner);
    }
    if aims.iter().flat_map(|x| &x.1).any(|x| matches!(x, Part::Rest(_) | Part::Post(..) | Part::Exit(..))) && stands(&inner.state_value(inner.initial()[0].0)).is_none() {
        return Err(format!("{name}: j has no place"));
    }
    let end = |x: &String| format!("{x}, {name:?}");
    let identity = (end(&inner.identity().0), end(&inner.identity().1));
    Ok(Rc::new(Aims { inner, name: name.into(), aims, identity, laws: Default::default(), texts: Default::default() }))
}

/// Where there are states that lead on in the same way: in Pursuit-Evasion the two directions tell what is seen on arrival and whether the game ends
/// there, nothing later. In the other domains no two states are the same in this way.
pub fn alike(physics: &Rc<dyn Physics>) -> Option<Rc<Alike>> {
    let (inner, parts) = physics.as_any().downcast_ref::<Aims>().map_or((physics.clone(), 1), |x| (x.inner.clone(), x.count()));
    fn of(physics: &dyn Physics, state: u32) -> Option<PeState> {
        let any = physics.as_any();
        any.downcast_ref::<Tables<PursuitEvasion>>().map(|x| x.state(state)).or_else(|| any.downcast_ref::<Tables<AnyExit>>().map(|x| x.state(state)))
    }
    of(&*inner, inner.initial()[0].0)?;
    let way = move |state: u32| {
        let (runner, chaser, direction, _, goal) = of(&*inner, state).expect("a state of the pursuit");
        [runner, chaser, goal + 1, (direction == NO_DIR) as i64].iter().fold(0, |x, &y| x << 8 | y as u64)
    };
    Some(Rc::new(Alike::new(parts, way)))
}

fn part(text: &str) -> Result<Part, String> {
    let bad = || format!("unknown aim {text:?}");
    let number = |x: &str| x.parse::<f64>().map_err(|_| bad());
    Ok(match text {
        "own" => Part::Own,
        "friend" => Part::Of(1.0),
        "foe" => Part::Of(-1.0),
        _ => {
            let times = |name: &str| text.strip_prefix(name).map(|x| if x.is_empty() { Ok(1.0) } else { number(x) });
            if let Some(x) = times("gain") {
                Part::Gain(x?)
            } else if let Some(x) = times("fear") {
                Part::Fear(x?)
            } else if let Some(x) = times("cost") {
                Part::Cost(x?)
            } else if let Some(pay) = text.strip_prefix("rest") {
                Part::Rest(number(pay)?)
            } else if let Some((place, pay)) = text.strip_prefix("exit").and_then(|x| x.split_once('x')) {
                Part::Exit(place.into(), number(pay)?)
            } else {
                let (place, pay) = text.strip_prefix("post").and_then(|x| x.split_once('x')).ok_or_else(bad)?;
                Part::Post(place.into(), number(pay)?)
            }
        }
    })
}

/// Where j stands in this state, as in a name: the numbers of its place one after the other. A state is (i's place, j's place), in Pursuit-Evasion
/// (j's place, i's place, two directions, j's goal). None where nobody has a place.
fn stands(state: &V) -> Option<String> {
    fn text(value: &V) -> Option<String> {
        match value {
            V::Int(x) => Some(x.to_string()),
            V::Seq(items) => items.iter().map(text).collect(),
            _ => None,
        }
    }
    match state {
        V::Seq(items) if items.len() == 2 => text(&items[1]),
        V::Seq(items) if items.len() == 5 => text(&items[0]),
        _ => None,
    }
}

impl Aims {
    /// The physical states at the start with every aim.
    pub fn starts(&self) -> Vec<u32> {
        self.inner.initial().iter().flat_map(|&(at, _)| (0..self.aims.len()).map(move |k| (at, k))).map(|(at, k)| self.id(at, k)).collect()
    }

    pub fn count(&self) -> usize {
        self.aims.len()
    }

    /// This state with another aim.
    pub fn with(&self, state: u32, k: usize) -> u32 {
        self.id(self.of(state).0, k)
    }

    fn id(&self, at: u32, k: usize) -> u32 {
        at * self.aims.len() as u32 + k as u32
    }

    fn of(&self, state: u32) -> (u32, usize) {
        (state / self.aims.len() as u32, state as usize % self.aims.len())
    }

    fn pays(&self, part: &Part, from: u32, next: &Trans) -> f64 {
        let place = |state: u32| stands(&self.inner.state_value(state));
        let (own, least) = (next.r[1], self.inner.reward_bounds(1).0);
        match part {
            Part::Own => own,
            Part::Gain(times) => if own > 0.0 { times * own } else { 0.0 },
            Part::Fear(times) => if own <= 0.0 && own == least { times * own } else { 0.0 },
            Part::Cost(times) => if own <= 0.0 && own != least { times * own } else { 0.0 },
            Part::Of(sign) => sign * next.r[0],
            Part::Rest(pay) => if place(from) == place(next.to) { 0.0 } else { -pay },
            Part::Exit(at, pay) => if own > 0.0 && place(next.to).as_ref() == Some(at) { *pay } else { 0.0 },
            Part::Post(at, pay) => if place(next.to).as_ref() == Some(at) && !self.inner.terminal(next.to) { *pay } else { 0.0 },
        }
    }
}

impl Physics for Aims {
    fn name(&self) -> &str {
        &self.name
    }
    fn n_actions(&self, agent: usize) -> usize {
        self.inner.n_actions(agent)
    }
    fn action_name(&self, agent: usize, action: usize) -> &'static str {
        self.inner.action_name(agent, action)
    }
    fn initial(&self) -> Law {
        self.inner.initial().iter().map(|&(at, p)| (self.id(at, 0), p)).collect()
    }
    fn transition(&self, state: u32, joint: Joint) -> Rc<[Trans]> {
        if let Some(law) = self.laws.borrow().get(&(state, joint)) {
            return law.clone();
        }
        let (at, k) = self.of(state);
        let pays = |next: &Trans| self.aims[k].1.iter().map(|part| self.pays(part, at, next)).sum();
        let law: Rc<[Trans]> = self.inner.transition(at, joint).iter().map(|next| Trans { to: self.id(next.to, k), p: next.p, r: [next.r[0], pays(next)] }).collect();
        self.laws.borrow_mut().insert((state, joint), law.clone());
        law
    }
    fn observe(&self, following: u32, joint: Joint, agent: usize) -> Law {
        self.inner.observe(self.of(following).0, joint, agent)
    }
    fn terminal(&self, state: u32) -> bool {
        self.inner.terminal(self.of(state).0)
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        if agent == 0 {
            return self.inner.reward_bounds(0);
        }
        let of = |part: &Part| match part {
            Part::Own => self.inner.reward_bounds(1),
            Part::Gain(times) => (0.0, times * max(self.inner.reward_bounds(1).1, 0.0)),
            Part::Fear(times) | Part::Cost(times) => (times * min(self.inner.reward_bounds(1).0, 0.0), 0.0),
            Part::Of(sign) => {
                let (low, high) = self.inner.reward_bounds(0);
                (min(sign * low, sign * high), max(sign * low, sign * high))
            }
            Part::Rest(pay) => (min(-pay, 0.0), max(-pay, 0.0)),
            Part::Exit(_, pay) | Part::Post(_, pay) => (min(*pay, 0.0), max(*pay, 0.0)),
        };
        let aim = |parts: &[Part]| parts.iter().map(of).fold((0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1));
        self.aims.iter().map(|x| aim(&x.1)).reduce(|x, y| (min(x.0, y.0), max(x.1, y.1))).expect("an aim")
    }
    fn all_observations(&self, agent: usize) -> Rc<[u32]> {
        self.inner.all_observations(agent)
    }
    fn obs_value(&self, obs: u32) -> V {
        self.inner.obs_value(obs)
    }
    fn obs_id(&self, value: &V) -> u32 {
        self.inner.obs_id(value)
    }
    fn state_text(&self, state: u32) -> Rc<(String, String)> {
        let text = || {
            let value = self.state_value(state);
            Rc::new((value.stable(true), value.stable(false)))
        };
        self.texts.borrow_mut().entry(state).or_insert_with(text).clone()
    }
    fn state_value(&self, state: u32) -> V {
        let (at, k) = self.of(state);
        V::Seq(vec![self.inner.state_value(at), s(&self.aims[k].0)])
    }
    fn identity(&self) -> &(String, String) {
        &self.identity
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn states_known(&self) -> usize {
        self.inner.states_known() * self.aims.len()
    }
    fn again(&self) -> Rc<dyn Physics> {
        let (name, aims, identity) = (self.name.clone(), self.aims.clone(), self.identity.clone());
        Rc::new(Aims { inner: self.inner.again(), name, aims, identity, laws: Default::default(), texts: Default::default() })
    }
    fn there(&self, state: u32, there: &dyn Physics) -> u32 {
        let there = there.as_any().downcast_ref::<Aims>().expect("the same laws");
        there.id(self.inner.there(self.of(state).0, &*there.inner), self.of(state).1)
    }
}
