//! A domain as integer tables: states and observations get small integers in the order in which they are first met, and every law is
//! computed once, on first use, and kept. The planners know integers only.

use std::any::Any;
use std::cell::RefCell;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use crate::domains::{self, Joint, Native};
use crate::pyval::V;

/// One outcome of a transition law: next state, probability, and the reward of each agent (`get_reward(s, a, s', agent)`).
#[derive(Clone, Copy, Debug)]
pub struct Trans {
    pub to: u32,
    pub p: f64,
    pub r: [f64; 2],
}

pub type Law = Rc<[(u32, f64)]>;

pub trait Physics {
    /// The name in the problem files, e.g. "uav".
    fn name(&self) -> &str;
    fn n_actions(&self, agent: usize) -> usize;
    fn action_name(&self, agent: usize, action: usize) -> &'static str;
    fn action_index(&self, agent: usize, name: &str) -> Option<usize> {
        (0..self.n_actions(agent)).find(|&a| self.action_name(agent, a) == name)
    }
    fn initial(&self) -> Law;
    fn transition(&self, state: u32, joint: Joint) -> Rc<[Trans]>;
    /// `observation_distribution(s', a, agent)`: (observation id, probability).
    fn observe(&self, following: u32, joint: Joint, agent: usize) -> Law;
    fn terminal(&self, state: u32) -> bool;
    fn reward_bounds(&self, agent: usize) -> (f64, f64);
    fn all_observations(&self, agent: usize) -> Rc<[u32]>;
    fn obs_value(&self, obs: u32) -> V;
    fn obs_id(&self, value: &V) -> u32;
    /// `json.dumps(stable_value(state))` with default separators and compact.
    fn state_text(&self, state: u32) -> Rc<(String, String)>;
    fn state_value(&self, state: u32) -> V;
    /// `physics_identity(physics)` as the run of a JSON list, without brackets: loose and compact.
    fn identity(&self) -> &(String, String);
    fn as_any(&self) -> &dyn Any;
    fn states_known(&self) -> usize;
}

struct Inner<S> {
    states: Vec<S>,
    index: FxHashMap<S, u32>,
    terminal: Vec<bool>,
    trans: Vec<Option<Box<[Option<Rc<[Trans]>>]>>>,
    obs: FxHashMap<(u32, u8, u8, u8), Law>,
    observations: Vec<V>,
    obs_index: FxHashMap<V, u32>,
    texts: Vec<Option<Rc<(String, String)>>>,
    initial: Option<Law>,
    all_obs: [Option<Rc<[u32]>>; 2],
}

pub struct Tables<D: Native> {
    pub native: D,
    name: String,
    identity: (String, String),
    joints: usize,
    inner: RefCell<Inner<D::S>>,
}

impl<D: Native> Tables<D> {
    pub fn new(native: D, name: &str) -> Self {
        let (module, qual, attrs) = native.identity();
        let identity = |loose: bool| {
            let sep = if loose { ", " } else { "," };
            let mut out = String::new();
            crate::pyval::json_str(&mut out, module);
            out.push_str(sep);
            crate::pyval::json_str(&mut out, qual);
            out.push_str(sep);
            attrs.write_stable(&mut out, loose);
            out
        };
        let identity = (identity(true), identity(false));
        let joints = native.actions(0).len() * native.actions(1).len();
        Tables {
            native,
            name: name.to_string(),
            identity,
            joints,
            inner: RefCell::new(Inner {
                states: Vec::new(),
                index: FxHashMap::default(),
                terminal: Vec::new(),
                trans: Vec::new(),
                obs: FxHashMap::default(),
                observations: Vec::new(),
                obs_index: FxHashMap::default(),
                texts: Vec::new(),
                initial: None,
                all_obs: [None, None],
            }),
        }
    }

    fn intern(&self, inner: &mut Inner<D::S>, state: D::S) -> u32 {
        if let Some(&k) = inner.index.get(&state) {
            return k;
        }
        let k = inner.states.len() as u32;
        inner.terminal.push(self.native.terminal(&state));
        inner.index.insert(state.clone(), k);
        inner.states.push(state);
        inner.trans.push(None);
        inner.texts.push(None);
        k
    }

    fn intern_obs(inner: &mut Inner<D::S>, value: V) -> u32 {
        if let Some(&k) = inner.obs_index.get(&value) {
            return k;
        }
        let k = inner.observations.len() as u32;
        inner.obs_index.insert(value.clone(), k);
        inner.observations.push(value);
        k
    }

    pub fn state(&self, id: u32) -> D::S {
        self.inner.borrow().states[id as usize].clone()
    }

    pub fn state_id(&self, state: D::S) -> u32 {
        let mut inner = self.inner.borrow_mut();
        self.intern(&mut inner, state)
    }
}

impl<D: Native + 'static> Physics for Tables<D> {
    fn name(&self) -> &str {
        &self.name
    }
    fn n_actions(&self, agent: usize) -> usize {
        self.native.actions(agent).len()
    }
    fn action_name(&self, agent: usize, action: usize) -> &'static str {
        self.native.actions(agent)[action]
    }
    fn initial(&self) -> Law {
        let mut inner = self.inner.borrow_mut();
        if let Some(law) = &inner.initial {
            return law.clone();
        }
        let law: Law = self.native.initial().into_iter().map(|(st, p)| (self.intern(&mut inner, st), p)).collect();
        inner.initial = Some(law.clone());
        law
    }
    fn transition(&self, state: u32, joint: Joint) -> Rc<[Trans]> {
        let slot = joint[0] * self.native.actions(1).len() + joint[1];
        let mut inner = self.inner.borrow_mut();
        if let Some(row) = &inner.trans[state as usize]
            && let Some(law) = &row[slot]
        {
            return law.clone();
        }
        let source = inner.states[state as usize].clone();
        let law: Rc<[Trans]> = self
            .native
            .transition(&source, joint)
            .into_iter()
            .map(|(following, p)| {
                let r = [self.native.reward(&source, joint, &following, 0), self.native.reward(&source, joint, &following, 1)];
                Trans { to: self.intern(&mut inner, following), p, r }
            })
            .collect();
        let joints = self.joints;
        let row = inner.trans[state as usize].get_or_insert_with(|| vec![None; joints].into_boxed_slice());
        row[slot] = Some(law.clone());
        law
    }
    fn observe(&self, following: u32, joint: Joint, agent: usize) -> Law {
        let key = (following, joint[0] as u8, joint[1] as u8, agent as u8);
        let mut inner = self.inner.borrow_mut();
        if let Some(law) = inner.obs.get(&key) {
            return law.clone();
        }
        let state = inner.states[following as usize].clone();
        let law: Law = self.native.observation(&state, joint, agent).into_iter().map(|(o, p)| (Self::intern_obs(&mut inner, o), p)).collect();
        inner.obs.insert(key, law.clone());
        law
    }
    fn terminal(&self, state: u32) -> bool {
        self.inner.borrow().terminal[state as usize]
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        self.native.reward_bounds(agent)
    }
    fn all_observations(&self, agent: usize) -> Rc<[u32]> {
        let mut inner = self.inner.borrow_mut();
        if let Some(all) = &inner.all_obs[agent] {
            return all.clone();
        }
        let all: Rc<[u32]> = self.native.all_observations(agent).into_iter().map(|o| Self::intern_obs(&mut inner, o)).collect();
        inner.all_obs[agent] = Some(all.clone());
        all
    }
    fn obs_value(&self, obs: u32) -> V {
        self.inner.borrow().observations[obs as usize].clone()
    }
    fn obs_id(&self, value: &V) -> u32 {
        let mut inner = self.inner.borrow_mut();
        Self::intern_obs(&mut inner, value.clone())
    }
    fn state_text(&self, state: u32) -> Rc<(String, String)> {
        let mut inner = self.inner.borrow_mut();
        if let Some(text) = &inner.texts[state as usize] {
            return text.clone();
        }
        let value = self.native.value(&inner.states[state as usize]);
        let text = Rc::new((value.stable(true), value.stable(false)));
        inner.texts[state as usize] = Some(text.clone());
        text
    }
    fn state_value(&self, state: u32) -> V {
        let inner = self.inner.borrow();
        self.native.value(&inner.states[state as usize])
    }
    fn identity(&self) -> &(String, String) {
        &self.identity
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn states_known(&self) -> usize {
        self.inner.borrow().states.len()
    }
}

/// The two accuracies, in percent, of a made domain such as `tiger-g80-c75`.
fn percents(domain: &str, words: [&str; 3]) -> Result<[f64; 2], String> {
    let parts: Vec<&str> = domain.split('-').collect();
    let number = |p: &str, prefix: &str| p.strip_prefix(prefix).and_then(|n| n.parse::<u32>().ok()).filter(|n| *n <= 100).map(|n| n as f64 / 100.0);
    match parts[..] {
        [word, a, b] if word == words[0] => number(a, words[1]).zip(number(b, words[2])).map(|(a, b)| [a, b]),
        _ => None,
    }
    .ok_or_else(|| format!("unknown made domain {domain:?}"))
}

/// `make_physics(domain)` of reachable_decisions.
pub fn make_physics(domain: &str) -> Result<Rc<dyn Physics>, String> {
    let physics: Rc<dyn Physics> = match domain {
        "uav" => Rc::new(Tables::new(domains::Uav::default(), domain)),
        "tiger-joint" => Rc::new(Tables::new(domains::Tiger::joint(40.0), domain)),
        "wumpus3" => Rc::new(Tables::new(domains::Wumpus { width: 3, height: 3, n_pits: 1 }, domain)),
        "wumpus4" => Rc::new(Tables::new(domains::Wumpus { width: 4, height: 4, n_pits: 2 }, domain)),
        // Made problems: changed sensors, start cells and hearing distance.
        _ if domain.starts_with("tiger-g") => {
            let [growl, creak] = percents(domain, ["tiger", "g", "c"])?;
            let mut tiger = domains::Tiger::joint(40.0);
            (tiger.growl, tiger.creak) = ([growl; 2], creak);
            Rc::new(Tables::new(tiger, domain))
        }
        _ if domain.starts_with("uav-u") => {
            let [uav_accuracy, target_accuracy] = percents(domain, ["uav", "u", "t"])?;
            Rc::new(Tables::new(domains::Uav { uav_accuracy, target_accuracy, ..Default::default() }, domain))
        }
        _ if domain.starts_with("pex-") => {
            let parts: Vec<&str> = domain.split('-').collect();
            let number = |p: &str, prefix: char| p.strip_prefix(prefix).and_then(|n| n.parse::<i64>().ok());
            let made = match parts[..] {
                ["pex", r, c, g, h] => {
                    let goals: Option<Vec<i64>> = g.strip_prefix('g').map(|g| g.split('+').map(|x| x.parse().unwrap_or(-1)).collect());
                    number(r, 'r').zip(number(c, 'c')).zip(goals).zip(number(h, 'h'))
                }
                _ => None,
            };
            let (((runner, chaser), goals), hearing) = made.ok_or_else(|| format!("unknown made domain {domain:?}"))?;
            let cells = [&goals[..], &[runner, chaser]].concat();
            if cells.iter().any(|c| !(0..64).contains(c) || domains::PE_BLOCKED.contains(c)) || goals.contains(&runner) || goals.contains(&chaser) {
                return Err(format!("{domain:?}: a cell that is a wall, or a goal that is a start"));
            }
            Rc::new(Tables::new(domains::PursuitEvasion::changed(runner, chaser, goals, hearing), domain))
        }
        _ if domain.starts_with("pe-") => {
            let parts: Vec<&str> = domain.split('-').collect();
            let number = |p: &str, prefix: char| p.strip_prefix(prefix).and_then(|n| n.parse::<i64>().ok());
            let model = match parts[..] {
                ["pe", r, c] => number(r, 'r').zip(number(c, 'c')).and_then(|(r, c)| domains::PursuitEvasion::new(r, c)),
                _ => None,
            };
            Rc::new(Tables::new(model.ok_or_else(|| format!("unsupported Pursuit-Evasion domain {domain:?}"))?, domain))
        }
        _ if domain.starts_with("rc-") => {
            let model = domains::RunnerChaser::new(&domain[3..]).ok_or_else(|| format!("unknown Runner-Chaser layout {domain:?}"))?;
            Rc::new(Tables::new(model, domain))
        }
        _ => return Err(format!("Unknown domain {domain:?}")),
    };
    Ok(physics)
}
