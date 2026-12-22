//! One agent's view of the physics: joint kernels with the private observations of both agents, and the state tables of `Frontier`
//! split by the other agent's first action.

use std::rc::Rc;

use super::super::{Frontier, LEVEL0};
use crate::num::{argmax, fsum};
use crate::physics::{Law, Physics};

/// One joint action at one state: the expected reward and the successors that do not end the episode.
pub struct Event {
    pub reward: f64,
    pub next: Box<[Next]>,
    /// Products (state, other action, next state, both observations), and the same without the other agent's observation.
    pub both: u64,
    pub own: u64,
}

pub struct Next {
    pub to: u32,
    pub p: f64,
    pub own: Law,
    pub other: Law,
}

/// One own action at one state, the other agent drawing its action from level 0's law.
pub struct Average {
    pub reward: f64,
    /// (own observation, next state, probability), sorted.
    pub rows: Box<[(u32, u32, f64)]>,
    /// The products behind it, as `Event::own` counts them, over all actions of the other agent.
    pub own: u64,
}

/// Bounds on the return from one state with r steps to go, by (own first action, the other's first action): `[a * others + b]`.
pub struct Pair {
    /// Of every policy that begins with a, whatever the other agent does later.
    pub up: Box<[f64]>,
    /// Of repeating a, against the worst that the other agent can do later.
    pub lo: Box<[f64]>,
}

pub struct Side {
    pub agent: usize,
    pub n: usize,
    pub others: usize,
    pub gamma: f64,
    physics: Rc<dyn Physics>,
    frontier: Frontier,
    events: Vec<Option<Box<[Option<Rc<Event>>]>>>,
    averages: Vec<Option<Box<[Option<Rc<Average>>]>>>,
    pairs: Vec<Vec<Option<Rc<Pair>>>>,
    /// Against level 0's law: `[lower; n], [upper; n]` of the own first action, by steps to go and state.
    known: Vec<Vec<Option<Rc<[f64]>>>>,
}

fn slot<T>(table: &mut Vec<Option<T>>, k: usize) -> &mut Option<T> {
    if table.len() <= k {
        table.resize_with(k + 1, || None);
    }
    &mut table[k]
}

impl Side {
    pub fn new(physics: &Rc<dyn Physics>, agent: usize, gamma: f64, horizon: usize) -> Side {
        let others = physics.n_actions(1 - agent);
        let frontier = Frontier {
            agent,
            level0: Some((0..others).map(|a| (a, 1.0 / others as f64)).collect()),
            kernels: Default::default(),
            qbar: Default::default(),
            alpha: Default::default(),
            nodes: Default::default(),
        };
        Side {
            agent,
            n: physics.n_actions(agent),
            others,
            gamma,
            physics: physics.clone(),
            frontier,
            events: Vec::new(),
            averages: Vec::new(),
            pairs: vec![Vec::new(); horizon + 1],
            known: vec![Vec::new(); horizon + 1],
        }
    }

    pub fn horizon(&self) -> usize {
        self.pairs.len() - 1
    }

    /// The products behind all tables made so far: kernel rows, times the own next actions for the upper ones.
    pub fn table_products(&self) -> u64 {
        let kernels = |state: u32, known: bool| {
            let laws = if known { vec![LEVEL0] } else { (0..self.others).collect() };
            (0..self.n).flat_map(move |a| laws.clone().into_iter().map(move |b| self.frontier.kernels[&(state, a, b)].clone()))
        };
        let upper = |state: u32, known: bool| kernels(state, known).map(|k| (self.n * k.groups().map(|g| g.1.len()).sum::<usize>()) as u64).sum::<u64>();
        let lower = |state: u32, known: bool| kernels(state, known).map(|k| k.alive.len() as u64).sum::<u64>();
        let split = self.pairs.iter().skip(1).flat_map(|by_state| by_state.iter().enumerate().filter(|x| x.1.is_some()).map(|x| x.0 as u32));
        self.frontier.qbar.keys().map(|k| upper(k.1, k.2)).sum::<u64>()
            + self.frontier.alpha.keys().map(|k| lower(k.1, k.2)).sum::<u64>()
            + split.map(|s| upper(s, false) + lower(s, false)).sum::<u64>()
    }

    pub fn event(&mut self, state: u32, a: usize, b: usize) -> Rc<Event> {
        let (n, others) = (self.n, self.others);
        let row = slot(&mut self.events, state as usize).get_or_insert_with(|| vec![None; n * others].into_boxed_slice());
        if let Some(e) = &row[a * others + b] {
            return e.clone();
        }
        let mut joint = [0; 2];
        joint[self.agent] = a;
        joint[1 - self.agent] = b;
        let law = self.physics.transition(state, joint);
        let reward = fsum(law.iter().map(|t| t.p * t.r[self.agent]));
        let next: Box<[Next]> = law
            .iter()
            .filter(|t| t.p > 0.0 && !self.physics.terminal(t.to))
            .map(|t| Next { to: t.to, p: t.p, own: self.physics.observe(t.to, joint, self.agent), other: self.physics.observe(t.to, joint, 1 - self.agent) })
            .collect();
        let own = 1 + next.iter().map(|x| x.own.len() as u64).sum::<u64>();
        let both = 1 + next.iter().map(|x| (x.own.len() * x.other.len()) as u64).sum::<u64>();
        let e = Rc::new(Event { reward, next, both, own });
        row[a * others + b] = Some(e.clone());
        e
    }

    pub fn average(&mut self, state: u32, a: usize) -> Rc<Average> {
        let n = self.n;
        if let Some(x) = &slot(&mut self.averages, state as usize).get_or_insert_with(|| vec![None; n].into_boxed_slice())[a] {
            return x.clone();
        }
        let kernel = self.frontier.kernel(&*self.physics, state, a, LEVEL0);
        let mut rows: Vec<(u32, u32, f64)> = kernel.groups().flat_map(|(o, group)| group.iter().map(move |&(s, p)| (o, s, p))).collect();
        rows.sort_unstable_by_key(|x| (x.0, x.1));
        let own = (0..self.others).map(|b| self.event(state, a, b).own).sum();
        let x = Rc::new(Average { reward: kernel.reward, rows: rows.into_boxed_slice(), own });
        self.averages[state as usize].as_mut().unwrap()[a] = Some(x.clone());
        x
    }

    pub fn pair(&mut self, r: usize, state: u32) -> Rc<Pair> {
        if let Some(p) = slot(&mut self.pairs[r], state as usize) {
            return p.clone();
        }
        let (n, others, gamma) = (self.n, self.others, self.gamma);
        let physics = self.physics.clone();
        let (mut up, mut lo) = (Vec::with_capacity(n * others), Vec::with_capacity(n * others));
        for a in 0..n {
            for b in 0..others {
                if r == 0 {
                    up.push(0.0);
                    lo.push(0.0);
                    continue;
                }
                let kernel = self.frontier.kernel(&*physics, state, a, b);
                let mut groups = Vec::with_capacity(kernel.observations.len());
                for (_, rows) in kernel.groups() {
                    let next: Vec<(f64, Rc<[f64]>)> = rows.iter().map(|&(s, w)| (w, self.frontier.qbar(&*physics, gamma, r - 1, s, false))).collect();
                    let by_action: Vec<f64> = (0..n).map(|k| fsum(next.iter().map(|(w, q)| w * q[k]))).collect();
                    groups.push(by_action[argmax(by_action.iter().copied()).unwrap()]);
                }
                up.push(kernel.reward + gamma * fsum(groups));
                let worst: Vec<f64> = kernel.alive.iter().map(|&(s, t)| t * self.frontier.alpha_lo(&*physics, gamma, r - 1, s, false)[a]).collect();
                lo.push(kernel.reward + gamma * fsum(worst));
            }
        }
        let p = Rc::new(Pair { up: up.into_boxed_slice(), lo: lo.into_boxed_slice() });
        self.pairs[r][state as usize] = Some(p.clone());
        p
    }

    /// By own first action: an upper bound on the return from `state` with r steps to go, whatever the other agent does.
    pub fn above(&mut self, r: usize, state: u32) -> Rc<[f64]> {
        let physics = self.physics.clone();
        self.frontier.qbar(&*physics, self.gamma, r, state, false)
    }

    pub fn known(&mut self, r: usize, state: u32) -> Rc<[f64]> {
        if let Some(k) = slot(&mut self.known[r], state as usize) {
            return k.clone();
        }
        let physics = self.physics.clone();
        let lo = self.frontier.alpha_lo(&*physics, self.gamma, r, state, true);
        let up = self.frontier.qbar(&*physics, self.gamma, r, state, true);
        let k: Rc<[f64]> = lo.iter().chain(up.iter()).copied().collect();
        self.known[r][state as usize] = Some(k.clone());
        k
    }
}
