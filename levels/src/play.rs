//! The return of a planner of agent 0 in the real game (annex 2, section 4): the exact expected sum of discounted rewards over j's type, the states, all observations and all ties.

use crate::fault::fault;
use crate::solve::{From, Next, Solver, Start, discount, largest, members};
use crate::whole::{Int, Sum, sum};

/// What the annex asks for, for one start of the real game.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Got {
    pub mean: f64,
    /// Ties broken against the planner and for it.
    pub ties: [f64; 2],
    pub rescue: f64,
    /// The probabilities that agent 0 and j are ever lost.
    pub lost: [f64; 2],
    /// What a rescue adds, summed up where agent 0 gets lost.
    pub gain: f64,
}

/// One belief of the planner that can be reached in the game, with what follows it.
struct Node {
    belief: Vec<(u32, f64)>,
    from: From,
    /// The steps that are left, and the best actions for them.
    steps: usize,
    best: u8,
    ready: u8,
    next: Vec<(u8, u16, u32)>,
}

/// A planner of agent 0: its belief at the start and all beliefs that follow.
pub struct Planner {
    nodes: Vec<Node>,
    /// V_H of the belief at the start.
    pub value: f64,
}

/// The weights of the three types: whole numbers in proportion to their probabilities.
pub type Types = [u64; 3];

impl Planner {
    /// The planner that gives the types these weights.
    pub fn new(solver: &mut Solver, start: &Start, models: &[[u32; 3]], types: Types) -> Planner {
        let weights = mixture(solver, start, models, types);
        let total: u64 = weights.iter().map(|w| w.1).sum();
        let belief = weights.iter().map(|&(pair, w)| (pair, w as f64 / total as f64)).collect();
        let mut planner = Planner { nodes: vec![Node { belief, from: From::Start(weights.into()), steps: solver.horizon, best: 0, ready: 0, next: vec![] }], value: 0.0 };
        planner.value = planner.best(solver, 0).1;
        planner
    }

    /// The best actions at a node, and the value there if it has just been worked out.
    fn best(&mut self, solver: &mut Solver, node: usize) -> (u8, f64) {
        if self.nodes[node].best != 0 {
            return (self.nodes[node].best, f64::NAN);
        }
        let n = solver.game.actions[0];
        let steps = if fault("agent 0 plans H steps at every step") { solver.horizon } else { self.nodes[node].steps };
        let belief = self.nodes[node].belief.clone();
        let q = solver.plan(0, &belief, steps);
        let mut set = solver.decide(0, 2, &q[..n], steps, |s| self.whole(s, node));
        if fault("agent 0 takes only the first of the best actions") {
            set &= set.wrapping_neg();
        }
        self.nodes[node].best = set;
        (set, largest(&q[..n]))
    }

    fn whole(&self, solver: &mut Solver, node: usize) -> Vec<(u32, Int)> {
        match self.nodes[node].from.clone() {
            From::Start(weights) => weights.iter().map(|&(pair, w)| (pair, Int::new(w as i128))).collect(),
            From::After(before, own, class) => {
                let belief = self.whole(solver, before as usize);
                solver.whole_step(0, &belief, own as usize, Some(class)).pop().unwrap().1
            }
        }
    }

    /// The node after an own action and an observation in a game that goes on, None if the planner holds that impossible.
    fn after(&mut self, solver: &mut Solver, node: usize, own: usize, class: u16) -> Option<usize> {
        if self.nodes[node].ready >> own & 1 == 0 {
            let (belief, steps) = (self.nodes[node].belief.clone(), self.nodes[node].steps);
            for (class, list) in solver.step(0, &belief, own) {
                let mass = sum(list.iter().map(|e| e.1));
                let belief = list.into_iter().map(|(pair, w)| (pair, w / mass)).collect();
                self.nodes.push(Node { belief, from: From::After(node as u32, own as u8, class), steps: steps - 1, best: 0, ready: 0, next: vec![] });
                let new = self.nodes.len() as u32 - 1;
                self.nodes[node].next.push((own as u8, class, new));
            }
            self.nodes[node].ready |= 1 << own;
        }
        let found = self.nodes[node].next.iter().find(|n| n.0 as usize == own && n.1 == class).map(|n| n.2 as usize);
        if found.is_none() && fault("a lost agent goes on with its old belief") {
            let (belief, from, steps) = (self.nodes[node].belief.clone(), self.nodes[node].from.clone(), self.nodes[node].steps - 1);
            self.nodes.push(Node { belief, from, steps, best: 0, ready: 0, next: vec![] });
            return Some(self.nodes.len() - 1);
        }
        found
    }

    /// The belief of a node, for the worked examples.
    pub fn belief(&mut self, solver: &mut Solver, history: &[(usize, u16)]) -> Option<Vec<(u32, f64)>> {
        let mut node = 0;
        for &(own, class) in history {
            node = self.after(solver, node, own, class)?;
        }
        Some(self.nodes[node].belief.clone())
    }

    /// The return in the game that starts with these weights.
    pub fn play(&mut self, solver: &mut Solver, real: &Real) -> Got {
        let mut got = self.go(solver, 0, &real.weights, 0, real);
        if fault("the first reward is discounted") {
            (got.mean, got.ties, got.rescue) = (got.mean * discount(), got.ties.map(|x| x * discount()), got.rescue * discount());
        }
        got
    }

    fn go(&mut self, solver: &mut Solver, node: usize, weights: &[(u32, f64)], time: usize, real: &Real) -> Got {
        let set = self.best(solver, node).0;
        let now = real.now(solver, weights, time);
        let mut each: Vec<Got> = Vec::new();
        for own in members(set) {
            let mut later = [Sum::default(); 7];
            if time + 1 < solver.horizon {
                let (lost, kids) = real.step(solver, weights, own, time);
                later[5].add(lost);
                for (class, kid) in kids {
                    let got = match self.after(solver, node, own, class) {
                        Some(next) => self.go(solver, next, &kid, time + 1, real),
                        None => {
                            let steps = solver.horizon - time - 1;
                            #[cfg(feature = "faults")]
                            if fault("a lost agent 0 is random for one step only") {
                                let mut got = self.forgetful(solver, &kid, time + 1, real);
                                got.lost[0] = sum(kid.iter().map(|e| e.1));
                                add(&mut later, got);
                                continue;
                            }
                            let mut got = random(solver, &kid, time + 1, real);
                            let best = if fault("the rescue uses the planner's belief") {
                                let belief = self.nodes[node].belief.clone();
                                solver.value(0, &belief, steps) * sum(kid.iter().map(|e| e.1))
                            } else {
                                solver.value(0, &kid, steps)
                            };
                            (got.rescue, got.gain) = (best, best - got.mean);
                            got.lost[0] = sum(kid.iter().map(|e| e.1));
                            got
                        }
                    };
                    add(&mut later, got);
                }
            }
            let [mean, low, high, rescue, lost0, lost1, gain] = later.map(Sum::get);
            let g = discount();
            each.push(Got { mean: now[own] + g * mean, ties: [now[own] + g * low, now[own] + g * high], rescue: now[own] + g * rescue, lost: [lost0, lost1], gain: g * gain });
        }
        let mean = |of: fn(&Got) -> f64| sum(each.iter().map(of)) / each.len() as f64;
        Got {
            mean: mean(|x| x.mean),
            ties: [each.iter().map(|x| x.ties[0]).fold(f64::INFINITY, f64::min), each.iter().map(|x| x.ties[1]).fold(f64::NEG_INFINITY, f64::max)],
            rescue: mean(|x| x.rescue),
            lost: [mean(|x| x.lost[0]), mean(|x| x.lost[1])],
            gain: mean(|x| x.gain),
        }
    }
}

fn add(sums: &mut [Sum; 7], got: Got) {
    for (sum, x) in sums.iter_mut().zip([got.mean, got.ties[0], got.ties[1], got.rescue, got.lost[0], got.lost[1], got.gain]) {
        sum.add(x);
    }
}

/// The start weights: the state, and the model that j's type has there.
fn mixture(solver: &mut Solver, start: &Start, models: &[[u32; 3]], types: Types) -> Vec<(u32, u64)> {
    let mut out = Vec::new();
    for (&(state, w), models) in start.states.iter().zip(models) {
        for (&model, k) in models.iter().zip(types) {
            if w > 0 && k > 0 {
                out.push((solver.pair(0, state, model), w * k));
            }
        }
    }
    out
}

/// The real game: the states at the start and the types with their true weights.
pub struct Real {
    pub weights: Vec<(u32, f64)>,
    #[cfg_attr(not(feature = "faults"), allow(dead_code))]
    draw: Vec<(u32, [(u32, f64); 3])>,
}

impl Real {
    pub fn new(solver: &mut Solver, start: &Start, models: &[[u32; 3]], types: Types) -> Real {
        let all: u64 = start.states.iter().map(|s| s.1).sum::<u64>() * types.iter().sum::<u64>();
        let weights = mixture(solver, start, models, types).into_iter().map(|(pair, w)| (pair, w as f64 / all as f64)).collect();
        let parts = types.map(|k| k as f64 / types.iter().sum::<u64>() as f64);
        let draw = start.states.iter().zip(models).map(|(s, m)| (s.0, [0, 1, 2].map(|k| (m[k], parts[k])))).collect();
        Real { weights, draw }
    }

    fn now(&self, solver: &mut Solver, weights: &[(u32, f64)], _time: usize) -> [f64; 5] {
        #[cfg(feature = "faults")]
        if fault("j plans only to the end of the game") {
            let look = solver.horizon - _time;
            let n = solver.game.actions[0];
            let mut out = [0.0; 5];
            (0..n).for_each(|own| out[own] = solver.by_hand(0, weights, own, look, false).0);
            return out;
        }
        solver.now(0, weights)
    }

    /// The probability that j gets lost in this step, and what follows an own action.
    fn step(&self, solver: &mut Solver, weights: &[(u32, f64)], own: usize, _time: usize) -> (f64, Next) {
        #[cfg(feature = "faults")]
        {
            let (short, keep) = (fault("j plans only to the end of the game"), fault("j does not learn"));
            if short || keep {
                let look = if short { solver.horizon - _time } else { solver.horizon };
                let (_, lost, next) = solver.by_hand(0, weights, own, look, keep);
                return (lost, next);
            }
            if fault("the level of j is drawn again at every step") {
                let mut next = solver.step(0, weights, own);
                for (_, list) in next.iter_mut() {
                    let mut new: Vec<(u32, f64)> = Vec::new();
                    for &(pair, w) in list.iter() {
                        let state = solver.of_pair(0, pair).0;
                        let draw = self.draw.iter().find(|d| d.0 == state).unwrap_or(&self.draw[0]).1;
                        for (model, p) in draw.into_iter().filter(|d| d.1 > 0.0) {
                            let pair = solver.pair(0, state, model);
                            match new.iter_mut().find(|e| e.0 == pair) {
                                Some(e) => e.1 += w * p,
                                None => new.push((pair, w * p)),
                            }
                        }
                    }
                    *list = new;
                }
                return (0.0, next);
            }
        }
        let mut lost = Sum::default();
        for &(pair, w) in weights {
            let p = solver.loses(0, pair, own);
            if p > 0.0 {
                lost.add(w * p);
            }
        }
        (lost.get(), solver.step(0, weights, own))
    }
}

/// Every action with the same probability at every step, from a time on.
fn random(solver: &mut Solver, weights: &[(u32, f64)], time: usize, real: &Real) -> Got {
    let n = solver.game.actions[0];
    let (mut total, mut lost, mut share) = (Sum::default(), Sum::default(), 1.0);
    let mut weights = weights.to_vec();
    for t in time..solver.horizon {
        let now = real.now(solver, &weights, t);
        total.add(share * (sum(now[..n].iter().copied()) / n as f64));
        if t + 1 == solver.horizon {
            break;
        }
        // what follows, whatever agent 0 does and sees
        let mut next: Vec<(u32, Sum)> = Vec::new();
        let mut place = rustc_hash::FxHashMap::default();
        for own in 0..n {
            let (part, kids) = real.step(solver, &weights, own, t);
            lost.add(part / n as f64);
            for (pair, w) in kids.into_iter().flat_map(|kid| kid.1) {
                let k = *place.entry(pair).or_insert_with(|| { next.push((pair, Sum::default())); next.len() - 1 });
                next[k].1.add(w / n as f64);
            }
        }
        weights = next.into_iter().map(|(pair, w)| (pair, w.get())).collect();
        share *= discount();
        if weights.is_empty() {
            break;
        }
    }
    let mean = total.get();
    Got { mean, ties: [mean; 2], rescue: mean, lost: [0.0, lost.get()], gain: 0.0 }
}

/// The agent that acts at random from the start.
pub fn always_random(solver: &mut Solver, real: &Real) -> Got {
    let mut got = random(solver, &real.weights, 0, real);
    if fault("the first reward is discounted") {
        got.mean *= discount();
        (got.ties, got.rescue) = ([got.mean; 2], got.mean);
    }
    got
}

#[cfg(feature = "faults")]
impl Planner {
    /// One random step, and after it plans from the belief at the start.
    fn forgetful(&mut self, solver: &mut Solver, weights: &[(u32, f64)], time: usize, real: &Real) -> Got {
        let n = solver.game.actions[0];
        let now = real.now(solver, weights, time);
        let mut mean = sum(now[..n].iter().copied()) / n as f64;
        if time + 1 < solver.horizon {
            let first = &self.nodes[0];
            let node = Node { belief: first.belief.clone(), from: first.from.clone(), steps: solver.horizon - time - 1, best: 0, ready: 0, next: vec![] };
            self.nodes.push(node);
            let node = self.nodes.len() - 1;
            for own in 0..n {
                for (_, kid) in real.step(solver, weights, own, time).1 {
                    mean += discount() / n as f64 * self.go(solver, node, &kid, time + 1, real).mean;
                }
            }
        }
        Got { mean, ties: [mean; 2], rescue: mean, lost: [0.0; 2], gain: 0.0 }
    }
}
