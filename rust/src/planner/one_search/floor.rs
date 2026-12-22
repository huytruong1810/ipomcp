//! Level-1 models: an agent whose opponent draws its actions uniformly at random. Their searches share one graph: equal beliefs are one
//! belief, for every model and every number of steps to go, so no belief is updated twice by the same action, and what one model's search
//! learns below a belief holds for every model that reaches it.

use std::cell::Cell;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::side::Side;
use super::{bits, quantized, undecided, Config, Counts, Order, Verdict, SAME};
use crate::belief::Error;
use crate::num::argmax;

mod shared;

use shared::Shared;

/// What one own action does at a belief, whatever the number of steps to go.
struct Opening {
    reward: f64,
    /// (following belief, probability), observations with the same following belief together.
    following: Box<[(u32, f64)]>,
    /// (own observation, following belief), sorted.
    by_observation: Box<[(u32, u32)]>,
}

struct Belief {
    /// (state, probability), sorted by state.
    support: Rc<[(u32, f64)]>,
    opened: Box<[Option<Rc<Opening>>]>,
}

/// A belief with r steps to go.
struct Point {
    belief: u32,
    r: usize,
    /// The interval of every own action.
    lo: Box<[f64]>,
    up: Box<[f64]>,
    /// The width of the widest single action that is not opened yet in the plan that begins with each own action, weighted by the
    /// probability and the discount with which it enters the interval here.
    wide: Box<[f64]>,
    /// (following point, probability) below every action that is opened here.
    below: Box<[Option<Rc<[(u32, f64)]>>]>,
    /// (point, its action) above.
    above: Vec<(u32, u8)>,
    /// The action with the largest upper value; and the interval of the value with the widest single open action in the plan that begins with it.
    best: usize,
    summary: (f64, f64, f64),
}

impl Point {
    fn sum_up(&mut self) {
        self.best = argmax(self.up.iter().copied()).unwrap();
        self.summary = (self.lo[argmax(self.lo.iter().copied()).unwrap()], self.up[self.best], self.wide[self.best]);
    }
    /// Two more bounds on the value of action `a`. Both intervals hold the value: keep what is known, but never let rounding cross the ends.
    fn learn(&mut self, a: usize, lo: f64, up: f64) {
        let mut lo = if lo > self.lo[a] { lo } else { self.lo[a] };
        let mut up = if up < self.up[a] { up } else { self.up[a] };
        if lo > up {
            let middle = 0.5 * (lo + up);
            (lo, up) = (middle, middle);
        }
        (self.lo[a], self.up[a]) = (lo, up);
        self.sum_up();
    }
}

pub struct Floor {
    beliefs: Vec<Belief>,
    index: FxHashMap<Box<[(u32, u64)]>, Vec<u32>>,
    points: Vec<Point>,
    at: FxHashMap<(u32, usize), u32>,
    /// The points without anything above them whose intervals changed since `news` was read: the roots of models.
    changed: Vec<u32>,
    /// `Config::reuse`.
    reuse: bool,
    /// With `Config::shared`.
    shared: Option<Box<Shared>>,
}

impl Floor {
    pub fn new(config: &Config) -> Floor {
        let (reuse, shared) = (config.share && config.reuse, config.shared.then(Box::default));
        Floor { beliefs: Vec::new(), index: FxHashMap::default(), points: Vec::new(), at: FxHashMap::default(), changed: Vec::new(), reuse, shared }
    }

    fn fresh(&mut self, support: Vec<(u32, f64)>, n: usize) -> u32 {
        self.beliefs.push(Belief { support: support.into(), opened: vec![None; n].into_boxed_slice() });
        self.beliefs.len() as u32 - 1
    }

    /// The belief with this support (sorted by state, of total 1): equal beliefs are one.
    pub fn model(&mut self, support: Vec<(u32, f64)>, n: usize) -> u32 {
        let key: Box<[(u32, u64)]> = support.iter().map(|&(s, p)| (s, quantized(p))).collect();
        if let Some(found) = self.index.get(&key) {
            for &id in found {
                let known = &self.beliefs[id as usize].support;
                if known.iter().zip(&support).map(|(x, y)| (x.1 - y.1).abs()).sum::<f64>() <= SAME {
                    return id;
                }
            }
        }
        let id = self.fresh(support, n);
        self.index.entry(key).or_default().push(id);
        id
    }

    pub fn support(&self, belief: u32) -> Rc<[(u32, f64)]> {
        self.beliefs[belief as usize].support.clone()
    }

    /// One pass over the belief: the reward of action `a` and the following belief after every observation.
    fn open(&mut self, side: &mut Side, share: bool, belief: u32, a: usize, rows: &mut u64) -> Rc<Opening> {
        if let Some(o) = &self.beliefs[belief as usize].opened[a] {
            return o.clone();
        }
        let support = self.support(belief);
        let mut reward = 0.0;
        let mut flat: Vec<(u32, u32, f64)> = Vec::new();
        for &(s, p) in support.iter() {
            let average = side.average(s, a);
            reward += p * average.reward;
            *rows += average.own;
            flat.extend(average.rows.iter().map(|&(o, t, w)| (o, t, p * w)));
        }
        flat.sort_unstable_by_key(|x| (x.0, x.1));
        let (mut following, mut by_observation): (Vec<(u32, f64)>, Vec<(u32, u32)>) = (Vec::new(), Vec::new());
        for group in flat.chunk_by(|x, y| x.0 == y.0) {
            let (total, support) = normalized(group.iter().map(|x| (x.1, x.2)));
            // Without the shared graph every model has a tree of its own, as in the prototypes.
            let next = if share { self.model(support, side.n) } else { self.fresh(support, side.n) };
            by_observation.push((group[0].0, next));
            match following.iter_mut().find(|x| x.0 == next) {
                Some(x) => x.1 += total,
                None => following.push((next, total)),
            }
        }
        let opening = Rc::new(Opening { reward, following: following.into(), by_observation: by_observation.into() });
        self.beliefs[belief as usize].opened[a] = Some(opening.clone());
        opening
    }

    /// (observation, following belief) after action `a`: with the shared graph for every observation, else only for the one that is asked.
    pub fn after(&mut self, side: &mut Side, counts: &mut Counts, share: bool, belief: u32, a: usize, observation: u32) -> Vec<(u32, u32)> {
        if share {
            let after = self.open(side, true, belief, a, &mut counts.updates[1]).by_observation.to_vec();
            self.spread(side, counts, belief, a);
            return after;
        }
        let mut mass: Vec<(u32, f64)> = Vec::new();
        for &(s, p) in self.support(belief).iter() {
            for b in 0..side.others {
                let event = side.event(s, a, b);
                counts.updates[1] += event.next.len() as u64;
                for x in event.next.iter() {
                    mass.extend(x.own.iter().filter(|o| o.0 == observation).map(|o| (x.to, p / side.others as f64 * x.p * o.1)));
                }
            }
        }
        if mass.is_empty() {
            return Vec::new();
        }
        mass.sort_unstable_by_key(|x| x.0);
        vec![(observation, self.model(normalized(mass.into_iter()).1, side.n))]
    }

    /// The belief with r steps to go; at first every action has the interval that the tables give.
    pub fn point(&mut self, side: &mut Side, counts: &mut Counts, belief: u32, r: usize) -> u32 {
        if let Some(&p) = self.at.get(&(belief, r)) {
            return p;
        }
        let n = side.n;
        let (mut lo, mut up) = (vec![0.0; n], vec![0.0; n]);
        let support = self.support(belief);
        for &(s, p) in support.iter() {
            let known = side.known(r, s);
            for a in 0..n {
                lo[a] += p * known[a];
                up[a] += p * known[n + a];
            }
        }
        if r == 1 {
            up.copy_from_slice(&lo);
        }
        counts.lookups[1] += (support.len() * n * if r == 1 { 1 } else { 2 }) as u64;
        counts.nodes[1] += 1;
        let id = self.points.len() as u32;
        let wide = lo.iter().zip(&up).map(|(l, u)| u - l).collect();
        if let Some(shared) = self.shared.as_mut().filter(|_| r == side.horizon()) {
            // A model: from now on it can ask the solved ones.
            shared.begin(id, &up);
        }
        let below = vec![None; n].into_boxed_slice();
        self.points.push(Point { belief, r, lo: lo.into(), up: up.into(), wide, below, above: Vec::new(), best: 0, summary: (0.0, 0.0, 0.0) });
        self.points[id as usize].sum_up();
        self.at.insert((belief, r), id);
        if self.reuse && r > 1 {
            for a in 0..n {
                if self.beliefs[belief as usize].opened[a].is_some() {
                    self.link(side, counts, id, a);
                }
            }
        }
        id
    }

    /// Joins an action whose update is known to the points below it.
    fn link(&mut self, side: &mut Side, counts: &mut Counts, point: u32, a: usize) {
        let (belief, r) = (self.points[point as usize].belief, self.points[point as usize].r);
        let opening = self.beliefs[belief as usize].opened[a].clone().expect("a known update");
        let below: Vec<(u32, f64)> = opening.following.iter().map(|&(b, w)| (self.point(side, counts, b, r - 1), w)).collect();
        for &(q, _) in &below {
            self.points[q as usize].above.push((point, a as u8));
        }
        self.points[point as usize].below[a] = Some(below.into());
        self.renew(side.gamma, counts, point, a);
    }

    /// With `reuse`: action `a` is opened wherever this belief occurs, for every number of steps to go.
    fn spread(&mut self, side: &mut Side, counts: &mut Counts, belief: u32, a: usize) {
        if !self.reuse {
            return;
        }
        for r in 2..=side.horizon() {
            if let Some(&point) = self.at.get(&(belief, r))
                && self.points[point as usize].below[a].is_none()
            {
                self.link(side, counts, point, a);
                self.carry(side.gamma, counts, point);
            }
        }
    }

    pub fn verdict(&self, counts: &mut Counts, point: u32, rounding: f64) -> Verdict {
        let (p, read) = (&self.points[point as usize], Cell::new(0));
        let margin = |x: usize, b: usize| {
            read.set(read.get() + 2);
            p.lo[x] - p.up[b]
        };
        let v = super::verdict(p.lo.len(), margin, p.summary.0, p.summary.1, rounding);
        counts.reads[1] += read.get();
        v
    }

    /// The lower and the upper value of every action.
    #[cfg(test)]
    pub fn interval(&self, point: u32) -> (&[f64], &[f64]) {
        (&self.points[point as usize].lo, &self.points[point as usize].up)
    }

    /// How much is held: beliefs, their atoms, updates, points, points opened.
    pub fn sizes(&self) -> [usize; 5] {
        let atoms = self.beliefs.iter().map(|b| b.support.len()).sum();
        let updates = self.beliefs.iter().flat_map(|b| b.opened.iter()).filter(|o| o.is_some()).count();
        let opened = self.points.iter().flat_map(|p| p.below.iter()).filter(|b| b.is_some()).count();
        [self.beliefs.len(), atoms, updates, self.points.len(), opened]
    }

    /// The roots of models whose intervals changed since this was asked last.
    pub fn news(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.changed)
    }

    /// The interval of action `a` from the points below it, and its widest open action.
    fn renew(&mut self, gamma: f64, counts: &mut Counts, point: u32, a: usize) {
        let p = &self.points[point as usize];
        let below = p.below[a].clone().expect("an opened action");
        let reward = self.beliefs[p.belief as usize].opened[a].as_ref().unwrap().reward;
        let (mut lo, mut up, mut wide) = (reward, reward, 0.0);
        for &(q, w) in below.iter() {
            let q = self.points[q as usize].summary;
            lo += gamma * w * q.0;
            up += gamma * w * q.1;
            wide = if gamma * w * q.2 > wide { gamma * w * q.2 } else { wide };
        }
        let p = &mut self.points[point as usize];
        counts.reads[1] += (3 * below.len() + 2 * p.lo.len()) as u64;
        p.wide[a] = wide;
        p.learn(a, lo, up);
    }

    /// Carries a change of the interval of `point` to everything above it.
    fn carry(&mut self, gamma: f64, counts: &mut Counts, point: u32) {
        let mut level = vec![point];
        while !level.is_empty() {
            let mut next: Vec<(u32, u8)> = Vec::new();
            for &q in &level {
                let above = &self.points[q as usize].above;
                if above.is_empty() {
                    self.changed.push(q);
                }
                next.extend(above);
            }
            counts.reads[1] += next.len() as u64;
            next.sort_unstable();
            next.dedup();
            level.clear();
            for (p, a) in next {
                let before = self.points[p as usize].summary;
                self.renew(gamma, counts, p, a as usize);
                // A root is read action by action, any other point by its summary.
                let point = &self.points[p as usize];
                if (point.above.is_empty() || point.summary != before) && level.last() != Some(&p) {
                    level.push(p);
                }
            }
        }
    }

    /// One round of the model whose root is `point` and whose best actions are among `possible`: the verdict after it, and the actions opened
    /// for it.
    #[allow(clippy::too_many_arguments)]
    pub fn round(&mut self, side: &mut Side, counts: &mut Counts, config: &Config, narrow: f64, rounding: f64, point: u32, possible: u32, threat: Option<usize>) -> Result<(Verdict, u64), Error> {
        // Parts up to the width `narrow` are left alone while there is a wider one; if there is none, everything counts.
        for narrow in [narrow, 0.0] {
            let opened = self.widest(side, counts, config, narrow, rounding, point, possible, threat);
            if opened > 0 {
                return Ok((self.verdict(counts, point, rounding), opened));
            }
        }
        Err(undecided())
    }

    /// Opens the widest action below the root's action that is next in the order, below several of them with `Order::Both`. How many.
    #[allow(clippy::too_many_arguments)]
    fn widest(&mut self, side: &mut Side, counts: &mut Counts, config: &Config, narrow: f64, rounding: f64, point: u32, possible: u32, threat: Option<usize>) -> u64 {
        let p = &self.points[point as usize];
        // Every action that may be best and is not closed, the largest upper value first.
        counts.reads[1] += 2 * side.n as u64;
        let mut picks: Vec<usize> = bits(possible).filter(|&a| p.up[a] - p.lo[a] > narrow).collect();
        picks.sort_by(|&a, &b| p.up[b].partial_cmp(&p.up[a]).unwrap());
        let order = config.order(1, false);
        // How many of the picks get a step each.
        let mut steps = 1;
        if order != Order::Upper {
            // The leader and its strongest rival first, the wider of the two before the other.
            let leader = bits(possible).reduce(|x, a| if p.lo[a] > p.lo[x] { a } else { x }).unwrap();
            let rival = bits(possible).filter(|&a| a != leader).reduce(|x, a| if p.up[a] > p.up[x] { a } else { x }).unwrap();
            let rival = threat.filter(|&k| order == Order::Threat && k != leader && possible >> k & 1 == 1).unwrap_or(rival);
            let width = |a: usize| if a == leader || a == rival { p.up[a] - p.lo[a] } else { f64::NEG_INFINITY };
            picks.sort_by(|&a, &b| width(b).partial_cmp(&width(a)).unwrap());
            if order == Order::Both {
                steps = picks.iter().filter(|&&a| a == leader || a == rival).count().max(1);
            }
        }
        let mut opened = 0;
        for (k, a) in picks.into_iter().enumerate() {
            if opened > 0 && k >= steps {
                break;
            }
            if self.step(side, counts, config, narrow, point, a) {
                opened += 1;
                if steps > 1 {
                    let v = self.verdict(counts, point, rounding);
                    if v.possible == v.certain {
                        break;
                    }
                }
            }
        }
        opened
    }

    /// Opens one action in the plan that begins with action `a`: the widest single one, or with `branch` the one that is met by following
    /// the widest history. False if nothing in the plan is wide enough.
    fn step(&mut self, side: &mut Side, counts: &mut Counts, config: &Config, narrow: f64, point: u32, a: usize) -> bool {
        let (mut point, mut a, mut weight) = (point, a, 1.0);
        while let Some(below) = &self.points[point as usize].below[a] {
            let width = |q: u32| {
                let (lo, up, wide) = self.points[q as usize].summary;
                if config.branch { up - lo } else { wide }
            };
            counts.reads[1] += 2 * below.len() as u64;
            let k = argmax(below.iter().map(|&(q, w)| w * width(q))).expect("a following belief");
            let (q, w) = below[k];
            weight *= side.gamma * w;
            if weight * width(q) <= narrow {
                return false;
            }
            (point, a) = (q, self.points[q as usize].best);
        }
        let (belief, r) = (self.points[point as usize].belief, self.points[point as usize].r);
        if r == 1 || weight * (self.points[point as usize].up[a] - self.points[point as usize].lo[a]) <= narrow {
            return false;
        }
        self.open(side, config.share, belief, a, &mut counts.rows[1]);
        counts.opened[1] += 1;
        // Opening it here may have made this point itself anew below; it is not joined yet, since a belief never follows itself with r steps.
        self.link(side, counts, point, a);
        self.carry(side.gamma, counts, point);
        self.spread(side, counts, belief, a);
        true
    }
}

/// Masses (state, weight), sorted by state: their total, and the merged masses scaled to total 1.
pub fn normalized(mass: impl Iterator<Item = (u32, f64)>) -> (f64, Vec<(u32, f64)>) {
    let mut out: Vec<(u32, f64)> = Vec::new();
    for (s, w) in mass {
        match out.last_mut() {
            Some(last) if last.0 == s => last.1 += w,
            _ => out.push((s, w)),
        }
    }
    let total: f64 = out.iter().map(|x| x.1).sum();
    out.iter_mut().for_each(|x| x.1 /= total);
    (total, out)
}
