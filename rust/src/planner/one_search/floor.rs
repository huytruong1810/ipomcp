//! Level-1 models: an agent whose opponent draws its actions uniformly at random. Their searches share one graph: equal beliefs are one
//! belief, for every model and every number of steps to go, so no belief is updated twice by the same action, and what one model's search
//! learns below a belief holds for every model that reaches it.

use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::{bits, quantized, undecided, Config, Counts, Order, Side, Verdict, SAME};
use crate::belief::Error;
use crate::exact::TIE_TOLERANCE;
use crate::num::{max, min};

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
    /// What is below every action that is opened here.
    below: Box<[Option<Box<Below>>]>,
    /// Actions below which something was opened since their intervals were worked out. Most changes below a belief are made for other models:
    /// an interval is worked out again when it is read, not when it is out of date.
    stale: u32,
    /// How often the intervals here have changed, and (point, its action) above that have read them since the last change.
    version: u32,
    readers: Vec<(u32, u8)>,
    /// The two largest lower and upper values, and the width of the widest single open action in the plan that begins with the largest upper value.
    low: Top,
    high: Top,
    widest: f64,
}

struct Below {
    /// (following point, probability)
    to: Rc<[(u32, f64)]>,
    /// The place of the widest one.
    widest: usize,
    /// The version of each that was read last.
    read: Box<[u32]>,
}

/// The two largest of several values, and the place of the first of the largest ones.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Top {
    first: f64,
    second: f64,
    at: usize,
}

impl Top {
    pub(super) fn of(values: &[f64]) -> Top {
        let mut top = Top { first: f64::NEG_INFINITY, second: f64::NEG_INFINITY, at: 0 };
        for (k, &x) in values.iter().enumerate() {
            if x > top.first {
                (top.second, top.first, top.at) = (top.first, x, k);
            } else if x > top.second {
                top.second = x;
            }
        }
        top
    }

    /// The largest value but that at place `k`.
    fn but(&self, k: usize) -> f64 {
        if k == self.at { self.second } else { self.first }
    }
}

/// `super::verdict` for the margins lo(x) - up(b). Rounding a difference keeps the order of differences, so the largest end of the other actions
/// decides for all of them.
pub(super) fn verdict_by_ends(lo: &[f64], up: &[f64], low: Top, high: Top, rounding: f64) -> Verdict {
    let wide = TIE_TOLERANCE * max(max(1.0, low.first.abs()), high.first.abs());
    let tight = if low.first <= 0.0 && 0.0 <= high.first { TIE_TOLERANCE } else { TIE_TOLERANCE * max(1.0, min(low.first.abs(), high.first.abs())) };
    let possible = (0..lo.len()).filter(|&a| low.but(a) - up[a] <= wide + rounding).fold(0, |m, a| m | 1 << a);
    let certain = bits(possible).filter(|&a| lo[a] - high.but(a) >= rounding - tight).fold(0, |m, a| m | 1 << a);
    Verdict { possible, certain: if possible.is_power_of_two() { possible } else { certain } }
}

impl Point {
    fn sum_up(&mut self) {
        (self.low, self.high) = (Top::of(&self.lo), Top::of(&self.up));
        self.widest = self.wide[self.high.at];
    }

    /// The interval of the value, and the width of the widest single open action.
    fn summary(&self) -> (f64, f64, f64) {
        (self.low.first, self.high.first, self.widest)
    }

    /// Two more bounds on the value of action `a`. Both intervals hold the value: keep what is known, but never let rounding cross the ends.
    /// `sum_up` has to follow.
    fn learn(&mut self, a: usize, lo: f64, up: f64) {
        let mut lo = if lo > self.lo[a] { lo } else { self.lo[a] };
        let mut up = if up < self.up[a] { up } else { self.up[a] };
        if lo > up {
            let middle = 0.5 * (lo + up);
            (lo, up) = (middle, middle);
        }
        (self.lo[a], self.up[a]) = (lo, up);
    }
}

pub struct Floor {
    beliefs: Vec<Belief>,
    index: FxHashMap<Box<[(u32, u64)]>, Vec<u32>>,
    points: Vec<Point>,
    at: FxHashMap<(u32, usize), u32>,
    /// `Config::share`, `Config::reuse` and `Config::branch`.
    share: bool,
    reuse: bool,
    branch: bool,
    /// With `Config::shared`.
    shared: Option<Box<Shared>>,
}

impl Floor {
    pub fn new(config: &Config) -> Floor {
        let (reuse, shared) = (config.share && config.reuse, config.shared.then(Box::default));
        Floor { beliefs: Vec::new(), index: FxHashMap::default(), points: Vec::new(), at: FxHashMap::default(), share: config.share, reuse, branch: config.branch, shared }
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
                lo[a] += p * known.0[a];
                up[a] += p * known.1[a];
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
        let (below, none) = ((0..n).map(|_| None).collect(), Top::of(&[]));
        self.points.push(Point { belief, r, lo: lo.into(), up: up.into(), wide, below, stale: 0, version: 1, readers: Vec::new(), low: none, high: none, widest: 0.0 });
        self.points[id as usize].sum_up();
        // One reading of the bounds: of a model with the verdict on it, which follows at once.
        counts.reads[1] += if r == side.horizon() { 0 } else { 2 * n as u64 };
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
        let to: Rc<[(u32, f64)]> = opening.following.iter().map(|&(b, w)| (self.point(side, counts, b, r - 1), w)).collect();
        self.points[point as usize].below[a] = Some(Box::new(Below { read: vec![0; to.len()].into(), to, widest: 0 }));
        let before = self.points[point as usize].summary();
        self.renew(side.gamma, counts, point, a);
        self.points[point as usize].sum_up();
        counts.reads[1] += 2 * side.n as u64;
        if self.points[point as usize].summary() != before {
            self.changed(counts, point);
        }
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
            }
        }
    }

    /// The verdict of all that is known at `point` now.
    pub fn verdict(&mut self, gamma: f64, counts: &mut Counts, point: u32, rounding: f64) -> Verdict {
        if !self.refresh(gamma, counts, point) {
            counts.reads[1] += 2 * self.points[point as usize].lo.len() as u64;
        }
        self.judge(point, rounding)
    }

    /// The same with the reading of the bounds that `refresh` has just made.
    pub fn judge(&self, point: u32, rounding: f64) -> Verdict {
        let p = &self.points[point as usize];
        verdict_by_ends(&p.lo, &p.up, p.low, p.high, rounding)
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

    /// The lower policy's action at a point and, for every action that is opened there, the points that follow each observation.
    pub fn plan(&self, point: u32) -> (usize, Vec<(usize, Vec<(u32, u32)>)>) {
        let p = &self.points[point as usize];
        let after = |a: usize| {
            let opening = self.beliefs[p.belief as usize].opened[a].as_ref().expect("an opened action");
            opening.by_observation.iter().map(|&(o, belief)| (o, self.at[&(belief, p.r - 1)])).collect()
        };
        (p.low.at, (0..p.below.len()).filter(|&a| p.below[a].is_some()).map(|a| (a, after(a))).collect())
    }

    /// Brings the intervals at `point` up to date with all that was opened below it. True if something was.
    pub fn refresh(&mut self, gamma: f64, counts: &mut Counts, point: u32) -> bool {
        let stale = std::mem::take(&mut self.points[point as usize].stale);
        bits(stale).for_each(|a| self.renew(gamma, counts, point, a));
        if stale != 0 {
            self.points[point as usize].sum_up();
            counts.reads[1] += 2 * self.points[point as usize].lo.len() as u64;
        }
        stale != 0
    }

    /// The interval of action `a` from the points below it, its widest open action and where that lies. `sum_up` has to follow.
    fn renew(&mut self, gamma: f64, counts: &mut Counts, point: u32, a: usize) {
        let to = self.points[point as usize].below[a].as_ref().expect("an opened action").to.clone();
        let reward = self.beliefs[self.points[point as usize].belief as usize].opened[a].as_ref().unwrap().reward;
        let (mut lo, mut up, mut wide, mut widest) = (reward, reward, 0.0, (0, f64::NEG_INFINITY));
        for (k, &(q, w)) in to.iter().enumerate() {
            self.refresh(gamma, counts, q);
            let version = self.points[q as usize].version;
            let read = &mut self.points[point as usize].below[a].as_mut().unwrap().read[k];
            if std::mem::replace(read, version) != version {
                self.points[q as usize].readers.push((point, a as u8));
            }
            let q = self.points[q as usize].summary();
            lo += gamma * w * q.0;
            up += gamma * w * q.1;
            wide = if gamma * w * q.2 > wide { gamma * w * q.2 } else { wide };
            let width = w * if self.branch { q.1 - q.0 } else { q.2 };
            if width > widest.1 {
                widest = (k, width);
            }
        }
        let p = &mut self.points[point as usize];
        counts.reads[1] += 3 * to.len() as u64;
        p.below[a].as_mut().unwrap().widest = widest.0;
        p.wide[a] = wide;
        p.learn(a, lo, up);
    }

    /// The intervals at `point` are others now: whatever has read them is out of date, and so is what has read that.
    fn changed(&mut self, counts: &mut Counts, point: u32) {
        let mut changed = vec![point];
        while let Some(q) = changed.pop() {
            let q = &mut self.points[q as usize];
            q.version += 1;
            let readers = std::mem::take(&mut q.readers);
            counts.reads[1] += readers.len() as u64;
            for (p, a) in readers {
                let stale = &mut self.points[p as usize].stale;
                if std::mem::replace(stale, *stale | 1 << a) == 0 {
                    changed.push(p);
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
                return Ok((self.verdict(side.gamma, counts, point, rounding), opened));
            }
        }
        Err(undecided())
    }

    /// Opens the widest action below the root's action that is next in the order, below several of them with `Order::Both`. How many.
    #[allow(clippy::too_many_arguments)]
    fn widest(&mut self, side: &mut Side, counts: &mut Counts, config: &Config, narrow: f64, rounding: f64, point: u32, possible: u32, threat: Option<usize>) -> u64 {
        self.refresh(side.gamma, counts, point);
        let p = &self.points[point as usize];
        let order = config.order(1, false);
        // The first of the largest upper values is known since the bounds were read last.
        let first = Some(p.high.at).filter(|&a| order == Order::Upper && possible >> a & 1 == 1 && p.up[a] - p.lo[a] > narrow);
        if let Some(a) = first
            && self.step(side, counts, narrow, point, a)
        {
            return 1;
        }
        let p = &self.points[point as usize];
        // Every action that may be best and is not closed, the largest upper value first.
        counts.reads[1] += 2 * side.n as u64;
        let mut picks: Vec<usize> = bits(possible).filter(|&a| p.up[a] - p.lo[a] > narrow && first != Some(a)).collect();
        picks.sort_by(|&a, &b| p.up[b].partial_cmp(&p.up[a]).unwrap());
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
            if self.step(side, counts, narrow, point, a) {
                opened += 1;
                if steps > 1 {
                    let v = self.verdict(side.gamma, counts, point, rounding);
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
    fn step(&mut self, side: &mut Side, counts: &mut Counts, narrow: f64, point: u32, a: usize) -> bool {
        // Then everything below it is up to date as well.
        self.refresh(side.gamma, counts, point);
        let (mut point, mut a, mut weight) = (point, a, 1.0);
        while let Some(below) = &self.points[point as usize].below[a] {
            let (q, w) = below.to[below.widest];
            let (lo, up, wide) = self.points[q as usize].summary();
            counts.reads[1] += 1;
            weight *= side.gamma * w;
            if weight * if self.branch { up - lo } else { wide } <= narrow {
                return false;
            }
            (point, a) = (q, self.points[q as usize].high.at);
        }
        let (belief, r) = (self.points[point as usize].belief, self.points[point as usize].r);
        if r == 1 || weight * (self.points[point as usize].up[a] - self.points[point as usize].lo[a]) <= narrow {
            return false;
        }
        self.open(side, self.share, belief, a, &mut counts.rows[1]);
        counts.opened[1] += 1;
        // Opening it here may have made this point itself anew below; it is not joined yet, since a belief never follows itself with r steps.
        self.link(side, counts, point, a);
        self.spread(side, counts, belief, a);
        true
    }
}

/// Masses (state, weight), sorted by state: their total, and the merged masses scaled to total 1.
fn normalized(mass: impl Iterator<Item = (u32, f64)>) -> (f64, Vec<(u32, f64)>) {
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
