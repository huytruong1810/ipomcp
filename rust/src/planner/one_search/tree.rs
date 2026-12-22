//! The search over one agent's histories, for agents at level 2 and above.
//!
//! A history holds an unnormalized measure over (open item, physical state). The mass of an item whose set of best actions is final goes on
//! through every own action that is opened. The mass of any other item waits where it is and enters the bounds of every own action with the
//! extremes over the actions that are still possible for the item. The lower end belongs to one policy of the agent, the same for the mass
//! that went on and for the mass that waits, since the agent does not see whether an item is settled.

use std::collections::BinaryHeap;

use indexmap::IndexMap;
use rustc_hash::FxHashMap;

use super::{bits, verdict, Atom, Kind, Minds, Order, Verdict};
use crate::belief::Error;
use crate::num::{argmax, argmin};

/// The mass of one item at one history.
pub struct Entry {
    pub item: u32,
    /// (state, weight), sorted by state.
    pub mass: Vec<(u32, f64)>,
    /// The own actions through which this mass has gone on.
    pub passed: u32,
    /// Bounds on what this mass returns, by (own action, the other's action): `[a * others + b]`. The lower ones belong to the present
    /// policy and are kept only for the actions that are possible for the item.
    pub up: Box<[f64]>,
    pub lo: Box<[f64]>,
}

/// The return of the lower policy from one state after one joint action, against the worst that the other does later: the part behind each
/// own observation, as (history, its policy when the part was computed, part).
type Parts = Vec<(u32, u32, f64)>;

/// One own action at one history.
#[derive(Default)]
pub struct Act {
    pub opened: bool,
    /// The expected reward of the mass that went on.
    pub reward: f64,
    /// (own observation, history).
    pub kids: Vec<(u32, u32)>,
    /// By (state, the other's action now).
    returns: FxHashMap<(u32, usize), Parts>,
    /// Lower and upper value of the mass that went on.
    pub went: (f64, f64),
}

pub struct Node {
    /// Steps to go.
    pub r: usize,
    pub parent: u32,
    pub by: usize,
    pub entries: Vec<Entry>,
    at: FxHashMap<u32, u32>,
    pub acts: Vec<Act>,
    pub lo: Vec<f64>,
    pub up: Vec<f64>,
    /// The first action of the lower policy, and the action with the largest upper value.
    pub act_lo: usize,
    pub act_up: usize,
    /// Counts the changes of the lower policy from here on.
    policy: u32,
    /// Own actions whose interval must be computed again; whose entries need the policy's return again; whose policy changed below.
    dirty: u32,
    renew: u32,
    moved: u32,
    /// By state: the return of the lower policy against the worst that the other does, and the policy when it was computed.
    worst: FxHashMap<u32, (u32, f64)>,
}

pub struct Tree {
    pub agent: usize,
    pub level: usize,
    pub nodes: Vec<Node>,
    /// The items that are not settled yet: the version of each that the bounds use, and the histories where it waits.
    places: IndexMap<u32, (u32, Vec<u32>)>,
    heap: BinaryHeap<u32>,
    epoch: u64,
    /// `[x * n + b]`: the largest proven lower bound so far on value(x) - value(b) at the root.
    pub margin: Vec<f64>,
    /// The margins as computed last, for the checks.
    pub latest: Vec<f64>,
    pub verdict: Verdict,
}

/// What one step of a search works on.
#[derive(Debug, Clone, PartialEq)]
pub enum Work {
    /// The settled mass that waits at a history goes on through an own action.
    Own(u32, usize),
    /// A step inside each of these items.
    Items(Vec<u32>),
}

/// What is open in a plan, with its width.
#[derive(Default)]
struct Open {
    own: Vec<(f64, u32, usize)>,
    items: IndexMap<u32, f64>,
}

/// (smallest, largest) entry of `row` over the actions in `possible`.
fn extremes(row: &[f64], possible: u32) -> (f64, f64) {
    bits(possible).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, up), b| (if row[b] < lo { row[b] } else { lo }, if row[b] > up { row[b] } else { up }))
}

fn mean(row: &[f64], possible: u32) -> f64 {
    bits(possible).map(|b| row[b]).sum::<f64>() / possible.count_ones() as f64
}

/// The sum of two masses, each sorted by state.
fn merged(x: Vec<(u32, f64)>, y: Vec<(u32, f64)>) -> Vec<(u32, f64)> {
    let mut all = x;
    all.extend(y);
    all.sort_by_key(|v| v.0);
    let mut out: Vec<(u32, f64)> = Vec::with_capacity(all.len());
    for (s, w) in all {
        match out.last_mut() {
            Some(last) if last.0 == s => last.1 += w,
            _ => out.push((s, w)),
        }
    }
    out
}

impl Minds {
    /// The search from a measure over (item, state) with `self.horizon` steps to go.
    pub fn plant(&mut self, agent: usize, level: usize, mass: Vec<(u32, Vec<(u32, f64)>)>) -> Tree {
        let n = self.side[agent].n;
        let mut t = Tree {
            agent,
            level,
            nodes: Vec::new(),
            places: IndexMap::new(),
            heap: BinaryHeap::new(),
            epoch: self.epoch,
            margin: vec![f64::NEG_INFINITY; n * n],
            latest: vec![f64::NEG_INFINITY; n * n],
            verdict: Verdict { possible: (1 << n) - 1, certain: 0 },
        };
        self.new_node(&mut t, self.horizon, u32::MAX, 0);
        self.counts.nodes[level] += 1;
        for (item, mass) in mass {
            self.arrive(&mut t, 0, item, mass);
        }
        self.settle(&mut t);
        t
    }

    fn new_node(&mut self, t: &mut Tree, r: usize, parent: u32, by: usize) -> u32 {
        let n = self.side[t.agent].n;
        t.nodes.push(Node {
            r,
            parent,
            by,
            entries: Vec::new(),
            at: FxHashMap::default(),
            acts: (0..n).map(|_| Act::default()).collect(),
            lo: vec![0.0; n],
            up: vec![0.0; n],
            act_lo: 0,
            act_up: 0,
            policy: 0,
            dirty: 0,
            renew: 0,
            moved: 0,
            worst: FxHashMap::default(),
        });
        t.nodes.len() as u32 - 1
    }

    fn mark(t: &mut Tree, n: u32, actions: u32) {
        let node = &mut t.nodes[n as usize];
        if node.dirty == 0 {
            t.heap.push(n);
        }
        node.dirty |= actions;
    }

    /// New mass of one item at a history.
    fn arrive(&mut self, t: &mut Tree, n: u32, item: u32, mass: Vec<(u32, f64)>) {
        let (done, version, level) = (self.items[item as usize].done, self.items[item as usize].version, self.items[item as usize].level);
        let side = &mut self.side[t.agent];
        let (own, others) = (side.n, side.others);
        let node = &mut t.nodes[n as usize];
        let (mut up, mut lo) = (vec![0.0; own * others], vec![0.0; own * others]);
        for &(s, w) in &mass {
            if level == 0 {
                // Its later actions are drawn from the same law, so the tables of that law hold.
                let known = side.known(node.r, s);
                for k in 0..own * others {
                    up[k] += w * known[own + k / others];
                    lo[k] += w * known[k / others];
                }
                continue;
            }
            let pair = side.pair(node.r, s);
            for k in 0..own * others {
                up[k] += w * pair.up[k];
                lo[k] += w * pair.lo[k];
            }
        }
        self.counts.glances[t.level] += (mass.len() * own * others * if node.r == 1 { 1 } else { 2 }) as u64;
        match node.at.get(&item).copied().filter(|&e| node.entries[e as usize].passed == 0) {
            Some(e) => {
                let entry = &mut node.entries[e as usize];
                entry.mass = merged(std::mem::take(&mut entry.mass), mass);
                entry.up.iter_mut().zip(&up).for_each(|(v, d)| *v += d);
                entry.lo.iter_mut().zip(&lo).for_each(|(v, d)| *v += d);
            }
            None => {
                node.at.insert(item, node.entries.len() as u32);
                node.entries.push(Entry { item, mass, passed: 0, up: up.into(), lo: lo.into() });
                if !done {
                    t.places.entry(item).or_insert_with(|| (version, Vec::new())).1.push(n);
                }
            }
        }
        // Under an opened action the lower end belongs to the policy below it, not to the table.
        let opened = (0..own).filter(|&a| t.nodes[n as usize].acts[a].opened).fold(0, |m, a| m | 1 << a);
        t.nodes[n as usize].renew |= opened;
        Self::mark(t, n, (1 << own) - 1);
    }

    /// The settled mass that waits at history `n` goes on through own action `a`.
    pub fn push(&mut self, t: &mut Tree, n: u32, a: usize) -> Result<(), Error> {
        let r = t.nodes[n as usize].r;
        assert!(r > 1, "The last step has nothing below it");
        // (own observation, item, state, weight)
        let mut flat: Vec<(u32, u32, u32, f64)> = Vec::new();
        let mut reward = 0.0;
        for e in 0..t.nodes[n as usize].entries.len() {
            let entry = &t.nodes[n as usize].entries[e];
            let item = &self.items[entry.item as usize];
            if entry.passed >> a & 1 == 1 || !item.done {
                continue;
            }
            let (item, possible, level) = (entry.item, item.possible, item.level);
            let q = 1.0 / possible.count_ones() as f64;
            for k in 0..entry.mass.len() {
                let (s, w) = t.nodes[n as usize].entries[e].mass[k];
                for b in bits(possible) {
                    let event = self.side[t.agent].event(s, a, b);
                    self.counts.rows[t.level] += if level == 0 { event.own } else { event.both };
                    reward += w * q * event.reward;
                    for x in event.next.iter() {
                        let x_w = w * q * x.p;
                        if level == 0 {
                            flat.extend(x.own.iter().map(|&(o, p)| (o, item, x.to, x_w * p)));
                            continue;
                        }
                        for &(o_other, p_other) in x.other.iter() {
                            let next = self.advance(item, b, o_other)?;
                            flat.extend(x.own.iter().map(|&(o, p)| (o, next, x.to, x_w * p * p_other)));
                        }
                    }
                }
            }
            t.nodes[n as usize].entries[e].passed |= 1 << a;
        }
        flat.sort_by_key(|x| (x.0, x.1, x.2));
        for group in flat.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
            let mut mass: Vec<(u32, f64)> = Vec::with_capacity(group.len());
            for &(_, _, s, w) in group {
                match mass.last_mut() {
                    Some(last) if last.0 == s => last.1 += w,
                    _ => mass.push((s, w)),
                }
            }
            let (o, item) = (group[0].0, group[0].1);
            let kid = match t.nodes[n as usize].acts[a].kids.iter().find(|k| k.0 == o) {
                Some(k) => k.1,
                None => {
                    let kid = self.new_node(t, r - 1, n, a);
                    t.nodes[n as usize].acts[a].kids.push((o, kid));
                    kid
                }
            };
            self.counts.nodes[t.level] += t.nodes[kid as usize].entries.is_empty() as u64;
            self.arrive(t, kid, item, mass);
        }
        let node = &mut t.nodes[n as usize];
        node.acts[a].reward += reward;
        if !std::mem::replace(&mut node.acts[a].opened, true) {
            self.counts.opened[t.level] += 1;
            // The policy below is another one than "repeat a" from now on.
            node.renew |= 1 << a;
            node.moved |= 1 << a;
        }
        Self::mark(t, n, 1 << a);
        Ok(())
    }

    /// From state `s` at history `n`, the other playing `b` now: the return of the lower policy that begins with `a`, against the worst
    /// that the other does later. Of a return computed before, only the parts behind histories whose policy changed are computed again.
    fn returns(&mut self, t: &mut Tree, n: u32, a: usize, s: u32, b: usize) -> f64 {
        let (r, others) = (t.nodes[n as usize].r, self.side[t.agent].others);
        if !t.nodes[n as usize].acts[a].opened {
            return self.side[t.agent].pair(r, s).lo[a * others + b];
        }
        let event = self.side[t.agent].event(s, a, b);
        let mut parts = match t.nodes[n as usize].acts[a].returns.remove(&(s, b)) {
            Some(parts) => parts,
            None => {
                let mut parts: Parts = Vec::new();
                for x in event.next.iter() {
                    for &(o, _) in x.own.iter() {
                        let kid = match t.nodes[n as usize].acts[a].kids.iter().find(|k| k.0 == o) {
                            Some(k) => k.1,
                            None => self.blind(t, n, a, o, x.to),
                        };
                        if !parts.iter().any(|p| p.0 == kid) {
                            parts.push((kid, u32::MAX, 0.0));
                        }
                    }
                }
                parts
            }
        };
        for part in parts.iter_mut() {
            let policy = t.nodes[part.0 as usize].policy;
            if part.1 == policy {
                continue;
            }
            let o = t.nodes[n as usize].acts[a].kids.iter().find(|k| k.1 == part.0).expect("a history of this action").0;
            let mut value = 0.0;
            for x in event.next.iter() {
                for &(_, p) in x.own.iter().filter(|y| y.0 == o) {
                    value += x.p * p * self.worst(t, part.0, x.to);
                    self.counts.vectors[t.level] += 1;
                }
            }
            (part.1, part.2) = (policy, value);
        }
        let value = event.reward + self.gamma * parts.iter().map(|p| p.2).sum::<f64>();
        t.nodes[n as usize].acts[a].returns.insert((s, b), parts);
        value
    }

    fn worst(&mut self, t: &mut Tree, n: u32, s: u32) -> f64 {
        let (policy, a) = (t.nodes[n as usize].policy, t.nodes[n as usize].act_lo);
        if let Some(&(at, x)) = t.nodes[n as usize].worst.get(&s)
            && at == policy
        {
            return x;
        }
        let mut least = f64::INFINITY;
        for b in 0..self.side[t.agent].others {
            let x = self.returns(t, n, a, s, b);
            least = if x < least { x } else { least };
        }
        t.nodes[n as usize].worst.insert(s, (policy, least));
        least
    }

    /// An observation that only waiting mass can cause: what the agent does after it is fixed once for the history. Here it is the action
    /// whose repetition is best for the first state that asks.
    fn blind(&mut self, t: &mut Tree, n: u32, a: usize, o: u32, s: u32) -> u32 {
        let r = t.nodes[n as usize].r - 1;
        let kid = self.new_node(t, r, n, a);
        let side = &mut self.side[t.agent];
        let (others, pair) = (side.others, side.pair(r, s));
        let all = (1 << others) - 1;
        t.nodes[kid as usize].act_lo = argmax((0..side.n).map(|x| extremes(&pair.lo[x * others..(x + 1) * others], all).0)).unwrap();
        t.nodes[n as usize].acts[a].kids.push((o, kid));
        kid
    }

    /// Brings every interval, the root's margins and the verdict up to date.
    pub fn settle(&mut self, t: &mut Tree) {
        if t.epoch != self.epoch {
            t.epoch = self.epoch;
            let all = (1 << self.side[t.agent].n) - 1;
            let mut k = 0;
            while k < t.places.len() {
                let (&x, &(version, _)) = t.places.get_index(k).unwrap();
                let item = &self.items[x as usize];
                if item.version == version {
                    k += 1;
                    continue;
                }
                let places = if item.done {
                    t.places.swap_remove_index(k).unwrap().1.1
                } else {
                    let place = t.places.get_index_mut(k).unwrap().1;
                    place.0 = item.version;
                    k += 1;
                    place.1.clone()
                };
                for n in places {
                    Self::mark(t, n, all);
                }
            }
        }
        let mut changed = 0;
        while let Some(n) = t.heap.pop() {
            let node = &mut t.nodes[n as usize];
            let (dirty, renew, moved) = (std::mem::take(&mut node.dirty), std::mem::take(&mut node.renew), std::mem::take(&mut node.moved));
            for a in bits(renew) {
                self.renew(t, n, a);
            }
            for a in bits(dirty) {
                self.evaluate(t, n, a);
            }
            let node = &mut t.nodes[n as usize];
            let before = node.act_lo;
            node.act_up = argmax(node.up.iter().copied()).unwrap();
            let best = argmax(node.lo.iter().copied()).unwrap();
            if node.lo[best] > node.lo[before] {
                node.act_lo = best;
            }
            let other_policy = node.act_lo != before || moved >> node.act_lo & 1 == 1;
            node.policy += other_policy as u32;
            if n == 0 {
                changed = dirty;
                continue;
            }
            let (parent, by) = (node.parent, node.by);
            if other_policy {
                let up = &mut t.nodes[parent as usize];
                up.renew |= 1 << by;
                up.moved |= 1 << by;
            }
            Self::mark(t, parent, 1 << by);
        }
        if changed != 0 {
            self.margins(t, changed);
        }
    }

    /// What waits under the opened action `a` is charged with the policy that is used now.
    fn renew(&mut self, t: &mut Tree, n: u32, a: usize) {
        let others = self.side[t.agent].others;
        for e in 0..t.nodes[n as usize].entries.len() {
            let entry = &mut t.nodes[n as usize].entries[e];
            if entry.passed >> a & 1 == 1 {
                continue;
            }
            let possible = self.items[entry.item as usize].possible;
            let mass = std::mem::take(&mut entry.mass);
            for b in bits(possible) {
                let mut sum = 0.0;
                for &(s, w) in &mass {
                    sum += w * self.returns(t, n, a, s, b);
                }
                t.nodes[n as usize].entries[e].lo[a * others + b] = sum;
            }
            self.counts.glances[t.level] += mass.len() as u64 * possible.count_ones() as u64;
            t.nodes[n as usize].entries[e].mass = mass;
        }
    }

    fn evaluate(&mut self, t: &mut Tree, n: u32, a: usize) {
        let (gamma, others) = (self.gamma, self.side[t.agent].others);
        let act = &t.nodes[n as usize].acts[a];
        let mut went = (act.reward, act.reward);
        for &(_, kid) in &act.kids {
            let kid = &t.nodes[kid as usize];
            went.0 += gamma * kid.lo[kid.act_lo];
            went.1 += gamma * kid.up[kid.act_up];
        }
        let node = &mut t.nodes[n as usize];
        node.acts[a].went = went;
        let (mut lo, mut up) = went;
        for entry in &node.entries {
            if entry.passed >> a & 1 == 1 {
                continue;
            }
            let item = &self.items[entry.item as usize];
            let (l, u) = (&entry.lo[a * others..(a + 1) * others], &entry.up[a * others..(a + 1) * others]);
            if item.done {
                lo += mean(l, item.possible);
                up += mean(u, item.possible);
            } else {
                lo += extremes(l, item.possible).0;
                up += extremes(u, item.possible).1;
            }
        }
        node.lo[a] = lo;
        node.up[a] = up;
    }

    /// The proven lower bounds on the differences of two actions at the root. An item that is not settled plays by one law, the same
    /// whatever the agent does, so it is charged with the worst of its possible actions for the difference, not for each value alone.
    fn margins(&mut self, t: &mut Tree, changed: u32) {
        let (n, others) = (self.side[t.agent].n, self.side[t.agent].others);
        let node = &t.nodes[0];
        for x in 0..n {
            for b in 0..n {
                if x == b || (changed >> x | changed >> b) & 1 == 0 {
                    continue;
                }
                let mut margin = node.acts[x].went.0 - node.acts[b].went.1;
                for entry in &node.entries {
                    let item = &self.items[entry.item as usize];
                    let (l, u) = (&entry.lo[x * others..(x + 1) * others], &entry.up[b * others..(b + 1) * others]);
                    if item.done {
                        margin += if entry.passed >> x & 1 == 1 { 0.0 } else { mean(l, item.possible) };
                        margin -= if entry.passed >> b & 1 == 1 { 0.0 } else { mean(u, item.possible) };
                    } else {
                        margin += bits(item.possible).map(|k| l[k] - u[k]).fold(f64::INFINITY, |m, v| if v < m { v } else { m });
                    }
                }
                t.latest[x * n + b] = margin;
                if margin > t.margin[x * n + b] {
                    t.margin[x * n + b] = margin;
                }
            }
        }
        let margin = &t.margin;
        let v = verdict(n, |x, b| margin[x * n + b], node.lo[node.act_lo], node.up[node.act_up], self.rounding[t.agent]);
        // A proof does not expire.
        t.verdict = Verdict { possible: t.verdict.possible & v.possible, certain: t.verdict.certain | v.certain };
        if t.verdict.possible.count_ones() == 1 {
            t.verdict.certain = t.verdict.possible;
        }
    }

    /// The parts of the present plan below own action `a` that are still open: settled mass that waits, and items that are not settled.
    fn walk(&self, t: &Tree, n: u32, a: usize, weight: f64, open: &mut Open) {
        let others = self.side[t.agent].others;
        let node = &t.nodes[n as usize];
        let mut waiting = 0.0;
        for entry in &node.entries {
            if entry.passed >> a & 1 == 1 {
                continue;
            }
            let item = &self.items[entry.item as usize];
            let (l, u) = (&entry.lo[a * others..(a + 1) * others], &entry.up[a * others..(a + 1) * others]);
            if item.done {
                waiting += mean(u, item.possible) - mean(l, item.possible);
            } else if n > 0 {
                *open.items.entry(entry.item).or_insert(0.0) += weight * (extremes(u, item.possible).1 - extremes(l, item.possible).0);
            }
        }
        if waiting > 0.0 && node.r > 1 {
            open.own.push((weight * waiting, n, a));
        }
        for &(_, kid) in &node.acts[a].kids {
            let below = &t.nodes[kid as usize];
            if !below.entries.is_empty() {
                self.walk(t, kid, below.act_up, weight * self.gamma, open);
            }
        }
    }

    /// The open parts of the difference of leader `x` and rival `b`; with `b` = None those of the value of `x` alone.
    fn open_parts(&self, t: &Tree, x: usize, b: Option<usize>) -> Open {
        let others = self.side[t.agent].others;
        let mut open = Open::default();
        for entry in &t.nodes[0].entries {
            let item = &self.items[entry.item as usize];
            if item.done {
                continue;
            }
            let width = match b {
                None => {
                    let row = x * others..(x + 1) * others;
                    extremes(&entry.up[row.clone()], item.possible).1 - extremes(&entry.lo[row], item.possible).0
                }
                Some(b) => {
                    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
                    for k in bits(item.possible) {
                        let (l, h) = (entry.lo[x * others + k] - entry.up[b * others + k], entry.up[x * others + k] - entry.lo[b * others + k]);
                        low = if l < low { l } else { low };
                        high = if h > high { h } else { high };
                    }
                    high - low
                }
            };
            *open.items.entry(entry.item).or_insert(0.0) += width;
        }
        self.walk(t, 0, x, 1.0, &mut open);
        if let Some(b) = b {
            self.walk(t, 0, b, 1.0, &mut open);
        }
        open
    }

    /// The leader and the rival that is not settled against it yet: the action whose smallest margin is the largest, and where it is
    /// reached. Once an action is proven, a proven one leads and the others are its rivals.
    fn leader(t: &Tree, n: usize) -> (usize, usize) {
        let candidates = if t.verdict.certain != 0 { t.verdict.certain } else { t.verdict.possible };
        let smallest = |x: usize| {
            let rest: Vec<usize> = bits(t.verdict.possible & !t.verdict.certain).filter(|&b| b != x).collect();
            argmin(rest.iter().map(|&b| t.margin[x * n + b])).map(|k| (x, rest[k], t.margin[x * n + rest[k]]))
        };
        let found: Vec<(usize, usize, f64)> = bits(candidates).filter_map(smallest).collect();
        let k = argmax(found.iter().map(|f| f.2)).expect("two actions that are not settled");
        (found[k].0, found[k].1)
    }

    /// Whether the search has what it is asked for: one proven action, or the whole set of best actions.
    pub fn finished(t: &Tree, one: bool) -> bool {
        t.verdict.certain == t.verdict.possible || (one && t.verdict.certain != 0)
    }

    /// The widest open part of the first of these plans that has one: a plan is the difference of two actions or one action's value.
    fn choose(&self, t: &Tree, plans: &[(usize, Option<usize>)]) -> Option<Work> {
        let narrow = self.narrow[t.agent];
        for &(x, b) in plans {
            if self.config.branch {
                let node = &t.nodes[0];
                let width = |a: usize| node.up[a] - node.lo[a];
                let a = b.filter(|&b| width(b) > width(x)).unwrap_or(x);
                match self.follow(t, 0, a, 1.0) {
                    Some(work) => return Some(work),
                    None => continue,
                }
            }
            let open = self.open_parts(t, x, b);
            let own = argmax(open.own.iter().map(|o| o.0)).map(|k| open.own[k]).filter(|o| o.0 > narrow);
            let item = argmax(open.items.values().copied()).map(|k| (open.items[k], *open.items.get_index(k).unwrap().0)).filter(|m| m.0 > narrow);
            match (own, item) {
                (None, None) => continue,
                (Some(own), None) => return Some(Work::Own(own.1, own.2)),
                (Some(own), Some(item)) if self.config.own_first || own.0 >= item.0 => return Some(Work::Own(own.1, own.2)),
                (_, Some(item)) if self.config.half => {
                    return Some(Work::Items(open.items.iter().filter(|m| *m.1 >= 0.5 * item.0).map(|m| *m.0).collect()));
                }
                (_, Some(item)) => return Some(Work::Items(vec![item.1])),
            }
        }
        None
    }

    /// With `branch`: at every history the widest of the mass that waits, the items and the histories below, until it is no history.
    fn follow(&self, t: &Tree, n: u32, a: usize, weight: f64) -> Option<Work> {
        let others = self.side[t.agent].others;
        let node = &t.nodes[n as usize];
        let (mut waiting, mut best, mut work, mut down) = (0.0, self.narrow[t.agent], None, None);
        for entry in node.entries.iter().filter(|e| e.passed >> a & 1 == 0) {
            let item = &self.items[entry.item as usize];
            let (l, u) = (&entry.lo[a * others..(a + 1) * others], &entry.up[a * others..(a + 1) * others]);
            if item.done {
                waiting += weight * (mean(u, item.possible) - mean(l, item.possible));
                continue;
            }
            let width = weight * (extremes(u, item.possible).1 - extremes(l, item.possible).0);
            if width > best {
                (best, work) = (width, Some(Work::Items(vec![entry.item])));
            }
        }
        if waiting > best && node.r > 1 {
            (best, work) = (waiting, Some(Work::Own(n, a)));
        }
        for &(_, kid) in &node.acts[a].kids {
            let below = &t.nodes[kid as usize];
            let width = weight * self.gamma * (below.up[below.act_up] - below.lo[below.act_lo]);
            if width > best {
                (best, down) = (width, Some(kid));
            }
        }
        match down {
            Some(kid) => self.follow(t, kid, t.nodes[kid as usize].act_up, weight * self.gamma).or(work),
            None => work,
        }
    }

    fn work(&mut self, t: &mut Tree, work: Work) -> Result<(), Error> {
        match work {
            Work::Own(n, a) => self.push(t, n, a)?,
            Work::Items(items) => {
                for x in items {
                    // One of them may have settled another.
                    if !self.items[x as usize].done {
                        self.narrow(x)?;
                    }
                }
            }
        }
        self.settle(t);
        Ok(())
    }

    /// One round. True if the search is finished.
    pub fn step(&mut self, t: &mut Tree, one: bool, top: bool) -> Result<bool, Error> {
        self.settle(t);
        if Self::finished(t, one) {
            return Ok(true);
        }
        let order = self.config.order(t.level, top);
        let (x, b) = Self::leader(t, self.side[t.agent].n);
        let mut worked = false;
        if order != Order::Upper {
            let plans: &[(usize, Option<usize>)] = if order == Order::Both { &[(x, None), (b, None)] } else { &[(x, Some(b))] };
            for plan in plans {
                if let Some(work) = self.choose(t, std::slice::from_ref(plan)) {
                    self.counts.rounds[t.level] += !worked as u64;
                    worked = true;
                    self.work(t, work)?;
                    if Self::finished(t, one) {
                        return Ok(true);
                    }
                }
            }
        }
        if worked {
            return Ok(false);
        }
        // The action with the largest upper value among those not closed; behind a pair it is only met when nothing in the pair is open.
        let (node, narrow) = (&t.nodes[0], self.narrow[t.agent]);
        let mut rest: Vec<usize> = bits(t.verdict.possible).filter(|&a| node.up[a] - node.lo[a] > narrow).collect();
        rest.sort_by(|&a, &b| node.up[b].partial_cmp(&node.up[a]).unwrap());
        let plans: Vec<(usize, Option<usize>)> = rest.into_iter().map(|a| (a, None)).collect();
        let Some(work) = self.choose(t, &plans) else {
            // Every interval that matters is closed: what is still possible is best up to rounding.
            t.verdict.certain = t.verdict.possible;
            return Ok(true);
        };
        self.counts.rounds[t.level] += 1;
        self.work(t, work)?;
        Ok(Self::finished(t, one))
    }

    /// The exact belief of a model after its own action `a`, by observation: every item of its belief has to be settled for it.
    pub fn exact_kids(&mut self, x: u32, a: usize) -> Result<Vec<(u32, Vec<Atom>)>, Error> {
        let Kind::Tree(tree) = &mut self.items[x as usize].kind else { panic!("a model with a search over histories") };
        let mut t = tree.take().expect("a model does not occur inside itself");
        let inside: Vec<u32> = t.nodes[0].entries.iter().map(|e| e.item).collect();
        for item in inside {
            self.close(item)?;
        }
        self.settle(&mut t);
        if t.nodes[0].entries.iter().any(|e| e.passed >> a & 1 == 0) {
            self.push(&mut t, 0, a)?;
            self.settle(&mut t);
        }
        let mut out = Vec::new();
        for &(o, kid) in &t.nodes[0].acts[a].kids {
            let atoms: Vec<Atom> = t.nodes[kid as usize].entries.iter().flat_map(|e| e.mass.iter().map(|&(s, w)| (s, e.item, w))).collect();
            if !atoms.is_empty() {
                out.push((o, atoms));
            }
        }
        self.items[x as usize].kind = Kind::Tree(Some(t));
        Ok(out)
    }
}
