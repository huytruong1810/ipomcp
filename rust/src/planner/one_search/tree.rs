//! The search over one agent's histories, for agents at level 2 and above.
//!
//! A history holds an unnormalized measure over (open item, physical state). The mass of an item whose set of best actions is final goes on
//! through every own action that is opened. The mass of any other item waits where it is and enters the bounds of every own action with the
//! extremes over the actions that are still possible for the item. The lower end belongs to one policy of the agent, the same for the mass
//! that went on and for the mass that waits, since the agent does not see whether an item is settled.
//!
//! A search may also begin before the decision, with the agent's own steps so far (`past`). The mass of an item that was not settled at one
//! of those steps waits there. It enters the root's margins through the steps since, as a part of the difference of two own actions: what the
//! item did then is one of its possible actions, what the other did after that is the worst for this difference and for each state. While
//! such mass waits, all masses carry the probability of what the agent has seen, and the search works on the leader and its rival alone.

use std::collections::BinaryHeap;
use std::rc::Rc;

use indexmap::IndexMap;
use rustc_hash::FxHashMap;

use super::{bits, by_item, quantized, same, undecided, verdict, Atom, Item, Kind, Minds, Order, Verdict};
use crate::belief::Error;
use crate::exact::TIE_TOLERANCE;
use crate::num::{argmax, argmin};

/// The mass of one item at one history.
#[derive(Clone)]
pub struct Entry {
    pub item: u32,
    /// Only at the root: how many own steps ago the mass waits; 0 is now.
    pub since: usize,
    /// (state, weight), sorted by state.
    pub mass: Vec<(u32, f64)>,
    /// The own actions through which this mass has gone on.
    pub passed: u32,
    /// Bounds on what this mass returns, by (own action, the other's action): `[a * others + b]`. The lower ones belong to the present
    /// policy and are kept only for the actions that are possible for the item. For mass of an earlier step two rows by the item's action
    /// then: the probability of what the agent has seen since, and the part in the difference of the two own actions compared last.
    pub up: Box<[f64]>,
    pub lo: Box<[f64]>,
    /// With `Config::joint`, by own action: the mass carried one step on; and the upper bounds without it.
    flows: Vec<Option<Rc<Flow>>>,
    alone: Box<[f64]>,
}

/// The mass of an item one step on, by the item's action now: (the expected reward, by own observation the upper values of the own next
/// actions). None for an action that was not possible any more.
type Flow = Vec<Option<(f64, Vec<(u32, Box<[f64]>)>)>>;

/// `Entry::since` of the mass that has come to the decision.
pub const NOW: usize = 0;

/// The return of the lower policy from one state after one joint action, against the worst that the other does later: the part behind each
/// own observation, as (observation, the policy of the history behind it when the part was computed, part).
type Parts = Vec<(u32, u32, f64)>;

/// What a history is, whatever its scale: the steps to go and (item, state, weight).
type Key = (usize, Box<[(u32, u32, u64)]>);

/// One own action at one history.
#[derive(Default, Clone)]
pub struct Act {
    pub opened: bool,
    /// The expected reward of the mass that went on.
    pub reward: f64,
    /// (own observation, history, the mass here for a mass of 1 there): every history has a scale of its own.
    pub kids: Vec<(u32, u32, f64)>,
    /// By (state, the other's action now).
    returns: FxHashMap<(u32, usize), Parts>,
    /// Lower and upper value of the mass that went on.
    pub went: (f64, f64),
    /// The widest open part at one place in the plan that begins here; at the root without the items that wait there.
    wide: Option<(f64, Work)>,
}

#[derive(Clone)]
pub struct Node {
    /// Steps to go.
    pub r: usize,
    /// The ways to this history: (history, its action), one for each observation that leads here.
    pub above: Vec<(u32, usize)>,
    /// All mass that has come here: its key, its atoms scaled to total 1, and their total.
    whole: Option<Box<(Key, Vec<Atom>, f64)>>,
    pub entries: Vec<Entry>,
    /// By entry, kept up to date by `Minds::refresh`: the own actions that it is no part of here (those through which it has gone on, all
    /// for mass of the past); whether its item is open; the ends of its part in the value of each own action, `[2 * n * e + a]` the lower
    /// ones and `[2 * n * e + n + a]` the upper ones; and at the root, for an open item, the lower ends of its part in the difference of
    /// the own actions x and b, `[n * n * e + n * x + b]`.
    gone: Vec<u32>,
    open: Vec<bool>,
    ends: Vec<f64>,
    gaps: Vec<f64>,
    at: FxHashMap<u32, u32>,
    pub acts: Vec<Act>,
    pub lo: Vec<f64>,
    pub up: Vec<f64>,
    /// The first action of the lower policy, and the action with the largest upper value.
    pub act_lo: usize,
    pub act_up: usize,
    /// The name of the lower policy from here on; a changed one gets a new name.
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
    /// The own steps before the decision, (action, observation), the first one first.
    pub past: Vec<(usize, u32)>,
    /// The mass that has come to the root; 1 for a search without a past.
    pub arrived: f64,
    /// `Minds::reach` as `Minds::settle` left it last: it holds also when a search is given up in the middle of a step.
    pub reached: (f64, f64),
    /// `Minds::ahead` by (steps since, own actions x and b, state, whether the upper end), with the policy that the row belongs to.
    ahead: FxHashMap<(usize, usize, usize, u32, bool), (u32, Rc<[f64]>)>,
    /// By own action at the root: counts the changes of the lower policy that begins with it.
    below: Vec<u32>,
    /// While mass waits in the past only the margins that are needed are computed. By own action at the root: when its plan changed last;
    /// `[x * n + b]`: when the margin was computed last.
    now: u64,
    touched: Vec<u64>,
    fresh: Vec<u64>,
    pub nodes: Vec<Node>,
    /// With `Config::merge`: the histories by what they are.
    index: FxHashMap<Key, u32>,
    /// The names given to policies so far.
    policies: u32,
    /// The work of the last round, if it was on items alone, and `Minds::epoch` before it: as long as no item has changed, nothing has for
    /// this search, and it goes on with the same work.
    again: Option<(u64, Vec<Work>)>,
    /// The items that are not settled yet: the version of each that the bounds use, and the histories where it waits.
    places: IndexMap<u32, (u32, Vec<u32>)>,
    /// The histories to bring up to date, by their depth: the deepest first.
    heap: BinaryHeap<(usize, u32)>,
    epoch: u64,
    /// `[x * n + b]`: the largest proven lower bound so far on value(x) - value(b) at the root.
    pub margin: Vec<f64>,
    /// The margins as computed last, for the checks.
    pub latest: Vec<f64>,
    pub verdict: Verdict,
}

/// What one step of a search works on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Work {
    /// The settled mass that waits at a history goes on through an own action.
    Own(u32, usize),
    /// A step inside an item. With the action of the item that would hurt most here.
    Item(u32, usize),
    /// The mass of the entry of a history is carried one step on under an own action, for each possible action of its item.
    Flow(u32, usize, usize),
}

/// What is open in the present plans.
#[derive(Default)]
pub struct Open {
    /// Settled mass that waits, by (history, action): its width.
    own: IndexMap<(u32, usize), f64>,
    /// The items that are not settled, in the order in which they were met.
    items: Vec<OpenItem>,
    /// By item: its place in `items` plus 1, or 0.
    at: Vec<u32>,
    reads: u64,
}

struct OpenItem {
    item: u32,
    /// The sum of its widths in the plans.
    width: f64,
    /// Its widest place: the width, the history, the entry, the action, and whether that is in the plan of the rival.
    widest: (f64, u32, usize, usize, bool),
}

impl Open {
    fn clear(&mut self) {
        self.own.clear();
        for x in self.items.drain(..) {
            self.at[x.item as usize] = 0;
        }
    }
    fn item(&mut self, x: u32, width: f64, (n, e, a, rival): (u32, usize, usize, bool)) {
        if self.at.len() <= x as usize {
            self.at.resize(x as usize + 1, 0);
        }
        let at = &mut self.at[x as usize];
        if *at == 0 {
            self.items.push(OpenItem { item: x, width: 0.0, widest: (0.0, n, e, a, rival) });
            *at = self.items.len() as u32;
        }
        let found = &mut self.items[*at as usize - 1];
        found.width += width;
        if width > found.widest.0 {
            found.widest = (width, n, e, a, rival);
        }
    }
}

/// (smallest, largest) mean of `row` over the sets of actions that an item can play, which draws uniformly from its set: every set within
/// the possible actions that holds those proven best. While none is proven, a single action gives each extreme.
fn extremes(row: impl Fn(usize) -> f64, item: &Item) -> (f64, f64) {
    if item.certain == 0 {
        return bits(item.possible).map(row).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, up), v| (if v < lo { v } else { lo }, if v > up { v } else { up }));
    }
    let (sum, count) = bits(item.certain).fold((0.0, 0.0), |(sum, count), b| (sum + row(b), count + 1.0));
    let mut rest: Vec<f64> = bits(item.possible & !item.certain).map(row).collect();
    rest.sort_by(|x, y| x.partial_cmp(y).unwrap());
    // The next smallest value belongs to the set of the smallest mean as long as it lies below that mean; likewise from above.
    let down = rest.iter().fold((sum, count), |(sum, count), v| if *v < sum / count { (sum + v, count + 1.0) } else { (sum, count) });
    let high = rest.iter().rev().fold((sum, count), |(sum, count), v| if *v > sum / count { (sum + v, count + 1.0) } else { (sum, count) });
    (down.0 / down.1, high.0 / high.1)
}

/// The possible action of an item with the smallest value.
fn worst_action(row: impl Fn(usize) -> f64, item: &Item) -> usize {
    bits(item.possible).reduce(|k, b| if row(b) < row(k) { b } else { k }).unwrap()
}

fn widest(best: &mut Option<(f64, Work)>, width: f64, place: Work) {
    if width > best.map_or(0.0, |x| x.0) {
        *best = Some((width, place));
    }
}

fn worst_of(row: &[f64]) -> f64 {
    row.iter().fold(f64::INFINITY, |m, &v| if v < m { v } else { m })
}

fn mean(row: &[f64], possible: u32) -> f64 {
    bits(possible).map(|b| row[b]).sum::<f64>() / possible.count_ones() as f64
}

fn scaled(mass: &[(u32, f64)], share: f64) -> Vec<(u32, f64)> {
    mass.iter().map(|&(s, w)| (s, w * share)).collect()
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
    out.shrink_to_fit();
    out
}

impl Minds {
    /// The search from a belief over (item, state) with `self.horizon` steps to go.
    pub fn plant(&mut self, agent: usize, level: usize, mass: Vec<(u32, Vec<(u32, f64)>)>) -> Result<Tree, Error> {
        let mut t = self.sprout(agent, level, Vec::new());
        for (item, mass) in mass {
            self.arrive(&mut t, 0, item, mass)?;
        }
        t.arrived = 1.0;
        self.settle(&mut t)?;
        Ok(t)
    }

    /// The search after the steps `past`: from (steps since, item, mass), all of one scale.
    pub fn plant_later(&mut self, agent: usize, level: usize, past: Vec<(usize, u32)>, mass: Vec<(usize, u32, Vec<(u32, f64)>)>) -> Result<Tree, Error> {
        let mut t = self.sprout(agent, level, past);
        for (since, item, mass) in mass {
            self.arrive_at(&mut t, since, item, mass)?;
        }
        self.settle(&mut t)?;
        Ok(t)
    }

    fn sprout(&mut self, agent: usize, level: usize, past: Vec<(usize, u32)>) -> Tree {
        let n = self.side[agent].n;
        let mut t = Tree {
            agent,
            level,
            past,
            arrived: 0.0,
            reached: (0.0, 0.0),
            ahead: FxHashMap::default(),
            below: vec![0; n],
            now: 1,
            touched: vec![1; n],
            fresh: vec![0; n * n],
            nodes: Vec::new(),
            index: FxHashMap::default(),
            policies: 0,
            again: None,
            places: IndexMap::new(),
            heap: BinaryHeap::new(),
            epoch: self.epoch,
            margin: vec![f64::NEG_INFINITY; n * n],
            latest: vec![f64::NEG_INFINITY; n * n],
            verdict: Verdict { possible: (1 << n) - 1, certain: 0 },
        };
        self.new_node(&mut t, self.horizon, Vec::new());
        self.counts.nodes[level] += 1;
        t
    }

    // ------------------------------------------------------------ the past

    /// New mass of one item, `since` own steps ago.
    fn arrive_at(&mut self, t: &mut Tree, since: usize, item: u32, mass: Vec<(u32, f64)>) -> Result<(), Error> {
        self.meet(item)?;
        if let Some(parts) = self.items[item as usize].parts.clone() {
            return parts.iter().try_for_each(|&(part, share)| self.arrive_at(t, since, part, scaled(&mass, share)));
        }
        if since == NOW {
            t.arrived += mass.iter().map(|x| x.1).sum::<f64>();
            return self.arrive(t, 0, item, mass);
        }
        let entry = t.nodes[0].entries.iter().position(|e| e.since == since && e.item == item && e.passed == 0);
        let mass = match entry {
            Some(e) => merged(std::mem::take(&mut t.nodes[0].entries[e].mass), mass),
            None => mass,
        };
        let (n, others) = (self.side[t.agent].n, self.side[t.agent].others);
        let (mut up, mut lo) = (vec![0.0; 2 * others], vec![0.0; 2 * others]);
        let state = &self.items[item as usize];
        let (version, done) = (state.version, state.done);
        if self.config.open_past && !done {
            for &(s, w) in &mass {
                for (row, upper) in [(&mut up, true), (&mut lo, false)] {
                    let chance = self.ahead(t, since, 0, 0, s, upper);
                    row.iter_mut().zip(chance.iter()).for_each(|(v, p)| *v += w * p);
                }
            }
            self.counts.lookups[t.level] += (2 * mass.len() * others) as u64;
        } else {
            // It will be settled before anybody asks how likely the past is.
            up[..others].fill(mass.iter().map(|x| x.1).sum());
        }
        let new = Entry { item, since, mass, passed: 0, up: up.into(), lo: lo.into(), flows: Vec::new(), alone: Box::default() };
        match entry {
            Some(e) => t.nodes[0].entries[e] = new,
            None => {
                self.enter(t, 0, new);
                t.places.entry(item).or_insert_with(|| (version, Vec::new())).1.push(0);
            }
        }
        Self::mark(t, 0, (1 << n) - 1);
        Ok(())
    }

    /// From state `s`, `since` steps ago, by what the other did then: a bound on the return of own action `x` now less that of `b`, times the
    /// probability of what the agent has seen since. For the lower end `x` is followed by the lower policy, `b` has its upper value, and the
    /// other does the worst for this difference in each state later on; the upper end is the lower one of `b` and `x` with the other sign.
    /// For `x` = `b` a bound on the probability alone.
    fn ahead(&mut self, t: &mut Tree, since: usize, x: usize, b: usize, s: u32, upper: bool) -> Rc<[f64]> {
        let policy = if x == b { 0 } else { t.below[if upper { b } else { x }] };
        if let Some((at, row)) = t.ahead.get(&(since, x, b, s, upper))
            && *at == policy
        {
            return row.clone();
        }
        let others = self.side[t.agent].others;
        let mut row = vec![1.0; others];
        if since > NOW {
            let (a, o) = t.past[t.past.len() - since];
            for (k, value) in row.iter_mut().enumerate() {
                *value = 0.0;
                for next in self.side[t.agent].event(s, a, k).next.iter() {
                    if let Some(&(_, p)) = next.own.iter().find(|y| y.0 == o) {
                        let later = self.ahead(t, since - 1, x, b, next.to, upper);
                        *value += next.p * p * if upper { -worst_of(&later.iter().map(|v| -v).collect::<Vec<_>>()) } else { worst_of(&later) };
                        self.counts.vectors[t.level] += 1;
                    }
                }
            }
        } else if x != b {
            let table = self.side[t.agent].pair(self.horizon, s);
            for (k, value) in row.iter_mut().enumerate() {
                *value = if upper { table.up[x * others + k] - self.returns(t, 0, b, s, k) } else { self.returns(t, 0, x, s, k) - table.up[b * others + k] };
            }
            self.counts.lookups[t.level] += others as u64;
        }
        let row: Rc<[f64]> = row.into();
        t.ahead.insert((since, x, b, s, upper), (policy, row.clone()));
        row
    }

    /// Whether mass waits at steps of the past.
    pub fn waits(t: &Tree) -> bool {
        !t.past.is_empty() && t.nodes[0].entries.iter().any(|e| e.since > NOW && e.passed == 0)
    }

    /// For all mass that waits in the past: one end of its part in the difference of `x` and `b`, by the action of its item.
    fn weigh(&mut self, t: &mut Tree, x: usize, b: usize, upper: bool) {
        let others = self.side[t.agent].others;
        for e in 0..t.nodes[0].entries.len() {
            let entry = &mut t.nodes[0].entries[e];
            if entry.since == NOW || entry.passed != 0 {
                continue;
            }
            let (since, mass) = (entry.since, std::mem::take(&mut entry.mass));
            let mut row = vec![0.0; others];
            for &(s, w) in &mass {
                let ahead = self.ahead(t, since, x, b, s, upper);
                row.iter_mut().zip(ahead.iter()).for_each(|(v, d)| *v += w * d);
            }
            self.counts.lookups[t.level] += (mass.len() * others) as u64;
            let entry = &mut t.nodes[0].entries[e];
            entry.mass = mass;
            (if upper { &mut entry.up } else { &mut entry.lo })[others..].copy_from_slice(&row);
        }
    }

    /// While mass waits in the past: the margins of the leader and its rival are computed for the present plans, until those that lead by
    /// what is proven so far are up to date. At first every margin is computed once.
    pub fn freshen(&mut self, t: &mut Tree, one: bool) {
        if !Self::waits(t) {
            return;
        }
        let n = self.side[t.agent].n;
        if t.fresh.iter().all(|&at| at == 0) {
            self.compare(t, (0..n * n).map(|k| (k / n, k % n)).collect());
        }
        while !Self::finished(t, one) {
            let (x, b) = Self::leader(t, n);
            // To keep or to drop the rival as one of several best actions takes the other direction as well.
            if !self.compare(t, if one { vec![(x, b)] } else { vec![(x, b), (b, x)] }) {
                return;
            }
        }
    }

    /// Computes those of these margins that are not up to date. False if all were.
    fn compare(&mut self, t: &mut Tree, pairs: Vec<(usize, usize)>) -> bool {
        let n = self.side[t.agent].n;
        let old: Vec<(usize, usize)> = pairs.into_iter().filter(|&(x, b)| x != b && t.fresh[x * n + b] < t.touched[x].max(t.touched[b])).collect();
        for &(x, b) in &old {
            self.weigh(t, x, b, false);
            self.margins(t, &[(x, b)]);
            t.fresh[x * n + b] = t.now;
        }
        if !old.is_empty() {
            self.conclude(t);
        }
        !old.is_empty()
    }

    /// The mass of items that waits at steps of the past goes on as soon as they are settled.
    fn drain(&mut self, t: &mut Tree) -> Result<(), Error> {
        if t.past.is_empty() {
            return Ok(());
        }
        let ready = |item: &Item| item.done || item.parts.is_some();
        while let Some(e) = t.nodes[0].entries.iter().position(|e| e.since > 0 && e.passed == 0 && ready(&self.items[e.item as usize])) {
            let entry = &mut t.nodes[0].entries[e];
            // It is no part of the root any more.
            entry.passed = u32::MAX;
            let (item, since, mass) = (entry.item, entry.since, std::mem::take(&mut entry.mass));
            if !self.items[item as usize].done {
                self.arrive_at(t, since, item, mass)?;
                Self::mark(t, 0, (1 << self.side[t.agent].n) - 1);
                continue;
            }
            let (a, o) = t.past[t.past.len() - since];
            let (possible, level) = (self.items[item as usize].possible, self.items[item as usize].level);
            let q = 1.0 / possible.count_ones() as f64;
            let mut after: IndexMap<u32, Vec<(u32, f64)>> = IndexMap::new();
            for (s, w) in mass {
                for b in bits(possible) {
                    let event = self.side[t.agent].event(s, a, b);
                    self.counts.updates[t.level] += event.next.len() as u64;
                    for next in event.next.iter() {
                        let Some(&(_, p)) = next.own.iter().find(|y| y.0 == o) else { continue };
                        let weight = w * q * next.p * p;
                        if level == 0 {
                            after.entry(item).or_default().push((next.to, weight));
                            continue;
                        }
                        self.counts.updates[t.level] += next.other.len() as u64;
                        for &(o_other, p_other) in next.other.iter() {
                            after.entry(self.advance(item, b, o_other)?).or_default().push((next.to, weight * p_other));
                        }
                    }
                }
            }
            for (next, mass) in after {
                self.arrive_at(t, since - 1, next, merged(mass, Vec::new()))?;
            }
            Self::mark(t, 0, (1 << self.side[t.agent].n) - 1);
        }
        Ok(())
    }

    /// The smallest and the largest probability of what the agent has seen in the past.
    pub fn reach(&self, t: &Tree) -> (f64, f64) {
        if t.past.is_empty() {
            return (t.arrived, t.arrived);
        }
        t.nodes[0].entries.iter().filter(|e| e.since > NOW && e.passed == 0).fold((t.arrived, t.arrived), |(lo, up), e| {
            let item = &self.items[e.item as usize];
            (lo + extremes(|k| e.lo[k], item).0, up + extremes(|k| e.up[k], item).1)
        })
    }

    /// How much a search holds: histories, entries, atoms of their masses, atoms of the keys, returns of the lower policy.
    pub fn sizes(t: &Tree) -> [usize; 5] {
        let sum = |f: &dyn Fn(&Node) -> usize| t.nodes.iter().map(f).sum();
        [
            t.nodes.len(),
            sum(&|n| n.entries.len()),
            sum(&|n| n.entries.iter().map(|e| e.mass.len()).sum()),
            sum(&|n| n.whole.as_ref().map_or(0, |w| w.1.len())),
            sum(&|n| n.worst.len() + n.acts.iter().map(|a| a.returns.values().map(|p| 1 + p.len()).sum::<usize>()).sum::<usize>()),
        ]
    }

    // ------------------------------------------------------------ the tree

    fn new_node(&mut self, t: &mut Tree, r: usize, above: Vec<(u32, usize)>) -> u32 {
        let n = self.side[t.agent].n;
        t.policies += 1;
        t.nodes.push(Node {
            r,
            above,
            whole: None,
            entries: Vec::new(),
            gone: Vec::new(),
            open: Vec::new(),
            ends: Vec::new(),
            gaps: Vec::new(),
            at: FxHashMap::default(),
            acts: (0..n).map(|_| Act::default()).collect(),
            lo: vec![0.0; n],
            up: vec![0.0; n],
            act_lo: 0,
            act_up: 0,
            policy: t.policies,
            dirty: 0,
            renew: 0,
            moved: 0,
            worst: FxHashMap::default(),
        });
        t.nodes.len() as u32 - 1
    }

    fn mark(t: &mut Tree, n: u32, actions: u32) {
        let depth = t.nodes[0].r - t.nodes[n as usize].r;
        let node = &mut t.nodes[n as usize];
        if node.dirty == 0 {
            t.heap.push((depth, n));
        }
        node.dirty |= actions;
    }

    /// New mass of one item at a history.
    fn arrive(&mut self, t: &mut Tree, n: u32, item: u32, mass: Vec<(u32, f64)>) -> Result<(), Error> {
        self.meet(item)?;
        if let Some(parts) = self.items[item as usize].parts.clone() {
            return parts.iter().try_for_each(|&(part, share)| self.arrive(t, n, part, scaled(&mass, share)));
        }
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
        self.counts.lookups[t.level] += (mass.len() * own * others * if node.r == 1 { 1 } else { 2 }) as u64;
        match node.at.get(&item).copied().filter(|&e| node.entries[e as usize].passed == 0) {
            Some(e) => {
                let entry = &mut node.entries[e as usize];
                entry.mass = merged(std::mem::take(&mut entry.mass), mass);
                if !entry.flows.is_empty() {
                    // The mass is another one now.
                    entry.up = std::mem::take(&mut entry.alone);
                    entry.flows.clear();
                }
                entry.up.iter_mut().zip(&up).for_each(|(v, d)| *v += d);
                entry.lo.iter_mut().zip(&lo).for_each(|(v, d)| *v += d);
                self.refresh(t, n, e as usize, (1 << own) - 1);
            }
            None => {
                node.at.insert(item, node.entries.len() as u32);
                self.enter(t, n, Entry { item, since: NOW, mass, passed: 0, up: up.into(), lo: lo.into(), flows: Vec::new(), alone: Box::default() });
                if !done {
                    t.places.entry(item).or_insert_with(|| (version, Vec::new())).1.push(n);
                }
            }
        }
        // Under an opened action the lower end belongs to the policy below it, not to the table.
        let opened = (0..own).filter(|&a| t.nodes[n as usize].acts[a].opened).fold(0, |m, a| m | 1 << a);
        t.nodes[n as usize].renew |= opened;
        Self::mark(t, n, (1 << own) - 1);
        Ok(())
    }

    /// A new entry of a history.
    fn enter(&mut self, t: &mut Tree, n: u32, entry: Entry) {
        let own = self.side[t.agent].n;
        let node = &mut t.nodes[n as usize];
        let now = entry.since == NOW;
        node.entries.push(entry);
        node.gone.push(if now { 0 } else { u32::MAX });
        node.open.push(false);
        node.ends.resize(2 * own * node.entries.len(), 0.0);
        if n == 0 {
            node.gaps.resize(own * own * node.entries.len(), 0.0);
        }
        if now {
            self.refresh(t, n, t.nodes[n as usize].entries.len() - 1, (1 << own) - 1);
        }
    }

    /// The bounds of an entry or its item have changed: its part in the values of these own actions, and in their differences at the root.
    fn refresh(&mut self, t: &mut Tree, n: u32, e: usize, actions: u32) {
        let (own, others) = (self.side[t.agent].n, self.side[t.agent].others);
        let node = &mut t.nodes[n as usize];
        let entry = &node.entries[e];
        let item = &self.items[entry.item as usize];
        node.open[e] = !item.done;
        let ends = &mut node.ends[2 * own * e..2 * own * (e + 1)];
        for a in bits(actions) {
            let (l, u) = (&entry.lo[a * others..(a + 1) * others], &entry.up[a * others..(a + 1) * others]);
            (ends[a], ends[own + a]) = if item.done { (mean(l, item.possible), mean(u, item.possible)) } else { (extremes(|k| l[k], item).0, extremes(|k| u[k], item).1) };
        }
        self.counts.reads[t.level] += (2 * others) as u64 * actions.count_ones() as u64;
        if n > 0 || item.done {
            return;
        }
        // An item that is not settled plays by one law, the same whatever the agent does, so it is charged with the worst of its possible
        // actions for the difference, not for each value alone.
        let gaps = &mut node.gaps[own * own * e..own * own * (e + 1)];
        for x in 0..own {
            for b in 0..own {
                if x != b && (actions >> x | actions >> b) & 1 == 1 {
                    let (l, u) = (&entry.lo[x * others..(x + 1) * others], &entry.up[b * others..(b + 1) * others]);
                    gaps[x * own + b] = extremes(|k| l[k] - u[k], item).0;
                    self.counts.reads[t.level] += 2 * others as u64;
                }
            }
        }
    }

    /// The settled mass that waits at history `n` goes on through own action `a`.
    pub fn push(&mut self, t: &mut Tree, n: u32, a: usize) -> Result<(), Error> {
        let r = t.nodes[n as usize].r;
        assert!(r > 0, "Nothing follows the last step");
        // (own observation, item, state, weight)
        let mut flat: Vec<(u32, u32, u32, f64)> = Vec::new();
        let mut reward = 0.0;
        for e in 0..t.nodes[n as usize].entries.len() {
            let entry = &t.nodes[n as usize].entries[e];
            let item = &self.items[entry.item as usize];
            if entry.passed >> a & 1 == 1 || entry.since > 0 || !item.done {
                continue;
            }
            self.allowed()?;
            let entry = &t.nodes[n as usize].entries[e];
            let item = &self.items[entry.item as usize];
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
            t.nodes[n as usize].gone[e] |= 1 << a;
        }
        flat.sort_by_key(|x| (x.0, x.1, x.2));
        for behind in flat.chunk_by(|x, y| x.0 == y.0) {
            let mut arriving: Vec<(u32, Vec<(u32, f64)>)> = Vec::new();
            for group in behind.chunk_by(|x, y| x.1 == y.1) {
                let mut mass: Vec<(u32, f64)> = Vec::with_capacity(group.len());
                for &(_, _, s, w) in group {
                    match mass.last_mut() {
                        Some(last) if last.0 == s => last.1 += w,
                        _ => mass.push((s, w)),
                    }
                }
                // Many rows make few states: the room of the rows is given back.
                mass.shrink_to_fit();
                arriving.push((group[0].1, mass));
            }
            self.deliver(t, n, a, behind[0].0, arriving)?;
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

    /// New mass, by item, comes to the history behind own action `a` at history `n` and observation `o`. If all mass there is then that of a
    /// history known already, up to a factor, the way leads to that one from now on.
    fn deliver(&mut self, t: &mut Tree, n: u32, a: usize, o: u32, mut arriving: Vec<(u32, Vec<(u32, f64)>)>) -> Result<(), Error> {
        let way = t.nodes[n as usize].acts[a].kids.iter().position(|k| k.0 == o);
        let (old, factor) = way.map_or((None, 1.0), |k| (Some(t.nodes[n as usize].acts[a].kids[k].1), t.nodes[n as usize].acts[a].kids[k].2));
        arriving.iter_mut().flat_map(|x| x.1.iter_mut()).for_each(|x| x.1 /= factor);
        let mut whole = None;
        if self.config.merge {
            let mut atoms: Vec<Atom> = arriving.iter().flat_map(|(item, mass)| mass.iter().map(|&(s, w)| (s, *item, w))).collect();
            atoms.extend(old.iter().flat_map(|&kid| t.nodes[kid as usize].entries.iter()).flat_map(|e| e.mass.iter().map(|&(s, w)| (s, e.item, w))));
            let total: f64 = atoms.iter().map(|x| x.2).sum();
            let flat = by_item(atoms).0;
            let key: Key = (t.nodes[n as usize].r - 1, flat.iter().map(|&(s, m, w)| (m, s, quantized(w))).collect());
            if let Some(&known) = t.index.get(&key) {
                let there = t.nodes[known as usize].whole.as_ref().expect("a history in the index");
                if same(&there.1, &flat) {
                    let new = (o, known, factor * total / there.2);
                    match way {
                        Some(k) => t.nodes[n as usize].acts[a].kids[k] = new,
                        None => t.nodes[n as usize].acts[a].kids.push(new),
                    }
                    if old != Some(known) {
                        t.nodes[known as usize].above.push((n, a));
                        if let Some(old) = old {
                            Self::leave(t, old, (n, a));
                        }
                        // Another policy than before is used there.
                        let node = &mut t.nodes[n as usize];
                        node.renew |= 1 << a;
                        node.moved |= 1 << a;
                    }
                    return Ok(());
                }
            }
            whole = Some(Box::new((key, flat, total)));
        }
        let kid = match old {
            // The mass comes by one of several ways: this one leads to a history of its own from now on.
            Some(kid) if t.nodes[kid as usize].above.len() > 1 => self.split(t, kid, (n, a), way.unwrap()),
            Some(kid) => kid,
            None => {
                let kid = self.new_node(t, t.nodes[n as usize].r - 1, vec![(n, a)]);
                t.nodes[n as usize].acts[a].kids.push((o, kid, 1.0));
                kid
            }
        };
        self.counts.nodes[t.level] += (t.nodes[kid as usize].entries.is_empty() || old.is_some_and(|x| x != kid)) as u64;
        for (item, mass) in arriving {
            self.arrive(t, kid, item, mass)?;
        }
        if let Some(whole) = whole {
            Self::forget(t, kid);
            t.index.entry(whole.0.clone()).or_insert(kid);
            t.nodes[kid as usize].whole = Some(whole);
        }
        Ok(())
    }

    /// A copy of history `n` for the way `from`, whose kid number `k` it becomes.
    fn split(&mut self, t: &mut Tree, n: u32, from: (u32, usize), k: usize) -> u32 {
        let copy = t.nodes.len() as u32;
        let mut node = t.nodes[n as usize].clone();
        (node.above, node.whole, node.dirty) = (vec![from], None, 0);
        for (a, act) in node.acts.iter().enumerate() {
            act.kids.iter().for_each(|x| t.nodes[x.1 as usize].above.push((copy, a)));
        }
        for entry in &node.entries {
            if let Some(place) = t.places.get_mut(&entry.item) {
                place.1.push(copy);
            }
        }
        t.nodes.push(node);
        t.nodes[from.0 as usize].acts[from.1].kids[k].1 = copy;
        Self::leave(t, n, from);
        copy
    }

    /// One way to history `n` is gone. Without any the history is gone as well, and so are the ways that go on from it.
    fn leave(t: &mut Tree, n: u32, from: (u32, usize)) {
        let above = &mut t.nodes[n as usize].above;
        above.swap_remove(above.iter().position(|x| *x == from).expect("a way to this history"));
        if !above.is_empty() {
            return;
        }
        Self::forget(t, n);
        let node = &mut t.nodes[n as usize];
        // Nothing of it is kept, the room of its lists neither: a search leaves more histories than it holds.
        (node.entries, node.at, node.worst) = Default::default();
        (node.gone, node.open, node.ends) = Default::default();
        let acts: Vec<Act> = node.acts.iter_mut().map(std::mem::take).collect();
        for (a, act) in acts.iter().enumerate() {
            act.kids.iter().for_each(|x| Self::leave(t, x.1, (n, a)));
        }
    }

    /// Takes a history out of the index.
    fn forget(t: &mut Tree, n: u32) {
        if let Some(whole) = t.nodes[n as usize].whole.take()
            && t.index.get(&whole.0) == Some(&n)
        {
            t.index.remove(&whole.0);
        }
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
                        if !t.nodes[n as usize].acts[a].kids.iter().any(|k| k.0 == o) {
                            self.blind(t, n, a, o, x.to);
                        }
                        if !parts.iter().any(|p| p.0 == o) {
                            parts.push((o, 0, 0.0));
                        }
                    }
                }
                parts
            }
        };
        for part in parts.iter_mut() {
            let kid = t.nodes[n as usize].acts[a].kids.iter().find(|k| k.0 == part.0).expect("a history of this action").1;
            let policy = t.nodes[kid as usize].policy;
            if part.1 == policy {
                continue;
            }
            let mut value = 0.0;
            for x in event.next.iter() {
                for &(_, p) in x.own.iter().filter(|y| y.0 == part.0) {
                    value += x.p * p * self.worst(t, kid, x.to);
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
    fn blind(&mut self, t: &mut Tree, n: u32, a: usize, o: u32, s: u32) {
        let r = t.nodes[n as usize].r - 1;
        let kid = self.new_node(t, r, vec![(n, a)]);
        let side = &mut self.side[t.agent];
        let (others, pair) = (side.others, side.pair(r, s));
        t.nodes[kid as usize].act_lo = argmax((0..side.n).map(|x| worst_of(&pair.lo[x * others..(x + 1) * others]))).unwrap();
        t.nodes[n as usize].acts[a].kids.push((o, kid, 1.0));
    }

    /// Brings every interval, the root's margins and the verdict up to date.
    pub fn settle(&mut self, t: &mut Tree) -> Result<(), Error> {
        self.drain(t)?;
        t.reached = self.reach(t);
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
                } else if item.parts.is_some() {
                    for n in t.places.swap_remove_index(k).unwrap().1.1 {
                        self.replace(t, n, x)?;
                    }
                    continue;
                } else {
                    let place = t.places.get_index_mut(k).unwrap().1;
                    place.0 = item.version;
                    k += 1;
                    place.1.clone()
                };
                for n in places {
                    if let Some(&e) = t.nodes[n as usize].at.get(&x) {
                        self.refresh(t, n, e as usize, all);
                    }
                    Self::mark(t, n, all);
                }
            }
        }
        let mut changed = 0;
        while let Some((_, n)) = t.heap.pop() {
            let node = &mut t.nodes[n as usize];
            let (dirty, renew, moved) = (std::mem::take(&mut node.dirty), std::mem::take(&mut node.renew), std::mem::take(&mut node.moved));
            if n == 0 {
                bits(moved).for_each(|a| t.below[a] += 1);
            }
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
            if other_policy {
                t.policies += 1;
                node.policy = t.policies;
            }
            if n == 0 {
                changed = dirty;
                continue;
            }
            for (parent, by) in node.above.clone() {
                if other_policy {
                    let up = &mut t.nodes[parent as usize];
                    up.renew |= 1 << by;
                    up.moved |= 1 << by;
                }
                Self::mark(t, parent, 1 << by);
            }
        }
        if changed != 0 {
            t.now += 1;
            bits(changed).for_each(|a| t.touched[a] = t.now);
            if !Self::waits(t) {
                let n = self.side[t.agent].n;
                let pairs: Vec<(usize, usize)> = (0..n * n).map(|k| (k / n, k % n)).filter(|&(x, b)| x != b && (changed >> x | changed >> b) & 1 == 1).collect();
                self.margins(t, &pairs);
                self.conclude(t);
            }
        }
        Ok(())
    }

    /// The mass of a cell that was cut becomes the mass of its parts where it waits.
    fn replace(&mut self, t: &mut Tree, n: u32, x: u32) -> Result<(), Error> {
        let node = &mut t.nodes[n as usize];
        let Some(e) = node.at.remove(&x).map(|e| e as usize) else { return Ok(()) };
        let mass = std::mem::take(&mut node.entries[e].mass);
        (node.entries[e].passed, node.gone[e], node.open[e]) = (u32::MAX, u32::MAX, false);
        self.arrive(t, n, x, mass)
    }

    /// What waits under the opened action `a` is charged with the policy that is used now.
    fn renew(&mut self, t: &mut Tree, n: u32, a: usize) {
        let others = self.side[t.agent].others;
        for e in 0..t.nodes[n as usize].entries.len() {
            let entry = &mut t.nodes[n as usize].entries[e];
            if entry.passed >> a & 1 == 1 || entry.since > NOW {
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
            self.counts.lookups[t.level] += mass.len() as u64 * possible.count_ones() as u64;
            t.nodes[n as usize].entries[e].mass = mass;
            self.refresh(t, n, e, 1 << a);
        }
    }

    /// Carries the mass of one entry a step on under own action `a`, once for each action that its item may take now.
    fn flow(&mut self, t: &mut Tree, n: u32, e: usize, a: usize) {
        let (own, others) = (self.side[t.agent].n, self.side[t.agent].others);
        let r = t.nodes[n as usize].r;
        let entry = &mut t.nodes[n as usize].entries[e];
        let mut flow: Flow = vec![None; others];
        for b in bits(self.items[entry.item as usize].possible) {
            let mut reward = 0.0;
            let mut by_observation: Vec<(u32, Box<[f64]>)> = Vec::new();
            for &(s, w) in &entry.mass {
                let event = self.side[t.agent].event(s, a, b);
                self.counts.rows[t.level] += event.own;
                reward += w * event.reward;
                for next in event.next.iter() {
                    let above = self.side[t.agent].above(r - 1, next.to);
                    for &(o, p) in next.own.iter() {
                        let k = by_observation.iter().position(|x| x.0 == o).unwrap_or_else(|| {
                            by_observation.push((o, vec![0.0; own].into()));
                            by_observation.len() - 1
                        });
                        by_observation[k].1.iter_mut().zip(above.iter()).for_each(|(v, u)| *v += w * next.p * p * u);
                        self.counts.lookups[t.level] += own as u64;
                    }
                }
            }
            flow[b] = Some((reward, by_observation));
        }
        if entry.flows.is_empty() {
            entry.flows = vec![None; own];
            entry.alone = entry.up.clone();
        }
        entry.flows[a] = Some(Rc::new(flow));
        Self::mark(t, n, 1 << a);
    }

    /// The upper values under own action `a` of the entries whose mass was carried on, taken together with what lies below `a`.
    ///
    /// Below an own observation o the agent has one next action x for all mass. With S(o, x) the upper value of what went on, u(m, k, o, x)
    /// that of entry m if its item takes k, v(m) the mean of u over k, T = S + the sum of all v, and shares w(m) that add up to 1:
    /// max over x of [S + sum of u(m, k(m))] <= sum over m of max over x of [u(m, k(m)) - v(m) + w(m) T], for every choice of the k(m). What
    /// `evaluate` adds for the mass that went on, max over x of S, is taken off again in the same shares.
    fn together(&mut self, t: &mut Tree, n: u32, a: usize) {
        let (gamma, own, others) = (self.gamma, self.side[t.agent].n, self.side[t.agent].others);
        let node = &t.nodes[n as usize];
        let inside: Vec<usize> =
            (0..node.entries.len()).filter(|&e| node.entries[e].passed >> a & 1 == 0 && node.entries[e].flows.get(a).is_some_and(|f| f.is_some())).collect();
        if inside.is_empty() {
            return;
        }
        // By own observation: S and T.
        let mut below: IndexMap<u32, (Vec<f64>, Vec<f64>)> = IndexMap::new();
        for &(o, kid, factor) in &node.acts[a].kids {
            let up: Vec<f64> = t.nodes[kid as usize].up.iter().map(|u| factor * u).collect();
            below.insert(o, (up.clone(), up));
        }
        let mut whole = 0.0;
        let mut reads = 0;
        for &e in &inside {
            let entry = &node.entries[e];
            let possible = self.items[entry.item as usize].possible;
            let flow = entry.flows[a].as_ref().unwrap();
            whole += entry.mass.iter().map(|x| x.1).sum::<f64>();
            for b in bits(possible) {
                for (o, values) in &flow[b].as_ref().unwrap().1 {
                    let sum = &mut below.entry(*o).or_insert_with(|| (vec![0.0; own], vec![0.0; own])).1;
                    sum.iter_mut().zip(values.iter()).for_each(|(t, v)| *t += v / possible.count_ones() as f64);
                    reads += own;
                }
            }
        }
        let largest = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, |m, x| if x > m { x } else { m });
        let tops: Vec<f64> = below.values().map(|x| largest(&x.0)).collect();
        // By entry in `inside` and action of the item.
        let mut together = vec![0.0; inside.len() * others];
        let (mut sum_together, mut sum_alone) = (0.0, 0.0);
        for (i, &e) in inside.iter().enumerate() {
            let entry = &node.entries[e];
            let item = &self.items[entry.item as usize];
            let flow = entry.flows[a].as_ref().unwrap();
            let share = entry.mass.iter().map(|x| x.1).sum::<f64>() / whole;
            let count = item.possible.count_ones() as f64;
            for b in bits(item.possible) {
                together[i * others + b] = flow[b].as_ref().unwrap().0;
            }
            for (j, (o, (_, sum))) in below.iter().enumerate() {
                let at = |b: usize| flow[b].as_ref().unwrap().1.iter().find(|x| x.0 == *o).map(|x| &x.1);
                let mut middle = vec![0.0; own];
                for b in bits(item.possible) {
                    if let Some(values) = at(b) {
                        middle.iter_mut().zip(values.iter()).for_each(|(m, v)| *m += v / count);
                    }
                }
                for b in bits(item.possible) {
                    let values = at(b);
                    let top = (0..own).map(|x| values.map_or(0.0, |v| v[x]) - middle[x] + share * sum[x]).fold(f64::NEG_INFINITY, |m, x| if x > m { x } else { m });
                    together[i * others + b] += gamma * (top - share * tops[j]);
                    reads += 2 * own;
                }
            }
            let (now, before) = (&together[i * others..(i + 1) * others], &entry.alone[a * others..(a + 1) * others]);
            let top = |row: &[f64]| if item.done { mean(row, item.possible) } else { extremes(|b| row[b], item).1 };
            sum_together += top(now);
            sum_alone += top(before);
        }
        self.counts.reads[t.level] += reads as u64;
        // Either all of them together or each alone: a mixture of the two would be no bound.
        let better = sum_together < sum_alone;
        for (i, &e) in inside.iter().enumerate() {
            let entry = &mut t.nodes[n as usize].entries[e];
            for b in 0..others {
                entry.up[a * others + b] = if better { together[i * others + b] } else { entry.alone[a * others + b] };
            }
            self.refresh(t, n, e, 1 << a);
        }
    }

    /// The interval of own action `a` at history `n`. At the root it does not hold what waits in the past.
    fn evaluate(&mut self, t: &mut Tree, n: u32, a: usize) {
        if self.config.joint {
            self.together(t, n, a);
        }
        let (gamma, own) = (self.gamma, self.side[t.agent].n);
        let act = &t.nodes[n as usize].acts[a];
        let mut went = (act.reward, act.reward);
        for &(_, kid, factor) in &act.kids {
            let kid = &t.nodes[kid as usize];
            went.0 += gamma * factor * kid.lo[kid.act_lo];
            went.1 += gamma * factor * kid.up[kid.act_up];
        }
        self.counts.reads[t.level] += (2 * act.kids.len() + 2 * t.nodes[n as usize].entries.len()) as u64;
        let node = &mut t.nodes[n as usize];
        node.acts[a].went = went;
        let (mut lo, mut up) = went;
        for (gone, ends) in node.gone.iter().zip(node.ends.chunks_exact(2 * own)) {
            if gone >> a & 1 == 0 {
                lo += ends[a];
                up += ends[own + a];
            }
        }
        (node.lo[a], node.up[a]) = (lo, up);
        if self.config.single {
            self.widest_below(t, n, a);
        }
    }

    /// With `single`: the widest open part at one place in the plan that begins with own action `a` at history `n`.
    fn widest_below(&mut self, t: &mut Tree, n: u32, a: usize) {
        let (gamma, own, others) = (self.gamma, self.side[t.agent].n, self.side[t.agent].others);
        let (mut waiting, mut wide) = (0.0, None);
        let node = &t.nodes[n as usize];
        for &(_, kid, factor) in &node.acts[a].kids {
            let kid = &t.nodes[kid as usize];
            if let Some((width, place)) = kid.acts[kid.act_up].wide {
                widest(&mut wide, gamma * factor * width, place);
            }
        }
        for (e, entry) in node.entries.iter().enumerate().filter(|x| node.gone[x.0] >> a & 1 == 0) {
            let width = node.ends[2 * own * e + own + a] - node.ends[2 * own * e + a];
            if !node.open[e] {
                waiting += width;
            } else if n > 0 {
                widest(&mut wide, width, Work::Item(entry.item, worst_action(|k| entry.lo[a * others + k], &self.items[entry.item as usize])));
            }
        }
        if node.r > 1 {
            widest(&mut wide, waiting, Work::Own(n, a));
        }
        t.nodes[n as usize].acts[a].wide = wide;
    }

    /// The proven lower bounds on the differences of these pairs of actions at the root. What waits in the past must have been weighed for
    /// the pair.
    fn margins(&mut self, t: &mut Tree, pairs: &[(usize, usize)]) {
        let (n, others, waits) = (self.side[t.agent].n, self.side[t.agent].others, Self::waits(t));
        let node = &t.nodes[0];
        let mut margins: Vec<f64> = pairs.iter().map(|&(x, b)| node.acts[x].went.0 - node.acts[b].went.1).collect();
        self.counts.reads[t.level] += (node.entries.len() * pairs.len()) as u64;
        for (e, gone) in node.gone.iter().enumerate() {
            if node.open[e] {
                let gaps = &node.gaps[n * n * e..n * n * (e + 1)];
                margins.iter_mut().zip(pairs).for_each(|(margin, &(x, b))| *margin += gaps[x * n + b]);
            } else if waits && node.entries[e].since > NOW {
                let entry = &node.entries[e];
                let part = if entry.passed == 0 { extremes(|k| entry.lo[others + k], &self.items[entry.item as usize]).0 } else { 0.0 };
                margins.iter_mut().for_each(|margin| *margin += part);
            } else {
                let ends = &node.ends[2 * n * e..2 * n * (e + 1)];
                for (margin, &(x, b)) in margins.iter_mut().zip(pairs) {
                    *margin += if gone >> x & 1 == 1 { 0.0 } else { ends[x] };
                    *margin -= if gone >> b & 1 == 1 { 0.0 } else { ends[n + b] };
                }
            }
        }
        for (margin, &(x, b)) in margins.into_iter().zip(pairs) {
            t.latest[x * n + b] = margin;
            if margin > t.margin[x * n + b] {
                t.margin[x * n + b] = margin;
            }
        }
    }

    /// The verdict of the margins proven so far.
    fn conclude(&mut self, t: &mut Tree) {
        let n = self.side[t.agent].n;
        let (node, margin, mut rounding) = (&t.nodes[0], &t.margin, self.rounding[t.agent]);
        let (least, most) = self.reach(t);
        let charge = self.charge(t.agent);
        if charge > 0.0 {
            rounding += charge / most;
        }
        let v = if !Self::waits(t) {
            // Everything has come to the root: the same as in a search without a past.
            verdict(n, |x, b| margin[x * n + b] / most, node.lo[node.act_lo] / most, node.up[node.act_up] / most, rounding)
        } else {
            // The probability of the past is known up to an interval. The tolerance takes the largest return there is, or the smallest, 1.
            let largest = self.largest[t.agent];
            let possible = (0..n).filter(|&a| (0..n).all(|b| b == a || margin[b * n + a] <= (TIE_TOLERANCE * largest + rounding) * most)).fold(0, |m, a| m | 1 << a);
            let certain = bits(possible).filter(|&a| (0..n).all(|b| b == a || margin[a * n + b] >= rounding * most - TIE_TOLERANCE * least)).fold(0, |m, a| m | 1 << a);
            Verdict { possible, certain }
        };
        // A proof does not expire.
        t.verdict = Verdict { possible: t.verdict.possible & v.possible, certain: t.verdict.certain | v.certain };
        if t.verdict.possible.count_ones() == 1 {
            t.verdict.certain = t.verdict.possible;
        }
    }

    /// The histories of the plan that begins with own action `a` at the root and goes on with the largest upper values, or with the lower
    /// policy: each once and after all that lead to it, as (history, its action, the sum of the weights of the ways to it). A way has the
    /// probability of its observations as its weight, times `gamma` for each step.
    pub fn plan(t: &Tree, a: usize, upper: bool, gamma: f64) -> Vec<(u32, usize, f64)> {
        let mut out = vec![(0, a, 1.0)];
        let mut at: FxHashMap<u32, usize> = FxHashMap::default();
        let mut k = 0;
        while k < out.len() {
            let (n, a, weight) = out[k];
            for &(_, kid, factor) in &t.nodes[n as usize].acts[a].kids {
                let below = &t.nodes[kid as usize];
                if below.entries.is_empty() {
                    continue;
                }
                let i = *at.entry(kid).or_insert_with(|| {
                    out.push((kid, if upper { below.act_up } else { below.act_lo }, 0.0));
                    out.len() - 1
                });
                out[i].2 += weight * gamma * factor;
            }
            k += 1;
        }
        out
    }

    /// The parts of the present plan below own action `a` that are still open: settled mass that waits, and items that are not settled.
    fn walk(&self, t: &Tree, a: usize, rival: bool, open: &mut Open) {
        let own = self.side[t.agent].n;
        for (n, a, weight) in Self::plan(t, a, true, self.gamma) {
            let node = &t.nodes[n as usize];
            let mut waiting = 0.0;
            open.reads += node.entries.len() as u64;
            for (e, (gone, ends)) in node.gone.iter().zip(node.ends.chunks_exact(2 * own)).enumerate() {
                if gone >> a & 1 == 1 {
                    continue;
                }
                let width = ends[own + a] - ends[a];
                if !node.open[e] {
                    waiting += width;
                } else if n > 0 && !self.too_small(node.entries[e].item) {
                    open.item(node.entries[e].item, weight * width, (n, e, a, rival));
                }
            }
            if waiting > 0.0 && node.r > 1 {
                *open.own.entry((n, a)).or_insert(0.0) += weight * waiting;
            }
        }
    }

    /// The open parts of the difference of leader `x` and rival `b`; with `b` = None those of the value of `x` alone. What waits in the past
    /// must have been weighed for the same pair.
    fn open_parts(&self, t: &Tree, x: usize, b: Option<usize>, open: &mut Open) {
        let others = self.side[t.agent].others;
        let node = &t.nodes[0];
        for (e, entry) in node.entries.iter().enumerate() {
            if self.too_small(entry.item) {
                continue;
            }
            if node.open[e] {
                open.item(entry.item, self.width_at_root(t, e, x, b), (0, e, x, false));
            } else if entry.since > NOW && entry.passed == 0 {
                let item = &self.items[entry.item as usize];
                let width = extremes(|k| entry.up[others + k], item).1 - extremes(|k| entry.lo[others + k], item).0;
                open.item(entry.item, width, (0, e, x, false));
            }
        }
        open.reads += node.entries.len() as u64;
        self.walk(t, x, false, open);
        if let Some(b) = b {
            self.walk(t, b, true, open);
        }
    }

    /// The width of an open item that waits at the root in the difference of `x` and `b`, or in the value of `x`.
    fn width_at_root(&self, t: &Tree, e: usize, x: usize, b: Option<usize>) -> f64 {
        let (node, n) = (&t.nodes[0], self.side[t.agent].n);
        match b {
            Some(b) => -node.gaps[n * n * e + b * n + x] - node.gaps[n * n * e + x * n + b],
            None => node.ends[2 * n * e + n + x] - node.ends[2 * n * e + x],
        }
    }

    /// The action of an open item that is worst at one place: for the value of action `a` there, or for its rival with the value of `a`;
    /// at the root for the difference of `a` and `b`.
    fn threat(&self, t: &Tree, (n, e, a, rival): (u32, usize, usize, bool), b: Option<usize>) -> usize {
        let others = self.side[t.agent].others;
        let entry = &t.nodes[n as usize].entries[e];
        let item = &self.items[entry.item as usize];
        if entry.since > NOW {
            return worst_action(|k| entry.lo[others + k], item);
        }
        let (l, u) = (&entry.lo[a * others..(a + 1) * others], &entry.up[a * others..(a + 1) * others]);
        match b.filter(|_| n == 0) {
            Some(b) => worst_action(|k| l[k] - entry.up[b * others + k], item),
            None if rival => worst_action(|k| -u[k], item),
            None => worst_action(|k| l[k], item),
        }
    }

    /// With `single`: the widest open part at one place of these plans.
    fn widest_place(&mut self, t: &Tree, x: usize, b: Option<usize>) -> Option<(f64, Work)> {
        let node = &t.nodes[0];
        let mut best = node.acts[x].wide;
        if let Some((width, place)) = b.and_then(|b| node.acts[b].wide) {
            widest(&mut best, width, place);
        }
        for (e, entry) in node.entries.iter().enumerate().filter(|x| node.open[x.0]) {
            widest(&mut best, self.width_at_root(t, e, x, b), Work::Item(entry.item, self.threat(t, (0, e, x, false), b)));
        }
        self.counts.reads[t.level] += node.entries.len() as u64;
        best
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

    /// The widest open part of the first of these plans that has one: a plan is the difference of two actions or one action's value. Parts of
    /// at most the width `narrow` are left alone.
    fn choose(&mut self, t: &mut Tree, plans: &[(usize, Option<usize>)], narrow: f64) -> Vec<Work> {
        let waits = Self::waits(t);
        for &(x, b) in plans {
            if waits {
                let b = b.expect("only differences while mass waits in the past");
                self.weigh(t, x, b, false);
                self.weigh(t, x, b, true);
            } else if self.config.branch {
                let node = &t.nodes[0];
                let width = |a: usize| node.up[a] - node.lo[a];
                let a = b.filter(|&b| width(b) > width(x)).unwrap_or(x);
                match self.follow(t, 0, a, 1.0, narrow) {
                    Some(work) => return vec![work],
                    None => continue,
                }
            } else if self.config.single {
                match self.widest_place(t, x, b).filter(|w| w.0 > narrow) {
                    Some(widest) => return vec![widest.1],
                    None => continue,
                }
            }
            let mut open = std::mem::take(&mut self.open);
            open.clear();
            self.open_parts(t, x, b, &mut open);
            self.counts.reads[t.level] += std::mem::take(&mut open.reads);
            let own = argmax(open.own.values().copied()).map(|k| open.own.get_index(k).unwrap()).filter(|o| *o.1 > narrow);
            let item = argmax(open.items.iter().map(|m| m.width)).map(|k| &open.items[k]).filter(|m| m.width > narrow);
            let on = |m: &OpenItem| Work::Item(m.item, self.threat(t, (m.widest.1, m.widest.2, m.widest.3, m.widest.4), b));
            let work = match (own, item) {
                (None, None) => Vec::new(),
                (Some((&(n, a), _)), None) => vec![Work::Own(n, a)],
                (Some((&(n, a), &width)), Some(item)) if self.config.own_first || width >= item.width => vec![Work::Own(n, a)],
                (_, Some(item)) if self.config.half => open.items.iter().filter(|m| m.width >= 0.5 * item.width).map(on).collect(),
                (_, Some(item)) => vec![on(item)],
            };
            self.open = open;
            if !work.is_empty() {
                return work;
            }
        }
        Vec::new()
    }

    /// With `branch`: at every history the widest of the mass that waits, the items and the histories below, until it is no history.
    fn follow(&self, t: &Tree, n: u32, a: usize, weight: f64, narrow: f64) -> Option<Work> {
        let own = self.side[t.agent].n;
        let node = &t.nodes[n as usize];
        let (mut waiting, mut best, mut work, mut down) = (0.0, narrow, None, None);
        for (e, entry) in node.entries.iter().enumerate().filter(|x| node.gone[x.0] >> a & 1 == 0) {
            let width = weight * (node.ends[2 * own * e + own + a] - node.ends[2 * own * e + a]);
            if !node.open[e] {
                waiting += width;
            } else if width > best {
                (best, work) = (width, Some(Work::Item(entry.item, self.threat(t, (n, e, a, false), None))));
            }
        }
        if waiting > best && node.r > 1 {
            (best, work) = (waiting, Some(Work::Own(n, a)));
        }
        for &(_, kid, factor) in &node.acts[a].kids {
            let (below, weight) = (&t.nodes[kid as usize], weight * self.gamma * factor);
            let width = weight * (below.up[below.act_up] - below.lo[below.act_lo]);
            if width > best {
                (best, down) = (width, Some((kid, weight)));
            }
        }
        match down {
            Some((kid, weight)) => self.follow(t, kid, t.nodes[kid as usize].act_up, weight, narrow).or(work),
            None => work,
        }
    }

    /// Before an item is worked on: the places of these plans where its mass waits and was not carried on yet.
    fn unseen(&self, t: &Tree, x: u32, plans: &[(usize, Option<usize>)]) -> Vec<Work> {
        let mut out = Vec::new();
        for (n, a, _) in plans.iter().flat_map(|p| [Some(p.0), p.1]).flatten().flat_map(|a| Self::plan(t, a, true, 1.0)) {
            let node = &t.nodes[n as usize];
            for (e, entry) in node.entries.iter().enumerate() {
                let open = entry.item == x && entry.since == NOW && entry.passed >> a & 1 == 0 && entry.flows.get(a).is_none_or(|f| f.is_none());
                if open && node.r > 1 && !out.contains(&Work::Flow(n, e, a)) {
                    out.push(Work::Flow(n, e, a));
                }
            }
        }
        out
    }

    /// Does this work for these plans. True if the search is finished.
    fn work(&mut self, t: &mut Tree, mut work: Vec<Work>, plans: &[(usize, Option<usize>)], one: bool) -> Result<bool, Error> {
        if self.config.joint
            && let [Work::Item(x, _)] = work[..]
        {
            let unseen = self.unseen(t, x, plans);
            if !unseen.is_empty() {
                work = unseen;
            }
        }
        t.again = work.iter().all(|part| matches!(part, Work::Item(..))).then(|| (self.epoch, work.clone()));
        for part in work {
            match part {
                Work::Flow(n, e, a) => self.flow(t, n, e, a),
                Work::Own(n, a) => self.push(t, n, a)?,
                // One of them may have settled another.
                Work::Item(x, threat) if !self.items[x as usize].done && self.items[x as usize].parts.is_none() => self.narrow(x, Some(threat))?,
                Work::Item(..) => {}
            }
        }
        self.settle(t)?;
        self.freshen(t, one);
        Ok(Self::finished(t, one))
    }

    /// One round. True if the search is finished.
    pub fn step(&mut self, t: &mut Tree, one: bool, top: bool, threat: Option<usize>) -> Result<bool, Error> {
        self.allowed()?;
        if let Some((_, work)) = t.again.take_if(|again| again.0 == self.epoch) {
            self.counts.rounds[t.level] += 1;
            return self.work(t, work, &[], one);
        }
        self.settle(t)?;
        self.freshen(t, one);
        if Self::finished(t, one) {
            return Ok(true);
        }
        let (n, waits) = (self.side[t.agent].n, Self::waits(t));
        let order = if waits { Order::Pair } else { self.config.order(t.level, top) };
        let (x, mut b) = Self::leader(t, n);
        if let Some(k) = threat.filter(|&k| order == Order::Threat && k != x && (t.verdict.possible & !t.verdict.certain) >> k & 1 == 1) {
            b = k;
        }
        // Widths carry the probability of the past, so the width that is left alone does as well. If nothing else is open, everything counts.
        for narrow in [self.narrow[t.agent] * self.reach(t).0, 0.0] {
            let mut worked = false;
            if order != Order::Upper {
                let plans: &[(usize, Option<usize>)] = if order == Order::Both { &[(x, None), (b, None)] } else { &[(x, Some(b))] };
                for plan in plans {
                    let work = self.choose(t, std::slice::from_ref(plan), narrow);
                    if !work.is_empty() {
                        self.counts.rounds[t.level] += !worked as u64;
                        worked = true;
                        if self.work(t, work, std::slice::from_ref(plan), one)? {
                            return Ok(true);
                        }
                        // Only a round with one choice, made without a word from above, can be repeated as it is.
                        t.again.take_if(|_| matches!(order, Order::Both | Order::Threat));
                    }
                }
            }
            if worked {
                return Ok(false);
            }
            if waits {
                continue;
            }
            // The action with the largest upper value among those not closed; behind a pair it is only met when nothing in the pair is open.
            let node = &t.nodes[0];
            let mut rest: Vec<usize> = bits(t.verdict.possible).filter(|&a| node.up[a] - node.lo[a] > narrow).collect();
            rest.sort_by(|&a, &b| node.up[b].partial_cmp(&node.up[a]).unwrap());
            let plans: Vec<(usize, Option<usize>)> = rest.into_iter().map(|a| (a, None)).collect();
            let work = self.choose(t, &plans, narrow);
            if !work.is_empty() {
                self.counts.rounds[t.level] += 1;
                return self.work(t, work, &plans[..1], one);
            }
        }
        if waits {
            self.compare(t, (0..n * n).map(|k| (k / n, k % n)).collect());
            if Self::finished(t, one) {
                return Ok(true);
            }
            // What waits in the past still moves the probability of the past, by which ties are told from small differences.
            let waiting = t.nodes[0].entries.iter().filter(|e| e.since > NOW && e.passed == 0);
            let first = waiting.map(|e| e.item).find(|&x| !self.too_small(x)).ok_or_else(undecided)?;
            self.counts.rounds[t.level] += 1;
            return self.work(t, vec![Work::Item(first, self.items[first as usize].possible.trailing_zeros() as usize)], &[], one);
        }
        Err(undecided())
    }

    /// A model after its own action `a`, by observation. Without `Config::open_past` every item of its belief has to be settled for it;
    /// with it, the mass of the others waits at this step.
    pub fn kids_of(&mut self, x: u32, a: usize) -> Result<Vec<(u32, u32)>, Error> {
        let Kind::Tree(tree) = &mut self.items[x as usize].kind else { panic!("a model with a search over histories") };
        let mut t = tree.take().expect("a model does not occur inside itself");
        t.again = None;
        while !self.config.open_past
            && let Some(e) = t.nodes[0].entries.iter().find(|e| e.passed != u32::MAX && !self.items[e.item as usize].done)
        {
            self.close(e.item)?;
            self.drain(&mut t)?;
        }
        self.settle(&mut t)?;
        if t.nodes[0].entries.iter().any(|e| e.since == NOW && e.passed >> a & 1 == 0 && self.items[e.item as usize].done) {
            self.push(&mut t, 0, a)?;
            self.settle(&mut t)?;
        }
        // The mass that waits, one step further back for the model that follows.
        let waits: Vec<(usize, u32, Vec<(u32, f64)>)> =
            t.nodes[0].entries.iter().filter(|e| e.passed >> a & 1 == 0).map(|e| (e.since + 1, e.item, e.mass.clone())).collect();
        let (agent, level) = (t.agent, t.level);
        let mut kids: Vec<(u32, Vec<Atom>)> = Vec::new();
        for &(o, kid, factor) in &t.nodes[0].acts[a].kids {
            let atoms: Vec<Atom> = t.nodes[kid as usize].entries.iter().flat_map(|e| e.mass.iter().map(|&(s, w)| (s, e.item, w * factor))).collect();
            if !atoms.is_empty() {
                kids.push((o, atoms));
            }
        }
        if !waits.is_empty() {
            // Observations that only the waiting mass can cause.
            for o in self.causes(&t, a, &waits) {
                if !kids.iter().any(|k| k.0 == o) {
                    kids.push((o, Vec::new()));
                }
            }
        }
        let past = t.past.clone();
        self.items[x as usize].kind = Kind::Tree(Some(t));
        let mut out = Vec::new();
        for (o, atoms) in kids {
            let next = if waits.is_empty() {
                self.tree_item(agent, level, atoms)?
            } else {
                let mut steps = past.clone();
                steps.push((a, o));
                let mut mass = waits.clone();
                for group in sorted_by_item(atoms).chunk_by(|x, y| x.1 == y.1) {
                    mass.push((NOW, group[0].1, group.iter().map(|x| (x.0, x.2)).collect()));
                }
                let tree = self.plant_later(agent, level, steps, mass)?;
                self.later_item(x, (a, o), tree)
            };
            out.push((o, next));
        }
        Ok(out)
    }

    /// The own observations after `a` that mass of earlier steps or of now can lead to, whatever the items do.
    fn causes(&mut self, t: &Tree, a: usize, waits: &[(usize, u32, Vec<(u32, f64)>)]) -> Vec<u32> {
        let others = self.side[t.agent].others;
        let mut found: Vec<u32> = Vec::new();
        for (since, item, mass) in waits {
            // `since` counts this step already.
            let mut states: Vec<u32> = mass.iter().map(|x| x.0).collect();
            let mut law = self.items[*item as usize].possible;
            for k in (1..=*since).rev() {
                let step = if k == 1 { None } else { Some(t.past[t.past.len() + 1 - k]) };
                let action = step.map_or(a, |x| x.0);
                let mut next: Vec<u32> = Vec::new();
                for &s in &states {
                    for b in bits(law) {
                        for y in self.side[t.agent].event(s, action, b).next.iter() {
                            match step {
                                Some((_, o)) if y.own.iter().any(|z| z.0 == o) => next.push(y.to),
                                Some(_) => {}
                                None => found.extend(y.own.iter().map(|z| z.0)),
                            }
                        }
                    }
                }
                next.sort_unstable();
                next.dedup();
                states = next;
                law = (1 << others) - 1;
            }
        }
        found.sort_unstable();
        found.dedup();
        found
    }
}

/// Atoms sorted by item and state, one for each.
fn sorted_by_item(mut atoms: Vec<Atom>) -> Vec<Atom> {
    atoms.sort_by_key(|x| (x.1, x.0));
    let mut out: Vec<Atom> = Vec::with_capacity(atoms.len());
    for (s, m, w) in atoms {
        match out.last_mut() {
            Some(last) if (last.0, last.1) == (s, m) => last.2 += w,
            _ => out.push((s, m, w)),
        }
    }
    out
}
