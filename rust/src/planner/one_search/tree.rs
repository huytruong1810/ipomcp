//! The search over one agent's histories, for agents at level 2 and above.
//!
//! A history holds an unnormalized measure over (open item, physical state). The mass of an item whose set of best actions is final goes on
//! through every own action that is opened. The mass of any other item waits where it is and enters the bounds of every own action with the
//! extremes over the actions that are still possible for the item. The lower end belongs to one policy of the agent, the same for the mass
//! that went on and for the mass that waits, since the agent does not see whether an item is settled.
//!
//! What is added up over the masses of a history is kept from round to round and changed one mass at a time, without rounding, so it depends
//! on the masses there and not on how they came. These sums lead the search. No proof rests on them: `Minds::conclude` works a margin out
//! afresh from the masses before it counts.

use std::collections::BinaryHeap;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::sum::Sum;
use super::{bits, in_a_sum, quantized, same, undecided, verdict, Atom, Item, Kind, Minds, Order, Verdict, SAME};
use crate::belief::Error;
use crate::exact::TIE_TOLERANCE;
use crate::num::{argmax, argmin, max};
use crate::planner::one_search::guards::{above, apart, below, compound, rescaled, times};

mod alone;
mod joint;
mod last;
mod past;
mod plans;

pub use alone::{reached, Claim};
use joint::Flow;
use last::{Arriving, Last};
use past::Past;
pub use plans::Fall;
use plans::{News, Plans};

/// The mass of one item at one history.
#[derive(Clone)]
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
    /// With `Config::joint`, by own action: the mass carried one step on; and the upper bounds without it.
    flows: Vec<Option<Rc<Flow>>>,
    alone: Box<[f64]>,
}

/// The number of own steps ago that means the decision itself.
pub const NOW: usize = 0;

/// The return of the lower policy from one state after one joint action, against the worst that the other does later.
#[derive(Clone)]
struct Return {
    value: f64,
    /// `Act::changed` when it was computed, and when the value became what it is.
    at: u32,
    since: u32,
    /// The part behind each own observation: (its place in `Act::kids`, the policy of the history there when the part was computed, part).
    parts: Box<[(u32, u32, f64)]>,
}

/// What a history is, whatever its scale: the steps to go and (item, state, weight).
type Key = (usize, Box<[(u32, u32, u64)]>);

/// A way to a history: the history before it, its action, and the place in `Act::kids`.
type Way = (u32, usize, usize);

/// One own action at one history.
#[derive(Default, Clone)]
pub struct Act {
    pub opened: bool,
    /// The expected reward of the mass that went on.
    pub reward: f64,
    /// (own observation, history, the mass here for a mass of 1 there): every history has a scale of its own.
    pub kids: Vec<(u32, u32, f64)>,
    /// By (state, the other's action now); and the name of the policy that was the last to change behind this action.
    returns: FxHashMap<(u32, u8), Return>,
    changed: u32,
    /// `changed` when what waits here was charged with the policy; None before the first time.
    charged: Option<u32>,
    /// Lower and upper value of the mass that went on.
    pub went: (f64, f64),
    /// The widest open part at one place in the plan that begins here; at the root without the items that wait there.
    wide: Option<(f64, Work)>,
    /// What was taken for the same among the masses that went on through it, as a part of them.
    taken: f64,
}

#[derive(Clone)]
pub struct Node {
    /// Steps to go.
    pub r: usize,
    /// The ways to this history, one for each observation that leads here.
    pub above: Vec<Way>,
    /// All mass that has come here: its key, its atoms scaled to total 1, their total, and how often these numbers were rounded since the mass came.
    whole: Option<Box<(Key, Vec<Atom>, f64, usize)>>,
    pub entries: Vec<Entry>,
    /// The entry of an item.
    at: FxHashMap<u32, u32>,
    /// By state the entries with mass there, in ascending order; made when the policy behind an action has to be charged for the first time. And
    /// the entries that have come or have got more mass since what waits here was charged.
    held: Option<FxHashMap<u32, Vec<u32>>>,
    fresh: Vec<u32>,
    /// By entry, as `Minds::refresh` left them: whether its item is open; the ends of its part in the value of each own action, `[2 * n * e + a]`
    /// the lower ones and `[2 * n * e + n + a]` the upper ones; and at the root, for an open item, the lower ends of its part in the difference
    /// of the own actions x and b, `[n * n * e + n * x + b]`.
    open: Vec<bool>,
    ends: Vec<f64>,
    gaps: Vec<f64>,
    /// These added up over the entries, without the mass that went on: by own action `[a]` and `[n + a]` the lower and the upper ends of what is
    /// settled, `[2 * n + a]` and `[3 * n + a]` those of what is open, and at the root `[4 * n + n * x + b]` the lower ends in the differences.
    sums: Vec<Sum>,
    /// How many settled entries wait under each own action. With `Config::last` these entries themselves, and some that do not wait any more.
    settled: Vec<u32>,
    ready: Vec<Vec<u32>>,
    /// For the checks: the changes since the sums were right, and how wrong they are, by `Minds::skew`.
    #[cfg(test)]
    wrong: (usize, f64),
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

impl Node {
    /// A history without mass, for `n` own actions; at the root the differences of two of them have sums as well.
    fn new(r: usize, n: usize, root: bool, above: Vec<Way>, policy: u32) -> Node {
        Node {
            r,
            above,
            whole: None,
            entries: Vec::new(),
            at: FxHashMap::default(),
            held: None,
            fresh: Vec::new(),
            open: Vec::new(),
            ends: Vec::new(),
            gaps: Vec::new(),
            sums: vec![Sum::default(); 4 * n + if root { n * n } else { 0 }],
            settled: vec![0; n],
            ready: vec![Vec::new(); n],
            #[cfg(test)]
            wrong: (0, 0.0),
            acts: (0..n).map(|_| Act::default()).collect(),
            lo: vec![0.0; n],
            up: vec![0.0; n],
            act_lo: 0,
            act_up: 0,
            policy,
            dirty: 0,
            renew: 0,
            moved: 0,
            worst: FxHashMap::default(),
        }
    }

    /// Entry `e` has mass at these states.
    fn hold(held: &mut FxHashMap<u32, Vec<u32>>, e: u32, mass: &[(u32, f64)]) {
        for &(s, _) in mass {
            let entries = held.entry(s).or_default();
            if let Err(k) = entries.binary_search(&e) {
                entries.insert(k, e);
            }
        }
    }

    /// Adds the parts of entry `e` to the sums, or takes them out with `change`: the lower ends under the actions `lower`, the upper ones under
    /// `upper`, and at the root the ends in the differences of the actions `pairs` that these change. How many numbers were read.
    fn count(&mut self, e: usize, lower: u32, upper: u32, pairs: u32, change: fn(&mut Sum, f64) -> usize) -> usize {
        let (n, waits, open) = (self.lo.len(), !self.entries[e].passed, self.open[e]);
        let (ends, from) = (&self.ends[2 * n * e..2 * n * (e + 1)], if open { 2 * n } else { 0 });
        let mut read = 0;
        bits(lower & waits).for_each(|a| read += change(&mut self.sums[from + a], ends[a]));
        bits(upper & waits).for_each(|a| read += change(&mut self.sums[from + n + a], ends[n + a]));
        if open && !self.gaps.is_empty() {
            for (x, b) in differences(lower, upper, pairs) {
                read += change(&mut self.sums[4 * n + n * x + b], self.gaps[n * (n * e + x) + b]);
            }
        }
        read
    }

    /// The number `k` of `sums`.
    fn sum(&self, k: usize) -> f64 {
        #[cfg(test)]
        if self.wrong.1 != 0.0 && !self.sums[k].parts().is_empty() {
            return self.sums[k].value() + if matches!(k / self.lo.len(), 1 | 3) { -self.wrong.1 } else { self.wrong.1 };
        }
        self.sums[k].value()
    }

    /// The width of the settled mass that waits under own action `a`.
    fn waiting(&self, a: usize) -> f64 {
        if self.settled[a] == 0 { 0.0 } else { self.sum(self.lo.len() + a) - self.sum(a) }
    }
}

/// The differences x - b among the own actions `pairs` that change with the lower values of the actions `lower` and the upper ones of `upper`.
fn differences(lower: u32, upper: u32, pairs: u32) -> impl Iterator<Item = (usize, usize)> {
    bits(pairs).flat_map(move |x| bits(pairs & !(1 << x) & if lower >> x & 1 == 1 { u32::MAX } else { upper }).map(move |b| (x, b)))
}

/// Where an open item waits: the histories and the masses of the past; and its version when their bounds were computed.
#[derive(Clone, Default)]
struct Place {
    version: u32,
    histories: Vec<u32>,
    late: Vec<u32>,
}

#[derive(Clone)]
pub struct Tree {
    pub agent: usize,
    pub level: usize,
    /// The own steps before the decision, and the mass that waits there.
    pub past: Past,
    /// The mass that has come to the root; 1 for a search without a past.
    pub arrived: f64,
    /// By own action at the root: counts the changes of the lower policy that begins with it.
    below: Vec<u32>,
    pub nodes: Vec<Node>,
    /// With `Config::merge`: the histories by what they are.
    index: FxHashMap<Key, u32>,
    /// The names given to policies so far.
    policies: u32,
    /// The work of the last round, if it was on items alone, and how many changes of items there were before it: as long as no item has
    /// changed, nothing has for this search, and it goes on with the same work.
    again: Option<(usize, Vec<Work>)>,
    /// Another rule for the choice of the next work; none: the widest part.
    pub fall: Option<Fall>,
    places: FxHashMap<u32, Place>,
    /// With `Config::last`: the open items behind the entries with one step to go.
    last: Last,
    /// Cells that were cut, or are settled, and the histories where their mass still has to go to other entries.
    divided: Vec<(u32, Vec<u32>)>,
    /// The histories to bring up to date, by their depth: the deepest first.
    heap: BinaryHeap<(usize, u32)>,
    /// How much of `Minds::changes` the bounds have taken over.
    heard: usize,
    /// The plans of the pairs of own actions that the search has worked on, with what is open in them, and what they have to hear of.
    plans: FxHashMap<(usize, Option<usize>), Plans>,
    news: News,
    /// `[x * n + b]`: lower bounds on value(x) - value(b) at the root. The largest so far and the last one, both from the sums that are kept;
    /// the largest that was worked out afresh; and what `margin` was at that time.
    pub margin: Vec<f64>,
    pub latest: Vec<f64>,
    pub proven: Vec<f64>,
    audited: Vec<f64>,
    /// The largest that was worked out afresh less all that could be wrong about it then, but for the parts of the density that have no certificate; and what the
    /// action that was returned can lose at most, with these too (`density::surely`).
    pub sure: Vec<f64>,
    pub loss: f64,
    pub verdict: Verdict,
}

/// What one step of a search works on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Work {
    /// The settled mass that waits at a history goes on through an own action.
    Own(u32, usize),
    /// A step inside an item. With the action of the item that would hurt most here, for `Order::Threat`.
    Item(u32, usize),
    /// The mass of the entry of a history is carried one step on under an own action, for each possible action of its item.
    Flow(u32, usize, usize),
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

fn worst_of(row: &[f64]) -> f64 {
    row.iter().fold(f64::INFINITY, |m, &v| if v < m { v } else { m })
}

fn mean(row: &[f64], possible: u32) -> f64 {
    bits(possible).map(|b| row[b]).sum::<f64>() / possible.count_ones() as f64
}

fn scaled(mass: &[(u32, f64)], share: f64) -> Vec<(u32, f64)> {
    mass.iter().map(|&(s, w)| (s, w * share)).collect()
}

/// The sum of two masses, each sorted by state. `added` counts.
fn merged(x: Vec<(u32, f64)>, y: Vec<(u32, f64)>, added: &mut u64) -> Vec<(u32, f64)> {
    let mut all = x;
    all.extend(y);
    all.sort_by_key(|v| v.0);
    *added += all.chunk_by(|x, y| x.0 == y.0).map(in_a_sum).sum::<u64>();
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

    fn sprout(&mut self, agent: usize, level: usize, steps: Vec<(usize, u32)>) -> Tree {
        let n = self.side[agent].n;
        let mut t = Tree {
            agent,
            level,
            past: Past::new(steps, n),
            arrived: 0.0,
            below: vec![0; n],
            nodes: Vec::new(),
            index: FxHashMap::default(),
            policies: 0,
            again: None,
            fall: None,
            places: FxHashMap::default(),
            last: Last::default(),
            divided: Vec::new(),
            heap: BinaryHeap::new(),
            heard: self.changes.len(),
            plans: FxHashMap::default(),
            news: News::default(),
            margin: vec![f64::NEG_INFINITY; n * n],
            latest: vec![f64::NEG_INFINITY; n * n],
            proven: vec![f64::NEG_INFINITY; n * n],
            audited: vec![f64::NEG_INFINITY; n * n],
            sure: vec![f64::NEG_INFINITY; n * n],
            loss: f64::INFINITY,
            verdict: Verdict { possible: (1 << n) - 1, certain: 0 },
        };
        // Every search adds up its masses from the start.
        self.guards.came = if agent == 0 { 0 } else { self.guards.came };
        self.new_node(&mut t, self.horizon, Vec::new());
        self.counts.nodes[level] += 1;
        t
    }

    /// How much a search holds: histories, entries, atoms of their masses, atoms of the keys, returns of the lower policy.
    pub fn sizes(t: &Tree) -> [usize; 5] {
        let sum = |f: &dyn Fn(&Node) -> usize| t.nodes.iter().map(f).sum();
        [
            t.nodes.len(),
            sum(&|n| n.entries.len()),
            sum(&|n| n.entries.iter().map(|e| e.mass.len()).sum()),
            sum(&|n| n.whole.as_ref().map_or(0, |w| w.1.len())),
            sum(&|n| n.worst.len() + n.acts.iter().map(|a| a.returns.values().map(|x| 1 + x.parts.len()).sum::<usize>()).sum::<usize>()),
        ]
    }

    // ------------------------------------------------------------ the tree

    fn new_node(&mut self, t: &mut Tree, r: usize, above: Vec<Way>) -> u32 {
        let n = self.side[t.agent].n;
        t.policies += 1;
        t.nodes.push(Node::new(r, n, t.nodes.is_empty(), above, t.policies));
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
            self.counts.added[t.level] += (parts.len() * mass.len()) as u64;
            return parts.iter().try_for_each(|&(part, share)| self.arrive(t, n, part, scaled(&mass, share)));
        }
        self.guards.comes(1 + mass.len());
        let Item { done, version, level, .. } = self.items[item as usize];
        let side = &mut self.side[t.agent];
        let (own, others) = (side.n, side.others);
        let node = &mut t.nodes[n as usize];
        let (mut up, mut lo) = (vec![0.0; own * others], vec![0.0; own * others]);
        // With `Config::last`: a reward of 0 is not multiplied.
        let (mut zeros, only_paying) = (0, node.r == 1 && self.config.last);
        for &(s, w) in &mass {
            if level == 0 {
                // Its later actions are drawn from the same law, so the tables of that law hold.
                let known = side.known(node.r, s);
                for k in 0..own * others {
                    up[k] += w * known.1[k / others];
                    lo[k] += w * known.0[k / others];
                }
                zeros += if only_paying { known.0.iter().filter(|&&v| v == 0.0).count() * others } else { 0 };
                continue;
            }
            let pair = side.pair(node.r, s);
            for k in 0..own * others {
                up[k] += w * pair.up[k];
                lo[k] += w * pair.lo[k];
            }
            zeros += if only_paying { pair.lo.iter().filter(|&&v| v == 0.0).count() } else { 0 };
        }
        self.counts.lookups[t.level] += (mass.len() * own * others * if node.r == 1 { 1 } else { 2 } - zeros) as u64;
        let there = node.at.get(&item).copied().filter(|&e| node.entries[e as usize].passed == 0);
        let opened = (0..own).filter(|&a| node.acts[a].opened).fold(0, |m, a| m | 1 << a);
        if opened != 0 {
            // Under an opened action the lower end belongs to the policy below it, not to the table.
            let e = there.unwrap_or(node.entries.len() as u32);
            node.fresh.push(e);
            node.renew |= opened;
            if let Some(held) = &mut node.held {
                self.counts.reads[t.level] += mass.len() as u64;
                Node::hold(held, e, &mass);
            }
        }
        match there {
            Some(e) => {
                let entry = &mut node.entries[e as usize];
                self.counts.reads[t.level] += entry.mass.len() as u64;
                entry.mass = merged(std::mem::take(&mut entry.mass), mass, &mut self.counts.added[t.level]);
                if !entry.flows.is_empty() {
                    // The mass is another one now.
                    entry.up = std::mem::take(&mut entry.alone);
                    entry.flows.clear();
                }
                entry.up.iter_mut().zip(&up).for_each(|(v, d)| *v += d);
                entry.lo.iter_mut().zip(&lo).for_each(|(v, d)| *v += d);
                self.refresh(t, n, e as usize, (1 << own) - 1, (1 << own) - 1);
            }
            None => {
                node.at.insert(item, node.entries.len() as u32);
                self.enter(t, n, Entry { item, mass, passed: 0, up: up.into(), lo: lo.into(), flows: Vec::new(), alone: Box::default() });
                if !done {
                    t.places.entry(item).or_insert_with(|| Place { version, ..Place::default() }).histories.push(n);
                }
            }
        }
        Self::mark(t, n, (1 << own) - 1);
        Ok(())
    }

    /// A new entry of a history.
    fn enter(&mut self, t: &mut Tree, n: u32, entry: Entry) {
        let own = self.side[t.agent].n;
        let node = &mut t.nodes[n as usize];
        let open = !self.items[entry.item as usize].done;
        node.entries.push(entry);
        node.open.push(open);
        node.ends.resize(2 * own * node.entries.len(), 0.0);
        if n == 0 {
            node.gaps.resize(own * own * node.entries.len(), 0.0);
        }
        if !open {
            node.settled.iter_mut().for_each(|s| *s += 1);
            node.ready.iter_mut().filter(|_| self.config.last).for_each(|ready| ready.push(node.entries.len() as u32 - 1));
        }
        // It has no part in the sums yet.
        self.recount(t, n, t.nodes[n as usize].entries.len() - 1, (1 << own) - 1, (1 << own) - 1, 0);
    }

    /// The lower bounds of an entry under the own actions `lower` and the upper ones under `upper` have changed, or its item, and then all of
    /// them are named: its part in the values, and in their differences at the root.
    fn refresh(&mut self, t: &mut Tree, n: u32, e: usize, lower: u32, upper: u32) {
        let read = t.nodes[n as usize].count(e, lower, upper, t.verdict.possible, Sum::take);
        self.recount(t, n, e, lower, upper, read);
    }

    /// The same for an entry whose old part is taken out of the sums, for which `read` numbers were read.
    fn recount(&mut self, t: &mut Tree, n: u32, e: usize, lower: u32, upper: u32, mut read: usize) {
        let (own, others, pairs) = (self.side[t.agent].n, self.side[t.agent].others, t.verdict.possible);
        let node = &mut t.nodes[n as usize];
        let entry = &node.entries[e];
        let item = &self.items[entry.item as usize];
        let actions = item.possible.count_ones() as usize;
        t.news.stirred.push(entry.item);
        if item.done && std::mem::replace(&mut node.open[e], false) {
            node.settled.iter_mut().for_each(|s| *s += 1);
            node.ready.iter_mut().filter(|_| self.config.last).for_each(|ready| ready.push(e as u32));
        }
        let ends = &mut node.ends[2 * own * e..2 * own * (e + 1)];
        for a in bits(lower) {
            let row = &entry.lo[a * others..(a + 1) * others];
            ends[a] = if item.done { mean(row, item.possible) } else { extremes(|k| row[k], item).0 };
        }
        for a in bits(upper) {
            let row = &entry.up[a * others..(a + 1) * others];
            ends[own + a] = if item.done { mean(row, item.possible) } else { extremes(|k| row[k], item).1 };
        }
        read += (lower.count_ones() + upper.count_ones()) as usize * actions;
        if n == 0 && !item.done {
            // An item that is not settled plays by one law, the same whatever the agent does, so it is charged with the worst of its possible
            // actions for the difference, not for each value alone.
            for (x, b) in differences(lower, upper, pairs) {
                let (l, u) = (&entry.lo[x * others..(x + 1) * others], &entry.up[b * others..(b + 1) * others]);
                node.gaps[own * (own * e + x) + b] = extremes(|k| l[k] - u[k], item).0;
                read += 2 * actions;
            }
        }
        read += node.count(e, lower, upper, pairs, Sum::add);
        if item.done {
            t.news.gained.push(n);
        }
        #[cfg(test)]
        (node.wrong = if node.wrong.0 > node.entries.len() + 8 { (0, 0.0) } else { (node.wrong.0 + 1, node.wrong.1 + self.skew * self.largest[t.agent]) });
        self.counts.reads[t.level] += read as u64;
    }

    /// The settled mass that waits at history `n` goes on through own action `a`.
    pub fn push(&mut self, t: &mut Tree, n: u32, a: usize) -> Result<(), Error> {
        assert!(t.nodes[n as usize].r > 0, "Nothing follows the last step");
        let own = self.side[t.agent].n;
        // (own observation, item, state, weight)
        let mut flat: Vec<(u32, u32, u32, f64)> = Vec::new();
        let (mut reward, mut paid) = (0.0, 0);
        let mut moved: Vec<usize> = Vec::new();
        let node = &t.nodes[n as usize];
        let ready: Vec<u32> = if self.config.last { node.ready[a].clone() } else { (0..node.entries.len() as u32).collect() };
        for e in ready.iter().map(|&e| e as usize) {
            let entry = &t.nodes[n as usize].entries[e];
            let item = &self.items[entry.item as usize];
            if entry.passed >> a & 1 == 1 || !item.done {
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
                    paid += 1;
                    self.counts.added[t.level] += (event.reward != 0.0) as u64;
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
            moved.push(e);
        }
        self.guards.adds(flat.len().max(paid));
        self.guards.comes(1);
        flat.sort_by_key(|x| (x.0, x.1, x.2));
        for behind in flat.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
            self.meet(behind[0].1)?;
        }
        // The cap may have been reached up to here, and then nothing has happened to the search. From here on nothing can fail.
        let mut read = ready.len();
        t.nodes[n as usize].ready[a].clear();
        for e in moved {
            if t.nodes[n as usize].open[e] {
                // Settled a moment ago, by what this step has opened.
                self.refresh(t, n, e, (1 << own) - 1, (1 << own) - 1);
            }
            let node = &mut t.nodes[n as usize];
            read += node.count(e, 1 << a, 1 << a, 0, Sum::take);
            node.entries[e].passed |= 1 << a;
            node.settled[a] -= 1;
        }
        self.counts.reads[t.level] += read as u64;
        t.news.gained.push(n);
        t.news.turned.push(n);
        // With `Config::last`: (observations that led to one history and get the same mass, this mass).
        let mut alike: Vec<(Vec<(u32, f64)>, Arriving)> = Vec::new();
        for behind in flat.chunk_by(|x, y| x.0 == y.0) {
            let mut arriving: Arriving = Vec::new();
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
            if !self.config.last {
                self.deliver(t, n, a, &[(behind[0].0, 0.0)], arriving)?;
                continue;
            }
            match self.like(t, n, a, behind[0].0, &arriving, &alike) {
                Some((k, more)) => alike[k].0.push((behind[0].0, more)),
                None => alike.push((vec![(behind[0].0, 0.0)], arriving)),
            }
        }
        for (observations, arriving) in alike {
            self.deliver(t, n, a, &observations, arriving)?;
        }
        let node = &mut t.nodes[n as usize];
        // What was taken for the same this time comes on top of what was before.
        let new = compound(std::mem::take(&mut self.guards.sign_off), std::mem::take(&mut self.guards.mass_off));
        node.acts[a].taken = compound(node.acts[a].taken, new);
        self.guards.masses_taken = max(self.guards.masses_taken, node.acts[a].taken);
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

    /// Which of these masses is the one that comes with observation `o` as well, up to the scales of the ways, if both lead to the same history;
    /// and how much more comes with `o`, in the scale of this history.
    fn like(&mut self, t: &Tree, n: u32, a: usize, o: u32, arriving: &Arriving, alike: &[(Vec<(u32, f64)>, Arriving)]) -> Option<(usize, f64)> {
        let way = |o: u32| t.nodes[n as usize].acts[a].kids.iter().find(|k| k.0 == o);
        let &(_, old, factor) = way(o)?;
        let atoms = |mass: &Arriving, factor: f64| -> Vec<Atom> { mass.iter().flat_map(|(x, mass)| mass.iter().map(move |&(s, w)| (s, *x, w / factor))).collect() };
        let here = atoms(arriving, factor);
        for (k, (observations, mass)) in alike.iter().enumerate() {
            let Some(there) = way(observations[0].0).filter(|there| there.1 == old).map(|there| atoms(mass, there.2)) else { continue };
            self.counts.reads[t.level] += here.len() as u64;
            self.counts.scaled[t.level] += (here.len() + there.len()) as u64;
            let total: f64 = there.iter().map(|x| x.2).sum();
            let far: f64 = here.iter().zip(&there).map(|(x, y)| (x.2 - y.2).abs()).sum();
            if here.len() == there.len() && here.iter().zip(&there).all(|(x, y)| (x.0, x.1) == (y.0, y.1)) && far <= 0.5 * SAME * total && self.guards.signs.says(true, far / total, String::new) {
                let (far, total) = (above(here.iter().zip(&there).map(|(x, y)| apart(x.2, y.2))), below(there.iter().map(|x| x.2)));
                self.guards.sign_off = max(self.guards.sign_off, rescaled(far, total));
                self.guards.signs.work += 3 * here.len() as u64;
                self.guards.comes(8);
                return Some((k, here.iter().zip(&there).map(|(x, y)| x.2 - y.2).sum()));
            }
        }
        None
    }

    /// New mass, by item, comes to the history behind own action `a` at history `n` and the first of these observations, and the same to the others
    /// among them, which lead to the same history: each with how much more it is there. If all mass is then that of a history known already, up
    /// to a factor, the ways lead to that one from now on.
    fn deliver(&mut self, t: &mut Tree, n: u32, a: usize, observations: &[(u32, f64)], mut arriving: Arriving) -> Result<(), Error> {
        let o = observations[0].0;
        let way = t.nodes[n as usize].acts[a].kids.iter().position(|k| k.0 == o);
        let (old, factor) = way.map_or((None, 1.0), |k| (Some(t.nodes[n as usize].acts[a].kids[k].1), t.nodes[n as usize].acts[a].kids[k].2));
        arriving.iter_mut().flat_map(|x| x.1.iter_mut()).for_each(|x| x.1 /= factor);
        self.counts.scaled[t.level] += if factor != 1.0 { arriving.iter().map(|x| x.1.len()).sum::<usize>() as u64 } else { 0 };
        let place = |t: &Tree, o: u32| t.nodes[n as usize].acts[a].kids.iter().position(|k| k.0 == o).expect("a way");
        let mut whole = None;
        let last = self.config.last && t.nodes[n as usize].r == 2;
        if last {
            arriving = self.by_actions(t, arriving)?;
        }
        if self.config.merge {
            // All mass there is gathered again; what arrives was counted with its products.
            let mut atoms: Vec<Atom> = arriving.iter().flat_map(|(item, mass)| mass.iter().map(|&(s, w)| (s, *item, w))).collect();
            if last {
                atoms.extend(old.map_or(Ok(Vec::new()), |kid| self.all_there(t, kid))?);
            } else {
                self.counts.reads[t.level] += old.map_or(0, |kid| t.nodes[kid as usize].entries.iter().map(|e| e.mass.len() as u64).sum());
                atoms.extend(old.iter().flat_map(|&kid| t.nodes[kid as usize].entries.iter()).flat_map(|e| e.mass.iter().map(|&(s, w)| (s, e.item, w))));
            }
            let total: f64 = atoms.iter().map(|x| x.2).sum();
            // With `Config::last` the list is made from the one before, and else from the masses themselves.
            let before = old.filter(|_| last).and_then(|kid| t.nodes[kid as usize].whole.as_ref()).map_or(0, |whole| whole.3);
            let rounded = before + 2 * (atoms.len() + self.guards.nested) + 4;
            let flat = self.gathered(t.level, atoms).0;
            let key: Key = (t.nodes[n as usize].r - 1, flat.iter().map(|&(s, m, w)| (m, s, quantized(w))).collect());
            if let Some(&known) = t.index.get(&key) {
                let there = t.nodes[known as usize].whole.as_ref().expect("a history in the index");
                let off = || there.1.iter().zip(&flat).map(|(x, y)| (x.2 - y.2).abs()).sum::<f64>();
                if same(&there.1, &flat) && self.guards.masses.says(true, off(), String::new) {
                    self.guards.mass_off = max(self.guards.mass_off, above(there.1.iter().zip(&flat).map(|(x, y)| apart(x.2, y.2))));
                    self.guards.masses.work += 2 * flat.len() as u64;
                    self.guards.comes(2 * (there.3 + rounded) + 8);
                    let there = there.2;
                    for &(o, more) in observations {
                        let kids = &mut t.nodes[n as usize].acts[a].kids;
                        let way = kids.iter().position(|k| k.0 == o);
                        let new = (o, known, way.map_or(1.0, |k| kids[k].2) * (total + more) / there);
                        let k = way.unwrap_or(kids.len());
                        match way {
                            Some(k) => kids[k] = new,
                            None => kids.push(new),
                        }
                        if old == Some(known) {
                            continue;
                        }
                        t.nodes[known as usize].above.push((n, a, k));
                        if let Some(old) = old {
                            self.leave(t, old, (n, a, k));
                        }
                        // Another policy than before is used there.
                        t.policies += 1;
                        let node = &mut t.nodes[n as usize];
                        node.acts[a].changed = t.policies;
                        node.renew |= 1 << a;
                        node.moved |= 1 << a;
                    }
                    return Ok(());
                }
            }
            for &(o, more) in &observations[1..] {
                let k = place(t, o);
                t.nodes[n as usize].acts[a].kids[k].2 *= 1.0 + more / total;
            }
            self.guards.comes(8);
            whole = Some(Box::new((key, flat, total, rounded)));
        }
        let kid = match old {
            // The mass comes by some of several ways: these lead to a history of their own from now on.
            Some(kid) if t.nodes[kid as usize].above.len() > observations.len() => {
                let copy = self.split(t, kid, (n, a, way.unwrap()));
                for &(o, _) in &observations[1..] {
                    let from = (n, a, place(t, o));
                    t.nodes[n as usize].acts[a].kids[from.2].1 = copy;
                    t.nodes[copy as usize].above.push(from);
                    self.leave(t, kid, from);
                }
                copy
            }
            Some(kid) => kid,
            None => {
                let kid = self.new_node(t, t.nodes[n as usize].r - 1, vec![(n, a, t.nodes[n as usize].acts[a].kids.len())]);
                t.nodes[n as usize].acts[a].kids.push((o, kid, 1.0));
                kid
            }
        };
        self.counts.nodes[t.level] += (t.nodes[kid as usize].entries.is_empty() || old.is_some_and(|x| x != kid)) as u64;
        self.bring(t, kid, arriving)?;
        if let Some(whole) = whole {
            Self::forget(t, kid);
            t.index.entry(whole.0.clone()).or_insert(kid);
            t.nodes[kid as usize].whole = Some(whole);
        }
        Ok(())
    }

    /// New mass, by item, at a history.
    fn bring(&mut self, t: &mut Tree, n: u32, arriving: Vec<(u32, Vec<(u32, f64)>)>) -> Result<(), Error> {
        if self.is_last(t, n) {
            return self.arrive_last(t, n, arriving, Default::default());
        }
        arriving.into_iter().try_for_each(|(item, mass)| self.arrive(t, n, item, mass))
    }

    /// A copy of history `n` for the way `from`.
    fn split(&mut self, t: &mut Tree, n: u32, from: Way) -> u32 {
        let copy = t.nodes.len() as u32;
        let mut node = t.nodes[n as usize].clone();
        (node.above, node.whole, node.dirty, node.held) = (vec![from], None, 0, None);
        for (a, act) in node.acts.iter().enumerate() {
            act.kids.iter().enumerate().for_each(|(k, x)| t.nodes[x.1 as usize].above.push((copy, a, k)));
        }
        for entry in &node.entries {
            if let Some(place) = t.places.get_mut(&entry.item) {
                place.histories.push(copy);
            }
        }
        self.counts.reads[t.level] += node.entries.iter().map(|e| 1 + e.mass.len()).sum::<usize>() as u64 + node.worst.len() as u64;
        self.counts.reads[t.level] += node.acts.iter().map(|act| act.kids.len() + act.returns.values().map(|x| x.parts.len()).sum::<usize>()).sum::<usize>() as u64;
        self.counts.reads[t.level] += t.last.split(n, copy) as u64;
        t.nodes.push(node);
        t.nodes[from.0 as usize].acts[from.1].kids[from.2].1 = copy;
        self.leave(t, n, from);
        copy
    }

    /// One way to history `n` is gone. Without any the history is gone as well, and so are the ways that go on from it.
    fn leave(&mut self, t: &mut Tree, n: u32, from: Way) {
        t.news.turned.push(n);
        let above = &mut t.nodes[n as usize].above;
        above.swap_remove(above.iter().position(|x| *x == from).expect("a way to this history"));
        if !above.is_empty() {
            return;
        }
        Self::forget(t, n);
        t.last.leave(n);
        // Nothing of it is kept but its place in the list: a search leaves more histories than it holds.
        let gone = Node::new(t.nodes[n as usize].r, 0, false, Vec::new(), 0);
        let node = std::mem::replace(&mut t.nodes[n as usize], gone);
        self.counts.reads[t.level] += (node.entries.len() + node.acts.iter().map(|act| act.kids.len()).sum::<usize>()) as u64;
        t.news.stirred.extend(node.entries.iter().zip(&node.open).filter(|e| *e.1).map(|e| e.0.item));
        for (a, act) in node.acts.iter().enumerate() {
            act.kids.iter().enumerate().for_each(|(k, x)| self.leave(t, x.1, (n, a, k)));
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
        let (key, changed) = ((s, b as u8), t.nodes[n as usize].acts[a].changed);
        let known = t.nodes[n as usize].acts[a].returns.get(&key);
        if let Some(known) = known.filter(|known| known.at == changed) {
            return known.value;
        }
        let event = self.side[t.agent].event(s, a, b);
        let before = known.map(|known| (known.value.to_bits(), known.since));
        let mut parts = match known {
            Some(known) => known.parts.clone(),
            None => {
                let mut parts: Vec<(u32, u32, f64)> = Vec::new();
                for x in event.next.iter() {
                    for &(o, _) in x.own.iter() {
                        let kids = &t.nodes[n as usize].acts[a].kids;
                        self.counts.reads[t.level] += kids.len() as u64;
                        let k = match kids.iter().position(|k| k.0 == o) {
                            Some(k) => k as u32,
                            None => self.blind(t, n, a, o, x.to),
                        };
                        if !parts.iter().any(|p| p.0 == k) {
                            parts.push((k, 0, 0.0));
                        }
                    }
                }
                parts.into()
            }
        };
        self.counts.reads[t.level] += 2 * parts.len() as u64;
        for part in parts.iter_mut() {
            let (o, kid, _) = t.nodes[n as usize].acts[a].kids[part.0 as usize];
            let policy = t.nodes[kid as usize].policy;
            if part.1 == policy {
                continue;
            }
            let mut value = 0.0;
            for x in event.next.iter() {
                for &(_, p) in x.own.iter().filter(|y| y.0 == o) {
                    value += x.p * p * self.worst(t, kid, x.to);
                    self.counts.vectors[t.level] += 1;
                }
            }
            (part.1, part.2) = (policy, value);
        }
        let value = event.reward + self.gamma * parts.iter().map(|p| p.2).sum::<f64>();
        self.counts.added[t.level] += (event.reward != 0.0) as u64;
        // A history that only waiting mass can reach may just have been made.
        let since = before.filter(|before| before.0 == value.to_bits()).map_or(changed, |before| before.1);
        t.nodes[n as usize].acts[a].returns.insert(key, Return { value, at: changed, since, parts });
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
        self.counts.reads[t.level] += self.side[t.agent].others as u64;
        t.nodes[n as usize].worst.insert(s, (policy, least));
        least
    }

    /// An observation that only waiting mass can cause: what the agent does after it is fixed once for the history. Here it is the action
    /// whose repetition is best for the first state that asks. Its place among the histories behind `a`.
    fn blind(&mut self, t: &mut Tree, n: u32, a: usize, o: u32, s: u32) -> u32 {
        let r = t.nodes[n as usize].r - 1;
        let kid = self.new_node(t, r, vec![(n, a, t.nodes[n as usize].acts[a].kids.len())]);
        let side = &mut self.side[t.agent];
        let others = side.others;
        t.nodes[kid as usize].act_lo = argmax(side.pair(r, s).lo.chunks_exact(others).map(worst_of)).unwrap();
        let kids = &mut t.nodes[n as usize].acts[a].kids;
        kids.push((o, kid, 1.0));
        kids.len() as u32 - 1
    }

    /// Brings every interval, the root's margins and the verdict up to date.
    pub fn settle(&mut self, t: &mut Tree) -> Result<(), Error> {
        self.hear_changes(t);
        // The mass of items that waits at steps of the past goes on as soon as they are settled.
        while self.regroup(t)? || self.replace(t)? || self.go_on(t)? {
            self.hear_changes(t);
        }
        self.bring_up(t);
        Ok(())
    }

    /// The same without the mass of the past that can go on by now. Nothing in it can fail, so it also ends a search that was given up.
    pub fn catch_up(&mut self, t: &mut Tree) {
        self.hear_changes(t);
        self.bring_up(t);
    }

    /// What has changed about the items that wait here.
    fn hear_changes(&mut self, t: &mut Tree) {
        let news = &self.changes[t.heard..];
        if news.is_empty() {
            return;
        }
        t.heard = self.changes.len();
        self.counts.reads[t.level] += (news.len().min(t.places.len()) + t.last.hear(news, &self.items)) as u64;
        let mut items: Vec<u32> = if news.len() < t.places.len() { news.iter().copied().filter(|x| t.places.contains_key(x)).collect() } else { t.places.keys().copied().collect() };
        items.sort_unstable();
        items.dedup();
        let all = (1 << self.side[t.agent].n) - 1;
        for x in items {
            let Item { version, done, .. } = self.items[x as usize];
            if t.places[&x].version == version {
                continue;
            }
            let mut place = t.places.remove(&x).unwrap();
            place.version = version;
            self.counts.reads[t.level] += (place.histories.len() + place.late.len()) as u64;
            // Histories that are gone and mass that went on are left out from now on.
            place.histories.retain(|&n| t.nodes[n as usize].at.contains_key(&x));
            place.late.retain(|&k| t.past.late(k).is_some());
            for &n in &place.histories {
                self.refresh(t, n, t.nodes[n as usize].at[&x] as usize, all, all);
                Self::mark(t, n, all);
                if self.is_last(t, n) {
                    // The plans keep how much is open there as one number.
                    t.news.gained.push(n);
                }
            }
            for &k in &place.late {
                self.measure(t, k);
                Self::mark(t, 0, all);
            }
            if self.items[x as usize].parts.is_some() {
                t.divided.push((x, place.histories));
            } else if !done {
                t.places.insert(x, place);
            } else if self.config.last {
                // It joins the others that are settled on the same actions.
                place.histories.retain(|&n| self.is_last(t, n));
                t.divided.push((x, place.histories));
            }
        }
    }

    /// The mass of a cell that was cut becomes the mass of its parts, wherever it waits in the look-ahead, and that of one that is settled where one
    /// step is left the mass of all that do the same. False if there is none.
    fn replace(&mut self, t: &mut Tree) -> Result<bool, Error> {
        let Some(&(x, _)) = t.divided.last() else { return Ok(false) };
        self.meet_parts(x)?;
        // From here on nothing can fail.
        for n in t.divided.pop().unwrap().1 {
            if let Some(mass) = self.empty(t, n, x) {
                self.bring(t, n, vec![(x, mass)])?;
            }
        }
        Ok(true)
    }

    /// Takes the mass of an item that has not gone on away from a history.
    fn empty(&mut self, t: &mut Tree, n: u32, x: u32) -> Option<Vec<(u32, f64)>> {
        let (all, node) = ((1 << self.side[t.agent].n) - 1, &mut t.nodes[n as usize]);
        let e = node.at.remove(&x)? as usize;
        let read = node.count(e, all, all, t.verdict.possible, Sum::take);
        if !std::mem::replace(&mut node.open[e], false) {
            node.settled.iter_mut().for_each(|s| *s -= 1);
        }
        // It is nowhere any more.
        let entry = &mut node.entries[e];
        entry.passed = u32::MAX;
        entry.lo.iter_mut().chain(entry.up.iter_mut()).for_each(|v| *v = 0.0);
        self.counts.reads[t.level] += read as u64;
        Some(std::mem::take(&mut entry.mass))
    }

    /// Nothing is left to be done by the sums that are kept. Those over the past may be wrong by rounding and are added up anew, and the
    /// intervals and the actions of the lower policy at every history are worked out once more.
    fn anew(&mut self, t: &mut Tree) {
        let all = (1 << self.side[t.agent].n) - 1;
        #[cfg(test)]
        let skew = std::mem::take(&mut self.skew);
        for n in 0..t.nodes.len() as u32 {
            #[cfg(test)]
            (t.nodes[n as usize].wrong = (0, 0.0));
            if n == 0 || !t.nodes[n as usize].entries.is_empty() {
                Self::mark(t, n, all);
            }
        }
        self.counts.reads[t.level] += t.past.add_all() as u64;
        self.bring_up(t);
        #[cfg(test)]
        (self.skew = skew);
    }

    fn bring_up(&mut self, t: &mut Tree) {
        let own = self.side[t.agent].n;
        let mut changed = 0;
        while let Some((_, n)) = t.heap.pop() {
            let node = &mut t.nodes[n as usize];
            if node.acts.is_empty() {
                // It was left since.
                continue;
            }
            let (dirty, renew, moved) = (std::mem::take(&mut node.dirty), std::mem::take(&mut node.renew), std::mem::take(&mut node.moved));
            if n == 0 {
                bits(moved).for_each(|a| t.below[a] += 1);
            }
            for a in bits(renew) {
                self.renew(t, n, a);
            }
            t.nodes[n as usize].fresh.clear();
            for a in bits(dirty) {
                self.evaluate(t, n, a);
            }
            let node = &mut t.nodes[n as usize];
            let (before, up) = (node.act_lo, node.act_up);
            node.act_up = argmax(node.up.iter().copied()).unwrap();
            if node.act_up != up && n > 0 {
                t.news.turned.push(n);
            }
            let best = argmax(node.lo.iter().copied()).unwrap();
            if node.lo[best] > node.lo[before] {
                node.act_lo = best;
            }
            self.counts.reads[t.level] += 2 * own as u64;
            let other_policy = node.act_lo != before || moved >> node.act_lo & 1 == 1;
            if other_policy {
                t.policies += 1;
                node.policy = t.policies;
            }
            if n == 0 {
                changed = dirty;
                continue;
            }
            self.counts.reads[t.level] += node.above.len() as u64;
            for (parent, by, _) in node.above.clone() {
                if other_policy {
                    let up = &mut t.nodes[parent as usize];
                    up.acts[by].changed = t.policies;
                    up.renew |= 1 << by;
                    up.moved |= 1 << by;
                }
                Self::mark(t, parent, 1 << by);
            }
        }
        if t.news.long() {
            // The plans are laid out again when they are needed.
            (t.news, t.plans) = Default::default();
        }
        if changed != 0 {
            t.past.touch(changed);
            if !Self::waits(t) {
                self.margins(t, &differences(changed, changed, t.verdict.possible).collect::<Vec<_>>());
                self.conclude(t, &differences(u32::MAX, u32::MAX, t.verdict.possible).collect::<Vec<_>>());
            }
        }
    }

    /// What waits under the opened action `a` is charged with the policy that is used now. The policy's return depends on the state and on the
    /// other's action alone, and most returns stay what they were when the policy changes somewhere below: only the masses at a state with
    /// another return are charged again, and those that have come since.
    fn renew(&mut self, t: &mut Tree, n: u32, a: usize) {
        let others = self.side[t.agent].others;
        let node = &mut t.nodes[n as usize];
        let changed = node.acts[a].changed;
        let charged = node.acts[a].charged.replace(changed);
        let mut read = node.fresh.len();
        // (entry, the other's actions with another return)
        let mut which: Vec<(u32, u32)> = node.fresh.iter().map(|&e| (e, u32::MAX)).collect();
        if charged != Some(changed) {
            let held = node.held.take().unwrap_or_else(|| {
                let mut held = FxHashMap::default();
                node.entries.iter().enumerate().for_each(|(e, entry)| Node::hold(&mut held, e as u32, &entry.mass));
                read += node.entries.iter().map(|entry| entry.mass.len()).sum::<usize>();
                held
            });
            // What the agent does behind an observation that only waiting mass can cause is fixed for the first state that asks, so the returns are
            // asked for in the order of the entries: (entry, the other's action, state).
            let mut asks: Vec<(u32, usize, u32)> = Vec::new();
            for (&s, entries) in &held {
                let mut asked = 0;
                for &e in entries {
                    let entry = &node.entries[e as usize];
                    let possible = if entry.passed >> a & 1 == 1 { 0 } else { self.items[entry.item as usize].possible };
                    read += 1;
                    asks.extend(bits(possible & !asked).map(|b| (e, b, s)));
                    asked |= possible;
                    if asked == (1 << others) - 1 {
                        break;
                    }
                }
            }
            asks.sort_unstable();
            let mut other: Vec<(u32, u32)> = Vec::new();
            for (_, b, s) in asks {
                self.returns(t, n, a, s, b);
                read += 1;
                if charged.is_none_or(|at| t.nodes[n as usize].acts[a].returns[&(s, b as u8)].since > at) {
                    match other.iter_mut().find(|x| x.0 == s) {
                        Some(x) => x.1 |= 1 << b,
                        None => other.push((s, 1 << b)),
                    }
                }
            }
            for (s, actions) in other {
                read += held[&s].len();
                which.extend(held[&s].iter().map(|&e| (e, actions)));
            }
            t.nodes[n as usize].held = Some(held);
        }
        which.sort_unstable();
        for same in which.chunk_by(|x, y| x.0 == y.0) {
            let (e, actions) = (same[0].0 as usize, same.iter().fold(0, |m, x| m | x.1));
            let entry = &mut t.nodes[n as usize].entries[e];
            if entry.passed >> a & 1 == 1 {
                continue;
            }
            let (possible, mut stays) = (self.items[entry.item as usize].possible, true);
            let mass = std::mem::take(&mut entry.mass);
            self.guards.adds(mass.len());
            for b in bits(possible & actions) {
                let mut sum = 0.0;
                for &(s, w) in &mass {
                    sum += w * self.returns(t, n, a, s, b);
                }
                let old = std::mem::replace(&mut t.nodes[n as usize].entries[e].lo[a * others + b], sum);
                stays &= old.to_bits() == sum.to_bits();
                read += 1;
                self.counts.lookups[t.level] += mass.len() as u64;
            }
            t.nodes[n as usize].entries[e].mass = mass;
            if !stays {
                self.refresh(t, n, e, 1 << a, 0);
            }
        }
        self.counts.reads[t.level] += read as u64;
    }

    /// The interval of own action `a` at history `n`. At the root it does not hold what waits in the past.
    fn evaluate(&mut self, t: &mut Tree, n: u32, a: usize) {
        let (gamma, own, others) = (self.gamma, self.side[t.agent].n, self.side[t.agent].others);
        if self.config.joint {
            let (rows, read) = self.together(t, n, a, &|kid| t.nodes[kid as usize].up.clone());
            self.counts.reads[t.level] += read as u64;
            for (e, row) in rows {
                t.nodes[n as usize].entries[e].up[a * others..(a + 1) * others].copy_from_slice(&row);
                self.refresh(t, n, e, 0, 1 << a);
            }
        }
        let act = &t.nodes[n as usize].acts[a];
        let mut went = (act.reward, act.reward);
        for &(_, kid, factor) in &act.kids {
            let kid = &t.nodes[kid as usize];
            went.0 += gamma * factor * kid.lo[kid.act_lo];
            went.1 += gamma * factor * kid.up[kid.act_up];
        }
        self.counts.reads[t.level] += 3 * act.kids.len() as u64;
        let node = &mut t.nodes[n as usize];
        self.counts.reads[t.level] += (0..4).map(|k| node.sums[k * own + a].parts().len() as u64).sum::<u64>();
        node.acts[a].went = went;
        (node.lo[a], node.up[a]) = (went.0 + node.sum(a) + node.sum(2 * own + a), went.1 + node.sum(own + a) + node.sum(3 * own + a));
        if self.config.single {
            self.widest_below(t, n, a);
        }
    }

    /// The lower bounds on the differences of these pairs of actions at the root, from the sums that are kept. What waits in the past must have
    /// been weighed for the pair.
    fn margins(&mut self, t: &mut Tree, pairs: &[(usize, usize)]) {
        let (n, node) = (self.side[t.agent].n, &t.nodes[0]);
        for &(x, b) in pairs {
            self.counts.reads[t.level] += 3 + [x, n + b, 4 * n + n * x + b].iter().map(|&k| node.sums[k].parts().len() as u64).sum::<u64>();
            let margin = node.acts[x].went.0 - node.acts[b].went.1 + node.sum(x) - node.sum(n + b) + node.sum(4 * n + n * x + b) + t.past.part(x, b);
            t.latest[x * n + b] = margin;
            t.margin[x * n + b] = max(t.margin[x * n + b], margin);
        }
    }

    /// The verdict. It rests on margins that were worked out afresh from the masses, once for every threshold that a margin kept from round to
    /// round has passed; if the new one does not pass it, the search goes on. `pairs`: those whose margins are up to date.
    fn conclude(&mut self, t: &mut Tree, pairs: &[(usize, usize)]) {
        let n = self.side[t.agent].n;
        let node = &t.nodes[0];
        let (ends, reach) = ((node.lo[node.act_lo], node.up[node.act_up]), self.reach(t));
        self.counts.reads[t.level] += 3 * pairs.len() as u64;
        let news = |k: usize| t.margin[k] > t.audited[k] && self.passed(t, t.margin[k], ends, reach) != self.passed(t, t.proven[k], ends, reach);
        let news: Vec<(usize, usize)> = pairs.iter().copied().filter(|&(x, b)| news(x * n + b)).collect();
        if !news.is_empty() {
            self.prove(t, &news);
        }
    }

    /// Works these margins out afresh and draws the verdict.
    fn prove(&mut self, t: &mut Tree, pairs: &[(usize, usize)]) {
        let n = self.side[t.agent].n;
        let (margins, ends, reach) = self.afresh(t, pairs);
        // More mass comes later, which is rounded more often: so a margin is charged with what can be wrong about it now.
        let charge = times(above([self.rounding[t.agent], self.beyond(), self.slips(t.past.steps.len())]), reach.1);
        for (&(x, b), margin) in pairs.iter().zip(margins) {
            t.audited[x * n + b] = t.margin[x * n + b];
            t.proven[x * n + b] = max(t.proven[x * n + b], margin);
            t.sure[x * n + b] = max(t.sure[x * n + b], (margin - charge).next_down());
        }
        if self.config.all {
            return;
        }
        // What was proven worse once is out for good.
        let margin = |x: usize, b: usize| if t.verdict.possible >> b & 1 == 1 { t.proven[x * n + b] } else { f64::INFINITY };
        let v = self.verdict_of(t, n, margin, ends, reach);
        // A proof does not expire.
        t.verdict = Verdict { possible: t.verdict.possible & v.possible, certain: t.verdict.certain | v.certain };
        if t.verdict.possible.count_ones() == 1 {
            t.verdict.certain = t.verdict.possible;
        }
    }

    /// Works the margins of own action `x` out afresh.
    pub fn audit(&mut self, t: &mut Tree, x: usize) {
        let pairs: Vec<(usize, usize)> = (0..self.side[t.agent].n).filter(|&b| b != x).map(|b| (x, b)).collect();
        if !Self::waits(t) {
            return self.prove(t, &pairs);
        }
        for pair in pairs {
            self.weigh(t, pair.0, pair.1);
            self.prove(t, &[pair]);
        }
    }

    /// The verdict on `n` own actions with these lower bounds on their differences, the best value being in `ends` and the probability of what
    /// the agent has seen in the past in `reach`: all of them carry it.
    fn verdict_of(&self, t: &Tree, n: usize, margin: impl Fn(usize, usize) -> f64, ends: (f64, f64), (least, most): (f64, f64)) -> Verdict {
        let rounding = self.rounding[t.agent];
        if !Self::waits(t) {
            // Everything has come to the root: the same as in a search without a past.
            return verdict(n, |x, b| margin(x, b) / most, ends.0 / most, ends.1 / most, rounding);
        }
        // The tolerance takes the largest return there is, or the smallest, 1.
        let possible = (0..n).filter(|&a| (0..n).all(|b| b == a || margin(b, a) <= (TIE_TOLERANCE * self.largest[t.agent] + rounding) * most)).fold(0, |m, a| m | 1 << a);
        let certain = bits(possible).filter(|&a| (0..n).all(|b| b == a || margin(a, b) >= rounding * most - TIE_TOLERANCE * least)).fold(0, |m, a| m | 1 << a);
        Verdict { possible, certain }
    }

    /// How many thresholds a margin has passed: that of an action as good as the other up to the tolerance, and that of a better one.
    fn passed(&self, t: &Tree, margin: f64, ends: (f64, f64), reach: (f64, f64)) -> u32 {
        // Two actions, and nothing is known but the lead of the first.
        let v = self.verdict_of(t, 2, |x, _| if x == 0 { margin } else { f64::NEG_INFINITY }, ends, reach);
        (v.certain & 1) + (v.possible == 1) as u32
    }

    /// The margins of these pairs, the interval of the best value and `reach`, worked out from the masses alone: every history once, the
    /// deepest first, with plain sums. Of what is kept from round to round it uses the bounds of each mass, the rewards of what went on and
    /// the actions of the lower policy. What waits in the past must have been weighed for the pairs.
    fn afresh(&mut self, t: &Tree, pairs: &[(usize, usize)]) -> (Vec<f64>, (f64, f64), (f64, f64)) {
        let (own, others, gamma) = (self.side[t.agent].n, self.side[t.agent].others, self.gamma);
        let (mut order, mut seen, mut k, mut read) = (vec![0u32], vec![false; t.nodes.len()], 0, 0);
        while k < order.len() {
            for &(_, kid, _) in t.nodes[order[k] as usize].acts.iter().flat_map(|act| act.kids.iter()) {
                if !std::mem::replace(&mut seen[kid as usize], true) {
                    order.push(kid);
                }
            }
            k += 1;
        }
        order.sort_by_key(|&n| t.nodes[n as usize].r);
        // By history: the value of the lower policy, and the upper values of all actions.
        let mut values: Vec<(f64, Vec<f64>)> = vec![Default::default(); t.nodes.len()];
        let largest = |up: &[f64]| up.iter().copied().fold(f64::NEG_INFINITY, max);
        let mut went = Vec::new();
        for &n in &order {
            let node = &t.nodes[n as usize];
            self.guards.adds(node.entries.len() + node.acts.iter().map(|act| act.kids.len()).max().unwrap_or(0) + 2);
            went.clear();
            for act in &node.acts {
                let mut sum = (act.reward, act.reward);
                for &(_, kid, factor) in &act.kids {
                    let below = &values[kid as usize];
                    sum = (sum.0 + gamma * factor * below.0, sum.1 + gamma * factor * largest(&below.1));
                }
                read += (2 + own) * act.kids.len();
                went.push(sum);
            }
            let mut all = went.clone();
            for (a, all) in all.iter_mut().enumerate() {
                let joint = if self.config.joint { self.together(t, n, a, &|kid| values[kid as usize].1.clone()).0 } else { Vec::new() };
                for (e, entry) in node.entries.iter().enumerate().filter(|e| e.1.passed >> a & 1 == 0) {
                    let (lo, up) = Self::row(entry, others, a, &joint, e);
                    let item = &self.items[entry.item as usize];
                    let ends = if item.done { (mean(lo, item.possible), mean(up, item.possible)) } else { (extremes(|k| lo[k], item).0, extremes(|k| up[k], item).1) };
                    *all = (all.0 + ends.0, all.1 + ends.1);
                    read += 2 * item.possible.count_ones() as usize;
                }
            }
            values[n as usize] = (all[node.act_lo].0, all.iter().map(|x| x.1).collect());
        }
        // The root is the last one: `went` is its own.
        let (reach, _) = self.late_afresh(t, None);
        self.guards.adds(t.nodes[0].entries.len() + t.past.waiting().count() + 2);
        let joint: Vec<Vec<(usize, Vec<f64>)>> =
            (0..own).map(|a| if self.config.joint { self.together(t, 0, a, &|kid| values[kid as usize].1.clone()).0 } else { Vec::new() }).collect();
        let mut margins = Vec::new();
        for &(x, b) in pairs {
            let mut margin = went[x].0 - went[b].1 + if Self::waits(t) { self.late_afresh(t, Some((x, b))).1 } else { 0.0 };
            for (e, entry) in t.nodes[0].entries.iter().enumerate() {
                let item = &self.items[entry.item as usize];
                let (lo, up) = (Self::row(entry, others, x, &joint[x], e).0, Self::row(entry, others, b, &joint[b], e).1);
                margin += if !item.done {
                    extremes(|k| lo[k] - up[k], item).0
                } else {
                    // Settled mass is a part of each value until it has gone on under that action.
                    let part = |row: &[f64], a: usize| if entry.passed >> a & 1 == 1 { 0.0 } else { mean(row, item.possible) };
                    part(lo, x) - part(up, b)
                };
                read += 2 * item.possible.count_ones() as usize;
            }
            margins.push(margin);
        }
        read += 4 * others * (1 + pairs.len()) * t.past.waiting().count();
        self.counts.reads[t.level] += read as u64;
        let root = &values[0];
        (margins, (root.0, largest(&root.1)), reach)
    }

    /// The margins of own action `x` over `b` and back, and the least and the largest probability of what the agent has seen, worked out from the masses alone.
    /// What this takes is the work of the guards, and the search goes on as if nobody had asked.
    pub fn both_ends(&mut self, t: &mut Tree, x: usize, b: usize) -> (f64, f64, (f64, f64)) {
        let (counts, past) = (self.counts.clone(), t.past.for_another(x, b));
        if Self::waits(t) {
            self.weigh(t, x, b);
        }
        let (margins, _, reach) = self.afresh(t, &[(x, b), (b, x)]);
        if let Some(past) = past {
            t.past = past;
        }
        self.guards.rivals.work += self.counts.all() - counts.all();
        self.counts = counts;
        (margins[0], margins[1], reach)
    }

    /// The bounds of entry `e` under own action `a`, by the item's action, the upper ones from `joint` if they are there.
    fn row<'a>(entry: &'a Entry, others: usize, a: usize, joint: &'a [(usize, Vec<f64>)], e: usize) -> (&'a [f64], &'a [f64]) {
        let up = joint.iter().find(|row| row.0 == e).map_or(&entry.up[a * others..(a + 1) * others], |row| &row.1);
        (&entry.lo[a * others..(a + 1) * others], up)
    }

    /// The leader, and how much it can lose at most against the best action, by margins worked out afresh for the present state. Asking changes
    /// nothing and is in no count.
    pub fn standing(&mut self, t: &Tree) -> (usize, f64) {
        // The past has to be weighed for one pair after the other. That is work, so it is done in a copy.
        if Self::waits(t) { self.last_standing(&mut t.clone()) } else { self.regret(t, &[]) }
    }

    /// The same for a search that does not go on: nothing is copied.
    pub fn last_standing(&mut self, t: &mut Tree) -> (usize, f64) {
        let (n, counts, mut found) = (self.side[t.agent].n, self.counts.clone(), Vec::new());
        let needed = Self::waits(t) && t.verdict.certain == 0;
        for (x, b) in (0..n).flat_map(|b| (0..b).map(move |x| (x, b))).filter(|_| needed) {
            self.weigh(t, x, b);
            let (margins, _, reach) = self.afresh(t, &[(x, b), (b, x)]);
            found.extend([(x, b, margins[0], reach.0), (b, x, margins[1], reach.0)]);
        }
        self.counts = counts;
        self.regret(t, &found)
    }

    /// `standing` with the margins of all pairs, (x, b, margin, the smallest probability of the past), if something waits in the past.
    fn regret(&mut self, t: &Tree, late: &[(usize, usize, f64, f64)]) -> (usize, f64) {
        if t.verdict.certain != 0 {
            return (t.verdict.certain.trailing_zeros() as usize, 0.0);
        }
        let n = self.side[t.agent].n;
        let (mut proven, mut least) = (t.proven.clone(), t.arrived);
        let mut learn = |x: usize, b: usize, margin: f64| proven[x * n + b] = max(proven[x * n + b], margin);
        if Self::waits(t) {
            for &(x, b, margin, reach) in late {
                learn(x, b, margin);
                least = reach;
            }
        } else {
            let (counts, pairs) = (self.counts.clone(), differences(u32::MAX, u32::MAX, (1 << n) - 1).collect::<Vec<_>>());
            self.afresh(t, &pairs).0.into_iter().zip(&pairs).for_each(|(margin, &(x, b))| learn(x, b, margin));
            self.counts = counts;
        }
        let loss = |x: usize| (0..n).filter(|&b| b != x).fold(0.0, |m, b| max(m, -proven[x * n + b]));
        let leaders: Vec<usize> = bits(t.verdict.possible).collect();
        let leader = leaders[argmin(leaders.iter().map(|&x| loss(x))).expect("a possible action")];
        // Without a bound on how likely the past is no number can be given.
        (leader, if least > 0.0 { loss(leader) / least } else { f64::INFINITY })
    }

    /// The leader and the rival that is not settled against it yet: the action whose smallest margin is the largest, and where it is
    /// reached. Once an action is proven, a proven one leads and the others are its rivals.
    fn leader(&mut self, t: &Tree) -> (usize, usize) {
        let n = self.side[t.agent].n;
        let candidates = if t.verdict.certain != 0 { t.verdict.certain } else { t.verdict.possible };
        self.counts.reads[t.level] += (candidates.count_ones() * t.verdict.possible.count_ones()) as u64;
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

    /// Works on two own actions until the difference of their values is known up to `width`, a part of the largest return, or nothing is left to be
    /// done: both ends. With `Config::all`.
    pub fn difference(&mut self, t: &mut Tree, x: usize, b: usize, width: f64) -> Result<(f64, f64), Error> {
        let n = self.side[t.agent].n;
        loop {
            self.settle(t)?;
            if Self::waits(t) {
                self.compare(t, x, b);
            }
            let (least, most) = self.reach(t);
            let ends = (t.latest[x * n + b], -t.latest[b * n + x]);
            let work = if ends.1 - ends.0 <= width * self.largest[t.agent] * least { Vec::new() } else { self.choose(t, &[(x, Some(b))], 0.0) };
            if work.is_empty() {
                let by = |end: f64, low: bool| if (end < 0.0) == low { end / least } else { end / most };
                return Ok((by(ends.0, true), by(ends.1, false)));
            }
            self.work(t, work, &[(x, Some(b))], false)?;
        }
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
        t.again = work.iter().all(|part| matches!(part, Work::Item(..))).then(|| (self.changes.len(), work.clone()));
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
        if let Some((_, work)) = t.again.take_if(|again| again.0 == self.changes.len()) {
            self.counts.rounds[t.level] += 1;
            return self.work(t, work, &[], one);
        }
        self.settle(t)?;
        self.freshen(t, one);
        if Self::finished(t, one) {
            return Ok(true);
        }
        let waits = Self::waits(t);
        let order = if waits { Order::Pair } else { self.config.order(t.level, top) };
        let (x, mut b) = self.leader(t);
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
            self.counts.reads[t.level] += 2 * t.verdict.possible.count_ones() as u64;
            let mut rest: Vec<usize> = bits(t.verdict.possible).filter(|&a| node.up[a] - node.lo[a] > narrow).collect();
            rest.sort_by(|&a, &b| node.up[b].partial_cmp(&node.up[a]).unwrap());
            let plans: Vec<(usize, Option<usize>)> = rest.into_iter().map(|a| (a, None)).collect();
            let work = self.choose(t, &plans, narrow);
            if !work.is_empty() {
                self.counts.rounds[t.level] += 1;
                return self.work(t, work, &plans[..1], one);
            }
        }
        // Nothing has a width any more. What waits in the past still moves the probability of the past, by which ties are told from small
        // differences.
        self.anew(t);
        if waits {
            self.compare_all(t);
        } else {
            self.prove(t, &differences(u32::MAX, u32::MAX, t.verdict.possible).collect::<Vec<_>>());
        }
        if Self::finished(t, one) {
            return Ok(true);
        }
        let first = t.past.waiting().map(|late| late.item).find(|&x| !self.too_small(x));
        let first = first.map(|x| Work::Item(x, self.items[x as usize].possible.trailing_zeros() as usize));
        let work = first.or_else(|| self.anything(t, &bits(t.verdict.possible).collect::<Vec<_>>())).ok_or_else(undecided)?;
        self.counts.rounds[t.level] += 1;
        self.work(t, vec![work], &[], one)
    }

    /// A model after its own action `a`, by observation. Without `Config::open_past` every item of its belief has to be settled for it;
    /// with it, the mass of the others waits at this step.
    pub fn kids_of(&mut self, x: u32, a: usize) -> Result<Vec<(u32, u32)>, Error> {
        let Kind::Tree(tree) = &mut self.items[x as usize].kind else { panic!("a model with a search over histories") };
        let mut t = tree.take().expect("a model does not occur inside itself");
        t.again = None;
        if !self.config.open_past {
            for e in 0..t.nodes[0].entries.len() {
                self.close(t.nodes[0].entries[e].item)?;
            }
        }
        self.settle(&mut t)?;
        if t.nodes[0].settled[a] > 0 {
            self.push(&mut t, 0, a)?;
            self.settle(&mut t)?;
        }
        // The mass that waits, one step further back for the model that follows.
        let mut waits: Vec<(usize, u32, Vec<(u32, f64)>)> = t.past.waiting().map(|late| (late.since + 1, late.item, late.mass.clone())).collect();
        waits.extend(t.nodes[0].entries.iter().filter(|e| e.passed >> a & 1 == 0).map(|e| (NOW + 1, e.item, e.mass.clone())));
        let (agent, level) = (t.agent, t.level);
        let mut kids: Vec<(u32, Vec<Atom>)> = Vec::new();
        for &(o, kid, factor) in &t.nodes[0].acts[a].kids {
            let atoms: Vec<Atom> = t.nodes[kid as usize].entries.iter().flat_map(|e| e.mass.iter().map(|&(s, w)| (s, e.item, w * factor))).collect();
            self.counts.reads[level] += atoms.len() as u64;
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
        let past = t.past.steps.clone();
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
                self.later_item(x, steps, mass)?
            };
            out.push((o, next));
        }
        Ok(out)
    }

    /// What is kept from round to round is what a new start finds: the sums at every history to the last bit, those over the past and the plans
    /// up to rounding.
    #[cfg(test)]
    pub fn check_kept(&mut self, t: &Tree) -> Result<(), String> {
        let (counts, all) = (self.counts.clone(), (1 << self.side[t.agent].n) - 1);
        for (n, node) in t.nodes.iter().enumerate() {
            let mut new = node.clone();
            new.sums.fill(Sum::default());
            (0..node.entries.len()).for_each(|e| _ = new.count(e, all, all, t.verdict.possible, Sum::add));
            let own = node.lo.len();
            let read = |k: usize| k < 4 * own || differences(all, all, t.verdict.possible).any(|(x, b)| k == 4 * own + own * x + b);
            if let Some(k) = (0..node.sums.len()).filter(|&k| read(k)).find(|&k| !new.sums[k].same(&node.sums[k])) {
                return Err(format!("history {n}: sum {k} is {} and {} after a new start", node.sum(k), new.sum(k)));
            }
            let settled = |a: usize| node.entries.iter().zip(&node.open).filter(|e| !*e.1 && e.0.passed >> a & 1 == 0).count() as u32;
            if (0..own).any(|a| node.settled[a] != settled(a)) {
                return Err(format!("history {n}: {:?} settled entries are counted", node.settled));
            }
            for (a, entry) in (0..own).filter(|&a| node.acts[a].opened).flat_map(|a| node.entries.iter().map(move |entry| (a, entry))).filter(|x| x.1.passed >> x.0 & 1 == 0) {
                let charge = |s: u32, b: usize| node.acts[a].returns.get(&(s, b as u8)).filter(|known| known.at == node.acts[a].changed).map_or(f64::NAN, |known| known.value);
                for b in bits(self.items[entry.item as usize].possible) {
                    let (kept, new) = (entry.lo[a * entry.lo.len() / own + b], entry.mass.iter().fold(0.0, |sum, &(s, w)| sum + w * charge(s, b)));
                    if kept.to_bits() != new.to_bits() {
                        return Err(format!("history {n}: item {} is charged with {kept} under action {a} when it plays {b}, and with {new} after a new start", entry.item));
                    }
                }
            }
        }
        t.past.check(|x| self.too_small(x))?;
        self.check_last(t)?;
        self.check_rows(t)?;
        for (&(x, b), plans) in t.plans.iter().filter(|_| !Self::waits(t)) {
            self.check_plans(t, plans, x, b)?;
        }
        self.counts = counts;
        Ok(())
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
