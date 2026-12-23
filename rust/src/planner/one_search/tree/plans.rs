//! Where the next step of a search goes: the widest open part of the plans of two own actions, or of one. The plans go on with the largest
//! upper values. Nothing here is a bound, so nothing here can make a proof wrong.
//!
//! A step changes little, so the plans of a pair are kept with the widest of what is open in them, and `Tree::news` and `Node::stirred` tell
//! them what has changed since they were looked at last. The width of an item is added up over its places in the plans. These lie at one depth,
//! so an item is as wide as the sum of the widest masses at the histories of that depth at most, and it can only reach a part of that sum if
//! its mass at one of them reaches that part of the widest there. Only such items are looked at.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use indexmap::IndexSet;
use rustc_hash::{FxBuildHasher, FxHashMap};

use super::super::{bits, Minds, Order};
use super::{worst_action, Node, Tree, Work};
use crate::num::{argmax, max};

/// The first of the widest parts of a list of which a few change at a time.
#[derive(Clone, Default)]
pub struct Widest {
    /// `[1]` the largest width, `[k]` the larger one of `[2 * k]` and `[2 * k + 1]`, the list itself from the middle on.
    widths: Vec<f64>,
}

impl Widest {
    #[cfg(test)]
    fn of(widths: impl ExactSizeIterator<Item = f64>) -> Widest {
        let room = widths.len().next_power_of_two();
        let mut all = vec![0.0; 2 * room];
        widths.enumerate().for_each(|(k, width)| all[room + k] = width);
        (1..room).rev().for_each(|k| all[k] = Self::wider(&all, k));
        Widest { widths: all }
    }

    /// How many numbers were read.
    pub fn set(&mut self, k: usize, width: f64) -> usize {
        let old = self.widths.len() / 2;
        if k >= old {
            let room = (k + 1).next_power_of_two();
            let mut widths = vec![0.0; 2 * room];
            widths[room..room + old].copy_from_slice(&self.widths[old..]);
            (1..room).rev().for_each(|k| widths[k] = Self::wider(&widths, k));
            self.widths = widths;
        }
        let (mut at, mut read) = (self.widths.len() / 2 + k, 0);
        self.widths[at] = width;
        while at > 1 {
            at /= 2;
            read += 2;
            let wider = Self::wider(&self.widths, at);
            if wider == self.widths[at] {
                break;
            }
            self.widths[at] = wider;
        }
        read
    }

    fn wider(widths: &[f64], k: usize) -> f64 {
        if widths[2 * k + 1] > widths[2 * k] { widths[2 * k + 1] } else { widths[2 * k] }
    }

    /// The first of the widest parts and its width; None if no part is wider than 0.
    pub fn first(&self) -> Option<(usize, f64)> {
        let widest = *self.widths.get(1).filter(|&&w| w > 0.0)?;
        let mut at = 1;
        while at < self.widths.len() / 2 {
            at = 2 * at + (self.widths[2 * at] != widest) as usize;
        }
        Some((at - self.widths.len() / 2, widest))
    }
}

/// A width; the largest one comes first.
#[derive(Clone, Copy, PartialEq)]
struct Wide(f64);

impl Eq for Wide {}

impl Ord for Wide {
    fn cmp(&self, other: &Wide) -> Ordering {
        other.0.total_cmp(&self.0)
    }
}

impl PartialOrd for Wide {
    fn partial_cmp(&self, other: &Wide) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The parts wider than 0 of a list, by number, in the order of their widths: the widest first, and of equally wide ones the one with the smallest
/// number. A few change at a time, and copies share what they have in common.
#[derive(Clone, Default)]
struct Ranked {
    /// In this order, but for the parts in `other`; up to `from` there are only such.
    sorted: Rc<[(Wide, u32)]>,
    from: usize,
    /// The parts that have changed since: their widths, and those above 0 in order.
    other: FxHashMap<u32, f64>,
    order: BTreeSet<(Wide, u32)>,
}

impl Ranked {
    fn of(parts: impl Iterator<Item = (u32, f64)>) -> Ranked {
        let mut sorted: Vec<(Wide, u32)> = parts.filter(|x| x.1 > 0.0).map(|(k, width)| (Wide(width), k)).collect();
        sorted.sort_unstable();
        Ranked { sorted: sorted.into(), ..Ranked::default() }
    }

    /// Part `k` is so wide from now on. How many numbers were read.
    fn set(&mut self, k: u32, width: f64) -> usize {
        let mut read = 1 + 2 * (self.order.len() + 1).ilog2() as usize;
        if let Some(old) = self.other.insert(k, width) {
            self.order.remove(&(Wide(old), k));
        }
        if width > 0.0 {
            self.order.insert((Wide(width), k));
        }
        while self.sorted.get(self.from).is_some_and(|x| self.other.contains_key(&x.1)) {
            self.from += 1;
            read += 1;
        }
        if self.other.len() > 8 + self.sorted.len() / 8 {
            read += self.sorted.len() - self.from + self.other.len();
            *self = Ranked::of(self.all().map(|(width, k)| (k, width.0)).collect::<Vec<_>>().into_iter());
        }
        read
    }

    /// All parts, those that have changed last.
    fn all(&self) -> impl Iterator<Item = (Wide, u32)> {
        self.sorted[self.from..].iter().copied().filter(|x| !self.other.contains_key(&x.1)).chain(self.order.iter().copied())
    }

    /// The first part and its width.
    fn first(&self) -> Option<(usize, f64)> {
        let (x, y) = (self.sorted.get(self.from).copied(), self.order.first().copied());
        let first = if x.is_some() && y.is_some() { x.min(y) } else { x.or(y) };
        first.map(|(width, k)| (k as usize, width.0))
    }

    /// All parts that are at least so wide, with their widths; and how many numbers were read.
    fn at_least(&self, least: f64) -> (Vec<(usize, f64)>, usize) {
        let wide = |x: &&(Wide, u32)| x.0.0 >= least;
        let (sorted, order) = (self.sorted[self.from..].iter().take_while(wide), self.order.iter().take_while(wide));
        let mut read = 2;
        let found = sorted.inspect(|_| read += 1).filter(|x| !self.other.contains_key(&x.1)).map(|x| (x.1 as usize, x.0.0)).collect::<Vec<_>>();
        read += order.clone().count();
        (found.into_iter().chain(order.map(|x| (x.1 as usize, x.0.0))).collect(), read)
    }
}

/// A list that only grows. Copies share what they have in common.
#[derive(Clone, Default)]
pub struct Log {
    /// All up to `start`.
    before: Option<Rc<Log>>,
    start: usize,
    own: Vec<u32>,
}

impl Log {
    pub fn len(&self) -> usize {
        self.start + self.own.len()
    }

    pub fn push(&mut self, x: u32) {
        self.own.push(x);
    }

    /// A copy that goes on alone.
    pub fn fork(&mut self) -> Log {
        if !self.own.is_empty() {
            let start = self.len();
            self.before = Some(Rc::new(std::mem::take(self)));
            self.start = start;
        }
        self.clone()
    }

    /// What came at place `from` or later, each once.
    fn since(&self, from: usize) -> Vec<u32> {
        let (mut log, mut news) = (self, Vec::new());
        loop {
            news.extend_from_slice(&log.own[from.saturating_sub(log.start).min(log.own.len())..]);
            match &log.before {
                Some(before) if log.start > from => log = before,
                _ => break,
            }
        }
        news.sort_unstable();
        news.dedup();
        news
    }
}

impl Drop for Log {
    /// One part after the other: a long list has many.
    fn drop(&mut self) {
        let mut before = self.before.take();
        while let Some(mut log) = before.and_then(|log| Rc::try_unwrap(log).ok()) {
            before = log.before.take();
        }
    }
}

/// The widths of the open masses of a history, by entry, and how much of `Node::stirred` they have heard.
#[derive(Clone, Default)]
pub struct Widths {
    heard: usize,
    widest: Option<Ranked>,
}

impl Widths {
    /// Brings them up to date; `open`: how many of the entries are. How many numbers were read.
    fn hear(&mut self, stirred: &Log, entries: usize, open: usize, width: impl Fn(usize) -> f64) -> usize {
        let news = stirred.since(std::mem::replace(&mut self.heard, stirred.len()));
        match &mut self.widest {
            Some(widest) if 2 * news.len() <= entries => news.into_iter().map(|e| 3 + widest.set(e, width(e as usize))).sum(),
            widest => {
                *widest = Some(Ranked::of((0..entries).map(|e| (e as u32, width(e)))));
                entries + 2 * open
            }
        }
    }

    /// How much of it is not shared by copies.
    pub fn own(&self) -> usize {
        self.widest.as_ref().map_or(0, |widest| widest.other.len())
    }
}

impl Node {
    /// The width of the mass of entry `e` in the plans: at the root that of the difference of `x` and `b`, else that under own action `x`.
    fn width(&self, e: usize, x: usize, b: Option<usize>) -> f64 {
        let own = self.lo.len();
        match b {
            _ if !self.open[e] || self.hidden.contains(&(e as u32)) => 0.0,
            Some(b) => -self.gaps[own * (own * e + b) + x] - self.gaps[own * (own * e + x) + b],
            None => self.ends[2 * own * e + own + x] - self.ends[2 * own * e + x],
        }
    }

    /// The widths of the open masses under own action `a`, up to date. How many numbers were read.
    fn hear(&mut self, a: usize) -> usize {
        let k = self.widths.iter().position(|x| x.0 == a).unwrap_or(self.widths.len());
        let mut widths = if k == self.widths.len() { (a, Widths::default()) } else { self.widths.swap_remove(k) };
        let (stirred, entries) = (self.stirred.as_ref().expect("a history that is listened to"), self.entries.len());
        let read = widths.1.hear(stirred, entries, entries - self.ready.len(), |e| self.width(e, a, None));
        self.widths.push(widths);
        read
    }
}

/// What the plans have to hear of.
#[derive(Clone, Default)]
pub struct News {
    /// Histories whose ways on have changed, the action with the largest upper value or what lies behind an action, or that have lost a way.
    pub turned: Vec<u32>,
    /// Histories where settled mass has come or gone.
    pub gained: Vec<u32>,
    /// Items whose part in the past has changed.
    pub late: Vec<u32>,
    /// How often the part of an item at some place has changed; at a history that plans have been at `Node::stirred` says which.
    pub stirred: usize,
}

impl News {
    /// Too long to be kept.
    pub fn long(&self) -> bool {
        self.turned.len() + self.gained.len() + self.stirred > 1 << 16
    }
}

/// A history in the plan of an own action: the action there, and the sum of the weights of the ways to it.
type Place = Option<(usize, f64)>;

/// The width of an item over all its places in the plans; the width of the widest part, and the action of the item that is worst there; and how many
/// numbers were read.
pub(super) struct Width {
    pub all: f64,
    widest: f64,
    worst: usize,
    pub read: usize,
}

/// `Minds::tops`.
type Tops = (Vec<(u32, usize, f64)>, f64);

/// The histories of one depth in the plans, and the widest of the items that wait there.
#[derive(Clone)]
struct Depth {
    /// By number, with the place of the history in each of the two plans.
    at: Vec<(u32, [Place; 2])>,
    /// By number in `Plans::items` the widths of all items of this depth that are at least `least` wide.
    list: Ranked,
    least: f64,
}

/// Down to which part of the widest item a list goes.
const LISTED: f64 = 0.9;

impl Default for Depth {
    fn default() -> Depth {
        Depth { at: Vec::new(), list: Ranked::default(), least: f64::INFINITY }
    }
}

impl Depth {
    /// Its histories have changed, and with them the width of every item.
    fn forget(&mut self) {
        (self.list, self.least) = (Ranked::default(), f64::INFINITY);
    }

    /// These items have another width now. How many numbers were read.
    fn hear(&mut self, news: Vec<(usize, f64)>) -> usize {
        if self.least == f64::INFINITY {
            return 0;
        }
        news.into_iter().map(|(k, width)| self.list.set(k as u32, if width >= self.least { width } else { 0.0 })).sum()
    }
}

/// The wider one of two items, of equally wide ones the one that was met first.
fn first(x: (usize, f64), y: (usize, f64)) -> (usize, f64) {
    if y.1 > x.1 || (y.1 == x.1 && y.0 < x.0) { y } else { x }
}

/// The plans of `x` and of its rival, or of `x` alone.
#[derive(Clone, Default)]
pub struct Plans {
    /// How much they have heard of `News::turned` and `News::gained`; of `News::late` and `Tree::apart`; and by history and action there of
    /// `Node::stirred`.
    heard: [usize; 2],
    told: [usize; 2],
    stirred: FxHashMap<(u32, usize), usize>,
    /// By the steps to go. `[0]` has no histories: its items are those of `Tree::apart`, whose places lie anywhere.
    depths: Vec<Depth>,
    apart: Vec<u32>,
    /// The widths of the masses at the root.
    root: Widths,
    /// All items that have been wider than 0 when these plans were looked at, in the order in which they were met.
    items: IndexSet<u32, FxBuildHasher>,
    /// Items that are not wider than 0 although one of their parts is: with `Config::joint` the upper end of an item at one place may lie below its
    /// lower end.
    doubtful: Vec<u32>,
    /// (history, action): the width of the settled mass that waits there.
    waits: IndexSet<(u32, usize), FxBuildHasher>,
    settled: Widest,
    /// For the checks: `items` by a plain search.
    #[cfg(test)]
    met: IndexSet<u32>,
}

impl Plans {
    /// The place of a history with `r` steps to go in each of the two plans.
    fn place(&self, r: usize, n: u32) -> Option<&[Place; 2]> {
        let at = &self.depths[r].at;
        at.binary_search_by_key(&n, |x| x.0).ok().map(|k| &at[k].1)
    }

    /// The same history has this place from now on.
    fn put(&mut self, r: usize, n: u32, places: [Place; 2]) {
        let at = &mut self.depths[r].at;
        match at.binary_search_by_key(&n, |x| x.0) {
            Ok(k) if places == [None; 2] => _ = at.remove(k),
            Ok(k) => at[k].1 = places,
            Err(k) => at.insert(k, (n, places)),
        }
        self.depths[r].forget();
        self.depths[0].forget();
    }

    /// The widths of the masses at a history of these plans, where they take action `a`.
    fn widest<'a>(&'a self, t: &'a Tree, n: u32, a: usize) -> &'a Ranked {
        let there = || &t.nodes[n as usize].widths.iter().find(|x| x.0 == a).expect("widths of a history in the plans").1;
        (if n == 0 { &self.root } else { there() }).widest.as_ref().expect("widths that were looked at")
    }

    /// Brings the widths of the masses at a history of these plans up to date; at the root they are those in the plans of `x` and `b`. How many
    /// numbers were read.
    fn hear(&mut self, t: &mut Tree, n: u32, places: &[Place; 2], x: usize, b: Option<usize>) -> usize {
        let node = &mut t.nodes[n as usize];
        if n > 0 {
            return node.hear(action(places));
        }
        let (stirred, entries) = (node.stirred.as_ref().expect("a history that is listened to"), node.entries.len());
        self.root.hear(stirred, entries, entries - node.ready.len(), |e| node.width(e, x, b))
    }

    /// Where an open item waits in these plans, by number of the history: (history, entry, its places). The shorter list is gone through: a model that
    /// waits at many histories has few of them in a plan. How many histories were looked at.
    fn places_of(&self, t: &Tree, item: u32) -> (Vec<(u32, usize, [Place; 2])>, usize) {
        let place = &t.places[&item];
        let depths = if place.r == 0 { &self.depths[1..] } else { &self.depths[place.r..=place.r] };
        let count = depths.iter().map(|depth| depth.at.len()).sum();
        let entry = |n: u32, places: &[Place; 2]| t.nodes[n as usize].at.get(&item).map(|&e| (n, e as usize, *places));
        let mut here: Vec<(u32, usize, [Place; 2])> = if place.histories.len() <= count {
            place.histories.iter().filter_map(|&n| entry(n, self.place(t.nodes[n as usize].r, n)?)).collect()
        } else {
            depths.iter().flat_map(|depth| &depth.at).filter_map(|(n, places)| entry(*n, places)).collect()
        };
        here.sort_unstable_by_key(|at| at.0);
        (here, place.histories.len().min(count))
    }

    /// The width of an open item in the plans of `x` and `b` at histories with `r` steps to go alone; `known`: (item, history, its width there), those
    /// that have been read already. And how many numbers were read.
    fn width_at(&self, t: &Tree, r: usize, (x, b): (usize, Option<usize>), item: u32, known: &[(u32, u32, f64)]) -> (f64, usize) {
        let ((here, seen), mut width) = (self.places_of(t, item), 0.0);
        let mut read = seen.saturating_sub(known.len());
        for (n, e, places) in here.into_iter().filter(|at| t.nodes[at.0 as usize].r == r) {
            let part = known.iter().find(|part| part.1 == n).map(|part| part.2).unwrap_or_else(|| {
                read += 2;
                if n == 0 { t.nodes[0].width(e, x, b) } else { t.nodes[n as usize].width(e, action(&places), None) }
            });
            weights(n, &places).for_each(|weight| width += weight * part);
        }
        (width, read)
    }

    /// How much these plans have heard of the changes at history `n`, where they take action `a`; None if they were never there. What was heard of
    /// a history holds for a copy that was made of it.
    fn heard_of(&self, t: &Tree, n: u32, a: usize) -> Option<usize> {
        let (mut n, mut all) = (n, usize::MAX);
        loop {
            if let Some(&heard) = self.stirred.get(&(n, a)) {
                return Some(heard.min(all));
            }
            // Since these plans were laid out: before that they have heard of nothing.
            let (from, there, _) = t.nodes[n as usize].copied.filter(|copied| copied.2 == t.laid)?;
            (n, all) = (from, all.min(there));
        }
    }
}

/// The weights of a history in the two plans; at the root these meet, and their difference is one part.
fn weights(n: u32, places: &[Place; 2]) -> impl Iterator<Item = f64> {
    places.iter().flatten().take(if n == 0 { 1 } else { 2 }).map(|place| place.1)
}

/// What the plans do at a history: the same in both of them, but at the root, where the first one counts here.
fn action(places: &[Place; 2]) -> usize {
    places.iter().flatten().next().expect("a history in the plans").0
}

impl Minds {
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

    /// The place of a history in each of the two plans, from the places of those above it.
    fn places(&self, t: &Tree, plans: &Plans, n: u32) -> [Place; 2] {
        let (node, mut places) = (&t.nodes[n as usize], [None; 2]);
        for &(above, a, k) in node.above.iter().filter(|_| !node.entries.is_empty()) {
            for (place, there) in places.iter_mut().zip(plans.place(node.r + 1, above).into_iter().flatten()) {
                if let Some((_, weight)) = there.filter(|there| there.0 == a) {
                    let factor = t.nodes[above as usize].acts[a].kids[k].2;
                    *place = Some((node.act_up, place.map_or(0.0, |x: (usize, f64)| x.1) + weight * self.gamma * factor));
                }
            }
        }
        places
    }

    /// Brings the histories of the plans of `x` and `b` up to date, and the settled mass there. What waits in the past must have been weighed for them.
    fn renew_plans(&mut self, t: &Tree, plans: &mut Plans, x: usize, b: Option<usize>) {
        let own = self.side[t.agent].n;
        plans.depths.resize_with(t.nodes[0].r + 1, Depth::default);
        let heard = std::mem::replace(&mut plans.heard, [t.news.turned.len(), t.news.gained.len()]);
        let known = |plans: &Plans, n: u32| plans.place(t.nodes[n as usize].r, n).is_some();
        // Where settled mass may count otherwise now, with the own actions there.
        let actions = |places: &[Place; 2]| places.iter().flatten().fold(0, |m, place| m | 1 << place.0);
        let here = |plans: &Plans, n: u32| plans.place(t.nodes[n as usize].r, n).map(|places| (n, actions(places)));
        let mut histories: Vec<(u32, u32)> = t.news.gained[heard[1]..].iter().filter_map(|&n| here(plans, n)).collect();
        let mut read = (t.news.gained.len() - heard[1]) + (t.news.turned.len() - heard[0]);
        // From the root down, since a place depends on those above it alone. With each history whether its ways on have changed.
        let mut next: BTreeMap<(Reverse<usize>, u32), bool> = BTreeMap::new();
        if !known(plans, 0) {
            next.insert((Reverse(t.nodes[0].r), 0), true);
        }
        next.extend(t.news.turned[heard[0]..].iter().filter(|&&n| known(plans, n)).map(|&n| ((Reverse(t.nodes[n as usize].r), n), true)));
        while let Some(((Reverse(r), n), turned)) = next.pop_first() {
            let node = &t.nodes[n as usize];
            let places = if n == 0 { [Some((x, 1.0)), b.map(|b| (b, 1.0))] } else { self.places(t, plans, n) };
            let old = plans.place(r, n).copied().unwrap_or_default();
            read += 2 + node.above.len();
            if places == old && !turned {
                continue;
            }
            for a in bits(actions(&old) | actions(&places)) {
                // Those of a history that is gone have lost a way themselves.
                for kid in node.acts.get(a).into_iter().flat_map(|act| act.kids.iter()) {
                    next.entry((Reverse(r - 1), kid.1)).or_insert(false);
                    read += 1;
                }
            }
            if places != old {
                plans.put(r, n, places);
                histories.push((n, actions(&old) | actions(&places)));
            }
        }
        histories.sort_unstable();
        for same in histories.chunk_by(|x, y| x.0 == y.0) {
            let (n, actions) = same.iter().fold((0, 0), |all, x| (x.0, all.1 | x.1));
            let node = &t.nodes[n as usize];
            for a in bits(actions) {
                read += 1;
                let weight: f64 = plans.place(node.r, n).into_iter().flatten().flatten().filter(|place| place.0 == a).map(|place| place.1).sum();
                // A history that is gone counts nothing any more.
                let counts = node.r > 1 && node.settled.get(a).is_some_and(|&count| count > 0);
                let width = if counts { weight * (node.sum(own + a) - node.sum(a)) } else { 0.0 };
                read += if counts { node.sums[own + a].parts().len() + node.sums[a].parts().len() } else { 0 };
                if width > 0.0 || plans.waits.contains(&(n, a)) {
                    read += plans.settled.set(plans.waits.insert_full((n, a)).0, width);
                }
            }
        }
        self.counts.reads[t.level] += read as u64;
    }

    /// Hears of the items whose part in these plans has changed, and of those at histories that are in them for the first time.
    fn renew_items(&mut self, t: &mut Tree, plans: &mut Plans, x: usize, b: Option<usize>) {
        let told = std::mem::replace(&mut plans.told, [t.news.late.len(), t.apart.len()]);
        if told[1] < t.apart.len() {
            // They may stand in the list of the only depth that they were at.
            plans.apart.extend(&t.apart[told[1]..]);
            plans.depths.iter_mut().for_each(Depth::forget);
        }
        let (mut read, all_known) = (0, plans.depths[0].least == f64::INFINITY);
        // Items whose part has changed, with the steps to go at the history; and those that are wider than 0 for the first time.
        let mut items: Vec<(u32, usize)> = t.news.late[told[0]..].iter().copied().chain(plans.doubtful.drain(..)).map(|item| (item, 0)).collect();
        let mut new: Vec<u32> = Vec::new();
        for r in 1..plans.depths.len() {
            // Without a list only the items that these plans have never met count.
            let known = plans.depths[r].least == f64::INFINITY && all_known;
            for k in 0..plans.depths[r].at.len() {
                let (n, places) = plans.depths[r].at[k];
                let heard = plans.heard_of(t, n, action(&places));
                let changes = t.nodes[n as usize].stirred.get_or_insert_default().len();
                plans.stirred.insert((n, action(&places)), changes);
                read += 1;
                if let Some(heard) = heard {
                    let node = &t.nodes[n as usize];
                    let changed = node.stirred.as_ref().map_or(Vec::new(), |stirred| stirred.since(heard));
                    read += changed.len();
                    let changed = changed.into_iter().map(|e| node.entries[e as usize].item);
                    items.extend(changed.filter(|item| !known || !plans.items.contains(item)).map(|item| (item, r)));
                    continue;
                }
                read += plans.hear(t, n, &places, x, b);
                // The widths that have just been read; one look for each open item whether these plans have met it.
                let node = &t.nodes[n as usize];
                read += node.entries.len() - node.ready.len();
                let wide = plans.widest(t, n, action(&places)).all().map(|x| node.entries[x.1 as usize].item).filter(|item| !plans.items.contains(item));
                // Where no part is below 0, one that is above it is enough.
                if t.crossed { items.extend(wide.map(|item| (item, r))) } else { new.extend(wide) }
            }
        }
        items.sort_unstable();
        items.dedup();
        let mut widths: Vec<(u32, usize, f64)> = Vec::with_capacity(items.len());
        for (item, r) in items {
            let Width { all, widest, read: seen, .. } = self.width_in(t, plans, item, x, b);
            read += 1 + seen;
            if all > 0.0 && !plans.items.contains(&item) {
                new.push(item);
            } else if all <= 0.0 && widest > 0.0 {
                plans.doubtful.push(item);
            }
            widths.push((item, r, all));
        }
        new.sort_unstable();
        plans.items.extend(new);
        let mut news = vec![Vec::new(); plans.depths.len()];
        for (item, r, width) in widths {
            let Some(k) = plans.items.get_index_of(&item) else { continue };
            match t.places.get(&item) {
                Some(place) => news[place.r].push((k, width)),
                // It is settled, and no list holds it any more: neither that of its only depth nor that of the items of several.
                None => [0, r].into_iter().for_each(|r| news[r].push((k, width))),
            }
        }
        read += plans.depths.iter_mut().zip(news).map(|(depth, news)| depth.hear(news)).sum::<usize>();
        self.counts.reads[t.level] += read as u64;
    }

    /// Whether the width of an item does not lead the search although it is open: no work can narrow it, and `too_strange` and `strangest`, or
    /// `next_level`, tell when its turn has come.
    pub(super) fn hides(&self, t: &Tree, x: u32) -> bool {
        self.items[x as usize].still && (self.config.needed || self.restarts(t))
    }

    /// The width of an item in these plans, as far as it leads the search.
    fn width_in(&self, t: &Tree, plans: &Plans, x: u32, a: usize, b: Option<usize>) -> Width {
        if self.hides(t, x) {
            return Width { all: 0.0, widest: 0.0, worst: 0, read: 1 };
        }
        self.width_of(t, plans, x, a, b)
    }

    /// The width of an item in these plans.
    pub(super) fn width_of(&self, t: &Tree, plans: &Plans, x: u32, a: usize, b: Option<usize>) -> Width {
        let (own, others) = (self.side[t.agent].n, self.side[t.agent].others);
        let mut found = Width { all: 0.0, widest: 0.0, worst: 0, read: 1 };
        let Some(place) = t.places.get(&x) else { return found };
        let item = &self.items[x as usize];
        let (here, seen) = plans.places_of(t, x);
        // Two ends for each part.
        found.read = seen + 2 * place.late.len() + here.iter().map(|at| 2 * weights(at.0, &at.2).count()).sum::<usize>();
        let mut add = |width: f64, worst: &dyn Fn() -> usize| {
            found.all += width;
            if width > found.widest {
                (found.widest, found.worst) = (width, if self.config.inside.contains(&Order::Threat) { worst() } else { 0 });
            }
        };
        for late in place.late.iter().filter_map(|&k| t.past.late(k)) {
            add(late.ends[3] - late.ends[2], &|| self.worst_late(t, late, a));
        }
        for (n, e, places) in here {
            let node = &t.nodes[n as usize];
            let entry = &node.entries[e];
            let row = |bounds: &[f64], a: usize, k: usize| bounds[a * others + k];
            if n == 0 {
                let ends = &node.ends[2 * own * e..2 * own * (e + 1)];
                match b {
                    // The two plans meet here, so their difference is one part.
                    Some(b) => add(-node.gaps[own * (own * e + b) + a] - node.gaps[own * (own * e + a) + b], &|| worst_action(|k| row(&entry.lo, a, k) - row(&entry.up, b, k), item)),
                    None => add(ends[own + a] - ends[a], &|| worst_action(|k| row(&entry.lo, a, k), item)),
                }
                continue;
            }
            for (rival, &(a, weight)) in places.iter().enumerate().filter_map(|(k, place)| Some((k, place.as_ref()?))) {
                let ends = &node.ends[2 * own * e..2 * own * (e + 1)];
                add(weight * (ends[own + a] - ends[a]), &|| worst_action(|k| if rival == 0 { row(&entry.lo, a, k) } else { -row(&entry.up, a, k) }, item));
            }
        }
        found
    }

    /// The width of the widest mass at every history of a depth, (history, the action there, width), and the sum of all, each with the weights of
    /// its history: no item of this depth is wider.
    fn tops(&mut self, t: &mut Tree, plans: &mut Plans, r: usize, x: usize, b: Option<usize>) -> Tops {
        let (mut tops, mut most, mut read) = (Vec::new(), if r == 0 && !plans.apart.is_empty() { f64::INFINITY } else { 0.0 }, 0);
        for k in 0..plans.depths[r].at.len() {
            let (n, places) = plans.depths[r].at[k];
            let a = action(&places);
            read += 1 + plans.hear(t, n, &places, x, b);
            let top = plans.widest(t, n, a).first().map_or(0.0, |x| x.1);
            // In the order in which the width of an item is added up, so that rounding cannot lift one above it.
            weights(n, &places).for_each(|weight| most += weight * top);
            tops.push((n, a, top));
        }
        self.counts.reads[t.level] += read as u64;
        (tops, most)
    }

    /// Lists the items of a depth, whose widest masses are `tops`, that are at least `least` wide, or else `LISTED` of the widest one that is seen at
    /// once, or of `known`.
    #[allow(clippy::too_many_arguments)]
    fn list(&mut self, t: &mut Tree, plans: &mut Plans, r: usize, (x, b): (usize, Option<usize>), (tops, most): Tops, known: f64, least: Option<f64>) {
        let mut read = 0;
        let item = |n: u32, e: usize| t.nodes[n as usize].entries[e].item;
        let widest = |found: &[(u32, f64)]| least.unwrap_or(LISTED * found.iter().fold(known, |m, x| max(m, x.1)));
        let (found, least): (Vec<(u32, f64)>, f64) = if r == 0 {
            let width = |item: u32| {
                let width = self.width_in(t, plans, item, x, b);
                read += width.read;
                (item, width.all)
            };
            let found: Vec<_> = plans.apart.iter().copied().filter(|item| t.places.contains_key(item)).map(width).collect();
            let least = widest(&found);
            (found, least)
        } else {
            let mut width = |item: u32, known: &[(u32, u32, f64)]| {
                let (width, seen) = plans.width_at(t, r, (x, b), item, known);
                read += seen;
                (item, width)
            };
            let first: Vec<_> = tops.iter().filter_map(|&(n, a, _)| Some(width(item(n, plans.widest(t, n, a).first()?.0), &[]))).collect();
            let least = widest(&first);
            // Rounding takes less than this from a sum.
            let share = least / most * (1.0 - 1e-9);
            let (mut parts, mut searched): (Vec<(u32, u32, f64)>, usize) = (Vec::new(), 0);
            for &(n, a, top) in &tops {
                let (found, seen) = plans.widest(t, n, a).at_least(share * top);
                parts.extend(found.into_iter().map(|(e, width)| (item(n, e), n, width)));
                searched += seen;
            }
            parts.sort_unstable_by_key(|part| (part.0, part.1));
            let here = |item: u32| t.places.get(&item).is_some_and(|place| place.r == r);
            let found = parts.chunk_by(|x, y| x.0 == y.0).filter(|same| here(same[0].0)).map(|same| width(same[0].0, same)).collect();
            read += searched;
            (found, least)
        };
        read += found.len();
        let place = |item: u32| plans.items.get_index_of(&item).expect("an item that was met") as u32;
        let list = Ranked::of(found.into_iter().filter(|x| x.1 > 0.0 && x.1 >= least).map(|(item, width)| (place(item), width)));
        (plans.depths[r].list, plans.depths[r].least) = (list, least);
        self.counts.reads[t.level] += read as u64;
    }

    /// The first of the widest items in these plans if it is wider than `narrow`: its number in `Plans::items` and its width.
    fn widest_item(&mut self, t: &mut Tree, plans: &mut Plans, x: usize, b: Option<usize>, narrow: f64) -> Option<(usize, f64)> {
        if t.places.is_empty() {
            return None;
        }
        self.renew_items(t, plans, x, b);
        // By depth: no item that is not listed is wider.
        let (mut most, mut tops) = (Vec::new(), Vec::new());
        for r in 0..plans.depths.len() {
            let least = plans.depths[r].least;
            tops.push((least == f64::INFINITY).then(|| self.tops(t, plans, r, x, b)));
            most.push(tops[r].as_ref().map_or(least, |tops| tops.1));
        }
        loop {
            let widest = plans.depths.iter().filter_map(|depth| depth.list.first()).reduce(first).filter(|x| x.1 > narrow);
            let width = widest.map_or(narrow, |x| x.1);
            let r = argmax(most.iter().copied()).expect("a depth");
            self.counts.reads[t.level] += 2 * most.len() as u64;
            if most[r] < width || most[r] <= narrow {
                return widest;
            }
            let tops = tops[r].take().unwrap_or_else(|| self.tops(t, plans, r, x, b));
            self.list(t, plans, r, (x, b), tops, width, None);
            most[r] = plans.depths[r].least;
        }
    }

    /// All items that are at least so wide, in the order in which they were met.
    fn items_at_least(&mut self, t: &mut Tree, plans: &mut Plans, x: usize, b: Option<usize>, least: f64) -> Vec<usize> {
        let mut found = Vec::new();
        for r in 0..plans.depths.len() {
            if plans.depths[r].least > least {
                let tops = self.tops(t, plans, r, x, b);
                self.list(t, plans, r, (x, b), tops, 0.0, Some(least));
            }
            found.extend(plans.depths[r].list.at_least(least).0.into_iter().map(|x| x.0));
        }
        found.sort_unstable();
        found
    }

    /// The widest open part of the first of these plans that has one: a plan is the difference of two actions or one action's value. Parts of
    /// at most the width `narrow` are left alone.
    pub(super) fn choose(&mut self, t: &mut Tree, wanted: &[(usize, Option<usize>)], narrow: f64) -> Vec<Work> {
        for &(x, b) in wanted {
            if Self::waits(t) {
                let b = b.expect("only differences while mass waits in the past");
                self.weigh(t, x, b);
                if let Some(work) = self.past_first(t, x, b, narrow) {
                    return vec![work];
                }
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
            let restarts = self.restarts(t);
            if self.config.needed
                && !Self::waits(t)
                && !restarts
                && let Some(work) = self.too_strange(t, x, b, narrow)
            {
                return vec![work];
            }
            let mut plans = t.plans.remove(&(x, b)).unwrap_or_default();
            self.renew_plans(t, &mut plans, x, b);
            if restarts && self.next_level(t, &plans, x, b) {
                t.plans.insert((x, b), plans);
                return vec![Work::Next];
            }
            let settled = plans.settled.first().filter(|w| w.1 > narrow);
            // An item is worked on if it is wider than all settled mass.
            let narrow = settled.map_or(narrow, |w| if self.config.own_first { f64::INFINITY } else { w.1 });
            let open = self.widest_item(t, &mut plans, x, b, narrow);
            #[cfg(test)]
            self.check_widest(t, &mut plans, x, b, narrow, open);
            let work = match (open, settled) {
                (None, None) => Vec::new(),
                (None, Some((k, _))) => vec![Work::Own(plans.waits[k].0, plans.waits[k].1)],
                (Some((k, width)), _) => {
                    let items = if self.config.half { self.items_at_least(t, &mut plans, x, b, 0.5 * width) } else { vec![k] };
                    let asked = self.config.inside.contains(&Order::Threat);
                    let worst = |k: usize| if asked { self.width_in(t, &plans, plans.items[k], x, b).worst } else { 0 };
                    items.into_iter().map(|k| Work::Item(plans.items[k], worst(k))).collect()
                }
            };
            t.plans.insert((x, b), plans);
            if !work.is_empty() {
                return work;
            }
            if self.config.needed
                && !restarts
                && let Some(work) = self.strangest(t, x, b, narrow)
            {
                return vec![work];
            }
        }
        Vec::new()
    }

    /// The widest item is the one that a plain search through all open items finds: the first one met among the widest.
    #[cfg(test)]
    fn check_widest(&mut self, t: &Tree, plans: &mut Plans, x: usize, b: Option<usize>, narrow: f64, found: Option<(usize, f64)>) {
        let own = self.side[t.agent].n;
        let mut items: Vec<u32> = t.places.keys().copied().filter(|&item| !self.hides(t, item)).collect();
        items.sort_unstable();
        let mut histories: Vec<(u32, [Place; 2])> = plans.depths.iter().flat_map(|depth| depth.at.iter().copied()).collect();
        histories.sort_unstable_by_key(|x| x.0);
        let mut widest: Option<(usize, f64)> = None;
        for item in items {
            let mut width = 0.0;
            t.past.in_order().filter(|late| late.item == item).for_each(|late| width += late.ends[3] - late.ends[2]);
            for (n, places) in &histories {
                let node = &t.nodes[*n as usize];
                let Some(e) = node.entries.iter().position(|entry| entry.item == item) else { continue };
                let (ends, gap) = (&node.ends[2 * own * e..], |x: usize, b: usize| node.gaps[own * (own * e + x) + b]);
                match (n, b) {
                    (0, Some(b)) => width += -gap(b, x) - gap(x, b),
                    _ => places.iter().flatten().for_each(|&(a, weight)| width += weight * (ends[own + a] - ends[a])),
                }
            }
            if width > 0.0 {
                widest = Some(widest.map_or((plans.met.insert_full(item).0, width), |old| first(old, (plans.met.insert_full(item).0, width))));
            }
        }
        assert!(plans.items.iter().eq(plans.met.iter()), "the items were met in the order {:?}, not {:?}", plans.met, plans.items);
        assert_eq!(found, widest.filter(|x| x.1 > narrow), "the widest item for {x} and {b:?}");
    }

    /// The kept plans hold what new ones find: the same histories and the same widest item, and the same settled mass up to rounding.
    #[cfg(test)]
    pub(super) fn check_plans(&mut self, t: &mut Tree, plans: &Plans, x: usize, b: Option<usize>) -> Result<(), String> {
        let (mut kept, mut new) = (plans.clone(), Plans::default());
        self.renew_plans(t, &mut kept, x, b);
        self.renew_plans(t, &mut new, x, b);
        let at = |plans: &Plans| plans.depths.iter().flat_map(|depth| depth.at.iter().copied()).collect::<Vec<_>>();
        if at(&kept) != at(&new) {
            return Err(format!("the plans of {x} and {b:?} hold {:?}, new ones {:?}", at(&kept), at(&new)));
        }
        let widest = [&mut kept, &mut new].map(|plans| self.widest_item(t, plans, x, b, 0.0).map(|x| x.1));
        if widest[0] != widest[1] {
            return Err(format!("the widest item of the plans of {x} and {b:?} is {:?} wide, that of new ones {:?}", widest[0], widest[1]));
        }
        let near = |x: f64, y: f64| (x - y).abs() <= 1e-10 * self.largest[t.agent];
        let settled = |plans: &Plans| plans.waits.iter().zip(&plans.settled.widths[plans.settled.widths.len() / 2..]).filter(|w| *w.1 > 0.0).map(|w| (*w.0, *w.1)).collect::<BTreeMap<_, _>>();
        let (kept, new) = (settled(&kept), settled(&new));
        match kept.keys().chain(new.keys()).find(|k| !near(kept.get(k).copied().unwrap_or(0.0), new.get(k).copied().unwrap_or(0.0))) {
            Some(place) => Err(format!("the plans of {x} and {b:?} have another width of the settled mass at {place:?} than new ones")),
            None => Ok(()),
        }
    }

    /// The last resort: any part of these plans that is open at all, whatever its width.
    pub(super) fn anything(&mut self, t: &Tree, wanted: &[usize]) -> Option<Work> {
        for (n, a, _) in wanted.iter().flat_map(|&a| Self::plan(t, a, true, 1.0)) {
            let node = &t.nodes[n as usize];
            self.counts.reads[t.level] += node.entries.len() as u64;
            if node.r > 1 && node.settled[a] > 0 {
                return Some(Work::Own(n, a));
            }
            if let Some(e) = node.open.iter().position(|&open| open) {
                return Some(Work::Item(node.entries[e].item, self.items[node.entries[e].item as usize].possible.trailing_zeros() as usize));
            }
        }
        None
    }

    // ------------------------------------------------------------ `Config::branch` and `Config::single`

    /// With `branch`: at every history the widest of the mass that waits, the items and the histories below, until it is no history.
    fn follow(&mut self, t: &Tree, n: u32, a: usize, weight: f64, narrow: f64) -> Option<Work> {
        let (own, others) = (self.side[t.agent].n, self.side[t.agent].others);
        let node = &t.nodes[n as usize];
        self.counts.reads[t.level] += (3 * node.entries.len() + 3 * node.acts[a].kids.len()) as u64;
        let (mut best, mut work, mut down) = (narrow, None, None);
        for (e, entry) in node.entries.iter().enumerate().filter(|x| node.open[x.0]) {
            let width = weight * (node.ends[2 * own * e + own + a] - node.ends[2 * own * e + a]);
            if width > best {
                (best, work) = (width, Some(Work::Item(entry.item, worst_action(|k| entry.lo[a * others + k], &self.items[entry.item as usize]))));
            }
        }
        let waiting = weight * node.waiting(a);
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

    /// With `single`: the widest open part at one place in the plan that begins with own action `a` at history `n`.
    pub(super) fn widest_below(&mut self, t: &mut Tree, n: u32, a: usize) {
        let (gamma, own, others) = (self.gamma, self.side[t.agent].n, self.side[t.agent].others);
        let node = &t.nodes[n as usize];
        self.counts.reads[t.level] += (3 * node.entries.len() + 3 * node.acts[a].kids.len()) as u64;
        let mut wide = None;
        for &(_, kid, factor) in &node.acts[a].kids {
            let kid = &t.nodes[kid as usize];
            if let Some((width, place)) = kid.acts[kid.act_up].wide {
                wider(&mut wide, gamma * factor * width, place);
            }
        }
        for (e, entry) in node.entries.iter().enumerate().filter(|x| n > 0 && node.open[x.0]) {
            let width = node.ends[2 * own * e + own + a] - node.ends[2 * own * e + a];
            wider(&mut wide, width, Work::Item(entry.item, worst_action(|k| entry.lo[a * others + k], &self.items[entry.item as usize])));
        }
        if node.r > 1 {
            wider(&mut wide, node.waiting(a), Work::Own(n, a));
        }
        t.nodes[n as usize].acts[a].wide = wide;
    }

    /// With `single`: the widest open part at one place of these plans.
    fn widest_place(&mut self, t: &Tree, x: usize, b: Option<usize>) -> Option<(f64, Work)> {
        let (node, own, others) = (&t.nodes[0], self.side[t.agent].n, self.side[t.agent].others);
        let mut best = node.acts[x].wide;
        if let Some((width, place)) = b.and_then(|b| node.acts[b].wide) {
            wider(&mut best, width, place);
        }
        for (e, entry) in node.entries.iter().enumerate().filter(|y| node.open[y.0]) {
            let item = &self.items[entry.item as usize];
            let (width, worst) = match b {
                Some(b) => {
                    let gaps = &node.gaps[own * own * e..own * own * (e + 1)];
                    (-gaps[b * own + x] - gaps[x * own + b], worst_action(|k| entry.lo[x * others + k] - entry.up[b * others + k], item))
                }
                None => (node.ends[2 * own * e + own + x] - node.ends[2 * own * e + x], worst_action(|k| entry.lo[x * others + k], item)),
            };
            wider(&mut best, width, Work::Item(entry.item, worst));
        }
        self.counts.reads[t.level] += (3 * node.entries.len()) as u64;
        best
    }
}

fn wider(best: &mut Option<(f64, Work)>, width: f64, place: Work) {
    if width > best.map_or(0.0, |x| x.0) {
        *best = Some((width, place));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::PyRandom;

    /// Parts that change, and copies that go their own ways, against plain lists.
    #[test]
    fn parts_in_the_order_of_their_widths() {
        let mut rng = PyRandom::from_text("one-search/ranked");
        let mut all: Vec<(Ranked, Vec<f64>, Log, Vec<u32>)> = vec![Default::default()];
        for _ in 0..20000 {
            let which = rng.choice(all.len());
            if all.len() < 6 && rng.choice(200) == 0 {
                let mut copy = all[which].clone();
                copy.2 = all[which].2.fork();
                all.push(copy);
            } else if all.len() > 1 && rng.choice(300) == 0 {
                all.swap_remove(which);
            }
            let which = rng.choice(all.len());
            let (ranked, list, log, plain) = &mut all[which];
            let (k, width) = (rng.choice(list.len().min(200) + 3), rng.choice(20) as f64 / 4.0 - 1.0);
            list.resize(list.len().max(k + 1), 0.0);
            list[k] = width;
            ranked.set(k as u32, width);
            log.push(k as u32);
            plain.push(k as u32);
            let mut sorted: Vec<(usize, f64)> = list.iter().copied().enumerate().filter(|x| x.1 > 0.0).collect();
            sorted.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
            assert_eq!(ranked.first(), sorted.first().copied());
            let least = rng.choice(18) as f64 / 4.0;
            let mut found = ranked.at_least(least).0;
            found.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
            assert_eq!(found, sorted.into_iter().filter(|x| x.1 >= least).collect::<Vec<_>>());
            let from = rng.choice(plain.len() + 1);
            assert_eq!((log.len(), log.since(from)), (plain.len(), plain[from..].iter().copied().collect::<BTreeSet<_>>().into_iter().collect()));
        }
    }

    #[test]
    fn the_first_of_the_widest_parts() {
        let mut rng = PyRandom::from_text("one-search/widest");
        let (mut widest, mut list) = (Widest::default(), Vec::new());
        for _ in 0..5000 {
            let (k, width) = (rng.choice(list.len() + 3), rng.choice(20) as f64 / 4.0 - 1.0);
            if k >= list.len() {
                list.resize(k + 1, 0.0);
            }
            list[k] = width;
            widest.set(k, width);
            let most = list.iter().copied().fold(0.0, f64::max);
            assert_eq!(widest.first(), list.iter().position(|&w| w == most).filter(|_| most > 0.0).map(|k| (k, most)));
            assert_eq!(widest.widths, Widest::of(list.iter().copied()).widths);
        }
        assert!(list.len() > 100);
    }
}
