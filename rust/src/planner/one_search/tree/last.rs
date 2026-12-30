//! Histories with one step to go (`Config::last`). What an item does there matters through its set of actions alone. So all items that are
//! settled on the same set are one entry, and so are the open ones at one state that leave the same actions possible. The bounds stay what they
//! are: an open item is charged with one law for all its states together, and each of these has mass at a single one. An open item with mass at
//! several states stays by itself.
//!
//! Which open items are behind an entry is kept beside it. When one of them loses an action, is settled or is cut, its mass moves on to other
//! entries, and the search works on the items, not on the entry.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::FxHashMap;

use super::super::{Atom, Item, Kind, Minds};
use super::plans::{weight_of, Plans};
use super::{merged, scaled, Entry, Sum, Tree};
use crate::belief::Error;

/// By item: its mass, (state, weight).
pub type Arriving = Vec<(u32, Vec<(u32, f64)>)>;

/// The open items behind the entries with one step to go.
#[derive(Clone, Default)]
pub struct Last {
    /// By item: its version when its mass was put where it is, and (history, state) for each of its places.
    places: FxHashMap<u32, (u32, Vec<(u32, u32)>)>,
    /// By history.
    at: FxHashMap<u32, Behind>,
    /// Items that have changed since.
    changed: Vec<u32>,
}

#[derive(Clone, Default)]
struct Behind {
    /// By (item, state): its weight, and the actions that were possible for it when it came.
    items: FxHashMap<(u32, u32), (f64, u32)>,
    /// By (state, possible actions).
    open: FxHashMap<(u32, u32), Group>,
}

/// The open items behind one entry.
#[derive(Clone, Default)]
struct Group {
    /// The mass of all. Those that are too small to be worked on are in it and nowhere else.
    mass: Sum,
    /// The heaviest first: by the bits of their weights, which are above 0.
    by_weight: BTreeSet<(Reverse<u64>, u32)>,
}

impl Group {
    /// How many numbers were read.
    fn put(&mut self, x: u32, weight: f64) -> usize {
        self.by_weight.insert((Reverse(weight.to_bits()), x));
        self.mass.add(weight) + self.steps()
    }

    fn take(&mut self, x: u32, weight: f64) -> usize {
        assert!(self.by_weight.remove(&(Reverse(weight.to_bits()), x)), "an item behind its entry");
        self.mass.take(weight) + self.steps()
    }

    fn steps(&self) -> usize {
        1 + (self.by_weight.len() + 1).ilog2() as usize
    }

    /// The items with their weights, the heaviest first.
    fn items(&self) -> impl Iterator<Item = (u32, f64)> {
        self.by_weight.iter().map(|x| (x.1, f64::from_bits(x.0.0)))
    }
}

impl Last {
    /// Takes over what has changed about these items. How many numbers were read.
    pub fn hear(&mut self, news: &[u32], items: &[Item]) -> usize {
        if self.places.is_empty() {
            return 0;
        }
        self.changed.extend(news.iter().copied().filter(|x| self.places.get(x).is_some_and(|place| place.0 != items[*x as usize].version)));
        news.len()
    }

    /// History `copy` is the same as `n` from now on. How many numbers were read.
    pub fn split(&mut self, n: u32, copy: u32) -> usize {
        let Some(behind) = self.at.get(&n).cloned() else { return 0 };
        for &(x, s) in behind.items.keys() {
            self.places.get_mut(&x).expect("an item with a place").1.push((copy, s));
        }
        let read = 2 * (behind.items.len() + behind.open.len());
        self.at.insert(copy, behind);
        read
    }

    /// History `n` is gone. Its places are left out when somebody asks for them.
    pub fn leave(&mut self, n: u32) {
        self.at.remove(&n);
    }

    /// Whether there are such items at history `n`.
    pub fn holds(&self, n: u32) -> bool {
        self.at.contains_key(&n)
    }

    /// An open item that is behind an entry of history `n`.
    pub fn first(&self, n: u32) -> Option<u32> {
        self.at.get(&n)?.items.keys().map(|x| x.0).min()
    }
}

impl Minds {
    /// Whether what comes to history `n` is put together.
    pub(super) fn is_last(&self, t: &Tree, n: u32) -> bool {
        self.config.last && t.nodes[n as usize].r == 1
    }

    /// The item that stands for all that are settled on these actions, or for the open ones at a state that may play them.
    fn stand_in(&mut self, agent: usize, state: Option<u32>, possible: u32) -> u32 {
        let next = self.items.len() as u32;
        let x = *self.cells[agent].sets.entry((state, possible)).or_insert(next);
        if x == next {
            let done = state.is_none();
            let certain = if done && self.config.proven { possible } else { 0 };
            self.items.push(Item { agent, level: 1, possible, certain, done, version: 0, worked: false, after: None, parts: None, kind: Kind::Set, next: FxHashMap::default() });
        }
        x
    }

    /// The same mass with the parts of a cell in its place, and one item for all that are settled on the same actions.
    pub(super) fn by_actions(&mut self, t: &Tree, mut todo: Arriving) -> Result<Arriving, Error> {
        let mut found: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
        while let Some((x, mass)) = todo.pop() {
            self.meet(x)?;
            let Item { ref parts, done, possible, .. } = self.items[x as usize];
            if let Some(parts) = parts {
                self.counts.lookups[t.level] += (parts.len() * mass.len()) as u64;
                todo.extend(parts.iter().map(|&(part, share)| (part, scaled(&mass, share))));
                continue;
            }
            let x = if done { self.stand_in(1 - t.agent, None, possible) } else { x };
            found.entry(x).or_default().extend(mass);
        }
        self.guards.adds(found.values().map(Vec::len).max().unwrap_or(0));
        Ok(found.into_iter().map(|(x, mass)| (x, merged(mass, Vec::new(), &mut self.counts.added[t.level]))).collect())
    }

    /// All mass that has come to a history, by the items that hold it now.
    pub(super) fn all_there(&mut self, t: &Tree, n: u32) -> Result<Vec<Atom>, Error> {
        let Some(whole) = &t.nodes[n as usize].whole else { return Ok(Vec::new()) };
        (self.counts.reads[t.level], self.counts.added[t.level]) = (self.counts.reads[t.level] + whole.1.len() as u64, self.counts.added[t.level] + whole.1.len() as u64);
        let mass = whole.1.chunk_by(|x, y| x.1 == y.1).map(|group| (group[0].1, group.iter().map(|x| (x.0, x.2 * whole.2)).collect())).collect();
        Ok(self.by_actions(t, mass)?.into_iter().flat_map(|(x, mass)| mass.into_iter().map(move |(s, w)| (s, x, w))).collect())
    }

    /// New mass at a history with one step to go. `left`: the (state, possible actions) that open items have left there.
    pub(super) fn arrive_last(&mut self, t: &mut Tree, n: u32, mass: Arriving, mut left: BTreeSet<(u32, u32)>) -> Result<(), Error> {
        let mut read = 0;
        for (x, mass) in self.by_actions(t, mass)? {
            let small = self.too_small(x);
            self.guards.comes(1 + mass.len());
            let item = &self.items[x as usize];
            let &[(s, w)] = &mass[..] else {
                self.arrive(t, n, x, mass)?;
                continue;
            };
            if item.done {
                self.arrive(t, n, x, mass)?;
                continue;
            }
            let behind = t.last.at.entry(n).or_default();
            let mut possible = item.possible;
            if !small {
                let there = behind.items.entry((x, s)).or_insert_with(|| {
                    t.last.places.entry(x).or_insert_with(|| (item.version, Vec::new())).1.push((n, s));
                    (0.0, item.possible)
                });
                // The mass of an item that has changed since moves as a whole, a moment from now.
                possible = there.1;
                let group = behind.open.entry((s, possible)).or_default();
                read += 2 + if there.0 > 0.0 { group.take(x, there.0) } else { 0 };
                there.0 += w;
                read += group.put(x, there.0);
            } else {
                read += 1 + behind.open.entry((s, possible)).or_default().mass.add(w);
            }
            left.insert((s, possible));
        }
        self.counts.reads[t.level] += read as u64;
        for (s, possible) in left {
            self.put(t, n, s, possible);
        }
        t.news.gained.push(n);
        Self::mark(t, n, (1 << self.side[t.agent].n) - 1);
        Ok(())
    }

    /// The entry for the open items at state `s` with these possible actions takes over what their mass is now.
    fn put(&mut self, t: &mut Tree, n: u32, s: u32, possible: u32) {
        let x = self.stand_in(1 - t.agent, Some(s), possible);
        let (own, others) = (self.side[t.agent].n, self.side[t.agent].others);
        let all = (1 << own) - 1;
        let weight = t.last.at[&n].open[&(s, possible)].mass.value();
        if weight == 0.0 {
            t.last.at.get_mut(&n).unwrap().open.remove(&(s, possible));
            _ = self.empty(t, n, x);
            return;
        }
        // The tables of the last step are the rewards, below and above.
        let table = self.side[t.agent].pair(1, s).lo;
        let row: Box<[f64]> = (0..own * others).map(|k| if possible >> (k % others) & 1 == 1 { weight * table[k] } else { 0.0 }).collect();
        self.counts.lookups[t.level] += (0..own * others).filter(|&k| possible >> (k % others) & 1 == 1 && table[k] != 0.0).count() as u64;
        let node = &mut t.nodes[n as usize];
        match node.at.get(&x) {
            Some(&e) => {
                let entry = &mut node.entries[e as usize];
                (entry.mass[0].1, entry.lo, entry.up) = (weight, row.clone(), row);
                self.refresh(t, n, e as usize, all, all);
            }
            None => {
                node.at.insert(x, node.entries.len() as u32);
                self.enter(t, n, Entry { item: x, mass: vec![(s, weight)], passed: 0, up: row.clone(), lo: row, flows: Vec::new(), alone: Box::default() });
            }
        }
    }

    /// The mass of the items that have changed goes to other entries. False if there are none.
    pub(super) fn regroup(&mut self, t: &mut Tree) -> Result<bool, Error> {
        if t.last.changed.is_empty() {
            return Ok(false);
        }
        for x in t.last.changed.clone() {
            self.meet_parts(x)?;
        }
        // From here on nothing can fail.
        let mut moving: BTreeMap<u32, (Arriving, BTreeSet<(u32, u32)>)> = BTreeMap::new();
        let mut read = 0;
        for x in std::mem::take(&mut t.last.changed) {
            for (n, s) in t.last.places.remove(&x).map_or(Vec::new(), |place| place.1) {
                read += 1;
                let Some(behind) = t.last.at.get_mut(&n) else { continue };
                let (weight, possible) = behind.items.remove(&(x, s)).expect("an item at its place");
                read += behind.open.get_mut(&(s, possible)).expect("the mass at this place").take(x, weight);
                let (mass, left) = moving.entry(n).or_default();
                mass.push((x, vec![(s, weight)]));
                left.insert((s, possible));
            }
        }
        self.counts.reads[t.level] += read as u64;
        for (n, (mass, left)) in moving {
            self.arrive_last(t, n, mass, left)?;
        }
        Ok(true)
    }

    /// The width of what is open at history `n` with one step to go, in these plans; with `Tree::fall` the largest probability of an open item there.
    pub(super) fn open_last(&self, t: &Tree, plans: &Plans, n: u32) -> f64 {
        let (own, node) = (self.side[t.agent].n, &t.nodes[n as usize]);
        if t.fall.is_some() {
            return self.units(t, plans, n).into_iter().map(|(unit, group)| unit * group.items().next().unwrap().1).fold(0.0, f64::max);
        }
        plans.of(n).iter().flatten().map(|&(a, weight)| weight * (node.sum(3 * own + a) - node.sum(2 * own + a))).sum()
    }

    /// The groups of open items at history `n` with one step to go, and what a weight of 1 is worth in each.
    fn units<'a>(&self, t: &'a Tree, plans: &Plans, n: u32) -> Vec<(f64, &'a Group)> {
        let own = self.side[t.agent].n;
        let node = &t.nodes[n as usize];
        let groups = t.last.at[&n].open.iter().filter(|x| !x.1.by_weight.is_empty());
        let unit = |state: u32, possible: u32| {
            let e = node.at[&self.cells[1 - t.agent].sets[&(Some(state), possible)]] as usize;
            let (ends, whole) = (&node.ends[2 * own * e..2 * own * (e + 1)], node.entries[e].mass[0].1);
            plans.of(n).iter().flatten().map(|&(a, weight)| weight_of(t, weight * (ends[own + a] - ends[a]), || weight * whole)).sum::<f64>() / whole
        };
        groups.map(|(&(state, possible), group)| (unit(state, possible), group)).collect()
    }

    /// With `Tree::fall`: the open items at histories with one step to go that these plans meet at one of them with at least this probability.
    pub(super) fn likely_last(&mut self, t: &Tree, plans: &Plans, least: f64) -> Vec<u32> {
        let (mut items, mut read) = (Vec::new(), 0);
        for (n, likeliest) in plans.widest_last(0.0) {
            if likeliest < least {
                break;
            }
            let groups = self.units(t, plans, n);
            read += 8 * groups.len();
            let old = items.len();
            items.extend(groups.into_iter().flat_map(|(unit, group)| group.items().take_while(move |x| unit * x.1 >= least).map(|x| x.0)));
            read += 2 * (items.len() - old);
        }
        self.counts.reads[t.level] += read as u64;
        items.sort_unstable();
        items.dedup();
        items
    }

    /// The widest items at that history with one step to go whose open part in these plans is the widest: those with at least half of the largest
    /// width there. And this width. If it is at most `narrow`, the next history is asked.
    pub(super) fn widest_last(&mut self, t: &Tree, plans: &Plans, narrow: f64) -> Option<(Vec<u32>, f64)> {
        let own = self.side[t.agent].n;
        let mut here = plans.widest_last(narrow);
        let mut read = 0;
        let mut found = None;
        while let Some((n, _)) = here.next() {
            let node = &t.nodes[n as usize];
            let behind = &t.last.at[&n];
            // What a weight of 1 is worth, for each entry.
            let mut groups: Vec<(f64, &Group)> = Vec::with_capacity(behind.open.len());
            let mut widest = 0.0;
            for (&(s, possible), group) in behind.open.iter().filter(|x| !x.1.by_weight.is_empty()) {
                let e = node.at[&self.cells[1 - t.agent].sets[&(Some(s), possible)]] as usize;
                let ends = &node.ends[2 * own * e..2 * own * (e + 1)];
                let unit = plans.of(n).iter().flatten().map(|&(a, weight)| weight * (ends[own + a] - ends[a])).sum::<f64>() / node.entries[e].mass[0].1;
                widest = f64::max(widest, unit * group.items().next().unwrap().1);
                groups.push((unit, group));
            }
            read += 8 * groups.len();
            if widest > narrow {
                let mut items: Vec<(f64, u32)> = Vec::new();
                for (unit, group) in groups {
                    items.extend(group.items().map(|(x, weight)| (unit * weight, x)).take_while(|x| x.0 >= 0.5 * widest));
                }
                read += 2 * items.len();
                items.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
                let mut items: Vec<u32> = items.into_iter().map(|x| x.1).collect();
                items.dedup();
                found = Some((items, widest));
                break;
            }
        }
        drop(here);
        self.counts.reads[t.level] += read as u64;
        found
    }

    /// Every item behind an entry has the possible actions of the entry, and all mass that has come to a history is in its entries.
    #[cfg(test)]
    pub fn check_last(&self, t: &Tree) -> Result<(), String> {
        if !t.last.changed.is_empty() {
            return Err("items have changed and nobody has moved their mass".into());
        }
        for (&n, behind) in &t.last.at {
            let node = &t.nodes[n as usize];
            let mut left: FxHashMap<(u32, u32), f64> = behind.open.iter().map(|(k, group)| (*k, group.mass.value())).collect();
            for (&(x, s), &(weight, possible)) in &behind.items {
                let item = &self.items[x as usize];
                if item.done || item.parts.is_some() || item.possible != possible || self.too_small(x) || !t.last.places[&x].1.contains(&(n, s)) {
                    return Err(format!("history {n}: item {x} is not where it belongs"));
                }
                *left.get_mut(&(s, possible)).ok_or("an item behind no entry")? -= weight;
            }
            if let Some((k, w)) = left.iter().find(|x| *x.1 < -1e-12) {
                return Err(format!("history {n}: the items behind the entry of {k:?} have {w} more than the entry"));
            }
            if behind.open.values().map(|group| group.by_weight.len()).sum::<usize>() != behind.items.len() {
                return Err(format!("history {n}: {} items are behind its entries, not those in their lists", behind.items.len()));
            }
            for (&(s, possible), group) in &behind.open {
                let e = node.at[&self.cells[1 - t.agent].sets[&(Some(s), possible)]] as usize;
                if node.entries[e].mass != [(s, group.mass.value())] {
                    return Err(format!("history {n}: entry {e} has not the mass of its items"));
                }
            }
        }
        for (n, node) in t.nodes.iter().enumerate().filter(|x| self.is_last(t, x.0 as u32)) {
            let mass: f64 = node.entries.iter().flat_map(|e| e.mass.iter().map(|m| m.1)).sum();
            if let Some(whole) = node.whole.as_ref().filter(|whole| (whole.2 - mass).abs() > 1e-12 * whole.2) {
                return Err(format!("history {n}: a mass of {} has come and {mass} is there", whole.2));
            }
            if let Some(entry) = node.entries.iter().find(|e| !e.mass.is_empty() && (self.items[e.item as usize].done || e.mass.len() == 1) && !matches!(self.items[e.item as usize].kind, Kind::Set)) {
                return Err(format!("history {n}: item {} has an entry of its own", entry.item));
            }
        }
        Ok(())
    }
}
