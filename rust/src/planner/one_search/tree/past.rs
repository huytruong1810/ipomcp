//! The own steps before the decision.
//!
//! A search may begin before the decision, with the agent's own steps so far. The mass of an item that was not settled at one of those steps
//! waits there. It enters the root's margins through the steps since, as a part of the difference of two own actions: what the item did then
//! is one of its possible actions, what the other did after that is the worst for this difference and for each state. While such mass waits,
//! all masses carry the probability of what the agent has seen, and the search works on the leader and its rival alone.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::rc::Rc;

use indexmap::IndexMap;
use rustc_hash::FxHashMap;

use super::super::{bits, Item, Minds};
use super::plans::Widest;
use super::{extremes, merged, worst_action, worst_of, Place, Tree, Work, NOW};
use crate::belief::Error;
use crate::num::max;

/// The mass of one item that waits at an own step of the past.
#[derive(Clone)]
pub struct Late {
    pub item: u32,
    /// How many own steps ago.
    pub since: usize,
    /// (state, weight), sorted by state.
    pub mass: Vec<(u32, f64)>,
    /// Two rows by the item's action then: bounds on the probability of what the agent has seen since, and on the part in the difference of
    /// the two own actions of `Past::pair`.
    pub lo: Box<[f64]>,
    pub up: Box<[f64]>,
    /// The ends of both over the actions that are possible for the item: lower and upper of the first row, lower and upper of the second.
    pub ends: [f64; 4],
}

#[derive(Clone, Default)]
pub struct Past {
    /// (action, observation), the first step first.
    pub steps: Vec<(usize, u32)>,
    /// In the order of arrival; None for mass that has gone on.
    late: Vec<Option<Box<Late>>>,
    /// Those that wait, by (steps since, number), the earliest step first; and the ones among them whose item is settled.
    waiting: BTreeSet<(Reverse<usize>, u32)>,
    ready: BTreeSet<(Reverse<usize>, u32)>,
    /// By (steps since, item) the number of the mass that waits there.
    at: FxHashMap<(usize, u32), u32>,
    /// `Late::ends` added up over all that wait, how often one of them has changed since they were added up anew, and the widths of the parts.
    sums: [f64; 4],
    changes: usize,
    widths: Widest,
    /// The two own actions whose difference the second rows belong to; for the lower and the upper rows the policy behind them, and the masses
    /// that have come since.
    pair: Option<(usize, usize)>,
    weighed: [Option<u32>; 2],
    new: [Vec<u32>; 2],
    /// `Minds::ahead` by (steps since, own actions x and b, state, whether the upper end), with the policy that the row belongs to.
    ahead: FxHashMap<(usize, usize, usize, u32, bool), (u32, Rc<[f64]>)>,
    /// Only the margins that are needed are computed. How many changes there were; by own action at the root the last one of its plan; by
    /// `[x * n + b]` the last one before the margins of the two were computed.
    now: u64,
    touched: Vec<u64>,
    compared: Vec<u64>,
}

impl Past {
    pub fn new(steps: Vec<(usize, u32)>, n: usize) -> Past {
        Past { steps, now: 1, touched: vec![1; n], compared: vec![0; n * n], ..Past::default() }
    }

    pub fn late(&self, k: u32) -> Option<&Late> {
        self.late[k as usize].as_deref()
    }

    /// The masses that wait, the earliest step first.
    pub fn waiting(&self) -> impl Iterator<Item = &Late> {
        self.waiting.iter().map(|w| self.late(w.1).expect("mass that waits"))
    }

    /// The same in the order of their arrival.
    #[cfg(test)]
    pub fn in_order(&self) -> impl Iterator<Item = &Late> {
        self.late.iter().filter_map(|late| late.as_deref())
    }

    /// The item of the first one.
    pub fn first(&self) -> Option<u32> {
        self.waiting().next().map(|late| late.item)
    }

    /// `Late::ends` of the mass of an item that waits `since` steps ago.
    pub fn ends_of(&self, item: u32, since: usize) -> [f64; 4] {
        self.at.get(&(since, item)).and_then(|&k| self.late(k)).map_or([0.0; 4], |late| late.ends)
    }

    /// Its width in the difference of the two own actions that were weighed last.
    pub fn width_of(&self, item: u32, since: usize) -> f64 {
        let ends = self.ends_of(item, since);
        ends[3] - ends[2]
    }

    /// Something has changed for these own actions at the root.
    pub fn touch(&mut self, actions: u32) {
        self.now += 1;
        bits(actions).for_each(|a| self.touched[a] = self.now);
    }

    /// The part of all that waits in the lower end of value(x) - value(b).
    pub fn part(&self, x: usize, b: usize) -> f64 {
        match self.pair {
            _ if self.waiting.is_empty() => 0.0,
            Some((least, most)) if (least, most) == (x, b) => self.sums[2],
            Some((least, most)) if (least, most) == (b, x) => -self.sums[3],
            _ => panic!("the past was not weighed for this pair"),
        }
    }

    fn measure(&mut self, k: u32, ends: [f64; 4]) -> usize {
        let late = self.late[k as usize].as_mut().expect("mass that waits");
        let old = std::mem::replace(&mut late.ends, ends);
        (0..4).for_each(|j| self.sums[j] += ends[j] - old[j]);
        self.changes += 1;
        8 + self.widths.set(k as usize, ends[3] - ends[2])
    }

    /// What is kept is what a new start finds, up to rounding.
    #[cfg(test)]
    pub fn check(&self) -> Result<(), String> {
        for j in 0..4 {
            let sum: f64 = self.waiting().map(|late| late.ends[j]).sum();
            let room = 1e-10 * self.waiting().map(|late| late.ends[j].abs()).fold(1e-3, max);
            if (sum - self.sums[j]).abs() > room {
                return Err(format!("sum {j} over the past is {} and {sum} after a new start", self.sums[j]));
            }
        }
        let widest = self.waiting().map(|late| late.ends[3] - late.ends[2]).fold(0.0, max);
        if self.widths.first().map_or(0.0, |w| w.1) != widest || self.at.len() != self.waiting.len() {
            return Err(format!("the widest part of the past is {widest}, not {:?}", self.widths.first()));
        }
        Ok(())
    }

    /// Sums that change one part at a time drift by rounding: after as many changes as there are parts they are added up anew.
    fn add_up(&mut self) -> usize {
        if self.changes <= self.waiting.len() + 8 && !self.waiting.is_empty() { 0 } else { self.add_all() }
    }

    pub fn add_all(&mut self) -> usize {
        self.changes = 0;
        self.sums = self.waiting().fold([0.0; 4], |sums, late| [0, 1, 2, 3].map(|j| sums[j] + late.ends[j]));
        4 * self.waiting.len()
    }
}

impl Minds {
    /// Whether mass waits at steps of the past.
    pub fn waits(t: &Tree) -> bool {
        !t.past.waiting.is_empty()
    }

    /// The smallest and the largest probability of what the agent has seen in the past.
    pub fn reach(&self, t: &Tree) -> (f64, f64) {
        if Self::waits(t) { (t.arrived + t.past.sums[0], t.arrived + t.past.sums[1]) } else { (t.arrived, t.arrived) }
    }

    /// New mass of one item, `since` own steps ago.
    pub(super) fn arrive_late(&mut self, t: &mut Tree, since: usize, item: u32, mass: Vec<(u32, f64)>) -> Result<(), Error> {
        self.meet(item)?;
        if since == NOW {
            t.arrived += mass.iter().map(|x| x.1).sum::<f64>();
            return self.arrive(t, 0, item, mass);
        }
        let others = self.side[t.agent].others;
        let k = match t.past.at.get(&(since, item)) {
            Some(&k) => k,
            None => {
                let k = t.past.late.len() as u32;
                let rows = || vec![0.0; 2 * others].into_boxed_slice();
                t.past.late.push(Some(Box::new(Late { item, since, mass: Vec::new(), lo: rows(), up: rows(), ends: [0.0; 4] })));
                t.past.at.insert((since, item), k);
                t.past.waiting.insert((Reverse(since), k));
                k
            }
        };
        let Item { done, version, possible, .. } = self.items[item as usize];
        if !done {
            let place = t.places.entry(item).or_insert_with(|| Place { version, possible, r: usize::MAX, ..Place::default() });
            if std::mem::take(&mut place.r) > 0 {
                t.apart.push(item);
            }
            if !place.late.contains(&k) {
                place.late.push(k);
            }
        }
        let mut late = t.past.late[k as usize].take().expect("mass that waits");
        for &(s, w) in &mass {
            for (row, upper) in [(&mut late.up, true), (&mut late.lo, false)] {
                // Mass that is settled before anybody asks how likely the past is needs no better bounds than 0 and 1.
                if (self.config.open_past || self.is_stranger(item)) && !done {
                    let chance = self.ahead(t, since, 0, 0, s, upper);
                    row.iter_mut().zip(chance.iter()).for_each(|(v, p)| *v += w * p);
                    self.counts.lookups[t.level] += others as u64;
                } else if upper {
                    row[..others].iter_mut().for_each(|v| *v += w);
                }
            }
        }
        late.mass = merged(std::mem::take(&mut late.mass), mass);
        t.past.late[k as usize] = Some(late);
        t.past.new.iter_mut().for_each(|new| new.push(k));
        self.measure(t, k);
        Self::mark(t, 0, (1 << self.side[t.agent].n) - 1);
        Ok(())
    }

    /// The rows of mass that waits in the past, or its item, have changed.
    pub(super) fn measure(&mut self, t: &mut Tree, k: u32) {
        let others = self.side[t.agent].others;
        let late = t.past.late(k).expect("mass that waits");
        let item = &self.items[late.item as usize];
        let ends = |row: usize| (extremes(|k| late.lo[row * others + k], item).0, extremes(|k| late.up[row * others + k], item).1);
        let (chance, part) = (ends(0), ends(1));
        t.news.late.push(late.item);
        t.news.stirred += 1;
        if item.done {
            t.past.ready.insert((Reverse(late.since), k));
        }
        self.counts.reads[t.level] += (4 * others + t.past.measure(k, [chance.0, chance.1, part.0, part.1]) + t.past.add_up()) as u64;
        #[cfg(test)]
        t.past.sums.iter_mut().zip([1.0, -1.0, 1.0, -1.0]).for_each(|(sum, sign)| *sum += sign * self.skew * self.largest[t.agent]);
    }

    /// The mass that a stranger has left at a step of the past.
    pub(super) fn thin_late(&mut self, t: &mut Tree, since: usize, item: u32, mass: Vec<(u32, f64)>) {
        let others = self.side[t.agent].others;
        let k = t.past.at[&(since, item)];
        let mut late = t.past.late[k as usize].take().expect("mass that waits");
        for (row, upper) in [(&mut late.up, true), (&mut late.lo, false)] {
            row.fill(0.0);
            for &(s, w) in &mass {
                let chance = self.ahead(t, since, 0, 0, s, upper);
                row.iter_mut().zip(chance.iter()).for_each(|(v, p)| *v += w * p);
                self.counts.lookups[t.level] += others as u64;
            }
        }
        late.mass = mass;
        t.past.late[k as usize] = Some(late);
        t.past.new.iter_mut().for_each(|new| new.push(k));
        self.measure(t, k);
        Self::mark(t, 0, (1 << self.side[t.agent].n) - 1);
    }

    /// The mass of a settled item goes on by one step.
    pub(super) fn go_on(&mut self, t: &mut Tree) -> Result<bool, Error> {
        let Some(&(Reverse(since), k)) = t.past.ready.first() else { return Ok(false) };
        let late = t.past.late(k).expect("mass that waits");
        let (item, mass) = (late.item, late.mass.clone());
        let (a, o) = t.past.steps[t.past.steps.len() - since];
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
        for &next in after.keys() {
            self.meet(next)?;
        }
        // From here on nothing can fail.
        t.past.measure(k, [0.0; 4]);
        t.past.late[k as usize] = None;
        t.past.at.remove(&(since, item));
        t.past.waiting.remove(&(Reverse(since), k));
        t.past.ready.remove(&(Reverse(since), k));
        self.counts.reads[t.level] += (8 + t.past.add_up()) as u64;
        t.news.late.push(item);
        t.news.stirred += 1;
        for (next, mass) in after {
            self.arrive_late(t, since - 1, next, merged(mass, Vec::new()))?;
        }
        Self::mark(t, 0, (1 << self.side[t.agent].n) - 1);
        Ok(true)
    }

    /// From state `s`, `since` steps ago, by what the other did then: a bound on the return of own action `x` now less that of `b`, times the
    /// probability of what the agent has seen since. For the lower end `x` is followed by the lower policy, `b` has its upper value, and the
    /// other does the worst for this difference in each state later on; the upper end is the lower one of `b` and `x` with the other sign.
    /// For `x` = `b` a bound on the probability alone.
    fn ahead(&mut self, t: &mut Tree, since: usize, x: usize, b: usize, s: u32, upper: bool) -> Rc<[f64]> {
        let policy = if x == b { 0 } else { t.below[if upper { b } else { x }] };
        if let Some((at, row)) = t.past.ahead.get(&(since, x, b, s, upper))
            && *at == policy
        {
            return row.clone();
        }
        let others = self.side[t.agent].others;
        let mut row = vec![1.0; others];
        if since > NOW {
            let (a, o) = t.past.steps[t.past.steps.len() - since];
            for (k, value) in row.iter_mut().enumerate() {
                *value = 0.0;
                for next in self.side[t.agent].event(s, a, k).next.iter() {
                    if let Some(&(_, p)) = next.own.iter().find(|y| y.0 == o) {
                        let later = self.ahead(t, since - 1, x, b, next.to, upper);
                        *value += next.p * p * if upper { later.iter().copied().fold(f64::NEG_INFINITY, max) } else { worst_of(&later) };
                        self.counts.vectors[t.level] += 1;
                        self.counts.reads[t.level] += others as u64;
                    }
                }
            }
        } else if x != b {
            let rival = if upper { x } else { b } * others;
            row.copy_from_slice(&self.side[t.agent].pair(self.horizon, s).up[rival..rival + others]);
            for (k, value) in row.iter_mut().enumerate() {
                *value = if upper { *value - self.returns(t, 0, b, s, k) } else { self.returns(t, 0, x, s, k) - *value };
            }
            self.counts.lookups[t.level] += others as u64;
        }
        let row: Rc<[f64]> = row.into();
        t.past.ahead.insert((since, x, b, s, upper), (policy, row.clone()));
        row
    }

    /// For all mass that waits in the past: both ends of its part in the difference of `x` and `b`, by the action of its item. A row whose
    /// policy is still the same is kept.
    pub(super) fn weigh(&mut self, t: &mut Tree, x: usize, b: usize) {
        let others = self.side[t.agent].others;
        // The two directions of a pair hold the same.
        let (x, b) = (x.min(b), x.max(b));
        let same = t.past.pair.replace((x, b)) == Some((x, b));
        for upper in [false, true] {
            let policy = Some(t.below[if upper { b } else { x }]);
            let new = std::mem::take(&mut t.past.new[upper as usize]);
            let known = std::mem::replace(&mut t.past.weighed[upper as usize], policy) == policy;
            let mut which = if same && known { new } else { t.past.waiting.iter().map(|w| w.1).collect() };
            self.counts.reads[t.level] += which.len() as u64;
            which.sort_unstable();
            which.dedup();
            for k in which {
                let Some(mut late) = t.past.late[k as usize].take() else { continue };
                let mut row = vec![0.0; others];
                for &(s, w) in &late.mass {
                    let ahead = self.ahead(t, late.since, x, b, s, upper);
                    row.iter_mut().zip(ahead.iter()).for_each(|(v, d)| *v += w * d);
                }
                self.counts.lookups[t.level] += (late.mass.len() * others) as u64;
                (if upper { &mut late.up } else { &mut late.lo })[others..].copy_from_slice(&row);
                t.past.late[k as usize] = Some(late);
                self.measure(t, k);
            }
        }
    }

    /// Rows of the past that are held to belong to the present plans of agent i are those that a new start finds for these plans.
    #[cfg(test)]
    pub(super) fn check_rows(&mut self, t: &Tree) -> Result<(), String> {
        let Some((x, b)) = t.past.pair.filter(|_| Self::waits(t)) else { return Ok(()) };
        let (others, near) = (self.side[t.agent].others, 1e-10 * self.largest[t.agent]);
        let mut copy = t.clone();
        copy.past.ahead.clear();
        for upper in [false, true] {
            if t.past.weighed[upper as usize] != Some(t.below[if upper { b } else { x }]) {
                continue;
            }
            for &(_, k) in t.past.waiting.iter().filter(|w| !t.past.new[upper as usize].contains(&w.1)) {
                let late = t.past.late(k).expect("mass that waits");
                let mut row = vec![0.0; others];
                for &(s, w) in &late.mass {
                    let ahead = self.ahead(&mut copy, late.since, x, b, s, upper);
                    row.iter_mut().zip(ahead.iter()).for_each(|(v, d)| *v += w * d);
                }
                let kept = &(if upper { &late.up } else { &late.lo })[others..];
                if row.iter().zip(kept).any(|(v, w)| (v - w).abs() > near) {
                    return Err(format!("the past {k}, {} steps ago, is weighed as {kept:?} for {x} and {b}, and as {row:?} after a new start", late.since));
                }
            }
        }
        Ok(())
    }

    /// While mass waits in the past: the margins of the leader and its rival are computed for the present plans, until those that lead by
    /// what is proven so far are up to date. At first every margin is computed once.
    pub fn freshen(&mut self, t: &mut Tree, one: bool) {
        if !Self::waits(t) {
            return;
        }
        if t.past.compared.iter().all(|&at| at == 0) {
            self.compare_all(t);
        }
        while !Self::finished(t, one) {
            let (x, b) = self.leader(t);
            if !self.compare(t, x, b) {
                return;
            }
        }
    }

    pub(super) fn compare_all(&mut self, t: &mut Tree) {
        let n = self.side[t.agent].n;
        (0..n).flat_map(|b| (0..b).map(move |x| (x, b))).for_each(|(x, b)| _ = self.compare(t, x, b));
    }

    /// Computes the margins of two actions, one over the other and back, unless they are up to date. False if they were.
    pub(super) fn compare(&mut self, t: &mut Tree, x: usize, b: usize) -> bool {
        let n = self.side[t.agent].n;
        if t.past.compared[x * n + b] >= t.past.touched[x].max(t.past.touched[b]) {
            return false;
        }
        self.weigh(t, x, b);
        (t.past.compared[x * n + b], t.past.compared[b * n + x]) = (t.past.now, t.past.now);
        self.margins(t, &[(x, b), (b, x)]);
        self.conclude(t, &[(x, b), (b, x)]);
        true
    }

    /// Neither `x` nor `b` can be proven better while the past alone is wider than what either can still lead by. Then the widest part of the
    /// past is the next work: what is done in the look-ahead before may be for beliefs and plans that the past will change.
    pub(super) fn past_first(&mut self, t: &Tree, x: usize, b: usize, narrow: f64) -> Option<Work> {
        let n = self.side[t.agent].n;
        // The pair is up to date: these are the two ends of the difference of its values.
        let (least, most) = (t.latest[x * n + b], -t.latest[b * n + x]);
        let (k, width) = if self.restarts(t) { self.widest_late(t)? } else { t.past.widths.first()? };
        (t.past.sums[3] - t.past.sums[2] > max(most, -least) && width > narrow).then(|| {
            let late = t.past.late(k as u32).expect("mass that waits");
            Work::Item(late.item, self.worst_late(t, late, x))
        })
    }

    /// The widest part of the past that work can still narrow.
    fn widest_late(&mut self, t: &Tree) -> Option<(usize, f64)> {
        self.counts.reads[t.level] += t.past.waiting.len() as u64;
        let open = t.past.waiting.iter().filter_map(|w| t.past.late(w.1).map(|late| (w.1 as usize, late))).filter(|w| !self.items[w.1.item as usize].still);
        open.map(|(k, late)| (k, late.ends[3] - late.ends[2])).reduce(|x, y| if y.1 > x.1 { y } else { x })
    }

    /// The action of the item that is worst for `x`, one of the two own actions compared last.
    pub(super) fn worst_late(&self, t: &Tree, late: &Late, x: usize) -> usize {
        let others = self.side[t.agent].others;
        let first = t.past.pair.is_some_and(|pair| pair.0 == x);
        worst_action(|k| if first { late.lo[others + k] } else { -late.up[others + k] }, &self.items[late.item as usize])
    }

    /// `reach`, and with `pair` the lower end of the part of all that waits in value(x) - value(b), worked out anew from the rows.
    pub fn late_afresh(&self, t: &Tree, pair: Option<(usize, usize)>) -> ((f64, f64), f64) {
        let others = self.side[t.agent].others;
        let (mut reach, mut part) = ((t.arrived, t.arrived), 0.0);
        for late in t.past.waiting() {
            let item = &self.items[late.item as usize];
            reach = (reach.0 + extremes(|k| late.lo[k], item).0, reach.1 + extremes(|k| late.up[k], item).1);
            part += match pair {
                None => 0.0,
                Some(pair) if t.past.pair == Some(pair) => extremes(|k| late.lo[others + k], item).0,
                Some(pair) if t.past.pair == Some((pair.1, pair.0)) => -extremes(|k| late.up[others + k], item).1,
                _ => panic!("the past was not weighed for this pair"),
            };
        }
        (reach, part)
    }

    /// The search after own steps: from (steps since, item, mass), all of one scale.
    pub fn plant_later(&mut self, agent: usize, level: usize, steps: Vec<(usize, u32)>, mass: Vec<(usize, u32, Vec<(u32, f64)>)>) -> Result<Tree, Error> {
        let mut t = self.sprout(agent, level, steps);
        for (since, item, mass) in mass {
            self.arrive_late(&mut t, since, item, mass)?;
        }
        self.settle(&mut t)?;
        Ok(t)
    }

    /// The own observations after `a` that mass of earlier steps or of now can lead to, whatever the items do.
    pub(super) fn causes(&mut self, t: &Tree, a: usize, waits: &[(usize, u32, Vec<(u32, f64)>)]) -> Vec<u32> {
        let others = self.side[t.agent].others;
        let mut found: Vec<u32> = Vec::new();
        for (since, item, mass) in waits {
            // `since` counts this step already.
            let mut states: Vec<u32> = mass.iter().map(|x| x.0).collect();
            let mut law = self.items[*item as usize].possible;
            for k in (1..=*since).rev() {
                let step = if k == 1 { None } else { Some(t.past.steps[t.past.steps.len() + 1 - k]) };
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
