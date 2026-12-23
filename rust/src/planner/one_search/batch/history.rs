//! The histories of the search by batches: their mass, their bounds by the tables and by what has gone on.
//!
//! A round goes on with the histories of the round before it; where a model stands open that has been solved since, what went on from there is forgotten
//! (`Minds::look_over`), and if that is the root, the round begins with the root alone. Histories with the same mass are one, and so are states that lead on
//! in the same way (`Side::first`). What the tables say about a unit of mass is worked out once in a decision for the same states, steps to go and possible actions
//! (`Unit`). Masses are multiplied by rewards that are not zero alone (`lists.rs`): in the expected reward of an action that goes on, and at the last
//! step, where the tables hold the expected rewards.
//!
//! What is counted. A product counts one with its place in a sum. Every mass or number of a sum without products counts one unless it stands alone, as in
//! the other programs. A stored number that is read again since something behind it has changed counts one, for all that is asked of it then. A belief that
//! has been put together counts three for each mass (`Counts::scaled`, `Counts::equal`). What is only moved, sorted or found by a key does not count.

#[cfg(test)]
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::super::{bits, by_model, distance, joined, mark_of, quantized, Atom, Error, Item, Minds, SAME};
use super::super::tree::Onward;
use super::Meets;
use crate::num::{argmax, max};
use crate::planner::level_one::all_of;
#[cfg(test)]
use super::super::Kind;
#[cfg(test)]
use super::Begin;
#[cfg(test)]
use crate::num::min;

/// What the tables say about a unit of mass at these states whose models may play the actions `possible`.
pub(super) struct Unit {
    /// Of total 1.
    states: Vec<(u32, f64)>,
    pub possible: u32,
    /// The upper values, `[a * others + k]`.
    up: Vec<f64>,
    /// By own action, over the possible ones: the smallest lower value, the largest upper value, and the means of both.
    least: Vec<f64>,
    most: Vec<f64>,
    mean: Vec<(f64, f64)>,
    /// The own actions for which the first two are not both zero, as they can be at the last step.
    pays: u32,
    /// Where a search begins, `[x * own + b]`: the smallest lead of x over b, the models playing one action against both.
    leads: Vec<f64>,
}

/// Open models at a history with their mass at the same states, in the same proportions, and with the same possible actions: all those with mass at one
/// state only, or one model.
#[cfg_attr(test, derive(Clone))]
pub(super) struct Cell {
    unit: Rc<Unit>,
    mass: f64,
    /// The models with their mass.
    pub models: Vec<(u32, f64)>,
    /// By own action that has gone on: what the lower policy returns for the mass, by the action of the models.
    returns: Vec<(usize, Vec<f64>)>,
}

/// What is known about an own action at a history. Bounds are pairs (lower, upper).
#[derive(Clone, Default)]
pub(super) struct Act {
    /// The settled mass by the tables; the open mass; and the settled mass once it has gone on.
    pub table: (f64, f64),
    pub open: (f64, f64),
    went: (f64, f64),
    pub lo: f64,
    pub up: f64,
    /// Once it has gone on: its expected reward, the histories behind it with their parts of the mass, and the same by own observation.
    reward: f64,
    pub kids: Vec<(u32, f64)>,
    pub seen: Vec<(u32, u32, f64)>,
}

/// A history of the agent: its mass, scaled to 1, and what is known about its values.
#[cfg_attr(test, derive(Clone))]
pub(super) struct Story {
    pub r: usize,
    /// The next one with the same `mark_of`, or `NONE`.
    alike: u32,
    /// The number of the list of `by_law`, once it was asked for (`lists.rs`).
    list: Option<u32>,
    /// `Config::threshold`: the open models with their parts of the whole mass, the most likely last, once they were asked for; and whether one of them has been
    /// solved since the history was read.
    shares: Option<Vec<(u32, f64)>>,
    pub old: bool,
    /// The round in which it was made, or the last one that has looked it over.
    pub round: u32,
    /// For the checks: the round in which its mass went on first.
    #[cfg(test)]
    since: u32,
    /// Models that are not told apart here, since all of them are solved before their mass goes on; and how many models of their level were known when these
    /// were last asked for (`Config::look_again`).
    unsolved: Vec<u32>,
    asked: u64,
    pub atoms: Rc<[Atom]>,
    /// The settled mass by state and by the law of the models, wherever an action can go on: before the last step, and at the root of a model, whose followers
    /// are asked for with one step in all too.
    by_law: Vec<(u32, u32, f64)>,
    pub cells: Vec<Cell>,
    /// By own action.
    pub acts: Vec<Act>,
    /// At a root: the open mass in the difference of two actions, `[x * own + b]`, its lower end.
    pub gaps: Vec<f64>,
    /// The own actions that have gone on.
    pub opened: u32,
    above: Vec<(u32, usize)>,
    stale: u32,
    /// The largest upper value.
    top: f64,
    /// The own actions of the lower and of the upper plan.
    pub act_lo: usize,
    pub act_up: usize,
}

#[derive(Default)]
#[cfg_attr(test, derive(Clone))]
pub struct Graph {
    pub(super) stories: Vec<Story>,
    /// By steps to go and mass the first history; `Story::alike` leads to the others.
    index: FxHashMap<(usize, u64), u32>,
    /// No mass, for a history that is let go or taken out.
    nothing: Rc<[Atom]>,
    /// Where every open model stands: the number of its last line in `stands`, counted from 1, or 0; and there a history and the line before.
    left: Vec<u32>,
    stands: Vec<(u32, u32)>,
    /// The number of the round.
    pub round: u32,
    /// The pairs of a state and a model at histories with one step to go. None are counted with two steps in all: there the models after the first are
    /// made from this mass.
    last: usize,
    stale: BTreeSet<(usize, u32)>,
    /// `Returns::blind` of the last `charge`.
    blind: BTreeMap<(u32, usize, u32), usize>,
}

/// No history.
const NONE: u32 = u32::MAX;

/// Space that is used again for every history; nothing in it is known from one to the next.
#[derive(Default)]
pub(super) struct Space {
    /// By (state, possible actions): the mass of solved models, and that of open ones with mass at one state only; and other mass by state.
    settled: Vec<((u32, u32), f64)>,
    alone: Vec<((u32, u32), (u32, f64))>,
    together: Vec<(u32, f64)>,
    places: Vec<(u32, u32)>,
    /// What goes on from a history, and the same by own observation: (item and state in one word, weight).
    onward: Onward,
    behind: BTreeMap<u32, Vec<(u64, f64)>>,
}

/// By agent, steps to go, possible actions and rounded probabilities of the states.
pub(super) type Units = FxHashMap<(usize, usize, u32, Box<[(u32, u64)]>), Vec<Rc<Unit>>>;

/// The same for mass at one state, by agent, steps to go and possible actions in one word, and by state.
pub(super) type UnitsAtOne = FxHashMap<(u32, u32), Rc<Unit>>;

/// Returns of the lower policy from a state: (history, own action, state, the other's action) and the worst over the latter.
#[derive(Default)]
struct Returns {
    each: FxHashMap<(u32, usize, u32, usize), f64>,
    /// By place (a history, or what only open mass brings) and state.
    worst: FxHashMap<((u32, usize, u32), u32), f64>,
    /// What the agent repeats behind an observation that only open mass can cause: (history, own action, observation).
    blind: BTreeMap<(u32, usize, u32), usize>,
}

/// What a history does in a proof: the action of the lower policy; for every action that has gone on, where it goes on by observation, and what it
/// repeats behind the observations that only open mass can cause; and the models that were open.
pub struct Page {
    pub act: usize,
    pub opened: Vec<(usize, Vec<(u32, u32)>, Vec<(u32, usize)>)>,
    pub waits: Vec<u32>,
}

/// Masses by key, those of the same one added up in the order in which they come; and how many were added up. One that stands alone is not among them.
fn summed<K: Ord + Copy>(all: &mut Vec<(K, f64)>) -> u64 {
    all.sort_by_key(|x| x.0);
    let added = all.chunk_by(|x, y| x.0 == y.0).map(|same| all_of(same.len())).sum();
    all.dedup_by(|x, first| {
        let same = x.0 == first.0;
        if same {
            first.1 += x.1;
        }
        same
    });
    added
}

/// Mass and rows merged here are the same up to this part of `SAME`.
const CLOSE: f64 = SAME / 2.0;

/// The smallest value over these actions.
pub(super) fn least(among: u32, value: impl Fn(usize) -> f64) -> f64 {
    bits(among).map(value).fold(f64::INFINITY, |m, v| if v < m { v } else { m })
}

/// The first of those values that are the largest up to `even`.
pub(super) fn first_best(mut values: impl Iterator<Item = f64> + Clone, even: f64) -> usize {
    let best = values.clone().fold(f64::NEG_INFINITY, max);
    values.position(|x| x >= best - even).expect("a value")
}

impl Minds {
    /// Mass of this agent's search at the first states of their kind, joined and scaled to total 1; and its total.
    pub fn scaled(&mut self, (agent, level): (usize, usize), mut mass: Vec<Atom>) -> (Rc<[Atom]>, f64) {
        self.counts.scaled[level] += 2 * mass.len() as u64;
        mass.iter_mut().for_each(|x| x.0 = self.side[agent].first(x.0));
        let total: f64 = mass.iter().map(|x| x.2).sum();
        let mut atoms = joined(mass);
        atoms.iter_mut().for_each(|x| x.2 /= total);
        (atoms.into(), total)
    }

    /// The history with `r` steps to go and this mass, as `scaled` returns it.
    pub(super) fn story_of(&mut self, g: &mut Graph, who: (usize, usize), r: usize, atoms: Rc<[Atom]>, meets: Meets) -> Result<u32, Error> {
        self.allowed()?;
        let (agent, level) = who;
        self.counts.equal[level] += atoms.len() as u64;
        let place = (r, mark_of(&atoms));
        let (mut found, mut last) = (g.index.get(&place).copied().unwrap_or(NONE), NONE);
        while found != NONE {
            if distance(&g.stories[found as usize].atoms, &atoms, (1.0, 1.0)) <= CLOSE {
                return Ok(found);
            }
            (last, found) = (found, g.stories[found as usize].alike);
        }
        for item in by_model(&atoms).map(|states| states[0].1).filter(|_| matches!(meets, Meets::Look | Meets::Solve)) {
            if meets == Meets::Look { self.glance(item)? } else { self.solve(item)? }
        }
        self.counts.nodes[level] += 1;
        g.last += if r == 1 && self.horizon > 2 { atoms.len() } else { 0 };
        let mut story = Story::new(r, self.side[agent].n, atoms.clone());
        (story.round, story.asked) = (g.round, self.counts.known(level - 1));
        self.take_in(who, &mut story, by_model(&atoms), meets);
        let n = g.stories.len() as u32;
        if matches!(meets, Meets::Look | Meets::Leave) && !self.config.likeliest {
            for item in by_model(&atoms).map(|states| states[0].1).filter(|&x| !self.items[x as usize].done) {
                g.stands_open(item, n);
            }
        }
        g.stories.push(story);
        if last == NONE {
            g.index.insert(place, n);
        } else {
            g.stories[last as usize].alike = n;
        }
        Ok(n)
    }

    /// The settled part of this mass is added to the settled mass of a history. The rest is its open mass. Open models are told apart by what is possible for
    /// them, unless all of them are solved before their mass goes on.
    fn take_in<'a>(&mut self, who: (usize, usize), story: &mut Story, came: impl Iterator<Item = &'a [Atom]>, meets: Meets) {
        let (agent, level) = who;
        let (own, others, r) = (self.side[agent].n, self.side[agent].others, story.r);
        let Space { settled, alone, together, .. } = &mut self.batch.space;
        let (mut settled, mut alone, mut together) = (std::mem::take(settled), std::mem::take(alone), std::mem::take(together));
        settled.clear();
        alone.clear();
        together.clear();
        let (mut cells, mut read, any) = (Vec::new(), 0, (1 << others) - 1);
        for states in came {
            read += 1;
            let item = states[0].1;
            let Item { done, possible, .. } = self.items[item as usize];
            if done {
                settled.extend(states.iter().map(|&(s, _, w)| ((s, possible), w)));
            } else if meets == Meets::Later {
                story.unsolved.push(item);
                together.extend(states.iter().map(|&(s, _, w)| (s, w)));
            } else if meets == Meets::Leave {
                alone.extend(states.iter().map(|&(s, _, w)| ((s, any), (item, w))));
            } else if let [(s, _, w)] = states[..] {
                alone.push(((s, possible), (item, w)));
            } else {
                let mass = states.iter().map(|x| x.2).sum();
                read += states.len() as u64;
                self.counts.lookups[level] += states.len() as u64;
                let unit = self.unit(who, r, possible, states.iter().map(|x| (x.0, x.2 / mass)).collect());
                cells.push(Cell { unit, mass, models: vec![(item, mass)], returns: Vec::new() });
            }
        }
        alone.sort_by_key(|x| x.0);
        for models in alone.chunk_by(|x, y| x.0 == y.0) {
            let (s, possible) = models[0].0;
            let unit = if meets == Meets::Leave { self.any_unit(who, r, s) } else { self.unit_at(who, r, possible, s) };
            read += all_of(models.len());
            cells.push(Cell { unit, mass: models.iter().map(|x| x.1.1).sum(), models: models.iter().map(|x| x.1).collect(), returns: Vec::new() });
        }
        self.counts.reads[level] += read + summed(&mut together);
        if r == self.horizon {
            // Where a model begins, one action of the others is taken for the difference of two of its own.
            for (s, w) in together.drain(..) {
                let unit = self.unit_at(who, r, any, s);
                cells.push(Cell { unit, mass: w, models: Vec::new(), returns: Vec::new() });
            }
        }
        story.acts.iter_mut().for_each(|act| act.open = (0.0, 0.0));
        let pays = self.pays_at(who, r, together.iter().map(|x| (x.0, any)));
        for (at, &(s, w)) in together.iter().enumerate() {
            let (up, lo) = (self.side[agent].above(r, s), self.side[agent].below(r, s));
            let pays = pays.as_ref().map_or((1 << own) - 1, |pays| pays[at]);
            for a in bits(pays) {
                let rest = &mut story.acts[a].open;
                *rest = (rest.0 + w * lo[a], rest.1 + w * up[a]);
            }
            self.counts.lookups[level] += 2 * pays.count_ones() as u64;
        }
        story.cells = cells;
        self.add_settled(who, story, &mut settled);
        self.add_up(who, story);
        let space = &mut self.batch.space;
        (space.settled, space.alone, space.together) = (settled, alone, together);
    }

    /// Mass of solved models is added to the settled mass of a history, by (state, law of the models).
    fn add_settled(&mut self, who: (usize, usize), story: &mut Story, mass: &mut Vec<((u32, u32), f64)>) {
        let (own, others, r) = (self.side[who.0].n, self.side[who.0].others, story.r);
        self.counts.reads[who.1] += summed(mass);
        let (mut looks, pays) = (0, self.pays_at(who, r, mass.iter().map(|x| x.0)));
        story.list = None;
        if r > 1 || r == self.horizon {
            story.by_law.extend(mass.iter().map(|&((s, law), w)| (s, law, w)));
        }
        for (at, &((s, law), w)) in mass.iter().enumerate() {
            let pays: u32 = pays.as_ref().map_or((1 << own) - 1, |pays| pays[at]);
            looks += pays.count_ones() as usize * ends(r);
            let mut add = |a: usize, lo: f64, up: f64| {
                let (table, low) = (&mut story.acts[a].table, w * lo);
                *table = (table.0 + low, table.1 + if ends(r) == 1 { low } else { w * up });
            };
            if law.count_ones() > 1 {
                let unit = self.unit_at(who, r, law, s);
                bits(pays).for_each(|a| add(a, unit.mean[a].0, unit.mean[a].1));
            } else {
                let (pair, k) = (self.side[who.0].pair(r, s), law.trailing_zeros() as usize);
                bits(pays).for_each(|a| add(a, pair.lo[a * others + k], pair.up[a * others + k]));
            }
        }
        self.counts.lookups[who.1] += looks as u64;
    }

    /// For each of these states, given with the possible actions of the models there, the own actions that pay or cost anything with one step to go. None if
    /// all of them may; so it is before that step.
    fn pays_at(&mut self, who: (usize, usize), r: usize, all: impl Iterator<Item = (u32, u32)>) -> Option<Rc<[u32]>> {
        if r > 1 {
            return None;
        }
        let mut places = std::mem::take(&mut self.batch.space.places);
        places.clear();
        places.extend(all);
        let pays = self.paying_at(who, &places);
        self.batch.space.places = places;
        pays
    }

    /// The bounds of a history from its settled mass, its cells and the open mass that is in `Act::open` already.
    fn add_up(&mut self, (agent, level): (usize, usize), story: &mut Story) {
        let own = self.side[agent].n;
        story.gaps.clear();
        story.gaps.resize(if story.r == self.horizon { own * own } else { 0 }, 0.0);
        for cell in &story.cells {
            let Unit { least, most, leads, pays, .. } = &*cell.unit;
            for a in bits(*pays) {
                let open = &mut story.acts[a].open;
                *open = (open.0 + cell.mass * least[a], open.1 + cell.mass * most[a]);
            }
            story.gaps.iter_mut().zip(leads).for_each(|(gap, lead)| *gap += cell.mass * lead);
            self.counts.lookups[level] += 2 * pays.count_ones() as u64 + leads.len() as u64;
        }
        for act in &mut story.acts {
            (act.lo, act.up) = (act.table.0 + act.open.0, act.table.1 + act.open.1);
        }
        story.choose(self.even[agent]);
        // Both bounds of every action, and before that the two numbers of which each is the sum if there is open mass.
        self.counts.reads[level] += if story.unsolved() || !story.cells.is_empty() { 6 } else { 2 } * own as u64;
    }

    /// What the tables say about a unit of mass at one state with r steps to go.
    fn unit_at(&mut self, who: (usize, usize), r: usize, possible: u32, s: u32) -> Rc<Unit> {
        self.counts.equal[who.1] += 1;
        let place = (possible << 8 | (r as u32) << 1 | who.0 as u32, s);
        if let Some(unit) = self.batch.units_at_one.get(&place) {
            return unit.clone();
        }
        let unit = self.new_unit(who, r, possible, vec![(s, 1.0)]);
        self.batch.units_at_one.insert(place, unit.clone());
        unit
    }

    /// The same for mass at several states.
    fn unit(&mut self, (agent, level): (usize, usize), r: usize, possible: u32, states: Vec<(u32, f64)>) -> Rc<Unit> {
        self.counts.equal[level] += states.len() as u64;
        let key = (agent, r, possible, states.iter().map(|&(s, p)| (s, quantized(p))).collect::<Box<[_]>>());
        let close = |unit: &&Rc<Unit>| unit.states.iter().zip(&states).map(|(x, y)| (x.1 - y.1).abs()).sum::<f64>() <= CLOSE / 2.0;
        if let Some(unit) = self.batch.units.get(&key).and_then(|found| found.iter().find(close)) {
            return unit.clone();
        }
        let unit = self.new_unit((agent, level), r, possible, states);
        self.batch.units.entry(key).or_default().push(unit.clone());
        unit
    }

    fn new_unit(&mut self, (agent, level): (usize, usize), r: usize, possible: u32, states: Vec<(u32, f64)>) -> Rc<Unit> {
        let (own, others) = (self.side[agent].n, self.side[agent].others);
        let (mut lo, mut up) = (vec![0.0; own * others], vec![0.0; own * others]);
        for &(s, p) in &states {
            let pair = self.side[agent].pair(r, s);
            for k in (0..own).flat_map(|a| bits(possible).map(move |k| a * others + k)) {
                lo[k] += p * pair.lo[k];
                up[k] += if ends(r) == 1 { 0.0 } else { p * pair.up[k] };
            }
        }
        if ends(r) == 1 {
            up.clone_from(&lo);
        }
        let many = possible.count_ones() as usize;
        self.counts.lookups[level] += (states.len() * own * many * ends(r)) as u64;
        // The means, each with a division, and the extremes; with one step to go it is seen in the same reading which numbers are zero. Every lead is the
        // smallest of so many differences of two numbers.
        let read = if many > 1 { own * ends(r) * (2 * many + 1) } else if r == 1 { own } else { 0 };
        self.counts.reads[level] += (read + if r == self.horizon { 2 * own * own * many } else { 0 }) as u64;
        let mean = |row: &[f64], a: usize| bits(possible).map(|k| row[a * others + k]).sum::<f64>() / many as f64;
        let lead = |x: usize, b: usize| least(possible, |k| lo[x * others + k] - up[b * others + k]);
        Rc::new(Unit {
            least: (0..own).map(|a| least(possible, |k| lo[a * others + k])).collect(),
            most: (0..own).map(|a| -least(possible, |k| -up[a * others + k])).collect(),
            pays: (0..own).filter(|&a| r > 1 || bits(possible).any(|k| lo[a * others + k] != 0.0)).fold(0, |m, a| m | 1 << a),
            mean: (0..own).map(|a| (mean(&lo, a), mean(&up, a))).collect(),
            leads: if r == self.horizon { (0..own * own).map(|k| lead(k / own, k % own)).collect() } else { Vec::new() },
            states,
            possible,
            up,
        })
    }

    /// A unit of open mass at one state for which every action is possible. Before a search has its root the extremes stand in the tables.
    fn any_unit(&mut self, who: (usize, usize), r: usize, s: u32) -> Rc<Unit> {
        let ((agent, level), own, any) = (who, self.side[who.0].n, (1 << self.side[who.0].others) - 1);
        if r == self.horizon {
            return self.unit_at(who, r, any, s);
        }
        if let Some(unit) = self.batch.any.get(&(agent, r, s)) {
            return unit.clone();
        }
        let (least, most) = (self.side[agent].below(r, s).to_vec(), self.side[agent].above(r, s).to_vec());
        // With one step to go it is seen once which of them are zero.
        self.counts.reads[level] += if r == 1 { 2 * own as u64 } else { 0 };
        let pays = (0..own).filter(|&a| r > 1 || least[a] != 0.0 || most[a] != 0.0).fold(0, |m, a| m | 1 << a);
        let unit = Rc::new(Unit { least, most, mean: Vec::new(), pays, leads: Vec::new(), states: vec![(s, 1.0)], possible: any, up: Vec::new() });
        self.batch.any.insert((agent, r, s), unit.clone());
        unit
    }

    /// The settled mass of a history goes on under own action `a`.
    pub(super) fn go_on_from(&mut self, g: &mut Graph, who: (usize, usize), n: u32, a: usize, meets: Meets) -> Result<(), Error> {
        self.allowed()?;
        let ((agent, level), story) = (who, &g.stories[n as usize]);
        let (r, mut list, atoms, open) = (story.r, story.list, story.atoms.clone(), story.not_settled_sorted());
        // The expected reward, for which the models themselves do not matter.
        let Space { settled, places, .. } = &mut self.batch.space;
        let (mut mass, mut all, mut reward) = (std::mem::take(settled), std::mem::take(places), 0.0);
        mass.clear();
        mass.extend(story.by_law.iter().map(|&(s, law, w)| ((law, s), w)));
        self.counts.reads[level] += summed(&mut mass);
        all.clear();
        all.extend(mass.iter().map(|&((law, s), _)| (s, law)));
        for &(at, pays) in self.paying(who, &all, &mut list, a).iter() {
            let ((s, law), w) = (all[at as usize], mass[at as usize].1);
            let q = w / law.count_ones() as f64;
            bits(pays).for_each(|k| reward += q * self.side[agent].event(s, a, k).reward);
            self.counts.rows[level] += pays.count_ones() as u64;
        }
        let alike = self.told_after(who, &all, &mut list, a);
        g.stories[n as usize].list = list;
        let space = &mut self.batch.space;
        (space.settled, space.places) = (mass, all);
        let (mut flat, mut open) = (std::mem::take(&mut space.onward), open.into_iter().peekable());
        flat.begin(atoms.len());
        // By the place of a law of own observations in memory, those that come first of their kind.
        let mut firsts: Vec<(*const (u32, f64), &[(u32, f64)])> = Vec::new();
        for states in by_model(&atoms) {
            let item = states[0].1;
            while open.next_if(|&x| x < item).is_some() {}
            if open.peek() == Some(&item) {
                continue;
            }
            let law = self.items[item as usize].possible;
            for &(s, _, w) in states {
                let q = w / law.count_ones() as f64;
                for k in bits(law) {
                    let event = self.side[agent].event(s, a, k);
                    for x in event.next.iter() {
                        let own = match (&alike, firsts.iter().find(|y| y.0 == x.own.as_ptr())) {
                            (None, _) => &x.own[..],
                            (_, Some(known)) => known.1,
                            (Some(alike), None) => {
                                firsts.push((x.own.as_ptr(), alike.firsts(self.told[agent].number(&x.own))));
                                firsts.last().unwrap().1
                            }
                        };
                        let to = self.side[agent].first(x.to);
                        let ways = self.ways(item, k, &x.other, level)?;
                        self.counts.rows[level] += (own.len() * ways.len()) as u64;
                        for &(next, p_other) in &self.batch.ways.list[ways] {
                            own.iter().for_each(|&(o, p)| flat.add(o, next, to, q * x.p * p * p_other));
                        }
                    }
                }
            }
        }
        // What lies behind an own observation is added up in the order in which it came, and then put in the order of a history.
        let mut behind = std::mem::take(&mut self.batch.space.behind);
        flat.atoms.iter().for_each(|&(o, item, s, w)| behind.entry(o).or_default().push(((item as u64) << 32 | s as u64, w)));
        let many = behind.values().filter(|x| !x.is_empty()).count() + alike.as_ref().map_or(0, |alike| alike.others.len());
        let mut seen: Vec<(u32, u32, f64)> = Vec::with_capacity(many);
        for (&o, mass) in behind.iter_mut().filter(|x| !x.1.is_empty()) {
            self.counts.scaled[level] += 2 * mass.len() as u64;
            let p: f64 = mass.iter().map(|x| x.1).sum();
            mass.sort_unstable_by_key(|x| x.0);
            let atoms = mass.iter().map(|&(place, w)| (place as u32, (place >> 32) as u32, w / p)).collect();
            mass.clear();
            seen.push((o, self.story_of(g, who, r - 1, atoms, meets)?, p));
        }
        (self.batch.space.onward, self.batch.space.behind) = (flat, behind);
        for &(o, first, factor) in alike.iter().flat_map(|alike| &alike.others) {
            let &(_, kid, p) = seen.iter().find(|x| x.0 == first).expect("the first observation of a kind has mass where another one has");
            seen.push((o, kid, factor * p));
            self.counts.rows[level] += 1;
        }
        seen.sort_unstable_by_key(|x| x.0);
        let mut kids: Vec<(u32, f64)> = Vec::with_capacity(seen.len());
        for &(_, kid, p) in &seen {
            match kids.iter_mut().find(|x| x.0 == kid) {
                Some(known) => known.1 += p,
                None => kids.push((kid, p)),
            }
        }
        if kids.len() < seen.len() {
            self.counts.reads[level] += kids.iter().map(|kid| all_of(seen.iter().filter(|x| x.1 == kid.0).count())).sum::<u64>();
        }
        kids.iter().for_each(|&(kid, _)| g.stories[kid as usize].above.push((n, a)));
        let story = &mut g.stories[n as usize];
        #[cfg(test)]
        {
            story.since = if story.opened == 0 { g.round } else { story.since };
        }
        let act = &mut story.acts[a];
        (act.kids, act.seen, act.reward) = (kids, seen, reward);
        story.opened |= 1 << a;
        story.stale |= 1 << a;
        g.stale.insert((r, n));
        self.counts.opened[level] += 1;
        Ok(())
    }

    /// The models at a history are solved and their mass goes on under `a`, unless the tables tell the value now: so it is with one step to go.
    pub(super) fn solve_and_go_on(&mut self, g: &mut Graph, who: (usize, usize), n: u32, a: usize) -> Result<(), Error> {
        self.solve_here(g, who, n)?;
        let (story, even) = (&g.stories[n as usize], self.even[who.0]);
        if story.opened >> a & 1 == 1 {
            return Ok(());
        }
        // Both ends of what the tables say about the action now.
        self.counts.reads[who.1] += 2;
        let (lo, up) = story.acts[a].table;
        if up > lo + even { self.go_on_from(g, who, n, a, Meets::Later) } else { Ok(()) }
    }

    /// The models at a history that were not told apart are solved, and its bounds are read again.
    pub(super) fn solve_here(&mut self, g: &mut Graph, who: (usize, usize), n: u32) -> Result<(), Error> {
        let story = &g.stories[n as usize];
        if !story.unsolved() {
            return Ok(());
        }
        for item in story.unsolved.clone() {
            self.solve(item)?;
        }
        self.tell_apart(g, who, n);
        Ok(())
    }

    /// The models that were not told apart at a history are read again: those that are solved by now become part of its settled mass.
    fn tell_apart(&mut self, g: &mut Graph, who: (usize, usize), n: u32) {
        let mut story = g.take(n);
        // They stand in the order of the atoms.
        let (mut open, atoms) = (std::mem::take(&mut story.unsolved).into_iter().peekable(), story.atoms.clone());
        self.take_in(who, &mut story, by_model(&atoms).filter(|states| open.next_if_eq(&states[0].1).is_some()), Meets::Later);
        self.put_back(g, who.1, n, story);
    }

    /// `Config::look_again`: at these histories what has been learnt since about the models that wait there is read, and none is solved for it. Whether
    /// anything was. For each history it is asked how many models of their level are known, and if there are more than the last time, for each model that
    /// waits whether it is one of them.
    pub(super) fn look_at_waiting(&mut self, g: &mut Graph, who: (usize, usize), waits: impl Iterator<Item = u32>) -> bool {
        let (known, mut any) = (self.counts.known(who.1 - 1), false);
        for n in waits {
            let story = &mut g.stories[n as usize];
            if !story.unsolved() {
                continue;
            }
            self.counts.reads[who.1] += 1;
            if std::mem::replace(&mut story.asked, known) == known {
                continue;
            }
            if story.unsolved.iter().any(|&x| self.items[x as usize].done) {
                // `take_in` books the question for each of them.
                self.tell_apart(g, who, n);
                any = true;
            } else {
                self.counts.reads[who.1] += story.unsolved.len() as u64;
            }
        }
        any
    }

    /// The open models at a history that are solved by now become part of its settled mass. Nothing has gone on there yet.
    pub(super) fn read_again(&mut self, g: &mut Graph, who: (usize, usize), n: u32) {
        let mut story = g.take(n);
        let mut solved: Vec<Atom> = Vec::new();
        for cell in &mut story.cells {
            self.counts.reads[who.1] += cell.models.len() as u64;
            let now: Vec<(u32, f64)> = cell.models.extract_if(.., |x| self.items[x.0 as usize].done).collect();
            solved.extend(now.iter().flat_map(|&(x, w)| cell.unit.states.iter().map(move |&(s, p)| (s, x, w * p))));
            if !now.is_empty() {
                cell.mass = cell.models.iter().map(|x| x.1).sum();
                // Their masses state by state, and the sum of the others.
                self.counts.reads[who.1] += (now.len() * cell.unit.states.len() + if cell.models.len() > 1 { cell.models.len() } else { 0 }) as u64;
            }
        }
        story.cells.retain(|cell| !cell.models.is_empty());
        story.old = false;
        let mut solved = joined(solved).into_iter().map(|(s, x, w)| ((s, self.items[x as usize].possible), w)).collect();
        self.add_settled(who, &mut story, &mut solved);
        story.acts.iter_mut().for_each(|act| act.open = (0.0, 0.0));
        self.add_up(who, &mut story);
        self.put_back(g, who.1, n, story);
    }

    /// The most likely one of the models that are open at a history and not solved, with its part of the whole mass there. A list that is put in order counts
    /// one for each number in it, and one is compared each time.
    pub(super) fn likeliest_at(&mut self, g: &mut Graph, level: usize, n: u32) -> Option<(u32, f64)> {
        let story = &mut g.stories[n as usize];
        if story.shares.is_none() {
            let mut all = Vec::with_capacity(story.cells.iter().map(|cell| cell.models.len()).sum());
            all.extend(story.cells.iter().flat_map(|cell| cell.models.iter().copied()));
            self.counts.reads[level] += summed(&mut all) + all.len() as u64;
            all.sort_unstable_by(|p, q| p.1.partial_cmp(&q.1).unwrap().then(q.0.cmp(&p.0)));
            story.shares = Some(all);
        }
        let shares = story.shares.as_mut().unwrap();
        while shares.last().is_some_and(|x| self.items[x.0 as usize].done) {
            shares.pop();
        }
        self.counts.reads[level] += 1;
        shares.last().copied()
    }

    /// A history that was read again. Those before it are brought up to date.
    fn put_back(&mut self, g: &mut Graph, level: usize, n: u32, story: Story) {
        self.counts.reads[level] += story.above.len() as u64;
        for &(m, a) in &story.above {
            g.stories[m as usize].stale |= 1 << a;
            g.stale.insert((g.stories[m as usize].r, m));
        }
        g.stories[n as usize] = story;
    }

    /// Brings the values up to date, the deepest history first.
    pub(super) fn bring(&mut self, g: &mut Graph, (agent, level): (usize, usize)) {
        let own = self.side[agent].n;
        let mut read = 0;
        while let Some((_, n)) = g.stale.pop_first() {
            let stale = std::mem::take(&mut g.stories[n as usize].stale);
            let before = g.stories[n as usize].value();
            for a in bits(stale) {
                let story = &g.stories[n as usize];
                let act = &story.acts[a];
                let mut went = (act.reward, act.reward);
                for &(kid, p) in &act.kids {
                    let kid = g.stories[kid as usize].value();
                    went = (went.0 + self.gamma * p * kid.0, went.1 + self.gamma * p * kid.1);
                }
                // The reward, both ends of the histories behind, and both of the open mass.
                read += 1 + 2 * act.kids.len() + if story.cells.is_empty() { 0 } else { 2 };
                let act = &mut g.stories[n as usize].acts[a];
                act.went = went;
                (act.lo, act.up) = (went.0 + act.open.0, went.1 + act.open.1);
            }
            let story = &mut g.stories[n as usize];
            story.choose(self.even[agent]);
            read += 2 * own;
            if story.value() != before {
                let above = story.above.clone();
                read += above.len();
                for (m, a) in above {
                    let story = &mut g.stories[m as usize];
                    story.stale |= 1 << a;
                    g.stale.insert((story.r, m));
                }
            }
        }
        self.counts.reads[level] += read as u64;
    }

    /// Lower values that hold: where an action has gone on, the open mass gets what the agent's lower policy returns for it, one policy for all mass at
    /// a history, against the worst that the other can do.
    pub(super) fn charge(&mut self, g: &mut Graph, who: (usize, usize), root: u32) {
        let (agent, level) = who;
        let (own, others) = (self.side[agent].n, self.side[agent].others);
        let mut order: Vec<(usize, u32)> = (0..g.stories.len() as u32).map(|n| (g.stories[n as usize].r, n)).filter(|x| !g.stories[x.1 as usize].atoms.is_empty()).collect();
        order.sort_unstable();
        // Of every history: has anything gone on there?
        let (mut known, mut read) = (Returns::default(), order.len());
        for (_, n) in order {
            let opened = g.stories[n as usize].opened;
            if opened == 0 {
                continue;
            }
            for a in bits(opened) {
                let story = &g.stories[n as usize];
                let mut went = story.acts[a].reward;
                for &(kid, p) in &story.acts[a].kids {
                    went += self.gamma * p * g.stories[kid as usize].value().0;
                }
                read += 1 + story.acts[a].kids.len() + if story.cells.is_empty() { 0 } else { 1 };
                let mut open = 0.0;
                for c in 0..g.stories[n as usize].cells.len() {
                    let cell = &g.stories[n as usize].cells[c];
                    let (unit, mass) = (cell.unit.clone(), cell.mass);
                    let mut row = vec![0.0; others];
                    for k in bits(unit.possible) {
                        for &(s, p) in &unit.states {
                            row[k] += mass * p * self.returned(g, who, &mut known, (n, a), s, k);
                        }
                    }
                    self.counts.vectors[level] += unit.states.len() as u64 * unit.possible.count_ones() as u64;
                    open += least(unit.possible, |k| row[k]);
                    read += unit.possible.count_ones() as usize;
                    // What the masses of several cells return is added up.
                    read += (g.stories[n as usize].cells.len() > 1) as usize;
                    let returns = &mut g.stories[n as usize].cells[c].returns;
                    returns.retain(|x| x.0 != a);
                    returns.push((a, row));
                }
                let act = &mut g.stories[n as usize].acts[a];
                (act.went.0, act.open.0) = (went, open);
                act.lo = went + open;
            }
            let story = &mut g.stories[n as usize];
            story.act_lo = first_best(story.acts.iter().map(|act| act.lo), self.even[agent]);
            read += own;
        }
        let story = &mut g.stories[root as usize];
        if story.opened != 0 && !story.cells.is_empty() {
            story.gaps = (0..own * own).map(|k| story.cells.iter().map(|cell| cell.lead(k / own, k % own)).sum()).collect();
            // By action whether it has gone on: a product for each action of the models with the return from which it is taken away, or one for all.
            let looked = |cell: &Cell, x: usize| if cell.returned(x).is_some() { 2 * cell.unit.possible.count_ones() as usize + 1 } else { 1 };
            read += story.cells.iter().map(|cell| (0..own).map(|x| own * looked(cell, x)).sum::<usize>()).sum::<usize>();
        }
        g.blind = known.blind;
        self.counts.reads[level] += read as u64;
    }

    /// From state `s` at history `n`, the other playing `k` now: the return of `a`, which has gone on, and the lower policy after it, against the worst
    /// that the other does later.
    fn returned(&mut self, g: &mut Graph, who: (usize, usize), known: &mut Returns, (n, a): (u32, usize), s: u32, k: usize) -> f64 {
        let (agent, level) = who;
        let (own, others, r) = (self.side[agent].n, self.side[agent].others, g.stories[n as usize].r);
        if let Some(&value) = known.each.get(&(n, a, s, k)) {
            return value;
        }
        let event = self.side[agent].event(s, a, k);
        let mut value = event.reward;
        self.counts.reads[level] += 1;
        for x in event.next.iter() {
            let to = self.side[agent].first(x.to);
            for &(o, p) in x.own.iter() {
                let kid = g.stories[n as usize].acts[a].seen.iter().find(|kid| kid.0 == o).map(|kid| kid.1);
                // An observation that only open mass can cause: one action from now on, that which is best for the first state that asks.
                let place = kid.map_or((n, a, o), |kid| (kid, usize::MAX, 0));
                let worst = match known.worst.get(&(place, to)) {
                    Some(&worst) => worst,
                    None => {
                        let next = match kid {
                            Some(kid) => g.stories[kid as usize].act_lo,
                            None => {
                                let below = self.side[agent].below(r - 1, to);
                                *known.blind.entry(place).or_insert_with(|| argmax((0..own).map(|a| below[a])).unwrap())
                            }
                        };
                        let worst = match kid {
                            Some(kid) if g.stories[kid as usize].opened >> next & 1 == 1 => {
                                self.counts.reads[level] += others as u64;
                                (0..others).map(|k| self.returned(g, who, known, (kid, next), to, k)).fold(f64::INFINITY, |m, v| -max(-m, -v))
                            }
                            _ => {
                                self.counts.lookups[level] += if kid.is_some() { 1 } else { own as u64 };
                                self.side[agent].below(r - 1, to)[next]
                            }
                        };
                        known.worst.insert((place, to), worst);
                        worst
                    }
                };
                value += self.gamma * x.p * p * worst;
                self.counts.vectors[level] += 1;
            }
        }
        known.each.insert((n, a, s, k), value);
        value
    }
}

/// At the last step both tables hold the expected reward: one end to look up, not two.
fn ends(r: usize) -> usize {
    if r == 1 { 1 } else { 2 }
}

impl Cell {
    /// Its mass by model and state.
    #[cfg(test)]
    fn atoms(&self) -> impl Iterator<Item = Atom> {
        self.models.iter().flat_map(|&(x, w)| self.unit.states.iter().map(move |&(s, p)| (s, x, w * p)))
    }

    pub fn mass(&self) -> f64 {
        self.mass
    }

    fn returned(&self, a: usize) -> Option<&[f64]> {
        self.returns.iter().find(|x| x.0 == a).map(|x| &x.1[..])
    }

    /// What the mass can add to the value of own action `a`, from the smallest to the largest amount, and how many numbers this takes.
    pub fn width(&self, a: usize) -> (f64, usize) {
        let Unit { possible, least: low, most, .. } = &*self.unit;
        match self.returned(a) {
            Some(row) => (self.mass * most[a] - least(*possible, |k| row[k]), 2 + possible.count_ones() as usize),
            None => (self.mass * (most[a] - low[a]), 3),
        }
    }

    /// At a root: the smallest lead of own action x over b in this mass.
    pub fn lead(&self, x: usize, b: usize) -> f64 {
        let Unit { possible, up, leads, most, .. } = &*self.unit;
        let others = up.len() / most.len();
        self.returned(x).map_or_else(|| self.mass * leads[x * most.len() + b], |row| least(*possible, |k| row[k] - self.mass * up[b * others + k]))
    }

    /// The numbers behind the leads of x over b and of b over x.
    pub fn leads_read(&self, x: usize, b: usize) -> usize {
        [x, b].map(|a| self.returned(a).map_or(1, |_| 2 * self.unit.possible.count_ones() as usize + 1)).iter().sum()
    }
}

impl Story {
    fn new(r: usize, own: usize, atoms: Rc<[Atom]>) -> Story {
        Story {
            r,
            alike: NONE,
            list: None,
            shares: None,
            old: false,
            round: 0,
            #[cfg(test)]
            since: 0,
            unsolved: Vec::new(),
            asked: 0,
            atoms,
            by_law: Vec::new(),
            cells: Vec::new(),
            acts: vec![Act::default(); own],
            gaps: Vec::new(),
            opened: 0,
            above: Vec::new(),
            stale: 0,
            top: 0.0,
            act_lo: 0,
            act_up: 0,
        }
    }

    pub fn unsolved(&self) -> bool {
        !self.unsolved.is_empty()
    }

    /// The models whose mass is open here and may stay so, one by one or once for every state.
    pub fn open_models(&self) -> impl Iterator<Item = u32> {
        self.cells.iter().flat_map(|cell| cell.models.iter().map(|x| x.0))
    }

    /// These and the models that are solved before their mass goes on.
    pub fn not_settled(&self) -> impl Iterator<Item = u32> {
        self.open_models().chain(self.unsolved.iter().copied())
    }

    fn not_settled_sorted(&self) -> Vec<u32> {
        let mut open: Vec<u32> = self.not_settled().collect();
        open.sort_unstable();
        open
    }

    /// The numbers behind `margins`: two values and the open part for every pair of two different actions.
    pub fn margins_read(&self) -> u64 {
        let own = self.acts.len() as u64;
        own * (own - 1) * if self.cells.is_empty() { 2 } else { 3 }
    }

    pub fn value(&self) -> (f64, f64) {
        (self.acts[self.act_lo].lo, self.top)
    }

    fn choose(&mut self, even: f64) {
        let (lo, up) = (self.acts.iter().map(|act| act.lo), self.acts.iter().map(|act| act.up));
        (self.act_lo, self.act_up) = (first_best(lo, even), first_best(up.clone(), even));
        self.top = up.fold(f64::NEG_INFINITY, max);
    }

    /// At a root, `[x * own + b]`: lower bounds on the lead of action x over b. An open model plays one action in the difference of the two.
    pub fn margins(&self) -> Vec<f64> {
        let (own, part) = (self.acts.len(), |a: usize| if self.opened >> a & 1 == 1 { self.acts[a].went } else { self.acts[a].table });
        (0..own * own).map(|k| part(k / own).0 - part(k % own).1 + self.gaps[k]).collect()
    }
}

impl Graph {
    /// The next round, with the histories of the last one or with none.
    pub(super) fn new_round(&mut self, kept: bool) {
        self.round += 1;
        if !kept {
            self.stories.clear();
            self.index.clear();
            self.left.clear();
            self.stands.clear();
            self.stale.clear();
        }
    }

    /// A model that stood open is solved. At how many histories it did.
    pub fn solved(&mut self, x: u32) -> usize {
        let (mut line, mut many) = (self.left.get_mut(x as usize).map_or(0, std::mem::take), 0);
        while line > 0 {
            let (n, before) = self.stands[line as usize - 1];
            self.stories[n as usize].old = true;
            (line, many) = (before, many + 1);
        }
        many
    }

    fn stands_open(&mut self, x: u32, n: u32) {
        if self.left.len() <= x as usize {
            self.left.resize(x as usize + 1, 0);
        }
        self.stands.push((n, self.left[x as usize]));
        self.left[x as usize] = self.stands.len() as u32;
    }

    /// Nothing has gone on from a history any more.
    pub(super) fn forget_what_went(&mut self, n: u32) {
        let story = &mut self.stories[n as usize];
        (story.opened, story.stale) = (0, 0);
        story.cells.iter_mut().for_each(|cell| cell.returns.clear());
        for a in 0..story.acts.len() {
            let act = &mut self.stories[n as usize].acts[a];
            act.seen = Vec::new();
            std::mem::take(&mut act.kids).into_iter().for_each(|(kid, _)| self.stories[kid as usize].above.retain(|x| *x != (n, a)));
        }
    }

    /// Histories that no plan from the root can reach any more are let go.
    pub(super) fn sweep(&mut self, root: u32) {
        let reached: FxHashSet<u32> = self.reached([root]).into_iter().collect();
        self.stale.retain(|x| reached.contains(&x.1));
        for (n, story) in self.stories.iter_mut().enumerate().filter(|x| !x.1.atoms.is_empty()) {
            if reached.contains(&(n as u32)) {
                story.above.retain(|x| reached.contains(&x.0));
            } else {
                // Without mass it is not found again, but the next one behind it is.
                *story = Story { alike: story.alike, ..Story::new(1, 0, self.nothing.clone()) };
            }
        }
    }

    /// Between two searches: if more than `most` pairs of a state and a model stand at histories with one step to go, these histories are let go. Those
    /// before them keep their bounds, but nothing has gone on from them any more; a later search that needs more than the bounds lets it go on again.
    pub(super) fn let_go(&mut self, most: usize) {
        if self.last <= most {
            return;
        }
        self.last = 0;
        self.index.retain(|place, _| place.0 != 1);
        for story in &mut self.stories {
            if story.r == 1 {
                *story = Story::new(1, 0, self.nothing.clone());
            } else if story.r == 2 {
                story.opened = 0;
                story.acts.iter_mut().for_each(|act| (act.kids, act.seen) = Default::default());
            }
        }
    }

    /// Takes a history out to be read again, without the bounds of its open mass.
    fn take(&mut self, n: u32) -> Story {
        std::mem::replace(&mut self.stories[n as usize], Story::new(0, 0, self.nothing.clone()))
    }

    /// These histories and all behind the actions that have gone on from them.
    pub fn reached(&self, from: impl IntoIterator<Item = u32>) -> Vec<u32> {
        let mut seen: FxHashSet<u32> = FxHashSet::default();
        let (mut list, mut k): (Vec<u32>, usize) = (from.into_iter().filter(|&n| seen.insert(n)).collect(), 0);
        while let Some(&n) = list.get(k) {
            k += 1;
            list.extend(self.stories[n as usize].acts.iter().flat_map(|act| &act.kids).map(|kid| kid.0).filter(|&kid| seen.insert(kid)));
        }
        list
    }

    /// The models whose mass is at a history.
    pub fn models(&self, n: u32) -> impl Iterator<Item = u32> {
        self.stories[n as usize].atoms.iter().map(|x| x.1)
    }

    pub fn page(&self, n: u32) -> Page {
        let story = &self.stories[n as usize];
        let opened = bits(story.opened).map(|a| {
            let blind = self.blind.range((n, a, 0)..=(n, a, u32::MAX)).map(|(at, &act)| (at.2, act)).collect();
            (a, story.acts[a].seen.iter().map(|kid| (kid.0, kid.1)).collect(), blind)
        });
        Page { act: story.act_lo, opened: opened.collect(), waits: story.open_models().collect() }
    }
}

#[cfg(test)]
impl Minds {
    /// Every history of the last round worked out from nothing, its settled mass being what the open models leave of the whole: what the tables say about
    /// both, what lies behind every action that has gone on, and what the lower policy returns there for the open mass.
    pub fn audit(&mut self, g: &mut Graph, (agent, level): (usize, usize)) -> Result<(), String> {
        // Where the mass of a model went on because another search asked for it, the values may not have been worked out yet.
        self.bring(g, (agent, level));
        let (own, others) = (self.side[agent].n, self.side[agent].others);
        let far = |x: f64, y: f64| (x - y).abs() > 1e-10 * max(1.0, max(x.abs(), y.abs()));
        let (g, mut returns) = (&*g, FxHashMap::default());
        for (n, story) in g.stories.iter().enumerate().filter(|x| !x.1.unsolved() && !x.1.atoms.is_empty()) {
            let wrong = |text: String| Err(format!("level {level}, history {n}, {} steps to go: {text}", story.r));
            let mut settled: BTreeMap<(u32, u32), f64> = story.atoms.iter().map(|&(s, x, w)| ((s, x), w)).collect();
            story.cells.iter().flat_map(Cell::atoms).for_each(|(s, x, w)| *settled.entry((s, x)).or_default() -= w);
            settled.retain(|_, w| w.abs() > 1e-13);
            if let Some(((s, x), w)) = settled.iter().find(|x| *x.1 < 0.0 || !self.items[x.0 .1 as usize].done) {
                return wrong(format!("the mass {w} of model {x} at state {s} is neither open nor settled"));
            }
            if story.value() != (story.acts[story.act_lo].lo, story.acts.iter().map(|act| act.up).fold(f64::NEG_INFINITY, max)) {
                return wrong(format!("its value is not {:?}", story.value()));
            }
            let mut rows = Vec::new();
            for a in 0..own {
                let gone = story.opened >> a & 1 == 1;
                let (mut table, mut open) = ((0.0, 0.0), (0.0, 0.0));
                for (&(s, x), w) in &settled {
                    let law = self.items[x as usize].possible;
                    let pair = self.side[agent].pair(story.r, s);
                    for k in bits(law).map(|k| a * others + k) {
                        table = (table.0 + w / law.count_ones() as f64 * pair.lo[k], table.1 + w / law.count_ones() as f64 * pair.up[k]);
                    }
                }
                for cell in &story.cells {
                    let mut row = vec![(0.0, 0.0); others];
                    for (s, _, w) in cell.atoms() {
                        for k in bits(cell.unit.possible) {
                            let pair = self.side[agent].pair(story.r, s);
                            let (lo, up) = (pair.lo[a * others + k], pair.up[a * others + k]);
                            let lo = if gone { self.followed(g, agent, &mut returns, (n as u32, a), s, k)? } else { lo };
                            row[k] = (row[k].0 + w * lo, row[k].1 + w * up);
                        }
                    }
                    open.0 += least(cell.unit.possible, |k| row[k].0);
                    open.1 -= least(cell.unit.possible, |k| -row[k].1);
                    rows.push(row);
                }
                let act = &story.acts[a];
                if far(table.0, act.table.0) || far(table.1, act.table.1) || far(open.1, act.open.1) || far(open.0, act.open.0) {
                    return wrong(format!("the tables say {table:?} and {open:?} about action {a}, not {:?} and {:?}", act.table, act.open));
                }
                if !gone {
                    continue;
                }
                let (mut reward, mut behind) = (0.0, BTreeMap::<u32, BTreeMap<(u32, u32), f64>>::new());
                for (&(s, x), w) in &settled {
                    let law = self.items[x as usize].possible;
                    for k in bits(law) {
                        let (event, q) = (self.side[agent].event(s, a, k), w / law.count_ones() as f64);
                        reward += q * event.reward;
                        for next in event.next.iter() {
                            let to = self.side[agent].first(next.to);
                            for &(o_other, p_other) in next.other.iter() {
                                let after = self.follow_up(x, k, o_other).map_err(|e| e.to_string())?;
                                next.own.iter().for_each(|&(o, p)| *behind.entry(o).or_default().entry((to, after)).or_default() += q * next.p * p * p_other);
                            }
                        }
                    }
                }
                let mut value = (reward, reward);
                for &(kid, p) in &act.kids {
                    if far(p, act.seen.iter().filter(|x| x.1 == kid).map(|x| x.2).sum()) {
                        return wrong(format!("history {kid} behind action {a} has the part {p}, and by observation {:?}", act.seen));
                    }
                }
                for &(o, kid, p) in &act.seen {
                    let (mut mass, kid) = (behind.remove(&o).unwrap_or_default(), &g.stories[kid as usize]);
                    kid.atoms.iter().for_each(|&(s, x, w)| *mass.entry((s, x)).or_default() -= p * w);
                    if mass.values().any(|w| far(*w, 0.0)) || kid.r + 1 != story.r {
                        return wrong(format!("the mass behind action {a} and observation {o} is off by {mass:?}"));
                    }
                    value = (value.0 + self.gamma * p * kid.value().0, value.1 + self.gamma * p * kid.value().1);
                }
                if !behind.is_empty() || far(reward, act.reward) || far(value.1 + open.1, act.up) || far(value.0 + act.open.0, act.lo) {
                    return wrong(format!("action {a} has the reward {} and [{}, {}], not {reward} and {value:?}; left behind {behind:?}", act.reward, act.lo, act.up));
                }
            }
            for (k, gap) in story.gaps.iter().enumerate() {
                let row = |a: usize, c: usize| &rows[a * story.cells.len() + c];
                let right = (story.cells.iter().enumerate()).map(|(c, cell)| least(cell.unit.possible, |x| row(k / own, c)[x].0 - row(k % own, c)[x].1)).sum();
                if far(right, *gap) {
                    return wrong(format!("the open mass leaves {} a lead of {right} over {}, not {gap}", k / own, k % own));
                }
            }
        }
        Ok(())
    }

    /// What `a` returns from state `s` at history `n` if the other plays `k` now and the agent goes on as its page says, against the worst that the other
    /// does later.
    fn followed(&mut self, g: &Graph, agent: usize, known: &mut FxHashMap<(u32, usize, u32, usize), f64>, (n, a): (u32, usize), s: u32, k: usize) -> Result<f64, String> {
        if let Some(&value) = known.get(&(n, a, s, k)) {
            return Ok(value);
        }
        let (r, page, event) = (g.stories[n as usize].r, g.page(n), self.side[agent].event(s, a, k));
        let (_, kids, blind) = page.opened.iter().find(|x| x.0 == a).expect("an action that has gone on");
        let mut value = event.reward;
        for next in event.next.iter() {
            let to = self.side[agent].first(next.to);
            for &(o, p) in next.own.iter() {
                let kid = kids.iter().find(|x| x.0 == o).map(|x| x.1);
                let blind = blind.iter().find(|x| x.0 == o).map(|x| x.1);
                let act = kid.map(|kid| g.page(kid).act).or(blind).ok_or_else(|| format!("history {n}: no action behind {a} and observation {o}"))?;
                let later = match kid.filter(|&kid| g.stories[kid as usize].opened >> act & 1 == 1) {
                    Some(kid) => {
                        let all = (0..self.side[agent].others).map(|k| self.followed(g, agent, known, (kid, act), to, k)).collect::<Result<Vec<f64>, String>>()?;
                        least((1 << all.len()) - 1, |k| all[k])
                    }
                    None => self.side[agent].below(r - 1, to)[act],
                };
                value += self.gamma * next.p * p * later;
            }
        }
        known.insert((n, a, s, k), value);
        Ok(value)
    }
}

/// `solve_and_go_on` reads both ends of what the tables say about the action once more than its two parts do, and nothing if the action has gone on.
#[test]
fn the_tables_are_read_before_a_history_goes_on() {
    let physics = crate::planner::variants::physics("tiger-joint-v1").unwrap();
    for (level, r) in [(2, 3), (2, 1), (3, 3), (3, 2)] {
        let config = super::super::Config { batch: true, settle_late: true, last: Some(1), ..Default::default() };
        let (mut minds, who) = (Minds::new(&physics, 3, crate::run::GAMMA, config), (0, level));
        let atoms = minds.atoms_of(&crate::exact::build(&physics, level)).unwrap();
        let (atoms, mut g) = (minds.scaled(who, atoms).0, Graph::default());
        let n = minds.story_of(&mut g, who, r, atoms, Meets::Later).unwrap();
        minds.solve_here(&mut g, who, n).unwrap();
        for a in 0..3 {
            // What is made once for all is there after the first time.
            let mut read = |g: &mut Graph, whole: bool| {
                let before = minds.counts.reads[level];
                if whole { minds.solve_and_go_on(g, who, n, a) } else { minds.go_on_from(g, who, n, a, Meets::Later) }.unwrap();
                minds.counts.reads[level] - before
            };
            read(&mut g.clone(), false);
            let (mut gone, apart) = (g.clone(), if r > 1 { read(&mut g.clone(), false) } else { 0 });
            assert_eq!(read(&mut gone, true), apart + 2, "level {level}, {r} steps to go, action {a}");
            assert_eq!((gone.stories[n as usize].opened >> a & 1, read(&mut gone, true)), if r > 1 { (1, 0) } else { (0, 2) });
        }
    }
}

/// `Config::look_again`: where a model waits that has been solved for another history, the history is read as if it were met only now, once for each time that
/// anything was learnt. A decision of the UAV after one step takes two models less with it, but not if the histories go on one by one.
#[test]
fn a_model_solved_elsewhere_is_known_where_it_waits() {
    let physics = crate::planner::variants::physics("uav-v4").unwrap();
    let config = super::super::Config { batch: true, settle_late: true, last: Some(1), ..Default::default() };
    let look = super::super::Config { look_again: true, ..config.clone() };
    let history = [(4, 2)];
    for (level, r) in [(2, 1), (2, 2), (2, 3), (3, 1), (3, 3)] {
        let (mut minds, who) = (Minds::new(&physics, 3, crate::run::GAMMA, look.clone()), (0, level));
        let atoms = minds.atoms_of(&crate::exact::build(&physics, level)).unwrap();
        let atoms = minds.belief_after(who, atoms, history[0].0, history[0].1).unwrap();
        let atoms = minds.scaled(who, atoms).0;
        let mut g = Graph::default();
        let n = minds.story_of(&mut g, who, r, atoms.clone(), Meets::Later).unwrap();
        let waits = g.stories[n as usize].unsolved.clone();
        assert!(waits.len() > 2 && !minds.look_at_waiting(&mut g, who, [n].into_iter()));
        for (k, &x) in waits.iter().enumerate() {
            minds.solve(x).unwrap();
            let before = minds.counts.reads[level];
            assert!(minds.look_at_waiting(&mut g, who, [n].into_iter()));
            assert!(minds.counts.reads[level] - before > (waits.len() - k) as u64);
            let mut new = Graph::default();
            let m = minds.story_of(&mut new, who, r, atoms.clone(), Meets::Later).unwrap();
            let (old, new) = (&g.stories[n as usize], &new.stories[m as usize]);
            assert_eq!((&old.unsolved, old.unsolved.len()), (&new.unsolved, waits.len() - k - 1));
            let both = |story: &Story| story.acts.iter().flat_map(|act| [act.lo, act.up]).collect::<Vec<_>>();
            let near = |p: &[f64], q: &[f64]| p.iter().zip(q).all(|(x, y)| (x - y).abs() < 1e-9);
            assert!(near(&both(old), &both(new)) && near(&old.gaps, &new.gaps), "level {level}, {r} steps to go");
            assert!(r < 3 || near(&old.margins(), &new.margins()));
            let before = minds.counts.reads[level];
            assert!(!minds.look_at_waiting(&mut g, who, [n].into_iter()));
            let left = (waits.len() - k - 1) as u64;
            assert_eq!(minds.counts.reads[level] - before, (left > 0) as u64);
            // As if a model had been solved that does not wait here, by a search or by its tables: of the level of those that wait, and of the one below it,
            // which is not asked for.
            for (l, by_tables, asked) in [(level - 1, 0, 1 + left), (level - 1, 1, 1 + left), (level - 2, 0, 1), (level - 2, 1, 1)] {
                let before = minds.counts.reads[level];
                minds.counts.settled[l] += 1 - by_tables;
                minds.counts.by_tables[l] += by_tables;
                assert!(!minds.look_at_waiting(&mut g, who, [n].into_iter()));
                assert_eq!(minds.counts.reads[level] - before, if left > 0 { asked } else { 0 });
            }
        }
    }
    // Of several histories every one is read. If they go on one by one, the one does that has the most width for each model to be solved there and one more.
    let (mut minds, who) = (Minds::new(&physics, 3, crate::run::GAMMA, super::super::Config { one_by_one: true, ..look.clone() }), (0, 2));
    let first = minds.atoms_of(&crate::exact::build(&physics, 2)).unwrap();
    let second = minds.belief_after(who, first.clone(), history[0].0, history[0].1).unwrap();
    let mut g = Graph::default();
    let all: Vec<u32> = [(3, &first), (2, &second), (1, &second)].map(|(r, atoms)| { let atoms = minds.scaled(who, atoms.clone()).0; minds.story_of(&mut g, who, r, atoms, Meets::Later).unwrap() }).to_vec();
    let many: Vec<usize> = all.iter().map(|&n| g.stories[n as usize].not_settled().count()).collect();
    assert!(many[0] < many[1] && many[1] > 3, "{many:?}");
    let widths = [[1.0, 1.1, 0.9], [1.0, 9.0, 4.0], [1.0, 4.0, 9.0], [0.0, 0.0, 0.1], [0.5, many[1] as f64, 0.1]];
    let picked = widths.map(|widths| {
        let (waits, before) = (all.iter().zip(widths).map(|(&n, width)| (n, 0, width)).collect::<Vec<_>>(), minds.counts.reads[2]);
        let (n, _, width) = minds.cheapest(&g, 2, &waits);
        assert_eq!(minds.counts.reads[2] - before, 9);
        let place = all.iter().position(|&x| x == n).unwrap();
        assert!((0..3).all(|k| widths[k] * (1 + many[place]) as f64 <= width * (1 + many[k]) as f64));
        place
    });
    assert_eq!(picked[..4], [0, 1, 2, 2]);
    let x = *g.stories[all[1] as usize].unsolved.last().unwrap();
    minds.solve(x).unwrap();
    assert!(minds.look_at_waiting(&mut g, who, all.iter().copied()) && all.iter().all(|&n| !g.stories[n as usize].unsolved.contains(&x)));
    // One of the models is that of the first belief, whose action the update needs.
    for (config, solved) in [(config, 1 + 33), (look.clone(), 1 + 31), (super::super::Config { one_by_one: true, ..look }, 1 + 33)] {
        let mut minds = Minds::new(&physics, 3, crate::run::GAMMA, config);
        let v = minds.decide_in_batches(&crate::exact::build(&physics, 2), &history).unwrap();
        assert_eq!((v.certain, minds.counts.settled[1]), (1 << 2, solved));
    }
}

#[cfg(test)]
impl Minds {
    /// The histories of the two plans that begin with these own actions and go on with the largest upper values, each with its weight.
    fn in_plans(&self, g: &Graph, agent: usize, root: u32, pair: Option<(usize, usize)>) -> Vec<(u32, f64)> {
        let mut plans: BTreeMap<(Reverse<usize>, u32), Vec<(usize, f64)>> = BTreeMap::new();
        plans.insert((Reverse(g.stories[root as usize].r), root), pair.iter().flat_map(|&(x, b)| [(x, 1.0), (b, 1.0)]).collect());
        let mut all = Vec::new();
        while let Some(((_, n), from)) = plans.pop_first() {
            all.push((n, if n == root { 1.0 } else { from.iter().map(|x| x.1).sum() }));
            for (a, weight) in from {
                for &(kid, p) in &g.stories[n as usize].acts[a].kids {
                    let below = &g.stories[kid as usize];
                    if below.value().1 > below.value().0 + self.even[agent] {
                        plans.entry((Reverse(below.r), kid)).or_default().push((below.act_up, weight * self.gamma * p));
                    }
                }
            }
        }
        all
    }

    /// All passes of a decision by rounds: the root, the histories, the own actions with which the two plans begin, and the models that were solved when the
    /// round began. None of these models stands open at a history of the two plans; and a history that had gone on before was looked over, after which every
    /// model that stands open there was less likely than the round asks for.
    pub fn audit_kept(&self, agent: usize, passes: &[(u32, &Graph, &Begin)]) -> Result<(), String> {
        for (k, &(root, g, (pair, known))) in passes.iter().enumerate() {
            for (n, _) in self.in_plans(g, agent, root, *pair).into_iter().filter(|_| pair.is_some()) {
                let story = &g.stories[n as usize];
                if let Some(x) = story.open_models().find(|&x| known.get(x as usize) == Some(&true)) {
                    return Err(format!("round {k} begins with model {x} solved and leaves it open at history {n}"));
                }
                if n == root || story.opened == 0 || story.since == g.round || story.cells.is_empty() {
                    continue;
                }
                let Some(&(_, _, weight)) = self.batch.looked_over.iter().find(|x| (x.0, x.1) == (g.round, n)) else {
                    return Err(format!("round {k} keeps history {n} and does not look it over"));
                };
                if let Some((least, _, unsolved)) = self.batch.ends.get(k) {
                    let share = |x: u32| story.atoms.iter().filter(|y| y.1 == x).map(|y| y.2).sum::<f64>();
                    if let Some(x) = story.open_models().find(|&x| unsolved[x as usize] && weight * share(x) >= least + 1e-12) {
                        return Err(format!("round {k} solves models from {least} on and leaves model {x} with {} at history {n}, which it keeps", weight * share(x)));
                    }
                }
            }
        }
        Ok(())
    }

    /// `Config::threshold`, all passes of a decision (root, histories): the probability of every round; the models that it solves are at least so likely
    /// where they stand, and of those that nothing has gone on from it leaves none open in its two plans that is; what is left was not looked at.
    pub fn audit_likely(&self, (agent, level): (usize, usize), passes: &[(u32, &Graph)], part: f64) -> Result<(), String> {
        const NEAR: f64 = 1e-12;
        let shares = |g: &Graph, n: u32| {
            let mut shares: BTreeMap<u32, f64> = BTreeMap::new();
            g.stories[n as usize].atoms.iter().for_each(|x| *shares.entry(x.1).or_default() += x.2);
            shares
        };
        let (ends, mut before, mut left) = (&self.batch.ends, 1.0, 1.0);
        if ends.len() != passes.len() {
            return Err(format!("{} passes and {} ends", passes.len(), ends.len()));
        }
        for (k, (&(root, g), (least, pair, unsolved))) in passes.iter().zip(ends).enumerate() {
            let right = if k == 0 { 1.0 } else if left > 0.0 { min(before, left) / part } else { before };
            if (least - right).abs() > NEAR {
                return Err(format!("round {k} solves models from {least} on, and after {before} the largest that was left is {left}"));
            }
            // The largest weight that any plan can give a history, those with more steps to go first.
            let mut order: Vec<u32> = (0..g.stories.len() as u32).collect();
            order.sort_by_key(|&n| Reverse(g.stories[n as usize].r));
            let mut most = vec![0.0; order.len()];
            most[root as usize] = 1.0;
            for &n in &order {
                for &(kid, p) in g.stories[n as usize].acts.iter().flat_map(|act| &act.kids) {
                    most[kid as usize] += most[n as usize] * self.gamma * p;
                }
            }
            for &(_, x, n) in self.batch.solved_for.iter().filter(|x| x.0 == k) {
                let likely = most[n as usize] * shares(g, n)[&x];
                if likely < least - NEAR {
                    return Err(format!("round {k} solves models from {least} on, and model {x} has at most {likely} at history {n}"));
                }
            }
            // What the two plans leave open.
            (before, left) = (*least, 0.0);
            for (n, weight) in self.in_plans(g, agent, root, *pair) {
                let (story, shares) = (&g.stories[n as usize], shares(g, n));
                for x in story.open_models() {
                    let likely = weight * shares[&x];
                    if !unsolved[x as usize] && story.opened == 0 {
                        return Err(format!("round {k} leaves model {x} open at history {n}, and it is solved"));
                    }
                    if unsolved[x as usize] && (story.opened == 0 || n == root) && likely >= least + NEAR {
                        return Err(format!("round {k} solves models from {least} on and leaves model {x} with {likely} at history {n}"));
                    }
                    left = if unsolved[x as usize] { max(left, likely) } else { left };
                }
            }
            if k == 0 {
                left = shares(g, root).into_iter().filter(|x| unsolved[x.0 as usize]).map(|x| x.1).fold(0.0, max);
            }
        }
        for (x, item) in self.items.iter().enumerate().filter(|x| x.1.level + 1 == level && !x.1.done) {
            let read = match item.kind {
                Kind::Mind { seen, .. } => seen,
                Kind::Met(_) => self.batch.roots.contains_key(&(x as u32)),
                _ => true,
            };
            if read {
                return Err(format!("model {x} is not solved and was looked at"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl Graph {
    /// Every history whose mass is held: steps to go, mass, and the bounds by own action.
    pub fn claims(&self) -> impl Iterator<Item = (usize, &[Atom], Vec<f64>, Vec<f64>)> {
        self.stories.iter().filter(|s| !s.atoms.is_empty()).map(|s| (s.r, &s.atoms[..], s.acts.iter().map(|act| act.lo).collect(), s.acts.iter().map(|act| act.up).collect()))
    }

    /// The root of the last round, its leads and its mass.
    pub fn root(&self, n: u32) -> (Vec<f64>, &[Atom]) {
        (self.stories[n as usize].margins(), &self.stories[n as usize].atoms)
    }
}
