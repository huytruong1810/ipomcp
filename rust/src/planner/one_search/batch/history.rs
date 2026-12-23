//! The histories of the search by batches: their mass, their bounds by the tables and by what has gone on.
//!
//! Every round begins with the root alone. Histories of one round with the same mass are one, and so are states that lead on in the same way
//! (`Side::first`). What the tables say about a unit of mass is worked out once in a decision for the same states, steps to go and possible actions
//! (`Unit`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::super::tree::Onward;
use super::super::{bits, by_model, distance, joined, mark_of, quantized, Atom, Error, Item, Mass, Minds, SAME};
use super::alike::Alike;
use super::Meets;
use crate::num::{argmax, max};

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

/// A history of the agent: its mass, scaled to 1, and what is known about its values. Bounds are pairs (lower, upper), by own action.
#[cfg_attr(test, derive(Clone))]
pub(super) struct Story {
    pub r: usize,
    /// Models that are not told apart here, since all of them are solved before their mass goes on.
    unsolved: Vec<u32>,
    pub atoms: Rc<[Atom]>,
    /// The settled mass by state and by the law of the models.
    by_law: Vec<(u32, u32, f64)>,
    pub cells: Vec<Cell>,
    /// The settled mass by the tables; the open mass; and the settled mass once it has gone on.
    pub table: Vec<(f64, f64)>,
    pub open: Vec<(f64, f64)>,
    went: Vec<(f64, f64)>,
    /// At a root: the open mass in the difference of two actions, `[x * own + b]`, its lower end.
    pub gaps: Vec<f64>,
    pub opened: u32,
    reward: Vec<f64>,
    /// By own action that has gone on: the histories behind it with their parts of the mass, and the same by own observation.
    pub kids: Vec<Vec<(u32, f64)>>,
    pub seen: Vec<Vec<(u32, u32, f64)>>,
    above: Vec<(u32, usize)>,
    stale: u32,
    pub lo: Vec<f64>,
    pub up: Vec<f64>,
    /// The own actions of the lower and of the upper plan.
    pub act_lo: usize,
    pub act_up: usize,
}

#[derive(Default)]
#[cfg_attr(test, derive(Clone))]
pub struct Graph {
    pub(super) stories: Vec<Story>,
    /// By steps to go and mass.
    index: FxHashMap<(usize, u64), Vec<u32>>,
    /// The pairs of a state and a model at histories with one step to go. None are counted with two steps in all: there the models after the first are
    /// made from this mass.
    last: usize,
    stale: BTreeSet<(usize, u32)>,
    /// `Returns::blind` of the last `charge`.
    blind: BTreeMap<(u32, usize, u32), usize>,
}

/// By agent, steps to go, possible actions and rounded probabilities of the states.
pub(super) type Units = FxHashMap<(usize, usize, u32, Box<[(u32, u64)]>), Vec<Rc<Unit>>>;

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

/// Mass and rows merged here are the same up to this part of `SAME`.
const CLOSE: f64 = SAME / 2.0;

/// The smallest value over these actions.
pub(super) fn least(among: u32, value: impl Fn(usize) -> f64) -> f64 {
    bits(among).map(value).fold(f64::INFINITY, |m, v| if v < m { v } else { m })
}

/// The first of those values that are the largest up to `even`.
pub(super) fn first_best(values: &[f64], even: f64) -> usize {
    let best = values.iter().copied().fold(f64::NEG_INFINITY, max);
    values.iter().position(|&x| x >= best - even).expect("a value")
}

impl Minds {
    /// Mass of this agent's search at the first states of their kind, joined and scaled to total 1; and its total.
    pub fn scaled(&mut self, agent: usize, mut mass: Vec<Atom>) -> (Rc<[Atom]>, f64) {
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
        let place = (r, mark_of(&atoms));
        let same = |n: &&u32| distance(&g.stories[**n as usize].atoms, &atoms, (1.0, 1.0)) <= CLOSE;
        if let Some(&n) = g.index.get(&place).and_then(|found| found.iter().find(same)) {
            return Ok(n);
        }
        let came = by_model(&atoms);
        for &(item, _) in &came {
            match meets {
                Meets::Look => self.glance(item)?,
                Meets::Solve => self.solve(item)?,
                Meets::Later => {}
            }
        }
        self.counts.nodes[level] += 1;
        g.last += if r == 1 && self.horizon > 2 { atoms.len() } else { 0 };
        let mut story = Story::new(r, self.side[agent].n, atoms);
        self.take_in(who, &mut story, came, meets != Meets::Later);
        let n = g.stories.len() as u32;
        g.stories.push(story);
        g.index.entry(place).or_default().push(n);
        Ok(n)
    }

    /// The settled part of this mass is added to the settled mass of a history. The rest is its open mass. `apart`: open models are told apart by what is
    /// possible for them.
    fn take_in(&mut self, who: (usize, usize), story: &mut Story, came: Vec<Mass>, apart: bool) {
        let (agent, level) = who;
        let (own, others, r) = (self.side[agent].n, self.side[agent].others, story.r);
        let mut settled: Vec<Mass> = Vec::new();
        let mut alone: BTreeMap<(u32, u32), Vec<(u32, f64)>> = BTreeMap::new();
        let mut together: BTreeMap<u32, f64> = BTreeMap::new();
        let mut cells = Vec::new();
        self.counts.reads[level] += came.len() as u64;
        for (item, states) in came {
            let Item { done, possible, .. } = self.items[item as usize];
            if done {
                settled.push((item, states));
            } else if !apart {
                story.unsolved.push(item);
                states.iter().for_each(|&(s, w)| *together.entry(s).or_default() += w);
            } else if let [(s, w)] = states[..] {
                alone.entry((s, possible)).or_default().push((item, w));
            } else {
                let mass = states.iter().map(|x| x.1).sum();
                self.counts.lookups[level] += states.len() as u64;
                let unit = self.unit(who, r, possible, states.iter().map(|x| (x.0, x.1 / mass)).collect());
                cells.push(Cell { unit, mass, models: vec![(item, mass)], returns: Vec::new() });
            }
        }
        for ((s, possible), models) in alone {
            let unit = self.unit(who, r, possible, vec![(s, 1.0)]);
            cells.push(Cell { unit, mass: models.iter().map(|x| x.1).sum(), models, returns: Vec::new() });
        }
        let mut rest = vec![(0.0, 0.0); own];
        for (s, w) in together {
            if r == self.horizon {
                // Where a model begins, one action of the others is taken for the difference of two of its own.
                let unit = self.unit(who, r, (1 << others) - 1, vec![(s, 1.0)]);
                cells.push(Cell { unit, mass: w, models: Vec::new(), returns: Vec::new() });
                continue;
            }
            let (up, lo) = (self.side[agent].above(r, s), self.side[agent].below(r, s));
            for (a, open) in rest.iter_mut().enumerate() {
                *open = (open.0 + w * lo[a], open.1 + w * up[a]);
            }
            self.counts.lookups[level] += 2 * own as u64;
        }
        story.cells = cells;
        self.add_settled(who, story, settled);
        self.add_up(who, story, rest);
    }

    /// Mass of solved models is added to the settled mass of a history, by state and by the law of the models.
    fn add_settled(&mut self, who: (usize, usize), story: &mut Story, mass: Vec<Mass>) {
        let (own, others, r) = (self.side[who.0].n, self.side[who.0].others, story.r);
        let mut settled: BTreeMap<(u32, u32), f64> = BTreeMap::new();
        for (item, states) in mass {
            let law = self.items[item as usize].possible;
            for (s, w) in states {
                *settled.entry((s, law)).or_default() += w;
            }
        }
        let mut looks = 0;
        for ((s, law), w) in settled {
            story.by_law.push((s, law, w));
            if law.count_ones() > 1 {
                let unit = self.unit(who, r, law, vec![(s, 1.0)]);
                story.table.iter_mut().zip(&unit.mean).for_each(|(x, y)| *x = (x.0 + w * y.0, x.1 + w * y.1));
                looks += own * ends(r);
                continue;
            }
            let (pair, part) = (self.side[who.0].pair(r, s), w / law.count_ones() as f64);
            for (a, table) in story.table.iter_mut().enumerate() {
                for k in bits(law) {
                    table.0 += part * pair.lo[a * others + k];
                    table.1 += part * pair.up[a * others + k];
                }
            }
            looks += own * law.count_ones() as usize * ends(r);
        }
        self.counts.lookups[who.1] += looks as u64;
    }

    /// The bounds of a history from its settled mass, its cells and other open mass, `rest`.
    fn add_up(&mut self, (agent, level): (usize, usize), story: &mut Story, rest: Vec<(f64, f64)>) {
        let own = self.side[agent].n;
        story.open = rest;
        story.gaps = vec![0.0; if story.r == self.horizon { own * own } else { 0 }];
        for cell in &story.cells {
            let Unit { least, most, leads, .. } = &*cell.unit;
            for (a, open) in story.open.iter_mut().enumerate() {
                *open = (open.0 + cell.mass * least[a], open.1 + cell.mass * most[a]);
            }
            story.gaps.iter_mut().zip(leads).for_each(|(gap, lead)| *gap += cell.mass * lead);
        }
        self.counts.lookups[level] += (story.cells.len() * (own * ends(story.r) + story.gaps.len())) as u64;
        for a in 0..own {
            (story.lo[a], story.up[a]) = (story.table[a].0 + story.open[a].0, story.table[a].1 + story.open[a].1);
        }
        story.choose(self.even[agent]);
        self.counts.reads[level] += 2 * own as u64;
    }

    /// What the tables say about a unit of mass at these states with r steps to go.
    fn unit(&mut self, (agent, level): (usize, usize), r: usize, possible: u32, states: Vec<(u32, f64)>) -> Rc<Unit> {
        let (own, others) = (self.side[agent].n, self.side[agent].others);
        let key = (agent, r, possible, states.iter().map(|&(s, p)| (s, quantized(p))).collect::<Box<[_]>>());
        let close = |unit: &&Rc<Unit>| unit.states.iter().zip(&states).map(|(x, y)| (x.1 - y.1).abs()).sum::<f64>() <= CLOSE / 2.0;
        if let Some(unit) = self.batch.units.get(&key).and_then(|found| found.iter().find(close)) {
            return unit.clone();
        }
        let (mut lo, mut up) = (vec![0.0; own * others], vec![0.0; own * others]);
        for &(s, p) in &states {
            let pair = self.side[agent].pair(r, s);
            for k in (0..own).flat_map(|a| bits(possible).map(move |k| a * others + k)) {
                lo[k] += p * pair.lo[k];
                up[k] += p * pair.up[k];
            }
        }
        let many = possible.count_ones() as usize;
        self.counts.lookups[level] += (states.len() * own * many * ends(r)) as u64;
        let mean = |row: &[f64], a: usize| bits(possible).map(|k| row[a * others + k]).sum::<f64>() / many as f64;
        let lead = |x: usize, b: usize| least(possible, |k| lo[x * others + k] - up[b * others + k]);
        let unit = Rc::new(Unit {
            least: (0..own).map(|a| least(possible, |k| lo[a * others + k])).collect(),
            most: (0..own).map(|a| -least(possible, |k| -up[a * others + k])).collect(),
            mean: (0..own).map(|a| (mean(&lo, a), mean(&up, a))).collect(),
            leads: if r == self.horizon { (0..own * own).map(|k| lead(k / own, k % own)).collect() } else { Vec::new() },
            states,
            possible,
            up,
        });
        self.batch.units.entry(key).or_default().push(unit.clone());
        unit
    }

    /// The settled mass of a history goes on under own action `a`.
    pub(super) fn go_on_from(&mut self, g: &mut Graph, who: (usize, usize), n: u32, a: usize, meets: Meets) -> Result<(), Error> {
        self.allowed()?;
        let ((agent, level), r) = (who, g.stories[n as usize].r);
        let (settled, by_law) = (g.stories[n as usize].settled().into_owned(), joined(g.stories[n as usize].by_law.clone()));
        // The expected reward, for which the models themselves do not matter; and whether own observations are drawn at all.
        let (mut reward, mut drawn) = (0.0, false);
        for &(s, law, w) in &by_law {
            let q = w / law.count_ones() as f64;
            for k in bits(law) {
                let event = self.side[agent].event(s, a, k);
                self.counts.rows[level] += 1;
                reward += q * event.reward;
                drawn |= event.next.iter().any(|x| x.own.len() > 1);
            }
        }
        let alike = if drawn { self.told_after(who, a, &by_law) } else { Rc::default() };
        let mut flat = Onward::default();
        for (s, item, w) in settled {
            let law = self.items[item as usize].possible;
            let q = w / law.count_ones() as f64;
            for k in bits(law) {
                let event = self.side[agent].event(s, a, k);
                for x in event.next.iter() {
                    let own = if drawn { alike.firsts(self.told[agent].number(&x.own)) } else { &x.own };
                    let ways = self.ways(item, k, &x.other, level)?;
                    self.counts.rows[level] += (own.len() * ways.len()) as u64;
                    for &(next, p_other) in &self.batch.ways.list[ways] {
                        own.iter().for_each(|&(o, p)| flat.add(o, next, x.to, q * x.p * p * p_other));
                    }
                }
            }
        }
        let mut behind: BTreeMap<u32, Vec<Atom>> = BTreeMap::new();
        flat.atoms.into_iter().for_each(|(o, m, s, w)| behind.entry(o).or_default().push((s, m, w)));
        let mut seen: Vec<(u32, u32, f64)> = Vec::new();
        for (o, mass) in behind {
            let (mass, p) = self.scaled(agent, mass);
            seen.push((o, self.story_of(g, who, r - 1, mass, meets)?, p));
        }
        for &(o, first, factor) in &alike.others {
            let &(_, kid, p) = seen.iter().find(|x| x.0 == first).expect("the first observation of a kind has mass where another one has");
            seen.push((o, kid, factor * p));
        }
        self.counts.rows[level] += alike.others.len() as u64;
        seen.sort_unstable_by_key(|x| x.0);
        let mut kids: Vec<(u32, f64)> = Vec::new();
        for &(_, kid, p) in &seen {
            match kids.iter_mut().find(|x| x.0 == kid) {
                Some(x) => x.1 += p,
                None => kids.push((kid, p)),
            }
        }
        self.counts.rows[level] += (seen.len() - kids.len()) as u64;
        kids.iter().for_each(|&(kid, _)| g.stories[kid as usize].above.push((n, a)));
        let story = &mut g.stories[n as usize];
        (story.kids[a], story.seen[a], story.reward[a]) = (kids, seen, reward);
        story.opened |= 1 << a;
        story.stale |= 1 << a;
        g.stale.insert((r, n));
        self.counts.opened[level] += 1;
        Ok(())
    }

    /// What the own observations tell after `a` from this mass, which is given by state and by the law of the models.
    fn told_after(&mut self, (agent, level): (usize, usize), a: usize, by_law: &[(u32, u32, f64)]) -> Rc<Alike> {
        let mut laws = Vec::new();
        for &(s, law, _) in by_law {
            for k in bits(law) {
                for x in self.side[agent].event(s, a, k).next.iter() {
                    laws.push(self.told[agent].number(&x.own));
                }
            }
        }
        self.counts.reads[level] += laws.len() as u64;
        self.told[agent].alike(laws)
    }

    /// The models at a history are solved and their mass goes on under `a`, unless the tables tell the value now: so it is with one step to go.
    pub(super) fn solve_and_go_on(&mut self, g: &mut Graph, who: (usize, usize), n: u32, a: usize) -> Result<(), Error> {
        self.solve_here(g, who, n)?;
        let (story, even) = (&g.stories[n as usize], self.even[who.0]);
        if story.opened >> a & 1 == 0 && story.table[a].1 > story.table[a].0 + even { self.go_on_from(g, who, n, a, Meets::Later) } else { Ok(()) }
    }

    /// The models at a history that were not told apart are solved, and its bounds are read again.
    pub(super) fn solve_here(&mut self, g: &mut Graph, who: (usize, usize), n: u32) -> Result<(), Error> {
        let story = &g.stories[n as usize];
        if !story.unsolved() {
            return Ok(());
        }
        let open: FxHashSet<u32> = story.unsolved.iter().copied().collect();
        let rest: Vec<Mass> = by_model(&story.atoms).into_iter().filter(|x| open.contains(&x.0)).collect();
        for &(item, _) in &rest {
            self.solve(item)?;
        }
        let mut story = g.take(n);
        story.unsolved.clear();
        self.take_in(who, &mut story, rest, false);
        self.put_back(g, who.1, n, story);
        Ok(())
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
            }
        }
        story.cells.retain(|cell| !cell.models.is_empty());
        self.add_settled(who, &mut story, by_model(&joined(solved)));
        let own = story.table.len();
        self.add_up(who, &mut story, vec![(0.0, 0.0); own]);
        self.put_back(g, who.1, n, story);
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
                let mut went = (story.reward[a], story.reward[a]);
                for &(kid, p) in &story.kids[a] {
                    let kid = g.stories[kid as usize].value();
                    went = (went.0 + self.gamma * p * kid.0, went.1 + self.gamma * p * kid.1);
                }
                read += 2 * story.kids[a].len();
                let story = &mut g.stories[n as usize];
                story.went[a] = went;
                (story.lo[a], story.up[a]) = (went.0 + story.open[a].0, went.1 + story.open[a].1);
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
        let mut order: Vec<(usize, u32)> = (0..g.stories.len() as u32).map(|n| (g.stories[n as usize].r, n)).collect();
        order.sort_unstable();
        let (mut known, mut read) = (Returns::default(), 0);
        for (_, n) in order {
            let opened = g.stories[n as usize].opened;
            if opened == 0 {
                continue;
            }
            for a in bits(opened) {
                let story = &g.stories[n as usize];
                let mut went = story.reward[a];
                for &(kid, p) in &story.kids[a] {
                    went += self.gamma * p * g.stories[kid as usize].value().0;
                }
                read += story.kids[a].len();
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
                    let returns = &mut g.stories[n as usize].cells[c].returns;
                    returns.retain(|x| x.0 != a);
                    returns.push((a, row));
                }
                let story = &mut g.stories[n as usize];
                (story.went[a].0, story.open[a].0) = (went, open);
                story.lo[a] = went + open;
            }
            g.stories[n as usize].choose(self.even[agent]);
            read += own;
        }
        let story = &mut g.stories[root as usize];
        if story.opened != 0 && !story.cells.is_empty() {
            story.gaps = (0..own * own).map(|k| story.cells.iter().map(|cell| cell.lead(k / own, k % own)).sum()).collect();
            read += story.cells.iter().map(|cell| 2 * own * cell.unit.possible.count_ones() as usize).sum::<usize>();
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
        for x in event.next.iter() {
            let to = self.side[agent].first(x.to);
            for &(o, p) in x.own.iter() {
                let kid = g.stories[n as usize].seen[a].iter().find(|kid| kid.0 == o).map(|kid| kid.1);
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
            Some(row) => (self.mass * most[a] - least(*possible, |k| row[k]), 1 + possible.count_ones() as usize),
            None => (self.mass * (most[a] - low[a]), 2),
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
        [x, b].map(|a| self.returned(a).map_or(1, |_| 2 * self.unit.possible.count_ones() as usize)).iter().sum()
    }
}

impl Story {
    fn new(r: usize, own: usize, atoms: Rc<[Atom]>) -> Story {
        Story {
            r,
            unsolved: Vec::new(),
            atoms,
            by_law: Vec::new(),
            cells: Vec::new(),
            table: vec![(0.0, 0.0); own],
            open: Vec::new(),
            went: vec![(0.0, 0.0); own],
            gaps: Vec::new(),
            opened: 0,
            reward: vec![0.0; own],
            kids: vec![Vec::new(); own],
            seen: vec![Vec::new(); own],
            above: Vec::new(),
            stale: 0,
            lo: vec![0.0; own],
            up: vec![0.0; own],
            act_lo: 0,
            act_up: 0,
        }
    }

    pub fn unsolved(&self) -> bool {
        !self.unsolved.is_empty()
    }

    /// The mass that is not open.
    fn settled(&self) -> Cow<'_, [Atom]> {
        let open: FxHashSet<u32> = self.cells.iter().flat_map(|cell| cell.models.iter().map(|x| x.0)).chain(self.unsolved.iter().copied()).collect();
        if open.is_empty() { Cow::Borrowed(&self.atoms) } else { self.atoms.iter().copied().filter(|x| !open.contains(&x.1)).collect() }
    }

    pub fn value(&self) -> (f64, f64) {
        (self.lo[self.act_lo], self.up.iter().copied().fold(f64::NEG_INFINITY, max))
    }

    fn choose(&mut self, even: f64) {
        (self.act_lo, self.act_up) = (first_best(&self.lo, even), first_best(&self.up, even));
    }

    /// At a root, `[x * own + b]`: lower bounds on the lead of action x over b. An open model plays one action in the difference of the two.
    pub fn margins(&self) -> Vec<f64> {
        let (own, part) = (self.lo.len(), |a: usize| if self.opened >> a & 1 == 1 { self.went[a] } else { self.table[a] });
        (0..own * own).map(|k| part(k / own).0 - part(k % own).1 + self.gaps[k]).collect()
    }
}

impl Graph {
    /// The next round has no history yet.
    pub(super) fn new_round(&mut self) {
        self.stories.clear();
        self.index.clear();
        self.stale.clear();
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
                *story = Story::new(1, 0, Rc::from([]));
            } else if story.r == 2 {
                story.opened = 0;
                story.kids.iter_mut().for_each(|x| *x = Vec::new());
                story.seen.iter_mut().for_each(|x| *x = Vec::new());
            }
        }
    }

    /// Takes a history out to be read again, without the bounds of its open mass.
    fn take(&mut self, n: u32) -> Story {
        std::mem::replace(&mut self.stories[n as usize], Story::new(0, 0, Rc::from([])))
    }

    /// These histories and all behind the actions that have gone on from them.
    pub fn reached(&self, from: impl IntoIterator<Item = u32>) -> Vec<u32> {
        let mut seen: FxHashSet<u32> = FxHashSet::default();
        let (mut list, mut k): (Vec<u32>, usize) = (from.into_iter().filter(|&n| seen.insert(n)).collect(), 0);
        while let Some(&n) = list.get(k) {
            k += 1;
            list.extend(self.stories[n as usize].kids.iter().flatten().map(|kid| kid.0).filter(|&kid| seen.insert(kid)));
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
            (a, story.seen[a].iter().map(|kid| (kid.0, kid.1)).collect(), blind)
        });
        Page { act: story.act_lo, opened: opened.collect(), waits: story.cells.iter().flat_map(|cell| cell.models.iter().map(|x| x.0)).collect() }
    }
}

#[cfg(test)]
impl Minds {
    /// Every history of the last round worked out from nothing, its settled mass being what the open models leave of the whole: what the tables say about
    /// both, and what lies behind every action that has gone on.
    pub fn audit(&mut self, g: &mut Graph, (agent, level): (usize, usize)) -> Result<(), String> {
        // Where the mass of a model went on because another search asked for it, the values may not have been worked out yet.
        self.bring(g, (agent, level));
        let (own, others) = (self.side[agent].n, self.side[agent].others);
        let far = |x: f64, y: f64| (x - y).abs() > 1e-10 * max(1.0, max(x.abs(), y.abs()));
        for (n, story) in g.stories.iter().enumerate().filter(|x| !x.1.unsolved() && !x.1.atoms.is_empty()) {
            let wrong = |text: String| Err(format!("level {level}, history {n}, {} steps to go: {text}", story.r));
            let mut settled: BTreeMap<(u32, u32), f64> = story.atoms.iter().map(|&(s, x, w)| ((s, x), w)).collect();
            story.cells.iter().flat_map(Cell::atoms).for_each(|(s, x, w)| *settled.entry((s, x)).or_default() -= w);
            settled.retain(|_, w| w.abs() > 1e-13);
            if let Some(((s, x), w)) = settled.iter().find(|x| *x.1 < 0.0 || !self.items[x.0 .1 as usize].done) {
                return wrong(format!("the mass {w} of model {x} at state {s} is neither open nor settled"));
            }
            for a in 0..own {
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
                        let pair = self.side[agent].pair(story.r, s);
                        row.iter_mut().enumerate().for_each(|(k, x)| *x = (x.0 + w * pair.lo[a * others + k], x.1 + w * pair.up[a * others + k]));
                    }
                    open.0 += least(cell.unit.possible, |k| row[k].0);
                    open.1 -= least(cell.unit.possible, |k| -row[k].1);
                }
                let gone = story.opened >> a & 1 == 1;
                if far(table.0, story.table[a].0) || far(table.1, story.table[a].1) || far(open.1, story.open[a].1) || (!gone && far(open.0, story.open[a].0)) {
                    return wrong(format!("the tables say {table:?} and {open:?} about action {a}, not {:?} and {:?}", story.table[a], story.open[a]));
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
                for &(kid, p) in &story.kids[a] {
                    if far(p, story.seen[a].iter().filter(|x| x.1 == kid).map(|x| x.2).sum()) {
                        return wrong(format!("history {kid} behind action {a} has the part {p}, and by observation {:?}", story.seen[a]));
                    }
                }
                for &(o, kid, p) in &story.seen[a] {
                    let (mut mass, kid) = (behind.remove(&o).unwrap_or_default(), &g.stories[kid as usize]);
                    kid.atoms.iter().for_each(|&(s, x, w)| *mass.entry((s, x)).or_default() -= p * w);
                    if mass.values().any(|w| far(*w, 0.0)) || kid.r + 1 != story.r {
                        return wrong(format!("the mass behind action {a} and observation {o} is off by {mass:?}"));
                    }
                    value = (value.0 + self.gamma * p * kid.value().0, value.1 + self.gamma * p * kid.value().1);
                }
                if !behind.is_empty() || far(reward, story.reward[a]) || far(value.1 + open.1, story.up[a]) || far(value.0 + story.open[a].0, story.lo[a]) {
                    return wrong(format!("action {a} has the reward {} and [{}, {}], not {reward} and {value:?}; left behind {behind:?}", story.reward[a], story.lo[a], story.up[a]));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl Graph {
    /// Every history whose mass is held: steps to go, mass, and the bounds by own action.
    pub fn claims(&self) -> impl Iterator<Item = (usize, &[Atom], &[f64], &[f64])> {
        self.stories.iter().filter(|s| !s.atoms.is_empty()).map(|s| (s.r, &s.atoms[..], &s.lo[..], &s.up[..]))
    }

    /// The root of the last round, its leads and its mass.
    pub fn root(&self, n: u32) -> (Vec<f64>, &[Atom]) {
        (self.stories[n as usize].margins(), &self.stories[n as usize].atoms)
    }
}
