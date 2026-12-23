//! `Config::batch`: agent i's decision by whole models, in rounds. Every round works out i's own level from a new start, in one pass. Nothing is kept from
//! the round before but what is known about the models of the other agent. Before the first round the tables alone are asked, with every action possible
//! for every model; if they prove an action no model is looked at.
//!
//! 1. A model that is met is looked up in the tables. It is settled if they tell its best actions; else it is open.
//! 2. The mass of a settled model goes on. The mass of an open model stays where it is and is bounded there by the tables, over all actions that may
//!    be best for the model.
//! 3. If the lower value of the leader's plan is at least the upper value of every other action, the leader is proven. What an open model adds
//!    to the difference of two actions is taken for one action of the model at a time.
//! 4. Else a batch of the open models is solved completely, those first that add most to the gap between the leader and its strongest rival
//!    (`batch_of`).
//!
//! The tables bound a mass by its state and by the actions that are possible for its model. Models that share both are one cell: they are read
//! together, however many they are.
//!
//! A model of level 2 or above is solved by a pass of its own, with every model inside it solved as soon as its mass has to go on; with
//! `Config::every_level` its own models are open too, and solved in batches.
//!
//! From the start of the game agent i's belief is worked out first, step by step, and every model that is met on the way is solved. The control, with
//! no open model in agent i's own search, is the same pass with every model solved when it is met (`Config::settle_first`) or, like inside a model,
//! as soon as its mass has to go on (`Config::settle_late`); then there is one round.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::{FxHashMap, FxHashSet};

use super::tree::Onward;
use super::{bits, by_item, distance, quantized, undecided, verdict, Atom, Counts, Error, Item, Kind, Met, Minds, Model, Verdict, LEVELS, SAME};
use crate::num::{argmax, max};

/// What the tables say about the mass at one state of all open models with the same possible actions; or about one open model with mass at several.
#[cfg_attr(test, derive(Clone))]
struct Cell {
    states: Vec<(u32, f64)>,
    possible: u32,
    /// `[a * others + k]`, for the possible actions k. The lower row of an action that has gone on is what the lower policy returns.
    lo: Box<[f64]>,
    up: Box<[f64]>,
    /// The models with their mass.
    models: Vec<(u32, f64)>,
}

/// A history of the agent: its mass, scaled to 1, and what is known about its values. Bounds are pairs (lower, upper), by own action.
#[cfg_attr(test, derive(Clone))]
struct Story {
    r: usize,
    /// Models stand here that are not told apart, since all of them are solved before their mass goes on.
    unsolved: bool,
    atoms: Vec<Atom>,
    /// The part of the atoms whose models are settled.
    settled: Vec<Atom>,
    cells: Vec<Cell>,
    /// The settled mass by the tables; the open mass; and the settled mass once it has gone on.
    table: Vec<(f64, f64)>,
    open: Vec<(f64, f64)>,
    went: Vec<(f64, f64)>,
    /// At a root: the open mass in the difference of two actions, `[x * own + b]`, its lower end.
    gaps: Vec<f64>,
    opened: u32,
    reward: Vec<f64>,
    /// (own observation, history, its part of the mass)
    kids: Vec<Vec<(u32, u32, f64)>>,
    above: Vec<(u32, usize)>,
    stale: u32,
    lo: Vec<f64>,
    up: Vec<f64>,
    act_lo: usize,
    act_up: usize,
}

#[derive(Default)]
#[cfg_attr(test, derive(Clone))]
pub struct Graph {
    stories: Vec<Story>,
    index: FxHashMap<(usize, Box<[(u32, u32, u64)]>), Vec<u32>>,
    stale: BTreeSet<(usize, u32)>,
    /// `Returns::blind` of the last `charge`.
    blind: BTreeMap<(u32, usize, u32), usize>,
}

/// What is done about a model that a search meets.
#[derive(Clone, Copy, PartialEq)]
enum Meets {
    /// It is looked up in the tables, and it may stay open.
    Look,
    /// It is solved.
    Solve,
    /// Nothing, until its mass has to go on. Then it is solved.
    Later,
}

/// What a decision by rounds holds beside the models.
#[derive(Default)]
pub struct State {
    /// By level the histories that the searches of its models share, and the one at which the search of a model begins.
    pub graphs: [Graph; LEVELS],
    pub roots: FxHashMap<u32, u32>,
    /// The pass that proved the decision, and its root.
    pub last: Option<(u32, Graph)>,
    /// The level of the decision.
    top: usize,
    /// The products and the work behind agent i's belief, done before the decision itself began.
    pub past: (u64, u64),
    /// None before the decision has begun.
    pub standing: Option<Standing>,
    /// The work at which the search is given up, and the amounts of work at which it notes what a run with that budget returns.
    pub budget: Option<u64>,
    pub marks: Vec<u64>,
    pub marked: Vec<Mark>,
    /// The clock for marks and rounds, if one may be read.
    pub clock: Option<fn() -> f64>,
    /// With `Config::record`: a line for every round, and the largest width that each open model had in any of them.
    pub rounds: Vec<Round>,
    pub widest: FxHashMap<u32, f64>,
    /// Every pass of the checks: agent and level, the root, the histories.
    #[cfg(test)]
    pub passes: Vec<((usize, usize), u32, Graph)>,
}

/// The answer so far. All of it is proven, so it only gets better: the action whose certified loss was the smallest in any pass, that loss, and what is
/// known about the best actions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Standing {
    pub leader: usize,
    pub loss: f64,
    pub verdict: Verdict,
}

/// What a run with the budget `mark` returns.
pub struct Mark {
    pub mark: u64,
    pub counts: Counts,
    /// `Minds::made`.
    pub made: u64,
    pub standing: Option<Standing>,
    pub clock: Option<f64>,
}

/// The end of a round.
pub struct Round {
    pub counts: Counts,
    pub made: u64,
    pub standing: Standing,
    pub clock: Option<f64>,
    /// By own action, the interval of its value in this pass.
    pub values: Vec<(f64, f64)>,
    /// None in the last round.
    pub batch: Option<Batch>,
}

/// How a batch was chosen. The lead of the leader over its rival lies between -gap and room; what solved models leave open in the two plans, `own`,
/// and what the open ones add, `open`; the level of `batch_of`, and the narrowest model that is solved; how many of the open models are.
pub struct Batch {
    pub gap: f64,
    pub room: f64,
    pub own: f64,
    pub open: f64,
    pub level: f64,
    pub narrowest: f64,
    pub solved: usize,
    pub models: usize,
}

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

/// Where two plans are open: the settled mass that has not gone on (history, action, width), what the open models add to the gap, and the histories
/// below the root where they stand (history, action, weight).
struct Plans {
    waits: Vec<(u32, usize, f64)>,
    open: f64,
    at: Vec<(u32, usize, f64)>,
}

enum Pass {
    Known(Verdict),
    Solve(Vec<u32>),
}

impl Minds {
    /// Agent i's decision after `history`, (own action, own observation) for each step, from its belief before it.
    pub fn decide_in_batches(&mut self, model: &Model, history: &[(usize, u32)]) -> Result<Verdict, Error> {
        let who = (model.frame.agent, model.frame.level);
        self.batch.top = who.1;
        let mut atoms = self.atoms_of(model)?;
        for &(a, o) in history {
            atoms = self.belief_after(who, atoms, a, o)?;
        }
        self.batch.past = (self.counts.products(), self.counts.work());
        let verdict = self.in_rounds(who, atoms, !self.config.set)?;
        self.note_marks();
        Ok(verdict)
    }

    /// The belief of an agent after its action `a` and its observation `o`. Every model in the belief before is solved.
    fn belief_after(&mut self, (agent, level): (usize, usize), atoms: Vec<Atom>, a: usize, o: u32) -> Result<Vec<Atom>, Error> {
        let mut after = Onward::default();
        for (item, states) in by_item(atoms).1 {
            self.solve(item)?;
            let law = self.items[item as usize].possible;
            let q = 1.0 / law.count_ones() as f64;
            for (s, w) in states {
                for k in bits(law) {
                    let event = self.side[agent].event(s, a, k);
                    self.counts.updates[level] += event.next.len() as u64;
                    for x in event.next.iter() {
                        let Some(&(_, p)) = x.own.iter().find(|y| y.0 == o) else { continue };
                        self.counts.updates[level] += x.other.len() as u64;
                        for &(o_other, p_other) in x.other.iter() {
                            after.add(o, self.follow_up(item, k, o_other)?, x.to, w * q * x.p * p * p_other);
                        }
                    }
                }
            }
        }
        if after.atoms.is_empty() {
            return Err(Error::Unsupported("the agent holds what it has observed impossible".into()));
        }
        Ok(after.atoms.into_iter().map(|(_, item, s, w)| (s, item, w)).collect())
    }

    /// What agent i's own search does about a model that it meets.
    fn meets(&self) -> Meets {
        if self.config.settle_first {
            Meets::Solve
        } else if self.config.settle_late {
            Meets::Later
        } else {
            Meets::Look
        }
    }

    /// Before every step: is an amount of work reached at which something is noted, or the budget?
    pub(super) fn notice(&mut self) -> Result<(), Error> {
        if self.batch.marks.len() > self.batch.marked.len() {
            self.note_marks();
        }
        match self.batch.budget {
            Some(budget) if self.counts.work() >= budget => Err(Error::Budget("budget".into())),
            _ => Ok(()),
        }
    }

    fn note_marks(&mut self) {
        let work = self.counts.work();
        while let Some(&mark) = self.batch.marks.get(self.batch.marked.len()).filter(|&&mark| work >= mark) {
            let note = Mark { mark, counts: self.counts.clone(), made: self.made(), standing: self.batch.standing, clock: self.batch.clock.map(|read| read()) };
            self.batch.marked.push(note);
        }
    }

    /// Takes in what a state of the decision's own pass proves: `[x * own + b]`, lower bounds on the lead of x over b.
    fn stand_by(&mut self, v: Verdict, margins: &[f64], own: usize) {
        let before = self.batch.standing.map_or(Verdict { possible: (1 << own) - 1, certain: 0 }, |s| s.verdict);
        let verdict = Verdict { possible: before.possible & v.possible, certain: before.certain | v.certain };
        let loss = |x: usize| if v.certain >> x & 1 == 1 { 0.0 } else { bits(v.possible).filter(|&b| b != x).fold(0.0, |m, b| max(m, -margins[x * own + b])) };
        let (leader, loss) = bits(v.possible).map(|x| (x, loss(x))).reduce(|p, q| if q.1 < p.1 { q } else { p }).expect("a possible action");
        let old = self.batch.standing.filter(|s| s.loss <= loss).map_or((leader, loss), |s| (s.leader, s.loss));
        self.batch.standing = Some(Standing { leader: old.0, loss: old.1, verdict });
    }

    /// The line of a round, with the values of its last state.
    fn end_round(&mut self, story: &Story, batch: Option<Batch>) {
        if self.config.record {
            let values = story.lo.iter().copied().zip(story.up.iter().copied()).collect();
            let standing = self.batch.standing.expect("a pass has told something");
            self.batch.rounds.push(Round { counts: self.counts.clone(), made: self.made(), standing, clock: self.batch.clock.map(|read| read()), values, batch });
        }
    }

    /// The rounds of a search: `one` action proven best, or the whole set of best actions.
    fn in_rounds(&mut self, who: (usize, usize), atoms: Vec<Atom>, one: bool) -> Result<Verdict, Error> {
        let mut solved = 0;
        // Models of level 0 have nothing to be looked up, a model inside has had its first look (`glance`), and where models are solved only when their
        // mass has to go on the first pass begins with this look.
        let mut first = who.1 == self.batch.top && who.1 > 1 && self.meets() != Meets::Later;
        loop {
            let mut g = Graph::default();
            let (root, _) = self.begin(&mut g, who, self.horizon, atoms.clone(), if first { Meets::Later } else { self.meets() })?;
            let pass = if std::mem::take(&mut first) { self.first_look(&g, who, root, one) } else { self.pass(&mut g, who, root, one, solved)? };
            #[cfg(test)]
            self.batch.passes.push((who, root, g.clone()));
            match pass {
                Pass::Known(verdict) => {
                    if who.1 == self.batch.top {
                        self.batch.last = Some((root, g));
                    }
                    return Ok(verdict);
                }
                Pass::Solve(models) => {
                    solved += models.len();
                    for x in models {
                        self.solve(x)?;
                    }
                }
            }
        }
    }

    /// Solves a model completely.
    pub fn solve(&mut self, x: u32) -> Result<(), Error> {
        match self.items[x as usize] {
            Item { done: true, .. } => Ok(()),
            Item { level: 1, .. } => self.solve_level_1(x),
            _ => self.solve_above(x),
        }
    }

    /// The one place where the bounds of a model of level 1 are read when it is met: what they say about its actions is held from then on.
    fn look_at_level_1(&mut self, x: u32) -> Result<(), Error> {
        if self.config.last.is_some() { self.look_up(x) } else { self.see(x).map(|_| ()) }
    }

    /// The one place where a model of level 1 is solved.
    fn solve_level_1(&mut self, x: u32) -> Result<(), Error> {
        if self.config.last.is_some() { self.solve_up(x) } else { self.close(x) }
    }

    /// The history with this mass, and the mass.
    fn begin(&mut self, g: &mut Graph, (agent, level): (usize, usize), r: usize, atoms: Vec<Atom>, meets: Meets) -> Result<(u32, f64), Error> {
        self.allowed()?;
        let total: f64 = atoms.iter().map(|x| x.2).sum();
        let (flat, mass) = by_item(atoms);
        let key = (r, flat.iter().map(|&(s, m, w)| (s, m, quantized(w))).collect());
        if let Some(&n) = g.index.get(&key).and_then(|found| found.iter().find(|&&n| distance(&g.stories[n as usize].atoms, &flat, (1.0, 1.0)) <= SAME)) {
            return Ok((n, total));
        }
        for &(item, _) in &mass {
            match meets {
                Meets::Look => self.glance(item)?,
                Meets::Solve => self.solve(item)?,
                Meets::Later => {}
            }
        }
        let n = g.stories.len() as u32;
        let own = self.side[agent].n;
        self.counts.nodes[level] += 1;
        let mut story = Story {
            r,
            unsolved: false,
            atoms: flat,
            settled: Vec::new(),
            cells: Vec::new(),
            table: Vec::new(),
            open: Vec::new(),
            went: vec![(0.0, 0.0); own],
            gaps: Vec::new(),
            opened: 0,
            reward: vec![0.0; own],
            kids: vec![Vec::new(); own],
            above: Vec::new(),
            stale: 0,
            lo: vec![f64::NEG_INFINITY; own],
            up: vec![f64::INFINITY; own],
            act_lo: 0,
            act_up: 0,
        };
        self.read_tables((agent, level), &mut story, &mass, meets != Meets::Later);
        g.stories.push(story);
        g.index.entry(key).or_default().push(n);
        Ok((n, total))
    }

    /// The bounds of a history by the tables, the settled mass by state and by the law of its models, the open mass by cells. `apart`: open models are
    /// told apart by what is possible for them.
    fn read_tables(&mut self, (agent, level): (usize, usize), story: &mut Story, mass: &[(u32, Vec<(u32, f64)>)], apart: bool) {
        let (own, others, r) = (self.side[agent].n, self.side[agent].others, story.r);
        // At the last step both tables hold the expected reward.
        let ends = if r == 1 { 1 } else { 2 };
        let mut settled: BTreeMap<(u32, u32), f64> = BTreeMap::new();
        let mut alone: BTreeMap<(u32, u32), Vec<(u32, f64)>> = BTreeMap::new();
        let mut together: BTreeMap<u32, f64> = BTreeMap::new();
        let (mut cells, read, mut looks) = (Vec::new(), mass.len(), 0);
        story.settled.clear();
        for (item, states) in mass {
            let &Item { done, possible, .. } = &self.items[*item as usize];
            if done {
                states.iter().for_each(|&(s, w)| *settled.entry((s, possible)).or_default() += w);
                story.settled.extend(states.iter().map(|&(s, w)| (s, *item, w)));
            } else if !apart {
                states.iter().for_each(|&(s, w)| *together.entry(s).or_default() += w);
            } else if let [(s, w)] = states[..] {
                alone.entry((s, possible)).or_default().push((*item, w));
            } else {
                let models = vec![(*item, states.iter().map(|x| x.1).sum())];
                cells.push(Cell { states: states.clone(), possible, lo: Box::default(), up: Box::default(), models });
            }
        }
        for ((s, possible), models) in alone {
            cells.push(Cell { states: vec![(s, models.iter().map(|x| x.1).sum())], possible, lo: Box::default(), up: Box::default(), models });
        }
        story.table = vec![(0.0, 0.0); own];
        for ((s, law), w) in settled {
            let (pair, share) = (self.side[agent].pair(r, s), w / law.count_ones() as f64);
            for (a, table) in story.table.iter_mut().enumerate() {
                for k in bits(law) {
                    table.0 += share * pair.lo[a * others + k];
                    table.1 += share * pair.up[a * others + k];
                }
            }
            looks += own * law.count_ones() as usize * ends;
        }
        story.open = vec![(0.0, 0.0); own];
        story.gaps = vec![0.0; own * own];
        story.unsolved = !together.is_empty();
        for (s, w) in together {
            if r == self.horizon {
                // Where a model begins, one action of the others is taken for the difference of two of its own.
                cells.push(Cell { states: vec![(s, w)], possible: (1 << others) - 1, lo: Box::default(), up: Box::default(), models: Vec::new() });
                continue;
            }
            let (up, lo) = (self.side[agent].above(r, s), self.side[agent].below(r, s));
            for (a, open) in story.open.iter_mut().enumerate() {
                open.0 += w * lo[a];
                open.1 += w * up[a];
            }
            looks += 2 * own;
        }
        for cell in &mut cells {
            let (mut lo, mut up) = (vec![0.0; own * others], vec![0.0; own * others]);
            for &(s, w) in &cell.states {
                let pair = self.side[agent].pair(r, s);
                for k in (0..own).flat_map(|a| bits(cell.possible).map(move |k| a * others + k)) {
                    lo[k] += w * pair.lo[k];
                    up[k] += w * pair.up[k];
                }
            }
            let count = own * cell.possible.count_ones() as usize * ends;
            looks += cell.states.len() * count;
            for a in 0..own {
                story.open[a].0 += least(cell.possible, |k| lo[a * others + k]);
                story.open[a].1 -= least(cell.possible, |k| -up[a * others + k]);
                for b in 0..own {
                    story.gaps[a * own + b] += least(cell.possible, |k| lo[a * others + k] - up[b * others + k]);
                }
            }
            (cell.lo, cell.up) = (lo.into(), up.into());
        }
        story.cells = cells;
        for a in 0..own {
            story.lo[a] = max(story.lo[a], story.table[a].0 + story.open[a].0);
            story.up[a] = -max(-story.up[a], -(story.table[a].1 + story.open[a].1));
        }
        story.act_lo = argmax(story.lo.iter().copied()).unwrap();
        story.act_up = argmax(story.up.iter().copied()).unwrap();
        self.counts.reads[level] += (read + 2 * own) as u64;
        self.counts.lookups[level] += looks as u64;
    }

    /// The settled mass of a history goes on under own action `a`.
    fn go_on_from(&mut self, g: &mut Graph, (agent, level): (usize, usize), n: u32, a: usize, meets: Meets) -> Result<(), Error> {
        self.allowed()?;
        let (mut flat, mut reward, mut behind) = (Onward::default(), 0.0, Vec::<(u32, f64)>::new());
        let (settled, r) = (std::mem::take(&mut g.stories[n as usize].settled), g.stories[n as usize].r);
        for &(s, item, w) in &settled {
            let law = self.items[item as usize].possible;
            let q = 1.0 / law.count_ones() as f64;
            for k in bits(law) {
                let event = self.side[agent].event(s, a, k);
                self.counts.rows[level] += 1;
                reward += w * q * event.reward;
                for x in event.next.iter() {
                    // The model's observations after which it is the same count as one: their probabilities are added up first.
                    behind.clear();
                    for &(o_other, p_other) in x.other.iter() {
                        let next = self.follow_up(item, k, o_other)?;
                        match behind.iter_mut().find(|y| y.0 == next && x.own.len() > 1) {
                            Some(y) => y.1 += p_other,
                            None => behind.push((next, p_other)),
                        }
                    }
                    let added = if behind.len() < x.other.len() { x.other.len() } else { 0 };
                    self.counts.rows[level] += (added + x.own.len() * behind.len()) as u64;
                    for &(next, p_other) in &behind {
                        x.own.iter().for_each(|&(o, p)| flat.add(o, next, x.to, w * q * x.p * p * p_other));
                    }
                }
            }
        }
        g.stories[n as usize].settled = settled;
        let mut flat = flat.atoms;
        flat.sort_unstable_by_key(|x| (x.0, x.1, x.2));
        let mut kids = Vec::new();
        for behind in flat.chunk_by(|x, y| x.0 == y.0) {
            let (kid, p) = self.begin(g, (agent, level), r - 1, behind.iter().map(|&(_, m, s, w)| (s, m, w)).collect(), meets)?;
            kids.push((behind[0].0, kid, p));
            let above = &mut g.stories[kid as usize].above;
            if !above.contains(&(n, a)) {
                above.push((n, a));
            }
        }
        let story = &mut g.stories[n as usize];
        (story.kids[a], story.reward[a]) = (kids, reward);
        story.opened |= 1 << a;
        story.stale |= 1 << a;
        g.stale.insert((r, n));
        self.counts.opened[level] += 1;
        Ok(())
    }

    /// Brings the values up to date, the deepest history first.
    fn bring(&mut self, g: &mut Graph, (agent, level): (usize, usize)) {
        let own = self.side[agent].n;
        let mut read = 0;
        while let Some((_, n)) = g.stale.pop_first() {
            let stale = std::mem::take(&mut g.stories[n as usize].stale);
            let before = g.stories[n as usize].value();
            for a in bits(stale) {
                let story = &g.stories[n as usize];
                let mut went = (story.reward[a], story.reward[a]);
                for &(_, kid, p) in &story.kids[a] {
                    let kid = g.stories[kid as usize].value();
                    went = (went.0 + self.gamma * p * kid.0, went.1 + self.gamma * p * kid.1);
                }
                read += 2 * story.kids[a].len();
                let story = &mut g.stories[n as usize];
                story.went[a] = went;
                (story.lo[a], story.up[a]) = (went.0 + story.open[a].0, went.1 + story.open[a].1);
            }
            let story = &mut g.stories[n as usize];
            story.act_lo = argmax(story.lo.iter().copied()).unwrap();
            story.act_up = argmax(story.up.iter().copied()).unwrap();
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

    /// What the tables alone say about the decision, with every action possible for every model.
    fn first_look(&mut self, g: &Graph, (agent, level): (usize, usize), root: u32, one: bool) -> Pass {
        let story = &g.stories[root as usize];
        let (v, margins) = self.judged(story, agent);
        self.counts.reads[level] += margins.len() as u64;
        self.stand_by(v, &margins, story.lo.len());
        if !known(v, one) {
            return Pass::Solve(Vec::new());
        }
        self.end_round(story, None);
        Pass::Known(v)
    }

    /// One pass: opens histories until what is asked is known or until what is not opened yet could no longer settle it alone. Then the models of the
    /// next batch.
    fn pass(&mut self, g: &mut Graph, who: (usize, usize), root: u32, one: bool, solved: usize) -> Result<Pass, Error> {
        let (agent, level) = who;
        let own = self.side[agent].n;
        self.counts.rounds[level] += 1;
        // Where an action has gone on, the lower rows of the tables are no bounds for the open mass any more: i no longer repeats one action there. They
        // guide the pass; before anything is claimed or a batch is chosen, `charge` puts what i's lower policy returns in their place. Only then do the
        // widths of the open models and i's own part add up to the whole of what is open. In the control no open model is behind an opened action.
        let mut charged = self.meets() != Meets::Look;
        loop {
            self.bring(g, who);
            let story = &g.stories[root as usize];
            let (v, margins) = self.judged(story, agent);
            self.counts.reads[level] += (own * own) as u64;
            let holds = charged || story.opened == 0;
            if holds && level == self.batch.top {
                self.stand_by(v, &margins, own);
            }
            if known(v, one) {
                if holds {
                    if level == self.batch.top {
                        self.end_round(&g.stories[root as usize], None);
                    }
                    return Ok(Pass::Known(v));
                }
                self.charge(g, who, root);
                charged = true;
                continue;
            }
            // Once an action is proven best, the others are its rivals.
            let candidates = if v.certain != 0 { v.certain } else { v.possible };
            let at = |x: usize, b: usize| margins[x * own + b];
            let rival = |x: usize| bits(v.possible & !v.certain).filter(|&b| b != x).reduce(|b, k| if at(x, k) < at(x, b) { k } else { b });
            let pairs: Vec<(usize, usize)> = bits(candidates).filter_map(|x| Some((x, rival(x)?))).collect();
            let (x, b) = pairs.into_iter().reduce(|p, q| if at(q.0, q.1) > at(p.0, p.1) { q } else { p }).expect("two actions that are not told apart");
            // The lead of x over b lies between -gap and room.
            let (gap, room) = (-at(x, b), -at(b, x));
            let Plans { waits, open, at: places } = self.plans(g, who, root, x, b);
            let mine: f64 = waits.iter().map(|w| w.2).sum();
            // The open widths have to add up to the lead of the best action, or a round could solve models that no proof needs. The whole of what is
            // open is at least gap + room, one of the two is at least that lead, and so it is enough that i's own part exceeds neither.
            let enough = if v.certain != 0 { mine <= open } else { mine <= gap && mine <= room };
            if !waits.is_empty() && !(enough && self.meets() == Meets::Look) {
                self.open_all(g, who, waits)?;
                charged = self.meets() != Meets::Look;
                continue;
            }
            if !holds {
                self.charge(g, who, root);
                charged = true;
                continue;
            }
            let open = self.ranked(g, who, root, (x, b), &places);
            if open.is_empty() {
                if waits.is_empty() {
                    return Err(undecided());
                }
                self.open_all(g, who, waits)?;
                charged = false;
                continue;
            }
            let (many, narrow) = batch_of(&open, gap, solved);
            if self.config.record && level == self.batch.top {
                let all = open.iter().map(|w| w.1).sum();
                let batch = Batch { gap, room, own: mine, open: all, level: narrow, narrowest: open[many - 1].1, solved: many, models: open.len() };
                self.end_round(&g.stories[root as usize], Some(batch));
                for &(item, w) in &open {
                    let widest = self.batch.widest.entry(item).or_default();
                    *widest = max(*widest, w);
                }
            }
            return Ok(Pass::Solve(open.into_iter().take(many).map(|w| w.0).collect()));
        }
    }

    fn open_all(&mut self, g: &mut Graph, who: (usize, usize), waits: Vec<(u32, usize, f64)>) -> Result<(), Error> {
        let meets = self.meets();
        waits.into_iter().try_for_each(|(n, a, _)| if meets == Meets::Later { self.solve_and_go_on(g, who, n, a) } else { self.go_on_from(g, who, n, a, meets) })
    }

    /// The models at a history are solved and their mass goes on under `a`, unless the tables tell the value now: so it is with one step to go.
    fn solve_and_go_on(&mut self, g: &mut Graph, who: (usize, usize), n: u32, a: usize) -> Result<(), Error> {
        self.solve_here(g, who, n)?;
        let story = &g.stories[n as usize];
        if story.opened >> a & 1 == 0 && story.table[a].1 > story.table[a].0 { self.go_on_from(g, who, n, a, Meets::Later) } else { Ok(()) }
    }

    /// The two plans that begin with `x` and `b` and go on with the largest upper values.
    fn plans(&mut self, g: &Graph, (agent, level): (usize, usize), root: u32, x: usize, b: usize) -> Plans {
        let own = self.side[agent].n;
        let mut plan: BTreeMap<(Reverse<usize>, u32, usize), f64> = BTreeMap::new();
        let top = &g.stories[root as usize];
        plan.insert((Reverse(top.r), root, x), 1.0);
        plan.insert((Reverse(top.r), root, b), 1.0);
        // At the root the open mass counts once, for the difference of the two.
        let mut found = Plans { waits: Vec::new(), open: -(top.gaps[x * own + b] + top.gaps[b * own + x]), at: Vec::new() };
        let mut read = 2;
        while let Some(((_, n, a), weight)) = plan.pop_first() {
            let story = &g.stories[n as usize];
            if story.opened >> a & 1 == 1 {
                read += 2 * story.kids[a].len();
                for &(_, kid, p) in &story.kids[a] {
                    let below = &g.stories[kid as usize];
                    let (lo, up) = below.value();
                    if up > lo {
                        *plan.entry((Reverse(below.r), kid, below.act_up)).or_default() += weight * self.gamma * p;
                    }
                }
            } else if story.unsolved {
                // In the control what is not solved yet waits like the rest.
                read += 2;
                if story.up[a] > story.lo[a] {
                    found.waits.push((n, a, weight * (story.up[a] - story.lo[a])));
                }
            } else if !story.settled.is_empty() && story.table[a].1 > story.table[a].0 {
                read += 2;
                found.waits.push((n, a, weight * (story.table[a].1 - story.table[a].0)));
            }
            if n != root && !story.cells.is_empty() {
                read += 2;
                found.open += weight * (story.open[a].1 - story.open[a].0);
                found.at.push((n, a, weight));
            }
        }
        self.counts.reads[level] += read as u64;
        found
    }

    /// The open models in the two plans with what each adds to the gap, the widest first.
    fn ranked(&mut self, g: &Graph, (agent, level): (usize, usize), root: u32, (x, b): (usize, usize), at: &[(u32, usize, f64)]) -> Vec<(u32, f64)> {
        let others = self.side[agent].others;
        let mut widths: FxHashMap<u32, f64> = FxHashMap::default();
        let mut read = 0;
        let mut add = |cell: &Cell, width: f64| {
            let all: f64 = cell.states.iter().map(|s| s.1).sum();
            cell.models.iter().for_each(|&(item, w)| *widths.entry(item).or_default() += width * w / all);
            cell.models.len()
        };
        for cell in &g.stories[root as usize].cells {
            let gap = |x: usize, b: usize| least(cell.possible, |k| cell.lo[x * others + k] - cell.up[b * others + k]);
            read += add(cell, -(gap(x, b) + gap(b, x))) + 4 * cell.possible.count_ones() as usize;
        }
        for &(n, a, weight) in at {
            for cell in &g.stories[n as usize].cells {
                read += add(cell, weight * cell.width(a, others)) + 2 * cell.possible.count_ones() as usize;
            }
        }
        let mut open: Vec<(u32, f64)> = widths.into_iter().filter(|w| w.1 > 0.0).collect();
        // `batch_of` reads each of them.
        self.counts.reads[level] += (read + open.len()) as u64;
        open.sort_unstable_by(|p, q| q.1.partial_cmp(&p.1).unwrap().then(p.0.cmp(&q.0)));
        open
    }

    /// Lower values that hold: where an action has gone on, the open mass gets what the agent's lower policy returns for it, one policy for all mass at
    /// a history, against the worst that the other can do.
    fn charge(&mut self, g: &mut Graph, who: (usize, usize), root: u32) {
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
                for &(_, kid, p) in &story.kids[a] {
                    went += self.gamma * p * g.stories[kid as usize].value().0;
                }
                read += story.kids[a].len();
                let mut open = 0.0;
                for c in 0..g.stories[n as usize].cells.len() {
                    let cell = &g.stories[n as usize].cells[c];
                    let (possible, states) = (cell.possible, cell.states.clone());
                    let mut row = vec![0.0; others];
                    for k in bits(possible) {
                        for &(s, w) in &states {
                            row[k] += w * self.returned(g, who, &mut known, (n, a), s, k);
                        }
                    }
                    self.counts.vectors[level] += states.len() as u64 * possible.count_ones() as u64;
                    open += least(possible, |k| row[k]);
                    g.stories[n as usize].cells[c].lo[a * others..(a + 1) * others].copy_from_slice(&row);
                }
                let story = &mut g.stories[n as usize];
                (story.went[a].0, story.open[a].0) = (went, open);
                story.lo[a] = went + open;
            }
            let story = &mut g.stories[n as usize];
            story.act_lo = argmax(story.lo.iter().copied()).unwrap();
            read += own;
        }
        let story = &mut g.stories[root as usize];
        if story.opened != 0 && !story.cells.is_empty() {
            for x in 0..own {
                for b in 0..own {
                    story.gaps[x * own + b] = story.cells.iter().map(|c| least(c.possible, |k| c.lo[x * others + k] - c.up[b * others + k])).sum();
                }
            }
            read += story.cells.iter().map(|c| 2 * own * c.possible.count_ones() as usize).sum::<usize>();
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
            for &(o, p) in x.own.iter() {
                let kid = g.stories[n as usize].kids[a].iter().find(|kid| kid.0 == o).map(|kid| kid.1);
                // An observation that only open mass can cause: one action from now on, that which is best for the first state that asks.
                let place = kid.map_or((n, a, o), |kid| (kid, usize::MAX, 0));
                let worst = match known.worst.get(&(place, x.to)) {
                    Some(&worst) => worst,
                    None => {
                        let next = match kid {
                            Some(kid) => g.stories[kid as usize].act_lo,
                            None => {
                                let below = self.side[agent].below(r - 1, x.to);
                                *known.blind.entry(place).or_insert_with(|| argmax((0..own).map(|a| below[a])).unwrap())
                            }
                        };
                        let worst = match kid {
                            Some(kid) if g.stories[kid as usize].opened >> next & 1 == 1 => {
                                self.counts.reads[level] += others as u64;
                                (0..others).map(|k| self.returned(g, who, known, (kid, next), x.to, k)).fold(f64::INFINITY, |m, v| -max(-m, -v))
                            }
                            _ => {
                                self.counts.lookups[level] += if kid.is_some() { 1 } else { own as u64 };
                                self.side[agent].below(r - 1, x.to)[next]
                            }
                        };
                        known.worst.insert((place, x.to), worst);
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

    // ------------------------------------------------------------ the models

    /// Looks a model up in the tables, once.
    fn glance(&mut self, x: u32) -> Result<(), Error> {
        if self.items[x as usize].level == 1 {
            return self.look_at_level_1(x);
        }
        if self.batch.roots.contains_key(&x) || !matches!(self.items[x as usize].kind, Kind::Met(_)) {
            return Ok(());
        }
        let who = (self.items[x as usize].agent, self.items[x as usize].level);
        let n = self.root_story(x)?;
        let own = self.side[who.0].n;
        self.counts.looked[who.1] += 1;
        let (v, _) = self.judged(&self.batch.graphs[who.1].stories[n as usize], who.0);
        self.counts.reads[who.1] += (own * own) as u64;
        self.hold(x, v);
        self.counts.by_tables[who.1] += self.items[x as usize].done as u64;
        Ok(())
    }

    /// What the leads at a root say about its best actions, and the leads.
    fn judged(&self, story: &Story, agent: usize) -> (Verdict, Vec<f64>) {
        let (own, margins) = (story.lo.len(), story.margins());
        (verdict(own, |x, b| margins[x * own + b], story.value().0, story.value().1, self.rounding[agent]), margins)
    }

    /// `judged` for the pass that proved the decision.
    pub fn judged_last(&self, agent: usize) -> Verdict {
        let (root, g) = self.batch.last.as_ref().expect("a proven decision");
        self.judged(&g.stories[*root as usize], agent).0
    }

    /// For a proof, after the decision: the histories of a model above level 1 prove what is held about it, or its search goes on until they do.
    pub fn stand_above(&mut self, x: u32) -> Result<(), Error> {
        let Item { agent, level, possible, done, .. } = self.items[x as usize];
        let root = self.root_story(x)?;
        let mut g = std::mem::take(&mut self.batch.graphs[level]);
        self.bring(&mut g, (agent, level));
        let v = self.judged(&g.stories[root as usize], agent).0;
        let stands = v.possible & !possible == 0 && (!done || possible & !v.certain == 0);
        let result = if stands { Ok(v) } else { self.whole_set(&mut g, (agent, level), root) };
        self.batch.graphs[level] = g;
        result.map(|_| ())
    }

    /// The history at which the search of a model above level 1 begins, among those that all models of its level share.
    fn root_story(&mut self, x: u32) -> Result<u32, Error> {
        if let Some(&n) = self.batch.roots.get(&x) {
            return Ok(n);
        }
        let Item { agent, level, .. } = self.items[x as usize];
        let Kind::Met(Met::Mass { mass, .. }) = &self.items[x as usize].kind else { unreachable!("a model above level 1 that no other search holds") };
        let atoms = mass.iter().flat_map(|(_, item, mass)| mass.iter().map(|&(s, w)| (s, *item, w))).collect();
        let mut g = std::mem::take(&mut self.batch.graphs[level]);
        let found = self.begin(&mut g, (agent, level), self.horizon, atoms, Meets::Later);
        self.batch.graphs[level] = g;
        let n = found?.0;
        self.batch.roots.insert(x, n);
        Ok(n)
    }

    /// The models at a history of a model's search are solved, and its bounds are read again.
    fn solve_here(&mut self, g: &mut Graph, who: (usize, usize), n: u32) -> Result<(), Error> {
        if !g.stories[n as usize].unsolved {
            return Ok(());
        }
        let (_, mass) = by_item(g.stories[n as usize].atoms.clone());
        for &(item, _) in &mass {
            self.solve(item)?;
        }
        let mut story = std::mem::replace(&mut g.stories[n as usize], Story::empty());
        self.read_tables(who, &mut story, &mass, false);
        g.stories[n as usize] = story;
        // The values may be others now.
        let (r, above) = (g.stories[n as usize].r, g.stories[n as usize].above.clone());
        self.counts.reads[who.1] += above.len() as u64;
        for (m, a) in above {
            g.stories[m as usize].stale |= 1 << a;
            g.stale.insert((g.stories[m as usize].r, m));
        }
        debug_assert!(r > 0);
        Ok(())
    }

    fn solve_above(&mut self, x: u32) -> Result<(), Error> {
        self.glance(x)?;
        if self.items[x as usize].done {
            return Ok(());
        }
        let who = (self.items[x as usize].agent, self.items[x as usize].level);
        let v = if self.config.every_level {
            let Kind::Met(Met::Mass { mass, .. }) = &self.items[x as usize].kind else { unreachable!("a model above level 1 that no other search holds") };
            let atoms = mass.iter().flat_map(|(_, item, mass)| mass.iter().map(|&(s, w)| (s, *item, w))).collect();
            self.in_rounds(who, atoms, false)?
        } else {
            let root = self.root_story(x)?;
            let mut g = std::mem::take(&mut self.batch.graphs[who.1]);
            let result = self.whole_set(&mut g, who, root);
            self.batch.graphs[who.1] = g;
            result?
        };
        self.counts.worked[who.1] += 1;
        self.learn(x, v);
        Ok(())
    }

    /// The set of best actions at a history, every model being solved when its mass has to go on.
    fn whole_set(&mut self, g: &mut Graph, who: (usize, usize), root: u32) -> Result<Verdict, Error> {
        let (agent, level) = who;
        let own = self.side[agent].n;
        loop {
            self.bring(g, who);
            let story = &g.stories[root as usize];
            let v = verdict(own, |x, b| story.lo[x] - story.up[b], story.value().0, story.value().1, self.rounding[agent]);
            if v.possible == v.certain {
                return Ok(v);
            }
            let mut waits = Vec::new();
            for narrow in [self.narrow[agent], 0.0] {
                let story = &g.stories[root as usize];
                let open = bits(v.possible).filter(|&a| story.up[a] - story.lo[a] > narrow);
                let Some(a) = open.reduce(|a, b| if story.up[b] > story.up[a] { b } else { a }) else { continue };
                waits = self.waiting(g, who, root, a);
                if !waits.is_empty() {
                    break;
                }
            }
            if waits.is_empty() {
                return Err(undecided());
            }
            self.counts.rounds[level] += 1;
            waits.into_iter().try_for_each(|(n, a)| self.solve_and_go_on(g, who, n, a))?;
        }
    }

    /// Where the mass has not gone on in the plan that begins with `a` and goes on with the largest upper values.
    fn waiting(&mut self, g: &Graph, who: (usize, usize), root: u32, a: usize) -> Vec<(u32, usize)> {
        let (mut plan, mut seen, mut waits, mut k) = (vec![(root, a)], BTreeSet::new(), Vec::new(), 0);
        while let Some(&(n, a)) = plan.get(k) {
            k += 1;
            let story = &g.stories[n as usize];
            if story.opened >> a & 1 == 0 {
                waits.push((n, a));
                continue;
            }
            self.counts.reads[who.1] += story.kids[a].len() as u64;
            for &(_, kid, _) in &story.kids[a] {
                let below = &g.stories[kid as usize];
                let (lo, up) = below.value();
                if up > lo && seen.insert(kid) {
                    plan.push((kid, below.act_up));
                }
            }
        }
        waits
    }

    /// The model after its own action and observation, `Minds::advance` for a model that has no search of its own.
    pub fn follow_up(&mut self, x: u32, action: usize, observation: u32) -> Result<u32, Error> {
        let Item { agent, level, .. } = self.items[x as usize];
        if level <= 1 {
            return self.advance(x, action, observation);
        }
        if let Some(&next) = self.items[x as usize].next.get(&(action, observation)) {
            return Ok(next);
        }
        let root = self.root_story(x)?;
        let mut g = std::mem::take(&mut self.batch.graphs[level]);
        let who = (agent, level);
        let mut opened = self.solve_here(&mut g, who, root);
        if opened.is_ok() && g.stories[root as usize].opened >> action & 1 == 0 {
            opened = self.go_on_from(&mut g, who, root, action, Meets::Later);
        }
        let kids: Vec<(u32, Vec<Atom>)> = g.stories[root as usize].kids[action].iter().map(|&(o, kid, _)| (o, g.stories[kid as usize].atoms.clone())).collect();
        self.batch.graphs[level] = g;
        opened?;
        for (o, atoms) in kids {
            self.counts.reads[level] += atoms.len() as u64;
            let next = self.tree_item(agent, level, atoms)?;
            self.items[x as usize].next.insert((action, o), next);
        }
        self.items[x as usize].next.get(&(action, observation)).copied().ok_or_else(|| {
            Error::Unsupported(format!("A model of level {level} meets an observation that it holds impossible after action {action}"))
        })
    }
}

impl Cell {
    fn width(&self, a: usize, others: usize) -> f64 {
        -least(self.possible, |k| -self.up[a * others + k]) - least(self.possible, |k| self.lo[a * others + k])
    }
}

impl Story {
    fn value(&self) -> (f64, f64) {
        (self.lo[self.act_lo], self.up[self.act_up])
    }

    /// At a root, `[x * own + b]`: lower bounds on the lead of action x over b. An open model plays one action in the difference of the two.
    fn margins(&self) -> Vec<f64> {
        let (own, part) = (self.lo.len(), |a: usize| if self.opened >> a & 1 == 1 { self.went[a] } else { self.table[a] });
        (0..own * own).map(|k| part(k / own).0 - part(k % own).1 + self.gaps[k]).collect()
    }

    fn empty() -> Story {
        Story {
            r: 0,
            unsolved: false,
            atoms: Vec::new(),
            settled: Vec::new(),
            cells: Vec::new(),
            table: Vec::new(),
            open: Vec::new(),
            went: Vec::new(),
            gaps: Vec::new(),
            opened: 0,
            reward: Vec::new(),
            kids: Vec::new(),
            above: Vec::new(),
            stale: 0,
            lo: Vec::new(),
            up: Vec::new(),
            act_lo: 0,
            act_up: 0,
        }
    }
}

/// Whether a search is over: `one` action is proven best, or the whole set is known.
fn known(v: Verdict, one: bool) -> bool {
    v.certain == v.possible || (one && v.certain != 0)
}

/// The smallest value over these actions.
fn least(among: u32, value: impl Fn(usize) -> f64) -> f64 {
    bits(among).map(value).fold(f64::INFINITY, |m, v| if v < m { v } else { m })
}

/// How many of the open models, the widest first, are solved together: the fewest that could close the gap, and at least half as many as were solved
/// so far; but none narrower than the level at which the widths, each counted up to it at most, add up to half of their sum. With that level.
fn batch_of(open: &[(u32, f64)], gap: f64, solved: usize) -> (usize, f64) {
    let (sum, mut left) = (open.iter().map(|w| w.1).sum::<f64>(), gap);
    let more = |w: &&(u32, f64)| {
        let more = left > 0.0;
        left -= w.1;
        more
    };
    let few = open.iter().take_while(more).count().max(1);
    let (mut narrow, mut tail) = (open[0].1, sum);
    for (k, w) in open.iter().enumerate() {
        tail -= w.1;
        narrow = (sum / 2.0 - tail) / (k + 1) as f64;
        if open.get(k + 1).is_none_or(|next| next.1 <= narrow) {
            break;
        }
    }
    let wide = open.iter().take_while(|w| w.1 >= narrow).count().max(1);
    (few.max(solved / 2).min(wide), narrow)
}

impl Graph {
    /// These histories and all behind the actions that have gone on from them.
    pub fn reached(&self, from: impl IntoIterator<Item = u32>) -> Vec<u32> {
        let mut seen: FxHashSet<u32> = FxHashSet::default();
        let (mut list, mut k): (Vec<u32>, usize) = (from.into_iter().filter(|&n| seen.insert(n)).collect(), 0);
        while let Some(&n) = list.get(k) {
            k += 1;
            list.extend(self.stories[n as usize].kids.iter().flatten().map(|kid| kid.1).filter(|&kid| seen.insert(kid)));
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
            (a, story.kids[a].iter().map(|kid| (kid.0, kid.1)).collect(), blind)
        });
        Page { act: story.act_lo, opened: opened.collect(), waits: story.cells.iter().flat_map(|cell| cell.models.iter().map(|x| x.0)).collect() }
    }
}

#[cfg(test)]
impl Graph {
    /// Every history: steps to go, mass, and the bounds by own action.
    pub fn claims(&self) -> impl Iterator<Item = (usize, &[Atom], &[f64], &[f64])> {
        self.stories.iter().map(|s| (s.r, &s.atoms[..], &s.lo[..], &s.up[..]))
    }

    /// `Story::margins` at this root, and its mass.
    pub fn root(&self, n: u32) -> (Vec<f64>, &[Atom]) {
        (self.stories[n as usize].margins(), &self.stories[n as usize].atoms)
    }
}

#[test]
fn the_size_of_a_batch() {
    let open = |widths: &[f64]| widths.iter().enumerate().map(|(k, &w)| (k as u32, w)).collect::<Vec<_>>();
    // min(t, 4) + min(t, 2) + 2 min(t, 1) = 4 at t = 1.
    assert_eq!(batch_of(&open(&[4.0, 2.0, 1.0, 1.0]), 0.5, 0), (1, 1.0));
    assert_eq!(batch_of(&open(&[4.0, 2.0, 1.0, 1.0]), 6.5, 0), (3, 1.0));
    assert_eq!(batch_of(&open(&[4.0, 2.0, 1.0, 1.0]), 0.5, 9), (4, 1.0));
    // One wide model and many narrow ones: the narrow ones stay open, however many were solved so far.
    let mut widths = vec![10.0];
    widths.extend([0.01; 100]);
    let (many, narrow) = batch_of(&open(&widths), 9.0, 50);
    assert!(many == 1 && (narrow - 4.5).abs() < 1e-12, "{many} at least {narrow} wide");
    assert_eq!(batch_of(&open(&[3.0]), 9.0, 50), (1, 1.5));
}
