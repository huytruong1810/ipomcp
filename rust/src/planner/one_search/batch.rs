//! `Config::batch`: agent i's decision by whole models, in rounds: only those models of the other agent j are solved that can still change it.
//!
//! **The method (`Config::threshold`).** Agent i holds a belief over physical states and models of j. First the tables over physical states are asked
//! alone, as if every model could play anything. If they prove no action, p is set to 1/N of the probability of the most likely model (N = 4), and rounds
//! begin.
//!
//! 1. The models of i's belief with probability at least p are solved. Nobody looks at the others: their mass stays at the root and is bounded, state by
//!    state, as if they could play anything.
//! 2. The bounds name the leading action and its strongest rival, and two plans are followed, one from each and always along the largest upper value,
//!    down to where nothing has gone on yet. A round goes on with what the rounds before it have planned. Only where a model stands open that has been
//!    solved since, what lies behind that history is forgotten and planned anew; if that is the root, the whole plan starts anew.
//! 3. At such a history a model is solved if its probability there is at least p: the discounted probability with which the plans reach the history (the
//!    sum of both, if both do) times the model's share of the mass there.
//! 4. The mass of the solved models goes on along both plans. Steps 2 to 4 are repeated until the action is proven, or until what i itself has not planned
//!    yet is worth no more than what the proof still lacks, so that planning alone could not complete it.
//! 5. An action is proven if its lower value is at least the upper value of every other one. Nothing is claimed before the open mass behind a planned
//!    action has been charged with the least that i's lower policy returns for it, whatever j does.
//! 6. If no action is proven, p becomes 1/N of the largest probability of a model that still stands open in the two plans, or 1/N of the old p if that is
//!    smaller, and the next round begins.
//!
//! **The search by width (`Config::part`)** looks at every model that it meets. A model is settled if the tables tell its best actions; the mass of an open
//! one is bounded over all actions that may be best for it, and what it adds to the difference of two actions is taken for one action of the model at a time.
//! After every pass a batch of the open models is solved, those first that add most to the gap between the leader and its strongest rival (`batch_of`), with
//! `Config::paid` until this has cost as much as the pass. With `Config::on_the_way` a pass does not leave a model open where it meets it as wide as a batch
//! would have solved it so far.
//!
//! **Likeliest first (`Config::likeliest`)** solves the most likely models of i's belief, twice as many in each round, and behind the root every model whose
//! mass has to go on.
//!
//! **The controls** leave no model open in agent i's own search, so there is one round: every model is solved when it is met (`Config::settle_first`) or as
//! soon as its mass has to go on (`Config::settle_late`). With `Config::look_again` a history asks before that what has been learnt about its models at
//! others, with `Config::one_by_one` the histories of the two plans go on one at a time.
//!
//! The tables bound a mass by its state and by the actions that are possible for its model. Models that share both are one cell: they are read together,
//! however many they are. The histories and their bounds are in `history.rs`. No choice hangs on rounding: among values that are equal up to `Minds::even`
//! the first is taken.
//!
//! A model of level 2 or above is solved by a pass of its own, with every model inside it solved as soon as its mass has to go on; with
//! `Config::every_level` its own models are open too, and solved in batches. From the start of the game agent i's belief is worked out first, step by step,
//! and every model that is met on the way is solved.

mod alike;
mod history;
mod lists;

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::{bits, by_item, by_model, impossible, undecided, verdict, Atom, Counts, Error, Item, Kind, Met, Minds, Model, Verdict, LEVELS, SAME};
use crate::num::{max, min};
use crate::physics::Law;
use crate::planner::level_one::all_of;
pub use alike::Told;
use alike::Ways;
pub use history::Graph;
use history::{first_best, Cell, Space, Story, Unit, Units, UnitsAtOne};
pub use lists::Lists;

/// What is done about a model that a search meets.
#[derive(Clone, Copy, PartialEq)]
enum Meets {
    /// It is looked up in the tables, and it may stay open.
    Look,
    /// It is solved.
    Solve,
    /// Nothing, until its mass has to go on. Then it is solved.
    Later,
    /// Nothing. Its mass stays where it is, together with all other such mass at the same state, and every action is possible for it.
    Leave,
}

/// What a decision by rounds holds beside the models.
#[derive(Default)]
pub struct State {
    /// By level the histories that the searches of its models share, and the one at which the search of a model begins.
    pub graphs: [Graph; LEVELS],
    pub roots: FxHashMap<u32, u32>,
    units: Units,
    units_at_one: UnitsAtOne,
    /// The same for open mass at one state with every action possible, by agent, steps to go and state.
    any: FxHashMap<(usize, usize, u32), Rc<Unit>>,
    pub(super) ways: Ways,
    pub lists: Lists,
    space: Space,
    /// The pass that proved the decision, and its root.
    pub last: Option<(u32, Graph)>,
    /// The level of the decision.
    top: usize,
    /// `Config::threshold`: the probability from which on this round solves a model.
    pub likely: Option<f64>,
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
    /// For the checks: the leads that the answer has taken in, `[x * own + b]`, and the same with the open mass charged anew.
    #[cfg(test)]
    pub taken: Vec<[Vec<f64>; 2]>,
    #[cfg(test)]
    pub sizes: Vec<Size>,
    /// For the checks of `Config::threshold`, by pass of the decision's search: the probability, the own actions with which the two plans begin if the pass
    /// ends without a proof, and the models that are not solved at its end; and for every model that was solved the pass and the history.
    #[cfg(test)]
    pub ends: Vec<(f64, Option<(usize, usize)>, Vec<bool>)>,
    #[cfg(test)]
    pub solved_for: Vec<(usize, u32, u32)>,
    /// For the checks, by pass: the own actions with which its two plans begin if it ends without a proof, and which models were solved when it began; and the
    /// histories of earlier rounds that the decision's search has looked over (round, history, weight).
    #[cfg(test)]
    pub begins: Vec<Begin>,
    #[cfg(test)]
    pub looked_over: Vec<(u32, u32, f64)>,
    /// For the checks: how many of the most likely models were to be solved, the rounds until then, and how many of the new ones were solved already.
    #[cfg(test)]
    pub firsts: Vec<[usize; 3]>,
}

/// For the checks: see `State::begins`.
#[cfg(test)]
pub type Begin = (Option<(usize, usize)>, Vec<bool>);

/// For the checks: how many models `batch_of` asked for, how many there were, and what had been counted before the round, after its pass and after every
/// model of its batch.
#[cfg(test)]
pub struct Size {
    pub few: usize,
    pub models: usize,
    pub counts: Vec<Counts>,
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

/// A decision of a whole game: its answer, and what had been counted and made when it ended, since the start of the game.
pub struct Decided {
    pub standing: Option<Standing>,
    pub counts: Counts,
    /// `Minds::made`.
    pub made: u64,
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
    /// `Config::threshold`: the probability from which on it has solved models.
    pub likely: Option<f64>,
    /// Models solved while the pass went through the plans.
    pub on_the_way: usize,
    /// None in the last round.
    pub batch: Option<Batch>,
}

/// How a batch was chosen. The lead of the leader over its rival lies between -gap and room; what solved models leave open in the two plans, `own`,
/// and what the open ones add, `open`; the level of `batch_of`, and the narrowest model in the batch; how many `batch_of` asked for, how many models the
/// batch has solved, and how many there were to choose from.
pub struct Batch {
    pub gap: f64,
    pub room: f64,
    pub own: f64,
    pub open: f64,
    pub level: f64,
    pub narrowest: f64,
    pub few: usize,
    pub solved: usize,
    pub models: usize,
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
    /// The open models that are wide enough for a batch, the widest first, and the choice among them. None after the first look.
    Solve(Vec<(u32, f64)>, Option<Choice>),
}

/// What the rounds of one search have done so far.
#[derive(Default)]
struct Run {
    /// Models solved in the rounds before this one, and on the way in this one.
    solved: usize,
    on_the_way: usize,
    /// `Config::likeliest` and `Config::threshold`: the models of the belief at the decision with their probabilities, the most likely first, and how many of
    /// them were to be solved so far; the largest probability of an open model behind the root in the two plans of the last pass.
    order: Vec<(u32, f64)>,
    many: usize,
    behind: f64,
    /// The own actions with which the two plans of the pass began.
    #[cfg(test)]
    pair: Option<(usize, usize)>,
    /// The least width that a batch has solved, or its level if it solved all that are as wide as that.
    least: Option<f64>,
    /// What had been counted when the round began, and which models were solved.
    #[cfg(test)]
    begun: Counts,
    #[cfg(test)]
    known: Vec<bool>,
}

impl Minds {
    /// Agent i's decision after `history`, (own action, own observation) for each step, from its belief before it.
    pub fn decide_in_batches(&mut self, model: &Model, history: &[(usize, u32)]) -> Result<Verdict, Error> {
        let who = (model.frame.agent, model.frame.level);
        self.batch.top = who.1;
        let mut atoms = self.atoms_of(model)?;
        for &(a, o) in history {
            self.counts.scaled[who.1] += 2 * atoms.len() as u64;
            atoms = self.belief_after(who, atoms, a, o)?;
        }
        self.batch.past = (self.counts.products(), self.counts.work());
        let verdict = self.in_rounds(who, atoms, !self.config.set)?;
        self.note_marks();
        Ok(verdict)
    }

    /// A whole game of agent i from its belief `model` on: a decision at every belief that `history` leads through, (own action, own observation) for each
    /// step. The tables are made once, and a model that has been solved, for a decision or for an update, stays solved. Every decision goes to `decided`
    /// when it ends; one that is given up goes there with what was known by then.
    pub fn play(&mut self, model: &Model, history: &[(usize, u32)], decided: &mut Vec<Decided>) -> Result<(), Error> {
        let who = (model.frame.agent, model.frame.level);
        self.batch.top = who.1;
        let mut atoms = self.atoms_of(model)?;
        for t in 0..=history.len() {
            self.batch.standing = None;
            let ended = match t.checked_sub(1).map(|before| history[before]) {
                None => Ok(()),
                // The decision before has scaled this belief, and it is not scaled again.
                Some((a, o)) => self.belief_after(who, std::mem::take(&mut atoms), a, o).map(|after| atoms = after),
            };
            let ended = ended.and_then(|_| self.in_rounds(who, atoms.clone(), !self.config.set));
            let clock = self.batch.clock.map(|read| read());
            decided.push(Decided { standing: self.batch.standing, counts: self.counts.clone(), made: self.made(), clock });
            ended?;
        }
        Ok(())
    }

    /// The belief of an agent after its action `a` and its observation `o`. Every model in the belief before is solved.
    fn belief_after(&mut self, (agent, level): (usize, usize), atoms: Vec<Atom>, a: usize, o: u32) -> Result<Vec<Atom>, Error> {
        let mut after = super::tree::Onward::default();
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
                        let ways = self.ways(item, k, &x.other, level)?;
                        self.counts.updates[level] += ways.len() as u64;
                        let to = self.side[agent].first(x.to);
                        for &(next, p_other) in &self.batch.ways.list[ways] {
                            after.add(o, next, to, w * q * x.p * p * p_other);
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
        } else if self.config.settle_late || self.config.likeliest {
            Meets::Later
        } else if self.config.threshold.is_some() {
            Meets::Leave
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
    fn stand_by(&mut self, v: Verdict, margins: &[f64], own: usize, even: f64) {
        let before = self.batch.standing.map_or(Verdict { possible: (1 << own) - 1, certain: 0 }, |s| s.verdict);
        let verdict = Verdict { possible: before.possible & v.possible, certain: before.certain | v.certain };
        let loss = |x: usize| if v.certain >> x & 1 == 1 { 0.0 } else { bits(v.possible).filter(|&b| b != x).fold(0.0, |m, b| max(m, -margins[x * own + b])) };
        let (leader, loss) = bits(v.possible).map(|x| (x, loss(x))).nth(first_best(bits(v.possible).map(|x| -loss(x)), even)).expect("a possible action");
        let old = self.batch.standing.filter(|s| s.loss <= loss + even).map_or((leader, loss), |s| (s.leader, min(s.loss, loss)));
        self.batch.standing = Some(Standing { leader: old.0, loss: old.1, verdict });
    }

    /// The line of a round, with the values of its last state.
    fn end_round(&mut self, story: &Story, on_the_way: usize, batch: Option<Batch>) {
        if self.config.record {
            let values = story.acts.iter().map(|act| (act.lo, act.up)).collect();
            let standing = self.batch.standing.expect("a pass has told something");
            self.batch.rounds.push(Round { counts: self.counts.clone(), made: self.made(), standing, clock: self.batch.clock.map(|read| read()), values, likely: self.batch.likely, on_the_way, batch });
        }
    }

    /// The rounds of a search: `one` action proven best, or the whole set of best actions.
    fn in_rounds(&mut self, who: (usize, usize), atoms: Vec<Atom>, one: bool) -> Result<Verdict, Error> {
        let (mut g, mut run, atoms) = (Graph::default(), Run::default(), self.scaled(who, atoms).0);
        // Models of level 0 have nothing to be looked up, a model inside has had its first look (`glance`), and where models are solved only when their
        // mass has to go on the first pass begins with this look.
        let mut first = who.1 == self.batch.top && who.1 > 1 && (self.config.likeliest || self.meets() != Meets::Later);
        if first && (self.config.likeliest || self.config.threshold.is_some()) {
            run.order = self.by_probability(who.1, &atoms);
            self.batch.likely = self.config.threshold.map(|_| 1.0);
        }
        let mut held: Option<u32> = None;
        loop {
            // A round goes on with the histories of the round before it, unless a model of its root has been solved since: then its mass goes everywhere. That is
            // so in every round of `Config::likeliest`.
            let kept = held.filter(|&n| !self.config.likeliest && !g.stories[n as usize].old);
            self.counts.reads[who.1] += (held.is_some() && !self.config.likeliest) as u64;
            g.new_round(kept.is_some());
            let start = self.counts.cost();
            #[cfg(test)]
            {
                run.begun.clone_from(&self.counts);
                run.known = self.items.iter().map(|x| x.done).collect();
            }
            let meets = if first { Meets::Later } else if run.order.is_empty() { self.meets() } else { Meets::Leave };
            let root = match kept {
                Some(root) => root,
                None => self.story_of(&mut g, who, self.horizon, atoms.clone(), meets)?,
            };
            held = if first { None } else { Some(root) };
            let pass = if std::mem::take(&mut first) { self.first_look(&g, who, root, one) } else { self.pass(&mut g, who, root, one, &mut run)? };
            #[cfg(test)]
            {
                let pair = run.pair.take();
                if let Some(least) = self.batch.likely.filter(|_| who.1 == self.batch.top) {
                    self.batch.ends.push((least, pair, self.items.iter().map(|x| !x.done).collect()));
                }
                self.batch.begins.push((pair, std::mem::take(&mut run.known)));
                self.batch.passes.push((who, root, g.clone()));
            }
            match pass {
                Pass::Known(verdict) => {
                    if who.1 == self.batch.top {
                        self.batch.last = Some((root, g));
                    }
                    return Ok(verdict);
                }
                Pass::Solve(wide, choice) => {
                    if let Some(choice) = choice {
                        let pass = self.counts.cost() - start;
                        self.solve_batch(&mut g, who.1, wide, choice, pass, &mut run)?;
                    } else if let Some(part) = self.config.threshold.filter(|_| !run.order.is_empty()) {
                        self.solve_from(&mut g, who.1, part as f64, &mut run)?;
                    } else if !run.order.is_empty() {
                        self.solve_first(&g.stories[root as usize], &mut run)?;
                    }
                }
            }
        }
    }

    /// Solves the next batch. `pass`: the cost (`Counts::cost`) of the pass that chose it, with the models solved on its way. With `Config::paid` the batch
    /// goes on until it has cost as much.
    fn solve_batch(&mut self, g: &mut Graph, level: usize, wide: Vec<(u32, f64)>, choice: Choice, pass: u64, run: &mut Run) -> Result<(), Error> {
        let (start, mut many, mut solved) = (self.counts.cost(), 0, 0);
        #[cfg(test)]
        let mut size = Size { few: choice.few, models: wide.len(), counts: vec![run.begun.clone(), self.counts.clone()] };
        for &(x, _) in &wide {
            if many >= choice.few && !(self.config.paid && self.counts.cost() - start < pass) {
                break;
            }
            // One that was solved on the way may still stand open where its history has gone on.
            solved += !self.items[x as usize].done as usize;
            self.solve(x)?;
            self.tell(g, level, x);
            many += 1;
            #[cfg(test)]
            size.counts.push(self.counts.clone());
        }
        #[cfg(test)]
        self.batch.sizes.push(size);
        let narrowest = wide[many - 1].1;
        let least = if many == wide.len() { choice.level } else { narrowest };
        run.least = Some(run.least.map_or(least, |old| min(old, least)));
        run.solved += many + run.on_the_way;
        if level == self.batch.top
            && let Some(Round { batch: Some(batch), .. }) = self.batch.rounds.last_mut()
        {
            (batch.solved, batch.narrowest) = (solved, narrowest);
        }
        Ok(())
    }

    /// The models of a belief, the most likely first, and among equally likely ones the first that was met.
    fn by_probability(&mut self, level: usize, atoms: &[Atom]) -> Vec<(u32, f64)> {
        let mut read = 0;
        let mut all: Vec<(u32, f64)> = by_model(atoms).map(|states| {
            read += all_of(states.len());
            (states[0].1, states.iter().map(|x| x.2).sum())
        }).collect();
        self.counts.reads[level] += read;
        all.sort_unstable_by(|p, q| q.1.partial_cmp(&p.1).unwrap());
        all.chunk_by_mut(|p, q| p.1 - q.1 <= SAME).for_each(|same| same.sort_unstable_by_key(|x| x.0));
        all
    }

    /// `Config::likeliest`: twice as many models as before are solved, the first ones in this order. If none of the new ones was open at the last root, a
    /// round would tell nothing new, and the number is doubled again.
    fn solve_first(&mut self, last: &Story, run: &mut Run) -> Result<(), Error> {
        let open: BTreeSet<u32> = last.not_settled().collect();
        let (mut new, mut solved) = (false, 0);
        while !new && run.many < run.order.len() {
            let next = (2 * run.many).clamp(1, run.order.len());
            #[cfg(test)]
            self.batch.firsts.push([next, self.counts.rounds.iter().sum::<u64>() as usize, run.order[run.many..next].iter().filter(|x| self.items[x.0 as usize].done).count()]);
            for &(x, _) in &run.order[run.many..next] {
                new |= open.contains(&x);
                solved += !self.items[x as usize].done as usize;
                self.solve(x)?;
            }
            run.many = next;
        }
        if let Some(Round { batch: Some(batch), .. }) = self.batch.rounds.last_mut() {
            (batch.few, batch.solved) = (run.many, solved);
        }
        Ok(())
    }

    /// `Config::threshold`: the next probability, `1 / part` of the smaller of the last one and the largest one of a model that is still open in the two plans,
    /// and the models of the belief at the decision that are at least so likely are solved. If all in the two plans are solved by now, it stays as it is.
    fn solve_from(&mut self, g: &mut Graph, level: usize, part: f64, run: &mut Run) -> Result<(), Error> {
        let still = |x: &&(u32, f64)| !self.items[x.0 as usize].done;
        let left = max(run.order[run.many..].iter().find(still).map_or(0.0, |x| x.1), run.behind);
        let last = self.batch.likely.expect("a probability from the first look on");
        let least = if left > 0.0 { min(last, left) / part } else { last };
        let (before, mut solved) = (run.many, 0);
        while let Some(&(x, _)) = run.order.get(run.many).filter(|x| x.1 >= least - SAME) {
            solved += !self.items[x as usize].done as usize;
            #[cfg(test)]
            self.batch.solved_for.push((self.batch.ends.len(), x, 0));
            self.solve(x)?;
            self.tell(g, level, x);
            run.many += 1;
        }
        // Each probability is compared once, the first that is too small in every round, and the least one is a division.
        self.counts.reads[level] += (run.many - before + 2) as u64;
        self.batch.likely = Some(least);
        if let Some(Round { batch: Some(batch), .. }) = self.batch.rounds.last_mut() {
            (batch.few, batch.solved) = (run.many, solved);
        }
        Ok(())
    }

    /// `Config::threshold`: the models that stand open with at least this probability at a history of the two plans, where nothing has gone on yet, are
    /// solved, and what is known there is read again, also where one was solved for another history. Whether anything was.
    fn solve_likely(&mut self, g: &mut Graph, who: (usize, usize), at: &[(u32, usize, f64)], least: f64, run: &mut Run) -> Result<bool, Error> {
        let waits: Vec<(u32, f64)> = at.iter().filter(|x| g.stories[x.0 as usize].opened == 0).map(|x| (x.0, x.2)).collect();
        waits.iter().try_for_each(|&(n, weight)| self.solve_likely_at(g, who.1, (n, weight), least, run))?;
        let old: Vec<u32> = waits.into_iter().map(|x| x.0).filter(|&n| g.stories[n as usize].old).collect();
        old.iter().for_each(|&n| self.read_again(g, who, n));
        Ok(!old.is_empty())
    }

    /// The same models at one history with this weight.
    fn solve_likely_at(&mut self, g: &mut Graph, level: usize, (n, weight): (u32, f64), least: f64, run: &mut Run) -> Result<(), Error> {
        while let Some((x, _)) = self.likeliest_at(g, level, n).filter(|x| weight * x.1 >= least - SAME) {
            #[cfg(test)]
            self.batch.solved_for.push((self.batch.ends.len(), x, n));
            self.solve(x)?;
            run.on_the_way += 1;
            self.tell(g, level, x);
        }
        Ok(())
    }

    /// Histories that a round has from the rounds before it. When a plan comes to one for the first time in this round, it is dealt with like a new one: the
    /// models that the round solves where it meets them are solved, and if one stands open there that is solved by now, the history is read again and
    /// nothing has gone on from it any more. Those with the most steps to go come first, since they change what lies behind them. Whether any was read again.
    fn look_over(&mut self, g: &mut Graph, who: (usize, usize), root: u32, at: &[(u32, usize, f64)], run: &mut Run) -> Result<bool, Error> {
        let mut steps = None;
        for &(n, a, weight) in at {
            let Story { r, opened, round, .. } = g.stories[n as usize];
            if steps.is_some_and(|steps| r < steps) {
                break;
            }
            if round == g.round {
                continue;
            }
            g.stories[n as usize].round = g.round;
            self.counts.reads[who.1] += 1;
            #[cfg(test)]
            if who.1 == self.batch.top {
                self.batch.looked_over.push((g.round, n, weight));
            }
            if opened != 0 {
                if let Some(least) = self.batch.likely.filter(|_| who.1 == self.batch.top) {
                    self.solve_likely_at(g, who.1, (n, weight), least, run)?;
                } else if let Some(least) = run.least.filter(|_| self.config.on_the_way) {
                    self.solve_wide_at(g, who, (n, a, weight), least, run)?;
                }
            }
            if g.stories[n as usize].old {
                g.forget_what_went(n);
                self.read_again(g, who, n);
                steps = Some(r);
            }
        }
        if steps.is_some() {
            g.sweep(root);
        }
        Ok(steps.is_some())
    }

    /// The histories where a model stands open are told that it is solved.
    fn tell(&mut self, g: &mut Graph, level: usize, x: u32) {
        self.counts.reads[level] += g.solved(x) as u64;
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

    /// What the tables alone say about the decision, with every action possible for every model.
    fn first_look(&mut self, g: &Graph, (agent, level): (usize, usize), root: u32, one: bool) -> Pass {
        let story = &g.stories[root as usize];
        let (v, margins) = self.judged(story, agent);
        self.counts.reads[level] += story.margins_read();
        self.stand_by(v, &margins, story.acts.len(), self.even[agent]);
        if !known(v, one) {
            return Pass::Solve(Vec::new(), None);
        }
        self.end_round(story, 0, None);
        Pass::Known(v)
    }

    /// One pass: opens histories until what is asked is known or until what is not opened yet could no longer settle it alone. Then the models of the
    /// next batch.
    fn pass(&mut self, g: &mut Graph, who: (usize, usize), root: u32, one: bool, run: &mut Run) -> Result<Pass, Error> {
        let (agent, level) = who;
        let (own, even) = (self.side[agent].n, self.even[agent]);
        let top = level == self.batch.top;
        self.counts.rounds[level] += 1;
        run.on_the_way = 0;
        // Where an action has gone on, the lower rows of the tables are no bounds for the open mass any more: i no longer repeats one action there. They
        // guide the pass; before anything is claimed or a batch is chosen, `charge` puts what i's lower policy returns in their place. Only then do the
        // widths of the open models and i's own part add up to the whole of what is open. In the control no open model is behind an opened action.
        // With `Config::likeliest` open mass stays at the root alone, and there is none once all models there are solved.
        let leaves = matches!(self.meets(), Meets::Look | Meets::Leave) || (self.config.likeliest && !g.stories[root as usize].cells.is_empty());
        let mut charged = !leaves;
        loop {
            self.bring(g, who);
            let story = &g.stories[root as usize];
            let (v, margins) = self.judged(story, agent);
            self.counts.reads[level] += story.margins_read();
            let holds = charged || story.opened == 0;
            if holds && top {
                self.stand_by(v, &margins, own, even);
                #[cfg(test)]
                self.take_down(g, who, root, &margins);
            }
            if known(v, one) {
                if holds {
                    #[cfg(test)]
                    run.pair.take();
                    if top {
                        self.end_round(&g.stories[root as usize], run.on_the_way, None);
                    }
                    return Ok(Pass::Known(v));
                }
                self.charge(g, who, root);
                charged = true;
                continue;
            }
            let (x, b) = leader_and_rival(v, &margins, own, even);
            #[cfg(test)]
            run.pair.replace((x, b));
            // The lead of x over b lies between -gap and room.
            let (gap, room) = (-margins[x * own + b], -margins[b * own + x]);
            let Plans { waits, open, at: places } = self.plans(g, who, root, x, b);
            if self.config.look_again && self.look_at_waiting(g, who, waits.iter().map(|x| x.0)) {
                charged = !leaves;
                continue;
            }
            if self.look_over(g, who, root, &places, run)? {
                charged = !leaves;
                continue;
            }
            if self.config.on_the_way
                && let Some(least) = run.least
                && self.solve_wide(g, who, &places, least, run)?
            {
                charged = false;
                continue;
            }
            if let Some(least) = self.batch.likely.filter(|_| top)
                && self.solve_likely(g, who, &places, least, run)?
            {
                charged = false;
                continue;
            }
            let mine: f64 = waits.iter().map(|w| w.2).sum();
            // The open widths have to add up to the lead of the best action, or a round could solve models that no proof needs. The whole of what is
            // open is at least gap + room, one of the two is at least that lead, and so it is enough that i's own part exceeds neither.
            let enough = mine <= even + if v.certain != 0 { open } else { min(gap, room) };
            #[cfg(test)]
            let enough = enough && !self.config.deep;
            if !waits.is_empty() && !(enough && leaves) {
                let waits = if self.config.one_by_one { vec![self.cheapest(g, level, &waits)] } else { waits };
                self.open_all(g, who, waits)?;
                charged = !leaves;
                continue;
            }
            if !holds {
                self.charge(g, who, root);
                charged = true;
                continue;
            }
            if self.config.likeliest || self.config.threshold.is_some() {
                let models = || places.iter().map(|x| x.0).chain([root]).flat_map(|n| g.stories[n as usize].open_models());
                if models().next().is_none() {
                    if waits.is_empty() {
                        return Err(undecided());
                    }
                    self.open_all(g, who, waits)?;
                    charged = !leaves;
                    continue;
                }
                let models = if self.config.record { models().collect::<BTreeSet<u32>>().len() } else { 0 };
                if self.config.threshold.is_some() {
                    run.behind = places.iter().fold(0.0, |most, &(n, _, weight)| max(most, self.likeliest_at(g, level, n).map_or(0.0, |x| weight * x.1)));
                }
                let batch = Batch { gap, room, own: mine, open, level: 0.0, narrowest: 0.0, few: 0, solved: 0, models };
                self.end_round(&g.stories[root as usize], run.on_the_way, Some(batch));
                return Ok(Pass::Solve(Vec::new(), None));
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
            let choice = batch_of(&open, gap, run.solved, self.config.part, even);
            // A division for every width down to the level.
            self.counts.reads[level] += choice.wide as u64;
            if self.config.record && top {
                let all = open.iter().map(|w| w.1).sum();
                let batch = Batch { gap, room, own: mine, open: all, level: choice.level, narrowest: 0.0, few: choice.few, solved: 0, models: open.len() };
                self.end_round(&g.stories[root as usize], run.on_the_way, Some(batch));
                open.iter().for_each(|&(item, w)| self.batch.note_width(item, w));
            }
            return Ok(Pass::Solve(open.into_iter().take(choice.wide).collect(), Some(choice)));
        }
    }

    #[cfg(test)]
    fn take_down(&mut self, g: &Graph, who: (usize, usize), root: u32, margins: &[f64]) {
        let (mut g, counts) = (g.clone(), self.counts.clone());
        self.charge(&mut g, who, root);
        self.counts = counts;
        self.batch.taken.push([margins.to_vec(), g.stories[root as usize].margins()]);
    }

    /// The open models that are at least `width` wide at one history of the two plans, where nothing has gone on yet, are solved, and what is known there is
    /// read again. Whether there were any, or some that were solved elsewhere since they were met.
    fn solve_wide(&mut self, g: &mut Graph, who: (usize, usize), at: &[(u32, usize, f64)], width: f64, run: &mut Run) -> Result<bool, Error> {
        let mut any = false;
        for &(n, a, weight) in at {
            if g.stories[n as usize].opened != 0 {
                continue;
            }
            self.solve_wide_at(g, who, (n, a, weight), width, run)?;
            if g.stories[n as usize].old {
                self.read_again(g, who, n);
                any = true;
            }
        }
        Ok(any)
    }

    /// The same models at one history with this weight, under own action `a`.
    fn solve_wide_at(&mut self, g: &mut Graph, who: (usize, usize), (n, a, weight): (u32, usize, f64), width: f64, run: &mut Run) -> Result<(), Error> {
        let (even, mut found, mut read) = (self.even[who.0], Vec::new(), 0);
        for cell in &g.stories[n as usize].cells {
            let (all, looked) = cell.width(a);
            read += looked + cell.models.len();
            found.extend(cell.models.iter().map(|x| (x.0, weight * all * x.1 / cell.mass())).filter(|x| x.1 >= width - even && !self.items[x.0 as usize].done));
        }
        self.counts.reads[who.1] += read as u64;
        for (x, w) in found {
            self.solve(x)?;
            run.on_the_way += 1;
            self.tell(g, who.1, x);
            if self.config.record && who.1 == self.batch.top {
                self.batch.note_width(x, w);
            }
        }
        Ok(())
    }

    /// `Config::one_by_one`: the history with the most width for each model that has to be solved there. Its number of models and its width are read, and one is
    /// divided by the other.
    fn cheapest(&mut self, g: &Graph, level: usize, waits: &[(u32, usize, f64)]) -> (u32, usize, f64) {
        self.counts.reads[level] += 3 * waits.len() as u64;
        let worth: Vec<f64> = waits.iter().map(|&(n, _, width)| width / (1 + g.stories[n as usize].not_settled().count()) as f64).collect();
        waits[first_best(worth.iter().copied(), 0.0)]
    }

    fn open_all(&mut self, g: &mut Graph, who: (usize, usize), waits: Vec<(u32, usize, f64)>) -> Result<(), Error> {
        let meets = self.meets();
        waits.into_iter().try_for_each(|(n, a, _)| if meets == Meets::Later { self.solve_and_go_on(g, who, n, a) } else { self.go_on_from(g, who, n, a, meets) })
    }

    /// The two plans that begin with `x` and `b` and go on with the largest upper values.
    fn plans(&mut self, g: &Graph, (agent, level): (usize, usize), root: u32, x: usize, b: usize) -> Plans {
        let (own, even) = (self.side[agent].n, self.even[agent]);
        let mut plan: BTreeMap<(Reverse<usize>, u32, usize), f64> = BTreeMap::new();
        let top = &g.stories[root as usize];
        plan.insert((Reverse(top.r), root, x), 1.0);
        plan.insert((Reverse(top.r), root, b), 1.0);
        // At the root the open mass counts once, for the difference of the two.
        let mut found = Plans { waits: Vec::new(), open: -(top.gaps[x * own + b] + top.gaps[b * own + x]), at: Vec::new() };
        let mut read = 2;
        while let Some(((_, n, a), weight)) = plan.pop_first() {
            let story = &g.stories[n as usize];
            let act = &story.acts[a];
            if story.opened >> a & 1 == 1 {
                read += 2 * act.kids.len();
                for &(kid, p) in &act.kids {
                    let below = &g.stories[kid as usize];
                    let (lo, up) = below.value();
                    if up > lo + even {
                        read += 1;
                        *plan.entry((Reverse(below.r), kid, below.act_up)).or_default() += weight * self.gamma * p;
                    }
                }
            } else if story.unsolved() {
                // In the control what is not solved yet waits like the rest.
                read += 2;
                if act.up > act.lo + even {
                    read += 1;
                    found.waits.push((n, a, weight * (act.up - act.lo)));
                }
            } else if act.table.1 > act.table.0 + even {
                read += 3;
                found.waits.push((n, a, weight * (act.table.1 - act.table.0)));
            }
            if n != root && !story.cells.is_empty() {
                read += 3;
                found.open += weight * (act.open.1 - act.open.0);
                found.at.push((n, a, weight));
            }
        }
        self.counts.reads[level] += read as u64;
        found
    }

    /// The open models in the two plans with what each adds to the gap, the widest first. Among models of the same width the first that was met. A model
    /// solved on the way is one of them as long as it stands open at a history that has gone on: without it the widths and i's own part would not add up to
    /// the whole of what is open, and `batch_of` could choose a level that is too low.
    fn ranked(&mut self, g: &Graph, (agent, level): (usize, usize), root: u32, (x, b): (usize, usize), at: &[(u32, usize, f64)]) -> Vec<(u32, f64)> {
        let even = self.even[agent];
        let mut widths: FxHashMap<u32, f64> = FxHashMap::default();
        let mut read = 0;
        let mut add = |cell: &Cell, width: f64, looked: usize| {
            cell.models.iter().for_each(|&(item, w)| *widths.entry(item).or_default() += width * w / cell.mass());
            read += cell.models.len() + looked;
        };
        for cell in &g.stories[root as usize].cells {
            add(cell, -(cell.lead(x, b) + cell.lead(b, x)), cell.leads_read(x, b));
        }
        for &(n, a, weight) in at {
            for cell in &g.stories[n as usize].cells {
                let (width, looked) = cell.width(a);
                add(cell, weight * width, looked);
            }
        }
        // Every width is read once more, to leave out what is closed and for `batch_of`.
        self.counts.reads[level] += (read + widths.len()) as u64;
        let mut open: Vec<(u32, f64)> = widths.into_iter().filter(|w| w.1 > even).collect();
        open.sort_unstable_by(|p, q| q.1.partial_cmp(&p.1).unwrap().then(p.0.cmp(&q.0)));
        open.chunk_by_mut(|p, q| p.1 - q.1 <= even).for_each(|same| same.sort_unstable_by_key(|w| w.0));
        open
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
        self.counts.looked[who.1] += 1;
        let story = &self.batch.graphs[who.1].stories[n as usize];
        let (v, _) = self.judged(story, who.0);
        self.counts.reads[who.1] += story.margins_read();
        self.hold(x, v);
        self.counts.by_tables[who.1] += self.items[x as usize].done as u64;
        Ok(())
    }

    /// What the leads at a root say about its best actions, and the leads.
    fn judged(&self, story: &Story, agent: usize) -> (Verdict, Vec<f64>) {
        let (own, margins) = (story.acts.len(), story.margins());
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
        let atoms = self.belief(x);
        let mut g = std::mem::take(&mut self.batch.graphs[level]);
        let found = self.story_of(&mut g, (agent, level), self.horizon, atoms, Meets::Later);
        self.batch.graphs[level] = g;
        let n = found?;
        self.batch.roots.insert(x, n);
        Ok(n)
    }

    /// The belief of a model above level 1.
    fn belief(&self, x: u32) -> Rc<[Atom]> {
        let Kind::Met(Met::Atoms(atoms)) = &self.items[x as usize].kind else { unreachable!("a model above level 1 that no other search holds") };
        atoms.clone()
    }

    fn solve_above(&mut self, x: u32) -> Result<(), Error> {
        self.glance(x)?;
        if self.items[x as usize].done {
            return Ok(());
        }
        let who = (self.items[x as usize].agent, self.items[x as usize].level);
        let v = if self.config.every_level {
            self.in_rounds(who, self.belief(x).to_vec(), false)?
        } else {
            let root = self.root_story(x)?;
            let mut g = std::mem::take(&mut self.batch.graphs[who.1]);
            let result = self.whole_set(&mut g, who, root);
            if result.is_ok() {
                g.let_go(self.config.hold);
            }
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
        let (own, even) = (self.side[agent].n, self.even[agent]);
        loop {
            self.bring(g, who);
            self.counts.reads[level] += 2 * own as u64;
            let story = &g.stories[root as usize];
            let v = verdict(own, |x, b| story.acts[x].lo - story.acts[b].up, story.value().0, story.value().1, self.rounding[agent]);
            if v.possible == v.certain {
                return Ok(v);
            }
            let mut waits = Vec::new();
            for narrow in [self.narrow[agent], even] {
                let acts = &g.stories[root as usize].acts;
                let mut open = bits(v.possible).filter(|&a| acts[a].up - acts[a].lo > narrow);
                if open.clone().next().is_none() {
                    continue;
                }
                let a = open.nth(first_best(open.clone().map(|a| acts[a].up), even)).expect("an action");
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
            self.counts.reads[who.1] += 2 * story.acts[a].kids.len() as u64;
            for &(kid, _) in &story.acts[a].kids {
                let below = &g.stories[kid as usize];
                let (lo, up) = below.value();
                if up > lo + self.even[who.0] && seen.insert(kid) {
                    plan.push((kid, below.act_up));
                }
            }
        }
        waits
    }

    /// Where a model goes after its action when its observations follow this law, in `Ways::list`. For a search at `level`.
    fn ways(&mut self, x: u32, action: usize, law: &Law, level: usize) -> Result<Range<usize>, Error> {
        if let Some(seen) = self.batch.ways.seen(x, action, law) {
            return Ok(seen);
        }
        let number = self.told[self.items[x as usize].agent].number(law);
        if let Some(known) = self.batch.ways.known(x, action, law, number) {
            return Ok(known);
        }
        let mut all = std::mem::take(&mut self.batch.ways.space);
        all.clear();
        if let Item { agent, kind: Kind::Mind { mind, .. }, .. } = self.items[x as usize] {
            // All that follows the action was made at once; it is asked for once.
            let after = match self.batch.ways.known_after(x, action) {
                Some(after) => after,
                None => {
                    let after = self.minds_after(agent, mind, action)?;
                    self.batch.ways.keep_after(x, action, after)
                }
            };
            for &(o, p) in law.iter() {
                let next = self.batch.ways.after[after.clone()].iter().find(|y| y.0 == o).ok_or_else(|| impossible(1, action))?.1;
                all.push((next, p));
            }
        } else {
            for &(o, p) in law.iter() {
                all.push((self.follow_up(x, action, o)?, p));
            }
        }
        let (ways, added) = self.batch.ways.keep(x, action, law, number, &all);
        self.batch.ways.space = all;
        self.counts.reads[level] += added as u64;
        Ok(ways)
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
        // Observations that lead to the same history lead to the same model.
        let mut kids: BTreeMap<u32, (Rc<[Atom]>, Vec<u32>)> = BTreeMap::new();
        for &(o, kid, _) in &g.stories[root as usize].acts[action].seen {
            kids.entry(kid).or_insert_with(|| (g.stories[kid as usize].atoms.clone(), Vec::new())).1.push(o);
        }
        self.batch.graphs[level] = g;
        opened?;
        for (atoms, observations) in kids.into_values() {
            self.counts.equal[level] += atoms.len() as u64;
            let next = self.item_holding(agent, level, atoms)?;
            observations.into_iter().for_each(|o| _ = self.items[x as usize].next.insert((action, o), next));
        }
        self.items[x as usize].next.get(&(action, observation)).copied().ok_or_else(|| impossible(level, action))
    }
}

/// Whether a search is over: `one` action is proven best, or the whole set is known.
fn known(v: Verdict, one: bool) -> bool {
    v.certain == v.possible || (one && v.certain != 0)
}

/// The possible action whose smallest lead over another possible one is the largest, and that other one. Once an action is proven best the others are its
/// rivals.
fn leader_and_rival(v: Verdict, margins: &[f64], own: usize, even: f64) -> (usize, usize) {
    let candidates = if v.certain != 0 { v.certain } else { v.possible };
    let rival = |x: usize| {
        let mut others = bits(v.possible & !v.certain).filter(move |&b| b != x);
        others.clone().next()?;
        others.nth(first_best(others.clone().map(|b| -margins[x * own + b]), even))
    };
    let mut pairs = bits(candidates).filter_map(|x| Some((x, rival(x)?)));
    pairs.nth(first_best(pairs.clone().map(|(x, b)| margins[x * own + b]), even)).expect("a pair")
}

/// Which open models a batch may solve and how many it needs, the widest first.
#[derive(Debug, PartialEq)]
struct Choice {
    /// The fewest that could close the gap, and at least half as many as were solved so far, but no more than `wide`.
    few: usize,
    /// None is narrower than `level`, at which the widths, each counted up to it at most, add up to `part` of their sum. The widest is always in.
    wide: usize,
    level: f64,
}

fn batch_of(open: &[(u32, f64)], gap: f64, solved: usize, part: f64, even: f64) -> Choice {
    let (sum, mut left) = (open.iter().map(|w| w.1).sum::<f64>(), gap);
    let more = |w: &&(u32, f64)| {
        let more = left > even;
        left -= w.1;
        more
    };
    let few = open.iter().take_while(more).count().max(1);
    let (mut level, mut tail) = (open[0].1, sum);
    for (k, w) in open.iter().enumerate() {
        tail -= w.1;
        level = (part * sum - tail) / (k + 1) as f64;
        if open.get(k + 1).is_none_or(|next| next.1 <= level) {
            break;
        }
    }
    let wide = open.iter().take_while(|w| w.1 >= level - even).count().max(1);
    Choice { few: few.max(solved / 2).min(wide), wide, level }
}

impl State {
    fn note_width(&mut self, item: u32, width: f64) {
        let widest = self.widest.entry(item).or_default();
        *widest = max(*widest, width);
    }
}

#[test]
fn the_size_of_a_batch() {
    let open = |widths: &[f64]| widths.iter().enumerate().map(|(k, &w)| (k as u32, w)).collect::<Vec<_>>();
    let choice = |widths: &[f64], gap: f64, solved: usize, part: f64| batch_of(&open(widths), gap, solved, part, 1e-13);
    // min(t, 4) + min(t, 2) + 2 min(t, 1) = 4 at t = 1.
    assert_eq!(choice(&[4.0, 2.0, 1.0, 1.0], 0.5, 0, 0.5), Choice { few: 1, wide: 4, level: 1.0 });
    assert_eq!(choice(&[4.0, 2.0, 1.0, 1.0], 6.5, 0, 0.5), Choice { few: 3, wide: 4, level: 1.0 });
    assert_eq!(choice(&[4.0, 2.0, 1.0, 1.0], 0.5, 9, 0.5), Choice { few: 4, wide: 4, level: 1.0 });
    // Four times t is a quarter of 8.
    assert_eq!(choice(&[4.0, 2.0, 1.0, 1.0], 0.5, 9, 0.25), Choice { few: 4, wide: 4, level: 0.5 });
    // A gap that is closed up to rounding needs no other model.
    assert_eq!(choice(&[4.0, 2.0, 1.0, 1.0], 6.0 + 1e-14, 0, 0.5).few, 2);
    // One wide model and many narrow ones: the narrow ones stay open, however many were solved so far.
    let mut widths = vec![10.0];
    widths.extend([0.01; 100]);
    let Choice { few, wide, level } = choice(&widths, 9.0, 50, 0.5);
    assert!(few == 1 && wide == 1 && (level - 4.5).abs() < 1e-12, "{few} and {wide} at least {level} wide");
    assert_eq!(choice(&[3.0], 9.0, 50, 0.5), Choice { few: 1, wide: 1, level: 1.5 });
}
