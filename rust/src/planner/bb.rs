//! The published branch and bound for I-POMDPs, the standard heuristic search, and the steps that lead from the first to our planner: one
//! engine with switches, and every product of its belief arithmetic counted. Exact beliefs only. No clock is read here.
//!
//! - `bb`: Sonu, Chen and Doshi, JAIR 59 (2017), section 5, Algorithms 2 to 5. A round goes down from the root. At a history it takes the
//!   action with the largest upper value. An action taken for the first time gets a child for every observation, each with its nested
//!   belief and with bounds from two tables over physical states; else the round goes on in all of its children. Actions whose upper value
//!   lies below the largest lower one are dropped. The search ends when the two values of the root are equal.
//!   Two things in it are ours. The tables choose one action of j for reward, transition and observation together; the printed ones choose
//!   it for every single number, which bounds a value only as long as no later value is negative (`Tables`). And a model of j is solved by
//!   the same search one level down, until every action that is not dropped is closed, because i needs all of j's best actions.
//! - `hsvi`: every model of j is solved by enumeration when it is first needed; then the standard online search on what is one agent's
//!   problem: the largest upper value, the observation with the largest weighted gap, one new history for each round, until the root's gap
//!   is at most epsilon.
//! - `bb-early`, `hsvi-early`: the same with the best end that they can have. A search ends as soon as what is asked is known: at i's root when the
//!   largest lower value is at least the upper value of every other action, at a model of j when its set of best actions is known.
//!   `bb-early-free` is a floor and no method: the published table is counted as if it cost nothing (`Rules::free`).
//! - `s3-early`: the standard search whose models of j are solved by the same search one level down, not by enumeration. At level 2 it is `hsvi-early`
//!   but for the models of level 1.
//! - `NAME-last1`, for `bb-early`, `hsvi-early`, `s3-early` and others: the same with every model of level 1 solved by `level_one.rs`, whose tables and
//!   vectors serve all of them, the last step from vectors; `-last0`, `-last2` and so on in the same way.
//! - `NAME-again`, for `bb-early`, `hsvi-early` and `s3-early`: the same, but what is known by now about the models in a history is asked before any of them
//!   is solved for it (`Rules::again`). Else a history keeps the bounds that it was made with, though its models have been solved for another one since.
//! - `NAME-plain`: the same where what several products or beliefs above level 1 have in common is worked out again for each: observations of the other
//!   agent that lead it to one model, the masses of physical state and other agent's action, own observations that tell the same, and physical states
//!   that lead on in the same way (`Rules::together`, `pooled`, `alike`, `places`); where a mass is multiplied by its reward even if that is zero
//!   (`Rules::paying`); and where the probability of an observation is added up beside the belief whose masses add up to it (`Rules::read_off`).
//! - `s1` to `s5`, `planner`: the ladder, each step on top of the one before (`Rules::named`). The last is our planner with exact beliefs, as it was at
//!   commit 90bdba5; `planner-timed` is the one of the timed program, which leaves out products that nothing asks for.
//! - `exact`: the exact solver of `exact.rs` with its products counted.
//!
//! The tables over physical states are those of `state_tables.rs` and `published.rs`; `planner` alone keeps the ones of our planner. The beliefs and their
//! arithmetic stand in `minds.rs`.

use std::cell::Cell;
use std::rc::Rc;

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::{json, Map, Value as J};

use super::level_one::{self, LevelOne};
use super::state_tables::{largest, Side};
use super::{plausible_sets, tighten, Bank, Config, Plan, LEVEL0};
use crate::belief::{self, Belief, Error, FilterState, Model};
use crate::exact::{max_first, REFERENCE_BRANCHES, TIE_TOLERANCE};
use crate::num::{argmax, fsum, max, min};
use crate::physics::Physics;
use crate::run::{greedy_policy, GAMMA};

mod alike;
mod command;
mod lists;
mod minds;
mod published;
#[cfg(test)]
mod tests;

use alike::Alike;
pub use command::main;
use lists::{Lists, Move, Room, Sequences};
use minds::{bits, same, sum, After, Atom, Id, Level, Mind, Run, Scratch, Steps, Sums, MOST, NONE};
use published::{best_sequence, Published};

/// How the tables over physical states choose the actions of j.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tables {
    /// One action for each state and own action, the same for reward, transition and observation. Valid for rewards of any sign.
    Joint,
    /// As printed: chosen for the reward and for every single probability on its own.
    Printed,
    /// As printed, after the smallest reward has been taken off every step, also off the steps after the end: then no value is negative.
    Shifted,
}

/// The switches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rules {
    /// i's own problem is enumerated as well: the exact solver.
    enumerate: bool,
    /// Models of j are solved by enumeration, else by the same search one level down.
    exact_models: bool,
    tables: Tables,
    /// The lower table holds every fixed sequence of own actions, as published, else only one action repeated, as in our planner.
    sequences: bool,
    /// The table of sequences is counted as if it cost nothing and had one line for each first action: a floor for whatever could be done to make this
    /// table smaller, and no program that could exist.
    free: bool,
    /// The first step of a new history's bounds uses j's modeled actions, else the tables cover it like every later step.
    modeled_step: bool,
    /// A round follows the one observation with the largest weighted gap, else all of them.
    one_branch: bool,
    /// The nested belief of a child is formed when the search enters it, and a model inside it is updated for the observations that occur there; else
    /// all children are formed as soon as their action is opened, and a model is updated for all of its observations in one pass over its atoms.
    late_beliefs: bool,
    /// The last two steps are solved at once.
    two_steps: bool,
    /// i's search ends when all of its best actions are known, else when its two values are equal, which proves one of them.
    whole_set: bool,
    /// A search ends as soon as what is asked is known, however wide the value still is: one best action of i, the set of best actions of a model.
    early: bool,
    /// Actions are dropped by their bounds, else the bounds decide the order only and everything is opened.
    drop: bool,
    /// Beliefs that differ by rounding only are one, and histories of one level with the same belief and steps to go are one, in all searches of the
    /// level: what is learnt on one way to them holds on all.
    merge: bool,
    /// Habits of our planner that change no bound: its own tables over physical states; a search makes a first round even where the first bounds
    /// already tell the set of best actions.
    habits: bool,
    /// Where a belief moves on, observations of the other agent that lead it to the same model are one, their probabilities added up first. Only with
    /// `merge`: else every belief is the one of the exact filter to the last bit.
    together: bool,
    /// The masses of physical state and other agent's action are added up once for a belief, and the rewards of all own actions and the probabilities of
    /// their observations are worked out from them. Above level 1, and only with `merge`.
    pooled: bool,
    /// Own observations that tell the same are one (`alike.rs`), above level 1. Only with `pooled`.
    alike: bool,
    /// An expected reward is worked out from those masses alone whose reward is not zero (`alike.rs`), above level 1. Only with `pooled`.
    paying: bool,
    /// A belief above level 1 holds one state for all physical states that lead on in the same way (`Side::first`), where it is given and where it moves
    /// on. Only with `merge`.
    places: bool,
    /// The probability of an observation is read off the belief after it: the masses add up to it before they are divided. No search asks for it before
    /// that. Else it is added up apart: above level 1 where the beliefs behind all observations of an action are formed at once, and at every level for
    /// all observations of an action before the first of their beliefs.
    read_off: bool,
    /// What is known by now about the models of a history is asked before any of them is solved for it. For those that are solved, for this history or for
    /// another one, the first step of its bounds goes by their actions, for the others the tables stand in (`Engine::partly`). If its value moves by that,
    /// the search chooses anew; and before it solves models it asks every other history of its plan that waits for some (`Engine::ask_plan`). Without this
    /// rule the bounds of a history stay as they were made. Only with `early`, `merge` and `modeled_step`.
    again: bool,
    /// Models of level 1 are solved by `level_one.rs`, this many of their last steps from vectors, else by the search here.
    last: Option<usize>,
    /// A habit that it had until commit 90bdba5: a new history gets the observation probabilities of all its actions. The timed program makes them for
    /// an action when the search first follows it, and at a root also for every action that the bounds alone have closed (`Engine::score`).
    all_outlooks: bool,
}

impl Rules {
    /// `NAME-apart`: the same with equal histories kept apart. `NAME-last1`: the same with models of level 1 solved by `level_one.rs`. `NAME-plain`: the
    /// same where what several products have in common is worked out again for each of them. `NAME-again`: the same with `again`, for the forms with an
    /// early end; it stands before the others.
    pub fn named(method: &str) -> Option<Rules> {
        if let Some(name) = method.strip_suffix("-plain") {
            return Rules::named(name).filter(|rules| rules.merge && !rules.enumerate).map(|rules| Rules { together: false, pooled: false, alike: false, paying: false, places: false, read_off: false, ..rules });
        }
        if let Some((name, last)) = method.rsplit_once("-last") {
            let (last, rules) = ((0..10).find(|k| last == k.to_string())?, Rules::named(name)?);
            return (rules.merge && !rules.enumerate && !rules.habits).then_some(Rules { last: Some(last), ..rules });
        }
        if let Some(name) = method.strip_suffix("-apart") {
            return Rules::named(name).filter(|rules| !rules.again).map(|rules| Rules { merge: false, ..rules });
        }
        if let Some(name) = method.strip_suffix("-again") {
            return ["bb-early", "hsvi-early", "s3-early"].contains(&name).then(|| Rules { again: true, modeled_step: true, ..Rules::named(name).unwrap() });
        }
        let bb = Rules {
            enumerate: false,
            exact_models: false,
            tables: Tables::Joint,
            sequences: true,
            free: false,
            modeled_step: false,
            one_branch: false,
            late_beliefs: false,
            two_steps: false,
            whole_set: false,
            early: false,
            drop: true,
            merge: true,
            habits: false,
            together: true,
            pooled: true,
            alike: true,
            paying: true,
            places: true,
            read_off: true,
            again: false,
            last: None,
            all_outlooks: false,
        };
        let s1 = Rules { modeled_step: true, ..bb };
        let s1r = Rules { sequences: false, ..s1 };
        let s2 = Rules { one_branch: true, ..s1r };
        let s3 = Rules { late_beliefs: true, ..s2 };
        let s4 = Rules { two_steps: true, ..s3 };
        let s5 = Rules { whole_set: true, ..s4 };
        let hsvi = Rules { exact_models: true, ..s3 };
        Some(match method {
            "bb" => bb,
            "bb-repeat" => Rules { sequences: false, ..bb },
            "bb-shifted" => Rules { tables: Tables::Shifted, ..bb },
            "bb-printed" => Rules { tables: Tables::Printed, ..bb },
            "bb-whole" => Rules { drop: false, ..bb },
            "bb-early" => Rules { sequences: false, early: true, ..bb },
            "bb-early-sequences" => Rules { early: true, ..bb },
            "bb-early-free" => Rules { early: true, free: true, ..bb },
            "s1" => s1,
            "s1r" => s1r,
            "s2" => s2,
            "s3" => s3,
            "s3-early" => Rules { early: true, ..s3 },
            "s4" => s4,
            "s5" => s5,
            "planner" => Rules { merge: false, habits: true, read_off: false, all_outlooks: true, ..s5 },
            "planner-timed" => Rules { merge: false, habits: true, read_off: false, ..s5 },
            "hsvi" => hsvi,
            "hsvi-sequences" => Rules { sequences: true, ..hsvi },
            "hsvi-early" => Rules { early: true, ..hsvi },
            "exact" => Rules { enumerate: true, exact_models: true, merge: false, ..bb },
            _ => return None,
        })
    }
}

// ---------------------------------------------------------------- the work

/// What a product belongs to: the expected reward of an action, the probabilities of its observations, the nested belief of a history, the
/// update of a model inside such a belief, the masses of physical state and other agent's action that are added up over the models, and the masses of
/// physical state.
const REWARD: usize = 0;
const OUTLOOK: usize = 1;
const HISTORY: usize = 2;
const MODEL: usize = 3;
const PAIR: usize = 4;
const STATE: usize = 5;
const KINDS: [&str; 6] = ["rewards", "observation_probabilities", "beliefs_of_histories", "updates_of_models", "masses_of_state_and_action", "masses_of_state"];

/// The work of the searches of one level.
#[derive(Clone, Default)]
struct Work {
    /// Products (state and model, other agent's action, next state, observation) by kind, as `COUNTS.md` of the prototype counts them: one for
    /// the reward of (atom, other's action) under an own action, one for each (next state, own observation, other's observation) after it. With
    /// `Rules::pooled` rewards and probabilities of observations take one for each (physical state, other's action) in place of (atom, other's action),
    /// and every mass that is added to another one before counts one; with `Rules::paying` a reward takes none where it is zero.
    rows: [u64; KINDS.len()],
    /// Look-ups: products of a history's mass at one physical state with one entry of a table over physical states (of returns, or of the next
    /// state and observation). They do not grow with the nested belief.
    lookups: u64,
    /// Numbers read to bring intervals up to date, to drop actions, to choose where to go on and to see whether the end is reached: the ends of
    /// the intervals of actions and children, sums of look-ups that are compared, and one for every history that is told of a move below it. Neither a
    /// product nor a look-up counts them. Where equal histories are one, numbers are read again only after one of them has moved, and one reading does for
    /// all that is asked of them; our planner reads them anew for each question.
    bookkeeping: Cell<u64>,
    /// For every mass of a nested belief that is formed two: all of them are added up, and each is divided by their sum.
    scaled: u64,
    /// For every mass of a nested belief one, when it is compared with that of an equal belief or kept, and for every pair of physical state and other
    /// agent's action that a belief holds possible one, when their list is looked for.
    equal: u64,
    /// Different models of this level in the beliefs formed one level up.
    met: u64,
    /// Models whose actions were needed: those whose best actions the tables at their own belief already tell, and the others, in which the search
    /// took at least one step.
    by_tables: u64,
    searched: u64,
    /// Those that `level_one.rs` has solved.
    by_module: u64,
    /// Of the first two, those that ended before a first round.
    at_start: u64,
    rounds: u64,
    longest: u64,
    /// Histories with bounds of their own, actions opened at them, and nested beliefs formed for histories and for models.
    histories: u64,
    openings: u64,
    beliefs: u64,
    updates: u64,
}

impl Work {
    fn json(&self, level: usize, module: bool) -> J {
        let rows: Map<String, J> = KINDS.iter().zip(self.rows).map(|(k, n)| (k.to_string(), J::from(n))).collect();
        let mut out = json!({"level": level, "models_met": self.met, "models_by_tables": self.by_tables, "models_searched": self.searched, "rounds": self.rounds,
               "longest_search": self.longest, "histories": self.histories, "openings": self.openings, "beliefs": self.beliefs, "updates": self.updates,
               "rows": self.rows.iter().sum::<u64>(), "rows_by_kind": rows, "lookups": self.lookups, "bookkeeping": self.bookkeeping.get(), "scaled": self.scaled,
               "equal": self.equal});
        if module && level == 1 {
            out["models_by_module"] = J::from(self.by_module);
        }
        out
    }
}

// ---------------------------------------------------------------- the tree

/// One observation of an action: its place, bounds on probability times value from the parent's belief, and the child once it has a belief of its own;
/// from then on at the latest its probability.
#[derive(Clone, Copy)]
struct Branch {
    seen: u32,
    child: u32,
    p: f64,
    lo: f64,
    hi: f64,
}

/// Bounds by own action; those behind the agent's actions mean nothing.
type Bounds = [(f64, f64); MOST];

/// A history: the nested belief it leads to, steps to go, bounds on its value and on every action's. Sets of actions have one bit for each.
struct History {
    model: Id,
    r: usize,
    lo: f64,
    hi: f64,
    q: Bounds,
    dropped: u8,
    opened: u8,
    /// Without dropping: actions whose whole tree is open.
    complete: u8,
    solved: bool,
    /// By action its stretch of `Tree::branches`.
    branches: [Run; MOST],
    /// The last round that came here.
    round: u64,
    // With `Rules::merge`, so that nothing is read again before something behind it has moved.
    /// The actions with a child that has moved since their bounds were summed up.
    stale: u8,
    /// Whether bounds of actions have moved since everything below them here was read off them.
    moved: bool,
    /// Where the next round goes on; at a root, whether the search may end.
    choice: u8,
    end: bool,
    /// By action the branch with the largest weighted gap (`Rules::one_branch`).
    widest: [u32; MOST],
    /// The last way that was found to lead here, a place in `Tree::ways`.
    above: u32,
}

impl History {
    fn new(model: Id, r: usize, (lo, hi): (f64, f64), q: Bounds) -> History {
        let (branches, widest) = ([Run::NONE; MOST], [NONE; MOST]);
        let (dropped, opened, complete, solved) = (0, 0, 0, false);
        let (stale, moved, choice, end, above) = (0, false, 0, false, NONE);
        History { model, r, lo, hi, q, dropped, opened, complete, solved, branches, round: 0, stale, moved, choice, end, widest, above }
    }

    /// New bounds of `a`: whatever was read off the old ones has to be read again.
    fn set(&mut self, a: usize, q: (f64, f64), complete: bool) {
        self.q[a] = q;
        self.complete = self.complete & !(1 << a) | (complete as u8) << a;
        self.moved = true;
    }

    fn values(&self) -> (f64, f64, bool) {
        (self.lo, self.hi, self.solved)
    }
}

/// The histories of a search; with `Rules::merge` those of all searches of its level.
#[derive(Default)]
struct Tree {
    nodes: Vec<History>,
    branches: Vec<Branch>,
    /// With `Rules::merge`: the ways that lead to a history, each a history above it, its action and the place of the way found before.
    ways: Vec<(u32, u8, u32)>,
    /// With `Rules::merge`: histories by belief and steps to go.
    places: FxHashMap<(u32, u32), u32>,
    /// With `Rules::again`: what the histories wait for whose models were not all solved when they were made; and whether the round is over, since another
    /// history of its plan has moved.
    waits: FxHashMap<u32, Waits>,
    over: bool,
    /// How often a history that was there has moved.
    moves: u64,
    #[cfg(test)]
    told: bool,
    /// The search at work: its root, what it asks, its rounds so far.
    root: usize,
    whole_set: bool,
    rounds: u64,
    /// The rounds of all searches so far.
    stamp: u64,
    /// Whether this round has opened an action, made or found a history, or moved a bound.
    moved: bool,
}

impl Tree {
    /// Bounds on probability times value of a branch, and whether its child is solved.
    fn ends(&self, x: usize) -> (f64, f64, bool) {
        let b = &self.branches[x];
        match self.nodes.get(b.child as usize) {
            Some(child) => (b.p * child.lo, b.p * child.hi, child.solved),
            None => (b.lo, b.hi, false),
        }
    }

    /// The gap of a branch: the probability times that of its child, nothing if the child is solved.
    fn gap(&self, x: usize) -> f64 {
        let b = &self.branches[x];
        match self.nodes.get(b.child as usize) {
            Some(child) if child.solved => 0.0,
            Some(child) => b.p * (child.hi - child.lo),
            None => b.hi - b.lo,
        }
    }

    /// Takes the branch `x` for the widest if its gap is larger.
    fn wider(&self, widest: &mut (u32, f64), x: usize) {
        let gap = self.gap(x);
        if gap > widest.1 {
            *widest = (x as u32, gap);
        }
    }
}

/// The models of a history that are not solved, as far as it knows, and how many models of their level were solved when it was asked last.
struct Waits {
    open: Vec<u32>,
    solved: u64,
}

/// `NodeBounds` of any table: the first bounds of a history, and per action the bounds on probability times value of every observation, by its number in
/// the physics (none if the tables cover the first step).
struct Start {
    q: Bounds,
    branches: Vec<Vec<(u32, f64, f64)>>,
    /// With `Rules::again`, by own action: what it brings at least to repeat it.
    repeated: [f64; MOST],
}

impl Start {
    fn branch(&self, a: usize, o: u32) -> (f64, f64) {
        let &(_, lo, hi) = self.branches[a].iter().find(|b| b.0 == o).expect("a branch of positive mass");
        (lo, hi)
    }
}

/// Beliefs are one if the sum of their absolute differences is at most this. They are looked up by their probabilities times `BINS`, rounded; the
/// factor keeps common fractions off the edges between two bins.
const SAME: f64 = 1e-13;
const BINS: f64 = 1e11 * std::f64::consts::FRAC_1_SQRT_2;

/// A mass over physical states.
type Mass = Vec<(u32, f64)>;

/// One state of a mass: its weight and its lines of the lower and of the upper table.
type Lines = (f64, Rc<[f64]>, Rc<[f64]>);

/// What a decision gives: how it ended, where `Err(Budget)` is a run that reached a limit; the bounds of all actions then; its rounds.
type Found = (Result<(), Error>, Vec<(f64, f64)>, u64);

// ---------------------------------------------------------------- the engine

pub struct Engine {
    physics: Rc<dyn Physics>,
    horizon: usize,
    gamma: f64,
    rules: Rules,
    /// The most products that a decision may take, look-ups and the making of tables included, and the most memory of the program in KiB.
    limit: u64,
    memory: u64,
    /// Products of nested beliefs, look-ups, and all products at the next reading of the memory.
    spent: u64,
    looks: u64,
    reading: u64,
    work: Vec<Work>,
    /// By level the models met and what is known about them, and first bounds and exact values by model and steps to go. Nothing of it outlives a decision.
    levels: Vec<Level>,
    starts: Vec<FxHashMap<(u32, u32), Rc<Start>>>,
    values: Vec<FxHashMap<(u32, u32), [f64; MOST]>>,
    /// By agent the laws of the physics in lists, and what follows from them for the lists of states of the lowest level.
    steps: [Steps; 2],
    /// Own observations that tell the same, by agent.
    alike: [Alike; 2],
    lists: Lists,
    /// Our planner's bank, for its tolerances and, with its habits, its tables over physical states.
    base: Bank,
    plans: [Plan; 2],
    /// By agent and steps to go what any plan brings at least and at most.
    anything: [Vec<(f64, f64)>; 2],
    side: [Side; 2],
    published: [Published; 2],
    /// With `Rules::last`, below a level 2: what solves the models of level 1, and by its number of a belief the one here.
    one: Option<Box<LevelOne>>,
    one_before: level_one::Counts,
    numbers: FxHashMap<u32, u32>,
    /// By agent, the (state, own action) whose law of the next state and observation against level 0 was made for a first step; the products behind.
    averaged: [FxHashSet<(u32, usize)>; 2],
    averaging: u64,
    /// By level: the histories that its searches share; those of i's last decision.
    graphs: Vec<Tree>,
    /// Products behind the tables that were there when the count began.
    tables_before: u64,
    /// Room that is used again: by level for new beliefs, for sums, for the lines of the tables.
    scratch: Vec<Scratch>,
    room: Room,
    sums: Sums,
    terms: Vec<f64>,
    plain: Vec<f64>,
    lines: Vec<Lines>,
    sequences: Vec<(f64, Rc<published::Lines>)>,
    beginnings: Vec<published::Beginning>,
    parts: Vec<(u32, u32, f64)>,
}

/// What a new count forgets first: all but what follows from the physics alone (its laws, the layouts of `lists.rs`, the tables over physical states);
/// everything.
#[derive(Clone, Copy, PartialEq)]
enum Forget {
    Beliefs,
    Everything,
}

impl Engine {
    pub fn new(physics: Rc<dyn Physics>, level: usize, horizon: usize, rules: Rules, limit: u64) -> Engine {
        let none = Config { simulations: 0, modeled_simulations: 0, pilot: None };
        let base = Bank::new(physics.clone(), horizon, FilterState::exact(REFERENCE_BRANCHES), none, none, (0, level));
        let plan = |agent| {
            // Two beliefs that are taken as one differ by at most `SAME`, once at every step.
            let (lo, hi) = physics.reward_bounds(agent);
            let returns = (0..horizon).fold(0.0, |x, _| 1.0 + GAMMA * x) * max(lo.abs(), hi.abs());
            let more = if rules.merge { horizon as f64 * SAME * returns } else { 0.0 };
            let plan = base.plan(agent);
            Plan { rounding: plan.rounding + more, gap: plan.gap + more, ..plan }
        };
        Engine {
            horizon,
            gamma: GAMMA,
            rules,
            limit,
            memory: u64::MAX,
            spent: 0,
            looks: 0,
            reading: 0,
            work: vec![Work::default(); level + 1],
            levels: Self::levels(&physics, level),
            starts: vec![FxHashMap::default(); level + 1],
            values: vec![FxHashMap::default(); level + 1],
            steps: Self::steps(&physics, level),
            alike: Default::default(),
            lists: Lists::default(),
            plans: [plan(0), plan(1)],
            anything: [0, 1].map(|agent| {
                let (lo, hi) = physics.reward_bounds(agent);
                (0..=horizon).map(|r| (0..r).fold(0.0, |x, _| 1.0 + GAMMA * x)).map(|x| (x * min(0.0, lo), x * max(0.0, hi))).collect()
            }),
            base,
            side: [0, 1].map(|agent| Side::new(&physics, agent, GAMMA, horizon)),
            published: Self::published(&physics, rules),
            one: Self::one(&physics, level, horizon, rules),
            one_before: Default::default(),
            numbers: FxHashMap::default(),
            averaged: Default::default(),
            averaging: 0,
            graphs: (0..=level).map(|_| Tree::default()).collect(),
            tables_before: 0,
            scratch: (0..=level).map(|_| Scratch::default()).collect(),
            room: Room::default(),
            sums: Sums::default(),
            terms: Vec::new(),
            plain: Vec::new(),
            lines: Vec::new(),
            sequences: Vec::new(),
            beginnings: Vec::new(),
            parts: Vec::new(),
            physics,
        }
    }

    /// i stands at the highest level; below it the agents take turns.
    fn levels(physics: &Rc<dyn Physics>, top: usize) -> Vec<Level> {
        (0..=top).map(|level| Level::new(physics, (top - level) % 2, level)).collect()
    }

    fn steps(physics: &Rc<dyn Physics>, top: usize) -> [Steps; 2] {
        [0, 1].map(|agent| Steps::new(physics, agent, (2..=top).any(|level| (top - level) % 2 == agent)))
    }

    fn published(physics: &Rc<dyn Physics>, rules: Rules) -> [Published; 2] {
        [0, 1].map(|agent| Published::new(if rules.tables == Tables::Shifted { min(0.0, physics.reward_bounds(agent).0) } else { 0.0 }))
    }

    fn one(physics: &Rc<dyn Physics>, top: usize, horizon: usize, rules: Rules) -> Option<Box<LevelOne>> {
        rules.last.filter(|_| top > 1).map(|last| Box::new(LevelOne::new(physics, (top - 1) % 2, GAMMA, horizon, last)))
    }

    fn count(&mut self, level: usize, kind: usize, rows: u64) -> Result<(), Error> {
        self.work[level].rows[kind] += rows;
        self.spent += rows;
        self.check()
    }

    fn read(&self, level: usize, numbers: usize) {
        let x = &self.work[level].bookkeeping;
        x.set(x.get() + numbers as u64);
    }

    /// Bounds of actions, read for one more question. Where equal histories are one, all questions are asked at one reading, counted by `read_off`.
    fn reread(&self, level: usize, numbers: usize) {
        if !self.rules.merge {
            self.read(level, numbers);
        }
    }

    /// Ends the run at the limit of all products together or at the limit of memory.
    fn check(&mut self) -> Result<(), Error> {
        // The tables of our planner are counted at the end only.
        let all = self.spent + self.looks + if self.rules.habits { 0 } else { self.table_making() };
        if all > self.limit {
            return Err(Error::Budget("products".into()));
        }
        if self.memory < u64::MAX && all >= self.reading {
            self.reading = all + (1 << 20);
            if resident_kib() > self.memory {
                return Err(Error::Budget("memory".into()));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ nested beliefs

    fn mind(&self, m: Id) -> &Mind {
        &self.levels[m.level].minds[m.k as usize]
    }

    fn mind_mut(&mut self, m: Id) -> &mut Mind {
        &mut self.levels[m.level].minds[m.k as usize]
    }

    fn agent(&self, m: Id) -> usize {
        self.levels[m.level].agent
    }

    /// The state that stands for `state` in the beliefs of a level: the first one met that leads on in the same way.
    fn first(&mut self, level: usize, state: u32) -> u32 {
        if level > 1 && self.rules.merge && self.rules.places { self.side[self.levels[level].agent].first(state) } else { state }
    }

    /// The number of a model that comes from elsewhere, with all models inside, and whether it is another belief than the one given. With
    /// `Rules::merge` it is the first one met that is the same up to rounding. `done`: the numbers of those that came before.
    fn enter(&mut self, m: &Rc<Model>, done: &mut FxHashMap<u32, (u32, bool)>) -> Result<(Id, bool), Error> {
        let level = m.frame.level;
        assert_eq!(m.frame.agent, self.levels[level].agent, "a model of the other agent");
        if level == 0 {
            return Ok((Id { level, k: 0 }, false));
        }
        if let Some(&(k, changed)) = done.get(&m.cid) {
            return Ok((Id { level, k }, changed));
        }
        if level == 1 && self.rules.merge && self.one.is_some() {
            let belief: Vec<(u32, f64)> = m.belief.as_ref().unwrap().mass.iter().map(|x| (x.0, x.2)).collect();
            let mind = self.ask(MODEL, |one| Ok(one.mind(&belief)))?;
            let k = self.numbered(mind);
            // It may stand for others too: the belief above is put together again.
            done.insert(m.cid, (k, true));
            return Ok((Id { level, k }, true));
        }
        let (mut atoms, mut changed) = (Vec::new(), false);
        for (state, other, mass) in m.belief.as_ref().unwrap().mass.iter() {
            assert_eq!(other.frame.level, level - 1, "a belief about models of another level");
            let (other, differs) = self.enter(other, done)?;
            let first = self.first(level, *state);
            changed |= differs || first != *state;
            atoms.push(Atom { state: first, other: other.k, mass: *mass });
        }
        let k = if changed {
            // Models inside or states have become one, and perhaps atoms with them.
            let mut x = std::mem::take(&mut self.scratch[level]);
            x.clear(atoms.len());
            for atom in &atoms {
                x.part(atom.state, atom.other, 1.0);
                x.unit(atom.mass, 1.0, x.parts() - 1, Run::NONE);
                x.follows(0, 1.0);
            }
            x.belief(0, false)?;
            self.count(level, if level + 1 == self.levels.len() { HISTORY } else { MODEL }, x.joined())?;
            let k = self.keep(level, &x, 0, false);
            self.scratch[level] = x;
            k
        } else {
            let k = self.find_or_keep(level, &atoms);
            changed = !same(&self.levels[level].minds[k as usize].atoms, &atoms, false);
            #[cfg(test)]
            self.levels[level].minds[k as usize].model.get_or_insert_with(|| m.clone());
            k
        };
        done.insert(m.cid, (k, changed));
        Ok((Id { level, k }, changed))
    }

    /// The number of a belief: every mass is compared with that of an equal one, or kept.
    fn find_or_keep(&mut self, level: usize, atoms: &[Atom]) -> u32 {
        self.work[level].equal += atoms.len() as u64;
        self.levels[level].one(atoms, self.rules.merge)
    }

    /// The same for one that has just been formed: its masses were added up and divided by their sum.
    fn finished(&mut self, level: usize, atoms: &[Atom]) -> u32 {
        self.work[level].scaled += 2 * atoms.len() as u64;
        self.find_or_keep(level, atoms)
    }

    /// The number of the belief that `x` holds after the observation `o`.
    fn keep(&mut self, level: usize, x: &Scratch, _o: u32, _as_exact: bool) -> u32 {
        let k = self.finished(level, &x.atoms);
        #[cfg(test)]
        self.compare(level, k, x, _o, _as_exact);
        k
    }

    /// What the agent of `m` does, all with the same probability: anything at level 0, else one of the best actions for all `horizon` steps.
    fn law(&mut self, m: Id) -> Result<u8, Error> {
        let law = self.mind(m).law;
        if law != 0 {
            return Ok(law);
        }
        let law = if m.level == 1 && self.one.is_some() { self.solved(m)? } else { self.found(m)? };
        self.mind_mut(m).law = law;
        self.levels[m.level].solved += 1;
        Ok(law)
    }

    /// The best actions of a model by enumeration or by the search here.
    fn found(&mut self, m: Id) -> Result<u8, Error> {
        let (agent, n) = (self.agent(m), self.levels[m.level].n);
        if self.rules.exact_models {
            let q = self.values(m, self.horizon)?;
            self.read(m.level, n);
            self.work[m.level].searched += 1;
            return Ok(greedy_policy(&q[..n].iter().copied().enumerate().collect::<Vec<_>>(), TIE_TOLERANCE).iter().fold(0, |set, x| set | 1 << x.0));
        }
        let q = self.search(m)?;
        self.read(m.level, 2 * n);
        plausible(&q[..n], ends(&q[..n]), self.plans[agent].rounding)
    }

    // ------------------------------------------------------------ models of level 1 by their own module

    /// Asks `level_one.rs` within the limits of this run and books its reading at level 1. What it has made stands in `table_making`.
    fn ask<T>(&mut self, kind: usize, question: impl FnOnce(&mut LevelOne) -> Result<T, Error>) -> Result<T, Error> {
        let left = self.limit.saturating_sub(self.spent + self.looks + self.table_making());
        let one = self.one.as_mut().expect("a module for level 1");
        one.room = level_one::Room { products: one.spent().saturating_add(left), memory_kib: self.memory };
        let before = one.counts;
        let answer = question(one);
        let now = one.counts;
        self.work[1].lookups += now.lookups - before.lookups;
        self.looks += now.lookups - before.lookups;
        self.read(1, (now.reads - before.reads) as usize);
        self.work[1].scaled += now.scaled - before.scaled;
        self.work[1].equal += now.equal - before.equal;
        self.count(1, kind, now.products - before.products)?;
        answer
    }

    /// The model with a belief that the module has numbered.
    fn numbered(&mut self, mind: u32) -> u32 {
        if let Some(&k) = self.numbers.get(&mind) {
            return k;
        }
        let belief = self.one.as_ref().unwrap().belief(mind);
        let atoms: Vec<Atom> = belief.into_iter().map(|(state, mass)| Atom { state, other: 0, mass }).collect();
        let k = self.levels[1].push(&atoms);
        self.levels[1].minds[k as usize].one = mind;
        #[cfg(test)]
        self.copy(k);
        self.numbers.insert(mind, k);
        k
    }

    /// The best actions of a model by the module. Where two actions differ by about the tolerance it is `found` here, from a record of its own.
    fn solved(&mut self, m: Id) -> Result<u8, Error> {
        let atoms = self.mind(m).atoms.clone();
        if self.mind(m).one == NONE {
            let belief: Vec<(u32, f64)> = atoms.iter().map(|x| (x.state, x.mass)).collect();
            self.mind_mut(m).one = self.ask(HISTORY, |one| Ok(one.mind(&belief)))?;
        }
        let mind = self.mind(m).one;
        let x = self.ask(HISTORY, |one| one.solve(mind))?;
        #[cfg(test)]
        let x = tests::doubted(x);
        if x.possible == x.certain && !x.close {
            self.work[1].by_module += 1;
            return Ok(x.possible as u8);
        }
        let k = self.find_or_keep(1, &atoms);
        #[cfg(test)]
        self.copy(k);
        self.found(Id { level: 1, k })
    }

    /// Whether the module gives the beliefs after this one: those of models inside the beliefs one level up. In a replay every belief is the exact
    /// filter's (`Engine::replay`), and a search here goes on from records of its own.
    fn there(&self, m: Id, kind: usize) -> bool {
        kind == MODEL && self.rules.merge && self.mind(m).one != NONE
    }

    /// `open` for a belief of the module. The observations of a model are weighed with the beliefs one level up, so no probabilities are needed.
    fn open_there(&mut self, m: Id, a: usize) -> Result<Run, Error> {
        let mind = self.mind(m).one;
        let (after, from) = (self.ask(MODEL, |one| one.after(mind, a))?, self.levels[1].afters.len());
        for (seen, next) in after {
            let next = self.numbered(next);
            self.formed(Id { level: 1, k: next }, MODEL);
            self.levels[1].afters.push(After { seen, next, p: f64::NAN });
        }
        let list = Run::new(from, self.levels[1].afters.len());
        self.mind_mut(m).opened[a] = list;
        Ok(list)
    }

    /// Whether the beliefs of a level go by their lists of states. Our planner and the exact solver are left as they are.
    fn listed(&self, level: usize) -> bool {
        level == 1 && !self.rules.habits && !self.rules.enumerate
    }

    /// The list of states of a model at the lowest level.
    fn list(&mut self, m: Id) -> u32 {
        let mind = &mut self.levels[m.level].minds[m.k as usize];
        if mind.list == NONE {
            mind.list = self.lists.of(&mind.atoms);
        }
        mind.list
    }

    /// The probability of each action of an agent at level 0.
    fn at_random(&self) -> f64 {
        share(self.levels[0].minds[0].law)
    }

    /// The expected reward of `a` at `m`.
    fn reward(&mut self, m: Id, a: usize) -> Result<f64, Error> {
        let known = self.mind(m).rewards[a];
        if !known.is_nan() {
            return Ok(known);
        }
        if self.listed(m.level) {
            let (list, me) = (self.list(m), self.agent(m));
            if let Some(pay) = self.lists.pay(list, a, &mut self.steps[me]) {
                self.count(m.level, REWARD, pay.products)?;
                let share = self.at_random();
                let x = pay.value(&self.levels[m.level].minds[m.k as usize].atoms, share, &mut self.room);
                #[cfg(test)]
                self.pays(m, a, x, &pay);
                self.mind_mut(m).rewards[a] = x;
                return Ok(x);
            }
        }
        let (x, rows) = self.paid(m, a)?;
        self.count(m.level, REWARD, rows)?;
        self.mind_mut(m).rewards[a] = x;
        Ok(x)
    }

    /// The mass of every physical state with every action of the other agent, made once for a belief: a list of `Level::pairs`. A mass that is added to
    /// another one counts one; what stands alone goes into the products that it belongs to.
    fn pairs(&mut self, m: Id) -> Result<Run, Error> {
        let known = self.mind(m).pairs;
        if known.known() {
            return Ok(known);
        }
        let atoms = self.mind(m).atoms.clone();
        for atom in atoms.iter() {
            self.law(Id { level: m.level - 1, k: atom.other })?;
        }
        let (below, levels) = self.levels.split_at_mut(m.level);
        let (below, level) = (&below[m.level - 1], &mut levels[0]);
        self.sums.clear(atoms.len());
        for atom in atoms.iter() {
            let law = below.minds[atom.other as usize].law;
            bits(law).for_each(|b| self.sums.add((atom.state as u64) << 32 | b as u64, atom.mass * share(law)));
        }
        let from = level.pairs.len();
        let added = self.sums.each(|key, mass| level.pairs.push(((key >> 32) as u32, key as u32, mass)));
        // In one order for all beliefs that hold the same possible, as `Alike` asks for.
        level.pairs[from..].sort_unstable_by_key(|x| (x.0, x.1));
        let list = Run::new(from, level.pairs.len());
        level.minds[m.k as usize].pairs = list;
        self.count(m.level, PAIR, added as u64)?;
        Ok(list)
    }

    /// Whether `pairs` is made for a belief of this level. In a replay every belief is the exact filter's; at level 1 a physical state has one atom.
    fn pooled(&self, level: usize) -> bool {
        level > 1 && self.rules.merge && self.rules.pooled
    }

    /// The same without a list of states, with the number of products: one for every transition with a reward of its own.
    fn paid(&mut self, m: Id, a: usize) -> Result<(f64, u64), Error> {
        let (me, mut pairs) = (self.agent(m), std::mem::take(&mut self.parts));
        self.each_pair(m, &mut pairs)?;
        if self.rules.paying && self.pooled(m.level) {
            self.only_paying(m, a, &mut pairs);
        }
        self.terms.clear();
        for &(state, b, mass) in &pairs {
            self.terms.extend(self.steps[me].pays(state, a, b as usize).iter().map(|x| mass * x.0 * x.1));
        }
        let (x, rows) = (sum(&self.terms), self.terms.len() as u64);
        self.parts = pairs;
        Ok((x, rows))
    }

    /// Leaves those of the pairs of `m` whose reward after `a` is not zero. As long as everything has paid, nothing is looked for.
    fn only_paying(&mut self, m: Id, a: usize, pairs: &mut Vec<(u32, u32, f64)>) {
        let me = self.agent(m);
        let (mind, steps, alike) = (&mut self.levels[m.level].minds[m.k as usize], &mut self.steps[me], &mut self.alike[me]);
        if !steps.unpaid {
            pairs.iter().for_each(|x| {
                steps.pays(x.0, a, x.1 as usize);
            });
        }
        if steps.unpaid {
            let list = alike.list(&mut mind.possible, pairs, &mut self.work[m.level].equal);
            let paying = alike.paying(list, a, pairs, steps);
            paying.iter().enumerate().for_each(|(to, &from)| pairs[to] = pairs[from as usize]);
            pairs.truncate(paying.len());
        }
    }

    /// Every (physical state, action of the other agent, mass) behind `m`: those of `pairs`, or one for every atom and action of its model.
    fn each_pair(&mut self, m: Id, out: &mut Vec<(u32, u32, f64)>) -> Result<(), Error> {
        out.clear();
        if self.pooled(m.level) {
            let pairs = self.pairs(m)?;
            out.extend_from_slice(&self.levels[m.level].pairs[pairs.range()]);
            return Ok(());
        }
        let atoms = self.mind(m).atoms.clone();
        for atom in atoms.iter() {
            let law = self.law(Id { level: m.level - 1, k: atom.other })?;
            let mass = atom.mass * share(law);
            out.extend(bits(law).map(|b| (atom.state, b as u32, mass)));
        }
        Ok(())
    }

    /// What the own observations after `a` at `m` tell: a number of `Alike`, 0 if no two of them tell the same.
    fn told(&mut self, m: Id, a: usize) -> Result<u32, Error> {
        if !self.rules.alike || !self.pooled(m.level) {
            return Ok(0);
        }
        let known = self.mind(m).told[a];
        if known != NONE {
            return Ok(known);
        }
        let (me, pairs) = (self.agent(m), self.pairs(m)?);
        let Level { pairs: all, minds, observations, .. } = &mut self.levels[m.level];
        let (pairs, mind, steps, alike) = (&all[pairs.range()], &mut minds[m.k as usize], &mut self.steps[me], &mut self.alike[me]);
        if !steps.several {
            pairs.iter().for_each(|x| {
                steps.after(x.0, a, x.1 as usize);
            });
        }
        mind.told[a] = 0;
        if steps.several {
            let list = alike.list(&mut mind.possible, pairs, &mut self.work[m.level].equal);
            mind.told[a] = alike.after(list, a, pairs, steps, *observations);
        }
        Ok(mind.told[a])
    }

    /// The observations after `a` at `m` while the episode goes on, with their probabilities (`Bank::continuation_law`); those that tell the same as one.
    fn outlook(&mut self, m: Id, a: usize) -> Result<Run, Error> {
        let known = self.mind(m).outlook[a];
        if known.known() {
            return Ok(known);
        }
        let (level, me, told) = (m.level, self.agent(m), self.told(m, a)?);
        let mut pairs = std::mem::take(&mut self.parts);
        self.each_pair(m, &mut pairs)?;
        let mut x = std::mem::take(&mut self.scratch[level]);
        x.clear(0);
        let mut rows = 0;
        for &(state, b, mass) in &pairs {
            for step in self.steps[me].after(state, a, b as usize).range() {
                let step = self.steps[me].steps[step];
                let own = self.alike[me].law(told, step.own);
                rows += own.len() as u64;
                x.unit(mass * step.p, 1.0, 0, own);
            }
        }
        self.parts = pairs;
        x.split(&self.steps[me].seen, self.levels[level].observations);
        self.count(level, OUTLOOK, rows)?;
        let from = self.levels[level].outlooks.len();
        for k in 0..x.seen.len() {
            let p = x.probability(x.seen[k]);
            if p > 0.0 {
                self.levels[level].outlooks.push((x.seen[k], p));
            }
        }
        self.scratch[level] = x;
        let list = Run::new(from, self.levels[level].outlooks.len());
        self.mind_mut(m).outlook[a] = list;
        Ok(list)
    }

    /// The error of an update that the model does not expect.
    fn impossible(&self, m: Id, a: usize, o: u32) -> Error {
        let me = self.agent(m);
        let (agent, level, o, action) = (["i", "j"][me], m.level, self.physics.all_observations(me)[o as usize], self.physics.action_name(me, a));
        Error::Unsupported(format!("a model of agent {agent} at level {level} gives probability 0 to observation {o} after its own action {action}"))
    }

    /// Every (atom, other agent's action, next state that does not end the episode) under `a` at `m` with the models that follow it, into `x`; with
    /// `only` those that can lead to this observation, and the number of products behind them. Observations that tell the same are one.
    fn pour(&mut self, x: &mut Scratch, m: Id, a: usize, only: Option<u32>) -> Result<u64, Error> {
        let (level, me, told, atoms) = (m.level, self.agent(m), self.told(m, a)?, self.mind(m).atoms.clone());
        let lists = !self.rules.late_beliefs && !self.rules.enumerate;
        x.clear(atoms.len());
        let mut rows = 0;
        for atom in atoms.iter() {
            let other = Id { level: level - 1, k: atom.other };
            let law = self.law(other)?;
            for b in bits(law) {
                let weight = atom.mass * share(law);
                let (mut list, mut theirs) = (Run::NONE, 0);
                for step in self.steps[me].after(atom.state, a, b).range() {
                    let step = self.steps[me].steps[step];
                    let own = self.alike[me].law(told, step.own);
                    let mut likelihood = 0.0;
                    if let Some(o) = only {
                        likelihood = self.steps[me].seen[own.range()].iter().find(|x| x.0 == o).map_or(0.0, |x| x.1);
                        if likelihood == 0.0 {
                            continue;
                        }
                    }
                    let (from, mut most, to) = (x.parts(), 0.0, self.first(level, step.to));
                    if level == 1 {
                        most = 1.0;
                        x.part(to, 0, 1.0);
                    } else if let Some(ways) = self.ways(other, b, step.other) {
                        for &(next, p) in &self.levels[level - 1].ways[ways.range()] {
                            x.part(to, next, p);
                            most = max(most, p);
                        }
                    } else {
                        if lists && !list.known() && step.other.len() > 0 {
                            (list, theirs) = (self.open(other, b, MODEL)?, self.told(other, b)?);
                        }
                        let mut near = 0;
                        for k in step.other.range() {
                            let (seen, p) = self.steps[me].seen[k];
                            let next = if lists {
                                let first = self.alike[1 - me].first(theirs, seen);
                                self.levels[level - 1].find(list, first, &mut near).ok_or_else(|| self.impossible(other, b, seen))?.next
                            } else {
                                self.successor(other, b, seen, MODEL)?.next
                            };
                            x.part(to, next, p);
                            most = max(most, p);
                        }
                        if self.rules.merge && self.rules.together {
                            most = self.together(other, b, step.other, x, from);
                        }
                    }
                    x.unit(weight * step.p, most, from, own);
                    if let Some(o) = only {
                        rows += (x.parts() - from) as u64;
                        x.follows(o, likelihood);
                    }
                }
            }
        }
        Ok(rows)
    }

    /// The next models of `m` after its action `b`, if its observations by the law `seen` were added up before.
    fn ways(&self, m: Id, b: usize, seen: Run) -> Option<Run> {
        self.levels[m.level].by_law.get(&(m.k * MOST as u32 + b as u32, seen.range().start as u32)).copied().filter(|_| self.rules.merge)
    }

    /// Adds up the probabilities of the observations of `m` that lead it to the same model, the parts from `from` on, and keeps them. The largest of them.
    fn together(&mut self, m: Id, b: usize, seen: Run, x: &mut Scratch, from: usize) -> f64 {
        let (most, added) = x.together(from);
        self.read(m.level + 1, added);
        let level = &mut self.levels[m.level];
        let at = level.ways.len();
        level.ways.extend(x.since(from));
        level.by_law.insert((m.k * MOST as u32 + b as u32, seen.range().start as u32), Run::new(at, level.ways.len()));
        most
    }

    /// The model after `a` and `o` while the episode goes on (`belief::advance`), as the belief of a history or inside one (`kind`), and the probability of
    /// `o` or of all observations that tell the same.
    fn successor(&mut self, m: Id, a: usize, o: u32, kind: usize) -> Result<After, Error> {
        let told = self.told(m, a)?;
        let o = self.alike[self.agent(m)].first(told, o);
        let (known, list, level) = (self.mind(m).nexts[a], self.mind(m).opened[a], &self.levels[m.level]);
        if known != NONE && level.nexts[(known + o) as usize] != NONE {
            return Ok(After { seen: o, next: level.nexts[(known + o) as usize], p: level.chances[(known + o) as usize] });
        }
        if list.known()
            && !self.rules.enumerate
            && let Some(next) = level.find(list, o, &mut 0)
        {
            return Ok(next);
        }
        let (next, p) = if self.there(m, kind) {
            let mind = self.mind(m).one;
            let next = self.ask(kind, |one| one.next(mind, a, o))?.ok_or_else(|| self.impossible(m, a, o))?;
            (self.numbered(next), f64::NAN)
        } else {
            let mut x = std::mem::take(&mut self.scratch[m.level]);
            let rows = self.pour(&mut x, m, a, Some(o))?;
            self.count(m.level, kind, rows)?;
            if x.seen.is_empty() {
                return Err(self.impossible(m, a, o));
            }
            let whole = x.belief(o, false)?;
            let next = self.keep(m.level, &x, o, false);
            self.scratch[m.level] = x;
            (next, whole)
        };
        let level = &mut self.levels[m.level];
        let block = &mut level.minds[m.k as usize].nexts[a];
        if *block == NONE {
            *block = level.nexts.len() as u32;
            level.nexts.resize(level.nexts.len() + level.observations, NONE);
            level.chances.resize(level.nexts.len(), f64::NAN);
        }
        (level.nexts[(*block + o) as usize], level.chances[(*block + o) as usize]) = (next, p);
        self.formed(Id { level: m.level, k: next }, kind);
        Ok(After { seen: o, next, p })
    }

    /// The observations after `a` at `m` with `r` steps to go and their probabilities. Where these are read off the beliefs after them, the observations are
    /// those of the first bounds, and no probability is known yet.
    fn shown(&mut self, m: Id, r: usize, a: usize) -> Result<Vec<(u32, f64)>, Error> {
        if !self.rules.read_off {
            let list = self.outlook(m, a)?;
            return Ok(self.levels[m.level].outlooks[list.range()].to_vec());
        }
        let (start, steps) = (self.start(m, r)?, &self.steps[self.agent(m)]);
        let mut list: Vec<(u32, f64)> = start.branches[a].iter().map(|x| (steps.place(x.0).unwrap(), f64::NAN)).collect();
        list.sort_unstable_by_key(|x| x.0);
        Ok(list)
    }

    /// The history after one of these observations, `p` its probability if it is known, and then that probability.
    fn entered(&mut self, m: Id, a: usize, (o, p): (u32, f64)) -> Result<(Id, f64), Error> {
        let after = self.successor(m, a, o, HISTORY)?;
        let p = if self.rules.read_off { after.p } else { p };
        assert!(p > 0.0, "a belief without the probability of its observation");
        Ok((Id { level: m.level, k: after.next }, p))
    }

    /// Every observation after `a` at `m` with its probability and the model after it, all of them in one pass over the atoms (Algorithm 4), as the beliefs
    /// of histories or inside them (`kind`): a list of `Level::afters`. Observations that tell the same are one.
    fn open(&mut self, m: Id, a: usize, kind: usize) -> Result<Run, Error> {
        let known = self.mind(m).opened[a];
        if known.known() {
            return Ok(known);
        }
        let (level, me) = (m.level, self.agent(m));
        if self.there(m, kind) {
            return self.open_there(m, a);
        }
        if self.listed(level) {
            let list = self.list(m);
            if let Some(laid) = self.lists.after(list, a, &mut self.steps[me]) {
                return self.open_listed(m, a, kind, &laid);
            }
        }
        let mut x = std::mem::take(&mut self.scratch[level]);
        self.pour(&mut x, m, a, None)?;
        let rows = x.split(&self.steps[me].seen, self.levels[level].observations);
        self.count(level, kind, rows)?;
        // The exact solver multiplies in another order and does not share these beliefs with the updates of models; both are kept in its count.
        let as_exact = self.rules.enumerate;
        let from = self.levels[level].afters.len();
        for k in 0..x.seen.len() {
            let seen = x.seen[k];
            let whole = x.belief(seen, as_exact)?;
            // The masses of the belief have added up to the probability of its observation. The exact solver adds the weights up once more, which gives the
            // same but for rounding; this is counted as one.
            let apart = level > 1 && !as_exact && !self.rules.read_off;
            self.count(level, OUTLOOK, if apart { x.behind(seen) } else { as_exact as u64 })?;
            let p = if as_exact { x.whole(seen) } else if apart { x.probability(seen) } else { whole };
            let next = self.keep(level, &x, seen, as_exact);
            self.formed(Id { level, k: next }, kind);
            self.levels[level].afters.push(After { seen, next, p });
        }
        self.scratch[level] = x;
        let list = Run::new(from, self.levels[level].afters.len());
        self.mind_mut(m).opened[a] = list;
        Ok(list)
    }

    /// The same at the lowest level by what is laid out for the list of states of `m`.
    fn open_listed(&mut self, m: Id, a: usize, kind: usize, laid: &Move) -> Result<Run, Error> {
        let level = m.level;
        self.count(level, kind, laid.products)?;
        let mut room = std::mem::take(&mut self.room);
        laid.weigh(&self.mind(m).atoms, self.at_random(), &mut room);
        #[cfg(test)]
        let mut one_by_one = self.poured(m, a, laid);
        let from = self.levels[level].afters.len();
        for after in &laid.afters {
            let (next, p) = if let Some(p) = laid.belief(after, self.lists.states(after.list), &mut room) {
                let new = self.levels[level].minds.len();
                let next = self.finished(level, &room.atoms);
                if next as usize == new {
                    self.levels[level].minds[new].list = after.list;
                    self.lists.one_more(after.list);
                }
                #[cfg(test)]
                self.follows(&mut one_by_one, after.seen, (Id { level, k: next }, p, &room.atoms));
                (next, p)
            } else {
                let mut x = std::mem::take(&mut self.scratch[level]);
                self.pour(&mut x, m, a, None)?;
                x.split(&self.steps[self.agent(m)].seen, self.levels[level].observations);
                let p = x.belief(after.seen, false)?;
                let next = self.keep(level, &x, after.seen, false);
                self.scratch[level] = x;
                (next, p)
            };
            self.formed(Id { level, k: next }, kind);
            self.levels[level].afters.push(After { seen: after.seen, next, p });
        }
        self.room = room;
        let list = Run::new(from, self.levels[level].afters.len());
        self.mind_mut(m).opened[a] = list;
        Ok(list)
    }

    fn formed(&mut self, m: Id, kind: usize) {
        if kind == MODEL {
            self.work[m.level].updates += 1;
        } else {
            self.work[m.level].beliefs += 1;
            self.meet(m);
        }
    }

    /// Notes the models that occur in the belief of a history, whether it was formed for this history or for another purpose.
    fn meet(&mut self, m: Id) {
        if m.level < 2 || std::mem::replace(&mut self.mind_mut(m).noted, true) {
            return;
        }
        let (below, levels) = self.levels.split_at_mut(m.level);
        for atom in levels[0].minds[m.k as usize].atoms.iter() {
            let met = &mut below[m.level - 1].minds[atom.other as usize].met;
            self.work[m.level - 1].met += !std::mem::replace(met, true) as u64;
        }
    }

    // ------------------------------------------------------------ enumeration

    /// `Exact::q_values`: every action's value with `r` steps to go, by the whole tree.
    fn values(&mut self, m: Id, r: usize) -> Result<[f64; MOST], Error> {
        let (level, n) = (m.level, self.levels[m.level].n);
        if let Some(q) = self.values[level].get(&(m.k, r as u32)) {
            return Ok(*q);
        }
        self.meet(m);
        self.work[level].histories += 1;
        let mut q = [0.0; MOST];
        for a in 0..n {
            let mut terms = Vec::new();
            if r > 1 {
                let list = self.open(m, a, HISTORY)?;
                terms.reserve(list.len());
                for k in list.range() {
                    let After { next, p, .. } = self.levels[level].afters[k];
                    let q = self.values(Id { level, k: next }, r - 1)?;
                    // The best of n, and its part in the sum over the observations.
                    self.read(level, n + 1);
                    terms.push(p * max_first(&q[..n]));
                }
                // The reward in that sum.
                self.read(level, 1);
            }
            self.work[level].openings += 1;
            q[a] = self.reward(m, a)? + self.gamma * sum(&terms);
        }
        self.values[level].insert((m.k, r as u32), q);
        Ok(q)
    }

    // ------------------------------------------------------------ tables over physical states

    /// For every own action the bounds that the tables give a mass with `r` steps to go: of the best sequence that begins with it, or of repeating it,
    /// and of everything that it can begin. `known`: the other agent is at level 0, so that its law is known.
    fn by_tables(&mut self, level: usize, r: usize, known: bool, mass: &[(u32, f64)]) -> Result<Bounds, Error> {
        let (agent, n, gamma) = (self.levels[level].agent, self.levels[level].n, self.gamma);
        // Whether an action begins several sequences of which none is known to be the best one, as for a mass at one state.
        let several = self.rules.sequences && r > 1 && mass.len() > 1;
        let (mut lines, mut sequences) = (std::mem::take(&mut self.lines), std::mem::take(&mut self.sequences));
        (lines.clear(), sequences.clear());
        let mut back = 0.0;
        for &(s, w) in mass {
            let (side, published) = (&mut self.side[agent], &mut self.published[agent]);
            let (low, high) = if self.rules.habits {
                let f = &mut self.base.frontier[agent];
                (f.alpha_lo(&*self.physics, gamma, r, s, known), f.qbar(&*self.physics, gamma, r, s, known))
            } else if !self.rules.sequences {
                (side.repeated(r, s, known), side.best(r, s, known))
            } else {
                let (low, high) = if known || self.rules.tables == Tables::Joint {
                    (published.lines(side, r, s, known), side.best(r, s, known))
                } else {
                    let x = published.printed(side, &self.physics, r, s);
                    (x.low.clone(), x.high.clone())
                };
                let line = if several { &low.all } else { &low.best }.clone();
                sequences.push((w, low));
                (line, high)
            };
            lines.push((w, low, high));
        }
        if !known && self.rules.tables != Tables::Joint {
            back = self.published[agent].ended(r, gamma) * fsum(mass.iter().map(|x| x.1));
        }
        let mut terms = std::mem::take(&mut self.terms);
        let mut total = |entry: &dyn Fn(&Lines) -> f64| {
            terms.clear();
            terms.extend(lines.iter().map(|x| x.0 * entry(x)));
            sum(&terms)
        };
        // At the last step against level 0's law both tables hold the expected reward.
        let same = r == 1 && known && !self.rules.habits;
        let (mut bounds, mut sums, mut compared) = ([(0.0, 0.0); MOST], 0, 0);
        for (a, bound) in bounds[..n].iter_mut().enumerate() {
            // The best sequence is found by plain sums; its value is summed exactly.
            let k = if several {
                let (best, made) = best_sequence(&sequences, n, a, &mut self.beginnings);
                #[cfg(test)]
                tests::is_the_best(&sequences, n, a, (best, made));
                sums += made;
                compared += if made > 1 { made } else { 0 };
                best
            } else {
                a
            };
            let low = total(&|x| x.1[k]) - back;
            *bound = (low, if same { low } else { total(&|x| x.2[a]) - back });
        }
        if self.rules.free {
            (sums, compared) = (0, 0);
        }
        // One for every value that is multiplied by the weight of its state and added to a sum.
        let looks = (mass.len() * (if sums > 0 { sums } else { n } + if same { 0 } else { n })) as u64;
        (lines.clear(), sequences.clear());
        (self.lines, self.sequences, self.terms) = (lines, sequences, terms);
        self.work[level].lookups += looks;
        self.looks += looks;
        self.read(level, compared);
        self.check()?;
        Ok(bounds)
    }

    /// Every (own observation, next state, probability) after `a` from a physical state under the other agent's action `b` or level 0's law.
    fn first_steps(&mut self, agent: usize, state: u32, a: usize, b: usize, mut each: impl FnMut(u32, u32, f64)) {
        if self.rules.habits {
            let physics = self.physics.clone();
            let kernel = self.base.frontier[agent].kernel_with_successors(&*physics, state, a, b);
            kernel.successors().groups().for_each(|(o, rows)| rows.iter().for_each(|&(s, p)| each(o, s, p)));
        } else if b == LEVEL0 {
            let average = self.side[agent].average(state, a);
            if self.averaged[agent].insert((state, a)) {
                self.averaging += average.own;
            }
            average.rows.iter().for_each(|&(o, s, p)| each(o, s, p));
        } else {
            let event = self.side[agent].event(state, a, b);
            event.next.iter().for_each(|x| x.own.iter().filter(|x| x.1 > 0.0).for_each(|&(o, l)| each(o, x.to, x.p * l)));
        }
    }

    /// The first bounds of a history by the tables from the first step on: j's models are not asked for anything.
    fn outside(&mut self, m: Id, r: usize) -> Result<Bounds, Error> {
        let (level, me, n) = (m.level, self.agent(m), self.levels[m.level].n);
        if self.listed(level) && !self.rules.sequences {
            let list = self.list(m);
            if let Some(lines) = self.lists.lines(list, r, &mut self.side[me], n) {
                return self.by_lines(m, r, &lines);
            }
        } else if self.listed(level) && r > 1 && self.mind(m).atoms.len() > 1 {
            let list = self.list(m);
            let left = if self.rules.free { None } else { self.lists.sequences(list, r, &mut self.side[me], &mut self.published[me], n) };
            if let Some(left) = left {
                return self.by_sequences(m, r, &left);
            }
        }
        let (atoms, known) = (self.mind(m).atoms.clone(), level == 1);
        let mut mass: Mass = Vec::with_capacity(atoms.len());
        if known {
            mass.extend(atoms.iter().map(|x| (x.state, x.mass)));
        } else {
            self.sums.clear(atoms.len());
            atoms.iter().for_each(|x| self.sums.add(x.state as u64, x.mass));
            let added = self.sums.each(|state, w| mass.push((state as u32, w)));
            self.count(level, STATE, added as u64)?;
        }
        self.by_tables(level, r, known, &mass)
    }

    /// `by_tables` at the lowest level, by the lines that are laid out for the list of states of `m`.
    fn by_lines(&mut self, m: Id, r: usize, lines: &[f64]) -> Result<Bounds, Error> {
        let (level, n, atoms) = (m.level, self.levels[m.level].n, &self.levels[m.level].minds[m.k as usize].atoms);
        let ((low, high), same) = (lines.split_at(n * atoms.len()), r == 1);
        let mut bounds = [(0.0, 0.0); MOST];
        for (a, bound) in bounds[..n].iter_mut().enumerate() {
            let line = a * atoms.len()..(a + 1) * atoms.len();
            *bound = self.room.bounds(atoms, &low[line.clone()], (!same).then(|| &high[line]));
        }
        let looks = (low.len() + if same { 0 } else { high.len() }) as u64;
        #[cfg(test)]
        self.looked_up(m, r, &bounds, looks);
        self.work[level].lookups += looks;
        self.looks += looks;
        self.check()?;
        Ok(bounds)
    }

    /// The same by the fixed sequences that are left for the list of states of `m`.
    fn by_sequences(&mut self, m: Id, _r: usize, left: &Sequences) -> Result<Bounds, Error> {
        let (level, n, atoms) = (m.level, self.levels[m.level].n, &self.levels[m.level].minds[m.k as usize].atoms);
        let mut bounds = [(0.0, 0.0); MOST];
        left.bounds(atoms, &mut self.room, &mut bounds[..n]);
        let looks = (atoms.len() * (left.all + n)) as u64;
        #[cfg(test)]
        self.left_to(m, _r, &bounds);
        self.work[level].lookups += looks;
        self.looks += looks;
        self.read(level, left.compared);
        self.check()?;
        Ok(bounds)
    }

    /// The first bounds of a history (Algorithm 2), once for each belief and number of steps.
    fn start(&mut self, m: Id, r: usize) -> Result<Rc<Start>, Error> {
        if let Some(x) = self.starts[m.level].get(&(m.k, r as u32)) {
            return Ok(x.clone());
        }
        let start = Rc::new(if self.rules.modeled_step { self.stepped(m, r)? } else { Start { q: self.outside(m, r)?, branches: vec![], repeated: [0.0; MOST] } });
        self.starts[m.level].insert((m.k, r as u32), start.clone());
        Ok(start)
    }

    /// First bounds whose first step goes by the modeled actions of the other agent.
    fn stepped(&mut self, m: Id, r: usize) -> Result<Start, Error> {
        let (agent, level, n, atoms) = (self.agent(m), m.level, self.levels[m.level].n, self.mind(m).atoms.clone());
        let (known, mut repeated) = (level == 1, [0.0; MOST]);
        Ok(if r == 1 {
            let mut q = [(0.0, 0.0); MOST];
            for (a, q) in q[..n].iter_mut().enumerate() {
                let x = self.reward(m, a)?;
                (*q, repeated[a]) = ((x, x), x);
            }
            Start { q, branches: vec![], repeated }
        } else {
            // `Bank::node_bounds`: j's modeled actions now, the tables afterwards, the best line of the tables for each observation.
            let pairs = if self.pooled(level) { self.pairs(m)? } else { Run::NONE };
            let names = self.physics.all_observations(agent);
            let mut sums = std::mem::take(&mut self.sums);
            let mut parts: Vec<((u32, usize), f64)> = Vec::new();
            if known {
                parts.extend(atoms.iter().map(|x| ((x.state, LEVEL0), x.mass)));
            } else if pairs.known() {
                parts.extend(self.levels[level].pairs[pairs.range()].iter().map(|x| ((x.0, x.1 as usize), x.2)));
            } else {
                for atom in atoms.iter() {
                    self.law(Id { level: level - 1, k: atom.other })?;
                }
                sums.clear(atoms.len());
                for atom in atoms.iter() {
                    let law = self.levels[level - 1].minds[atom.other as usize].law;
                    bits(law).for_each(|b| sums.add((atom.state as u64) << 32 | b as u64, atom.mass * share(law)));
                }
                let added = sums.each(|key, w| parts.push((((key >> 32) as u32, key as u32 as usize), w)));
                self.count(level, PAIR, added as u64)?;
                parts.retain(|x| x.1 != 0.0);
            }
            let (mut q, mut branches) = ([(0.0, 0.0); MOST], Vec::with_capacity(n));
            for (a, q) in q[..n].iter_mut().enumerate() {
                let told = self.told(m, a)?;
                let mut looks = 0;
                sums.clear(parts.len());
                for &((state, b), weight) in &parts {
                    let mut each = |o: u32, s: u32, p: f64| {
                        looks += 1;
                        sums.add((o as u64) << 32 | s as u64, weight * p);
                    };
                    if !pairs.known() {
                        self.first_steps(agent, state, a, b, each);
                        continue;
                    }
                    for step in self.steps[agent].after(state, a, b).range() {
                        let step = self.steps[agent].steps[step];
                        let (to, own) = (self.first(level, step.to), self.alike[agent].law(told, step.own));
                        self.steps[agent].seen[own.range()].iter().for_each(|&(o, l)| each(names[o as usize], to, step.p * l));
                    }
                }
                self.work[level].lookups += looks;
                self.looks += looks;
                // The observations in the order in which they are first met, each with its mass over the next states.
                let mut after: Vec<(u32, Mass)> = Vec::new();
                sums.each(|key, w| {
                    let (o, s) = ((key >> 32) as u32, key as u32);
                    let k = after.iter().position(|x| x.0 == o).unwrap_or_else(|| {
                        after.push((o, Vec::new()));
                        after.len() - 1
                    });
                    after[k].1.push((s, w));
                });
                let (mut each, mut again) = (Vec::with_capacity(after.len()), 0.0);
                for (o, mass) in after {
                    if mass.iter().all(|x| x.1 <= 0.0) {
                        continue;
                    }
                    let bounds = self.by_tables(level, r - 1, known, &mass)?;
                    // The best of n, below and above, and their part in the sum over the observations.
                    self.read(level, 2 * n + 2);
                    let (lo, hi) = ends(&bounds[..n]);
                    again += bounds[a].0;
                    each.push((o, lo, hi));
                }
                let reward = self.reward(m, a)?;
                self.read(level, 1);
                *q = (reward + self.gamma * fsum(each.iter().map(|b| b.1)), reward + self.gamma * fsum(each.iter().map(|b| b.2)));
                repeated[a] = reward + self.gamma * again;
                branches.push(each);
            }
            self.sums = sums;
            Start { q, branches, repeated }
        })
    }

    // ------------------------------------------------------------ models that are solved elsewhere

    /// `Rules::again`: the first bounds of a history from what is known about its models by now, and what it waits for. If none of them is solved it has the
    /// value that the history above it gives and no bounds on its actions but those of the physics.
    fn first_asked(&mut self, m: Id, r: usize) -> Result<(Bounds, Option<Waits>), Error> {
        let (below, mut open) = (&self.levels[m.level - 1], self.models(m));
        let (solved, all) = (below.solved, open.len());
        open.retain(|&k| below.minds[k as usize].law == 0);
        self.read(m.level, 1 + if solved > 0 { all } else { 0 });
        let q = if open.is_empty() {
            self.start(m, r)?.q
        } else if open.len() < all {
            self.partly(m, r)?
        } else {
            [self.anything[self.agent(m)][r]; MOST]
        };
        Ok((q, if open.is_empty() { None } else { Some(Waits { open, solved }) }))
    }

    /// The different models in a belief.
    fn models(&self, m: Id) -> Vec<u32> {
        let mut models: Vec<u32> = self.mind(m).atoms.iter().map(|x| x.other).collect();
        models.sort_unstable();
        models.dedup();
        models
    }

    /// Bounds of all actions at a belief of which some models are solved. For these the first step goes by their actions, for the others the tables stand in
    /// from the first step on. An action is worth at most what it is worth to an agent that learns which of the two parts holds, and at least what it
    /// brings to repeat it: of the tables below only that is one plan for both parts.
    fn partly(&mut self, m: Id, r: usize) -> Result<Bounds, Error> {
        let (level, n, atoms) = (m.level, self.levels[m.level].n, self.mind(m).atoms.clone());
        let (solved, open): (Vec<Atom>, Vec<Atom>) = atoms.iter().partition(|x| self.levels[level - 1].minds[x.other as usize].law != 0);
        let mut mass: Mass = Vec::with_capacity(open.len());
        self.sums.clear(open.len());
        open.iter().for_each(|x| self.sums.add(x.state as u64, x.mass));
        let added = self.sums.each(|state, w| mass.push((state as u32, w)));
        self.count(level, STATE, added as u64)?;
        let mut q = self.by_tables(level, r, false, &mass)?;
        let part = Id { level, k: self.levels[level].push(&solved) };
        let start = self.stepped(part, r)?;
        for (a, q) in q[..n].iter_mut().enumerate() {
            // Repeating the action is added up over the observations and with the reward, and either end over the two parts.
            self.read(level, start.branches.get(a).map_or(0, |x| x.len() + 1) + 4);
            *q = (start.repeated[a] + q.0, start.q[a].1 + q.1);
        }
        self.levels[level].drop_last(part.k);
        Ok(q)
    }

    /// Whether models have to be solved before the search can go on at a history.
    fn waiting(&self, t: &Tree, k: usize) -> bool {
        self.rules.again && t.waits.get(&(k as u32)).is_some_and(|x| !x.open.is_empty())
    }

    /// Asks which models of a history that waits have been solved since it was asked last, and makes its bounds again if there are any. Whether its value has
    /// moved, at a root any bound.
    fn ask_history(&mut self, t: &mut Tree, k: usize) -> Result<bool, Error> {
        let (m, r) = (t.nodes[k].model, t.nodes[k].r);
        let (below, x) = (&self.levels[m.level - 1], t.waits.get_mut(&(k as u32)).unwrap());
        self.read(m.level, 1);
        if std::mem::replace(&mut x.solved, below.solved) == below.solved {
            return Ok(false);
        }
        let asked = x.open.len();
        self.read(m.level, asked);
        x.open.retain(|&k| below.minds[k as usize].law == 0);
        let left = x.open.len();
        if left == asked {
            return Ok(false);
        }
        let q = if left == 0 { self.start(m, r)?.q } else { self.partly(m, r)? };
        self.made_again(t, k, q)
    }

    /// New bounds of all actions at a history, within those that it has, and what is read off them. Whether its value has moved, at a root any bound.
    fn made_again(&mut self, t: &mut Tree, k: usize, q: Bounds) -> Result<bool, Error> {
        let agent = self.agent(t.nodes[k].model);
        let (h, plan) = (&mut t.nodes[k], &self.plans[agent]);
        let (before, mut moved) = (h.values(), false);
        for a in 0..plan.n {
            let new = tighten(h.q[a], q[a], plan.gap)?;
            if new != h.q[a] {
                h.set(a, new, false);
                moved = true;
            }
        }
        t.moved |= moved;
        self.read_off(t, k)?;
        Ok(t.nodes[k].values() != before || moved && k == t.root)
    }

    /// Asks the histories of the plan that wait for models. The plan: the best action at the root, that at every history behind it, and so on, as far as
    /// actions were opened in earlier rounds. A child without a belief gets one, the widest first. Ends with the first history that moves, and says
    /// whether there was one.
    fn ask_plan(&mut self, t: &mut Tree, k: usize, asked: &mut FxHashSet<u32>) -> Result<bool, Error> {
        if !asked.insert(k as u32) {
            return Ok(false);
        }
        let (values, q, root) = (t.nodes[k].values(), t.nodes[k].q, k == t.root);
        let moved = |h: &History| h.values() != values || root && h.q != q;
        self.renew(t, k)?;
        if moved(&t.nodes[k]) {
            return Ok(true);
        }
        if t.nodes[k].solved {
            return Ok(false);
        }
        if self.waiting(t, k) {
            return self.ask_history(t, k);
        }
        let (a, level) = (t.nodes[k].choice as usize, t.nodes[k].model.level);
        if t.nodes[k].opened & 1 << a == 0 || t.nodes[k].r == 1 {
            return Ok(false);
        }
        let mut open: Vec<(f64, usize)> = t.nodes[k].branches[a].range().map(|x| (t.gap(x), x)).filter(|x| x.0 > 0.0).collect();
        self.read(level, 2 * t.nodes[k].branches[a].len());
        if self.rules.one_branch {
            open.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
        }
        for (_, x) in open {
            let child = t.branches[x].child;
            if if child == NONE { self.enter_branch(t, k, a, x)? } else { self.ask_plan(t, child as usize, asked)? } {
                self.back_up(t, k, a)?;
                return Ok(true);
            }
        }
        // Children that are new are read once.
        self.back_up(t, k, a)?;
        Ok(moved(&t.nodes[k]))
    }

    /// The search has come to a history that waits for models: they are solved, unless this history or another one of the plan has something new to say.
    /// Whether the round ends here.
    fn stand(&mut self, t: &mut Tree, k: usize) -> Result<bool, Error> {
        let moved = self.ask_history(t, k)?;
        if moved || !self.waiting(t, k) {
            return Ok(moved);
        }
        if self.ask_plan(t, t.root, &mut FxHashSet::from_iter([k as u32]))? {
            #[cfg(test)]
            {
                t.told = true;
            }
            (t.over, t.moved) = (true, true);
            return Ok(true);
        }
        #[cfg(test)]
        self.nothing_is_new(t);
        let (m, r) = (t.nodes[k].model, t.nodes[k].r);
        for other in std::mem::take(&mut t.waits.get_mut(&(k as u32)).unwrap().open) {
            self.law(Id { level: m.level - 1, k: other })?;
        }
        t.moved = true;
        let q = self.start(m, r)?.q;
        self.made_again(t, k, q)
    }

    // ------------------------------------------------------------ the search

    /// A new history with belief `m` and `r` steps to go; `within` holds what its parent's bounds already say about its value.
    fn begin(&mut self, t: &mut Tree, m: Id, r: usize, within: (f64, f64)) -> Result<u32, Error> {
        let plan = self.plans[self.agent(m)];
        let n = plan.n;
        t.moved = true;
        if self.rules.merge {
            let new = t.nodes.len() as u32;
            let k = *t.places.entry((m.k, r as u32)).or_insert(new);
            if k != new {
                let h = &mut t.nodes[k as usize];
                let before = h.values();
                (h.lo, h.hi) = tighten(within, (h.lo, h.hi), plan.gap)?;
                h.solved |= self.rules.drop && h.hi - h.lo <= plan.epsilon;
                if h.values() != before {
                    self.tell(t, k as usize);
                }
                return Ok(k);
            }
        }
        self.meet(m);
        let mut waits = None;
        let q = if self.rules.merge && !self.rules.modeled_step {
            // Asked for once, since equal histories are one.
            let q = self.outside(m, r)?;
            #[cfg(test)]
            self.starts[m.level].insert((m.k, r as u32), Rc::new(Start { q, branches: vec![], repeated: [0.0; MOST] }));
            q
        } else if self.rules.again && m.level > 1 {
            let (q, open) = self.first_asked(m, r)?;
            waits = open;
            q
        } else {
            self.start(m, r)?.q
        };
        self.work[m.level].histories += 1;
        let mut h = History::new(m, r, within, q);
        if self.rules.modeled_step && r == 1 && waits.is_none() {
            // The last step's rewards are exact, and the best of them is read.
            self.read(m.level, n);
            let best = largest(h.q[..n].iter().map(|x| x.0));
            (h.lo, h.hi) = tighten(within, (best, best), plan.gap)?;
            h.solved = true;
            h.complete = every(n);
        } else {
            if self.rules.all_outlooks {
                for a in 0..n {
                    self.outlook(m, a)?;
                }
            }
            let values = self.drop(&plan, &mut h)?;
            let kept = every(n) & !h.dropped;
            if self.rules.two_steps && r == 2 && bits(kept).any(|a| h.q[a].0 != h.q[a].1) {
                for a in bits(kept) {
                    let x = self.two_steps(m, a)?;
                    h.q[a] = (x, x);
                    h.opened |= 1 << a;
                    self.work[m.level].openings += 1;
                }
                let best = largest(bits(kept).map(|a| h.q[a].0));
                (h.lo, h.hi) = tighten(within, (best, best), plan.gap)?;
                h.solved = true;
            } else {
                self.close(&plan, &mut h, values)?;
            }
            if self.rules.merge {
                self.read(m.level, 2 * n);
            }
        }
        self.look_ahead(&plan, &mut h, t.whole_set)?;
        t.nodes.push(h);
        let k = t.nodes.len() as u32 - 1;
        if let Some(x) = waits {
            t.waits.insert(k, x);
        }
        Ok(k)
    }

    /// The exact value of `a` with two steps to go: every belief after it is formed and its best reward taken.
    fn two_steps(&mut self, m: Id, a: usize) -> Result<f64, Error> {
        let (mut terms, n) = (Vec::new(), self.levels[m.level].n);
        for x in self.shown(m, 2, a)? {
            let (next, p) = self.entered(m, a, x)?;
            self.meet(next);
            let mut rewards = [0.0; MOST];
            for (b, x) in rewards[..n].iter_mut().enumerate() {
                *x = self.reward(next, b)?;
            }
            self.read(m.level, n + 1);
            terms.push(p * max_first(&rewards[..n]));
        }
        self.read(m.level, 1);
        Ok(self.reward(m, a)? + self.gamma * sum(&terms))
    }

    /// Drops the actions that can no longer be best (Algorithm 2, lines 7 to 9; Algorithm 3, lines 13 to 15), by the test of our planner. Gives the largest
    /// lower and the largest upper bound, which are also the history's own.
    fn drop(&self, plan: &Plan, h: &mut History) -> Result<(f64, f64), Error> {
        let q = &h.q[..plan.n];
        let values = ends(q);
        if self.rules.drop {
            self.reread(h.model.level, 2 * plan.n);
            h.dropped |= every(plan.n) & !plausible(q, values, plan.rounding)?;
        }
        Ok(values)
    }

    /// The history's two values, `values` being those of its actions; it is solved once they are equal, up to the planner's epsilon.
    fn close(&self, plan: &Plan, h: &mut History, values: (f64, f64)) -> Result<(), Error> {
        self.reread(h.model.level, 2 * plan.n);
        (h.lo, h.hi) = tighten((h.lo, h.hi), values, plan.gap)?;
        h.solved = if self.rules.drop { h.solved || h.hi - h.lo <= plan.epsilon } else { h.complete == every(plan.n) };
        Ok(())
    }

    /// With `Rules::merge`, at the same reading of the bounds: where the next round goes on, and at a root whether there has to be one.
    fn look_ahead(&self, plan: &Plan, h: &mut History, whole_set: bool) -> Result<(), Error> {
        if self.rules.merge {
            let root = h.r == self.horizon;
            h.end = root && self.asked(plan, h, whole_set)?;
            if !if root { h.end } else { h.solved } {
                h.choice = self.choose(h, root)? as u8;
            }
        }
        Ok(())
    }

    /// Reads off the bounds of its actions, after one of them has moved, all that is asked of a history: what may be dropped, its values, where to go on.
    /// Those above it are told if its values have moved.
    fn read_off(&self, t: &mut Tree, k: usize) -> Result<(), Error> {
        let h = &mut t.nodes[k];
        if self.rules.merge && !std::mem::replace(&mut h.moved, false) {
            #[cfg(test)]
            self.settled(h, t.whole_set);
            return Ok(());
        }
        let (plan, before) = (&self.plans[self.agent(h.model)], h.values());
        let values = self.drop(plan, h)?;
        self.close(plan, h, values)?;
        self.look_ahead(plan, h, t.whole_set)?;
        if self.rules.merge {
            self.read(h.model.level, 2 * plan.n);
            if h.values() != before {
                self.tell(t, k);
            }
        }
        Ok(())
    }

    /// Tells the histories above one that has moved which of their sums no longer hold.
    fn tell(&self, t: &mut Tree, k: usize) {
        t.moves += 1;
        let (mut told, mut way) = (0, t.nodes[k].above);
        while way != NONE {
            let (above, a, next) = t.ways[way as usize];
            t.nodes[above as usize].stale |= 1 << a;
            (told, way) = (told + 1, next);
        }
        self.read(t.nodes[k].model.level, told);
    }

    /// Notes that `child` stands behind the action `a` of `k`.
    fn attach(&self, t: &mut Tree, k: usize, a: usize, child: u32) {
        if self.rules.merge {
            let way = t.nodes[child as usize].above;
            if way == NONE || (t.ways[way as usize].0, t.ways[way as usize].1) != (k as u32, a as u8) {
                t.nodes[child as usize].above = t.ways.len() as u32;
                t.ways.push((k as u32, a as u8, way));
            }
        }
        t.nodes[k].stale |= 1 << a;
    }

    /// The action of a round: the largest upper value; of equal ones the widest. A root takes only actions that may be best and are open.
    fn choose(&self, h: &History, root: bool) -> Result<usize, Error> {
        let plan = &self.plans[self.agent(h.model)];
        self.reread(h.model.level, 2 * plan.n * if root && self.rules.drop { 2 } else { 1 });
        let width = |a: usize| h.q[a].1 - h.q[a].0;
        let mut kept = every(plan.n) & !if self.rules.drop { h.dropped } else { h.complete };
        if root && self.rules.drop {
            let q = &h.q[..plan.n];
            let open = bits(plausible(q, ends(q), plan.rounding)?).filter(|&a| width(a) > plan.epsilon).fold(0, |set, a| set | 1 << a);
            if open != 0 {
                kept = open;
            }
        }
        let best = largest(bits(kept).map(|a| h.q[a].1));
        let mut widest: Option<usize> = None;
        for a in bits(kept).filter(|&a| h.q[a].1 == best) {
            if widest.is_none_or(|w| width(a) > width(w)) {
                widest = Some(a);
            }
        }
        Ok(widest.unwrap())
    }

    /// One round below a history that is not solved (Algorithm 3).
    fn visit(&mut self, t: &mut Tree, k: usize) -> Result<(), Error> {
        #[cfg(test)]
        assert!(!t.told, "the round goes on after another history has moved");
        if std::mem::replace(&mut t.nodes[k].round, t.stamp) == t.stamp {
            // This round has been here on another way.
            return Ok(());
        }
        if self.rules.merge && k != t.root {
            self.renew(t, k)?;
            if t.nodes[k].solved {
                return Ok(());
            }
        }
        if self.waiting(t, k) && self.stand(t, k)? {
            return Ok(());
        }
        let a = if self.rules.merge { t.nodes[k].choice as usize } else { self.choose(&t.nodes[k], k == t.root)? };
        let (m, r) = (t.nodes[k].model, t.nodes[k].r);
        let (level, me) = (m.level, self.agent(m));
        let new = t.nodes[k].opened & 1 << a == 0;
        if new {
            t.moved = true;
            t.nodes[k].stale |= 1 << a;
            self.work[level].openings += 1;
            if self.rules.late_beliefs {
                let start = self.start(m, r)?;
                let (names, from) = (self.physics.all_observations(me), t.branches.len());
                for (seen, p) in self.shown(m, r, a)? {
                    let (lo, hi) = start.branch(a, names[seen as usize]);
                    t.branches.push(Branch { seen, child: NONE, p, lo, hi });
                }
                t.nodes[k].branches[a] = Run::new(from, t.branches.len());
            }
        }
        if r == 1 {
            let x = self.reward(m, a)?;
            let q = tighten(t.nodes[k].q[a], (x, x), self.plans[me].gap)?;
            t.nodes[k].set(a, q, true);
        } else if !self.rules.late_beliefs && new {
            // Algorithm 4: a child with its nested belief for every observation.
            let start = if self.rules.modeled_step { Some((self.start(m, r)?, self.physics.all_observations(me))) } else { None };
            let (list, from) = (self.open(m, a, HISTORY)?, t.branches.len());
            for x in list.range() {
                let After { seen, next, p } = self.levels[level].afters[x];
                let (lo, hi) = start.as_ref().map_or((f64::NEG_INFINITY, f64::INFINITY), |(start, names)| start.branch(a, names[seen as usize]));
                self.read(level, if start.is_some() { 2 } else { 0 });
                let child = self.begin(t, Id { level, k: next }, r - 1, (lo / p, hi / p))?;
                self.attach(t, k, a, child);
                t.branches.push(Branch { seen, child, p, lo, hi });
            }
            t.nodes[k].branches[a] = Run::new(from, t.branches.len());
        } else if !self.rules.one_branch {
            // Of every child: is it solved?
            let branches = t.nodes[k].branches[a];
            self.read(level, branches.len());
            for x in branches.range() {
                let child = t.branches[x].child as usize;
                if !t.nodes[child].solved && !t.over {
                    self.visit(t, child)?;
                }
            }
        } else {
            if new || !self.rules.merge {
                let branches = t.nodes[k].branches[a];
                self.read(level, 2 * branches.len());
                let mut widest = (NONE, 0.0);
                branches.range().for_each(|x| t.wider(&mut widest, x));
                t.nodes[k].widest[a] = widest.0;
            }
            if t.nodes[k].widest[a] != NONE {
                let x = t.nodes[k].widest[a] as usize;
                if t.branches[x].child != NONE {
                    self.visit(t, t.branches[x].child as usize)?;
                } else if !self.enter_branch(t, k, a, x)? && self.waiting(t, t.branches[x].child as usize) {
                    self.visit(t, t.branches[x].child as usize)?;
                }
            }
        }
        t.nodes[k].opened |= 1 << a;
        self.back_up(t, k, a)
    }

    /// The child behind the branch `x` gets its belief and its first bounds. Whether they say more than those of this history, or it was there and moves by them.
    fn enter_branch(&mut self, t: &mut Tree, k: usize, a: usize, x: usize) -> Result<bool, Error> {
        let (m, r, Branch { seen, p, lo, hi, .. }) = (t.nodes[k].model, t.nodes[k].r, t.branches[x]);
        let (next, p) = self.entered(m, a, (seen, p))?;
        // What the first bounds of this history say about the new one, divided by its probability.
        self.read(m.level, 2);
        let (within, moves) = ((lo / p, hi / p), t.moves);
        let child = self.begin(t, next, r - 1, within)?;
        self.attach(t, k, a, child);
        (t.branches[x].child, t.branches[x].p) = (child, p);
        Ok(t.nodes[child as usize].values() != (within.0, within.1, false) || t.moves != moves)
    }

    /// The two values of `a` from its children (Algorithm 5), then the history's.
    fn back_up(&mut self, t: &mut Tree, k: usize, a: usize) -> Result<(), Error> {
        self.gather(t, k, a)?;
        self.read_off(t, k)
    }

    fn gather(&mut self, t: &mut Tree, k: usize, a: usize) -> Result<(), Error> {
        let h = &t.nodes[k];
        if h.r == 1 {
            return Ok(());
        }
        if self.rules.merge && h.stale & 1 << a == 0 {
            #[cfg(test)]
            self.stands(t, k, a);
            return Ok(());
        }
        t.nodes[k].stale &= !(1 << a);
        let (q, complete, widest) = self.summed(t, k, a)?;
        let h = &mut t.nodes[k];
        h.widest[a] = widest;
        if (q, complete) != (h.q[a], h.complete & 1 << a != 0) {
            t.moved = true;
            h.set(a, q, complete);
        }
        Ok(())
    }

    /// From one reading of the reward and the children: the bounds of `a`, within those that it has, whether all children are solved, and the branch with
    /// the largest gap.
    fn summed(&mut self, t: &Tree, k: usize, a: usize) -> Result<((f64, f64), bool, u32), Error> {
        let (m, branches) = (t.nodes[k].model, t.nodes[k].branches[a]);
        let reward = self.reward(m, a)?;
        self.read(m.level, 1 + 2 * branches.len());
        let (mut complete, mut widest) = (true, (NONE, 0.0));
        self.terms.clear();
        self.plain.clear();
        for x in branches.range() {
            let (lo, hi, solved) = t.ends(x);
            complete &= solved;
            self.terms.push(lo);
            self.plain.push(hi);
            if self.rules.one_branch && self.rules.merge {
                t.wider(&mut widest, x);
            }
        }
        let values = (reward + self.gamma * sum(&self.terms), reward + self.gamma * sum(&self.plain));
        Ok((tighten(t.nodes[k].q[a], values, self.plans[self.agent(m)].gap)?, complete, widest.0))
    }

    /// Brings a history up to date with its children, which other ways may have led to. This takes no products.
    fn renew(&mut self, t: &mut Tree, k: usize) -> Result<(), Error> {
        for a in bits(t.nodes[k].stale & t.nodes[k].opened & !t.nodes[k].dropped) {
            self.gather(t, k, a)?;
        }
        self.read_off(t, k)
    }

    /// The search of `m` with its first bounds.
    fn plant(&mut self, m: Id, whole_set: bool) -> Result<Tree, Error> {
        let mut t = if self.rules.merge { std::mem::take(&mut self.graphs[m.level]) } else { Tree::default() };
        (t.whole_set, t.rounds) = (whole_set, 0);
        t.root = self.begin(&mut t, m, self.horizon, (f64::NEG_INFINITY, f64::INFINITY))? as usize;
        Ok(t)
    }

    fn ended(&self, t: &Tree) -> Result<bool, Error> {
        let root = &t.nodes[t.root];
        if self.rules.merge {
            Ok(root.end)
        } else if self.rules.habits && t.rounds == 0 && !root.solved {
            Ok(false)
        } else {
            self.asked(&self.plans[self.agent(root.model)], root, t.whole_set)
        }
    }

    /// Whether a search may end at these bounds of its root. As published: the root's two values are equal; for the whole set also every action that may
    /// be best is closed (the rule of our planner, `Bank::resolved`). `early`: what is asked is known, whatever the width of the best action's own value.
    fn asked(&self, plan: &Plan, root: &History, whole_set: bool) -> Result<bool, Error> {
        if !self.rules.drop || !(whole_set || self.rules.early) {
            return Ok(root.solved);
        }
        let read = |times: usize| self.reread(root.model.level, times * 2 * plan.n);
        read(1);
        let mut q = root.q;
        if root.solved && (!whole_set || bits(every(plan.n) & !root.dropped).all(|a| q[a].1 - q[a].0 <= plan.epsilon)) {
            return Ok(true);
        }
        let plausible = plausible(&q[..plan.n], ends(&q[..plan.n]), plan.rounding)?;
        if certain(&q[..plan.n], plausible, plan.rounding) == plausible {
            return Ok(true);
        }
        if !self.rules.early {
            return Ok(false);
        }
        if whole_set {
            // One action is left: it is the set. Actions that may tie have to be closed.
            return Ok(plausible.count_ones() == 1);
        }
        // The leader against all others, its own upper value left out.
        read(1);
        let leader = leader(&q[..plan.n]);
        q[leader].1 = q[leader].0;
        let q = &q[..plan.n];
        Ok(certain(q, self::plausible(q, ends(q), plan.rounding)?, plan.rounding) & 1 << leader != 0)
    }

    /// One round from the root. A round that changes nothing would be repeated for ever.
    fn round(&mut self, t: &mut Tree) -> Result<(), Error> {
        (t.moved, t.over) = (false, false);
        #[cfg(test)]
        {
            t.told = false;
        }
        t.stamp += 1;
        self.visit(t, t.root)?;
        t.rounds += 1;
        if self.rules.merge {
            self.renew(t, t.root)?;
        }
        if !t.moved {
            return Err(Error::Other(format!("round {} changed nothing", t.rounds)));
        }
        Ok(())
    }

    /// The search of a model of j, up to the bounds of its actions that tell the best ones.
    fn search(&mut self, m: Id) -> Result<Bounds, Error> {
        let mut t = self.plant(m, true)?;
        while !self.ended(&t)? {
            self.round(&mut t)?;
        }
        self.finish(&t)?;
        let q = t.nodes[t.root].q;
        if self.rules.merge {
            self.graphs[m.level] = t;
        }
        Ok(q)
    }

    /// After a search our planner values the actions of its root once more (`Bank::score_tree`): those that it has followed and, where the value is known,
    /// those that the bounds have closed. It reads the observation probabilities of each, and with two steps to go also the beliefs after it; what the
    /// search has not made is made here.
    fn score(&mut self, t: &Tree) -> Result<(), Error> {
        let root = &t.nodes[t.root];
        if !self.rules.habits || self.rules.all_outlooks || root.r == 1 || !root.solved {
            return Ok(());
        }
        let (m, plan, start) = (root.model, self.plans[self.agent(root.model)], self.start(root.model, root.r)?);
        for a in 0..plan.n {
            if root.opened & 1 << a != 0 || root.q[a].1 - root.q[a].0 > plan.epsilon {
                continue;
            }
            if root.r > 2 {
                self.outlook(m, a)?;
            } else if start.q[a].0 != start.q[a].1 {
                self.two_steps(m, a)?;
            }
        }
        Ok(())
    }

    /// Books a finished search.
    fn finish(&mut self, t: &Tree) -> Result<(), Error> {
        self.score(t)?;
        let root = &t.nodes[t.root];
        let work = &mut self.work[root.model.level];
        work.rounds += t.rounds;
        work.longest = work.longest.max(t.rounds);
        work.at_start += (t.rounds == 0) as u64;
        if root.opened == 0 {
            work.by_tables += 1;
        } else {
            work.searched += 1;
        }
        Ok(())
    }

    // ------------------------------------------------------------ i's decision

    /// i's models after every beginning of its history, each belief as the exact filter gives it. (Without `again`, which needs equal histories to be one.)
    fn replay(&mut self, start: &Rc<Model>, history: &[(usize, u32)]) -> Result<Vec<Id>, Error> {
        let rules = self.rules;
        self.rules = Rules { merge: false, again: false, ..rules };
        let start = self.enter(start, &mut FxHashMap::default()).map(|x| x.0);
        let path = start.and_then(|start| {
            let mut path = vec![start];
            for &step in history {
                path.push(self.after(path[path.len() - 1], step)?);
            }
            Ok(path)
        });
        self.rules = rules;
        path
    }

    /// The model after an own action and observation while the episode goes on.
    fn after(&mut self, m: Id, (a, o): (usize, u32)) -> Result<Id, Error> {
        let o = self.steps[self.agent(m)].place(o).expect("an observation of the agent");
        Ok(Id { level: m.level, k: self.successor(m, a, o, HISTORY)?.next })
    }

    /// The model as an object of `belief.rs`. Its content numbers are its own, apart from those that count up there.
    fn model(&self, m: Id, made: &mut FxHashMap<Id, Rc<Model>>) -> Rc<Model> {
        static OWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1 << 31);
        if let Some(x) = made.get(&m) {
            return x.clone();
        }
        let frame = belief::frame(self.agent(m), m.level, &self.physics);
        let x = if m.level == 0 {
            belief::model(&frame, None)
        } else {
            let mass = self.mind(m).atoms.iter().map(|x| (x.state, self.model(Id { level: m.level - 1, k: x.other }, made), x.mass)).collect();
            let cid = OWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Rc::new(Model { frame, belief: Some(Rc::new(Belief { mass, cid })), cid })
        };
        made.insert(m, x.clone());
        x
    }

    /// The products that made tables over physical states since the count began, every entry once. They depend on the physics alone.
    fn table_making(&self) -> u64 {
        self.tables() - self.tables_before
    }

    fn tables(&self) -> u64 {
        if !self.rules.habits {
            let sequences = if self.rules.free { 0 } else { self.published.iter().map(|x| x.made).sum::<u64>() };
            let one = self.one.as_ref().map_or(0, |x| x.counts.making());
            let alike = self.alike.iter().map(|x| x.made).sum::<u64>();
            return self.averaging + self.side.iter().map(|x| x.table_products()).sum::<u64>() + sequences + one + alike + self.lists.made;
        }
        let mut made = 0;
        for (agent, f) in self.base.frontier.iter().enumerate() {
            let n = self.plans[agent].n;
            let each = |r: usize, state: u32, known: bool, size: &dyn Fn(&super::Successors) -> usize| -> u64 {
                // The last step reads the expected rewards alone.
                if r == 1 {
                    return 0;
                }
                let laws = f.laws(&*self.physics, known);
                (0..n).flat_map(|a| laws.iter().map(move |&b| (state, a, b))).map(|k| size(f.kernels[&k].successors()) as u64).sum()
            };
            // Added up with the products of an entry: its reward and, above, the best behind every observation. Nothing if every move ends the game.
            let entry = |products: usize, more: usize| if products > 0 { products + more } else { 0 };
            made += f.qbar.keys().map(|&(r, s, known)| each(r, s, known, &|k| entry(n * k.rows.len(), 1 + k.observations.len()))).sum::<u64>();
            made += f.alpha.keys().map(|&(r, s, known)| each(r, s, known, &|k| entry(k.alive.len(), 1))).sum::<u64>();
            // A kernel: the expected reward, and a product for every observation at every next state; under the law of level 0 that of each action once more
            // times its share. Next states and observations only where a step follows: before the last one the reward is all that is read.
            made += f.kernels.iter().map(|(&(state, a, b), kernel)| match b {
                LEVEL0 if kernel.successors.get().is_none() => f.level0.as_ref().map_or(0, |law| law.len()),
                LEVEL0 => f.level0.iter().flat_map(|law| law.iter()).map(|x| f.kernels[&(state, a, x.0)].successors()).map(|k| 1 + k.alive.len() + k.rows.len()).sum::<usize>(),
                _ => 1 + kernel.successors.get().map_or(0, |k| k.rows.len()),
            } as u64).sum::<u64>();
        }
        made
    }

    /// Begins a new count: of a cold decision, or of a later one.
    fn restart(&mut self, forget: Forget) -> Vec<Work> {
        let top = self.work.len() - 1;
        (self.spent, self.looks, self.reading) = (0, 0, 0);
        self.levels = Self::levels(&self.physics, top);
        self.starts.iter_mut().for_each(|x| *x = FxHashMap::default());
        self.values.iter_mut().for_each(|x| *x = FxHashMap::default());
        self.graphs.iter_mut().for_each(|x| *x = Tree::default());
        self.scratch.iter_mut().for_each(|x| *x = Scratch::default());
        self.sums = Sums::default();
        self.numbers.clear();
        if let Some(one) = &mut self.one {
            one.forget();
        }
        if forget == Forget::Everything {
            self.one = Self::one(&self.physics, top, self.horizon, self.rules);
            self.steps = Self::steps(&self.physics, top);
            self.alike = Default::default();
            self.lists = Lists::default();
            self.side = [0, 1].map(|agent| Side::new(&self.physics, agent, self.gamma, self.horizon));
            self.published = Self::published(&self.physics, self.rules);
            self.averaged = Default::default();
            self.averaging = 0;
            for f in self.base.frontier.iter_mut() {
                f.kernels.clear();
                f.qbar.clear();
                f.alpha.clear();
            }
            // As the timed program's cold decision (`Bank::forget`).
            self.physics.forget_laws();
            belief::forget_digests();
        }
        self.lists.forget_beliefs();
        self.tables_before = self.tables();
        self.one_before = self.one.as_ref().map(|x| x.counts).unwrap_or_default();
        std::mem::replace(&mut self.work, vec![Work::default(); top + 1])
    }

    /// i's decision at `m`.
    fn decide(&mut self, m: &Rc<Model>, trace: Option<&mut Vec<J>>) -> Found {
        self.decide_since(m, &[], trace)
    }

    /// i's decision after its actions and observations since `start`: its own updates are part of the work, and nothing of them is made again.
    fn decide_since(&mut self, start: &Rc<Model>, history: &[(usize, u32)], trace: Option<&mut Vec<J>>) -> Found {
        let start = self.enter(start, &mut FxHashMap::default()).map(|x| x.0);
        let m = history.iter().fold(start, |m, &step| self.after(m?, step));
        self.decide_at(m, trace)
    }

    /// i's decision at a belief that it has just formed; `trace` gets a line for the first bounds and one after every round.
    fn decide_at(&mut self, m: Result<Id, Error>, mut trace: Option<&mut Vec<J>>) -> Found {
        let n = self.plans[0].n;
        let m = match m {
            Ok(m) => m,
            Err(e) => return (Err(e), vec![], 0),
        };
        if self.rules.enumerate {
            return match self.values(m, self.horizon) {
                Ok(q) => (Ok(()), q[..n].iter().map(|&x| (x, x)).collect(), 0),
                Err(e) => (Err(e), vec![], 0),
            };
        }
        let mut t = match self.plant(m, self.rules.whole_set) {
            Ok(t) => t,
            Err(e) => return (Err(e), vec![], 0),
        };
        let end = loop {
            if let Some(lines) = trace.as_deref_mut() {
                lines.push(self.line(&t));
            }
            match self.ended(&t) {
                Ok(true) => break Ok(()),
                Ok(false) => {}
                Err(e) => break Err(e),
            }
            if let Err(e) = self.round(&mut t) {
                break Err(e);
            }
        };
        let end = end.and_then(|_| self.finish(&t));
        let (q, rounds) = (t.nodes[t.root].q[..n].to_vec(), t.rounds);
        // Kept until the next count begins: to give the room of a tree back takes time.
        self.graphs[m.level] = t;
        (end, q, rounds)
    }

    /// One line of the trace: the leader, what choosing it can cost at most, and the counters.
    fn line(&self, t: &Tree) -> J {
        let root = &t.nodes[t.root];
        let n = self.levels[root.model.level].n;
        let q = &root.q[..n];
        let leader = leader(q);
        let rival = q.iter().enumerate().filter(|x| x.0 != leader).map(|x| x.1.1).fold(f64::NEG_INFINITY, max);
        let levels = &self.work[1..];
        json!({"round": t.rounds, "leader": self.physics.action_name(0, leader), "regret": max(0.0, rival - q[leader].0), "value": [root.lo, root.hi],
               "kept": (every(n) & !root.dropped).count_ones(), "rows": self.spent,
               "lookups": self.looks,
               "models_met": levels.iter().map(|w| w.met).collect::<Vec<_>>(), "models_by_tables": levels.iter().map(|w| w.by_tables).collect::<Vec<_>>(),
               "models_searched": levels.iter().map(|w| w.searched).collect::<Vec<_>>(), "beliefs": levels.iter().map(|w| w.beliefs).collect::<Vec<_>>(),
               "histories": levels.iter().map(|w| w.histories).collect::<Vec<_>>(), "openings": levels.iter().map(|w| w.openings).collect::<Vec<_>>()})
    }
}

/// The action that a decision takes: the largest lower value; of equal ones the one that may be worth most.
fn leader(q: &[(f64, f64)]) -> usize {
    let best = largest(q.iter().map(|x| x.0));
    argmax(q.iter().map(|x| if x.0 == best { x.1 } else { f64::NEG_INFINITY })).unwrap()
}

/// The set of all actions.
fn every(n: usize) -> u8 {
    ((1u32 << n) - 1) as u8
}

/// The probability of each of the actions in a set.
fn share(law: u8) -> f64 {
    1.0 / law.count_ones() as f64
}

/// The largest lower and the largest upper bound.
fn ends(q: &[(f64, f64)]) -> (f64, f64) {
    (largest(q.iter().map(|x| x.0)), largest(q.iter().map(|x| x.1)))
}

/// The second set of `plausible_sets`: the actions that may be best. The largest lower and the largest upper bound are given.
fn plausible(q: &[(f64, f64)], (lo, hi): (f64, f64), rounding: f64) -> Result<u8, Error> {
    if !q.iter().all(|b| b.0 <= b.1 + rounding) {
        plausible_sets(q, TIE_TOLERANCE, rounding)?;
    }
    let tau = TIE_TOLERANCE * max(max(1.0, lo.abs()), hi.abs());
    Ok(q.iter().enumerate().fold(0, |set, (a, b)| set | ((b.1 >= lo - tau - rounding) as u8) << a))
}

/// The first set of `plausible_sets`, given the second: the actions that are best whatever the values are.
fn certain(q: &[(f64, f64)], plausible: u8, rounding: f64) -> u8 {
    let (lo, hi) = ends(q);
    let tau = if lo <= 0.0 && 0.0 <= hi { TIE_TOLERANCE } else { TIE_TOLERANCE * max(1.0, min(lo.abs(), hi.abs())) };
    let sure = |a: usize| q[a].0 >= hi - tau && q.iter().enumerate().all(|(other, o)| other == a || q[a].0 >= o.1 - tau + rounding);
    bits(plausible).filter(|&a| sure(a)).fold(0, |set, a| set | 1 << a)
}

fn joint(me: usize, own: usize, other: usize) -> [usize; 2] {
    if me == 0 { [own, other] } else { [other, own] }
}

/// The memory that the program holds now.
fn resident_kib() -> u64 {
    let pages = std::fs::read_to_string("/proc/self/statm").ok().and_then(|x| x.split(' ').nth(1).and_then(|x| x.parse::<u64>().ok()));
    pages.unwrap_or(0) * unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64 / 1024
}

/// The work of every level from i's own down to level 1, and its sums: products of nested beliefs, look-ups, bookkeeping, and what it takes to finish
/// beliefs, the two of them apart.
fn work_json(work: &[Work], module: bool) -> ([u64; 5], J) {
    let of = |number: fn(&Work) -> u64| work.iter().map(number).sum();
    let sums = [of(|w| w.rows.iter().sum()), of(|w| w.lookups), of(|w| w.bookkeeping.get()), of(|w| w.scaled), of(|w| w.equal)];
    (sums, J::Array((1..work.len()).rev().map(|level| work[level].json(level, module)).collect()))
}
