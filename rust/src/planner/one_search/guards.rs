//! Guards: wherever a search takes two things for one, or a value for the largest one, a guard asks whether it may.
//!
//! Numbers in doubles tell equal from unequal only up to rounding. So the program keeps beliefs, rows of signals and mixtures once if they differ by very
//! little, closes a cell where several actions are level up to rounding, and passes up a value that is the largest up to 1e-10. Nearly always the
//! difference is rounding and nothing else. But two numbers may also be that close and not equal, and then the other agent does something else. A guard lets
//! pass what is exactly equal, or so near that a charge in the margins covers what it can do. What it refuses is done without the shortcut: the belief or
//! the history becomes a new one, the cell stays open, the search goes on. So a search without a refusal does what it did without guards, to the last digit.
//!
//! The charges. The margins of agent j are asked to exceed `Minds::near`, which holds `horizon * SAME` of its largest return for what is taken for the same;
//! `Minds::charged` checks at every decision that beliefs and rows of signals did not take more. Those of agent i hold the same part of its own largest return,
//! for the histories that take the place of another (`joined.rs`), or in the older search for its masses: what these take beyond it is charged as well
//! (`Minds::beyond`). The parts of the density outside a certified cell are charged in full (`Minds::lost`), and so is all that rounding can do in agent i's own
//! sums and tables (`Minds::slips`). What an action can lose with all these charges is worked out in one place (`Minds::losing`), and every number on the way is
//! rounded to the side that says more.
//!
//! What the guards compare, add and multiply is in no counter of `Counts` but here, in a column of its own.

use serde_json::{json, Map, Value as J};

use super::{Minds, SAME};
use crate::belief::Error;
use crate::planner::state_tables::Pairs;
use crate::num::min;

/// How a decision ends whose charges do not cover what was taken for the same: nothing that was found is proven.
pub const TOO_MUCH: &str = "more was taken for the same than the margins are charged with";
/// The same where the domain has numbers that are no law.
pub const NO_LAW: &str = "the domain has probabilities that do not add up to 1";

/// So much of itself a number can lose when it is rounded.
pub const HALF_UNIT: f64 = f64::EPSILON / 2.0;

/// The sum of numbers that are not negative, rounded up: it is no less than the sum of what they stand for.
pub fn above(parts: impl IntoIterator<Item = f64>) -> f64 {
    parts.into_iter().fold(0.0, |sum, x| if x == 0.0 { sum } else if sum == 0.0 { x } else { (sum + x).next_up() })
}

/// The same rounded down.
pub fn below(parts: impl IntoIterator<Item = f64>) -> f64 {
    parts.into_iter().fold(0.0, |sum, x| if x == 0.0 { sum } else if sum == 0.0 { x } else { (sum + x).next_down() })
}

/// The product of two numbers that are not negative, rounded up.
pub fn times(x: f64, y: f64) -> f64 {
    if x == 0.0 || y == 0.0 { 0.0 } else { (x * y).next_up() }
}

/// Their quotient, rounded up; without a bound if the second one may be 0.
pub fn over(x: f64, y: f64) -> f64 {
    if x == 0.0 { 0.0 } else if y > 0.0 { (x / y).next_up() } else { f64::INFINITY }
}

/// By how much two numbers differ, rounded up.
pub fn apart(x: f64, y: f64) -> f64 {
    if x == y { 0.0 } else { (x - y).abs().next_up() }
}

/// Two changes one after the other, each by so large a part of what is there: both together.
pub fn compound(x: f64, y: f64) -> f64 {
    above([x, y, times(x, y)])
}

/// A mass takes the place of another one of the size `total` at least, from which it is `far` away in all, and is scaled to the size of that one. By so large a
/// part of itself, at most, the mass that is meant is another one then: the scale moves it by no more than `far` once more.
pub fn rescaled(far: f64, total: f64) -> f64 {
    over(2.0 * far, (total - far).next_down())
}

/// Two numbers are the same for a guard if they differ by at most this part of the smaller one.
const CLOSE: f64 = 1.0 / (1u64 << 45) as f64;

/// One guard: how often it was asked, how often it refused, and the first time in words.
#[derive(Clone, Debug, Default)]
pub struct Guard {
    pub asked: u64,
    pub refused: u64,
    pub first: Option<String>,
    /// The largest difference that passed.
    pub widest: f64,
    /// How many numbers it read, added or multiplied, and how many products of whole numbers it had made.
    pub work: u64,
    pub whole: u64,
}

impl Guard {
    /// Books an answer.
    pub fn says(&mut self, passes: bool, difference: f64, why: impl FnOnce() -> String) -> bool {
        self.asked += 1;
        if !passes {
            self.refused += 1;
            self.first.get_or_insert_with(why);
        } else if difference > self.widest {
            self.widest = difference;
        }
        passes
    }

    /// Whether the two numbers of every pair are the same up to `CLOSE`, and 0 only where both are; then the largest part by which two of them differ.
    pub fn close(&mut self, pairs: impl Iterator<Item = (f64, f64)>, what: impl FnOnce() -> String) -> Option<f64> {
        let mut widest = 0.0;
        for (x, y) in pairs {
            self.work += 1;
            let part = if x == y { 0.0 } else { (x - y).abs() / if x < y { x } else { y } };
            // What is no number is not close.
            widest = if part <= widest { widest } else if part.is_nan() { f64::INFINITY } else { part };
        }
        self.says(widest <= CLOSE, widest, || format!("{}: apart by the part {widest:e}", what())).then_some(widest)
    }

    fn told(&self) -> J {
        let mut out = json!({"asked": self.asked, "refused": self.refused, "widest": self.widest});
        if self.whole > 0 {
            out["whole_numbers"] = J::from(self.whole);
        }
        if let Some(first) = &self.first {
            out["first"] = J::from(first.clone());
        }
        out
    }
}

/// The guards of one store. That of the beliefs is in `Floor`.
#[derive(Default)]
pub struct Guards {
    /// Rows of signals that are taken for proportional (`cells/fronts.rs`), and the largest sum of what passed for one row.
    pub signals: Guard,
    pub signals_taken: f64,
    /// `cells/certificate.rs`. Simplices that are closed with several best actions, or with one; those that stay open without some actions; and single models.
    pub ties: Guard,
    pub alone: Guard,
    pub masks: Guard,
    pub singles: Guard,
    /// Cuts, cells whose parts are put together, cells that take the place of a new one, what follows a cell, and single models for a part of the density.
    pub cuts: Guard,
    pub books: Guard,
    pub regions: Guard,
    pub steps: Guard,
    pub points: Guard,
    /// The part of the density that lies outside the certified simplices, over all histories of the other agent.
    pub lost: f64,
    /// How often something was accepted without whole numbers, because there are none: simplices that were closed or lost an action, since what is out is behind
    /// by more than `Minds::near`, or since the laws are the same for all that are left; single models in the place of a part of the density; what follows a
    /// cell. Nothing of this happens with aims and `Config::at_once`.
    pub on_bounds: u64,
    /// `joined.rs`: a history that takes the place of another one; and the observations that a mixture was asked about, there and where it is opened.
    pub children: Guard,
    pub covers: Guard,
    /// The margins by which an own action is ruled out, with the true upper values; and the histories whose value was passed up, and how many of them passed up
    /// less than their largest one.
    pub uppers: Guard,
    pub passed_up: (u64, u64),
    /// What the leader can lose at the end, against the true worst of all others.
    pub rivals: Guard,
    /// `tree.rs`: masses that take the place of those of another history, and of those that come with another observation. They are let pass and charged:
    /// the largest difference of each kind since mass began to go on through an action, and the largest sum of these for one action of one history.
    pub masses: Guard,
    pub signs: Guard,
    pub mass_off: f64,
    pub sign_off: f64,
    pub masses_taken: f64,
    /// Whether the charges cover all that was taken for the same, and whether the numbers of the domain are laws.
    pub charges: Guard,
    pub inputs: Guard,
    /// For the rounding in agent i's own sums (`Minds::part`): the most numbers that went into one of them, how often more came to a mass that is kept, and how
    /// deep the parts of cells lie in one another. And what this takes from a margin at the end of the last decision, as a part of the largest return.
    pub longest: usize,
    pub came: usize,
    pub nested: usize,
    pub rounding: f64,
}

impl Guards {
    /// So much more of the density is lost; all of it at most, also if nobody knows how much.
    pub fn lose(&mut self, part: f64) {
        self.lost = if part >= 0.0 { min(1.0, above([self.lost, part])) } else { 1.0 };
    }

    /// So many numbers go into one sum of agent i.
    pub fn adds(&mut self, numbers: usize) {
        self.longest = self.longest.max(numbers);
    }

    /// So many roundings more on masses that are kept, also if they were rounded before.
    pub fn comes(&mut self, roundings: usize) {
        self.came += roundings;
    }

    fn all(&self) -> [(&'static str, &Guard); 18] {
        [("signals", &self.signals), ("ties", &self.ties), ("alone", &self.alone), ("masks", &self.masks), ("singles", &self.singles), ("cuts", &self.cuts), ("books", &self.books), ("regions", &self.regions), ("steps", &self.steps),
         ("points", &self.points), ("children", &self.children), ("covers", &self.covers), ("uppers", &self.uppers), ("rivals", &self.rivals), ("masses", &self.masses), ("signs", &self.signs), ("charges", &self.charges), ("inputs", &self.inputs)]
    }
}

impl Minds {
    /// Whether the charge for what is taken for the same covers what was taken among the models of agent j, after so many moves of the game.
    ///
    /// A belief whose entries are off by the part r at most stays within the sum r of its absolute differences after any signals, since a law of Bayes keeps
    /// the largest ratio. On the way to a number that is compared at most `moves + 2 * horizon` beliefs were replaced one after the other: one after each move
    /// and each step of agent i's look-ahead, one for each step that j plans, one at the start and one at the corner of a tile. Rows of signals that are off by
    /// the part q cost a plan at most q in each of the steps that are worked out for all beliefs at once. A margin has two sides, and 0.001 is for the
    /// tolerance that moves with the values.
    ///
    /// And whether every number of the domain that was read is one of a law. If not, or if the charge is too small, nothing is proven.
    pub fn charged(&mut self, moves: usize) -> Result<(), Error> {
        let taken = 2.001 * ((moves + 2 * self.horizon) as f64 * self.floor[1].same.widest + self.config.vectors as f64 * self.guards.signals_taken);
        let charge = self.horizon as f64 * SAME;
        self.guards.rounding = over(self.slips(moves), self.largest[0]);
        let wrong = self.side.iter().find_map(|side| side.inputs.wrong.clone());
        if !self.guards.inputs.says(wrong.is_none(), 0.0, || wrong.unwrap_or_default()) {
            return Err(Error::Unsupported(NO_LAW.into()));
        }
        let covered = self.merged(1) && self.guards.charges.says(taken <= charge, taken / charge, || format!("after {moves} moves: beliefs and signals took {taken:e} of the largest return, {charge:e} is charged"));
        if covered { Ok(()) } else { Err(Error::Unsupported(TOO_MUCH.into())) }
    }

    /// What the masses of agent i took in the older search beyond their charge: so much more has to be taken from a margin, for a mass of 1. A history has the
    /// masses of another one instead of its own, off by a sum of absolute differences, and those of one observation are taken for those of another one.
    /// Whenever more mass goes on through an action, this can happen once more, to the mass that is there then. If every history is off by the part d of its mass,
    /// a plan is off by at most d (1 + d)^(H - 2) times the sum over the steps k > 0 of what it can still return then. That sum is at most (H - 1) / 2 times the
    /// largest return, since a reward after k steps is in it k times and later rewards count less. A margin has two plans. So `H * d` of the largest return is
    /// enough if 2 H^2 d < 1, and `H * SAME` is in the charge.
    pub fn beyond(&self) -> f64 {
        let (horizon, taken) = (self.horizon as f64, self.guards.masses_taken);
        if taken <= SAME { 0.0 } else if 2.0 * horizon * horizon * taken < 1.0 { times(times(horizon, (taken - SAME).next_up()), self.largest[0]) } else { f64::INFINITY }
    }

    /// By so large a part of itself a mass of agent i, the probability of what it has seen and every term of a margin can be off by rounding after so many
    /// moves. All of them are sums of products of numbers that are not negative, so nothing cancels: a number that goes through M roundings is off by the part
    /// M u / (1 - M u) at most, u = 2^-53. How many there are on the way from the numbers of the domain to a margin is counted by what every step can do at most:
    /// a belief or a history of every move and of every step ahead is made with fewer than 8 + D sums of at most T numbers, and 16 roundings besides each of
    /// them, where D is how deep the parts of the cells lie in one another; two more such steps are for the start and for the margin. What comes to a mass that
    /// is kept is counted one by one. Where a history takes the place of another one (`Joined::there`, `Minds::deliver`) that is charged by itself, and the
    /// count goes on from the one that stays. A law whose sum is not quite 1 (`inputs.rs`) stands for the one in proportion with it: each step has three of them,
    /// and the start has one.
    pub fn part(&self, moves: usize) -> f64 {
        let (guards, inputs, steps) = (&self.guards, &self.side[0].inputs, (moves + self.horizon + 2) as f64);
        let numbers = guards.longest.max(self.side[0].most as usize).max(64);
        let roundings = steps * (8 + guards.nested) as f64 * (numbers + 16) as f64 + 2.0 * guards.came as f64;
        let part = 1.02 * (roundings * HALF_UNIT + 4.0 * steps * inputs.off);
        if part < 0.01 { part } else { f64::INFINITY }
    }

    /// So much rounding can take from a margin of agent i, for a mass of 1: what its sums do to both plans; 24 u of the largest return for each step that an entry of the
    /// tables over states can lack beyond its pad (`state_tables.rs`), in both plans; and what it takes to put the charges together.
    pub fn slips(&self, moves: usize) -> f64 {
        (2.02 * self.part(moves) + (48 * self.horizon + 16) as f64 * HALF_UNIT) * self.largest[0]
    }

    /// What an action can lose at most, as a part of the largest return, if a margin falls short by so much, what was seen has at least the probability `least`,
    /// as it was added up, and the part `lost` of it lies outside the certified cells.
    pub fn losing(&self, short: f64, least: f64, lost: f64, moves: usize) -> f64 {
        if short <= 0.0 {
            return 0.0;
        }
        let loss = over(over(short, self.surely_seen(least, lost, moves)), self.largest[0]);
        if loss.is_nan() { f64::INFINITY } else { loss }
    }

    /// How likely what was seen is at least.
    pub fn surely_seen(&self, least: f64, lost: f64, moves: usize) -> f64 {
        ((least * (1.0 - self.part(moves)).next_down()).next_down() - lost).next_down()
    }

    /// Whether the last step went over the limit: it is asked for before a step only, and the tables over states are looked at once in many steps.
    pub fn over_the_limit(&self) -> bool {
        self.cap.products < u64::MAX && self.counts.work() + self.table_products().iter().sum::<u64>() >= self.cap.products
    }

    /// Lists of beliefs about the next state that are taken for one another in the tables over states (`state_tables.rs`).
    fn pairs(&self) -> Guard {
        let of = |x: fn(&Pairs) -> u64| self.side.iter().map(|side| x(&side.pairs)).sum();
        Guard { asked: of(|x| x.asked), refused: of(|x| x.refused), work: of(|x| x.read), ..Guard::default() }
    }

    pub fn refused(&self) -> u64 {
        self.floor[1].same.refused + self.pairs().refused + self.guards.all().iter().map(|x| x.1.refused).sum::<u64>()
    }

    /// The guards for the row of a decision whose returned action can lose so much, as it was proven with all that they take.
    pub fn guarded(&self, loss: f64) -> J {
        let (guards, exact, pairs) = (&self.guards, self.cells[1].exact.as_ref(), self.pairs());
        let places = [("beliefs", &self.floor[1].same), ("pairs", &pairs)].into_iter().chain(guards.all());
        let mut out: Map<String, J> = places.clone().map(|(name, guard)| (name.to_string(), guard.told())).collect();
        let work = places.map(|x| x.1.work).sum::<u64>() + self.side.iter().map(|x| x.inputs.read).sum::<u64>() + exact.map_or(0, |x| x.doubles());
        out.insert("refused".into(), J::from(self.refused()));
        out.insert("passed_up".into(), json!([guards.passed_up.0, guards.passed_up.1]));
        out.insert("lost".into(), J::from(guards.lost));
        out.insert("on_bounds".into(), J::from(guards.on_bounds));
        out.insert("masses_taken".into(), J::from(guards.masses_taken));
        out.insert("rounding".into(), J::from(guards.rounding));
        out.insert("sums".into(), json!({"longest": guards.longest.max(self.side[0].most as usize), "came": guards.came, "nested": guards.nested}));
        // Numbers read in doubles, and products of whole numbers.
        out.insert("work".into(), J::from(work));
        out.insert("whole_numbers".into(), J::from(exact.map_or(0, |x| x.products)));
        out.insert("loss".into(), J::from(loss));
        out.insert("over_the_limit".into(), J::from(self.over_the_limit()));
        J::Object(out)
    }
}
