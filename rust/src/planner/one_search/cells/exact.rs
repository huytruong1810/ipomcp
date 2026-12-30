//! Exact values of the other agent's first actions, for the certificate of a cell (`certificate.rs`).
//!
//! The laws, the rewards and the discount of the domains are fractions with small denominators. They come here as the doubles that stand for them (`inputs.rs`),
//! and every law has to add up to 1. Otherwise there is no answer. A belief is a list of whole numbers without a common divisor, so two beliefs are the same if
//! the lists are. What a belief with these masses returns, times a power of the denominators, is a whole number too. Masses have 128 bits and returns 512, and a
//! product that could need more gives no answer. So here equal is equal.
//!
//! Most questions need no such numbers: a return in doubles, worked out here from the same laws and beliefs, is as good if it is ahead by more than all
//! roundings on the way together can move it (`Exact::slack`). So everything is asked in doubles first. Whole numbers follow where that is not enough, and only
//! behind the actions that the doubles have not left behind.
//!
//! Everything is asked in tables of its own (`Physics::again`): a state that is met here gets no number in the program's tables.

use std::cell::{Cell, OnceCell};
use std::collections::BTreeMap;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::super::{aims, bits};
use crate::num::{max, min};
use crate::physics::Physics;
use crate::planner::inputs::{self, Inputs, PARTS, UNITS};
use crate::planner::one_search::guards::{above, times, HALF_UNIT};
use crate::planner::state_tables::Side;

/// The discount.
const GAMMA: (i64, i64) = (19, 20);
/// More than 1 by so much that the product of two numbers of a domain is no less than what it stands for.
const UP: f64 = 1.0 + 64.0 * HALF_UNIT;
/// A simplex may be cut into so many pieces for one answer, at points that are worked out to 2^-CUT_BY of an edge.
const PIECES: usize = 32;
const CUT_BY: u32 = 46;
/// A belief holds no more states than this possible.
const MANY: usize = 1000;
/// So many points are remembered, and so many numbers about beliefs. After that everything is worked out anew.
const KEPT: usize = 20_000;
const HELD: usize = 6_000_000;
/// A single model takes two actions for equally good up to 1 / TIE of the best return, or of 1 if this is less (`TIE_TOLERANCE`).
const TIE: i64 = 1_000_000_000;

const LIMBS: usize = 8;

/// A whole number of 512 bits, in two's complement.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Whole([u64; LIMBS]);

/// Why there is no exact answer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoAnswer(pub &'static str);

const TOO_LONG: NoAnswer = NoAnswer("a number with too many bits");

impl Whole {
    pub const ZERO: Whole = Whole::of(0);

    pub const fn of(x: i128) -> Whole {
        let mut limbs = [if x < 0 { u64::MAX } else { 0 }; LIMBS];
        (limbs[0], limbs[1]) = (x as u64, (x >> 64) as u64);
        Whole(limbs)
    }

    fn negative(self) -> bool {
        self.0[LIMBS - 1] >> 63 == 1
    }

    pub fn plus(self, y: Whole) -> Whole {
        let (mut out, mut carry) = ([0; LIMBS], false);
        for k in 0..LIMBS {
            let (sum, one) = self.0[k].overflowing_add(y.0[k]);
            let (sum, two) = sum.overflowing_add(carry as u64);
            (out[k], carry) = (sum, one || two);
        }
        Whole(out)
    }

    fn not(self) -> Whole {
        Whole(self.0.map(|x| !x))
    }

    pub fn minus(self, y: Whole) -> Whole {
        self.not().plus(y).not()
    }

    fn size(self) -> Whole {
        if self.negative() { Whole::ZERO.minus(self) } else { self }
    }

    /// How many bits its size has.
    fn bits(self) -> u32 {
        let size = self.size();
        (0..LIMBS).rev().find(|&k| size.0[k] != 0).map_or(0, |k| 64 * k as u32 + 64 - size.0[k].leading_zeros())
    }

    pub fn times(self, y: Whole) -> Result<Whole, NoAnswer> {
        let (a, b, mut out) = (self.size(), y.size(), [0u64; LIMBS]);
        let (m, n) = (a.bits(), b.bits());
        // One thousand such products can still be added up.
        if m + n > 500 {
            return Err(TOO_LONG);
        }
        let (m, n) = (m.div_ceil(64) as usize, n.div_ceil(64) as usize);
        for i in 0..m {
            let mut carry = 0u128;
            for j in 0..n {
                let x = a.0[i] as u128 * b.0[j] as u128 + out[i + j] as u128 + carry;
                out[i + j] = x as u64;
                carry = x >> 64;
            }
            if i + n < LIMBS {
                out[i + n] = carry as u64;
            }
        }
        Ok(if self.negative() == y.negative() { Whole(out) } else { Whole::ZERO.minus(Whole(out)) })
    }

    pub fn float(self) -> f64 {
        let size = self.size().0.iter().rev().fold(0.0, |sum, &limb| sum * 18446744073709551616.0 + limb as f64);
        if self.negative() { -size } else { size }
    }

    pub fn less(self, y: Whole) -> bool {
        self.minus(y).negative()
    }

    /// How often it can be halved.
    fn even(self) -> u32 {
        (0..LIMBS).find(|&k| self.0[k] != 0).map_or(0, |k| 64 * k as u32 + self.0[k].trailing_zeros())
    }

    /// A number that is not negative, without its last `by` bits.
    fn halved(self, by: u32) -> Whole {
        let (whole, part) = ((by / 64) as usize, by % 64);
        let limb = |k: usize| self.0.get(k + whole).copied().unwrap_or(0);
        Whole(std::array::from_fn(|k| if part == 0 { limb(k) } else { limb(k) >> part | limb(k + 1) << (64 - part) }))
    }

    /// Times 2^by.
    pub fn doubled(self, by: u32) -> Result<Whole, NoAnswer> {
        if self.bits() + by > 500 {
            return Err(TOO_LONG);
        }
        let (whole, part) = ((by / 64) as usize, by % 64);
        let limb = |k: usize| k.checked_sub(whole).map_or(0, |k| self.0[k]);
        Ok(Whole(std::array::from_fn(|k| if part == 0 || k == 0 { limb(k) << part } else { limb(k) << part | limb(k - 1) >> (64 - part) })))
    }
}

fn slot<T>(list: &mut Vec<Option<T>>, k: usize) -> &mut Option<T> {
    if list.len() <= k {
        list.resize_with(k + 1, || None);
    }
    &mut list[k]
}

/// The largest common divisor of two numbers that are not negative.
fn divisor(mut x: i128, mut y: i128) -> i128 {
    while y != 0 {
        if let (Ok(mut x), Ok(mut y)) = (u64::try_from(x), u64::try_from(y)) {
            while y != 0 {
                (x, y) = (y, x % y);
            }
            return x as i128;
        }
        (x, y) = (y, x % y);
    }
    x
}

fn parts(x: f64, units: u64) -> Result<i64, NoAnswer> {
    inputs::parts(x, units).ok_or(NoAnswer("an input is no fraction with a small denominator"))
}

/// The probabilities of a law; none is below 0, and they have to add up to 1.
fn chances(law: impl Iterator<Item = f64>, units: u64) -> Result<Vec<i64>, NoAnswer> {
    let chances = law.map(|p| parts(p, units)).collect::<Result<Vec<_>, _>>()?;
    if chances.iter().sum::<i64>() == PARTS && chances.iter().all(|&p| p >= 0) { Ok(chances) } else { Err(NoAnswer("a law that does not add up to 1")) }
}

/// `x / by`, a whole number.
fn divided(x: i128, by: i128) -> Result<i64, NoAnswer> {
    if x % by == 0 { Ok((x / by) as i64) } else { Err(NoAnswer("an average is no fraction with a small denominator")) }
}

/// One own action at a state, the other agent acting at random: (observation, next state, probability). And if one more action follows: by observation, last
/// action and aim what this pays, times the probability of the observation.
struct Law {
    rows: Vec<(u32, u32, i64)>,
    ends: OnceCell<Vec<(u32, Vec<Both<i64>>)>>,
}

/// A number twice: a whole one, up to a factor that it shares with all others of its kind, and as the double that it is without this factor.
#[derive(Clone, Copy)]
struct Both<T> {
    whole: T,
    near: f64,
}

/// What follows one own action at a belief: the belief after each observation, and the different ones of them with their probabilities.
struct Step {
    after: Vec<(u32, u32)>,
    behind: Vec<(u32, Both<i128>)>,
}

/// The last step after one own action: for each observation a row for each last action, with what it pays for each aim, times the probability of the
/// observation. A row that is nowhere above another one is left out.
struct Ends {
    /// Where the rows of each observation end.
    until: Vec<usize>,
    near: Vec<f64>,
    /// Only where whole numbers were asked for.
    whole: Vec<i128>,
}

/// What plans can return at most with some steps to go: by aim and first action, up to the slack.
#[derive(Clone)]
struct Promise {
    by_aim: Vec<f64>,
    /// The aims for which this is what a model with this aim alone gets, unless another action is ahead by more than `wide`.
    known: u32,
}

/// A belief over the states with the first aim.
struct Belief {
    /// Masses without a common divisor, by state, and their sum.
    masses: Rc<[(u32, i128)]>,
    total: f64,
    known: Option<Box<Known>>,
}

/// What is known about a belief.
#[derive(Default)]
struct Known {
    /// By own action; `ends` in doubles and then in whole numbers.
    steps: Vec<Option<Rc<Step>>>,
    ends: Vec<Option<Rc<Ends>>>,
    /// By steps to go. With one step to go it is the reward itself.
    promises: Vec<Option<Rc<Promise>>>,
}

/// Weights of the aims: whole numbers that are not all even, as doubles a list that adds up to 1; and how often they have been halved.
#[derive(Clone)]
struct Point {
    weights: Vec<Both<Whole>>,
    two: u32,
}

impl Point {
    fn new(weights: Vec<Whole>) -> Result<Point, NoAnswer> {
        let two = weights.iter().filter(|w| **w != Whole::ZERO).map(|w| w.even()).min().ok_or(NoAnswer("no weight"))?;
        let size: f64 = weights.iter().map(|w| w.float()).sum();
        Ok(Point { weights: weights.iter().map(|w| Both { whole: w.halved(two), near: w.float() / size }).collect(), two })
    }

    /// If it has weight for one aim only: which.
    fn alone(&self) -> Option<usize> {
        let k = self.weights.iter().position(|w| w.near != 0.0)?;
        self.weights[k + 1..].iter().all(|w| w.whole == Whole::ZERO).then_some(k)
    }

    /// So much of each of these points together.
    fn mixed(parts: &[(&Point, Whole)]) -> Result<Point, NoAnswer> {
        let weight = |k: usize| parts.iter().try_fold(Whole::ZERO, |sum, (x, by)| Ok(sum.plus(x.weights[k].whole.doubled(x.two)?.times(*by)?)));
        Point::new((0..parts[0].0.weights.len()).map(weight).collect::<Result<_, _>>()?)
    }
}

/// The numbers in which returns are worked out: whole ones, or doubles.
trait Number: Copy + 'static {
    const WHOLE: bool;
    const ZERO: Self;
    fn of(x: &Both<i128>) -> Self;
    fn weight(x: &Both<Whole>) -> Self;
    fn plus(self, y: Self) -> Self;
    fn minus(self, y: Self) -> Self;
    fn less(self, y: Self) -> bool;
    fn times(self, y: Self) -> Result<Self, NoAnswer>;
    /// A reward with so many steps to go, and what comes later.
    fn then(self, later: Self, r: usize) -> Result<Self, NoAnswer>;
    /// As a return, where `unit` is one of 1 for whole numbers.
    fn level(self, unit: f64) -> f64;
    /// A return in doubles; no whole number comes from one, so it is 0 there.
    fn returned(x: f64) -> Self;
    /// What is behind a point.
    fn look(exact: &mut Exact, belief: u32, x: &Point) -> Result<Look<Self>, NoAnswer>;
    /// The reward of an own action for one aim after the other.
    fn rewards(exact: &mut Exact, belief: u32, a: usize, each: impl FnMut(usize, Self) -> Result<(), NoAnswer>) -> Result<(), NoAnswer>;
    /// One of the numbers of `Ends`.
    fn end(ends: &Ends, k: usize) -> Self;
    fn kept(exact: &mut Exact) -> &mut FxHashMap<(u32, Vec<Whole>), Rc<Spot<Self>>>;
}

impl Number for f64 {
    const WHOLE: bool = false;
    const ZERO: f64 = 0.0;
    fn of(x: &Both<i128>) -> f64 {
        x.near
    }
    fn weight(x: &Both<Whole>) -> f64 {
        x.near
    }
    fn plus(self, y: f64) -> f64 {
        self + y
    }
    fn minus(self, y: f64) -> f64 {
        self - y
    }
    fn less(self, y: f64) -> bool {
        self < y
    }
    fn times(self, y: f64) -> Result<f64, NoAnswer> {
        Ok(self * y)
    }
    fn then(self, later: f64, _: usize) -> Result<f64, NoAnswer> {
        Ok(self + later * (GAMMA.0 as f64 / GAMMA.1 as f64))
    }
    fn level(self, _: f64) -> f64 {
        self
    }
    fn returned(x: f64) -> f64 {
        x
    }
    fn look(exact: &mut Exact, belief: u32, x: &Point) -> Result<Look<f64>, NoAnswer> {
        let mut look = Look::new();
        exact.search::<f64>(belief, exact.horizon, x, None, &mut look)?;
        Ok(look)
    }
    fn rewards(exact: &mut Exact, belief: u32, a: usize, mut each: impl FnMut(usize, f64) -> Result<(), NoAnswer>) -> Result<(), NoAnswer> {
        let (n, known) = (exact.side.n, exact.promise(belief, 1));
        known.by_aim[a..].iter().step_by(n).enumerate().try_for_each(|(k, &reward)| each(k, reward))
    }
    fn end(ends: &Ends, k: usize) -> f64 {
        ends.near[k]
    }
    fn kept(exact: &mut Exact) -> &mut FxHashMap<(u32, Vec<Whole>), Rc<Spot<f64>>> {
        &mut exact.near
    }
}

impl Number for Whole {
    const WHOLE: bool = true;
    const ZERO: Whole = Whole::ZERO;
    fn of(x: &Both<i128>) -> Whole {
        Whole::of(x.whole)
    }
    fn weight(x: &Both<Whole>) -> Whole {
        x.whole
    }
    fn plus(self, y: Whole) -> Whole {
        Whole::plus(self, y)
    }
    fn minus(self, y: Whole) -> Whole {
        Whole::minus(self, y)
    }
    fn less(self, y: Whole) -> bool {
        Whole::less(self, y)
    }
    fn times(self, y: Whole) -> Result<Whole, NoAnswer> {
        Whole::times(self, y)
    }
    fn then(self, later: Whole, r: usize) -> Result<Whole, NoAnswer> {
        let now = (1..r).try_fold(self, |now, _| Whole::times(now, Whole::of((PARTS * GAMMA.1) as i128)))?;
        Ok(Whole::plus(now, Whole::times(later, Whole::of(GAMMA.0 as i128))?))
    }
    fn level(self, unit: f64) -> f64 {
        self.float() * unit
    }
    fn returned(_: f64) -> Whole {
        Whole::ZERO
    }
    fn look(exact: &mut Exact, belief: u32, x: &Point) -> Result<Look<Whole>, NoAnswer> {
        let (mut guide, mut look) = (f64::look(exact, belief, x)?, Look::new());
        exact.keep(belief, x, &mut guide)?;
        exact.search(belief, exact.horizon, x, Some(&mut guide), &mut look)?;
        Ok(look)
    }
    fn rewards(exact: &mut Exact, belief: u32, a: usize, mut each: impl FnMut(usize, Whole) -> Result<(), NoAnswer>) -> Result<(), NoAnswer> {
        let support = exact.support(belief)?;
        exact.count(true, support.len() * exact.aims);
        for k in 0..exact.aims {
            let mut sum = 0;
            for &(s, w) in support.iter() {
                sum += product(w, exact.rewards(s)?[a * exact.aims + k])?;
            }
            each(k, Whole::of(sum))?;
        }
        Ok(())
    }
    fn end(ends: &Ends, k: usize) -> Whole {
        Whole::of(ends.whole[k])
    }
    fn kept(exact: &mut Exact) -> &mut FxHashMap<(u32, Vec<Whole>), Rc<Spot<Whole>>> {
        &mut exact.whole
    }
}

/// What the first actions return behind a point: a row for each belief with some steps to go.
struct Look<N> {
    rows: FxHashMap<(u32, usize), usize>,
    /// By row and action. None: another action is ahead by more than `wide`, but for the slack.
    values: Vec<Option<N>>,
    /// As returns: what they are, or no less than that, up to the slack.
    above: Vec<f64>,
    /// By row the best value, and an action that has it.
    best: Vec<(N, usize)>,
}

impl<N: Number> Look<N> {
    fn new() -> Look<N> {
        Look { rows: FxHashMap::default(), values: Vec::new(), above: Vec::new(), best: Vec::new() }
    }
}

/// What is known at a point: the row of its belief with all steps to go.
struct Spot<N> {
    values: Vec<Option<N>>,
    above: Vec<f64>,
    best: N,
    /// What `Number::level` takes.
    unit: f64,
    /// By first action, for those that are behind by no more than `wide`: what a best plan returns for each aim alone. The first one is a best plan of all.
    plans: Vec<(usize, Vec<N>)>,
}

pub struct Exact {
    /// The program's tables and the ones asked here.
    here: Rc<dyn Physics>,
    there: Rc<dyn Physics>,
    side: Side,
    agent: usize,
    aims: usize,
    horizon: usize,
    discount: bool,
    largest: f64,
    /// What a first action has to be behind by so that it is left alone: far more than rounding, and more than a single model takes for equal.
    wide: f64,
    laws: FxHashMap<(u32, usize), Rc<Law>>,
    /// By state: for each own action the reward for each aim, the other agent acting at random.
    rewards: FxHashMap<u32, Rc<[i64]>>,
    beliefs: Vec<Belief>,
    /// How many numbers `Known` holds for all of them.
    held: usize,
    index: FxHashMap<Rc<[(u32, i128)]>, u32>,
    near: FxHashMap<(u32, Vec<Whole>), Rc<Spot<f64>>>,
    whole: FxHashMap<(u32, Vec<Whole>), Rc<Spot<Whole>>>,
    /// The largest number of terms in one sum.
    terms: usize,
    /// The products of whole numbers, and those of doubles outside the tables.
    pub products: u64,
    looked: Cell<u64>,
}

impl Exact {
    /// For an agent whose aims are the K of `aims.rs`, with states numbered as there.
    pub fn new(here: &Rc<dyn Physics>, agent: usize, gamma: f64, horizon: usize, largest: f64) -> Exact {
        let there = here.again();
        let mut side = Side::new(&there, agent, gamma, horizon);
        side.alike = aims::alike(&there);
        let aims = there.as_any().downcast_ref::<aims::Aims>().map_or(1, |x| x.count());
        Exact {
            here: here.clone(),
            there,
            side,
            agent,
            aims,
            horizon,
            discount: gamma == GAMMA.0 as f64 / GAMMA.1 as f64,
            largest,
            wide: 2f64.powi(-29) * largest,
            laws: Default::default(),
            rewards: Default::default(),
            beliefs: Vec::new(),
            held: 0,
            index: Default::default(),
            near: Default::default(),
            whole: Default::default(),
            terms: 0,
            products: 0,
            looked: Cell::new(0),
        }
    }

    /// The belief over the states with the first aim that a list of doubles stands for; the states as the program numbers them.
    pub fn first(&mut self, support: &[(u32, f64)]) -> Result<u32, NoAnswer> {
        if !self.discount {
            return Err(NoAnswer("another discount"));
        }
        let mut mass: Vec<(u32, i128)> = Vec::new();
        for &(s, p) in support {
            mass.push((self.side.onto(self.here.there(s, &*self.there)), parts(p, 0)? as i128));
        }
        if mass.iter().any(|x| x.1 < 0) || mass.iter().map(|x| x.1).sum::<i128>() != PARTS as i128 {
            return Err(NoAnswer("masses that are no belief"));
        }
        Ok(self.belief(mass).0)
    }

    /// The belief with these masses, and what they were divided by.
    fn belief(&mut self, mut mass: Vec<(u32, i128)>) -> (u32, i128) {
        mass.sort_unstable_by_key(|x| x.0);
        mass.dedup_by(|next, last| {
            let same = next.0 == last.0;
            if same {
                last.1 += next.1;
            }
            same
        });
        mass.retain(|x| x.1 != 0);
        let by = mass.iter().fold(0, |by, x| divisor(x.1, by));
        mass.iter_mut().for_each(|x| x.1 /= by);
        if let Some(&id) = self.index.get(&mass[..]) {
            return (id, by);
        }
        self.terms = self.terms.max(mass.len());
        let (id, masses) = (self.beliefs.len() as u32, Rc::<[(u32, i128)]>::from(mass));
        self.beliefs.push(Belief { total: masses.iter().map(|x| x.1 as f64).sum(), masses: masses.clone(), known: None });
        self.index.insert(masses, id);
        (id, by)
    }

    /// What the other agent's actions and the next states pay together. Like the laws it comes from the domain itself, not from the averages that the program
    /// works out.
    fn rewards(&mut self, s: u32) -> Result<Rc<[i64]>, NoAnswer> {
        if let Some(rewards) = self.rewards.get(&s) {
            return Ok(rewards.clone());
        }
        let (mut rewards, others) = (Vec::new(), self.side.others);
        for a in 0..self.side.n {
            for k in 0..self.aims {
                let mut sum = 0;
                for b in 0..others {
                    let law = self.there.transition(s + k as u32, self.joint(a, b));
                    let chances = chances(law.iter().map(|t| t.p), 0)?;
                    self.count(true, law.len());
                    for (t, p) in law.iter().zip(chances) {
                        sum += p as i128 * parts(t.r[self.agent], 0)? as i128;
                    }
                }
                rewards.push(divided(sum, PARTS as i128 * others as i128)?);
            }
        }
        let rewards = Rc::<[i64]>::from(rewards);
        self.rewards.insert(s, rewards.clone());
        Ok(rewards)
    }

    fn joint(&self, own: usize, other: usize) -> [usize; 2] {
        if self.agent == 0 { [own, other] } else { [other, own] }
    }

    fn law(&mut self, s: u32, a: usize) -> Result<Rc<Law>, NoAnswer> {
        if let Some(law) = self.laws.get(&(s, a)) {
            return Ok(law.clone());
        }
        let (mut rows, others, mut products) = (BTreeMap::<(u32, u32), i128>::new(), self.side.others, 0);
        for b in 0..others {
            let law = self.there.transition(s, self.joint(a, b));
            for (t, p) in law.iter().zip(chances(law.iter().map(|t| t.p), 0)?).filter(|x| x.1 != 0 && !self.there.terminal(x.0.to)) {
                let (to, seen) = (self.side.onto(t.to), self.there.observe(t.to, self.joint(a, b), self.agent));
                products += seen.len();
                for (x, q) in seen.iter().zip(chances(seen.iter().map(|x| x.1), UNITS)?) {
                    *rows.entry((x.0, to)).or_default() += p as i128 * q as i128;
                }
            }
        }
        let rows = rows.into_iter().map(|((o, t), w)| Ok((o, t, divided(w, PARTS as i128 * others as i128)?))).collect::<Result<Vec<_>, _>>()?;
        self.count(true, products);
        let law = Rc::new(Law { rows, ends: OnceCell::new() });
        self.laws.insert((s, a), law.clone());
        Ok(law)
    }

    /// `Law`, with its last part.
    fn law_with_ends(&mut self, s: u32, a: usize) -> Result<Rc<Law>, NoAnswer> {
        let law = self.law(s, a)?;
        if law.ends.get().is_none() {
            let mut ends = Vec::new();
            for group in law.rows.chunk_by(|x, y| x.0 == y.0) {
                let mut sums = vec![0i128; self.side.n * self.aims];
                self.count(true, group.len() * sums.len());
                for &(_, t, p) in group {
                    sums.iter_mut().zip(self.rewards(t)?.iter()).for_each(|(sum, &r)| *sum += p as i128 * r as i128);
                }
                let both = |x: i128| Ok(Both { whole: i64::try_from(x).map_err(|_| TOO_LONG)?, near: x as f64 / (PARTS as f64 * PARTS as f64) });
                ends.push((group[0].0, sums.into_iter().map(both).collect::<Result<_, _>>()?));
            }
            law.ends.get_or_init(|| ends);
        }
        Ok(law)
    }

    fn step(&mut self, belief: u32, a: usize) -> Result<Rc<Step>, NoAnswer> {
        if let Some(Some(step)) = self.known(belief).steps.get(a) {
            return Ok(step.clone());
        }
        let mut flat = Vec::new();
        for &(s, w) in self.support(belief)?.iter() {
            let law = self.law(s, a)?;
            for &(o, t, p) in &law.rows {
                flat.push((o, t, product(w, p)?));
            }
            self.products += law.rows.len() as u64;
        }
        flat.sort_unstable_by_key(|x| x.0);
        let (mut after, mut behind): (Vec<(u32, u32)>, Vec<(u32, i128)>) = Default::default();
        for group in flat.chunk_by(|x, y| x.0 == y.0) {
            // The masses of the next belief are whole numbers without a common divisor, and this is what they were divided by.
            let (next, by) = self.belief(group.iter().map(|x| (x.1, x.2)).collect());
            after.push((group[0].0, next));
            match behind.iter_mut().find(|x| x.0 == next) {
                Some(x) => x.1 += by,
                None => behind.push((next, by)),
            }
        }
        let whole = PARTS as f64 * self.total(belief);
        let behind = behind.into_iter().map(|(next, by)| (next, Both { whole: by, near: by as f64 * self.total(next) / whole })).collect::<Vec<_>>();
        self.terms = self.terms.max(behind.len());
        let step = Rc::new(Step { after, behind });
        self.held += step.after.len() + 4 * step.behind.len();
        *slot(&mut self.known(belief).steps, a) = Some(step.clone());
        Ok(step)
    }

    /// The last step after an own action.
    fn ends(&mut self, belief: u32, a: usize, whole: bool) -> Result<Rc<Ends>, NoAnswer> {
        let (at, aims, size) = (if whole { self.side.n + a } else { a }, self.aims, self.side.n * self.aims);
        if let Some(Some(ends)) = self.known(belief).ends.get(at) {
            return Ok(ends.clone());
        }
        let (support, total) = (self.support(belief)?, self.total(belief));
        let (mut seen, mut near, mut sums) = (Vec::new(), Vec::<f64>::new(), Vec::<i128>::new());
        for &(s, w) in support.iter() {
            let (law, part) = (self.law_with_ends(s, a)?, w as f64 / total);
            let ends = law.ends.get().expect("just made");
            self.count(false, ends.len() * size);
            self.count(true, if whole { ends.len() * size } else { 0 });
            for (o, pays) in ends {
                let at = seen.iter().position(|x| x == o).unwrap_or_else(|| {
                    seen.push(*o);
                    near.resize(seen.len() * size, 0.0);
                    sums.resize(if whole { near.len() } else { 0 }, 0);
                    seen.len() - 1
                });
                near[at * size..][..size].iter_mut().zip(pays).for_each(|(sum, pay)| *sum += part * pay.near);
                if whole {
                    for (sum, pay) in sums[at * size..][..size].iter_mut().zip(pays) {
                        *sum += product(w, pay.whole)?;
                    }
                }
            }
        }
        self.terms = self.terms.max(support.len()).max(seen.len());
        let mut ends = Ends { until: Vec::with_capacity(seen.len()), near: Vec::new(), whole: Vec::new() };
        for from in (0..near.len()).step_by(size) {
            let row = |b: usize| from + b * aims..from + (b + 1) * aims;
            // Whether b is nowhere above c; of two that are the same the first one is kept.
            fn under<T: PartialOrd>(x: &[T], y: &[T], later: bool) -> bool {
                x.iter().zip(y).all(|(x, y)| x <= y) && (later || x != y)
            }
            let below = |b: usize, c: usize| if whole { under(&sums[row(b)], &sums[row(c)], c < b) } else { under(&near[row(b)], &near[row(c)], c < b) };
            for b in (0..self.side.n).filter(|&b| !(0..self.side.n).any(|c| c != b && below(b, c))) {
                ends.near.extend_from_slice(&near[row(b)]);
                ends.whole.extend_from_slice(if whole { &sums[row(b)] } else { &[] });
            }
            ends.until.push(ends.near.len() / aims);
        }
        self.held += ends.near.len() + 2 * ends.whole.len() + ends.until.len();
        let ends = Rc::new(ends);
        *slot(&mut self.known(belief).ends, at) = Some(ends.clone());
        Ok(ends)
    }

    /// The belief after an own action and an observation, as the program numbers it.
    pub fn after(&mut self, belief: u32, a: usize, o: u32) -> Result<u32, NoAnswer> {
        let o = self.there.obs_id(&self.here.obs_value(o));
        let step = self.step(belief, a)?;
        step.after.iter().find(|x| x.0 == o).map(|x| x.1).ok_or(NoAnswer("an observation that the belief holds impossible"))
    }

    /// Whether these are the observations that a belief holds possible after an own action, each of them once; as the program numbers them.
    pub fn sees(&mut self, belief: u32, a: usize, seen: &[u32]) -> Result<bool, NoAnswer> {
        let step = self.step(belief, a)?;
        let mut seen: Vec<u32> = seen.iter().map(|&o| self.there.obs_id(&self.here.obs_value(o))).collect();
        seen.sort_unstable();
        Ok(seen.iter().eq(step.after.iter().map(|x| &x.0)))
    }

    fn support(&self, belief: u32) -> Result<Rc<[(u32, i128)]>, NoAnswer> {
        let support = &self.beliefs[belief as usize].masses;
        if support.len() <= MANY { Ok(support.clone()) } else { Err(NoAnswer("a belief with too many states")) }
    }

    fn total(&self, belief: u32) -> f64 {
        self.beliefs[belief as usize].total
    }

    fn known(&mut self, belief: u32) -> &mut Known {
        self.beliefs[belief as usize].known.get_or_insert_default()
    }

    /// What the tables over states promise, unless something better is known.
    fn promise(&mut self, belief: u32, r: usize) -> Rc<Promise> {
        if let Some(Some(promise)) = self.known(belief).promises.get(r) {
            return promise.clone();
        }
        let (support, total, n) = (self.beliefs[belief as usize].masses.clone(), self.total(belief), self.side.n);
        let mut by_aim = vec![0.0; self.aims * n];
        for &(s, w) in support.iter() {
            for (k, row) in by_aim.chunks_exact_mut(n).enumerate() {
                let table = self.side.best(r, s + k as u32, true);
                row.iter_mut().zip(table.iter()).for_each(|(x, v)| *x += w as f64 / total * v);
            }
        }
        self.terms = self.terms.max(support.len());
        self.count(false, support.len() * by_aim.len());
        let promise = Rc::new(Promise { by_aim, known: 0 });
        self.held += promise.by_aim.len();
        *slot(&mut self.known(belief).promises, r) = Some(promise.clone());
        promise
    }

    fn count(&mut self, whole: bool, n: usize) {
        if whole {
            self.products += n as u64;
        } else {
            self.looked.set(self.looked.get() + n as u64);
        }
    }

    /// So far a number that is compared here can be from the return that it stands for, and a promise below what it promises. Rewards have two signs, so this is a
    /// return and no part of the number: with T terms in the largest sum over states, observations or next beliefs, K aims, H steps, and u = 2^-53 of the largest
    /// return,
    /// - what is worked out in doubles with r steps to go is off by e(r) <= e(r - 1) + (49 + 3 T + 2 K) u. A weight of an aim is off by (33 + K) u of itself, the
    ///   probability of a next belief by (2 T + 4) u, that of a state by (T + 2) u, a reward of the tables by 8 u; the rest are the products and sums of a step;
    /// - what a plan returns between the aims, and a row that is kept for one aim alone, by (34 + 2 K) u more;
    /// - a promise is made of upper ends of the tables over states, which lack at most 24 u for each step (`state_tables.rs`), and its sums take (38 + 2 T + 2 K) u;
    /// - a whole number as a return is off by (37 + H + T + K) u of itself.
    ///
    /// All of these are at most H (128 + 4 T + 4 K) u. An action or a row that is left alone because it seems to be behind by more than `wide` is behind by more than
    /// that less twice the slack, in whole numbers too: so it is not the best one, and since the slack is less than an eighth of `wide`, a single model does not take
    /// it for equally good. Without that, and with tables that were made from other numbers than fractions, there is no answer.
    fn slack(&self) -> Result<f64, NoAnswer> {
        if self.side.inputs.other.is_some() {
            return Err(NoAnswer("a table over states with numbers that are no fractions of a law"));
        }
        let slack = (self.horizon * (128 + 4 * self.terms + 4 * self.aims)) as f64 * HALF_UNIT * self.largest;
        if slack < self.wide / 8.0 { Ok(slack) } else { Err(NoAnswer("sums of too many terms")) }
    }

    /// The best return at a point with `r` steps to go; its row is in `look` then. An action is left alone if less is promised for it, by more than `wide`,
    /// than another one returns; and with a guide, which is the same in doubles, if that has left it alone, or says so. For one aim alone a row in doubles is
    /// kept: it promises more than the tables, and no plan does better between the aims, since returns are convex.
    fn search<N: Number>(&mut self, belief: u32, r: usize, x: &Point, mut guide: Option<&mut Look<f64>>, look: &mut Look<N>) -> Result<N, NoAnswer> {
        if let Some(&row) = look.rows.get(&(belief, r)) {
            return Ok(look.best[row].0);
        }
        let (n, at, mut left) = (self.side.n, look.values.len(), (1 << self.side.n) - 1);
        look.values.resize(at + n, None);
        look.best.push((N::ZERO, 0));
        look.rows.insert((belief, r), at / n);
        let (unit, mut known) = (self.unit::<N>(belief, r, x), false);
        if let Some(guide) = guide.as_deref_mut() {
            self.search::<f64>(belief, r, x, None, guide)?;
            let from = guide.rows[&(belief, r)] * n;
            look.above.extend_from_slice(&guide.above[from..from + n]);
            left = bits(left).filter(|&a| guide.values[from + a].is_some()).fold(0, |left, a| left | 1 << a);
        } else {
            let promise = self.promise(belief, r);
            look.above.extend((0..n).map(|a| x.weights.iter().zip(promise.by_aim.chunks_exact(n)).map(|(w, row)| w.near * row[a]).sum::<f64>()));
            self.count(false, self.aims * n);
            known = r == 1 || x.alone().is_some_and(|k| promise.known >> k & 1 == 1);
        }
        let mut best = None::<(N, usize)>;
        while left != 0 {
            let first = |x: usize, y: usize| if look.above[at + y] > look.above[at + x] { y } else { x };
            let a = bits(left).reduce(first).expect("an action");
            left &= !(1 << a);
            if best.is_some_and(|best| look.above[at + a] < best.0.level(unit) - self.wide) {
                break;
            }
            let value = if known && !N::WHOLE {
                N::returned(look.above[at + a])
            } else {
                let later = match r {
                    1 => N::ZERO,
                    2 => self.last::<N>(belief, a, x, |_, _| {})?,
                    _ => {
                        let (step, mut later) = (self.step(belief, a)?, N::ZERO);
                        for (next, by) in &step.behind {
                            later = later.plus(N::of(by).times(self.search(*next, r - 1, x, guide.as_deref_mut(), look)?)?);
                        }
                        self.count(N::WHOLE, step.behind.len());
                        later
                    }
                };
                let mut now = N::ZERO;
                N::rewards(self, belief, a, |k, reward| Ok(now = now.plus(N::weight(&x.weights[k]).times(reward)?)))?;
                self.count(N::WHOLE, self.aims + r);
                now.then(later, r)?
            };
            look.values[at + a] = Some(value);
            if !N::WHOLE {
                look.above[at + a] = value.level(unit);
            }
            if best.is_none_or(|best| value.minus(best.0).level(unit) > 0.0) {
                best = Some((value, a));
            }
        }
        if let Some(k) = x.alone().filter(|_| !N::WHOLE && !known) {
            let promise = Rc::make_mut(self.known(belief).promises[r].as_mut().expect("a promise"));
            promise.by_aim[k * n..][..n].copy_from_slice(&look.above[at..at + n]);
            promise.known |= 1 << k;
        }
        look.best[at / n] = best.expect("an action");
        Ok(look.best[at / n].0)
    }

    /// The last step after an own action: what it returns at a point if the best last action follows every observation. `each` is told what these actions pay
    /// for each aim.
    fn last<N: Number>(&mut self, belief: u32, a: usize, x: &Point, mut each: impl FnMut(usize, N)) -> Result<N, NoAnswer> {
        let (ends, aims) = (self.ends(belief, a, N::WHOLE)?, self.aims);
        let near = |row: usize| x.weights.iter().zip(&ends.near[row * aims..][..aims]).map(|(w, pay)| w.near * pay).sum::<f64>();
        let (mut value, mut from) = (N::ZERO, 0);
        for &until in &ends.until {
            let least = (from..until).map(near).fold(f64::NEG_INFINITY, max) - if N::WHOLE { self.wide } else { 0.0 };
            let mut best = None::<(N, usize)>;
            for row in (from..until).filter(|&row| near(row) >= least) {
                let returned = (0..aims).try_fold(N::ZERO, |sum, k| Ok(sum.plus(N::weight(&x.weights[k]).times(N::end(&ends, row * aims + k))?)))?;
                self.count(N::WHOLE, aims);
                if best.is_none_or(|best| best.0.less(returned)) {
                    best = Some((returned, row));
                }
            }
            let (returned, row) = best.expect("a last action");
            value = value.plus(returned);
            (0..aims).for_each(|k| each(k, N::end(&ends, row * aims + k)));
            from = until;
        }
        self.count(false, 2 * ends.near.len());
        Ok(value)
    }

    /// What a whole number with `r` steps to go has to be multiplied with to be a return.
    fn unit<N: Number>(&self, belief: u32, r: usize, x: &Point) -> f64 {
        if !N::WHOLE {
            return 1.0;
        }
        let (step, size) = ((PARTS * GAMMA.1) as f64, x.weights.iter().map(|w| w.whole.float()).sum::<f64>());
        1.0 / (PARTS as f64 * step.powi(r as i32 - 1)) / self.total(belief) / size
    }

    /// What the plan returns for each aim alone that begins with `a` and goes on with the actions that are best behind it at a point.
    fn plan<N: Number>(&mut self, belief: u32, r: usize, a: usize, x: &Point, look: &mut Look<N>, made: &mut FxHashMap<(u32, usize), Vec<N>>) -> Result<Vec<N>, NoAnswer> {
        let (mut reward, mut later) = (vec![N::ZERO; self.aims], vec![N::ZERO; self.aims]);
        N::rewards(self, belief, a, |k, x| Ok(reward[k] = x))?;
        if r == 2 {
            self.last::<N>(belief, a, x, |k, pay| later[k] = later[k].plus(pay))?;
        } else if r > 2 {
            for (next, by) in &self.step(belief, a)?.behind {
                let key = (*next, r - 1);
                if !made.contains_key(&key) {
                    // Behind a row that was kept nobody has looked yet.
                    self.search(*next, r - 1, x, None, look)?;
                    let plan = self.plan(*next, r - 1, look.best[look.rows[&key]].1, x, look, made)?;
                    made.insert(key, plan);
                }
                for (sum, x) in later.iter_mut().zip(&made[&key]) {
                    *sum = sum.plus(N::of(by).times(*x)?);
                }
                self.count(N::WHOLE, self.aims);
            }
        }
        self.count(N::WHOLE, self.aims * r);
        reward.into_iter().zip(later).map(|(reward, later)| reward.then(later, r)).collect()
    }

    /// Neighbors share their corners, so what is known at a point is kept.
    fn spot<N: Number>(&mut self, belief: u32, x: &Point) -> Result<Rc<Spot<N>>, NoAnswer> {
        if let Some(spot) = N::kept(self).get(&(belief, x.weights.iter().map(|w| w.whole).collect())) {
            return Ok(spot.clone());
        }
        if self.held > HELD {
            self.beliefs.iter_mut().for_each(|x| x.known = None);
            self.held = 0;
        }
        let mut look = N::look(self, belief, x)?;
        self.keep(belief, x, &mut look)
    }

    fn keep<N: Number>(&mut self, belief: u32, x: &Point, look: &mut Look<N>) -> Result<Rc<Spot<N>>, NoAnswer> {
        self.slack()?;
        let (r, mut made, mut plans) = (self.horizon, FxHashMap::default(), Vec::new());
        let (n, row, unit) = (self.side.n, look.rows[&(belief, r)], self.unit::<N>(belief, r, x));
        let (values, above, (best, action)) = (look.values[row * n..][..n].to_vec(), look.above[row * n..][..n].to_vec(), look.best[row]);
        for a in std::iter::once(action).chain((0..n).filter(|&a| a != action)) {
            if values[a].is_some_and(|value| best.minus(value).level(unit) <= self.wide) {
                plans.push((a, self.plan(belief, r, a, x, look, &mut made)?));
            }
        }
        let (spot, kept) = (Rc::new(Spot { values, above, best, unit, plans }), N::kept(self));
        if kept.len() >= KEPT {
            kept.clear();
        }
        kept.insert((belief, x.weights.iter().map(|w| w.whole).collect()), spot.clone());
        Ok(spot)
    }

    /// What a plan returns at a point.
    fn returned<N: Number>(&mut self, plan: &[N], x: &Point) -> Result<N, NoAnswer> {
        self.count(N::WHOLE, self.aims);
        plan.iter().zip(&x.weights).try_fold(N::ZERO, |sum, (v, w)| Ok(sum.plus(v.times(N::weight(w))?)))
    }

    /// If a plan is a best one at every one of these corners: the first actions that are the best ones at every inner point of their simplex. No other one is
    /// best at any.
    ///
    /// Let V(x) be the best return at the weights x. It is the largest of finitely many linear functions, one for each plan: so it is convex, and it grows in
    /// proportion with x. A plan that returns V at every corner returns the mixture of these values at every point of the simplex, and V is no more than this
    /// mixture. So the plan is a best one everywhere, and V is linear. If another plan is a best one at an inner point, it is linear, nowhere above V and level
    /// with V there. So it is level with V everywhere, also at the corners. So the first actions that are best at some inner point are those with a plan that
    /// is a best one at every corner. A known plan shows it, or the sum m of the corners: a plan returns at m the sum of what it returns at the corners, and
    /// that is the sum of V over the corners only if it is V at each.
    fn everywhere(&mut self, belief: u32, corners: &[Point]) -> Result<Option<u32>, NoAnswer> {
        let spots = corners.iter().map(|x| self.spot::<Whole>(belief, x)).collect::<Result<Vec<_>, _>>()?;
        let (mut set, mut open) = (0, 0);
        for a in (0..self.side.n).filter(|&a| spots.iter().all(|x| x.values[a] == Some(x.best))) {
            let mut found = false;
            for (_, plan) in spots.iter().flat_map(|x| &x.plans).filter(|x| x.0 == a) {
                found = true;
                for (x, spot) in corners.iter().zip(&spots) {
                    found = found && self.returned(plan, x)? == spot.best;
                }
                if found {
                    break;
                }
            }
            *(if found { &mut set } else { &mut open }) |= 1 << a;
        }
        if open != 0 {
            let top = corners.iter().zip(&spots).try_fold(Whole::ZERO, |sum, (x, spot)| Ok(sum.plus(spot.best.doubled(x.two)?)))?;
            let middle = self.middle_of(corners)?;
            let spot = self.spot::<Whole>(belief, &middle)?;
            for a in bits(open) {
                if let Some(value) = spot.values[a] {
                    set |= ((value.doubled(middle.two)? == top) as u32) << a;
                }
            }
        }
        Ok((set != 0).then_some(set))
    }

    /// Whether these first actions, and no others, are the best ones at every inner point of a simplex, but for a part of it that is at most the answer and
    /// `room`. None if this is not certain.
    ///
    /// Its corners are doubles, which lie a little beside the points they stand for. So the question is put for the corners as they are, and then for corners
    /// that are drawn in towards the middle, by a little and then by more: c + e m for the corner c, where m is the sum of the K corners. The simplex between
    /// these holds all but K (K - 1) e of the other one (`left_out`).
    pub fn settled(&mut self, belief: u32, corners: &[&[f64]], actions: u32, room: f64) -> Result<Option<f64>, NoAnswer> {
        let corners = points(corners)?;
        if let Some(set) = self.everywhere(belief, &corners)? {
            return Ok((set == actions).then_some(0.0));
        }
        let middle = self.middle_of(&corners)?;
        for by in (4..=40).rev().step_by(2) {
            let lost = left_out(corners.len(), 2f64.powi(-by));
            if lost > room {
                break;
            }
            let inner = corners.iter().map(|c| self.mixed(&[(c, Whole::of(1 << by)), (&middle, Whole::of(1))])).collect::<Result<Vec<_>, _>>()?;
            if let Some(set) = self.everywhere(belief, &inner)? {
                return Ok((set == actions).then_some(lost));
            }
        }
        Ok(None)
    }

    /// Whether these first actions are the best ones at no inner point of a simplex, but for a part of it that is at most the answer and `room`. None if this
    /// is not certain. In `doubles`, or in whole numbers.
    pub fn nowhere(&mut self, belief: u32, corners: &[&[f64]], actions: u32, room: f64, doubles: bool) -> Result<Option<f64>, NoAnswer> {
        let corners = points(corners)?;
        if doubles { self.nowhere_best::<f64>(belief, corners, actions, room) } else { self.nowhere_best::<Whole>(belief, corners, actions, room) }
    }

    /// An action is best at no inner point if some plan returns at least as much as all plans that begin with it at every corner, and more at one: its return
    /// is linear and theirs is convex, so it is ahead at every inner point. Let it be ahead by g_c at the corner c, where g_c may be negative, and let G be
    /// their sum. Then it is ahead by at least G at the sum m of the corners, again since theirs is convex. So it is ahead by at least g_c + e G at c + e m: if
    /// G > 0, then e = max(- g_c) / G is enough, and the corners at which it is behind are drawn in by it as in `settled`. Tried are the plans that are best at
    /// a corner, or nearly so. If none will do, the simplex is cut where two of them change places, and each piece is asked for itself.
    fn nowhere_best<N: Number>(&mut self, belief: u32, corners: Vec<Point>, actions: u32, room: f64) -> Result<Option<f64>, NoAnswer> {
        let (mut lost, mut todo) = (0.0, vec![(corners, actions, 1.0)]);
        for _ in 0..PIECES {
            let Some((corners, mut left, share)) = todo.pop() else { return Ok(Some(lost)) };
            let spots = corners.iter().map(|x| self.spot::<N>(belief, x)).collect::<Result<Vec<_>, _>>()?;
            for (_, plan) in spots.iter().flat_map(|x| &x.plans) {
                if left == 0 {
                    break;
                }
                let returned = corners.iter().map(|x| self.returned(plan, x)).collect::<Result<Vec<N>, _>>()?;
                for a in bits(left) {
                    let (mut least, mut all) = (f64::INFINITY, 0.0);
                    for (&returned, spot) in returned.iter().zip(&spots) {
                        let ahead = self.ahead(returned, spot, a)?;
                        (least, all) = (min(least, ahead), all + ahead);
                    }
                    let part = if least < 0.0 { share * left_out(corners.len(), -least / all) } else { 0.0 };
                    if all > 0.0 && lost + part <= room {
                        lost += part;
                        left &= !(1 << a);
                    }
                }
            }
            if left == 0 {
                continue;
            }
            let Some((one, other, weight)) = self.where_to_cut(&corners, &spots)? else { return Ok(None) };
            let whole = 1i128 << CUT_BY;
            let new = self.mixed(&[(&corners[one], Whole::of(weight)), (&corners[other], Whole::of(whole - weight))])?;
            for (gone, part) in [(one, weight), (other, whole - weight)] {
                let mut piece = corners.clone();
                piece.iter_mut().for_each(|x| x.two += CUT_BY);
                piece[gone] = new.clone();
                todo.push((piece, left, share * part as f64 / whole as f64));
            }
        }
        Ok(None)
    }

    /// So much of each of these points together.
    fn mixed(&mut self, parts: &[(&Point, Whole)]) -> Result<Point, NoAnswer> {
        self.count(true, parts.len() * self.aims);
        Point::mixed(parts)
    }

    /// The sum of the corners.
    fn middle_of(&mut self, corners: &[Point]) -> Result<Point, NoAnswer> {
        self.mixed(&corners.iter().map(|x| (x, Whole::of(1))).collect::<Vec<_>>())
    }

    /// A plan returns so much at a corner. By how much it is ahead there, at least, of all plans that begin with `a`, as a return.
    fn ahead<N: Number>(&mut self, returned: N, spot: &Spot<N>, a: usize) -> Result<f64, NoAnswer> {
        match spot.values[a] {
            Some(value) if N::WHOLE => Ok(returned.minus(value).level(spot.unit)),
            _ => Ok(returned.level(spot.unit) - spot.above[a] - 2.0 * self.slack()?),
        }
    }

    /// The edge on which the best return is the furthest below its mixture, as far as the plans at the two ends tell, and the weight of its first end where
    /// these two are level.
    fn where_to_cut<N: Number>(&mut self, corners: &[Point], spots: &[Rc<Spot<N>>]) -> Result<Option<(usize, usize, i128)>, NoAnswer> {
        let (mut found, mut most) = (None, 0.0);
        for other in 1..spots.len() {
            for one in 0..other {
                let mut behind = |plan: usize, end: usize| {
                    let returned = self.returned(&spots[plan].plans[0].1, &corners[end])?;
                    Ok(spots[end].best.minus(returned).level(spots[end].unit))
                };
                let (x, y) = (behind(other, one)?, behind(one, other)?);
                if x > 0.0 && y > 0.0 && x / (x + y) * y > most {
                    most = x / (x + y) * y;
                    let whole = (1i64 << CUT_BY) as f64;
                    found = Some((one, other, (y / (x + y) * whole).clamp(1.0, whole - 1.0) as i128));
                }
            }
        }
        Ok(found)
    }

    /// The first actions that a single model with these weights takes for equally good: those that return at least V - max(1, |V|) / TIE.
    pub fn of_one(&mut self, belief: u32, weights: &[f64]) -> Result<u32, NoAnswer> {
        let point = points(&[weights])?.remove(0);
        let spot = self.spot::<Whole>(belief, &point)?;
        let sum = |all: &mut dyn Iterator<Item = Whole>| all.fold(Whole::ZERO, |sum, x| sum.plus(x));
        // The whole number for a return of 1.
        let one = sum(&mut self.support(belief)?.iter().map(|x| Whole::of(x.1))).times(sum(&mut point.weights.iter().map(|w| w.whole)))?;
        let one = (1..self.horizon).try_fold(one.times(Whole::of(PARTS as i128))?, |one, _| one.times(Whole::of((PARTS * GAMMA.1) as i128)))?;
        self.count(true, 1 + self.horizon + self.side.n);
        let room = if one.less(spot.best.size()) { spot.best.size() } else { one };
        let mut found = 0;
        // What has no value is behind by more than all this.
        for (a, value) in spot.values.iter().enumerate().filter_map(|(a, value)| value.map(|value| (a, value))) {
            found |= (!room.less(spot.best.minus(value).times(Whole::of(TIE as i128))?) as u32) << a;
        }
        Ok(found)
    }

    /// Whether these own actions do the same in a state, digit by digit, whatever the other agent does: rewards, next states, observations.
    pub fn one_law(&mut self, s: u32, actions: u32) -> bool {
        let (s, agent, there) = (self.here.there(s, &*self.there), self.agent, self.there.clone());
        let mut of = |a: usize, b: usize| {
            let joint = if agent == 0 { [a, b] } else { [b, a] };
            let mut next = Vec::new();
            for t in there.transition(s, joint).iter().filter(|t| t.p != 0.0) {
                let seen = if there.terminal(t.to) { Vec::new() } else { there.observe(t.to, joint, agent).iter().map(|x| (x.0, x.1.to_bits())).collect() };
                next.push((self.side.onto(t.to), t.p.to_bits(), t.r[agent].to_bits(), seen));
            }
            next.iter_mut().for_each(|x| x.3.sort_unstable());
            next.sort();
            next
        };
        let first = actions.trailing_zeros() as usize;
        bits(actions).all(|a| (0..there.n_actions(1 - agent)).all(|b| a == first || of(a, b) == of(first, b)))
    }

    /// What its tables over states took and the numbers that they were made from, what was looked at in doubles, and `chance`.
    pub fn doubles(&self) -> u64 {
        self.side.table_counts() + self.side.inputs.read + self.side.pairs.read + self.looked.get()
    }

    /// The largest probability of what agent i has done and seen, from these states on, whatever the other agent did, rounded up; the numbers as the program has
    /// them. If some of them are no law, nothing is known but that it is at most 1.
    pub fn chance(&self, start: &[(u32, f64)], steps: &[(usize, u32)]) -> f64 {
        let seen: Vec<(usize, u32)> = steps.iter().map(|&(a, o)| (a, self.there.obs_id(&self.here.obs_value(o)))).collect();
        let (mut known, mut inputs) = (FxHashMap::default(), Inputs::default());
        let chance = above(start.iter().map(|&(s, w)| times(w * UP, self.chance_from(self.here.there(s, &*self.there), &seen, &mut known, &mut inputs))));
        self.looked.set(self.looked.get() + inputs.read);
        // Laws whose sums are not quite 1 stand for those in proportion with them.
        if inputs.wrong.is_none() { min(1.0, times(chance, 1.0 + 8.0 * (steps.len() + 1) as f64 * inputs.off)) } else { 1.0 }
    }

    fn chance_from(&self, s: u32, steps: &[(usize, u32)], known: &mut FxHashMap<(u32, usize), f64>, inputs: &mut Inputs) -> f64 {
        let Some((&(a, o), later)) = steps.split_first() else { return 1.0 };
        if let Some(&chance) = known.get(&(s, steps.len())) {
            return chance;
        }
        let mut most = 0.0;
        for b in 0..self.there.n_actions(1) {
            let law = self.there.transition(s, [a, b]);
            inputs.moves(&law, 0);
            let one = |t: &crate::physics::Trans| {
                let law = self.there.observe(t.to, [a, b], 0);
                inputs.signals(&law);
                let seen = above(law.iter().filter(|x| x.0 == o).map(|x| x.1));
                if seen > 0.0 { times(t.p * seen * UP, self.chance_from(t.to, later, known, inputs)) } else { 0.0 }
            };
            most = max(most, above(law.iter().filter(|t| t.p > 0.0 && !self.there.terminal(t.to)).map(one)));
        }
        known.insert((s, steps.len()), most);
        most
    }
}

/// A product of a mass. It has at most 117 bits, so that `MANY` of them can still be added up.
fn product(mass: i128, by: i64) -> Result<i128, NoAnswer> {
    if mass.unsigned_abs().leading_zeros() + by.unsigned_abs().leading_zeros() >= 75 { Ok(mass * by as i128) } else { Err(TOO_LONG) }
}

/// The part of a simplex, at most, that lies outside if its k corners c, or some of them, are moved to c + e m, where m is the sum of all: if all are moved, 1
/// - (1 + k e)^(1 - k) of it, for corners whose weights add up to 1. The room of 0.001 is for corners that do so up to 1e-9 (`points`), and for the rounding of `e`
/// and of the sums of such parts.
fn left_out(k: usize, e: f64) -> f64 {
    min(1.0, 1.001 * (k * (k - 1)) as f64 * e)
}

/// Weights that are doubles, as whole numbers with one factor for all corners.
fn points(corners: &[&[f64]]) -> Result<Vec<Point>, NoAnswer> {
    // Every double is a whole number of 53 bits times a power of two.
    let split = |x: f64| {
        let bits = x.to_bits();
        let (sign, power, digits) = (bits >> 63, (bits >> 52 & 0x7ff) as i32, bits & ((1 << 52) - 1));
        if x == 0.0 {
            Ok((0, 0))
        } else if sign == 1 || power == 0 || power == 0x7ff {
            Err(NoAnswer("a weight is no positive number"))
        } else {
            Ok(((digits | 1 << 52) as i128, power - 1075))
        }
    };
    let all: Vec<Vec<(i128, i32)>> = corners.iter().map(|c| c.iter().map(|&x| split(x)).collect()).collect::<Result<_, _>>()?;
    if corners.iter().any(|c| (c.iter().sum::<f64>() - 1.0).abs() > 1e-9) {
        return Err(NoAnswer("weights that do not add up to 1"));
    }
    let least = all.iter().flatten().filter(|x| x.0 != 0).map(|x| x.1).min().ok_or(NoAnswer("no weight"))?;
    let whole = |&(digits, power): &(i128, i32)| if digits == 0 { Ok(Whole::ZERO) } else { Whole::of(digits).doubled((power - least) as u32) };
    all.iter().map(|c| Point::new(c.iter().map(whole).collect::<Result<_, _>>()?)).collect()
}
