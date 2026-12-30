//! Cells: parts of the other agent's possible minds that hold infinitely many models of level 1.
//!
//! An agent may believe in a density over the beliefs of the other one. Here the other agent's belief is a mixture of K given beliefs, and
//! every mixture is equally likely, whatever the physical state. After a history of its own the model with mixture x believes
//! `sum_k x_k n_k b_k / sum_k x_k n_k`, where b_k is what the k-th given belief has become and n_k how likely the history was under it. So a
//! simplex of mixtures is a simplex of beliefs after every history, and its K corners say enough about it.
//!
//! In its belief the value of a first action is convex, and what a plan returns is linear. So with upper values and plans at the corners (they
//! come from single beliefs at which the other agent's problem was solved, `floor/shared.rs`):
//! - an action is out if one plan returns more than its upper value at every corner;
//! - an action is best everywhere if a plan that begins with it reaches the largest upper value at every corner;
//! - a simplex is closed if one action is left, or if all that are left are best everywhere.
//!
//! An open simplex is cut where a plan leaves the upper values of all other actions behind, so that a part of it is closed, or where two plans
//! meet, which costs no solution. After every history the closed simplices with the same actions form one cell, which acts and moves on like
//! one model, and the open ones with the same possible actions another, which is one open item for the search over histories. A cut divides the
//! mass as it divides the volume, for every physical state alike, since the chance of an observation of the other agent does not depend on what
//! it believes.
//!
//! Where is the problem to be solved next? Many cells lie between the same beliefs b_k, so a solution at the corner of one may say little about
//! the others. The beliefs between the b_k are a chart that all of them share. It is solved at its corners first, then where the best plans of
//! two corners meet, and there it is divided into tiles (`Minds::telling`). Everything is known at the corners of tiles alone. A tile keeps the
//! plans that no other one leads all over it, its parts inherit them, and a corner of a cell reads its values from the tile that holds it. So a
//! cell inside a tile where one action is best needs no work, and a cell is looked at again only when it is its turn and one of its tiles has
//! changed.
//!
//! A density gives no weight to the models for which two actions tie by chance, so here an action is best only if no other is better: the
//! tolerance for ties of the single models plays no part. Rounding does: an action that is behind at one corner, and level with the best up to
//! rounding at another, may still be best near the second one. So a sliver around it is cut off, which stays open.

use std::cell::{Ref, RefCell};
use std::collections::BTreeSet;
use std::rc::Rc;

use rustc_hash::FxHashMap;

mod certificate;
pub(super) mod exact;
mod fronts;
mod regions;

use super::floor::normalized;
use exact::Exact;
use fronts::{Front, Fronts};
use regions::Ledger;
use super::{bits, quantized, undecided, Item, Kind, Minds, Verdict, SAME};
use crate::belief::Error;
use crate::num::{argmax, argmin, max, min};

/// The belief behind an impossible history.
pub const NONE: u32 = u32::MAX;
/// A simplex below this part of all mixtures is not cut any more and nothing is solved for it: it stays open. The second value holds for the
/// control that closes every cell where it is met.
const SMALL: [f64; 2] = [1e-8, 1e-7];
/// While something can be learned at a corner, a free cut has to close about this part of the simplex.
const WORTH: f64 = 0.2;
/// How many of the beliefs that were solved last are asked at the corners of a new chart. The others are asked when it is the turn of a cell there.
const FIRST: usize = 16;

/// A mixture of the given beliefs, by their parts.
pub type Place = Rc<[f64]>;

/// What the given beliefs have become after a history of the other agent (beliefs of the shared graph; NONE if it was impossible), and how
/// likely it was under each, up to one factor.
pub type Given = Rc<[(u32, f64)]>;

/// The models with one mixture, after one history.
#[derive(Debug)]
pub struct Corner {
    /// The mixture that they began with.
    pub place: Place,
    /// How likely the history was under it, up to the factor of the given beliefs; 0 if they have met an observation that they hold impossible.
    pub weight: f64,
    spot: RefCell<Spot>,
}

/// Where the belief of these models lies on the chart, and what is known there: it follows from the corners of the tile around it.
#[derive(Debug)]
struct Spot {
    /// The parts of the given beliefs in it.
    position: Place,
    tile: usize,
    /// The parts of the corners of the tile in it.
    parts: Vec<f64>,
    /// How far off a mixture of values may be; NaN until it is worked out for these parts.
    slip: f64,
    /// `Tile::changed` when what follows was read; 0 if it was not.
    seen: u64,
    /// By first action the smallest upper value so far; the first plan with the largest return, and this return.
    up: Vec<f64>,
    best: usize,
    reach: f64,
    /// With `Config::at_once`: the return of every plan of the front.
    values: Vec<f64>,
}

/// All models between some corners.
#[derive(Clone, Debug)]
pub struct Simplex {
    pub corners: Vec<Rc<Corner>>,
    /// Its part of all mixtures.
    pub volume: f64,
    /// The first actions that may be best somewhere inside.
    pub possible: u32,
    /// Those that a certificate leaves (`certificate.rs`): `possible` is a proposal until it is this set.
    pub sure: u32,
    /// The corner with the most room between upper values and plans; None if there is no room at any.
    ask: Option<usize>,
    /// When it was looked at last (`Cells::now`).
    seen: u64,
}

struct Cell {
    simplices: Vec<Simplex>,
    given: Given,
    /// What `given` is in whole numbers (`certificate.rs`), and what the cell was made from, if it is no part of another one (`regions.rs`).
    exact: Option<u32>,
    made: Option<Rc<Made>>,
    chart: usize,
    /// When it was judged (`Cells::now`), and the tiles in which its corners lay then.
    judged: u64,
    tiles: Vec<usize>,
    /// Not to be worked on: all simplices are too small to be cut, or rounding alone keeps it open, or a certificate that is not given.
    small: bool,
    /// How often it is the part of a part.
    deep: usize,
}

/// A part of the beliefs between given ones: a simplex of a chart.
struct Tile {
    /// By corner: the belief, and its place among the beliefs of the chart.
    corners: Vec<(u32, Place)>,
    /// Its part of the chart.
    volume: f64,
    /// Where it was cut: the parts of its corners in the new one, and for each corner that has a part the tile in which the new one takes its
    /// place.
    cut: Option<(Vec<f64>, Vec<usize>)>,
    /// How many of `Cells::plans` were offered to it, and how many beliefs were solved when all of them were asked last.
    asked: usize,
    solved: usize,
    /// Is the other agent's value known all over the tile? Then nothing more is to be learned.
    known: bool,
    /// The plans that may be the best somewhere in it: no other one leads them all over it. In a known tile one for each first action that is
    /// best there.
    plans: Vec<Plan>,
    /// The names of the plans of a known tile; else of the best at each corner.
    lead: Vec<usize>,
    /// The first actions that may be best somewhere in it.
    possible: u32,
    /// When any of this, or an upper value at a corner, changed last (`Cells::now`); 0 if it was not put together yet.
    changed: u64,
}

/// A plan at a tile: its place in `Cells::plans`, its first action, and its returns at the corners.
#[derive(Clone, Debug)]
struct Plan {
    name: usize,
    first: usize,
    returns: Box<[f64]>,
}

/// What is known at one belief, the corner of a tile.
struct Known {
    /// By first action: the value of the table over states, and the smallest upper value so far.
    table: Box<[f64]>,
    up: Box<[f64]>,
    /// By plan of `Cells::plans`: its return, NaN where nobody has asked.
    returns: Vec<f64>,
    /// How many solved beliefs have been asked for upper values; nobody needs to be asked once the problem was solved here.
    asked: usize,
    solved: bool,
    /// When an upper value changed last (`Cells::now`).
    changed: u64,
}

impl Known {
    fn top(&self) -> f64 {
        self.up.iter().copied().fold(f64::NEG_INFINITY, max)
    }
}

/// After one own action: (own observation, its probability, the belief behind it), sorted by observation.
type After = Rc<[(u32, f64, u32)]>;

#[derive(Default)]
pub struct Cells {
    /// By `Kind::Cell`.
    cells: Vec<Cell>,
    /// By chart: its tiles. The first one is all of it.
    charts: Vec<Vec<Tile>>,
    /// The chart of the given beliefs.
    chart_of: FxHashMap<Box<[u32]>, usize>,
    known: FxHashMap<u32, Known>,
    /// The plans that are asked, by the solved belief that they come from and their first action. The first ones repeat an action to the end. Of a
    /// solved belief's plans those are asked that return more there than all others with the same first action.
    plans: Vec<(Option<usize>, usize)>,
    /// How often something that is known has changed.
    now: u64,
    after: FxHashMap<(u32, usize), After>,
    /// Items by the numbers that make them.
    index: FxHashMap<Box<[u64]>, Vec<Rc<Made>>>,
    /// With the first question for it: the problem in whole numbers.
    pub exact: Option<Box<Exact>>,
    /// What the present judgment has done so far.
    ledger: Ledger,
    /// The beliefs of single models that stand for all models of a cell.
    merged: BTreeSet<u32>,
    /// The items that stand for many others where one step is left, by the state of the open ones and the possible actions (`tree/last.rs`).
    pub sets: FxHashMap<(Option<u32>, u32), u32>,
    /// With `Config::at_once`: what was worked out for all weights, and by chart its front and when it was made (`now`).
    pub fronts: Fronts,
    fronted: FxHashMap<usize, (Rc<Front>, u64)>,
    /// Cells that were closed, and simplices that were cut.
    pub closed: u64,
    pub cuts: u64,
}

/// What a cell was made from: the likelihoods of the given beliefs and the places of its corners, the volumes of its simplices, its belief in whole numbers.
struct Made {
    given: Given,
    numbers: Vec<f64>,
    volumes: Vec<f64>,
    exact: Option<u32>,
    item: u32,
}

/// What becomes of a simplex.
#[derive(Clone, Copy, PartialEq)]
enum Mark {
    Open,
    Closed,
    /// The certificate for what the doubles say about it is not given. It stays open as it was, and nobody works on it any more.
    Refused,
}

/// What a simplex needs next.
enum Next {
    /// Nothing: the same actions are best everywhere.
    Closed,
    /// A solution.
    Open,
    /// A cut at this mixture of the beliefs at its corners.
    Cut(Vec<f64>),
}

impl Tile {
    fn new(corners: Vec<(u32, Place)>, volume: f64) -> Tile {
        Tile { corners, volume, cut: None, asked: 0, solved: 0, known: false, plans: Vec::new(), lead: Vec::new(), possible: u32::MAX, changed: 0 }
    }
}

/// The k-th of so many given beliefs itself.
pub fn vertex(count: usize, k: usize) -> Place {
    (0..count).map(|l| (k == l) as u8 as f64).collect()
}

impl Spot {
    /// To the tile that holds it. The new corner of a cut tile takes the place of the corner that has the smallest part here for its part there.
    /// How many products this took.
    fn descend(&mut self, tiles: &[Tile]) -> usize {
        let mut products = 0;
        while let Some((at, next)) = &tiles[self.tile].cut {
            let share = |k: usize| if at[k] > 0.0 { self.parts[k] / at[k] } else { f64::INFINITY };
            let k = argmin((0..at.len()).map(share)).unwrap();
            let whole = share(k);
            self.parts.iter_mut().zip(at).for_each(|(p, w)| *p = max(0.0, *p - whole * w));
            self.parts[k] = whole;
            (self.tile, self.slip, self.seen) = (next[k], f64::NAN, 0);
            // The divisions, the products, and what these are taken from.
            products += 3 * at.len();
        }
        products
    }

    /// How far the mixture of the tile's corners with these parts is from the belief: rounding may put it a little outside.
    fn off(&self, tile: &Tile) -> f64 {
        let at = |d: usize| tile.corners.iter().zip(&self.parts).map(|(c, p)| p * c.1[d]).sum::<f64>();
        self.position.iter().enumerate().map(|(d, x)| (at(d) - x).abs()).sum()
    }

    fn mixed(&self, values: impl Iterator<Item = f64>) -> f64 {
        self.parts.iter().zip(values).map(|(w, v)| w * v).sum()
    }
}

/// A plan joins those of a tile, by their returns at its corners, unless one of them leads it all over the tile; those that it leads are left out.
/// A plan with the same first action leads if it returns as much, another one only if it returns more by more than `near`: that several actions are
/// best everywhere is known from a plan for each. `reads` counts.
fn offer(plans: &mut Vec<Plan>, new: Plan, near: f64, reads: &mut u64) -> bool {
    let leads = |x: &Plan, y: &Plan| x.returns.iter().zip(y.returns.iter()).all(|(v, w)| if x.first == y.first { v >= w } else { v - w > near });
    let corners = new.returns.len() as u64;
    for old in plans.iter() {
        *reads += corners;
        if leads(old, &new) {
            return false;
        }
    }
    *reads += corners * plans.len() as u64;
    plans.retain(|old| !leads(&new, old));
    plans.push(new);
    true
}

/// Whether an upper value at one of these beliefs has changed since then.
fn newer(known: &FxHashMap<u32, Known>, corners: &[u32], since: u64) -> bool {
    corners.iter().any(|b| known[b].changed > since)
}

/// The point with the parts `at` of some corners, and the simplices into which it divides theirs: for each the corner whose place it takes,
/// and the part of the volume, which is the part of that corner in the point.
fn divide<'a>(corners: impl Iterator<Item = &'a Place> + Clone, at: &[f64]) -> (Place, Vec<(usize, f64)>) {
    let total: f64 = at.iter().sum();
    let part: Vec<f64> = at.iter().map(|x| x / total).collect();
    let length = corners.clone().next().map_or(0, |c| c.len());
    let point = (0..length).map(|d| corners.clone().zip(&part).map(|(c, p)| p * c[d]).sum()).collect();
    (point, part.into_iter().enumerate().filter(|x| x.1 > 0.0).collect())
}

/// The division and the three numbers beside it in `crossing`.
const CROSSING: u64 = 4;

/// Where a linear function is 0 between the corners of its largest and its smallest value, as a mixture of the corners.
fn crossing(value: &[f64]) -> Vec<f64> {
    let (k, l) = (argmax(value.iter().copied()).unwrap(), argmin(value.iter().copied()).unwrap());
    let mut at = vec![0.0; value.len()];
    at[l] = value[k] / (value[k] - value[l]);
    at[k] = 1.0 - at[l];
    at
}

/// A plan is this much ahead of an action at the corners, or at least level with it up to an error of `near`. Between a corner where it is ahead and
/// one where it is level: the cut from which on it is ahead by more than the error. Only a sliver around the second corner is left.
fn sliver(over: &[f64], near: f64) -> Option<Vec<f64>> {
    let (ahead, level) = (argmax(over.iter().copied()).unwrap(), argmin(over.iter().copied()).unwrap());
    let part = 4.0 * near / (over[ahead] + near);
    let mut at = vec![0.0; over.len()];
    (at[ahead], at[level]) = (part, 1.0 - part);
    (part < 0.5).then_some(at)
}

/// Where the best plans of two corners meet, each as far ahead of the other as possible at some corner. `returns` by corner and plan.
fn meeting(returns: &[Vec<f64>], near: f64, reads: &mut u64) -> Option<Vec<f64>> {
    let mut best: Vec<usize> = returns.iter().map(|r| argmax(r.iter().copied()).unwrap()).collect();
    best.sort_unstable();
    best.dedup();
    *reads += returns.iter().map(|r| r.len()).sum::<usize>() as u64 + (best.len() * (best.len() - 1) * returns.len()) as u64 + CROSSING;
    let mut widest: Option<(f64, Vec<f64>)> = None;
    for (i, &p) in best.iter().enumerate() {
        for &q in &best[i + 1..] {
            let ahead: Vec<f64> = returns.iter().map(|r| r[p] - r[q]).collect();
            let (high, low) = ahead.iter().fold((0.0, 0.0), |(h, l), &d| (max(h, d), min(l, d)));
            let least = min(high, -low);
            if least > near && widest.as_ref().is_none_or(|w| least > w.0) {
                widest = Some((least, ahead));
            }
        }
    }
    widest.map(|w| crossing(&w.1))
}

/// Where the best plan of a corner meets the upper value of an action, so that the action is out on about as large a part as possible, if on
/// more than `least`. `up` by corner and action.
fn leaving(up: &[&[f64]], returns: &[Vec<f64>], possible: u32, near: f64, least: f64, reads: &mut u64) -> Option<Vec<f64>> {
    let mut widest = (least, None);
    // For each corner its best plan; for each action the two ends of a difference at every corner, their place in a sum, and what part one sum is.
    let by_corner = returns[0].len() + possible.count_ones() as usize * (3 * up.len() + 3);
    *reads += (up.len() * by_corner) as u64 + CROSSING;
    for best in returns.iter().map(|r| argmax(r.iter().copied()).unwrap()) {
        for y in bits(possible) {
            let over: Vec<f64> = up.iter().zip(returns).map(|(up, r)| r[best] - up[y]).collect();
            let sum = |sign: f64| over.iter().map(|d| sign * d).filter(|&d| d > near).sum::<f64>();
            let (ahead, behind) = (sum(1.0), sum(-1.0));
            if ahead > 0.0 && behind > 0.0 && ahead / (ahead + behind) > widest.0 {
                widest = (ahead / (ahead + behind), Some(over));
            }
        }
    }
    widest.1.map(|over| crossing(&over))
}

/// The part around a corner where the best plan there returns more than the upper values of all actions but one, so that it is closed, if it is
/// more than `least` of the simplex: a cut that makes it, one of at most K - 1. `up` by corner and action.
fn closing(up: &[&[f64]], returns: &[Vec<f64>], possible: u32, near: f64, least: f64, reads: &mut u64) -> Option<Vec<f64>> {
    let mut largest = (least, None);
    // Each difference is one of three numbers.
    *reads += (up.len() * (returns[0].len() + 3 * possible.count_ones() as usize)) as u64;
    for (k, best) in returns.iter().map(|r| argmax(r.iter().copied()).unwrap()).enumerate() {
        // Behind the cut the plan is ahead by more than rounding.
        let over = |l: usize, y: usize| returns[l][best] - up[l][y] - 2.0 * near;
        let out = bits(possible).filter(|&y| over(k, y) > 0.0).fold(0, |m, y| m | 1u32 << y);
        if (possible & !out).count_ones() != 1 {
            continue;
        }
        // How far the part goes towards each other corner: two differences, a division and the two numbers in it; and the parts multiplied.
        *reads += (9 * (up.len() - 1) * out.count_ones() as usize + up.len()) as u64;
        let far = |l: usize| bits(out).map(|y| (over(k, y), over(l, y))).map(|(here, there)| if there < 0.0 { here / (here - there) } else { 1.0 }).fold(1.0, min);
        let far: Vec<f64> = (0..up.len()).map(|l| if l == k { 1.0 } else { far(l) }).map(|x| if x > 1.0 - 1e-9 { 1.0 } else { x }).collect();
        let part: f64 = far.iter().product();
        if part > largest.0 && part < 1.0 {
            let l = argmin(far.iter().copied()).unwrap();
            let mut at = vec![0.0; up.len()];
            (at[l], at[k]) = (far[l], 1.0 - far[l]);
            largest = (part, Some(at));
        }
    }
    largest.1
}

/// Corners of a simplex.
type Places = Vec<Place>;

impl Minds {
    /// What is known about the models of a cell and of whatever has taken its place, to be drawn: (whether they are settled, their possible first
    /// actions, the corners) by simplex, and the places on the chart at which the other agent's problem was solved.
    pub fn picture(&self, x: u32) -> (Vec<(bool, u32, Places)>, Places) {
        let (mut found, mut solved, mut todo) = (Vec::new(), Vec::new(), vec![x]);
        while let Some(x) = todo.pop() {
            let item = &self.items[x as usize];
            if let Some(parts) = &item.parts {
                todo.extend(parts.iter().map(|part| part.0));
            } else if let Kind::Cell(id) = item.kind {
                let of = |s: &Simplex| (item.done, s.possible, s.corners.iter().map(|c| c.place.clone()).collect());
                found.extend(self.cells[item.agent].cells[id as usize].simplices.iter().map(of));
            }
        }
        if let Kind::Cell(id) = self.items[x as usize].kind {
            let cells = &self.cells[self.items[x as usize].agent];
            let corners = cells.charts[cells.cells[id as usize].chart].iter().flat_map(|tile| &tile.corners);
            solved = corners.filter(|c| cells.known[&c.0].solved).map(|c| c.1.clone()).collect();
            solved.sort_by(|x: &Place, y: &Place| x.partial_cmp(y).expect("numbers"));
            solved.dedup();
        }
        (found, solved)
    }
}

#[cfg(test)]
impl Cells {
    pub fn simplices(&self, id: u32) -> &[Simplex] {
        &self.cells[id as usize].simplices
    }

    pub fn given(&self, id: u32) -> &Given {
        &self.cells[id as usize].given
    }
}

#[cfg(test)]
impl Minds {
    /// No plan returns more than the upper value of its first action, at the corner of any tile. Every corner of a tile believes what its place
    /// among the given beliefs says, but for one merge with an equal belief. The parts in which a corner of a cell reads its values from a tile
    /// give the belief of its models. And a single model is settled if its problem was solved for a cell.
    pub fn check_corners(&self, agent: usize) -> Result<(), String> {
        let cells = &self.cells[agent];
        for (belief, k) in &cells.known {
            for (p, value) in k.returns.iter().enumerate().filter(|x| !x.1.is_nan()) {
                let over = (value - k.up[cells.plans[p].1]) / self.largest[agent];
                if over > 1e-14 {
                    return Err(format!("belief {belief}: plan {p} returns more than the upper value of its first action, by {over:e} of the largest return"));
                }
            }
        }
        let mixed = |parts: &mut dyn Iterator<Item = (u32, f64)>| {
            let mut mass: FxHashMap<u32, f64> = FxHashMap::default();
            for (b, w) in parts.filter(|x| x.1 > 0.0) {
                self.floor[agent].support(b).iter().for_each(|&(s, p)| *mass.entry(s).or_default() += w * p);
            }
            let total: f64 = mass.values().sum();
            mass.values_mut().for_each(|x| *x /= total);
            mass
        };
        let between = |x: FxHashMap<u32, f64>, mut y: FxHashMap<u32, f64>| {
            x.iter().for_each(|(s, p)| *y.entry(*s).or_default() -= p);
            y.values().map(|x| x.abs()).sum::<f64>()
        };
        for tiles in &cells.charts {
            for c in tiles.iter().flat_map(|x| &x.corners) {
                let place = mixed(&mut tiles[0].corners.iter().map(|g| (g.0, g.1.iter().zip(c.1.iter()).map(|(x, y)| x * y).sum())));
                let off = between(place, mixed(&mut [(c.0, 1.0)].into_iter()));
                if off > 1.1 * SAME {
                    return Err(format!("the corner of a tile is {off:e} away from the belief at its place"));
                }
            }
        }
        for cell in &cells.cells {
            for c in cell.simplices.iter().flat_map(|x| &x.corners).filter(|c| c.weight > 0.0) {
                let spot = c.spot.borrow();
                if spot.seen == 0 || !spot.values.is_empty() {
                    continue;
                }
                let tile = &cells.charts[cell.chart][spot.tile];
                let place = mixed(&mut cell.given.iter().zip(c.place.iter()).map(|(g, x)| (g.0, g.1 * x)));
                let off = between(place, mixed(&mut tile.corners.iter().zip(&spot.parts).map(|(c, w)| (c.0, *w))));
                if off * self.largest[agent] > spot.slip {
                    return Err(format!("the corner of a cell is {off:e} away from where it reads its values"));
                }
            }
        }
        let waits = |(belief, &x): (&u32, &u32)| cells.known.get(belief).is_some_and(|k| k.solved) && !self.items[x as usize].done;
        if self.points[agent].iter().any(waits) {
            return Err("the problem of a single model was solved for a cell, and the model is not settled".into());
        }
        Ok(())
    }
}

impl Minds {
    /// The item of all models in these simplices: one model if they all believe the same, else a cell, cut as far as it goes for free. `whole`: what they
    /// believe in whole numbers.
    pub fn region(&mut self, agent: usize, given: Given, whole: Option<u32>, simplices: Vec<(Vec<Place>, f64)>) -> Result<u32, Error> {
        let mut live = given.iter().filter(|g| g.1 > 0.0).map(|g| g.0);
        let first = live.next().expect("a history that some model of the cell allows");
        if live.all(|b| b == first) && self.one_model(agent, first, whole) {
            return Ok(self.point_item_at(agent, first));
        }
        let exact: Vec<f64> = given.iter().map(|g| g.1).chain(simplices.iter().flat_map(|x| x.0.iter().flat_map(|c| c.iter().copied()))).collect();
        self.counts.equal[1] += exact.len() as u64;
        let key: Box<[u64]> = given.iter().map(|g| g.0 as u64).chain(exact.iter().map(|&x| quantized(x))).collect();
        let mut new = Made { given: given.clone(), volumes: simplices.iter().map(|x| x.1).collect(), numbers: exact, exact: whole, item: 0 };
        if let Some(found) = self.cells[agent].index.get(&key) {
            let same = |x: &&Rc<Made>| x.numbers.iter().zip(&new.numbers).map(|(x, y)| (x - y).abs()).sum::<f64>() <= SAME && self.guards.region(x, &new);
            if let Some(at) = found.iter().find(same) {
                return Ok(at.item);
            }
        }
        let (possible, chart) = ((1 << self.side[agent].n) - 1, self.chart(agent, &given));
        if self.config.at_once && self.config.settle_first && !self.cells[agent].fronted.contains_key(&chart) {
            self.front_of(agent, chart);
        }
        // Simplices with a common corner share what is known there.
        let mut made: FxHashMap<*const f64, Rc<Corner>> = FxHashMap::default();
        let simplex = |(places, volume): (Vec<Place>, f64)| {
            let corners = places.iter().map(|place| made.entry(place.as_ptr()).or_insert_with(|| self.corner(agent, &given, place.clone())).clone()).collect();
            Simplex { corners, volume, possible, sure: possible, ask: None, seen: 0 }
        };
        let simplices: Vec<Simplex> = simplices.into_iter().map(simplex).collect();
        let item = self.cell_item(agent, simplices, (given, whole), chart, Verdict { possible, certain: 0 });
        new.item = item;
        let new = Rc::new(new);
        self.holds(agent, new.clone());
        self.cells[agent].index.entry(key).or_default().push(new);
        self.judge(item, false);
        Ok(item)
    }

    fn corner(&mut self, agent: usize, given: &Given, place: Place) -> Rc<Corner> {
        let parts: Vec<f64> = given.iter().zip(place.iter()).map(|(g, x)| g.1 * x).collect();
        let weight: f64 = parts.iter().sum();
        self.counts.asked[1] += parts.len() as u64;
        self.counts.scaled[1] += 2 * parts.len() as u64;
        let position: Place = parts.iter().map(|x| if weight > 0.0 { x / weight } else { 0.0 }).collect();
        // The corners of the first tile are the given beliefs that are possible.
        let parts = given.iter().zip(position.iter()).filter(|x| x.0.1 > 0.0).map(|x| *x.1).collect();
        let (up, slip) = (vec![f64::INFINITY; self.side[agent].n], f64::NAN);
        Rc::new(Corner { place, weight, spot: RefCell::new(Spot { position, tile: 0, parts, slip, seen: 0, up, best: 0, reach: f64::NEG_INFINITY, values: Vec::new() }) })
    }

    fn cell_item(&mut self, agent: usize, simplices: Vec<Simplex>, (given, exact): (Given, Option<u32>), chart: usize, v: Verdict) -> u32 {
        let (tiles, small) = (self.tiles_of(agent, chart, &simplices), self.all_small(&simplices));
        let cells = &mut self.cells[agent];
        let (id, item, done) = (cells.cells.len() as u32, self.items.len() as u32, v.possible == v.certain);
        cells.cells.push(Cell { simplices, given, exact, made: None, chart, judged: cells.now, tiles, small, deep: 0 });
        cells.closed += done as u64;
        let certain = if self.config.proven { v.certain } else { 0 };
        self.items.push(Item { agent, level: 1, possible: v.possible, certain, done, version: 0, worked: false, after: None, parts: None, kind: Kind::Cell(id), next: FxHashMap::default() });
        item
    }

    /// The tiles in which the corners of these simplices lie.
    fn tiles_of(&self, agent: usize, chart: usize, simplices: &[Simplex]) -> Vec<usize> {
        if self.cells[agent].fronted.contains_key(&chart) {
            return Vec::new();
        }
        let mut tiles: Vec<usize> = simplices.iter().flat_map(|x| &x.corners).filter(|c| c.weight > 0.0).map(|c| c.spot.borrow().tile).collect();
        tiles.sort_unstable();
        tiles.dedup();
        tiles.retain(|&t| !self.cells[agent].charts[chart][t].known);
        tiles
    }

    fn small(&self) -> f64 {
        SMALL[self.config.settle_first as usize]
    }

    fn all_small(&self, simplices: &[Simplex]) -> bool {
        simplices.iter().all(|s| s.volume < self.small())
    }

    fn cell_of(&self, x: u32) -> (usize, usize) {
        let Kind::Cell(id) = self.items[x as usize].kind else { unreachable!("no cell") };
        (self.items[x as usize].agent, id as usize)
    }

    /// `meet` for an item and for whatever has taken its place.
    pub fn meet_parts(&mut self, x: u32) -> Result<(), Error> {
        self.meet(x)?;
        let parts = self.items[x as usize].parts.clone();
        parts.iter().flat_map(|parts| parts.iter()).try_for_each(|part| self.meet_parts(part.0))
    }

    /// An open cell that is too small to be worked on, or an open item that only stands for others or for nobody in particular.
    pub fn too_small(&self, x: u32) -> bool {
        let item = &self.items[x as usize];
        !item.done
            && match item.kind {
                Kind::Cell(id) => self.cells[item.agent].cells[id as usize].small,
                Kind::Set => true,
                _ => false,
            }
    }

    /// One step on an open cell: what others have learned since is used first; else the problem is solved where it says the most about a corner
    /// of its largest simplex. No other cell is looked at: what is learned here helps them when it is their turn.
    pub fn narrow_cell(&mut self, x: u32) -> Result<(), Error> {
        let (agent, id) = self.cell_of(x);
        assert!(!self.items[x as usize].done && self.items[x as usize].parts.is_none(), "This cell needs no work");
        self.counts.rounds[1] += 1;
        let version = self.items[x as usize].version;
        if self.stale(agent, id) {
            self.judge(x, true);
            if self.items[x as usize].version != version {
                return Ok(());
            }
        }
        if self.too_small(x) {
            return Err(undecided());
        }
        let chart = self.cells[agent].cells[id].chart;
        if self.config.at_once && !self.cells[agent].fronted.contains_key(&chart) {
            self.front_of(agent, chart);
            self.judge(x, true);
            return Ok(());
        }
        let simplices = &mut self.cells[agent].cells[id].simplices;
        self.counts.reads[1] += simplices.len() as u64;
        let widest = argmax(simplices.iter().map(|s| s.volume)).unwrap();
        let corner = match simplices[widest].ask {
            Some(k) => simplices[widest].corners[k].clone(),
            None => {
                let had = simplices.clone();
                let whole = simplices.swap_remove(widest);
                let middle: Vec<f64> = whole.corners.iter().map(|c| (c.weight > 0.0) as u8 as f64).collect();
                let (corner, pieces) = self.cut(agent, id, &whole, &middle);
                let cell = &mut self.cells[agent].cells[id];
                cell.simplices.extend(pieces);
                cell.judged = 0;
                self.recut(agent, id, had);
                corner
            }
        };
        if self.config.at_once {
            // All is known at the new corner.
        } else if let Some(belief) = self.telling(agent, id, &corner) {
            if !self.cells[agent].known[&belief].solved {
                let (side, counts) = (&mut self.side[agent], &mut self.counts);
                let k = self.floor[agent].solve(side, counts, &self.config, self.narrow[agent], belief);
                self.learn_from(agent, belief, k);
                self.hear(agent, belief);
            } else {
                // Nothing more is to be learned.
                self.cells[agent].cells[id].small = true;
                self.items[x as usize].version += 1;
                self.changes.push(x);
                return Ok(());
            }
        }
        if self.stale(agent, id) {
            self.judge(x, true);
        }
        Ok(())
    }

    /// The problem at this belief was solved for a cell. If it is that of a single model as well, the model is settled.
    fn hear(&mut self, agent: usize, belief: u32) {
        let Some(&x) = self.points[agent].get(&belief) else { return };
        let Kind::Point { point, .. } = self.items[x as usize].kind else { return };
        if !self.items[x as usize].done {
            let v = self.floor[agent].verdict(self.gamma, &mut self.counts, point, self.rounding[agent]);
            self.learn(x, v);
        }
    }

    /// Whether a tile in which a corner of a cell lies has changed since the cell was judged. The tiles learn first what has been solved since.
    fn stale(&mut self, agent: usize, id: usize) -> bool {
        let Cell { chart, judged, .. } = self.cells[agent].cells[id];
        if let Some(front) = self.cells[agent].fronted.get(&chart) {
            self.counts.reads[1] += 1;
            return judged < front.1;
        }
        let tiles = std::mem::take(&mut self.cells[agent].cells[id].tiles);
        self.counts.reads[1] += 1 + tiles.len() as u64;
        let changed = tiles.iter().fold(judged == 0, |changed, &tile| {
            self.survey(agent, chart, tile, true);
            let tile = &self.cells[agent].charts[chart][tile];
            changed || tile.cut.is_some() || tile.changed > judged
        });
        self.cells[agent].cells[id].tiles = tiles;
        changed
    }

    /// The simplices of an open cell are cut as far as it goes for free. The closed ones with the same actions, and the open ones with the same
    /// possible actions, take the place of the cell. `latest`: whether its tiles learn before what has been solved since.
    fn judge(&mut self, x: u32, latest: bool) {
        let (agent, id) = self.cell_of(x);
        let todo = std::mem::take(&mut self.cells[agent].cells[id].simplices);
        assert!(!todo.is_empty(), "This cell has been cut before");
        let whole: f64 = todo.iter().map(|s| s.volume).sum();
        self.counts.added[1] += todo.len() as u64;
        self.cells[agent].ledger.had = todo.clone();
        let mut found: Vec<(Mark, Simplex)> = Vec::new();
        todo.into_iter().for_each(|simplex| self.sort_out(agent, id, simplex, latest, &mut found));
        let mut groups: Vec<(Mark, u32, Vec<Simplex>)> = Vec::new();
        for (mark, simplex) in found {
            match groups.iter_mut().find(|x| (x.0, x.1) == (mark, simplex.possible)) {
                Some(group) => group.2.push(simplex),
                None => groups.push((mark, simplex.possible, vec![simplex])),
            }
        }
        let chart = self.cells[agent].cells[id].chart;
        if groups.len() == 1 {
            let (mark, possible, simplices) = groups.pop().unwrap();
            let done = mark == Mark::Closed;
            let (tiles, small) = (self.tiles_of(agent, chart, &simplices), self.cells[agent].cells[id].small || mark == Mark::Refused || self.all_small(&simplices));
            self.cells[agent].closed += done as u64;
            let now = self.cells[agent].now;
            let cell = &mut self.cells[agent].cells[id];
            let item = &mut self.items[x as usize];
            if done || possible != item.possible || small != cell.small {
                (item.possible, item.done) = (possible, done);
                item.certain = if done && self.config.proven { possible } else { 0 };
                item.version += 1;
                self.changes.push(x);
            }
            (cell.simplices, cell.judged, cell.tiles, cell.small) = (simplices, now, tiles, small);
            return self.balance(x);
        }
        let given = (self.cells[agent].cells[id].given.clone(), self.cells[agent].cells[id].exact);
        let deep = self.cells[agent].cells[id].deep + 1;
        self.guards.nested = self.guards.nested.max(deep);
        // Their volumes are added up, by part, and each sum is divided by the whole.
        self.counts.scaled[1] += groups.iter().map(|x| x.2.len() + 1).sum::<usize>() as u64;
        let part = |(mark, possible, simplices): (Mark, u32, Vec<Simplex>)| {
            let share = simplices.iter().map(|s| s.volume).sum::<f64>() / whole;
            let item = self.cell_item(agent, simplices, given.clone(), chart, Verdict { possible, certain: if mark == Mark::Closed { possible } else { 0 } });
            let cell = self.cells[agent].cells.last_mut().unwrap();
            (cell.deep, cell.small) = (deep, cell.small || mark == Mark::Refused);
            (item, share)
        };
        let parts = groups.into_iter().map(part).collect();
        let item = &mut self.items[x as usize];
        item.parts = Some(parts);
        item.version += 1;
        self.changes.push(x);
        self.balance(x);
    }

    /// The parts of a simplex, and whether they are closed: it is cut as far as it goes for free. Where all parts of a cut are closed with the same
    /// actions, they are one simplex again. (Parts that are all closed at once do have the same actions, but for rounding: they share the new
    /// corner, and an action that is out in one of them is worse there than one that is best in another.)
    fn sort_out(&mut self, agent: usize, cell: usize, mut x: Simplex, latest: bool, found: &mut Vec<(Mark, Simplex)>) {
        let at = match self.look_inside(agent, cell, &mut x, latest) {
            Next::Cut(at) => at,
            next => {
                let mark = self.certify(agent, cell, &mut x, matches!(next, Next::Closed));
                return found.push((mark, x));
            }
        };
        self.cells[agent].cuts += 1;
        let from = found.len();
        for piece in self.cut(agent, cell, &x, &at).1 {
            self.sort_out(agent, cell, piece, latest, found);
        }
        let possible = found[from].1.possible;
        if found[from..].iter().all(|(mark, y)| *mark == Mark::Closed && y.possible == possible) {
            found.truncate(from);
            found.push((Mark::Closed, Simplex { possible, sure: possible, ..x }));
        }
    }

    /// What is known at the corners of a simplex, and with that about its inside.
    fn look_inside(&mut self, agent: usize, cell: usize, x: &mut Simplex, latest: bool) -> Next {
        let (near, chart) = (self.near(agent), self.cells[agent].cells[cell].chart);
        let live: Vec<usize> = (0..x.corners.len()).filter(|&k| x.corners[k].weight > 0.0).collect();
        live.iter().for_each(|&k| self.read(agent, chart, &x.corners[k], latest));
        self.counts.reads[1] += live.len() as u64;
        let spots: Vec<Ref<Spot>> = live.iter().map(|&k| x.corners[k].spot.borrow()).collect();
        if spots.iter().all(|s| s.seen <= x.seen) {
            return Next::Open;
        }
        x.seen = self.cells[agent].now;
        let front = self.cells[agent].fronted.get(&chart).map(|x| x.0.clone());
        let tiles: Vec<&Tile> = spots.iter().filter(|_| front.is_none()).map(|s| &self.cells[agent].charts[chart][s.tile]).collect();
        if !tiles.is_empty() && spots.iter().all(|s| s.tile == spots[0].tile) {
            x.possible &= tiles[0].possible;
            assert!(x.possible != 0, "An action is always left");
            if x.possible.count_ones() == 1 {
                return Next::Closed;
            }
        }
        // The plans that matter around the corners.
        let level_with_best = |s: &Ref<Spot>| (0..s.values.len()).filter(|&p| s.values[p] >= s.reach - near).collect::<Vec<usize>>();
        let mut plans: Vec<usize> = spots.iter().map(|s| s.best).chain(tiles.iter().flat_map(|t| t.lead.iter().copied())).chain(spots.iter().flat_map(level_with_best)).collect();
        plans.sort_unstable();
        plans.dedup();
        let around: Vec<Vec<u32>> = tiles.iter().map(|t| t.corners.iter().map(|c| c.0).collect()).collect();
        let returned = |(s, around): (&Ref<Spot>, &Vec<u32>)| {
            let one = |&p: &usize| if p == s.best { s.reach } else { s.mixed(around.iter().map(|&b| self.plan_at(agent, p, b))) - s.slip };
            plans.iter().map(one).collect::<Vec<f64>>()
        };
        let returns: Vec<Vec<f64>> = if front.is_some() { spots.iter().map(|s| plans.iter().map(|&p| s.values[p]).collect()).collect() } else { spots.iter().zip(&around).map(returned).collect() };
        self.counts.asked[1] += ((plans.len() - 1) * around.iter().map(|a| a.len() + 1).sum::<usize>()) as u64;
        let mut read = 0;
        let up: Vec<&[f64]> = spots.iter().map(|s| &s.up[..]).collect();
        let (corners, small) = (0..live.len(), self.small());
        let (mut possible, mut level) = (x.possible, None);
        for y in bits(x.possible) {
            let mut around = None;
            let out = (0..plans.len()).any(|p| {
                let over: Vec<f64> = corners.clone().map(|k| returns[k][p] - up[k][y]).collect();
                read += 2 * live.len();
                if around.is_none() && over.iter().all(|&d| d >= -near) {
                    let part_of_volume = |at: &[f64]| {
                        let of = |k: usize| at[k] / x.corners[live[k]].weight;
                        of(argmax(over.iter().copied()).unwrap()) / corners.clone().map(of).sum::<f64>()
                    };
                    around = sliver(&over, near).filter(|at| part_of_volume(at) * x.volume < small);
                    // The place of the cut, and what part of the volume is left there.
                    read += 6 + live.len();
                }
                over.iter().all(|&d| d > near)
            });
            if out {
                possible &= !(1 << y);
            } else {
                level = level.or(around);
            }
        }
        self.counts.reads[1] += read as u64;
        assert!(possible != 0, "An action is always left");
        x.possible = possible;
        let whole = |cut: Vec<f64>| {
            let mut at = vec![0.0; x.corners.len()];
            live.iter().zip(cut).for_each(|(&k, w)| at[k] = w);
            Next::Cut(at)
        };
        if let Some(cut) = level.filter(|_| x.volume >= small) {
            return whole(cut);
        }
        let top: Vec<f64> = up.iter().map(|up| bits(possible).fold(f64::NEG_INFINITY, |m, y| max(m, up[y]))).collect();
        // The largest upper value at each corner, which plan reaches it everywhere, and what lies between it and the best plan there.
        self.counts.reads[1] += (live.len() * (possible.count_ones() as usize + 2 * plans.len() + 2)) as u64;
        let first = |p: usize| front.as_ref().map_or_else(|| self.cells[agent].plans[plans[p]].1, |f| f.plans[plans[p]].0);
        let everywhere = |y: usize| (0..plans.len()).any(|p| first(p) == y && corners.clone().all(|k| returns[k][p] >= top[k] - near));
        if possible.count_ones() == 1 || bits(possible).all(everywhere) {
            return Next::Closed;
        }
        let room: Vec<f64> = returns.iter().zip(&top).map(|(r, top)| top - r.iter().copied().fold(f64::NEG_INFINITY, max)).collect();
        let widest = argmax(room.iter().copied()).unwrap();
        x.ask = (room[widest] > near).then_some(live[widest]);
        if x.volume < small {
            return Next::Open;
        }
        let cut = match x.ask {
            Some(_) => closing(&up, &returns, possible, near, WORTH, &mut self.counts.reads[1]),
            None => match meeting(&returns, near, &mut self.counts.reads[1]) {
                None => leaving(&up, &returns, possible, near, 0.0, &mut self.counts.reads[1]),
                found => found,
            },
        };
        cut.map_or(Next::Open, whole)
    }

    /// Cuts a simplex at the models that believe this mixture of what is believed at its corners.
    fn cut(&mut self, agent: usize, cell: usize, x: &Simplex, at: &[f64]) -> (Rc<Corner>, Vec<Simplex>) {
        // A part of a belief counts the more, the less likely the corner's history was.
        let parts: Vec<f64> = x.corners.iter().zip(at).map(|(c, &w)| if w > 0.0 { w / c.weight } else { 0.0 }).collect();
        let (place, pieces) = divide(x.corners.iter().map(|c| &c.place), &parts);
        self.counts.asked[1] += (at.len() * (at.len() + 3)) as u64;
        let given = self.cells[agent].cells[cell].given.clone();
        let corner = self.corner(agent, &given, place);
        let total: f64 = at.iter().sum();
        let between: Vec<(Ref<Spot>, f64)> = x.corners.iter().zip(at).filter(|c| *c.1 > 0.0).map(|(c, w)| (c.spot.borrow(), w / total)).collect();
        {
            let mixed = |value: &dyn Fn(&Spot) -> f64| between.iter().map(|(s, w)| w * value(s)).sum::<f64>();
            let mut spot = corner.spot.borrow_mut();
            // The values are convex, so they lie below the mixture of those at the corners, which may be in tiles where more is known.
            let off: f64 = (0..spot.position.len()).map(|d| (mixed(&|s| s.position[d]) - spot.position[d]).abs()).sum();
            spot.up = (0..spot.up.len()).map(|y| mixed(&|s| s.up[y]) + off * self.largest[agent]).collect();
            let (length, n) = (spot.position.len(), spot.up.len());
            self.counts.asked[1] += (at.len() + between.len() * (1 + length + n) + 2 * length + n) as u64;
            // If the corners are in one tile, so is the new one.
            if between.iter().all(|s| s.0.tile == between[0].0.tile) {
                spot.tile = between[0].0.tile;
                spot.parts = (0..between[0].0.parts.len()).map(|c| mixed(&|s| s.parts[c])).collect();
                self.counts.asked[1] += (between.len() * spot.parts.len()) as u64;
            }
        }
        let piece = |(k, share): (usize, f64)| {
            let mut piece = Simplex { volume: x.volume * share, seen: 0, ..x.clone() };
            piece.corners[k] = corner.clone();
            piece
        };
        self.counts.asked[1] += pieces.len() as u64;
        let pieces: Vec<Simplex> = pieces.into_iter().map(piece).collect();
        self.guards.cut(x, &corner, &pieces);
        self.cells[agent].ledger.cuts.push_back((x.clone(), pieces.clone()));
        (corner.clone(), pieces)
    }

    /// What is known at a corner of a cell comes up to date with its tile.
    fn read(&mut self, agent: usize, chart: usize, corner: &Corner, latest: bool) {
        let spot = &mut *corner.spot.borrow_mut();
        if let Some((front, since)) = self.cells[agent].fronted.get(&chart) {
            self.counts.reads[1] += 1;
            if spot.seen < *since {
                spot.seen = *since;
                spot.values = front.plans.iter().map(|p| p.1.iter().zip(spot.position.iter()).map(|(v, x)| v * x).sum()).collect();
                spot.up.fill(f64::NEG_INFINITY);
                front.plans.iter().zip(&spot.values).for_each(|(p, &v)| spot.up[p.0] = max(spot.up[p.0], v));
                spot.best = argmax(spot.values.iter().copied()).expect("a plan");
                spot.reach = spot.values[spot.best];
                self.counts.asked[1] += (front.plans.len() * spot.position.len()) as u64;
                self.counts.reads[1] += front.plans.len() as u64;
            }
            return;
        }
        let tiles = &self.cells[agent].charts[chart];
        let mut products = spot.descend(tiles);
        if spot.slip.is_nan() {
            spot.slip = self.slip(agent, spot.off(&tiles[spot.tile]));
            products += (spot.parts.len() + 2) * spot.position.len();
        }
        self.survey(agent, chart, spot.tile, latest);
        let cells = &self.cells[agent];
        let tile = &cells.charts[chart][spot.tile];
        self.counts.reads[1] += 1;
        if tile.changed > spot.seen {
            spot.seen = tile.changed;
            // The value of an action is convex, so it lies below the mixture of the values at the corners of the tile.
            for y in 0..spot.up.len() {
                spot.up[y] = min(spot.up[y], spot.mixed(tile.corners.iter().map(|c| cells.known[&c.0].up[y])) + spot.slip);
            }
            let returns = tile.plans.iter().map(|p| spot.mixed(p.returns.iter().copied()) - spot.slip).collect::<Vec<f64>>();
            let best = argmax(returns.iter().copied()).expect("a plan");
            (spot.best, spot.reach) = (tile.plans[best].name, returns[best]);
            products += (spot.parts.len() + 1) * (spot.up.len() + tile.plans.len());
        }
        self.counts.asked[1] += products as u64;
    }

    /// What the value at a belief can differ from that at a mixture of others with the same place, if the parts of the given beliefs add up to it but
    /// for `off`: the belief and each of the others were merged with an equal one once.
    fn slip(&self, agent: usize, off: f64) -> f64 {
        (off + 2.0 * SAME) * self.largest[agent]
    }

    /// What rounding can explain in a margin at a corner of a cell: both sides of it may come from the corners of the tile around it.
    fn near(&self, agent: usize) -> f64 {
        2.0 * (self.rounding[agent] + self.slip(agent, 0.0))
    }

    /// The belief with these parts of the given ones, for the corner of a tile. No belief is made from others than the given ones: what a belief loses
    /// when it is merged with its equal would add up from cut to cut.
    fn mixture(&mut self, agent: usize, parts: &[(u32, f64)]) -> u32 {
        let mut mass: Vec<(u32, f64)> = Vec::new();
        for &(b, w) in parts {
            mass.extend(self.floor[agent].support(b).iter().map(|&(s, p)| (s, w * p)));
        }
        self.counts.updates[1] += mass.len() as u64;
        mass.sort_unstable_by_key(|x| x.0);
        let support = normalized(mass.into_iter()).1;
        self.counts.finished(1, support.len());
        let belief = self.floor[agent].model(support, self.side[agent].n);
        self.know_at(agent, belief);
        belief
    }

    /// What is known at a belief from the start: the table over states, and the plans that repeat an action.
    fn know_at(&mut self, agent: usize, belief: u32) {
        if self.cells[agent].known.contains_key(&belief) {
            return;
        }
        let (n, support) = (self.side[agent].n, self.floor[agent].support(belief));
        let mut row = vec![0.0; 2 * n];
        for &(s, p) in support.iter() {
            let table = self.side[agent].known(self.horizon, s);
            row.iter_mut().zip(table.0.iter().chain(table.1)).for_each(|(v, t)| *v += p * t);
        }
        self.counts.lookups[1] += (row.len() * support.len()) as u64;
        let cells = &mut self.cells[agent];
        cells.now += 1;
        let known = Known { table: row[n..].into(), up: row[n..].into(), returns: row[..n].to_vec(), asked: 0, solved: false, changed: cells.now };
        cells.known.insert(belief, known);
    }

    /// The problem at the corner of a tile is solved, by model `k`: from now on nobody has to be asked for its upper values, and its plans are asked
    /// if they return more here than all others with the same first action.
    fn learn_from(&mut self, agent: usize, belief: u32, k: usize) {
        self.learn_at(agent, belief, true);
        self.cells[agent].known.get_mut(&belief).unwrap().solved = true;
        // Less than what counts as level with the upper value in `survey`, so that a corner that was solved has a plan that is.
        let near = self.rounding[agent] / 2.0;
        for y in 0..self.side[agent].n {
            let others: Vec<usize> = (0..self.cells[agent].plans.len()).filter(|&p| self.cells[agent].plans[p].1 == y).collect();
            let most = others.into_iter().fold(f64::NEG_INFINITY, |m, p| max(m, self.plan_at(agent, p, belief)));
            self.cells[agent].plans.push((Some(k), y));
            if self.plan_at(agent, self.cells[agent].plans.len() - 1, belief) <= most + near {
                self.cells[agent].plans.pop();
                self.cells[agent].known.get_mut(&belief).unwrap().returns.pop();
            }
        }
    }

    /// Brings the upper values at the corner of a tile up to date with the beliefs solved so far, or asks the last of these alone.
    fn learn_at(&mut self, agent: usize, belief: u32, all: bool) {
        let solved = self.floor[agent].solved();
        let Cells { known, now, .. } = &mut self.cells[agent];
        let known = known.get_mut(&belief).expect("the corner of a tile");
        if known.solved || known.asked == solved {
            return;
        }
        let (support, up) = (self.floor[agent].support(belief), known.up.clone());
        let first = if all { known.asked } else { known.asked.max(solved.saturating_sub(FIRST)) };
        self.floor[agent].tell(&mut self.counts, first, &support, &known.table, &mut known.up);
        self.counts.reads[1] += up.len() as u64;
        if first == known.asked {
            known.asked = solved;
        }
        if known.up != up {
            *now += 1;
            known.changed = *now;
        }
    }

    /// What a plan returns at the corner of a tile: it is followed from each state.
    fn plan_at(&mut self, agent: usize, plan: usize, belief: u32) -> f64 {
        self.counts.reads[1] += 1;
        let returns = &self.cells[agent].known[&belief].returns;
        if let Some(&value) = returns.get(plan).filter(|x| !x.is_nan()) {
            return value;
        }
        let (from, y) = self.cells[agent].plans[plan];
        let from = from.expect("a plan that repeats an action has its return from the start");
        let support = self.floor[agent].support(belief);
        let value = self.floor[agent].tell_plan(&mut self.side[agent], &mut self.counts, from, y, &support);
        let returns = &mut self.cells[agent].known.get_mut(&belief).expect("the corner of a tile").returns;
        if returns.len() <= plan {
            returns.resize(plan + 1, f64::NAN);
        }
        returns[plan] = value;
        value
    }

    /// The chart between the given beliefs.
    fn chart(&mut self, agent: usize, given: &Given) -> usize {
        let key: Box<[u32]> = given.iter().map(|g| g.0).collect();
        if let Some(&chart) = self.cells[agent].chart_of.get(&key) {
            return chart;
        }
        if self.cells[agent].plans.is_empty() {
            self.cells[agent].plans = (0..self.side[agent].n).map(|y| (None, y)).collect();
        }
        let corners: Vec<(u32, Place)> = given.iter().enumerate().filter(|x| x.1.1 > 0.0).map(|(k, g)| (g.0, vertex(given.len(), k))).collect();
        if !(self.config.at_once && self.config.settle_first) {
            corners.iter().for_each(|c| self.know_at(agent, c.0));
        }
        let cells = &mut self.cells[agent];
        cells.charts.push(vec![Tile::new(corners, 1.0)]);
        cells.chart_of.insert(key, cells.charts.len() - 1);
        cells.charts.len() - 1
    }

    /// The plans of the beliefs solved since are offered to a tile, and what is known at its corners is put together. Without `latest` this is done
    /// for a new tile alone, and not every belief is asked.
    fn survey(&mut self, agent: usize, chart: usize, tile: usize, latest: bool) {
        let (n, solved, wide, known) = (self.side[agent].n, self.floor[agent].solved(), self.near(agent), self.cells[agent].plans.len());
        let x = &mut self.cells[agent].charts[chart][tile];
        if x.known || x.cut.is_some() || x.changed > 0 && (!latest || (x.asked, x.solved) == (known, solved)) {
            return;
        }
        let (from, changed_last) = (x.asked, x.changed);
        let (corners, mut plans): (Vec<u32>, _) = (x.corners.iter().map(|c| c.0).collect(), std::mem::take(&mut x.plans));
        corners.iter().for_each(|&b| self.learn_at(agent, b, latest));
        let mut changed = newer(&self.cells[agent].known, &corners, changed_last);
        self.counts.reads[1] += corners.len() as u64;
        for name in from..known {
            let returns = corners.iter().map(|&b| self.plan_at(agent, name, b)).collect();
            let plan = Plan { name, first: self.cells[agent].plans[name].1, returns };
            changed |= offer(&mut plans, plan, wide, &mut self.counts.reads[1]);
        }
        let near = self.rounding[agent];
        let cells = &mut self.cells[agent];
        let x = &mut cells.charts[chart][tile];
        (x.asked, x.solved) = (known, if latest { solved } else { 0 });
        if !changed {
            x.plans = plans;
            return;
        }
        let at: Vec<&Known> = corners.iter().map(|b| &cells.known[b]).collect();
        let (top, all): (Vec<f64>, _) = (at.iter().map(|k| k.top()).collect(), 0..corners.len());
        let best: Vec<usize> = all.clone().map(|c| argmax(plans.iter().map(|p| p.returns[c])).expect("a plan")).collect();
        x.lead = best.iter().map(|&p| plans[p].name).collect();
        if all.clone().all(|c| top[c] - plans[best[c]].returns[c] <= near) {
            // One plan for each action that may be best everywhere; the others are best nowhere inside.
            let reaches = |values: &dyn Fn(usize) -> f64| all.clone().all(|c| values(c) >= top[c] - near);
            let of = |y: usize| plans.iter().position(|p| p.first == y && reaches(&|c| p.returns[c]));
            let found: Option<Vec<usize>> = (0..n).filter(|&y| reaches(&|c| at[c].up[y])).map(of).collect();
            self.counts.reads[1] += (corners.len() * (n + plans.len())) as u64;
            if let Some(found) = found.filter(|f| !f.is_empty()) {
                x.known = true;
                plans = found.into_iter().map(|p| plans[p].clone()).collect();
                x.lead = plans.iter().map(|p| p.name).collect();
            }
        }
        x.lead.sort_unstable();
        x.lead.dedup();
        let out = |y: usize| plans.iter().any(|p| all.clone().all(|c| p.returns[c] - at[c].up[y] > wide));
        x.possible = (0..n).filter(|&y| !out(y)).fold(0, |m, y| m | 1 << y);
        // The largest upper value and the best plan at each corner, their difference, and that between every plan and every upper value.
        self.counts.reads[1] += (corners.len() * (2 * n * plans.len() + n + plans.len() + 2)) as u64;
        x.plans = plans;
        cells.now += 1;
        x.changed = cells.now;
    }

    /// The belief at which a solution says the most about the models at a corner of a cell. If the room there comes from the corners of the tile
    /// around it, this is the one with the largest share; if it comes from the difference between the best plans at these corners, the tile is
    /// cut where two of them meet, and the question is put again. None if there is no room any more after such a cut.
    fn telling(&mut self, agent: usize, cell: usize, corner: &Corner) -> Option<u32> {
        let (near, chart) = (self.rounding[agent], self.cells[agent].cells[cell].chart);
        let (mut cut, mut again) = (false, false);
        loop {
            self.read(agent, chart, corner, true);
            let (spot, cells) = (corner.spot.borrow(), &self.cells[agent]);
            let x = &cells.charts[chart][spot.tile];
            if cut && spot.up.iter().copied().fold(f64::NEG_INFINITY, max) - spot.reach <= self.near(agent) {
                return None;
            }
            // By corner of the tile and plan.
            let returns: Vec<Vec<f64>> = (0..x.corners.len()).map(|c| x.plans.iter().filter(|p| x.lead.contains(&p.name)).map(|p| p.returns[c]).collect()).collect();
            let reach: Vec<f64> = returns.iter().map(|r| r.iter().copied().fold(f64::NEG_INFINITY, max)).collect();
            let room: Vec<f64> = x.corners.iter().zip(&reach).map(|(c, reach)| cells.known[&c.0].top() - reach).collect();
            let shares: Vec<f64> = room.iter().zip(&spot.parts).map(|(room, w)| w * room).collect();
            // At each corner the largest upper value, the best plan, their difference, its share and that of the plan's return; the two numbers beside
            // the sums.
            self.counts.reads[1] += (room.len() * (self.side[agent].n + returns[0].len() + 4) + 2) as u64;
            let widest = argmax(shares.iter().copied()).unwrap();
            if room[widest] > near && shares.iter().sum::<f64>() >= spot.mixed(reach.iter().copied()) - spot.slip - spot.reach {
                return Some(x.corners[widest].0);
            }
            let (tile, parts) = (spot.tile, spot.parts.clone());
            match meeting(&returns, near, &mut self.counts.reads[1]).filter(|_| !x.known && x.volume >= self.small()) {
                Some(meeting) => _ = self.cut_tile(agent, chart, tile, &meeting),
                None => {
                    let belief = self.cut_tile(agent, chart, tile, &parts);
                    if again || !self.cells[agent].known[&belief].solved {
                        return Some(belief);
                    }
                    // It was solved on another chart.
                    again = true;
                }
            };
            cut = true;
        }
    }

    /// Cuts a tile at the point with these parts of its corners; the belief there. The parts of the tile inherit its plans.
    fn cut_tile(&mut self, agent: usize, chart: usize, tile: usize, at: &[f64]) -> u32 {
        let x = &self.cells[agent].charts[chart][tile];
        if at.iter().filter(|&&w| w > 0.0).count() == 1 {
            return x.corners[at.iter().position(|&w| w > 0.0).unwrap()].0;
        }
        let (corners, volume, asked, solved) = (x.corners.clone(), x.volume, x.asked, x.solved);
        let (place, pieces) = divide(corners.iter().map(|c| &c.1), at);
        self.counts.asked[1] += (at.len() * (at.len() + 2)) as u64;
        let given = self.cells[agent].charts[chart][0].corners.iter().map(|c| (c.0, c.1.iter().zip(place.iter()).map(|(x, y)| x * y).sum()));
        let given: Vec<(u32, f64)> = given.filter(|x| x.1 > 0.0).collect();
        self.counts.asked[1] += (at.len() * at.len()) as u64;
        let belief = self.mixture(agent, &given);
        // The value of an action is convex: here it lies below the mixture of the values at the corners.
        let total: f64 = at.iter().sum();
        let slip = self.slip(agent, 0.0);
        let cells = &mut self.cells[agent];
        let above: Vec<f64> = (0..self.side[agent].n).map(|y| corners.iter().zip(at).map(|(c, w)| w / total * cells.known[&c.0].up[y]).sum::<f64>() + slip).collect();
        self.counts.asked[1] += ((above.len() + 3) * at.len() + 2 * above.len()) as u64;
        let known = cells.known.get_mut(&belief).unwrap();
        if above.iter().zip(&known.up).any(|(above, up)| above < up) {
            known.up.iter_mut().zip(&above).for_each(|(up, &above)| *up = min(*up, above));
            cells.now += 1;
            known.changed = cells.now;
        }
        let old = cells.charts[chart][tile].plans.clone();
        let new: Vec<f64> = old.iter().map(|p| self.plan_at(agent, p.name, belief)).collect();
        let wide = self.near(agent);
        let mut next = vec![usize::MAX; corners.len()];
        self.counts.asked[1] += pieces.len() as u64;
        for (k, share) in pieces {
            let mut corners = corners.clone();
            corners[k] = (belief, place.clone());
            let mut piece = Tile::new(corners, volume * share);
            for (p, &here) in old.iter().zip(&new) {
                let mut plan = p.clone();
                plan.returns[k] = here;
                offer(&mut piece.plans, plan, wide, &mut self.counts.reads[1]);
            }
            (piece.asked, piece.solved) = (asked, solved);
            let tiles = &mut self.cells[agent].charts[chart];
            next[k] = tiles.len();
            tiles.push(piece);
        }
        let x = &mut self.cells[agent].charts[chart][tile];
        (x.cut, x.plans) = (Some((at.iter().map(|w| w / total).collect(), next)), Vec::new());
        belief
    }

    /// What a closed cell becomes after its action, by its own observation.
    pub fn cells_after(&mut self, x: u32, action: usize) -> Result<Vec<(u32, u32)>, Error> {
        let (agent, id) = self.cell_of(x);
        let Cell { simplices, given, exact, .. } = &self.cells[agent].cells[id];
        let simplices: Vec<(Vec<Place>, f64)> = simplices.iter().map(|x| (x.corners.iter().map(|c| c.place.clone()).collect(), x.volume)).collect();
        let (given, exact) = (given.clone(), *exact);
        let after: Vec<Option<After>> = if self.config.at_once {
            self.after_with_aims(agent, &given, action)
        } else {
            given.iter().map(|g| (g.1 > 0.0).then(|| self.after(agent, g.0, action))).collect()
        };
        let mut seen: Vec<u32> = after.iter().flatten().flat_map(|a| a.iter().map(|x| x.0)).collect();
        seen.sort_unstable();
        seen.dedup();
        seen.into_iter()
            .map(|o| {
                let found = |after: &Option<After>| after.as_ref().and_then(|a| a.binary_search_by_key(&o, |x| x.0).ok().map(|at| a[at]));
                let next: Vec<(u32, f64)> = given.iter().zip(&after).map(|(g, after)| found(after).map_or((NONE, 0.0), |(_, p, belief)| (belief, g.1 * p))).collect();
                let top = next.iter().fold(0.0, |m, g| max(m, g.1));
                // The part of each given belief times the probability of the observation there, divided by the largest.
                (self.counts.asked[1], self.counts.scaled[1]) = (self.counts.asked[1] + next.len() as u64, self.counts.scaled[1] + next.len() as u64);
                let whole = self.exact_after(agent, exact, action, o);
                Ok((o, self.region(agent, next.into_iter().map(|g| (g.0, g.1 / top)).collect(), whole, simplices.clone())?))
            })
            .collect()
    }

    fn after(&mut self, agent: usize, belief: u32, action: usize) -> After {
        if let Some(after) = self.cells[agent].after.get(&(belief, action)) {
            return after.clone();
        }
        let mut flat: Vec<(u32, u32, f64)> = Vec::new();
        for &(s, p) in self.floor[agent].support(belief).iter() {
            let average = self.side[agent].average(s, action);
            self.counts.updates[1] += average.own;
            self.counts.added[1] += average.added;
            flat.extend(average.rows.iter().map(|&(o, t, w)| (o, t, p * w)));
        }
        flat.sort_unstable_by_key(|x| (x.0, x.1));
        let after: After = flat
            .chunk_by(|x, y| x.0 == y.0)
            .map(|group| {
                let (p, support) = normalized(group.iter().map(|x| (x.1, x.2)));
                self.counts.finished(1, support.len());
                (group[0].0, p, self.floor[agent].model(support, self.side[agent].n))
            })
            .collect();
        self.cells[agent].after.insert((belief, action), after.clone());
        after
    }
}
