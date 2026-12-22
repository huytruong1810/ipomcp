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
//! An open simplex is cut where a plan meets the upper value of an action, or where two plans meet, which costs no solution. After every
//! history the closed simplices with the same actions form one cell, which acts and moves on like one model, and the open ones with the same
//! possible actions another, which is one open item for the search over histories. A cut divides the mass as it divides the volume, for every
//! physical state alike, since the chance of an observation of the other agent does not depend on what it believes.
//!
//! Where is the problem to be solved next? Many cells lie between the same beliefs b_k, so a solution at the corner of one may say little about
//! the others. The beliefs between the b_k are a chart that all of them share. It is solved at its corners first, then where the best plans of
//! two corners meet, and there it is divided into tiles; a corner of a cell reads its values from the tile that holds it (`Minds::telling`).
//!
//! A density gives no weight to the models for which two actions tie by chance, so here an action is best only if no other is better: the
//! tolerance for ties of the single models plays no part. Rounding does: an action that is behind at one corner, and level with the best up to
//! rounding at another, may still be best near the second one. So a sliver around it is cut off, which stays open.

use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::floor::normalized;
use super::{bits, quantized, undecided, Item, Kind, Minds, Verdict, SAME};
use crate::belief::Error;
use crate::num::{argmax, argmin, max, min};

/// The belief behind an impossible history.
pub const NONE: u32 = u32::MAX;
/// A simplex below this part of all mixtures is not cut any more and nothing is solved for it: it stays open. The second value holds for the
/// control that closes every cell where it is met.
const SMALL: [f64; 2] = [1e-8, 1e-7];
/// While something can be learned at a corner, a free cut has to put an action out on about this part of the simplex.
const WORTH: f64 = 0.2;

/// A mixture of the given beliefs, by their parts.
pub type Place = Rc<[f64]>;

/// What the given beliefs have become after a history of the other agent (beliefs of the shared graph; NONE if it was impossible), and how
/// likely it was under each, up to one factor.
pub type Given = Rc<[(u32, f64)]>;

/// The models with one mixture, after one history.
#[derive(Clone, Debug)]
pub struct Corner {
    /// The mixture that they began with.
    pub place: Place,
    /// What they believe now (a belief of the shared graph); NONE if they have met an observation that they hold impossible.
    pub belief: u32,
    /// How likely the history was under it, up to the factor of the given beliefs.
    pub weight: f64,
}

/// All models between some corners.
#[derive(Clone, Debug)]
pub struct Simplex {
    pub corners: Vec<Corner>,
    /// Its part of all mixtures.
    pub volume: f64,
    /// The first actions that may be best somewhere inside.
    pub possible: u32,
    /// The corner with the most room between upper values and plans; None if there is no room at any.
    ask: Option<usize>,
    /// When it was looked at last (`Cells::now`).
    seen: u64,
}

struct Cell {
    simplices: Vec<Simplex>,
    given: Given,
    chart: usize,
    /// How many solved beliefs and how many tiles there were when it was judged.
    judged: (usize, usize),
    /// Not to be worked on: all simplices are too small to be cut, or rounding alone keeps it open.
    small: bool,
}

/// A part of the beliefs between given ones: a simplex of a chart.
struct Tile {
    /// By corner: the belief, and its place among the beliefs of the chart.
    corners: Vec<(u32, Place)>,
    /// Its part of the chart.
    volume: f64,
    /// The tiles that have taken its place.
    cut: Vec<usize>,
    /// How many solved beliefs its corners have asked.
    asked: Option<usize>,
    /// Is the other agent's value known all over the tile? Then `plans` are one for each first action that is best there, else the best at its
    /// corners.
    known: bool,
    plans: Vec<usize>,
    /// When they changed last (`Cells::now`).
    changed: u64,
}

/// What is known at one belief.
struct Known {
    /// By first action: the value of the table over states, and the smallest upper value so far.
    table: Box<[f64]>,
    up: Box<[f64]>,
    /// By plan: its return. The first n repeat an action to the end; then n for every solved belief, one for each first action, kept only for
    /// the corners of tiles.
    returns: Vec<f64>,
    /// The first plan with the largest return, and this return.
    best: usize,
    reach: f64,
    /// How many solved beliefs have been asked.
    asked: usize,
    /// When an upper value or the best plan changed last (`Cells::now`).
    changed: u64,
}

impl Known {
    fn top(&self) -> f64 {
        self.up.iter().copied().fold(f64::NEG_INFINITY, max)
    }

    fn room(&self) -> f64 {
        self.top() - self.reach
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
    tiles: usize,
    known: FxHashMap<u32, Known>,
    /// How often something that is known has changed.
    now: u64,
    after: FxHashMap<(u32, usize), After>,
    /// Items by the numbers that make them.
    index: FxHashMap<Box<[u64]>, Vec<(Vec<f64>, u32)>>,
    /// The items that are open cells.
    open: Vec<u32>,
    /// Cells that were closed, and simplices that were cut.
    pub closed: u64,
    pub cuts: u64,
}

/// What surrounds a belief on a chart.
struct Around {
    tile: usize,
    /// The beliefs at the corners of the tile, and their parts in it.
    parts: Vec<(u32, f64)>,
    /// How far off a mixture of values may be.
    slip: f64,
}

impl Around {
    fn mixed(&self, value: impl Fn(u32) -> f64) -> f64 {
        self.parts.iter().map(|&(b, w)| w * value(b)).sum()
    }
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
        Tile { corners, volume, cut: Vec::new(), asked: None, known: false, plans: Vec::new(), changed: 0 }
    }
}

/// The k-th of so many given beliefs itself.
pub fn vertex(count: usize, k: usize) -> Place {
    (0..count).map(|l| (k == l) as u8 as f64).collect()
}

/// The parts of the given beliefs in what the models with one mixture believe now.
fn position(given: &Given, place: &Place) -> Place {
    let total: f64 = given.iter().zip(place.iter()).map(|(g, x)| g.1 * x).sum();
    given.iter().zip(place.iter()).map(|(g, x)| g.1 * x / total).collect()
}

/// The parts of some corners in a point between them, and how far the mixture with these parts is from the point: rounding may put it a little
/// outside. `products` counts.
fn parts_in(corners: &[&Place], point: &Place, products: &mut u64) -> (f64, Vec<f64>) {
    let mut used: Vec<usize> = (0..corners.len()).collect();
    let mut parts = vec![0.0; corners.len()];
    loop {
        *products += ((point.len() - 1) * used.len() * (used.len() + 5) / 2 + used.len()) as u64;
        let Some(found) = combination(&used.iter().map(|&k| corners[k]).collect::<Vec<_>>(), point) else { return (f64::INFINITY, parts) };
        // A corner with less than no part is left out.
        let least = argmin(found.iter().copied()).unwrap();
        if found[least] >= 0.0 {
            used.iter().zip(&found).for_each(|(&k, &p)| parts[k] = p);
            *products += (point.len() * corners.len()) as u64;
            let off = |d: usize| (corners.iter().zip(&parts).map(|(c, p)| p * c[d]).sum::<f64>() - point[d]).abs();
            return ((0..point.len()).map(off).sum(), parts);
        }
        used.remove(least);
    }
}

/// The weights with which some corners add up to a point, by Gaussian elimination; None if they are flat.
fn combination(corners: &[&Place], point: &Place) -> Option<Vec<f64>> {
    let (rows, k) = (point.len(), corners.len());
    let mut m: Vec<Vec<f64>> = (0..rows).map(|d| corners.iter().map(|c| c[d]).chain([point[d]]).collect()).collect();
    for c in 0..k {
        let pivot = (c..rows).max_by(|&x, &y| m[x][c].abs().total_cmp(&m[y][c].abs()))?;
        m.swap(c, pivot);
        if m[c][c] == 0.0 {
            return None;
        }
        for r in (0..rows).filter(|&r| r != c) {
            let f = m[r][c] / m[c][c];
            for x in c..=k {
                m[r][x] -= f * m[c][x];
            }
        }
    }
    (k > 0).then(|| (0..k).map(|c| m[c][k] / m[c][c]).collect())
}

/// The tile of a chart that holds a point; with `parts_in` it, and with the products that this took.
fn holding(tiles: &[Tile], point: &Place) -> ((usize, f64, Vec<f64>), u64) {
    let mut products = 0;
    let mut look = |tile: usize| {
        let (off, parts) = parts_in(&tiles[tile].corners.iter().map(|c| &c.1).collect::<Vec<_>>(), point, &mut products);
        (tile, off, parts)
    };
    let mut at = look(0);
    while let Some(next) = tiles[at.0].cut.iter().map(|&tile| look(tile)).min_by(|x, y| x.1.total_cmp(&y.1)) {
        at = next;
    }
    (at, products)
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
fn meeting(returns: &[Vec<f64>], near: f64) -> Option<Vec<f64>> {
    let mut best: Vec<usize> = returns.iter().map(|r| argmax(r.iter().copied()).unwrap()).collect();
    best.sort_unstable();
    best.dedup();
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
fn leaving(up: &[Box<[f64]>], returns: &[Vec<f64>], possible: u32, near: f64, least: f64) -> Option<Vec<f64>> {
    let mut widest = (least, None);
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

#[cfg(test)]
impl Cells {
    pub fn simplices(&self, id: u32) -> &[Simplex] {
        &self.cells[id as usize].simplices
    }
}

#[cfg(test)]
impl Minds {
    /// No plan returns more than the upper value of its first action, at any belief. And every corner of a cell or of a tile believes what its place
    /// among the given beliefs says, but for one merge with an equal belief.
    pub fn check_corners(&self, agent: usize) -> Result<(), String> {
        let cells = &self.cells[agent];
        for (belief, k) in &cells.known {
            let value = |p: usize| if p < k.returns.len() { k.returns[p] } else { k.reach };
            for p in (0..k.returns.len()).chain([k.best]) {
                let over = (value(p) - k.up[p % k.up.len()]) / self.largest[agent];
                if over > 1e-14 {
                    return Err(format!("belief {belief}: plan {p} returns more than the upper value of its first action, by {over:e} of the largest return"));
                }
            }
        }
        let off = |belief: u32, parts: Vec<(u32, f64)>| {
            let mut mass: FxHashMap<u32, f64> = FxHashMap::default();
            for &(b, w) in &parts {
                self.floor[agent].support(b).iter().for_each(|&(s, p)| *mass.entry(s).or_default() += w * p);
            }
            let total: f64 = mass.values().sum();
            self.floor[agent].support(belief).iter().for_each(|&(s, p)| *mass.entry(s).or_default() -= p * total);
            mass.values().map(|x| x.abs()).sum::<f64>() / total
        };
        let mut found = 0.0;
        for cell in &cells.cells {
            for c in cell.simplices.iter().flat_map(|x| &x.corners).filter(|c| c.belief != NONE) {
                found = max(found, off(c.belief, cell.given.iter().zip(c.place.iter()).map(|(g, x)| (g.0, g.1 * x)).filter(|x| x.1 > 0.0).collect()));
            }
        }
        for tiles in &cells.charts {
            for c in tiles.iter().flat_map(|x| &x.corners) {
                found = max(found, off(c.0, tiles[0].corners.iter().map(|g| (g.0, g.1.iter().zip(c.1.iter()).map(|(x, y)| x * y).sum())).filter(|x: &(u32, f64)| x.1 > 0.0).collect()));
            }
        }
        if found > 1.1 * SAME { Err(format!("a corner is {found:e} away from the belief at its place")) } else { Ok(()) }
    }
}

impl Minds {
    /// The item of all models in these simplices: one model if they all believe the same, else a cell, cut as far as it goes for free.
    pub fn region(&mut self, agent: usize, given: Given, simplices: Vec<(Vec<Place>, f64)>) -> Result<u32, Error> {
        let mut live = given.iter().filter(|g| g.1 > 0.0).map(|g| g.0);
        let first = live.next().expect("a history that some model of the cell allows");
        if live.all(|b| b == first) {
            return Ok(self.point_item_at(agent, first));
        }
        let exact: Vec<f64> = given.iter().map(|g| g.1).chain(simplices.iter().flat_map(|x| x.0.iter().flat_map(|c| c.iter().copied()))).collect();
        let key: Box<[u64]> = given.iter().map(|g| g.0 as u64).chain(exact.iter().map(|&x| quantized(x))).collect();
        if let Some(found) = self.cells[agent].index.get(&key)
            && let Some(at) = found.iter().find(|x| x.0.iter().zip(&exact).map(|(x, y)| (x - y).abs()).sum::<f64>() <= SAME)
        {
            return Ok(at.1);
        }
        let (possible, chart) = ((1 << self.side[agent].n) - 1, self.chart(agent, &given));
        let whole = |(places, volume): (Vec<Place>, f64)| {
            let corners = places.into_iter().map(|place| self.corner(agent, &given, place)).collect();
            Simplex { corners, volume, possible, ask: None, seen: 0 }
        };
        let simplices = simplices.into_iter().map(whole).collect();
        let item = self.cell_item(agent, simplices, given, chart, Verdict { possible, certain: 0 });
        self.cells[agent].index.entry(key).or_default().push((exact, item));
        self.judge(item);
        Ok(item)
    }

    fn corner(&mut self, agent: usize, given: &Given, place: Place) -> Corner {
        let parts: Vec<(u32, f64)> = given.iter().zip(place.iter()).map(|(g, x)| (g.0, g.1 * x)).filter(|x| x.1 > 0.0).collect();
        let belief = if parts.is_empty() { NONE } else { self.mixture(agent, &parts) };
        Corner { place, belief, weight: parts.iter().map(|x| x.1).sum() }
    }

    fn cell_item(&mut self, agent: usize, simplices: Vec<Simplex>, given: Given, chart: usize, v: Verdict) -> u32 {
        let (judged, small) = (self.news(agent), self.all_small(&simplices));
        let cells = &mut self.cells[agent];
        let (id, item, done) = (cells.cells.len() as u32, self.items.len() as u32, v.possible == v.certain);
        cells.cells.push(Cell { simplices, given, chart, judged, small });
        if done {
            cells.closed += 1;
        } else {
            cells.open.push(item);
        }
        let certain = if self.config.proven { v.certain } else { 0 };
        self.items.push(Item { agent, level: 1, possible: v.possible, certain, done, version: 0, worked: false, after: None, parts: None, kind: Kind::Cell(id), next: FxHashMap::default() });
        item
    }

    /// Whatever cells learn comes from solved beliefs or from the cut of a tile.
    fn news(&self, agent: usize) -> (usize, usize) {
        (self.floor[agent].solved(), self.cells[agent].tiles)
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

    /// An open cell that is too small to be worked on.
    pub fn too_small(&self, x: u32) -> bool {
        let item = &self.items[x as usize];
        matches!(item.kind, Kind::Cell(id) if !item.done && self.cells[item.agent].cells[id as usize].small)
    }

    /// One step on an open cell: what others have learned since is used first; else the problem is solved where it says the most about a corner
    /// of its largest simplex.
    pub fn narrow_cell(&mut self, x: u32) -> Result<(), Error> {
        let (agent, id) = self.cell_of(x);
        assert!(!self.items[x as usize].done && self.items[x as usize].parts.is_none(), "This cell needs no work");
        self.counts.rounds[1] += 1;
        let version = self.items[x as usize].version;
        self.judge_all(agent);
        if self.items[x as usize].version != version {
            return Ok(());
        }
        if self.too_small(x) {
            return Err(undecided());
        }
        let simplices = &mut self.cells[agent].cells[id].simplices;
        let widest = argmax(simplices.iter().map(|s| s.volume)).unwrap();
        let corner = match simplices[widest].ask {
            Some(k) => simplices[widest].corners[k].clone(),
            None => {
                let whole = simplices.swap_remove(widest);
                let middle: Vec<f64> = whole.corners.iter().map(|c| (c.belief != NONE) as u8 as f64).collect();
                let (corner, pieces) = self.cut(agent, id, &whole, &middle);
                self.cells[agent].cells[id].simplices.extend(pieces);
                corner
            }
        };
        if let Some(belief) = self.telling(agent, id, &corner) {
            let (side, counts) = (&mut self.side[agent], &mut self.counts);
            if self.floor[agent].solve(side, counts, &self.config, self.narrow[agent], belief) {
                self.hear(agent, belief);
            } else {
                // Nothing more is to be learned.
                self.cells[agent].cells[id].small = true;
                self.items[x as usize].version += 1;
                self.changes.push(x);
            }
        }
        self.judge_all(agent);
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

    /// Every open cell is judged again with what is known now.
    fn judge_all(&mut self, agent: usize) {
        let items = &self.items;
        // A cell may have been closed or cut when it was made.
        self.cells[agent].open.retain(|&x| !items[x as usize].done && items[x as usize].parts.is_none());
        for x in self.cells[agent].open.clone() {
            if self.cells[agent].cells[self.cell_of(x).1].judged != self.news(agent) {
                self.judge(x);
            }
        }
    }

    /// The simplices of an open cell are cut as far as it goes for free. The closed ones with the same actions, and the open ones with the same
    /// possible actions, take the place of the cell.
    fn judge(&mut self, x: u32) {
        let (agent, id) = self.cell_of(x);
        let mut todo = std::mem::take(&mut self.cells[agent].cells[id].simplices);
        assert!(!todo.is_empty(), "This cell has been cut before");
        let whole: f64 = todo.iter().map(|s| s.volume).sum();
        let mut groups: Vec<(bool, u32, Vec<Simplex>)> = Vec::new();
        while let Some(mut simplex) = todo.pop() {
            let closed = match self.look_inside(agent, id, &mut simplex) {
                Next::Cut(at) => {
                    self.cells[agent].cuts += 1;
                    todo.extend(self.cut(agent, id, &simplex, &at).1);
                    continue;
                }
                next => matches!(next, Next::Closed),
            };
            match groups.iter_mut().find(|x| (x.0, x.1) == (closed, simplex.possible)) {
                Some(group) => group.2.push(simplex),
                None => groups.push((closed, simplex.possible, vec![simplex])),
            }
        }
        if groups.len() == 1 {
            let (done, possible, simplices) = groups.pop().unwrap();
            let (judged, small) = (self.news(agent), self.cells[agent].cells[id].small || self.all_small(&simplices));
            self.cells[agent].closed += done as u64;
            let cell = &mut self.cells[agent].cells[id];
            let item = &mut self.items[x as usize];
            if done || possible != item.possible || small != cell.small {
                (item.possible, item.done) = (possible, done);
                item.certain = if done && self.config.proven { possible } else { 0 };
                item.version += 1;
                self.changes.push(x);
            }
            (cell.simplices, cell.judged, cell.small) = (simplices, judged, small);
            return;
        }
        let (given, chart) = (self.cells[agent].cells[id].given.clone(), self.cells[agent].cells[id].chart);
        let part = |(done, possible, simplices): (bool, u32, Vec<Simplex>)| {
            let share = simplices.iter().map(|s| s.volume).sum::<f64>() / whole;
            (self.cell_item(agent, simplices, given.clone(), chart, Verdict { possible, certain: if done { possible } else { 0 } }), share)
        };
        let parts = groups.into_iter().map(part).collect();
        let item = &mut self.items[x as usize];
        item.parts = Some(parts);
        item.version += 1;
        self.changes.push(x);
    }

    /// What is known at the corners of a simplex, and with that about its inside.
    fn look_inside(&mut self, agent: usize, cell: usize, x: &mut Simplex) -> Next {
        let (n, near) = (self.side[agent].n, self.near(agent));
        let live: Vec<usize> = (0..x.corners.len()).filter(|&k| x.corners[k].belief != NONE).collect();
        let at: Vec<Around> = live.iter().map(|&k| self.around(agent, cell, &x.corners[k])).collect();
        let cells = &self.cells[agent];
        let known: Vec<&Known> = live.iter().map(|&k| &cells.known[&x.corners[k].belief]).collect();
        let tiles: Vec<&Tile> = at.iter().map(|a| &cells.charts[cells.cells[cell].chart][a.tile]).collect();
        if known.iter().map(|k| k.changed).chain(tiles.iter().map(|t| t.changed)).all(|changed| changed <= x.seen) {
            return Next::Open;
        }
        x.seen = cells.now;
        // The plans that repeat an action, and those that matter around the corners.
        let mut plans: Vec<usize> = (0..n).chain(known.iter().map(|k| k.best)).chain(tiles.iter().flat_map(|t| t.plans.iter().copied())).collect();
        plans.sort_unstable();
        plans.dedup();
        let up: Vec<Box<[f64]>> = known.iter().map(|k| k.up.clone()).collect();
        let returns: Vec<Vec<f64>> = at.iter().map(|a| plans.iter().map(|&p| a.mixed(|b| cells.known[&b].returns[p]) - a.slip).collect()).collect();
        self.counts.asked[1] += (plans.len() * at.iter().map(|a| a.parts.len()).sum::<usize>()) as u64;
        self.counts.reads[1] += (plans.len() * live.len() * n) as u64;
        let (corners, small) = (0..live.len(), self.small());
        let (mut possible, mut level) = (x.possible, None);
        for y in bits(x.possible) {
            let mut around = None;
            let out = (0..plans.len()).any(|p| {
                let over: Vec<f64> = corners.clone().map(|k| returns[k][p] - up[k][y]).collect();
                if around.is_none() && over.iter().all(|&d| d >= -near) {
                    let part_of_volume = |at: &[f64]| {
                        let of = |k: usize| at[k] / x.corners[live[k]].weight;
                        of(argmax(over.iter().copied()).unwrap()) / corners.clone().map(of).sum::<f64>()
                    };
                    around = sliver(&over, near).filter(|at| part_of_volume(at) * x.volume < small);
                }
                over.iter().all(|&d| d > near)
            });
            if out {
                possible &= !(1 << y);
            } else {
                level = level.or(around);
            }
        }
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
        let everywhere = |y: usize| (0..plans.len()).any(|p| plans[p] % n == y && corners.clone().all(|k| returns[k][p] >= top[k] - near));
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
            Some(_) => leaving(&up, &returns, possible, near, WORTH),
            None => meeting(&returns, near).or_else(|| leaving(&up, &returns, possible, near, 0.0)),
        };
        cut.map_or(Next::Open, whole)
    }

    /// Cuts a simplex at the models that believe this mixture of what is believed at its corners.
    fn cut(&mut self, agent: usize, cell: usize, x: &Simplex, at: &[f64]) -> (Corner, Vec<Simplex>) {
        // A part of a belief counts the more, the less likely the corner's history was.
        let parts: Vec<f64> = x.corners.iter().zip(at).map(|(c, &w)| if w > 0.0 { w / c.weight } else { 0.0 }).collect();
        let (place, pieces) = divide(x.corners.iter().map(|c| &c.place), &parts);
        self.counts.asked[1] += (at.len() * (at.len() + 2)) as u64;
        let given = self.cells[agent].cells[cell].given.clone();
        let corner = self.corner(agent, &given, place);
        self.between(agent, corner.belief, x.corners.iter().zip(at).map(|(c, &w)| (c.belief, w)));
        let piece = |(k, share): (usize, f64)| {
            let mut piece = Simplex { volume: x.volume * share, seen: 0, ..x.clone() };
            piece.corners[k] = corner.clone();
            piece
        };
        (corner.clone(), pieces.into_iter().map(piece).collect())
    }

    /// The belief with these parts of given ones. No corner is made from other corners: what a belief loses when it is merged with its equal would
    /// add up from cut to cut.
    fn mixture(&mut self, agent: usize, parts: &[(u32, f64)]) -> u32 {
        let mut mass: Vec<(u32, f64)> = Vec::new();
        for &(b, w) in parts {
            mass.extend(self.floor[agent].support(b).iter().map(|&(s, p)| (s, w * p)));
        }
        self.counts.updates[1] += mass.len() as u64;
        mass.sort_unstable_by_key(|x| x.0);
        let belief = self.floor[agent].model(normalized(mass.into_iter()).1, self.side[agent].n);
        self.know_at(agent, belief);
        self.between(agent, belief, parts.iter().copied());
        belief
    }

    /// The value of an action is convex: at a belief with these parts of others it lies below the mixture of the values there.
    fn between(&mut self, agent: usize, belief: u32, parts: impl Iterator<Item = (u32, f64)>) {
        let parts: Vec<(u32, f64)> = parts.filter(|x| x.1 > 0.0).collect();
        let total = parts.iter().map(|x| x.1).sum::<f64>();
        let around = Around { tile: 0, parts: parts.into_iter().map(|(b, w)| (b, w / total)).collect(), slip: self.slip(agent, 0.0) };
        self.below(agent, belief, &around);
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

    fn below(&mut self, agent: usize, belief: u32, at: &Around) {
        let cells = &mut self.cells[agent];
        let above: Vec<f64> = (0..self.side[agent].n).map(|y| at.mixed(|b| cells.known[&b].up[y]) + at.slip).collect();
        self.counts.asked[1] += (above.len() * at.parts.len()) as u64;
        let known = cells.known.get_mut(&belief).unwrap();
        if known.up.iter().zip(&above).any(|(up, above)| above < up) {
            known.up.iter_mut().zip(&above).for_each(|(up, &above)| *up = min(*up, above));
            cells.now += 1;
            known.changed = cells.now;
        }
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
            row.iter_mut().zip(table.iter()).for_each(|(v, t)| *v += p * t);
        }
        self.counts.lookups[1] += (row.len() * support.len()) as u64;
        let best = argmax(row[..n].iter().copied()).unwrap();
        let cells = &mut self.cells[agent];
        cells.now += 1;
        let known = Known { table: row[n..].into(), up: row[n..].into(), returns: row[..n].to_vec(), best, reach: row[best], asked: 0, changed: cells.now };
        cells.known.insert(belief, known);
    }

    /// Brings what is known at a belief up to date with the beliefs solved so far. What their plans return follows from the corners of the tile
    /// around the belief; at the corner of a tile every plan is followed from each state.
    fn learn_at(&mut self, agent: usize, belief: u32, at: Option<&Around>) {
        let (n, solved) = (self.side[agent].n, self.floor[agent].solved());
        let known = &self.cells[agent].known[&belief];
        if known.asked == solved && (at.is_some() || known.returns.len() == n * (solved + 1)) {
            return;
        }
        let support = self.floor[agent].support(belief);
        let mut known = self.cells[agent].known.remove(&belief).unwrap();
        let (up, best) = (known.up.clone(), known.best);
        for k in known.asked..solved {
            self.floor[agent].tell(&mut self.counts, k, &support, &known.table, &mut known.up);
        }
        let (from, to) = (if at.is_some() { n * (known.asked + 1) } else { known.returns.len() }, n * (solved + 1));
        let returns: Vec<f64> = match at {
            Some(at) => {
                self.counts.asked[1] += (at.parts.len() * (to - from)) as u64;
                (from..to).map(|p| at.mixed(|b| self.cells[agent].known[&b].returns[p]) - at.slip).collect()
            }
            None => {
                (from / n - 1..solved).for_each(|k| self.floor[agent].tell_plans(&mut self.side[agent], &mut self.counts, k, &support, &mut known.returns));
                known.returns[from..].to_vec()
            }
        };
        self.counts.reads[1] += (n * (solved - known.asked) + to - from) as u64;
        for (p, value) in (from..to).zip(returns) {
            if value > known.reach {
                (known.best, known.reach) = (p, value);
            }
        }
        known.asked = solved;
        let cells = &mut self.cells[agent];
        if known.up != up || known.best != best {
            cells.now += 1;
            known.changed = cells.now;
        }
        cells.known.insert(belief, known);
    }

    /// The chart between the given beliefs.
    fn chart(&mut self, agent: usize, given: &Given) -> usize {
        let key: Box<[u32]> = given.iter().map(|g| g.0).collect();
        if let Some(&chart) = self.cells[agent].chart_of.get(&key) {
            return chart;
        }
        let corners: Vec<(u32, Place)> = given.iter().enumerate().filter(|x| x.1.1 > 0.0).map(|(k, g)| (g.0, vertex(given.len(), k))).collect();
        corners.iter().for_each(|c| self.know_at(agent, c.0));
        let cells = &mut self.cells[agent];
        cells.charts.push(vec![Tile::new(corners, 1.0)]);
        cells.tiles += 1;
        cells.chart_of.insert(key, cells.charts.len() - 1);
        cells.charts.len() - 1
    }

    /// What surrounds a corner of a cell on its chart. What is known there comes up to date with the beliefs solved so far.
    fn around(&mut self, agent: usize, cell: usize, corner: &Corner) -> Around {
        let cells = &self.cells[agent];
        let Cell { given, chart, .. } = &cells.cells[cell];
        let (chart, ((tile, off, parts), products)) = (*chart, holding(&cells.charts[*chart], &position(given, &corner.place)));
        self.counts.asked[1] += products;
        let parts = cells.charts[chart][tile].corners.iter().zip(&parts).map(|(c, &w)| (c.0, w)).collect();
        let around = Around { tile, parts, slip: self.slip(agent, off) };
        self.survey(agent, chart, tile);
        self.learn_at(agent, corner.belief, Some(&around));
        self.below(agent, corner.belief, &around);
        around
    }

    /// What is known at its corners says something about a tile.
    fn survey(&mut self, agent: usize, chart: usize, tile: usize) {
        let (n, near, solved) = (self.side[agent].n, self.rounding[agent], self.floor[agent].solved());
        let x = &self.cells[agent].charts[chart][tile];
        if x.asked == Some(solved) {
            return;
        }
        let corners: Vec<u32> = x.corners.iter().map(|c| c.0).collect();
        corners.iter().for_each(|&b| self.learn_at(agent, b, None));
        let cells = &mut self.cells[agent];
        let x = &mut cells.charts[chart][tile];
        x.asked = Some(solved);
        if x.known {
            return;
        }
        let at: Vec<&Known> = corners.iter().map(|b| &cells.known[b]).collect();
        let mut plans: Vec<usize> = at.iter().map(|c| c.best).collect();
        if at.iter().all(|c| c.room() <= near) {
            // One plan for each action that may be best everywhere; the others are best nowhere inside.
            let reaches = |value: fn(&Known, usize) -> f64, k: usize| at.iter().all(|c| value(c, k) >= c.top() - near);
            let found: Option<Vec<usize>> = (0..n).filter(|&y| reaches(|c, y| c.up[y], y)).map(|y| (y..n * (solved + 1)).step_by(n).find(|&p| reaches(|c, p| c.returns[p], p))).collect();
            self.counts.reads[1] += (n * (solved + 1) * at.len()) as u64;
            if let Some(found) = found.filter(|f| !f.is_empty()) {
                (x.known, plans) = (true, found);
            }
        }
        plans.sort_unstable();
        plans.dedup();
        if x.known || plans != x.plans {
            cells.now += 1;
            (x.plans, x.changed) = (plans, cells.now);
        }
    }

    /// The belief at which a solution says the most about the models at a corner of a cell. If the room there comes from the corners of the tile
    /// around it, this is the one with the largest share; if it comes from the difference between the best plans at these corners, the tile is
    /// cut where two of them meet, and the question is put again. None if there is no room any more after such a cut.
    fn telling(&mut self, agent: usize, cell: usize, corner: &Corner) -> Option<u32> {
        let (near, chart) = (self.rounding[agent], self.cells[agent].cells[cell].chart);
        let mut cut = false;
        loop {
            let around = self.around(agent, cell, corner);
            let cells = &self.cells[agent];
            let (own, x) = (&cells.known[&corner.belief], &cells.charts[chart][around.tile]);
            if cut && own.room() <= self.near(agent) {
                return None;
            }
            let at: Vec<&Known> = around.parts.iter().map(|x| &cells.known[&x.0]).collect();
            let shares: Vec<f64> = at.iter().zip(&around.parts).map(|(c, x)| x.1 * c.room()).collect();
            let widest = argmax(shares.iter().copied()).unwrap();
            if at[widest].room() > near && shares.iter().sum::<f64>() >= around.mixed(|b| cells.known[&b].reach) - around.slip - own.reach {
                return Some(around.parts[widest].0);
            }
            let returns: Vec<Vec<f64>> = at.iter().map(|c| x.plans.iter().map(|&p| c.returns[p]).collect()).collect();
            match meeting(&returns, near).filter(|_| !x.known && x.volume >= self.small()) {
                Some(meeting) => self.cut_tile(agent, chart, around.tile, &meeting),
                None => return Some(self.cut_tile(agent, chart, around.tile, &around.parts.iter().map(|x| x.1).collect::<Vec<_>>())),
            };
            cut = true;
        }
    }

    /// Cuts a tile at the point with these parts of its corners; the belief there.
    fn cut_tile(&mut self, agent: usize, chart: usize, tile: usize, at: &[f64]) -> u32 {
        let x = &self.cells[agent].charts[chart][tile];
        if at.iter().filter(|&&w| w > 0.0).count() == 1 {
            return x.corners[at.iter().position(|&w| w > 0.0).unwrap()].0;
        }
        let (corners, volume) = (x.corners.clone(), x.volume);
        let (place, pieces) = divide(corners.iter().map(|c| &c.1), at);
        self.counts.asked[1] += (at.len() * (at.len() + 2)) as u64;
        let given = self.cells[agent].charts[chart][0].corners.iter().map(|c| (c.0, c.1.iter().zip(place.iter()).map(|(x, y)| x * y).sum()));
        let given: Vec<(u32, f64)> = given.filter(|x| x.1 > 0.0).collect();
        let belief = self.mixture(agent, &given);
        self.between(agent, belief, corners.iter().zip(at).map(|(c, &w)| (c.0, w)));
        let cells = &mut self.cells[agent];
        let tiles = &mut cells.charts[chart];
        for (k, share) in pieces {
            let mut corners = corners.clone();
            corners[k] = (belief, place.clone());
            let next = tiles.len();
            tiles[tile].cut.push(next);
            tiles.push(Tile::new(corners, volume * share));
            cells.tiles += 1;
        }
        belief
    }

    /// What a closed cell becomes after its action, by its own observation.
    pub fn cells_after(&mut self, x: u32, action: usize) -> Result<Vec<(u32, u32)>, Error> {
        let (agent, id) = self.cell_of(x);
        let Cell { simplices, given, .. } = &self.cells[agent].cells[id];
        let simplices: Vec<(Vec<Place>, f64)> = simplices.iter().map(|x| (x.corners.iter().map(|c| c.place.clone()).collect(), x.volume)).collect();
        let given = given.clone();
        let after: Vec<Option<After>> = given.iter().map(|g| (g.1 > 0.0).then(|| self.after(agent, g.0, action))).collect();
        let mut seen: Vec<u32> = after.iter().flatten().flat_map(|a| a.iter().map(|x| x.0)).collect();
        seen.sort_unstable();
        seen.dedup();
        seen.into_iter()
            .map(|o| {
                let found = |after: &Option<After>| after.as_ref().and_then(|a| a.binary_search_by_key(&o, |x| x.0).ok().map(|at| a[at]));
                let next: Vec<(u32, f64)> = given.iter().zip(&after).map(|(g, after)| found(after).map_or((NONE, 0.0), |(_, p, belief)| (belief, g.1 * p))).collect();
                let top = next.iter().fold(0.0, |m, g| max(m, g.1));
                Ok((o, self.region(agent, next.into_iter().map(|g| (g.0, g.1 / top)).collect(), simplices.clone())?))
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
            flat.extend(average.rows.iter().map(|&(o, t, w)| (o, t, p * w)));
        }
        flat.sort_unstable_by_key(|x| (x.0, x.1));
        let after: After = flat
            .chunk_by(|x, y| x.0 == y.0)
            .map(|group| {
                let (p, support) = normalized(group.iter().map(|x| (x.1, x.2)));
                (group[0].0, p, self.floor[agent].model(support, self.side[agent].n))
            })
            .collect();
        self.cells[agent].after.insert((belief, action), after.clone());
        after
    }
}
