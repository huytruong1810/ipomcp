//! Cells: parts of the other agent's possible minds that hold infinitely many models of level 1.
//!
//! An agent may believe in a density over the beliefs of the other one. Here the other agent's belief is a mixture of K given beliefs, and
//! every mixture is equally likely, whatever the physical state. After a history of its own the model with mixture x believes
//! `sum_k x_k n_k b_k / sum_k x_k n_k`, where b_k is what the k-th given belief has become and n_k how likely the history was under it. So a
//! simplex of models stays a simplex, and a cell needs no more than its K corners, each with b_k, n_k and its place x among the mixtures.
//!
//! What is known inside a cell comes from single beliefs at which the other agent's problem was solved (`floor/shared.rs`). In its belief the
//! value of a first action is convex, so inside a cell it lies below the mixture of the upper values at the corners. What a plan returns is
//! linear. Therefore
//! - an action is out if one plan returns at least its upper value at every corner, and more at one;
//! - an action is best everywhere if a plan that begins with it reaches the largest upper value at every corner;
//! - a cell is closed if one action is left, or if all that are left are best everywhere.
//!
//! An open cell is cut where a plan meets the upper value of an action, which costs no solution; or the problem is solved at the corner with
//! the most room between the largest upper value and the best plan. The search over histories sees a cell as one open item. A cut divides its
//! mass as it divides its volume, for every physical state alike, since the chance of an observation of the other agent does not depend on
//! what it believes; a closed cell acts and moves on like one model.
//!
//! A density gives no weight to the models for which two actions tie by chance, so here an action is best only if no other is better: the
//! tolerance for ties of the single models plays no part. Rounding does: an action that is behind at one corner, and level with the best up to
//! rounding at the others, may still be best on a thin layer opposite to that corner. The volume of these layers is added up in
//! `Cells::thin`, and every margin is charged with it.

use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::floor::normalized;
use super::{bits, quantized, undecided, Item, Kind, Minds, Verdict, SAME};
use crate::belief::Error;
use crate::num::{argmax, argmin, max, min};

/// The belief of a corner whose own history is impossible.
pub const NONE: u32 = u32::MAX;
/// A simplex below this part of the prior is not cut any more and nothing is solved for it: it stays open. The second value holds for the
/// control that closes every cell where it is met.
const SMALL: [f64; 2] = [1e-10, 1e-7];
/// While something can be learned at a corner, a free cut has to put an action out on about this part of the simplex.
const WORTH: f64 = 0.2;
/// An action is out only if the layer on which it may still be best is at most the first part of the prior and the second of the simplex.
const THIN: (f64, f64) = (1e-8, 1e-3);

/// The models at one corner of a cell.
#[derive(Clone, Debug)]
pub struct Corner {
    /// What they believe now (a belief of the shared graph); NONE if they have met an observation that they hold impossible.
    pub belief: u32,
    /// How likely their own history was, up to one factor for the cell.
    pub weight: f64,
    /// The mixture of the given beliefs that they began with.
    pub place: Rc<[f64]>,
}

/// All models between some corners.
#[derive(Clone, Debug)]
pub struct Simplex {
    pub corners: Vec<Corner>,
    /// Its part of all mixtures.
    pub volume: f64,
    /// The first actions that may be best somewhere inside, thin layers aside.
    pub possible: u32,
    /// The corner with the most room between upper values and plans; None if there is no room at any.
    ask: Option<usize>,
    /// How many plans have been held against the upper values at its corners, and how often these values had fallen by then.
    held: usize,
    falls: u64,
}

struct Cell {
    /// One if the cell is closed.
    simplices: Vec<Simplex>,
    /// How many solved beliefs were known when they were judged.
    judged: usize,
    /// All of them are too small to be cut.
    small: bool,
}

/// What is known at one belief.
struct Known {
    /// By first action: the value of the table over states, and the smallest upper value so far.
    table: Box<[f64]>,
    up: Box<[f64]>,
    /// By plan: its return. The first n repeat an action to the end; then n for every solved belief, one for each first action.
    returns: Vec<f64>,
    /// The first plan with the largest return.
    best: usize,
    /// How many solved beliefs have been asked.
    asked: usize,
    /// How often an upper value has fallen.
    falls: u64,
}

/// After one own action: (own observation, its probability, the belief behind it), sorted by observation.
type After = Rc<[(u32, f64, u32)]>;

#[derive(Default)]
pub struct Cells {
    /// By `Kind::Cell`.
    cells: Vec<Cell>,
    known: FxHashMap<u32, Known>,
    after: FxHashMap<(u32, usize), After>,
    /// Items by what their corners are.
    index: FxHashMap<Box<[u64]>, Vec<(Vec<f64>, u32)>>,
    /// The items that are open cells.
    open: Vec<u32>,
    /// The volume on which the other agent may act otherwise than its cells say.
    pub thin: f64,
    /// Cells that were closed, and simplices that were cut.
    pub closed: u64,
    pub cuts: u64,
}

/// What a simplex needs next.
enum Next {
    /// Nothing: the same actions are best everywhere.
    Closed,
    /// A solution at a corner or, without room there, in the middle.
    Open,
    /// The cut of the edge between two corners, at the point with this part of the second one's belief.
    Cut(usize, usize, f64),
}

#[cfg(test)]
impl Cells {
    pub fn simplices(&self, id: u32) -> &[Simplex] {
        &self.cells[id as usize].simplices
    }
}

impl Minds {
    /// The item of all models between these corners: one model if they all believe the same, else a cell, cut as far as it goes for free.
    pub fn region(&mut self, agent: usize, mut corners: Vec<Corner>, volume: f64) -> Result<u32, Error> {
        let top = corners.iter().fold(0.0, |m, c| max(m, c.weight));
        assert!(top > 0.0, "A history that no model of the cell allows");
        corners.iter_mut().for_each(|c| c.weight /= top);
        let mut live = corners.iter().filter(|c| c.weight > 0.0).map(|c| c.belief);
        let first = live.next().unwrap();
        if live.all(|b| b == first) {
            return Ok(self.point_item_at(agent, first));
        }
        let key: Box<[u64]> = corners.iter().flat_map(|c| [c.belief as u64, quantized(c.weight)].into_iter().chain(c.place.iter().map(|&x| quantized(x)))).collect();
        let exact: Vec<f64> = corners.iter().flat_map(|c| std::iter::once(c.weight).chain(c.place.iter().copied())).collect();
        if let Some(found) = self.cells[agent].index.get(&key)
            && let Some(at) = found.iter().find(|x| x.0.iter().zip(&exact).map(|(x, y)| (x - y).abs()).sum::<f64>() <= SAME)
        {
            return Ok(at.1);
        }
        let all = (1 << self.side[agent].n) - 1;
        let item = self.cell_item(agent, vec![Simplex { corners, volume, possible: all, ask: None, held: 0, falls: 0 }], Verdict { possible: all, certain: 0 });
        self.cells[agent].index.entry(key).or_default().push((exact, item));
        self.judge(item);
        Ok(item)
    }

    fn cell_item(&mut self, agent: usize, simplices: Vec<Simplex>, v: Verdict) -> u32 {
        let cell = self.cell(agent, simplices);
        let cells = &mut self.cells[agent];
        let (id, item, done) = (cells.cells.len() as u32, self.items.len() as u32, v.possible == v.certain);
        cells.cells.push(cell);
        if done {
            cells.closed += 1;
        } else {
            cells.open.push(item);
        }
        let certain = if self.config.proven { v.certain } else { 0 };
        self.items.push(Item { agent, level: 1, possible: v.possible, certain, done, version: 0, worked: false, after: None, parts: None, kind: Kind::Cell(id), next: FxHashMap::default() });
        item
    }

    fn cell(&self, agent: usize, simplices: Vec<Simplex>) -> Cell {
        Cell { small: simplices.iter().all(|s| s.volume < self.small()), simplices, judged: self.floor[agent].solved() }
    }

    fn small(&self) -> f64 {
        SMALL[self.config.settle_first as usize]
    }

    fn cell_of(&self, x: u32) -> (usize, usize) {
        let Kind::Cell(id) = self.items[x as usize].kind else { unreachable!("no cell") };
        (self.items[x as usize].agent, id as usize)
    }

    /// On the thin layers of its cells the other agent may act otherwise than the search assumes, under each of the two actions of a margin.
    pub fn charge(&self, agent: usize) -> f64 {
        4.0 * self.largest[agent] * self.cells[1 - agent].thin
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

    /// One step on an open cell: what others have learned since is used first; else the problem is solved at a point of its largest simplex.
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
        let simplices = &self.cells[agent].cells[id].simplices;
        let k = argmax(simplices.iter().map(|s| s.volume)).unwrap();
        let widest = simplices[k].clone();
        let belief = match widest.ask {
            Some(c) => widest.corners[c].belief,
            None => {
                let live = widest.corners.iter().filter(|c| c.weight > 0.0).count() as f64;
                let middle: Vec<f64> = widest.corners.iter().map(|c| if c.weight > 0.0 { 1.0 / live } else { 0.0 }).collect();
                let pieces = self.divide(agent, &widest, &middle);
                let belief = pieces[0].corners.iter().find(|c| widest.corners.iter().all(|old| old.belief != c.belief || old.place != c.place)).expect("a new corner").belief;
                let simplices = &mut self.cells[agent].cells[id].simplices;
                simplices.swap_remove(k);
                simplices.extend(pieces);
                belief
            }
        };
        let (side, counts) = (&mut self.side[agent], &mut self.counts);
        self.floor[agent].solve(side, counts, &self.config, self.narrow[agent], belief);
        self.hear(agent);
        self.judge_all(agent);
        Ok(())
    }

    /// Every open cell is judged again with what is known now.
    fn judge_all(&mut self, agent: usize) {
        let (solved, items) = (self.floor[agent].solved(), &self.items);
        // A cell may have been closed or cut when it was made.
        self.cells[agent].open.retain(|&x| !items[x as usize].done && items[x as usize].parts.is_none());
        for x in self.cells[agent].open.clone() {
            let (_, id) = self.cell_of(x);
            if self.cells[agent].cells[id].judged != solved {
                self.judge(x);
            }
        }
    }

    /// The simplices of an open cell are cut as far as it goes for free. What comes out takes the place of the cell: every closed simplex
    /// alone, the open ones with the same possible actions together.
    fn judge(&mut self, x: u32) {
        let (agent, id) = self.cell_of(x);
        let mut todo = std::mem::take(&mut self.cells[agent].cells[id].simplices);
        assert!(!todo.is_empty(), "This cell has been cut before");
        let whole: f64 = todo.iter().map(|s| s.volume).sum();
        let (mut closed, mut open): (Vec<Simplex>, Vec<(u32, Vec<Simplex>)>) = (Vec::new(), Vec::new());
        while let Some(mut simplex) = todo.pop() {
            match self.look(agent, &mut simplex) {
                Next::Closed => closed.push(simplex),
                Next::Cut(k, l, z) => {
                    let mut at = vec![0.0; simplex.corners.len()];
                    (at[k], at[l]) = (1.0 - z, z);
                    self.cells[agent].cuts += 1;
                    todo.extend(self.divide(agent, &simplex, &at));
                }
                Next::Open => match open.iter_mut().find(|x| x.0 == simplex.possible) {
                    Some(group) => group.1.push(simplex),
                    None => open.push((simplex.possible, vec![simplex])),
                },
            }
        }
        if closed.len() + open.len() == 1 {
            let done = !closed.is_empty();
            let possible = if done { closed[0].possible } else { open[0].0 };
            let cell = self.cell(agent, if done { closed } else { open.pop().unwrap().1 });
            self.cells[agent].closed += done as u64;
            let old = std::mem::replace(&mut self.cells[agent].cells[id], cell);
            let item = &mut self.items[x as usize];
            if done || possible != item.possible || old.small != self.cells[agent].cells[id].small {
                (item.possible, item.done) = (possible, done);
                item.certain = if done && self.config.proven { possible } else { 0 };
                item.version += 1;
                self.changes.push(x);
            }
            return;
        }
        let mut parts = Vec::new();
        for simplex in closed {
            let (share, possible) = (simplex.volume / whole, simplex.possible);
            parts.push((self.cell_item(agent, vec![simplex], Verdict { possible, certain: possible }), share));
        }
        for (possible, simplices) in open {
            let share = simplices.iter().map(|s| s.volume).sum::<f64>() / whole;
            parts.push((self.cell_item(agent, simplices, Verdict { possible, certain: 0 }), share));
        }
        let item = &mut self.items[x as usize];
        item.parts = Some(parts.into());
        item.version += 1;
        self.changes.push(x);
    }

    /// What the corners of a simplex say about its inside.
    fn look(&mut self, agent: usize, x: &mut Simplex) -> Next {
        let n = self.side[agent].n;
        let live: Vec<usize> = (0..x.corners.len()).filter(|&k| x.corners[k].weight > 0.0).collect();
        for &k in &live {
            self.learn_at(agent, x.corners[k].belief);
        }
        let near = 2.0 * self.rounding[agent];
        let at: Vec<&Known> = live.iter().map(|&k| &self.cells[agent].known[&x.corners[k].belief]).collect();
        let weight: Vec<f64> = live.iter().map(|&k| x.corners[k].weight).collect();
        let plans = at[0].returns.len();
        let best: Vec<f64> = at.iter().map(|c| c.returns[c.best]).collect();
        // A plan that has put no action out before does so only if an upper value has fallen since.
        let falls = at.iter().map(|c| c.falls).sum();
        let old = if falls == x.falls { x.held } else { 0 };
        (x.held, x.falls) = (plans, falls);
        let (mut thin, mut reads) = (0.0, 0);
        for y in bits(x.possible) {
            let mut layer = f64::INFINITY;
            reads += 2 * live.len();
            if (0..live.len()).any(|k| best[k] < at[k].up[y] - near) {
                continue;
            }
            reads += (plans - old) * live.len();
            for p in old..plans {
                if (0..live.len()).any(|k| at[k].returns[p] < at[k].up[y] - near) {
                    continue;
                }
                // Where the plan is not ahead, every corner has less than its part here in the belief.
                let part: Vec<f64> = at.iter().map(|c| near / (max(c.returns[p] - c.up[y], 0.0) + near)).collect();
                if part.iter().sum::<f64>() < 1.0 {
                    layer = 0.0;
                    break;
                }
                for k in (0..live.len()).filter(|&k| part[k] < 1.0) {
                    let others = part[k] * (0..live.len()).filter(|&l| l != k).fold(0.0, |m, l| max(m, weight[l]));
                    layer = min(layer, x.volume * (live.len() - 1) as f64 * others / (weight[k] * (1.0 - part[k]) + others));
                }
            }
            if layer <= min(THIN.0, THIN.1 * x.volume) {
                x.possible &= !(1 << y);
                thin += layer;
            }
        }
        assert!(x.possible != 0, "An action is always left");
        let top: Vec<f64> = at.iter().map(|c| bits(x.possible).fold(f64::NEG_INFINITY, |m, y| max(m, c.up[y]))).collect();
        let everywhere = |y: usize| (y..plans).step_by(n).any(|p| (0..live.len()).all(|k| at[k].returns[p] >= top[k] - near));
        let no_room = top.iter().zip(&best).all(|(t, b)| b >= &(t - near));
        reads += if no_room { plans * live.len() } else { 0 };
        let next = if x.possible.count_ones() == 1 || no_room && bits(x.possible).all(everywhere) {
            Next::Closed
        } else {
            let room: Vec<f64> = top.iter().zip(&best).map(|(t, b)| t - b).collect();
            let widest = argmax(room.iter().copied()).unwrap();
            x.ask = (room[widest] > near).then_some(live[widest]);
            // The plans that are the best known ones at some corner.
            let mut winners: Vec<usize> = at.iter().map(|c| c.best).collect();
            winners.sort_unstable();
            winners.dedup();
            let mut cut: Option<(f64, Vec<f64>)> = None;
            for &p in &winners {
                for y in bits(x.possible) {
                    let over: Vec<f64> = at.iter().map(|c| c.returns[p] - c.up[y]).collect();
                    let (ahead, behind) = over.iter().fold((0.0, 0.0), |(a, b), &d| if d > near { (a + d, b) } else if d < -near { (a, b - d) } else { (a, b) });
                    if ahead > 0.0 && behind > 0.0 && cut.as_ref().is_none_or(|c| ahead / (ahead + behind) > c.0) {
                        cut = Some((ahead / (ahead + behind), over));
                    }
                }
            }
            if x.volume < self.small() || x.ask.is_some() && cut.as_ref().is_none_or(|c| c.0 <= WORTH) {
                cut = None;
            } else if cut.is_none() {
                // No room at any corner: where the best plans of two corners meet.
                for (i, &p) in winners.iter().enumerate() {
                    for &q in &winners[i + 1..] {
                        let over: Vec<f64> = at.iter().map(|c| c.returns[p] - c.returns[q]).collect();
                        let (high, low) = over.iter().fold((0.0, 0.0), |(h, l), &d| (max(h, d), min(l, d)));
                        let least = min(high, -low);
                        if least > near && cut.as_ref().is_none_or(|c| least > c.0) {
                            cut = Some((least, over));
                        }
                    }
                }
            }
            match cut {
                Some((_, over)) => {
                    let (k, l) = (argmax(over.iter().copied()).unwrap(), argmin(over.iter().copied()).unwrap());
                    Next::Cut(live[k], live[l], over[k] / (over[k] - over[l]))
                }
                None => Next::Open,
            }
        };
        self.cells[agent].thin += thin;
        self.counts.reads[1] += reads as u64;
        next
    }

    /// Brings what is known at a belief up to date with the beliefs solved so far.
    fn learn_at(&mut self, agent: usize, belief: u32) {
        let (n, solved) = (self.side[agent].n, self.floor[agent].solved());
        let support = self.floor[agent].support(belief);
        let mut known = match self.cells[agent].known.remove(&belief) {
            Some(known) => known,
            None => {
                let mut row = vec![0.0; 2 * n];
                for &(s, p) in support.iter() {
                    let table = self.side[agent].known(self.horizon, s);
                    row.iter_mut().zip(table.iter()).for_each(|(v, t)| *v += p * t);
                }
                self.counts.lookups[1] += (2 * n * support.len()) as u64;
                let returns = row[..n].to_vec();
                Known { table: row[n..].into(), up: row[n..].into(), best: argmax(returns.iter().copied()).unwrap(), returns, asked: 0, falls: 0 }
            }
        };
        for k in known.asked..solved {
            let (up, plans) = (known.up.clone(), known.returns.len());
            self.floor[agent].tell(&mut self.side[agent], &mut self.counts, k, &support, &known.table, &mut known.up, &mut known.returns);
            known.falls += (known.up != up) as u64;
            for p in plans..known.returns.len() {
                if known.returns[p] > known.returns[known.best] {
                    known.best = p;
                }
            }
            self.counts.reads[1] += 3 * n as u64;
        }
        known.asked = solved;
        self.cells[agent].known.insert(belief, known);
    }

    /// The simplices into which a point divides a simplex, given by its part of each corner's belief.
    fn divide(&mut self, agent: usize, x: &Simplex, at: &[f64]) -> Vec<Simplex> {
        // The model at the point mixes the models at the corners. A part of a belief counts the more, the less likely the corner's history was.
        let raw: Vec<f64> = x.corners.iter().zip(at).map(|(c, &w)| if w > 0.0 { w / c.weight } else { 0.0 }).collect();
        let total: f64 = raw.iter().sum();
        let part: Vec<f64> = raw.iter().map(|v| v / total).collect();
        let mut mass: Vec<(u32, f64)> = Vec::new();
        for (c, &w) in x.corners.iter().zip(at).filter(|x| *x.1 > 0.0) {
            mass.extend(self.floor[agent].support(c.belief).iter().map(|&(s, p)| (s, w * p)));
        }
        mass.sort_unstable_by_key(|x| x.0);
        let belief = self.floor[agent].model(normalized(mass.into_iter()).1, self.side[agent].n);
        let place: Rc<[f64]> = (0..x.corners[0].place.len()).map(|d| x.corners.iter().zip(&part).map(|(c, p)| p * c.place[d]).sum()).collect();
        let corner = Corner { belief, weight: 1.0 / total, place };
        // The value of an action is convex: at the point it lies below the mixture of the values at the corners.
        for c in x.corners.iter().filter(|c| c.weight > 0.0) {
            self.learn_at(agent, c.belief);
        }
        self.learn_at(agent, belief);
        let known = &self.cells[agent].known;
        let above: Vec<f64> = (0..self.side[agent].n).map(|y| x.corners.iter().zip(at).filter(|x| *x.1 > 0.0).map(|(c, w)| w * known[&c.belief].up[y]).sum()).collect();
        let known = self.cells[agent].known.get_mut(&belief).unwrap();
        known.falls += known.up.iter().zip(&above).any(|(u, a)| a < u) as u64;
        known.up.iter_mut().zip(&above).for_each(|(u, &a)| *u = min(*u, a));
        (0..x.corners.len())
            .filter(|&k| part[k] > 0.0)
            .map(|k| {
                let mut piece = Simplex { volume: x.volume * part[k], held: 0, falls: 0, ..x.clone() };
                piece.corners[k] = corner.clone();
                piece
            })
            .collect()
    }

    /// What a closed cell becomes after its action, by its own observation.
    pub fn cells_after(&mut self, x: u32, action: usize) -> Result<Vec<(u32, u32)>, Error> {
        let (agent, id) = self.cell_of(x);
        let Simplex { corners, volume, .. } = self.cells[agent].cells[id].simplices[0].clone();
        let after: Vec<Option<After>> = corners.iter().map(|c| (c.weight > 0.0).then(|| self.after(agent, c.belief, action))).collect();
        let mut seen: Vec<u32> = after.iter().flatten().flat_map(|a| a.iter().map(|x| x.0)).collect();
        seen.sort_unstable();
        seen.dedup();
        seen.into_iter()
            .map(|o| {
                let corners = corners
                    .iter()
                    .zip(&after)
                    .map(|(c, after)| {
                        let found = after.as_ref().and_then(|a| a.binary_search_by_key(&o, |x| x.0).ok().map(|at| a[at]));
                        let (belief, weight) = found.map_or((NONE, 0.0), |(_, p, belief)| (belief, c.weight * p));
                        Corner { belief, weight, place: c.place.clone() }
                    })
                    .collect();
                Ok((o, self.region(agent, corners, volume)?))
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
