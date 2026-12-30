//! Which models a cell holds.
//!
//! A certificate (`certificate.rs`) speaks about the simplex between some corners. The guards here make sure that the simplices of the cells are the models in
//! which agent i believes, each of them once, from the start of the game on. That one part of all mixtures is as large as another one says nothing: they may
//! hold other models. So the corners themselves are compared, in every step from one list of simplices to the next one:
//! - the *start* is the simplex between the aims, or the single models that were asked for (`Minds::starts`);
//! - a *new cell* holds what it was made for (`Minds::holds`), and a known one takes its place only if it holds the same up to rounding (`Guards::region`);
//! - a *cut* puts the same new corner in the place of one corner after the other. If it lies in the simplex, all these pieces cover it without an overlap. What
//!   rounding puts outside is the sum of the determinants that have the wrong sign (`Guards::cut`);
//! - a *judgment* leaves each simplex that the cell had, or the parts of its cuts, each of them once and among those with the actions of its certificate
//!   (`Minds::balance`, `Minds::recut`);
//! - what *follows* a closed cell is one cell for each observation that is possible, with the simplices of this one (`Minds::follows`).
//!
//! What rounding moves is booked as lost, always rounded up. Where something else does not fit, all of the cell is lost.

use std::collections::VecDeque;

use super::*;
use crate::planner::one_search::guards::{above, apart, times, Guards, HALF_UNIT};

#[cfg(test)]
#[path = "../tests/density/regions.rs"]
mod tests;

/// What the determinants of a cut may miss for up to three aims (see there).
const CUT: f64 = 1.0 / (1u64 << 47) as f64;

/// What does not add up beyond this is no rounding.
const TINY: f64 = 1.0 / (1u64 << 40) as f64;

/// Whether a simplex stands for one model.
pub(super) fn single(x: &Simplex) -> bool {
    x.corners.iter().all(|c| c.place == x.corners[0].place)
}

/// Whether two simplices are the same one: the corners that are kept once, in the same order, and the same volume.
fn same(x: &Simplex, y: &Simplex) -> bool {
    x.volume == y.volume && x.corners.len() == y.corners.len() && x.corners.iter().zip(&y.corners).all(|(x, y)| Rc::ptr_eq(x, y))
}

/// What became of the simplices of a cell when it was judged.
#[derive(Default)]
pub(super) struct Ledger {
    /// Those that it had.
    pub had: Vec<Simplex>,
    /// Those that were cut, with their pieces: each before the pieces of its own that were cut, and these in their order.
    pub cuts: VecDeque<(Simplex, Vec<Simplex>)>,
    /// Those that were not cut, in the same order, as their certificates leave them.
    pub left: VecDeque<(Mark, Simplex)>,
}

impl Ledger {
    /// Puts what became of a simplex into the list: itself, or what became of its pieces; it is one again if all of these are closed with the same actions.
    /// False if there is no word about it.
    fn follow(&mut self, x: Simplex, list: &mut Vec<(Mark, Simplex)>) -> bool {
        if !self.cuts.front().is_some_and(|cut| same(&cut.0, &x)) {
            let Some(left) = self.left.pop_front() else { return false };
            let right = same(&left.1, &x) && left.1.sure == left.1.possible;
            list.push(left);
            return right;
        }
        let (from, pieces) = (list.len(), self.cuts.pop_front().expect("the cut of this simplex").1);
        let right = !pieces.is_empty() && pieces.into_iter().all(|piece| self.follow(piece, list));
        if right && list[from..].iter().all(|y| y.0 == Mark::Closed && y.1.possible == list[from].1.possible) {
            let possible = list[from].1.possible;
            list.truncate(from);
            list.push((Mark::Closed, Simplex { possible, sure: possible, ..x }));
        }
        right
    }
}

impl Made {
    /// The part of all mixtures, at most, that changes sides if these simplices take the place of those of the record, and what the volumes differ by. If a
    /// corner moves by the sum d of the absolute differences, no more than the part (K - 1) * d does. The place of a single model has to be the same one.
    fn apart<'a>(&self, others: impl ExactSizeIterator<Item = (Vec<&'a [f64]>, f64)>) -> f64 {
        let k = self.given.len();
        let mine = self.numbers[k..].chunks(k * k).zip(&self.volumes);
        if mine.len() != others.len() || self.volumes.len() != others.len() {
            return f64::INFINITY;
        }
        let one = |((places, &volume), (others, other)): ((&[f64], &f64), (Vec<&[f64]>, f64))| {
            if others.len() != k || others.iter().any(|x| x.len() != k) {
                return f64::INFINITY;
            }
            let far = above(places.iter().zip(others.iter().copied().flatten()).map(|(&x, &y)| apart(x, y)));
            let single = places.chunks(k).all(|x| x == &places[..k]) || others.iter().all(|x| *x == others[0]);
            if far > 0.0 && single { f64::INFINITY } else { above([times((k - 1) as f64, far), apart(volume, other)]) }
        };
        above(mine.zip(others).map(one))
    }

    fn from(&self, simplices: &[Simplex]) -> f64 {
        self.apart(simplices.iter().map(|x| (x.corners.iter().map(|c| &c.place[..]).collect(), x.volume)))
    }
}

/// The determinant of the places of these corners. A model is a direction in the space of the aims, and the density is even over the simplex between these: so
/// this is the part of all mixtures that lies between the corners, with a sign for their order, if the parts of each corner add up to 1.
fn determinant(rows: &[&[f64]], left: u32) -> f64 {
    let Some((row, rows)) = rows.split_first() else { return 1.0 };
    bits(left).zip([1.0, -1.0].into_iter().cycle()).map(|(k, sign)| sign * row[k] * determinant(rows, left & !(1 << k))).sum()
}

impl Guards {
    /// A simplex was cut at a new corner. Do the pieces cover it, each part once?
    ///
    /// Let d_c be the determinant with the new corner in the place of the corner c, with the sign that makes that of the whole positive: the whole times the part
    /// that c has in the new corner. If no part is below 0, the new corner lies in the simplex and the pieces divide it. Else the pieces with d_c > 0 cover the
    /// simplex and what lies between it and the new corner, each part once, and the latter is the sum of the others. So the masses of the pieces and those of the
    /// models in them are apart by no more than the sum of the differences between d_c and the volume of the piece at c, or 0 where there is none.
    ///
    /// A determinant of K rows that add up to 1 is off by at most (K - 1) (K + 2) / 2 roundings, and there are K + 1. Corners whose parts add up to 1 + e change
    /// all of them by the part K * e.
    pub(super) fn cut(&mut self, whole: &Simplex, new: &Rc<Corner>, pieces: &[Simplex]) {
        let (k, mut volumes, mut right) = (whole.corners.len(), vec![None; whole.corners.len()], true);
        for piece in pieces {
            let mut others = (0..k).filter(|&c| piece.corners.len() != k || !Rc::ptr_eq(&piece.corners[c], &whole.corners[c]));
            match (others.next(), others.next()) {
                (Some(c), None) if Rc::ptr_eq(&piece.corners[c], new) && volumes[c].is_none() => volumes[c] = Some(piece.volume),
                _ => right = false,
            }
        }
        let mut rows: Vec<&[f64]> = whole.corners.iter().map(|c| &c.place[..]).collect();
        let off = if single(whole) {
            // Nobody cuts one model. If somebody does, it stays the same one.
            let volume = pieces.iter().map(|x| x.volume).sum::<f64>();
            if new.place == whole.corners[0].place { above([apart(whole.volume, volume), CUT]) } else { f64::INFINITY }
        } else {
            let all = determinant(&rows, (1 << k) - 1);
            let mut parts = vec![apart(all.abs(), whole.volume)];
            for c in 0..k {
                let old = std::mem::replace(&mut rows[c], &new.place);
                parts.push(apart(all.signum() * determinant(&rows, (1 << k) - 1), volumes[c].unwrap_or(0.0)));
                rows[c] = old;
            }
            rows.push(&new.place);
            let beside = rows.iter().map(|row| (row.iter().sum::<f64>() - 1.0).abs()).fold(8.0 * HALF_UNIT, max);
            parts.push(times(times(2.0 * k as f64, beside), whole.volume));
            parts.push(max(CUT, ((k + 1) * (k - 1) * (k + 2)) as f64 * HALF_UNIT));
            above(parts)
        };
        right &= off <= TINY;
        self.lose(if right { off } else { whole.volume });
        self.cuts.work += ((k + 1) * k * k) as u64;
        self.cuts.says(right, off, || format!("a part of {} of all mixtures and its pieces of {:?}, which are off by {off:e}", whole.volume, pieces.iter().map(|x| x.volume).collect::<Vec<_>>()));
    }

    /// May a known cell take the place of a new one? The given beliefs have to be the same ones, with the same likelihoods to the last digit, and so has the
    /// belief in whole numbers. The simplices are the same up to rounding (`Minds::region`), and what changes sides is lost.
    pub(super) fn region(&mut self, known: &Made, new: &Made) -> bool {
        let k = new.given.len();
        let off = known.apart(new.numbers[k..].chunks(k * k).map(|x| x.chunks(k).collect()).zip(new.volumes.iter().copied()));
        let same = known.exact == new.exact && known.given == new.given && off <= TINY;
        self.lose(if same { off } else { 0.0 });
        self.regions.work += (new.numbers.len() + new.volumes.len()) as u64;
        self.regions.says(same, off, || format!("the cell of item {}, whose belief is {:?} in whole numbers and not {:?}, or whose simplices are apart by {off:e}", known.item, known.exact, new.exact))
    }
}

impl Minds {
    /// A new cell holds what it was made for, to the last digit, and keeps the record of it.
    pub(super) fn holds(&mut self, agent: usize, made: Rc<Made>) {
        let (_, id) = self.cell_of(made.item);
        let cell = &mut self.cells[agent].cells[id];
        let right = made.from(&cell.simplices) == 0.0 && cell.exact == made.exact && cell.given == made.given;
        self.guards.lose(if right { 0.0 } else { above(cell.simplices.iter().map(|x| x.volume)) });
        self.guards.regions.work += (made.numbers.len() + made.volumes.len()) as u64;
        self.guards.regions.says(right, 0.0, || format!("the cell of item {} does not hold what it was made for", made.item));
        cell.made = Some(made);
    }

    /// The cell at the start of the game holds every mixture of the K aims once, or the single models at these places, each with the same part.
    pub fn starts(&mut self, item: u32, exact: Option<u32>, k: usize, places: Option<&[Vec<f64>]>) {
        let made = match self.items[item as usize].kind {
            Kind::Cell(id) => self.cells[self.items[item as usize].agent].cells[id as usize].made.clone(),
            _ => None,
        };
        let corner = |c: usize| (0..k).map(|l| if c == l { 1.0 } else { 0.0 }).collect::<Vec<f64>>();
        let wanted: Vec<(Vec<Vec<f64>>, f64)> = match places {
            None => vec![((0..k).map(corner).collect(), 1.0)],
            Some(places) => places.iter().map(|x| (vec![x.clone(); k], 1.0 / places.len() as f64)).collect(),
        };
        let off = made.as_ref().map_or(f64::INFINITY, |made| made.apart(wanted.iter().map(|x| (x.0.iter().map(|c| &c[..]).collect(), x.1))));
        // Without aims one model may stand for all of them (`one_model`).
        let right = made.map_or(exact.is_none(), |made| off <= TINY && made.exact == exact && made.given.len() == k && made.given.iter().all(|g| g.1 == 1.0));
        // The parts of single models add up to 1 but for a rounding of each.
        self.guards.lose(if right { above([if off <= TINY { off } else { 0.0 }, places.map_or(0.0, |x| 2.0 * x.len() as f64 * HALF_UNIT)]) } else { 1.0 });
        self.guards.regions.work += (wanted.len() * k * k) as u64;
        self.guards.regions.says(right, 0.0, || format!("the cell of item {item} is not what the game starts with"));
    }

    /// One simplex of an open cell was cut without a judgment. The cell has its pieces in its place, and the others as they were.
    pub(super) fn recut(&mut self, agent: usize, id: usize, mut had: Vec<Simplex>) {
        let mut ledger = std::mem::take(&mut self.cells[agent].ledger);
        let (now, volume) = (&self.cells[agent].cells[id].simplices, above(had.iter().map(|x| x.volume)));
        let mut right = ledger.cuts.len() == 1 && ledger.left.is_empty();
        if let Some((whole, pieces)) = ledger.cuts.pop_front() {
            right &= had.iter().position(|x| same(x, &whole)).map(|at| had.swap_remove(at)).is_some();
            had.extend(pieces);
        }
        right &= had.len() == now.len() && had.iter().zip(now).all(|(x, y)| same(x, y) && (x.possible, x.sure) == (y.possible, y.sure));
        self.guards.lose(if right { 0.0 } else { volume });
        self.guards.books.work += had.len() as u64;
        self.guards.books.says(right, 0.0, || format!("an open cell with {volume} of all mixtures, one simplex of which was cut"));
    }

    /// After a judgment: every simplex that the cell had is there, or are the parts of its cuts, each once, and each with the actions that its certificate leaves
    /// and closed only if it says so. The share of a part of the cell in its mass is what its simplices hold of the volume.
    pub(super) fn balance(&mut self, x: u32) {
        let (agent, _) = self.cell_of(x);
        let mut ledger = std::mem::take(&mut self.cells[agent].ledger);
        let (had, mut found) = (std::mem::take(&mut ledger.had), Vec::new());
        let whole = above(had.iter().map(|x| x.volume));
        let mut right = had.into_iter().all(|x| ledger.follow(x, &mut found)) && ledger.cuts.is_empty() && ledger.left.is_empty();
        let parts = self.items[x as usize].parts.clone();
        let mut held: Vec<(u32, f64, &[Simplex], f64)> = Vec::new();
        for &(item, share) in parts.as_deref().unwrap_or(&[(x, 1.0)]) {
            held.push((item, share, &self.cells[agent].cells[self.cell_of(item).1].simplices, 0.0));
        }
        for (mark, x) in &found {
            let of = |item: u32| (self.items[item as usize].done, self.items[item as usize].possible) == (*mark == Mark::Closed, x.possible);
            let part = held.iter_mut().find(|part| of(part.0) && part.2.first().is_some_and(|y| same(x, y) && y.sure == x.sure));
            match part {
                Some(part) => (part.2, part.3) = (&part.2[1..], above([part.3, x.volume])),
                None => right = false,
            }
        }
        right &= held.iter().all(|part| part.2.is_empty());
        // A volume and a share are sums of so many numbers, and a share is a quotient.
        let rounding = 4.0 * (found.len() + 1) as f64 * HALF_UNIT * whole;
        let off = if parts.is_none() { 0.0 } else { above(held.iter().map(|part| apart(part.1 * whole, part.3)).chain([rounding])) };
        right &= off <= TINY;
        self.guards.lose(if right { off } else { whole });
        self.guards.books.work += found.len() as u64;
        self.guards.books.says(right, off, || format!("a cell with {whole} of all mixtures, item {x}, does not hold what the cuts and the certificates leave"));
    }

    /// Whether these are the successors of a closed cell after an action, by observation: there is one for each observation that is possible and no other, each
    /// has the belief to which action and observation lead, and holds the models of this cell. Without aims one model may stand for all of them (`one_model`),
    /// and nobody knows the belief.
    pub fn follows(&mut self, x: u32, action: usize, after: &[(u32, u32)]) -> bool {
        let (agent, id) = self.cell_of(x);
        let belief = self.cells[agent].cells[id].exact;
        let seen: Vec<u32> = after.iter().map(|x| x.0).collect();
        let mut right = match belief {
            Some(belief) => self.exact(agent).sees(belief, action, &seen).is_ok_and(|sees| sees),
            None => {
                self.guards.on_bounds += 1;
                true
            }
        };
        let mut apart = Vec::new();
        for &(o, next) in after {
            let made = match self.items[next as usize].kind {
                Kind::Cell(id) => self.cells[agent].cells[id as usize].made.clone(),
                _ => None,
            };
            let Some(made) = made else {
                right &= belief.is_none();
                continue;
            };
            right &= made.item == next && made.exact.is_some() == belief.is_some() && made.exact == self.exact_after(agent, belief, action, o);
            apart.push(made.from(&self.cells[agent].cells[id].simplices));
            self.guards.steps.work += made.numbers.len() as u64;
        }
        let off = above(apart);
        self.guards.lose(if off <= TINY { off } else { 0.0 });
        self.guards.steps.says(right && off <= TINY, off, || format!("what follows the item {x} after action {action}: {after:?} (observation, item), whose models are off by {off:e}"))
    }
}
