//! The certificate of a cell.
//!
//! What `cells.rs` says about a simplex of models is worked out in doubles, from things that are shared and stored: beliefs, charts, tiles, fronts, plans,
//! cells that were made before. It says of some first actions that they are the best ones nowhere in the simplex, and at last that those that are left are best
//! everywhere. All of this is a proposal. The models act by it, and agent i's bounds use it, only if `exact.rs` says the same, in doubles with a proven error
//! or else in whole numbers, of exactly this simplex at exactly this history:
//! - the *history*: the belief of the cell in whole numbers goes with it from the start, action by action and observation by observation (`Cell::exact`);
//! - the *simplex*: its corners are the doubles that the cell holds, taken as the fractions that they are;
//! - the *actions*: those that are left are the best ones at every inner point, and no others are;
//! - the *models*: every part of a cell that is closed has a certificate for its actions, and the parts are the whole, each once (`regions.rs`).
//!
//! What is not certified stays open. What rounding moves over a line is booked as lost: a part of the density, by its share of all mixtures. Agent i holds
//! every mixture of the given beliefs for equally likely, whatever the state. Where nothing is lost that stays so within a cell after every history: its models
//! have acted alike, and what the other agent observes does not depend on what it believes, so the history is as likely under one of them as under another. A
//! model in a lost part may have acted in another way than the cell says. But whether a model ever comes into such a part depends on nothing but its weights. So
//! all of these models together are no more than the part `Guards::lost` of the density, as it was before anything happened. How likely they are after what agent
//! i has seen is another question: `Minds::lost` answers it, and the margins carry it.
//!
//! There are whole numbers only between the aims of `aims.rs`. In other cells the proposals rest on a bound: an action is out if it is behind a plan at every
//! corner by more than all that rounding can do (`Minds::near`), and several actions are accepted only if the laws of the domain are the same for all of them,
//! digit by digit, in every state that a model of the cell holds possible. `Guards::on_bounds` counts whatever is accepted without whole numbers, here and
//! elsewhere.
//!
//! A single model takes actions for equally good up to 1e-9 (`exact::TIE_TOLERANCE`), far more than rounding. So its certificate is for this set, also if it is
//! one action.

use super::exact::NoAnswer;
use super::regions::single;
use super::*;
use crate::num::min;
use crate::planner::one_search::aims::Aims;
use crate::planner::one_search::guards::times;

/// So much of all mixtures a certificate may leave out at one simplex: in doubles no more than rounding does, in whole numbers a part that nobody notices, and
/// if that will not do, what the program calls too small to be worked on.
const LEFT_OUT: [(bool, f64); 3] = [(true, 1.0 / (1u64 << 47) as f64), (false, 1.0 / (1u64 << 36) as f64), (false, SMALL[0])];

impl Minds {
    pub(super) fn exact(&mut self, agent: usize) -> &mut Exact {
        let side = &self.side[agent];
        let new = || Box::new(Exact::new(side.physics(), agent, self.gamma, self.horizon, self.largest[agent]));
        self.cells[agent].exact.get_or_insert_with(new)
    }

    fn exact_products(&self, agent: usize) -> u64 {
        self.cells[agent].exact.as_ref().map_or(0, |x| x.products)
    }

    /// The belief of all models between these corners in whole numbers, if the corners are one belief over the places with one aim after the other.
    pub fn exact_start(&mut self, agent: usize, corners: &[Vec<(u32, f64)>]) -> Option<u32> {
        let aims = self.side[agent].physics().as_any().downcast_ref::<Aims>()?.count();
        let one = |k: usize| corners[0].iter().zip(&corners[k]).all(|(x, y)| (x.0 + k as u32, x.1.to_bits()) == (y.0, y.1.to_bits()));
        if corners.len() != aims || !(0..aims).all(|k| corners[k].len() == corners[0].len() && one(k)) || corners[0].iter().any(|x| x.0 as usize % aims != 0) {
            return None;
        }
        self.exact(agent).first(&corners[0]).ok()
    }

    /// The same after an action and an observation.
    pub(super) fn exact_after(&mut self, agent: usize, belief: Option<u32>, action: usize, observation: u32) -> Option<u32> {
        belief.and_then(|belief| self.exact(agent).after(belief, action, observation).ok())
    }

    /// All models of a cell seem to believe the same. May one model take their place? With other aims they never do. Without aims it acts for all of them, but
    /// it takes actions for equally good that are not: `Minds::merged` looks at that at the end of a decision.
    pub(super) fn one_model(&mut self, agent: usize, belief: u32, whole: Option<u32>) -> bool {
        let aims = whole.is_some() || self.side[agent].physics().as_any().is::<Aims>();
        self.cells[agent].merged.insert(belief);
        self.guards.on_bounds += !aims as u64;
        self.guards.points.says(!aims, 0.0, || format!("one model with the belief {belief} for models with different aims"))
    }

    /// Whether the single models that stand for a part of a density do what all of it does: one action that is ahead by more than the tolerance, or several
    /// that are the same action.
    pub fn merged(&mut self, agent: usize) -> bool {
        let beliefs: Vec<u32> = self.cells[agent].merged.iter().copied().collect();
        beliefs.into_iter().all(|belief| {
            let Some(item) = self.points[agent].get(&belief).map(|&x| &self.items[x as usize]).filter(|x| x.done && x.possible.count_ones() > 1) else { return true };
            let (actions, states) = (item.possible, self.floor[agent].support(belief));
            let same = states.iter().all(|x| self.exact(agent).one_law(x.0, actions));
            self.guards.points.says(same, 0.0, || format!("the belief {belief} of a part of the density, at which the actions {:?} are level up to 1e-9", bits(actions).collect::<Vec<_>>()))
        })
    }

    /// The doubles say that some first actions are nowhere the best ones in a simplex, and if it is `closed` that those that are left are best everywhere. What
    /// becomes of it.
    pub(super) fn certify(&mut self, agent: usize, cell: usize, x: &mut Simplex, closed: bool) -> Mark {
        let mark = self.certificate(agent, cell, x, closed);
        self.cells[agent].ledger.left.push_back((mark, x.clone()));
        mark
    }

    fn certificate(&mut self, agent: usize, cell: usize, x: &mut Simplex, closed: bool) -> Mark {
        let (actions, new) = (x.possible, x.sure & !x.possible);
        if !closed && new == 0 {
            return Mark::Open;
        }
        let (exact, single) = (self.cells[agent].cells[cell].exact, single(x));
        let places: Vec<&[f64]> = x.corners.iter().map(|c| &c.place[..]).collect();
        let volume = x.volume;
        // How much of the density is left out: the least that will do. What is too small to be worked on may be left out as a whole.
        let part = |exact: &mut Exact, belief: u32| {
            for (doubles, room) in LEFT_OUT {
                let room = if volume > 0.0 { min(room / volume, 1.0) } else { 1.0 };
                let found = match closed && actions.count_ones() > 1 {
                    true if doubles => None,
                    true => exact.settled(belief, &places, actions, room)?,
                    false => exact.nowhere(belief, &places, x.sure & !actions, room, doubles)?,
                };
                if let Some(share) = found {
                    return Ok(Some(times(share, volume)));
                }
            }
            Ok((volume <= SMALL[0]).then_some(volume))
        };
        let before = self.exact_products(agent);
        let found: Result<Option<f64>, NoAnswer> = match exact {
            Some(belief) if single => self.exact(agent).of_one(belief, places[0]).map(|set| (if closed { set == actions } else { set & new == 0 }).then_some(0.0)),
            Some(belief) => part(self.exact(agent), belief),
            None if closed && single => Err(NoAnswer("a single model without a belief in whole numbers")),
            None if closed && actions.count_ones() > 1 => {
                self.guards.on_bounds += 1;
                let given = self.cells[agent].cells[cell].given.clone();
                let states: Vec<u32> = given.iter().filter(|g| g.1 > 0.0).flat_map(|g| self.floor[agent].support(g.0).iter().map(|x| x.0).collect::<Vec<_>>()).collect();
                Ok(states.iter().all(|&s| self.exact(agent).one_law(s, actions)).then_some(0.0))
            }
            None => {
                self.guards.on_bounds += 1;
                Ok(Some(0.0))
            }
        };
        let whole = self.exact_products(agent) - before;
        let (lost, why) = found.map_or_else(|none| (None, none.0), |found| (found, "not certified"));
        let guards = &mut self.guards;
        let guard = if single { &mut guards.singles } else if !closed { &mut guards.masks } else if actions.count_ones() == 1 { &mut guards.alone } else { &mut guards.ties };
        let set = |x: u32| bits(x).collect::<Vec<_>>();
        guard.whole += whole;
        let passes = guard.says(lost.is_some(), lost.unwrap_or(0.0), || format!("{} the actions {:?} of {:?}, belief {exact:?} in whole numbers, corners {places:?}: {why}", if closed { "closed with" } else { "open with" }, set(actions), set(x.sure)));
        if !passes {
            // Everything that was possible is so again.
            x.possible = x.sure;
            return Mark::Refused;
        }
        guards.lose(lost.unwrap_or(0.0));
        x.sure = actions;
        if closed { Mark::Closed } else { Mark::Open }
    }

    /// The largest probability that agent i was in one of the parts of the density that are lost and has seen what it has, rounded up: from these masses at the
    /// start, after these steps. The other agent's law there may be any.
    pub fn lost(&self, start: &[(u32, f64)], steps: &[(usize, u32)]) -> f64 {
        if self.guards.lost == 0.0 {
            return 0.0;
        }
        times(self.guards.lost, self.cells[1].exact.as_ref().map_or(1.0, |x| x.chance(start, steps)))
    }
}
