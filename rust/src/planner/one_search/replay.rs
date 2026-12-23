//! Agent i's exact nested belief after a history, for every method in one place. The update is the exact filter's (`belief::advance`), term by
//! term. Only the sets of best actions of the other agent's models come from this search, which proves them, instead of the exact solver: so
//! the belief is the same to the last bit, and its digest as well.

use std::rc::Rc;

use super::{bits, Config, Cap, Counts, Minds};
use crate::belief::{self, Ctx, Error, FilterState, Model};
use crate::exact::{self, REFERENCE_BRANCHES};
use crate::physics::Physics;

/// The exact filter with this search behind it.
pub struct Replay {
    pub minds: Minds,
    filter: FilterState,
}

impl Replay {
    /// `batch`: a model above level 1 is solved as `Config::batch` solves it.
    pub fn new(physics: &Rc<dyn Physics>, horizon: usize, gamma: f64, cap: Cap, batch: bool) -> Replay {
        let mut minds = Minds::new(physics, horizon, gamma, Config { batch, ..Config::default() });
        minds.cap = cap;
        Replay { minds, filter: FilterState::exact(REFERENCE_BRANCHES) }
    }
}

impl Ctx for Replay {
    fn filter(&mut self) -> &mut FilterState {
        &mut self.filter
    }

    fn policy(&mut self, model: &Rc<Model>) -> Result<Vec<(usize, f64)>, Error> {
        let item = self.minds.item_of(model)?;
        if self.minds.config.batch { self.minds.solve(item)? } else { self.minds.close(item)? }
        let set = self.minds.items[item as usize].possible;
        let p = 1.0 / set.count_ones() as f64;
        Ok(bits(set).map(|a| (a, p)).collect())
    }
}

/// The belief of agent i, (its action, its observation) for each step so far, and the work of the searches behind it. `cap` stops it; `batch` as above.
pub fn replayed(physics: &Rc<dyn Physics>, level: usize, horizon: usize, gamma: f64, history: &[(usize, u32)], cap: Cap, batch: bool) -> Result<(Rc<Model>, Counts), Error> {
    let mut replay = Replay::new(physics, horizon, gamma, cap, batch);
    let model = history.iter().try_fold(exact::build(physics, level), |model, &(a, o)| belief::advance(&mut replay, &model, a, o, Some(false)))?;
    Ok((model, replay.minds.counts))
}
