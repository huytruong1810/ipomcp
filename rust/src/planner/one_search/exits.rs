//! `pe-r2-v1-exits`: a made variant of Pursuit-Evasion in which the runner may leave by any of its exits.
//!
//! In the domain the runner is set on one exit, which it knows and the chaser does not; reaching another one means nothing. Here the game ends at
//! every exit, and what each of them is worth to the runner is left to its aims (`exit56x300` in `aims.rs`). Everything else is the domain's. In a
//! state the place of the runner's exit is -1.

use std::rc::Rc;

use crate::domains::{Joint, Native, PeState, PursuitEvasion, NO_DIR};
use crate::physics::{Physics, Tables};
use crate::pyval::{s, V};

const ANY: i64 = -1;

pub struct AnyExit {
    pub game: PursuitEvasion,
}

/// The variant of this made start of the domain.
pub fn physics(name: &str) -> Result<Rc<dyn Physics>, String> {
    let made = super::super::variants::physics(name)?;
    let game = &made.as_any().downcast_ref::<Tables<PursuitEvasion>>().ok_or_else(|| format!("{name} is no pursuit"))?.native;
    let game = PursuitEvasion { runner_start: game.runner_start, chaser_start: game.chaser_start, goals: game.goals.clone(), fov: game.fov.clone(), walls: game.walls.clone() };
    Ok(Rc::new(Tables::new(AnyExit { game }, &format!("{name}-exits"))))
}

impl AnyExit {
    /// The state of the domain in which the runner is set on the exit where it stands, or on another one if it stands at none.
    fn set(&self, state: &PeState) -> PeState {
        let goals = &self.game.goals;
        (state.0, state.1, state.2, state.3, if goals.contains(&state.0) { state.0 } else { goals[0] })
    }
}

impl Native for AnyExit {
    type S = PeState;
    fn identity(&self) -> (&'static str, &'static str, V) {
        let (module, class, attributes) = self.game.identity();
        let V::Dict(mut attributes) = attributes else { unreachable!() };
        attributes.push((s("any_exit"), V::Bool(true)));
        (module, class, V::Dict(attributes))
    }
    fn actions(&self, agent: usize) -> &'static [&'static str] {
        self.game.actions(agent)
    }
    fn initial(&self) -> Vec<(PeState, f64)> {
        vec![((self.game.runner_start, self.game.chaser_start, NO_DIR, NO_DIR, ANY), 1.0)]
    }
    fn transition(&self, state: &PeState, joint: Joint) -> Vec<(PeState, f64)> {
        self.game.transition(state, joint)
    }
    fn observation(&self, following: &PeState, joint: Joint, agent: usize) -> Vec<(V, f64)> {
        self.game.observation(following, joint, agent)
    }
    fn reward(&self, state: &PeState, joint: Joint, following: &PeState, agent: usize) -> f64 {
        self.game.reward(state, joint, &self.set(following), agent)
    }
    fn terminal(&self, state: &PeState) -> bool {
        self.game.terminal(&self.set(state))
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        self.game.reward_bounds(agent)
    }
    fn all_observations(&self, agent: usize) -> Vec<V> {
        let mut out = Vec::new();
        for seen in self.game.all_observations(agent) {
            let V::Seq(mut parts) = seen else { unreachable!() };
            if agent == 1 {
                *parts.last_mut().expect("the exit") = V::Int(ANY);
            }
            let seen = V::Seq(parts);
            if !out.contains(&seen) {
                out.push(seen);
            }
        }
        out
    }
    fn value(&self, state: &PeState) -> V {
        self.game.value(state)
    }
}
