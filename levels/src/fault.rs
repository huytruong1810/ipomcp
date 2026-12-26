//! The planted faults (annex 3, section 6). Without the feature `faults` every question is answered with no at compile time.

#[cfg(feature = "faults")]
mod on {
    use std::cell::Cell;
    thread_local!(static NOW: Cell<&'static str> = const { Cell::new("") });

    pub fn set(name: &'static str) {
        NOW.with(|now| now.set(name));
    }

    pub fn fault(name: &str) -> bool {
        assert!(super::NAMES.contains(&name), "no such fault: {name}");
        NOW.with(|now| now.get() == name)
    }
}

#[cfg(feature = "faults")]
pub use on::{fault, set};

#[cfg(not(feature = "faults"))]
#[inline(always)]
pub const fn fault(_: &str) -> bool {
    false
}

#[cfg(feature = "faults")]
pub const NAMES: [&str; 29] = [
    "the level of j is drawn again at every step",
    "agent 0 does not learn",
    "agent 0 knows the level of j",
    "j does not learn",
    "a level-1 j holds agent 0 for noise",
    "j plans only to the end of the game",
    "a model within a plan looks no further than the plan",
    "agent 0 plans H steps at every step",
    "ties are broken for each hidden level by itself",
    "agent 0 takes only the first of the best actions",
    "j and all models take only the first",
    "small probabilities are dropped",
    "a lost agent 0 is random for one step only",
    "a lost agent goes on with its old belief",
    "the first reward is discounted",
    "no reward is discounted",
    "the tiger stays when a door is opened",
    "the growl tells where the tiger was",
    "the creak tells nothing",
    "the UAV catches the target before it moves",
    "the runner moves although it is caught",
    "the chaser looks where it looked before",
    "the end of the game is not noticed",
    "a value exactly at the limit of a tie is left out",
    "the limit of a tie does not grow with the value",
    "the limit of a tie shrinks with a small value",
    "the rescue uses the planner's belief",
    "a line is there twice",
    "a line is missing",
];
