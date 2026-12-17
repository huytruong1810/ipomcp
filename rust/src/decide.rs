//! `decide` with `--planner mcts` (our planner) or `--planner rts` (IPF + RTS).

use serde_json::{Map, Value as J};

use crate::run::{Args, Problem};

pub fn decide(_problem: Problem, planner: &str, _args: &Args) -> Result<Map<String, J>, String> {
    Err(format!("unimplemented: --planner {planner}"))
}
