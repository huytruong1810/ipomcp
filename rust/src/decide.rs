//! `decide` with `--planner mcts` (our planner) or `--planner rts` (IPF + RTS).

use serde_json::{Map, Value as J};

use crate::run::{Args, Problem};

pub fn decide(problem: Problem, planner: &str, args: &Args) -> Result<Map<String, J>, String> {
    match planner {
        "rts" => crate::rts::decide(&problem, args),
        "mcts" => crate::planner::decide(&problem, args),
        "one-search" => crate::planner::one_search::decide(&problem, args),
        _ => Err(format!("unimplemented: --planner {planner}")),
    }
}
