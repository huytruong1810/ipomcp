//! The exact I-POMDP solver (`reference/`) and the `reference` command.

use serde_json::{Map, Value as J};

use crate::run::Args;

pub fn reference_command(_args: &Args) -> Result<Map<String, J>, String> {
    Err("unimplemented: reference".into())
}
