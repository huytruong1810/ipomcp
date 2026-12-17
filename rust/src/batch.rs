//! `ipomcp batch TASKS.jsonl OUT.jsonl --threads N`: many decisions in one process, one thread per decision.

use std::cell::Cell;

thread_local!(static IN_BATCH: Cell<bool> = const { Cell::new(false) });

/// Whether this thread runs a decision of a batch (CPU time is then the thread's).
pub fn in_batch() -> bool {
    IN_BATCH.with(Cell::get)
}
