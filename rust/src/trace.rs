//! The events of port/trace.py, printed to standard error. Without `--features trace` this compiles to nothing.
//!
//! `IPOMCP_TRACE` chooses the kind: `draws` (random streams, already printed by `rng`) or `solves` (to be printed by the solvers, in the
//! format of port/trace.py).

/// Prints one event of the given kind. `line` runs only in a trace build whose kind is chosen.
#[inline(always)]
pub fn event(kind: &str, line: impl FnOnce() -> String) {
    #[cfg(feature = "trace")]
    {
        use std::sync::LazyLock;
        static CHOSEN: LazyLock<String> = LazyLock::new(|| std::env::var("IPOMCP_TRACE").unwrap_or_default());
        if *CHOSEN == kind {
            eprintln!("{}", line());
        }
    }
    #[cfg(not(feature = "trace"))]
    let _ = (kind, line);
}
