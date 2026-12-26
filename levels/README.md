# The first program of the levels experiment

Exact returns of six planners of agent 0 when j's level is drawn from several, by `RULES_FINAL.md` and its three annexes. The games are those of `../rust` (commit 1c44295, unchanged).

| Where | What |
|---|---|
| `src/game.rs` | the games as tables in whole numbers |
| `src/solve.rs` | models, beliefs, plans, ties |
| `src/play.rs` | the return of a planner in the real game |
| `src/block.rs` | the 36 + 6 lines of a problem, checks 2 to 9, files |
| `src/work.rs` | one problem under the limits of memory and terms |
| `src/examples.rs`, `src/fault.rs` | worked examples and test games of annex 2; the 29 faults of annex 3 (only with `--features faults`) |
| `src/old.rs` | values against the exact solver of 1c44295 |
| `after/drive.py` | runs a domain, the trial's search for the horizon included |
| `after/compare.py` | holds the blocks of the two programs against each other |
| `after/paper_numbers.py`, `after/same_numbers.py` | the numbers of annex 3, section 5; those of two authors compared |
| `after/tables.py` | tables, sentences and the figure (needs matplotlib); `after/try_tables.py` shows them with invented lines |

**How terms are counted.** What can follow a pair (state, model of the other agent) and an own action is worked out once and kept as a row. A term is counted for each summand when a row and an expected reward are worked out, and again each time a row's entry is used in a sum, in plans and in the evaluation. Entries of the same next pair are joined in a row, and observations that tell the same are joined, so fewer summands are added than annex 2 writes down; those really added are counted. The terms of one step are counted together. If they would pass the limit, the program stops there, no result of the step is used, and the record holds the number before this step.

**Rounding.** Probabilities and rewards are whole numbers over a common denominator and are rounded once, when a row is made. Beliefs are recognized as equal by remainders of the whole numbers, never by their doubles. A gap between 0.9 and 1.1 times the limit of a tie is decided in whole numbers. All other sums are made in doubles.

**Tests**

    cargo test --release; levels examples
    cargo build --release --features faults; levels faults
    levels against-old PROBLEMS ID H      levels digits PROBLEMS ID H MODELS      python3 -B after/test_after.py

None of them prints a return of a problem of the three domains.
