# State of the port

Continue from here after a break. `port/PASSED.tsv` lists what has been verified.

## Plan

One crate, one binary (`rust/`). Modules, in the order they are built:

| Module | Python | Package |
|---|---|---|
| `pyval.rs` | `stable_value`, `repr`, JSON of domain values | 2 |
| `domains.rs` | `domains/` as native kernels (`Native` trait), agent 0 = "i", 1 = "j" | 2 |
| `physics.rs` | `Tables<D>`: states and observations interned in the order met, laws memoized per (state, joint action); `dyn Physics` for the planners | 2 |
| `dump.rs` | the texts of `port/golden/*.py` | 2, 4 |
| `intmcp/` | `baselines/intmcp.py`, the authors' `tree/nst.py`, histories as tries | 3 |
| `belief.rs` | models, beliefs (own atom order + content id), digests, canonical order | 4 |
| `filter.rs` | exact, compressed and published particle filters | 4, 6 |
| `ctx.rs` | the solver bank: one context per decision owning every cache; solvers dispatched by (agent, level) | 5 |
| `exact.rs` | `reference/best_response.py`, `exact_agent.py`, `reference` command | 5 |
| `rts.rs` | `baselines/rts.py` | 6 |
| `mcts/` | `planning/` | 7 |
| `intmcp/pe.rs` | `baselines/intmcp_pe.py`, the authors' `envs/pe/` | 8 |
| `episodes.rs` | `experiments/online_episodes.py` | 9 |
| `batch.rs` | `ipomcp batch` | 7 (section 7) |

Order of work: 2, 3, 4, 5, 6, 7, 8, 9, then speed and memory, then the batch command and SPEED.md.

## Packages

| | Package | State |
|---|---|---|
| 1 | Random streams and sums | passed |
| 2 | Domains and canonical texts | passed: `check.sh domain` equal for uav, tiger-joint, rc-cap3, rc-cap4, rc-cap7, pe-r2-c26, pe-r59-c35, wumpus3 20000 |
| 3 | I-NTMCP on our domains, `decide` | |
| 4 | Beliefs, digests, filters | |
| 5 | Exact solver, `reference` | |
| 6 | IPF + RTS | |
| 7 | Our planner (`planning/`) | |
| 8 | I-NTMCP on the authors' Pursuit-Evasion model | |
| 9 | Episodes | |
| | Speed, memory, batch command | |

## In progress

Package 3.

## Decided differently from the design, and why

- Rewards are stored with each transition outcome (`Trans { to, p, r: [r_i, r_j] }`): every domain's reward is a function of (s, a, s'), and every caller
  asks for it right after the transition.

## Open questions

## Dec 16, late
- Package 3 (I-NTMCP, our kernels) passed up to 60 s: tiger 83, rc 82, uav 1654, wumpus 305 rows equal; first 20 equal again after the model refactor. Dearer rows not yet run.
- Package 8 (I-NTMCP on the authors' PE model, rust/src/intmcp_pe.rs) equal on the first 5 of 400 rows; the rest of the list not yet run.
- Next: run intmcp_pe in full and the dearer I-NTMCP rows in the background, then package 4 (beliefs). Packages 4 to 7, 9 and section 7 (SPEED.md, batch) not started; exact.rs, decide.rs, batch.rs are stubs.

## Dec 17, early
- Packages 3 and 8 passed in full (all 3,737 I-NTMCP rows of the five lists equal), with the binary of 55e013b.
- `ipomcp batch TASKS OUT.jsonl --threads N [--planner P] [--files]` works for I-NTMCP (rust/src/batch.rs); `port/batch_check.sh` checks it
  against stored rows (150 of 150 equal, a second run adds nothing). Job tables (GROUP, OUTPUT, COMMAND, ...) are read as they are; the tag is OUTPUT.
- Package 4 passed: check.sh beliefs equal for uav 2 0 3, uav 2 1 5, tiger-joint 3 0 2, wumpus3 2 1 3, rc-cap7 2 1 6, pe-r2-c26 2 0 4.
- Package 5 (rust/src/exact.rs): exact_rc, exact_wide, exact_wumpus equal in full; exact_uav, exact_tiger, exact_pe equal up to 60 s, their dearer rows still to run.
- Package 6 (rust/src/rts.rs: published filter, RTS, hierarchy): every list equal up to 60 s; dearer rows still to run. The advance that rts.py makes and throws away in tree_step is kept (equal also where it raises).
- Package 9 written (rust/src/episode.rs) for the intmcp, ipf and exact arms; mcts arms wait for package 7.
- Order of work from the owner (LOG, Dec 17 02:03): batch, then packages 4, 5, 6, 9, and 7 last.
- Decision: the filter's policy provider is a context trait (belief::Ctx) instead of a stored closure, since a modeled policy (the exact
  solver) updates beliefs with the same filter. Caches are keyed by content and keep the first object, without size limits, except the exact
  solver's value and branch caches, which are cleared when they reach --reference-cache entries (cost only).

## Dec 17, morning

- Package 6 equal up to 60 s on every IPF list (commit 875d4fe).
- Package 7 (rust/src/planner.rs: our planner with `--profile certified`, modeled levels resolved and predicted by their plausible sets,
  the I-FIB tables, probability-weighted scoring, the deviation bound, the wide prior): every mcts list equal up to 60 s. Written from the
  committed Python (main 0543d98); the level-1 option the owner is adding is not in it yet.
- make_gates.py matched rows to problems by (domain, level, horizon, seed, steps, digest); problems with a given history share that key,
  so 5,572 rows of mcts_wide had another problem's file. Rows now pick the problem their file name gives. verify.py got `--recheck`
  (runs today's Python on a row that differs from the stored one).
- Package 9: the episode command plays our planner too; 30 of 30 episodes of the other arms were equal before that.
- Still to run: the dear rows (above 60 s) of every list, SPEED.md, the owner's level-1 option.
- Dec 17, 05:30: rows above 60 s. Equal in full: every intmcp list, ipf_rc/tiger/uav/wumpus/wide, mcts_tiger/rc, exact_rc/wide/wumpus.
  The first pass at 6 jobs had 71 memory kills (2,500 MB scope); ipf_pe, mcts_wumpus, mcts_pe, mcts_wide, exact_tiger, exact_pe,
  exact_uav, mcts_uav run again above 60 s at 3 jobs (output in the session scratchpad, above60b.txt). No value differed anywhere.
- Memory (commit 75efb93): equal beliefs in the same order share one object; content ids from a 128-bit hash; flat kernels and branch
  bounds. `IPOMCP_MEMSTATS=1` prints table sizes of our planner's decision.
- port/speed.sh writes SPEED.md (20 rows per list, Python and port on each row in turn); run it when the machine is quiet.

## Dec 17, 07:30 (written while the dear-row rerun holds the lock)

- Owner's order (LOG 05:32): (1) the I-NTMCP part of b523288, then commit and write the hash in LOG; (2) our planner at 0c3c3a9,
  checked against level0_law_20261217/jobs_ab.tsv rows tagged ":new:" only; (3) batch for rts/mcts; (4) open rows above 60 s.
  The new reference tables are sealed: print equal or different and field names only.
- Dec 17, 08:10: the I-NTMCP part is committed on its own (the planner's new code set aside in the session scratchpad,
  planner_0c3c3a9.rs, and restored after the commit). jobs_intmcp_all.tsv 1,880 of 1,880 equal; episodes 48 of 48.
- Written:
  - I-NTMCP: returned_action, --intmcp-refill forced|matching (streams 2^40 + seed and 2^41 + seed, counts per level),
    --intmcp-uct-c (in the job table, not in any stored list before).
  - Our planner at 0c3c3a9: ifib-level0 tables, charged levels with repeated decisions and updates, decision_policy, settled and
    rounding row fields, tighten with its gap, rounding in every set test, closed two-step histories, observation order of
    continuation laws, --planner-cache (recorded when not 4096). The planner before it is in scratchpad planner_0543d98.rs and in git.
  - b523288 belief parts: one zero in stable floats; a policy's sum within 2^-52 of one. The kernel check of the finite filter
    (transitions and observations) is not in the port: the port never checks kernels; it only matters where Python would refuse one.
- port/verify.py takes a job table (a .tsv path below the stored results): flags from the command, OUT as the stored row; a row without
  a stored row counts as different; PASSED lines carry the binary's SHA-256 (first 16 hex digits).
- After the rerun reaches mcts_uav it is stopped (old code of our planner, superseded by 0c3c3a9).

## Dec 17, 08:20

- I-NTMCP part of b523288 committed alone as 4c9dd59 (LOG 07:53); the owner builds the curves' binary from it.
- Our planner now follows main 78dc2cf (0c3c3a9 + b523288 + ec027c5 + cd64d58 + 78dc2cf): the 0c3c3a9 parts listed above, plus the
  row field searches (root, modeled, solves per phase: updates, decision; why each search ended), --cold for mcts, rts and reference
  (every store emptied after the replay; "cold": true), failed_in / failed_cpu_seconds / searches on a lost belief, searches_i in
  episode rows, the residual test fsum(p..., -1) within 2^-52, and episode arms refusing --cold. Not ported: --ladder and --count-work
  (refused, as before).
- Checks: level0_law_20261217/jobs_ab.tsv ":new:" rows (0c3c3a9) 2,492 of 2,492 equal (searches and failed_in allowed as new fields);
  Python 78dc2cf exported to the scratchpad (py78/src) against the port on 100 sampled A/B rows (half --cold) and 76 cold rows of
  IPF, reference and mcts lists: all equal, key order included; episodes 48 of 48 against Python 78dc2cf (EPISODES_KEPT).
- The owner's reference rows for 78dc2cf (caps_20261217/jobs_caps_M*.tsv) were not written yet at 08:15.
- The old mcts gate lists (made from rows of 0543d98) no longer apply to our planner.
