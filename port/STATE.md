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
- Decision: the filter's policy provider is a context trait (belief::Ctx) instead of a stored closure, since a modeled policy (the exact
  solver) updates beliefs with the same filter. Caches are keyed by content and keep the first object, without size limits, except the exact
  solver's value and branch caches, which are cleared when they reach --reference-cache entries (cost only).

## Dec 17, morning

- Package 6 equal up to 60 s on every IPF list (commit 875d4fe).
- Package 7 (rust/src/planner.rs, our planner with `--profile certified`): every mcts list equal up to 60 s, written from the Python
  of main 0543d98.
- make_gates.py matched rows to problems by (domain, level, horizon, seed, steps, digest); problems with a given history share that key,
  so 5,572 rows of mcts_wide had another problem's file. Rows now pick the problem their file name gives. verify.py got `--recheck`
  (runs today's Python on a row that differs from the stored one).
- Package 9: the episode command plays our planner too.
- Rows above 60 s, equal in full: every intmcp list, every ipf list, mcts_tiger/rc/pe/wide (old planner), exact_rc/wide/wumpus/tiger/pe.
  The first pass at 6 jobs had memory kills in the 2,500 MB scope; the killed rows passed when run with fewer jobs. No value differed.
  mcts_wumpus and mcts_uav above 60 s were not finished with the old planner, which the new one replaces.
- Memory (commit 75efb93): equal beliefs in the same order share one object; content ids from a 128-bit hash; flat kernels and branch
  bounds. `IPOMCP_MEMSTATS=1` prints table sizes of our planner's decision.
- port/speed.sh writes SPEED.md (20 rows per list, Python and port on each row in turn); run it when the machine is quiet.

## Dec 17, later morning

- Commit 4c9dd59: I-NTMCP as of main b523288: returned_action, `--intmcp-refill forced|matching` (streams 2^40 + seed and
  2^41 + seed, counts per level), `--intmcp-uct-c` (decide and episode arms); one encoding of both zeros in stable floats.
  Gate: 1,880 of 1,880 rows of the I-NTMCP check table equal; the five intmcp lists equal with returned_action as the only new field.
- Commit c200464: our planner as of main 78dc2cf: ifib-level0 tables, closed two-step histories, charged levels with repeated updates
  and decisions, decision_policy (settled, rounding), tighten with its gap, the rounding allowance in every set test, observation order
  of continuation laws, `--planner-cache`, the row field searches (root, modeled, solves per phase), `--cold` for mcts, rts and
  reference, failed_in / failed_cpu_seconds / searches on a lost belief, searches_i in episodes, the residual test fsum(p..., -1).
  Gates: the 2,492 reference rows of 0c3c3a9 equal (searches and failed_in allowed as new fields); Python 78dc2cf against the port on
  176 sampled rows (cold ones included) equal in every field and in key order; episodes 48 of 48 against Python 78dc2cf.
- Not ported: `--ladder` and `--count-work` (refused); the 2^-52 check of transition and observation kernels in the finite filter
  (the port never checks kernels; it matters only where Python refuses one).
- port/verify.py and port/batch_check.py take a job table (TAG, OUT, COMMAND) as a gate; `--allow-extra FIELD` for rows of older code.
  PASSED lines name the binary by the first 16 hex digits of its SHA-256.
- Wumpus with exact beliefs at k = 3, 4 needs about 1 GB per decision in the port.
- Release 11 (main a004ca3): every planner's failure row records failed_in and failed_cpu_seconds; in the port for IPF + RTS
  (our planner had it). Python a004ca3 against the port: 53 IPF rows that fail (cold ones included) and 40 mcts rows, all equal.
- Every exact list is now equal in full (exact_uav above 60 s: 431 of 431; exact_pe's last row passed alone).
- IPF + RTS own-seed rows: 1,659 of 1,659 equal (commit 7dd4895).
- Next: the reference rows of release 11 for our planner when they exist; the IPF + RTS check table when it exists;
  SPEED.md (port/speed.py now names the Python it ran; it retries while the host lacks memory).

## Dec 17, afternoon

- Fixed: `bounds_widened` was written in action order; Python writes it in the order of `bounds` (evaluated actions, then untried). Values
  were equal. verify.py now compares the order of keys inside every field and the order of the fields.
- New: `--compression head-tail` for our planner with particles (belief.rs `head_tail`, losses per compressed belief, cleared with the
  filter's caches; planner.rs `compression_bound` and the reference of the searched model over the bank's laws; row fields
  `compression`, `compression_slack`, `max_loss`, `bounds_compression_widened`, `q_searched_uncompressed`,
  `bounds_compression_widened_contain_searched`, `..._contain_reference`). IPF + RTS and exact beliefs refuse it as Python does;
  episodes refuse it.
- Checked against Python release 11 on beliefs of our own: 49 head-tail rows equal (44 with a recorded loss), 2 refusals alike,
  1 not compared (Python above 2.5 GB); 27 rows without compression equal; exact and IPF lists equal up to 5 s.

## Dec 17, evening

- Timing builds (none in the accuracy gate): 4e483ab on rust-port, the trace of the exact solver's stores before and after
  clearing, at the solve's start and end beside the row's clock readings, with a warm and a skip-clear control (environment
  variables, never in production). 16bc63c on 4a6392a, local branch timing-ipf, not pushed: IPF + RTS stops its success
  clock after the policy is chosen, as Python does; for the IPF timing stream only.
- The timing drafts (task streams, stages of IPF + RTS, the window's controller) are proposals outside this repository;
  nothing of them runs here.

## Dec 18

- No Rust change. The gate's checks, the stages of IPF + RTS and the timing drafts are proposals outside this repository,
  reviewed there; none of them runs here.
- The timing builds stay as on Dec 17: 4e483ab (rust-port) and 16bc63c (local branch timing-ipf, on 4a6392a). Their
  qualification runs, and the diagnostic build for the loss tests, wait for the review and the owner's builds; the timing
  deadline is Dec 23, 12:00.
- Afternoon: the gate's change set reached its fourth version and the timing drafts theirs, each frozen in a folder of its own
  outside this repository. Release builds of 4e483ab and 16bc63c are made in detached scratch worktrees (taskset -c 2-23,
  nice -n 10) and their sha256 go to the owner, who copies and qualifies them. The diagnostic build for the loss tests waits
  for the review of design item 2; nothing else is open here.

## Dec 19

- No Rust change. The gate's change set (version 4) is installed, and the gates ran on 4a6392a and c200464 under it. The timing
  drafts reached version 5, outside this repository, with the review's findings and three more from the first live check of the
  window's controller; it waits for the follow-up review.
- Open here: the diagnostic builds for the loss tests (one on the planner's commit, one on the IPF + RTS timing commit), only
  after that review. The timing deadline stays Dec 23, 12:00.
- Evening: the follow-up review is in. Version 6 of the timing drafts and the run sheet of the first qualifications are
  delivered, outside this repository. The diagnostic builds may be made now: local branches probe-ibds (on 4a6392a) and
  probe-ipf (on 16bc63c), one commit each, never pushed and never used in production.
- Next, not started (no branch, no code yet): the diagnostic commits. Plan: a module `probe.rs` under the feature `phase-probe`, reading
  IPOMCP_PHASE_PROBE_{ON,R,C,S,K}. `replay()` burns R after the first `started` of `decide`; `updated()` counts the replay's
  updates and fails update K, at the call in the replay loop (Rts::update is recursive, so not inside it); `forgot()` burns C at the end
  of `Rts::forget` and of the planner's bank `forget`, and arms the decision; `decision()`, at the start of `Rts::values` and of
  `Planner::decide`, acts once and only when armed (Rts::values also runs during updates), burns S and returns
  `Error::Unsupported`. `phase-probe-wrong` starts the decision clock at the replay's `started`. Then the scripts of 2a and 2b.

## Dec 20

- 00:26: version 3 of the run sheet and scripts of the first qualifications is written and tested with stand-ins (151 of 151), outside this
  repository. Not delivered yet: it still has to be put into its folder. Nothing was qualified.
- Next: the diagnostic commits as planned above, then the scripts of 2a and 2b.
- Pushes fail since the evening of Dec 19 (no connection to the server); the remote branch is at d212960.
- Quiet time (the owner's rule): from Dec 20, 04:45 until the events file of the heavy chain (chain_20261219a.events) has a line with
  PASSED, NEEDS OWNER or CHAIN END, no cargo, no rustc, no tests and no Python beyond a one-line read, even while the machine's state
  reads FREE. Reading and writing files is fine. The diagnostic builds come after that line. Check the events file before any program.
- Delivered to the review folder, both with a row in its log: the third version of the run sheet's scripts (179 of 179 planted checks) and timing version 7
  (284 of 284, and nine small real keys of all four methods through the launch).
- A CPU limit (`ulimit -t`) makes the process CPU clock move in steps of about 4 ms. Never time a run under one: not through the port's own runner either, which
  sets a limit. `ipomcp batch` uses the thread clock and is not affected.
- Next: the two diagnostic builds (probe plan above, plus a late cost inside update 2 and a build whose update clock stops too early) and their scripts. The
  code may be written now; the builds wait for the reviews and for the end of the quiet time.
- 05:32: both reviews of the third version ask for changes. Version 4 of the sheet's scripts, its tests and both answers are written and NOT RUN, not even once
  (quiet time). A copy is in rust/target/held/ (ignored by git). Next: after the quiet time, run its tests through `$PORT_RUN` on a copy, correct it, write
  test_output.txt, writers.txt (from writers.py) and SHA256SUMS, and deliver it to qualify_1abc_v4/ (the owner lifted the hold on Dec 20). A delivered folder is never edited.
- 06:23: the order changed: version 8 of the timing window's controller comes first (both kinds of window, one attempt per key), then version 4 of the sheet's
  scripts. Version 8 is written and NOT RUN, not even compiled (quiet time): the parser shared with the readers, the controller, the derivation of the task lists on one snapshot,
  the table of fixtures, two test programs with their harness, FORMATS.md and the table of answers. A copy is in rust/target/held/timing_v8/ (ignored by git).
  Next, after the quiet time: test_tasks.py through `$PORT_RUN`; test_timing.py and the sampler's trial as services (no CPU limit); a check of the row rules
  against stored rows (field names and verdicts only); the times of the plan's check, of the deadline's answer and of a dry window; then sums, a row in the log, delivery.
- 06:32: version 8 edited to the owner's later points, still NOT RUN: the host's floor is 4,000 MB, a decision field in the record of a stop, task lists in two parts
  (main lines and second lines) so that a window can run every main line first. The copy in rust/target/held/timing_v8/ is current. Open question for a profile after the
  quiet time, no change without the owner: two Wumpus decisions (N = 256, s97_k4 and s118_k4) are slower in Rust than in Python with equal searches.
- 06:37: new order from the owner: when the quiet time ends, first version 4 of the sheet's scripts (tests, writers.py, sums, delivery to qualify_1abc_v4/), then back to
  the timing controller. Version 8 now has a closing time in the plan in place of a number of hours, and one order of streams for all plans of a window; still NOT RUN. The copy
  in rust/target/held/timing_v8/ is current.
- 10:09: the order changed again: the timing controller, version 8, first; version 4 of the sheet's scripts stays written and untested until the owner says otherwise. New points of the owner
  (16 and following of the rulings) are to come: attempts, final accounting, one bound order, stops with a deadline, and a window that goes on after a restart of the machine. Do not
  build ahead of them. Meanwhile, once the chain's events file has a closing line and not between 11:55 and about 12:10: run the tests of the draft as it stands.
- 18:26: version 8 of the timing controller is rewritten to the owner's rulings 16 to 26: one ledger for the window (each key gets one FINAL before the next START), the plan's
  builder with one total order, new fixtures, harness and window tests. All pass (82 of 82, 284 planted records among them; builder 85 of 85). NOT delivered: both reviews asked for changes
  and the owner has added rulings 27 to 31. The answer to every finding, with nine open rulings, is in the review folder (TIMING_V8_FINDINGS_20261220.md). FORMATS.md and CHANGES.md
  in the copy are still the old draft's. Copy of the code: rust/target/held/timing_v8/ (ignored by git).
  Next, once the owner has ruled: a CLOSE line that bars every further start; a closing that goes on where it was interrupted; the clean hour; a watchdog (180 s, answered only by the
  main loop); setpriv --pdeathsig in the launch shell; own samples at release and end; a cause for an invalid row; paths taken from the controller's own folder, for the rehearsal; tests of both
  phases of a lost belief for every method; then FORMATS.md, CHANGES.md, sums, delivery.
  Known: WSL's own init drops the page cache by itself (kernel log), so the setting must change before the rehearsal, or the rule on drop counts.
- 20:33: version 8 of the timing controller is delivered to the review folder (timing_v8/, a row in its log), built to the owner's rulings 1 to 42. New since 18:26: the line that bars every
  further start, a closing that goes on where it was cut off, the clean hour, the watchdog, a program that dies with its controller, the controller's own cache drop, the rehearsal with its
  planter and task builder, tests of both phases of a lost belief. Tests on the delivered bytes: 133 of 133 (356 planted records in one of them), builder 93 of 93, phases 39 of 39.
  No real key ran under it, and the real cache drop was never called: both belong to the rehearsal. The working copy is rust/target/held/timing_v8/ (ignored by git);
  a delivered folder is never edited, a change goes into a new one. The test runner there runs all parts side by side in about 100 s.
  Next: the findings of both readers. The run sheet, version 4, stays on hold until the owner says otherwise. Start no list and take no rust/.lock while another list holds it.
- 20:38: the order changed: the timing controller stops here (delivered, on hold until the cost unit is chosen). An inventory of what Rust makes, what evidence stands behind it and what is left is in the
  review folder (RUST_INVENTORY_20261220.md). Next, on the owner's word only: a counter of the model's calls (transition and observation laws, requested and by outcome, above the tables and below the
  memos), written into the row only on request, with a Python wrapper for the comparison; in a binary of its own, never the one that makes accuracy rows. Then a check of the episodes at full length.
  Refused options that older results used: ladder, count-work, modeled-exact, profile-off and the other switches, the published variant of I-NTMCP, digest-only, shared horizon. No code
  at all: episodes with a planner on both sides, exact replays and gain curves, grids of chosen beliefs. Start no list, take no rust/.lock, run nothing of the gate.
- 20:47: the counter of the model's calls is dropped; nothing of it was written. The cost axis stays the CPU time of a decision, now to be measured on the Rust programs. What that needs is
  in the review folder (TIMING_RUST_NEEDS_20261220.md). Next, once the owner has decided: a timing build of IPF + RTS without the advance that rts.rs computes and throws away (Python stopped
  computing it in dfb169e; values equal, only the clock differs); a read of the other three programs for work that one language does and the other does not; the run sheet's next version;
  a controller that accepts a Rust plan.
- 20:57: the owner's five questions on timing in Rust are answered (review folder, TIMING_NEEDS_20261220.md). Waiting for three decisions: the IPF + RTS timing build, the kind of window the controller runs, how check 1b runs.
- 23:32: the four programs were compared line by line for work that one language does and the other does not (review folder, WORK_DIFFERENCES_20261220.md). A timing build of IPF + RTS is on the local branch
  timing-ipf, on top of 16bc63c: dbbb3d3 drops the advance that was thrown away; 5adc145 also orders each belief once and clears the digests at a cold start. Binaries and sums are in the review folder
  (bin_20261220/). Neither has run on a task of the study; that waits for the departure on timing. Equality with release 11 is still to be shown on Wumpus. The process CPU clock moves in steps of 4 ms.
  Waiting for the owner: which of the two builds, whether our planner's skipped hashing is only stated, a rule for short decisions. Next: the controller for a window of Rust programs, then the run sheet's
  next version with the new commit.
