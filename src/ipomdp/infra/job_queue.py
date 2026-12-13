"""Run a queue of one-process jobs on a shared machine: bounded workers, bounded memory, resumable.

Why
---
Every campaign job is one command that writes one output file (a decision
row, a reference, an episode), so a campaign is a list of commands. Running
such a list was done by a different shell loop in every result directory,
each with its own memory test and stop convention, and none of them measured
the quantity the machine's sharing agreement is stated in: the total memory
of this project's jobs. This module is the one runner.

Queue
-----
A tab-separated file, one job per line:

    TAG <tab> OUT <tab> COMMAND [<tab> PEAK_MB [<tab> NEEDS]]

- ``OUT``: the file the command writes. A job whose ``OUT`` exists is done
  and is never run again, which is all that resuming needs. Commands must
  therefore write ``OUT`` atomically (write a temporary file, then rename),
  as the package's drivers do. A command that writes its result
  progressively (a script appending to a file as it goes) gets a marker
  instead: ``OUT`` = ``<result>.done`` and ``COMMAND`` = ``<script> && touch
  <result>.done``, so a killed run leaves no ``OUT`` and is run again.
- ``PEAK_MB``: the job's expected peak resident memory, used for the memory
  budget until the job itself is measured larger; empty means the runner's
  default.
- ``NEEDS``: space-separated files that must exist before the job starts
  (references before the arms that are scored against them). A job whose
  needs never appear is reported as blocked, not run.

Rules for starting a job
------------------------
A pending job starts only when all of these hold:

1. fewer than ``workers`` jobs are running;
2. the stop file does not exist (creating it stops new starts; running jobs
   finish, and the next invocation resumes);
3. the machine has at least ``min_available_mb`` of available memory
   (``MemAvailable``, or the figure of "Host memory" below), so other
   projects' jobs are not pushed into swap.
   With ``count_growth``, that much must still be available once the new
   job and every running job have reached their expected peaks: the test
   is on ``MemAvailable`` minus the growth the running jobs still owe
   (expected peak minus measured memory, where positive) minus the new
   job's expected peak;
4. the budget holds: the sum over running jobs of max(expected peak,
   measured process-tree memory), plus the new job's expected peak, is at
   most ``rss_cap_mb``. A job whose own expected peak exceeds the cap may
   start only when nothing else is running: it runs alone.

With the memory guard (below), a fifth: no job is suspended.

Rules 3 and 4 are applied in queue order: while the first job whose inputs
exist does not fit, no later job starts, so a large job is never starved by
a stream of small ones. A job that only waits for its inputs does not hold
the others back.

Rule 4 uses the larger of the declared and the measured figure, so an
under-declared job reserves what it really takes as soon as it is seen to.

Why ``count_growth``. A job is admitted on the memory available at that
moment and grows afterwards. Without the option, several jobs admitted while
memory is plentiful can together grow past ``min_available_mb``, and queues
that run side by side cannot see each other's budget at all: rule 4 holds
within one queue only. With it, rule 3 already counts the growth this
queue's running jobs owe, and ``MemAvailable`` shows what every other
process, of this project or another, takes now. ``rss_cap_mb`` then remains
as a fixed ceiling on this queue's own jobs.

Memory guard
------------
Rules 3 and 4 decide at admission, on declared peaks. Jobs that grow slowly
spend most of their time far below their peak, so a queue that reserves
every peak from a job's first second leaves much of the machine idle; a
queue that does not can be overtaken by growth. The guard is the brake that
makes the second choice safe. With ``suspend_below_mb`` and
``resume_above_mb`` set:

- while ``MemAvailable`` is below ``suspend_below_mb``, the youngest running
  job is suspended (``SIGSTOP`` to its process group), one job at every
  poll: it keeps the memory it has and takes no more. The oldest running job
  is never suspended, so some job always advances and frees its memory when
  it ends;
- while ``MemAvailable`` is above ``resume_above_mb``, the oldest suspended
  job is resumed (``SIGCONT``), but not sooner than ``settle_seconds`` after
  the guard's last suspension or resumption. Suspending is immediate because
  it only stops growth and can be undone; resuming adds load whose effect on
  the machine's memory must be seen before the next job is resumed. (With one
  suspension per ``settle_seconds`` of 5 s, three queues' jobs growing by
  75 MB/s took the machine 2.5 GB below the mark before growth stopped.);
- no job is admitted while any job is suspended: memory that returns goes
  to the suspended jobs first;
- if no job is running and some are suspended, the oldest is resumed
  whatever the memory, so the queue cannot stand still.

A suspended job computes nothing and loses nothing: its CPU time, its
result and its output are those of an uninterrupted run; only its wall time
is longer, by the ``suspended_seconds`` its record carries. Commands whose
result depends on wall-clock time must not run under the guard.

Whatever ends the queue's loop (an error, the keyboard, ``SIGTERM``, and
``SIGHUP`` unless it is ignored, as under ``nohup``), the jobs the guard
stopped are resumed first. Only a queue killed outright (``SIGKILL``, the
kernel's memory killer) leaves them stopped: resume those by hand
(``kill -CONT -<pid>`` for each child of the dead queue), and never the
stopped jobs of a queue that is alive, which would then run outside its
guard.

Host memory
-----------
Under WSL the Linux machine is a virtual machine inside Windows, and the
memory it takes comes out of the Windows host's. A host that runs short
fails on the Windows side, whatever ``MemAvailable`` says inside (on the
machine these queues share, another project's GPU process needs host memory,
and a short host has ended in a blue screen). With ``--host-memory-file``, a
file to which a sampler appends lines "EPOCH_SECONDS AVAILABLE_MB" of the
host's available memory, the figure that rule 3 and the guard read is the
lesser of ``MemAvailable`` and the host's last reading less
``--host-margin-mb``. While the file holds no reading taken within
``--host-max-age-seconds`` of now, the figure is unknown: no job starts and
the guard takes no step (it neither suspends nor resumes, except the
resumption that keeps the queue from standing still). Only the last complete
line is read, so a line being written is never taken for a reading.

Record
------
One JSON line per finished job is appended to the log: tag, output, exit
status, wall seconds, CPU seconds (user plus system, children included) and
peak resident memory, read from the kernel's accounting for that process
(``os.wait4``), and ``ok``: exit status 0 *and* the output exists. A job that
exits 0 without its output is a failure, not a success with a missing file.
The record is keyed by the output path, never by a counter, so two runs of
one queue can be compared line by line.

Jobs run at ``niceness`` 10 with one thread per numerical library, each in
its own session; its console output goes to ``<log stem>.out/<output
path>.out``, the output's whole path with each "/" written as "__"
(``console_name``), so that jobs whose outputs share a file name in different
folders keep separate console files.
"""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ipomdp.infra.resources import mem_available_mb, process_tree_rss_mb

DEFAULT_PEAK_MB = 1500.0
THREAD_ENVIRONMENT = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def console_name(out):
    """The console file name of the job that writes ``out``: the whole path with each "/" as "__"."""
    return str(out).replace("/", "__").lstrip("_") + ".out"


def host_available_mb(path, max_age_seconds, now=time.time):
    """The host's available memory in MB: the last complete line "EPOCH_SECONDS AVAILABLE_MB" of ``path``.

    None when the file is missing or unreadable, when that line is not two finite numbers, or when the reading was
    taken more than ``max_age_seconds`` away from ``now()`` in either direction (a wall clock set back leaves a
    reading fresh). A last line without its newline is still being written and is not read.
    """
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            offset = max(0, stream.tell() - 512)
            stream.seek(offset)
            tail = stream.read().decode("ascii", "replace")
    except OSError:
        return None
    lines = tail[: tail.rfind("\n") + 1].splitlines()
    if offset:
        lines = lines[1:]  # the read may have begun inside a line
    lines = [line for line in lines if line.strip()]
    if not lines:
        return None
    fields = lines[-1].split()
    if len(fields) != 2:
        return None
    try:
        taken, mb = float(fields[0]), float(fields[1])
    except ValueError:
        return None
    if not (math.isfinite(taken) and math.isfinite(mb)) or abs(now() - taken) > max_age_seconds:
        return None
    return mb


def machine_available_mb(host_memory_file, host_margin_mb, host_max_age_seconds):
    """The memory figure of rule 3 and the guard with a host sampler (module docstring, "Host memory").

    A function returning the lesser of ``MemAvailable`` and the host's last reading less ``host_margin_mb``, or
    None while the file holds no reading taken within ``host_max_age_seconds``.
    """
    if not (math.isfinite(host_margin_mb) and host_margin_mb >= 0
            and math.isfinite(host_max_age_seconds) and host_max_age_seconds > 0):
        raise ValueError("The host margin must be finite and at least 0, and the age limit of a reading finite and "
                         "positive")

    def available():
        host = host_available_mb(host_memory_file, host_max_age_seconds)
        return None if host is None else min(mem_available_mb(), host - host_margin_mb)

    return available


@dataclass(frozen=True)
class Job:
    """One line of a queue (see the module docstring)."""

    tag: str
    out: str
    command: str
    peak_mb: float | None = None
    needs: tuple = ()

    def __post_init__(self):
        if not self.tag or not self.out or not self.command:
            raise ValueError("A job needs a tag, an output path and a command")
        if self.peak_mb is not None and not self.peak_mb > 0:
            raise ValueError("A job's expected peak must be positive")


@contextmanager
def _resumed_on_exit(suspended, signal_job):
    """Whatever ends the queue's loop, no job the guard stopped is left stopped."""
    try:
        yield
    finally:
        for pid in list(suspended):
            signal_job(pid, signal.SIGCONT)


def read_queue(path):
    """The jobs of a queue file, in file order; duplicate outputs are refused."""
    jobs, seen = [], set()
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if not 3 <= len(fields) <= 5:
            raise ValueError(f"{path}:{number}: expected 3 to 5 tab-separated fields, got {len(fields)}")
        tag, out, command, *rest = fields
        peak = float(rest[0]) if rest and rest[0].strip() else None
        needs = tuple(rest[1].split()) if len(rest) > 1 else ()
        if out in seen:
            raise ValueError(f"{path}:{number}: output {out} appears twice")
        seen.add(out)
        jobs.append(Job(tag, out, command, peak, needs))
    return jobs


def run_queue(
    jobs,
    *,
    workers,
    log_path,
    stop_file,
    rss_cap_mb,
    min_available_mb,
    count_growth=False,
    suspend_below_mb=None,
    resume_above_mb=None,
    settle_seconds=10.0,
    default_peak_mb=DEFAULT_PEAK_MB,
    niceness=10,
    poll_seconds=1.0,
    available_mb=mem_available_mb,
    tree_rss_mb=process_tree_rss_mb,
):
    """Run every pending job of ``jobs`` under the rules of the module docstring.

    Returns {"done": already finished before the call, "ran": started here and ok,
    "failed": [(out, exit status)], "blocked": [out of jobs whose needs never appeared],
    "stopped": pending jobs left because of the stop file}. ``available_mb`` and
    ``tree_rss_mb`` are the two measurements, replaceable in tests; ``available_mb`` returns None when the
    machine's memory is not known (no fresh host reading), and then nothing starts and the guard takes no step.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if not rss_cap_mb > 0 or not min_available_mb >= 0 or not default_peak_mb > 0 or not poll_seconds > 0:
        raise ValueError("Memory limits and the poll interval must be positive")
    guarded = suspend_below_mb is not None or resume_above_mb is not None
    if guarded and not (suspend_below_mb is not None and resume_above_mb is not None
                        and 0 < suspend_below_mb < resume_above_mb and settle_seconds >= 0):
        raise ValueError("The memory guard needs 0 < suspend_below_mb < resume_above_mb and settle_seconds >= 0")
    log_path, stop_file = Path(log_path), Path(stop_file)
    console = log_path.with_suffix(".out")
    console.mkdir(parents=True, exist_ok=True)
    pending = [job for job in jobs if not Path(job.out).exists()]
    summary = {"done": len(jobs) - len(pending), "ran": 0, "failed": [], "blocked": [], "stopped": 0}
    running = {}  # pid -> (job, process, started wall, started monotonic), in the order the jobs started
    suspended = {}  # pid -> monotonic time at which the guard stopped it
    stopped_seconds = {}  # pid -> seconds spent suspended so far
    last_step = [float("-inf")]  # monotonic time of the guard's last suspension or resumption

    def expected(job):
        return default_peak_mb if job.peak_mb is None else job.peak_mb

    def committed():
        return sum(max(expected(job), tree_rss_mb(pid)) for pid, (job, *_rest) in running.items())

    def owed():
        """Memory the running jobs have not taken yet: expected peak minus measured, where positive."""
        return sum(max(0.0, expected(job) - tree_rss_mb(pid)) for pid, (job, *_rest) in running.items())

    def has_inputs(job):
        return all(Path(need).exists() for need in job.needs)

    def fits(job):
        free = available_mb()
        if free is None:
            return False  # the machine's memory is not known: nothing starts (module docstring, "Host memory")
        still_to_come = owed() + expected(job) if count_growth else 0.0
        if free - still_to_come < min_available_mb:
            return False
        if expected(job) > rss_cap_mb:
            return not running
        return committed() + expected(job) <= rss_cap_mb

    def signal_job(pid, signum):
        try:
            os.killpg(pid, signum)  # each job is the leader of its own session and process group
        except ProcessLookupError:
            pass  # it ended between the poll and the signal; the next poll records it

    def resume(pid, now):
        signal_job(pid, signal.SIGCONT)
        stopped_seconds[pid] = stopped_seconds.get(pid, 0.0) + now - suspended.pop(pid)
        last_step[0] = now

    def guard():
        """One step of the memory guard (see the module docstring)."""
        now = time.monotonic()
        active = [pid for pid in running if pid not in suspended]
        waiting = [pid for pid in running if pid in suspended]
        if waiting and not active:
            resume(waiting[0], now)
            return
        free = available_mb()
        if free is None:
            return  # not known: no step either way
        if free < suspend_below_mb and len(active) > 1:
            signal_job(active[-1], signal.SIGSTOP)
            suspended[active[-1]] = now
            last_step[0] = now
        elif free > resume_above_mb and waiting and now - last_step[0] >= settle_seconds:
            resume(waiting[0], now)

    with log_path.open("a") as log, _resumed_on_exit(suspended, signal_job):
        while pending or running:
            for pid in list(running):
                finished, status, usage = os.wait4(pid, os.WNOHANG)
                if finished == 0:
                    continue
                job, process, started, clock = running.pop(pid)
                process.returncode = os.waitstatus_to_exitcode(status)
                ok = process.returncode == 0 and Path(job.out).exists()
                record = dict(
                    tag=job.tag, out=job.out, rc=process.returncode, ok=ok,
                    wall_seconds=round(time.monotonic() - clock, 3),
                    cpu_seconds=round(usage.ru_utime + usage.ru_stime, 3),
                    peak_rss_mb=round(usage.ru_maxrss / 1024, 1),
                    started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
                )
                held = stopped_seconds.pop(pid, 0.0)
                if pid in suspended:  # it ended while stopped, so something else ended it
                    held += time.monotonic() - suspended.pop(pid)
                if held:
                    record["suspended_seconds"] = round(held, 3)
                log.write(json.dumps(record) + "\n")
                log.flush()
                if ok:
                    summary["ran"] += 1
                else:
                    summary["failed"].append((job.out, process.returncode))
            if guarded and running:
                guard()
            stopping = stop_file.exists()
            if stopping and not running:
                summary["stopped"] = len(pending)
                break
            started_one = False
            if pending and not stopping and len(running) < workers and not suspended:
                for index, job in enumerate(pending):
                    if not has_inputs(job):
                        continue  # a later job may be ready; this one waits for its inputs
                    if not fits(job):
                        # Memory decides in queue order: letting smaller jobs overtake would starve a
                        # large one for as long as small ones keep arriving.
                        break
                    pending.pop(index)
                    Path(job.out).parent.mkdir(parents=True, exist_ok=True)
                    with (console / console_name(job.out)).open("w") as stream:
                        process = subprocess.Popen(
                            job.command, shell=True, stdin=subprocess.DEVNULL, stdout=stream,
                            stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, **THREAD_ENVIRONMENT},
                            preexec_fn=lambda: os.nice(niceness),
                        )
                    running[process.pid] = (job, process, time.time(), time.monotonic())
                    started_one = True
                    break
            if not running and pending and not started_one and not stopping:
                # Nothing runs and nothing may start. Memory can free up; missing inputs cannot appear,
                # because nothing is left running that could write them.
                if not any(has_inputs(job) for job in pending):
                    summary["blocked"] = [job.out for job in pending]
                    break
            if not started_one:
                time.sleep(poll_seconds)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("queue", type=Path, help="tab-separated job list: TAG, OUT, COMMAND[, PEAK_MB[, NEEDS]]")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True, help="JSON-lines record, appended")
    parser.add_argument("--stop-file", type=Path, required=True, help="create this file to stop new starts")
    parser.add_argument("--rss-cap-mb", type=float, required=True, help="budget for the total memory of running jobs")
    parser.add_argument("--min-available-mb", type=float, required=True,
                        help="start no job below this much available memory on the machine")
    parser.add_argument("--count-growth", action="store_true",
                        help="require --min-available-mb to remain after the new job and the running jobs "
                             "have reached their expected peaks (rule 3 of the module docstring)")
    parser.add_argument("--suspend-below-mb", type=float, default=None,
                        help="memory guard: suspend the youngest running job while less than this is available")
    parser.add_argument("--resume-above-mb", type=float, default=None,
                        help="memory guard: resume the oldest suspended job while more than this is available")
    parser.add_argument("--settle-seconds", type=float, default=10.0,
                        help="memory guard: seconds between two suspensions or resumptions")
    parser.add_argument("--host-memory-file", type=Path, default=None,
                        help='a file to which a sampler appends lines "EPOCH_SECONDS AVAILABLE_MB" of the host\'s '
                             "available memory: rule 3 and the guard then read the lesser of MemAvailable and the "
                             "host's last reading less --host-margin-mb, and while no reading is fresh nothing "
                             "starts and the guard takes no step (module docstring, \"Host memory\")")
    parser.add_argument("--host-margin-mb", type=float, default=0.0,
                        help="subtracted from the host's reading before it is compared with MemAvailable")
    parser.add_argument("--host-max-age-seconds", type=float, default=90.0,
                        help="a host reading taken longer ago than this does not count")
    parser.add_argument("--default-peak-mb", type=float, default=DEFAULT_PEAK_MB)
    parser.add_argument("--tags", default="", help="comma-separated tags (or tag prefixes before ':') to run")
    parser.add_argument("--first", type=int, default=0, help="only the first N jobs of each tag (a pilot)")
    args = parser.parse_args(argv)
    jobs = read_queue(args.queue)
    tags = {tag for tag in args.tags.split(",") if tag}
    if tags:
        jobs = [job for job in jobs if job.tag in tags or job.tag.split(":")[0] in tags]
    if args.first:
        seen, kept = {}, []
        for job in jobs:
            seen[job.tag] = seen.get(job.tag, 0) + 1
            if seen[job.tag] <= args.first:
                kept.append(job)
        jobs = kept
    # The default action of these signals ends the process without unwinding, which would leave the guard's stopped
    # jobs stopped. As SystemExit they go through run_queue's exit path. An ignored SIGHUP (nohup) stays ignored.
    for signum in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(signum) is not signal.SIG_IGN:
            signal.signal(signum, lambda received, _frame: sys.exit(128 + received))
    available = (mem_available_mb if args.host_memory_file is None else
                 machine_available_mb(args.host_memory_file, args.host_margin_mb, args.host_max_age_seconds))
    summary = run_queue(
        jobs, workers=args.workers, log_path=args.log, stop_file=args.stop_file, rss_cap_mb=args.rss_cap_mb,
        min_available_mb=args.min_available_mb, count_growth=args.count_growth,
        suspend_below_mb=args.suspend_below_mb, resume_above_mb=args.resume_above_mb,
        settle_seconds=args.settle_seconds, default_peak_mb=args.default_peak_mb, available_mb=available,
    )
    print(json.dumps(summary))
    return 0 if not summary["failed"] and not summary["blocked"] else 1


if __name__ == "__main__":
    sys.exit(main())
