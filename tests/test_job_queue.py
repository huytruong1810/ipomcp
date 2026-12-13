"""The job queue: every rule of ``ipomdp.infra.job_queue`` on tiny real processes.

Each job here is a shell command that sleeps briefly and writes a file, so the
tests exercise real process start, exit status, accounting and files, not a
mock of them. Memory rules are tested with small declared peaks and with the
two measurements (machine memory, process-tree memory) replaced by functions
the test controls; nothing here allocates real memory.

Timing. The suite must pass beside a loaded machine (it is run from a frozen
copy while a campaign's queue keeps sixteen jobs going), where starting a
process can take a tenth of a second. So jobs that must be seen running
together last 0.4 s or more, assertions on times are lower bounds, and the
order of events is taken from the queue's own actions (the ``seen`` fixture),
never from file times.
"""

import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ipomdp.infra.job_queue import (
    Job,
    console_name,
    host_available_mb,
    machine_available_mb,
    main,
    read_queue,
    run_queue,
)

LIMITS = dict(rss_cap_mb=10_000, min_available_mb=0, poll_seconds=0.02, available_mb=lambda: 1e9,
              tree_rss_mb=lambda pid: 0.0)


def writer(out, seconds=0.05, text="done"):
    """A command that waits and then writes ``out`` atomically, as the package's drivers do."""
    return f"sleep {seconds} && printf {text} > {out}.tmp && mv {out}.tmp {out}"


def records(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def run(jobs, tmp_path, **options):
    return run_queue(jobs, workers=options.pop("workers", 2), log_path=tmp_path / "log.jsonl",
                     stop_file=options.pop("stop_file", tmp_path / "STOP"), **{**LIMITS, **options})


class Seen:
    """What a queue did, timed on the monotonic clock: each job's start and end, and each signal sent to a job."""

    def __init__(self):
        self.spans, self.signals = {}, []  # pid -> [start, end], in start order; (time, pid, signal name)

    def clear(self):
        self.spans.clear()
        self.signals.clear()

    def overlap(self):
        """The largest number of jobs that were running when a job started (that job included)."""
        spans = list(self.spans.values())
        return max(sum(1 for begin, end in spans if begin <= start < end - 0.02) for start, _ in spans)

    def sent(self):
        return [(pid, name) for _, pid, name in self.signals]


@pytest.fixture
def seen(monkeypatch):
    """Record the queue's process starts, ends and signals as they happen.

    File times are not used to order events: on the machine these tests were written on, the wall clock is set
    back by about half a second every half minute, so a file can carry an earlier time than one written before it
    (4 of 150 runs of one scenario). The monotonic clock is not adjusted.
    """
    import ipomdp.infra.job_queue as job_queue

    record = Seen()
    popen, wait4, killpg = subprocess.Popen, os.wait4, os.killpg

    def started(*args, **kwargs):
        process = popen(*args, **kwargs)
        record.spans[process.pid] = [time.monotonic(), None]
        return process

    def ended(pid, options):
        result = wait4(pid, options)
        if result[0] and pid in record.spans:
            record.spans[pid][1] = time.monotonic()
        return result

    def signalled(pid, signum):
        killpg(pid, signum)
        record.signals.append((time.monotonic(), pid, signal.Signals(signum).name))

    monkeypatch.setattr(job_queue.subprocess, "Popen", started)
    monkeypatch.setattr(job_queue.os, "wait4", ended)
    monkeypatch.setattr(job_queue.os, "killpg", signalled)
    return record


def test_every_job_runs_once_and_is_recorded_by_its_output(tmp_path):
    jobs = [Job(f"cell:{k % 2}", str(tmp_path / f"rows/{k}.json"), writer(tmp_path / f"rows/{k}.json")) for k in range(5)]
    summary = run(jobs, tmp_path)
    assert summary == {"done": 0, "ran": 5, "failed": [], "blocked": [], "stopped": 0}
    rows = records(tmp_path / "log.jsonl")
    assert {row["out"] for row in rows} == {job.out for job in jobs}
    for row in rows:
        assert row["ok"] and row["rc"] == 0 and row["wall_seconds"] >= 0.04
        assert row["cpu_seconds"] >= 0 and row["peak_rss_mb"] > 0 and row["tag"].startswith("cell:")
    # A second invocation finds every output and starts nothing.
    again = run(jobs, tmp_path)
    assert again["done"] == 5 and again["ran"] == 0 and len(records(tmp_path / "log.jsonl")) == 5


def test_a_failed_job_and_a_job_without_its_output_are_failures_and_the_rest_still_run(tmp_path):
    jobs = [
        Job("a", str(tmp_path / "ok.json"), writer(tmp_path / "ok.json")),
        Job("a", str(tmp_path / "crash.json"), "exit 3"),
        Job("a", str(tmp_path / "silent.json"), "true"),  # exit status 0, no output
    ]
    summary = run(jobs, tmp_path)
    assert summary["ran"] == 1
    assert sorted(summary["failed"]) == sorted([(str(tmp_path / "crash.json"), 3), (str(tmp_path / "silent.json"), 0)])
    by_out = {row["out"]: row for row in records(tmp_path / "log.jsonl")}
    assert not by_out[str(tmp_path / "silent.json")]["ok"] and by_out[str(tmp_path / "silent.json")]["rc"] == 0
    # The failures have no output, so the next invocation runs exactly those again.
    assert run(jobs, tmp_path)["done"] == 1


def test_no_more_jobs_run_at_once_than_workers(tmp_path, seen):
    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 0.4)) for k in range(6)]
    run(jobs, tmp_path, workers=2)
    assert len(seen.spans) == 6 and seen.overlap() == 2
    seen.clear()
    run([Job("a", str(tmp_path / f"p{k}.json"), writer(tmp_path / f"p{k}.json", 0.6)) for k in range(4)], tmp_path, workers=4)
    assert seen.overlap() == 4  # four at once, not one after another


def test_the_stop_file_stops_new_starts_and_running_jobs_finish(tmp_path):
    stop = tmp_path / "STOP"
    first = tmp_path / "first.json"
    jobs = [Job("a", str(first), f"sleep 0.1 && touch {stop} && printf x > {first}")] + [
        Job("a", str(tmp_path / f"later{k}.json"), writer(tmp_path / f"later{k}.json")) for k in range(3)
    ]
    summary = run(jobs, tmp_path, workers=1, stop_file=stop)
    assert first.exists() and summary["ran"] == 1 and summary["stopped"] == 3
    stop.unlink()
    assert run(jobs, tmp_path, workers=1, stop_file=stop)["ran"] == 3


def test_the_memory_budget_counts_declared_peaks_and_a_job_above_the_cap_runs_alone(tmp_path, seen):
    # Peaks of 600 under a cap of 1,000: never two at once, although four workers are allowed.
    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 0.1), 600.0) for k in range(3)]
    run_queue(jobs, workers=4, log_path=tmp_path / "budget.jsonl", stop_file=tmp_path / "STOP",
              **{**LIMITS, "rss_cap_mb": 1000})
    assert seen.overlap() == 1
    # Peaks of 400 under the same cap: two at once, not three.
    seen.clear()
    jobs = [Job("a", str(tmp_path / f"s{k}.json"), writer(tmp_path / f"s{k}.json", 0.4), 400.0) for k in range(4)]
    run_queue(jobs, workers=4, log_path=tmp_path / "pairs.jsonl", stop_file=tmp_path / "STOP",
              **{**LIMITS, "rss_cap_mb": 1000})
    assert seen.overlap() == 2
    # A job declared above the cap still runs, alone, and in its turn: the small job behind it waits.
    seen.clear()
    jobs = [
        Job("a", str(tmp_path / "small0.json"), writer(tmp_path / "small0.json", 0.1), 300.0),
        Job("big", str(tmp_path / "big.json"), writer(tmp_path / "big.json", 0.1), 5000.0),
        Job("a", str(tmp_path / "small1.json"), writer(tmp_path / "small1.json", 0.1), 300.0),
    ]
    run_queue(jobs, workers=4, log_path=tmp_path / "alone.jsonl", stop_file=tmp_path / "STOP",
              **{**LIMITS, "rss_cap_mb": 1000})
    assert seen.overlap() == 1
    assert [row["out"].rsplit("/", 1)[1] for row in records(tmp_path / "alone.jsonl")] == [
        "small0.json", "big.json", "small1.json"]


def test_a_job_measured_above_its_declared_peak_reserves_what_it_really_takes(tmp_path, seen):
    # Each job declares 100 but is "measured" at 950: 950 + 100 exceeds the cap of 1,000, so the second waits
    # (by the declared figures alone, 100 + 100, both would have started at once).
    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 0.15), 100.0) for k in range(2)]
    run_queue(jobs, workers=2, log_path=tmp_path / "log.jsonl", stop_file=tmp_path / "STOP",
              **{**LIMITS, "rss_cap_mb": 1000, "tree_rss_mb": lambda pid: 950.0})
    assert seen.overlap() == 1  # one after the other
    first, second = seen.spans.values()
    assert second[0] >= first[1]  # the second started only when the first had ended


def test_nothing_starts_while_the_machine_is_short_of_memory(tmp_path):
    readings = iter([100.0] * 8)  # eight polls below the threshold, then plenty

    def available():
        return next(readings, 50_000.0)

    out = tmp_path / "row.json"
    started = time.monotonic()
    summary = run_queue([Job("a", str(out), writer(out))], workers=1, log_path=tmp_path / "log.jsonl",
                        stop_file=tmp_path / "STOP", **{**LIMITS, "min_available_mb": 8000, "available_mb": available})
    assert summary["ran"] == 1 and time.monotonic() - started >= 8 * 0.02


def test_nothing_starts_while_the_memory_figure_is_unknown(tmp_path):
    readings = iter([None] * 8)  # eight polls without a fresh host reading, then plenty

    def available():
        return next(readings, 50_000.0)

    out = tmp_path / "row.json"
    started = time.monotonic()
    summary = run_queue([Job("a", str(out), writer(out))], workers=1, log_path=tmp_path / "log.jsonl",
                        stop_file=tmp_path / "STOP", **{**LIMITS, "available_mb": available})
    assert summary["ran"] == 1 and time.monotonic() - started >= 8 * 0.02


def test_the_host_reading_is_the_last_complete_line_and_counts_only_while_fresh(tmp_path):
    path = tmp_path / "host.txt"

    def reading(now, max_age=90.0):
        return host_available_mb(path, max_age, now=lambda: now)

    assert reading(1000.0) is None  # no file yet
    path.write_text("900 5000\n990 6200\n")
    assert reading(1000.0) == 6200.0
    assert reading(1080.0) == 6200.0 and reading(1081.0) is None  # 90 s old counts, 91 s old does not
    assert reading(960.0) == 6200.0  # a wall clock set back 30 s leaves the reading fresh
    path.write_text("990 6200\n1000 41")  # the last line is still being written
    assert reading(1000.0) == 6200.0
    for text in ("", "\n", "1000\n", "1000 6200 7\n", "1000 x\n", "nan 6200\n", "1000 inf\n"):
        path.write_text(text)
        assert reading(1000.0) is None, text
    # A long file is read from its end; a line cut by the start of that read is never taken.
    path.write_text("".join(f"{t} 7000\n" for t in range(100, 1000)) + "1000 6100\n")
    assert reading(1000.0) == 6100.0
    path.write_text("1" * 600 + " 7000\n")  # one line longer than the read: its cut end is not a reading
    assert reading(1000.0) is None


def test_with_a_host_file_the_figure_is_the_lesser_of_memavailable_and_the_host_reading_less_its_margin(
        tmp_path, monkeypatch):
    import ipomdp.infra.job_queue as job_queue

    monkeypatch.setattr(job_queue, "mem_available_mb", lambda: 10_000.0)
    path = tmp_path / "host.txt"
    available = machine_available_mb(path, 2000.0, 90.0)
    assert available() is None  # no reading yet: unknown
    path.write_text(f"{time.time():.0f} 9000\n")
    assert available() == 7000.0  # the host's 9,000 less the margin is the lesser
    path.write_text(f"{time.time():.0f} 13000\n")
    assert available() == 10_000.0  # MemAvailable is the lesser
    path.write_text(f"{time.time() - 200:.0f} 13000\n")
    assert available() is None  # stale
    # An infinite margin would leave nothing available for ever, and an infinite age would let a reading count for
    # ever (a stopped sampler unnoticed); NaN compares false both ways.
    for margin, age in ((-1.0, 90.0), (0.0, 0.0), (math.inf, 90.0), (0.0, math.inf), (math.nan, 90.0),
                        (0.0, math.nan)):
        with pytest.raises(ValueError):
            machine_available_mb(path, margin, age)


def test_with_count_growth_the_available_memory_must_cover_the_growth_still_owed(tmp_path, seen):
    def jobs(prefix):
        return [Job("a", str(tmp_path / f"{prefix}{k}.json"), writer(tmp_path / f"{prefix}{k}.json", 0.6), 2500.0)
                for k in range(4)]

    def overlap(prefix, **options):
        seen.clear()
        run_queue(jobs(prefix), workers=4, log_path=tmp_path / f"{prefix}.jsonl", stop_file=tmp_path / "STOP", **options)
        return seen.overlap()

    limits = {**LIMITS, "min_available_mb": 4000, "available_mb": lambda: 10_000.0}
    # The machine shows 10,000 available and no job has grown yet (measured 0). Counting growth: the first job
    # leaves 7,500 and the second 5,000, a third would leave 2,500, under the 4,000 that must remain. Two at once.
    assert overlap("g", count_growth=True, **limits) == 2
    # Without the option the test is on what is available now, so all four start together.
    assert overlap("n", **limits) == 4
    # Jobs measured at their expected peak owe nothing: what they take is already in the machine's figure. With
    # 7,000 available, each new job leaves 4,500, so all four run together; were they still to grow, the second
    # would leave 2,000 and the jobs would run one at a time.
    grown = {**limits, "available_mb": lambda: 7000.0}
    assert overlap("p", count_growth=True, **{**grown, "tree_rss_mb": lambda pid: 2500.0}) == 4
    assert overlap("q", count_growth=True, **grown) == 1


def test_count_growth_gives_no_credit_for_a_job_above_its_peak_and_admits_at_exactly_the_reserve(tmp_path, seen):
    # The first job declares 1,000 and is measured at 3,000; the other three declare 2,500 and have not grown.
    # A job above its declared peak owes nothing, and it must not count as memory given back: with 10,000
    # available and 4,000 to remain, the second and third job leave 7,500 and 5,000, the fourth would leave 2,500.
    # (Crediting the first job's 2,000 excess would let the fourth start.)
    first = []

    def measured(pid):
        if not first:
            first.append(pid)
        return 3000.0 if pid == first[0] else 0.0

    jobs = [Job("a", str(tmp_path / f"c{k}.json"), writer(tmp_path / f"c{k}.json", 0.6), 1000.0 if k == 0 else 2500.0)
            for k in range(4)]
    run_queue(jobs, workers=4, log_path=tmp_path / "clamp.jsonl", stop_file=tmp_path / "STOP", count_growth=True,
              **{**LIMITS, "rss_cap_mb": 1e9, "min_available_mb": 4000, "available_mb": lambda: 10_000.0,
                 "tree_rss_mb": measured})
    assert seen.overlap() == 3
    # Exactly the reserve left is enough: with 5,000 to remain, the second job (10,000 - 2,500 - 2,500) starts.
    seen.clear()
    jobs = [Job("a", str(tmp_path / f"e{k}.json"), writer(tmp_path / f"e{k}.json", 0.4), 2500.0) for k in range(3)]
    run_queue(jobs, workers=4, log_path=tmp_path / "edge.jsonl", stop_file=tmp_path / "STOP", count_growth=True,
              **{**LIMITS, "min_available_mb": 5000, "available_mb": lambda: 10_000.0})
    assert seen.overlap() == 2


def test_the_command_line_passes_count_growth_to_the_queue(tmp_path, monkeypatch):
    import ipomdp.infra.job_queue as job_queue

    seen = []

    def recording(jobs, **options):
        seen.append(options)
        return {"done": 0, "ran": 0, "failed": [], "blocked": [], "stopped": 0}

    monkeypatch.setattr(job_queue, "run_queue", recording)
    queue = tmp_path / "queue.tsv"
    queue.write_text(f"a\t{tmp_path / 'row.json'}\ttrue\n")
    common = [str(queue), "--workers", "1", "--log", str(tmp_path / "log.jsonl"), "--stop-file", str(tmp_path / "STOP"),
              "--rss-cap-mb", "1000", "--min-available-mb", "0"]
    assert main(common) == 0 and main(common + ["--count-growth"]) == 0
    assert [options["count_growth"] for options in seen] == [False, True]
    assert seen[0]["suspend_below_mb"] is None and seen[0]["resume_above_mb"] is None
    assert main(common + ["--suspend-below-mb", "3000", "--resume-above-mb", "5000", "--settle-seconds", "2"]) == 0
    assert (seen[2]["suspend_below_mb"], seen[2]["resume_above_mb"], seen[2]["settle_seconds"]) == (3000.0, 5000.0, 2.0)


def test_the_command_line_reads_the_host_file_when_one_is_given(tmp_path, monkeypatch):
    import ipomdp.infra.job_queue as job_queue

    seen = []

    def recording(jobs, **options):
        seen.append(options)
        return {"done": 0, "ran": 0, "failed": [], "blocked": [], "stopped": 0}

    monkeypatch.setattr(job_queue, "run_queue", recording)
    monkeypatch.setattr(job_queue, "mem_available_mb", lambda: 10_000.0)
    queue, host = tmp_path / "queue.tsv", tmp_path / "host.txt"
    queue.write_text(f"a\t{tmp_path / 'row.json'}\ttrue\n")
    host.write_text(f"{time.time() - 100:.0f} 9000\n")
    common = [str(queue), "--workers", "1", "--log", str(tmp_path / "log.jsonl"), "--stop-file", str(tmp_path / "STOP"),
              "--rss-cap-mb", "1000", "--min-available-mb", "0"]
    assert main(common) == 0 and seen[0]["available_mb"]() == 10_000.0  # without the file: MemAvailable alone
    with_file = common + ["--host-memory-file", str(host)]
    assert main(with_file) == 0 and seen[1]["available_mb"]() is None  # 100 s old: past the default of 90 s
    assert main(with_file + ["--host-max-age-seconds", "120"]) == 0 and seen[2]["available_mb"]() == 9000.0
    assert main(with_file + ["--host-max-age-seconds", "120", "--host-margin-mb", "2000"]) == 0
    assert seen[3]["available_mb"]() == 7000.0


GUARD = dict(suspend_below_mb=2000, resume_above_mb=4000, settle_seconds=0.0)


@pytest.fixture(autouse=True)
def bounded():
    """A test that runs past 30 s fails with TimeoutError instead of hanging: a queue that stands still is a failure.

    The alarm counts real time on a clock that is not set back, and the exception leaves through the queue's exit
    path, so jobs the guard stopped are resumed.
    """
    def expire(*_):
        raise TimeoutError("the test ran past 30 s: the queue stood still")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, 30.0)
    yield
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous)


def test_the_guard_suspends_the_youngest_jobs_while_memory_is_short_and_resumes_them_when_it_is_back(tmp_path, seen):
    # Memory is short from 0.1 s to 0.6 s after the start. The oldest job (1.2 s) is never stopped. The two younger
    # (0.4 s) are stopped, the youngest first, and resumed when memory is back, the older of the two first.
    def scenario(prefix, **guard):
        seen.clear()
        began = time.monotonic()
        jobs = [Job("a", str(tmp_path / f"{prefix}{k}.json"), writer(tmp_path / f"{prefix}{k}.json", 1.2 if k == 0 else 0.4))
                for k in range(3)]
        summary = run_queue(
            jobs, workers=3, log_path=tmp_path / f"{prefix}.jsonl", stop_file=tmp_path / "STOP", **guard,
            **{**LIMITS, "available_mb": lambda: 1000.0 if 0.1 <= time.monotonic() - began < 0.6 else 50_000.0})
        assert summary == {"done": 0, "ran": 3, "failed": [], "blocked": [], "stopped": 0}
        return began, {row["out"].rsplit("/", 1)[1]: row for row in records(tmp_path / f"{prefix}.jsonl")}

    began, rows = scenario("g", **GUARD)
    oldest, middle, youngest = seen.spans
    assert seen.sent() == [(youngest, "SIGSTOP"), (middle, "SIGSTOP"), (middle, "SIGCONT"), (youngest, "SIGCONT")]
    assert seen.signals[0][0] - began >= 0.1 and seen.signals[2][0] - began >= 0.6
    assert "suspended_seconds" not in rows["g0.json"]
    for name in ("g1.json", "g2.json"):
        assert 0.3 <= rows[name]["suspended_seconds"] <= rows[name]["wall_seconds"]
        assert rows[name]["ok"] and (tmp_path / name).read_text() == "done"  # stopped and resumed, not harmed
    # Without the guard the same memory readings stop nothing.
    _, rows = scenario("n")
    assert not seen.signals and all("suspended_seconds" not in row for row in rows.values())


def test_the_guard_keeps_the_oldest_job_running_and_admits_nothing_while_a_job_is_suspended(tmp_path, seen):
    # Memory is short throughout. Of two running jobs the younger is stopped and the older runs on; the third job
    # is not admitted while one is stopped, although a third worker is free. When the older ends, the stopped one
    # is resumed although memory is still short, so the queue cannot stand still. Every job ends, in queue order.
    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 0.6)) for k in range(3)]
    summary = run_queue(jobs, workers=3, log_path=tmp_path / "log.jsonl", stop_file=tmp_path / "STOP",
                        **{**LIMITS, "available_mb": lambda: 1000.0}, **GUARD)
    assert summary["ran"] == 3 and not summary["failed"]
    first, second, third = seen.spans
    assert seen.sent() == [(second, "SIGSTOP"), (second, "SIGCONT"), (third, "SIGSTOP"), (third, "SIGCONT")]
    resumed_second, resumed_third = seen.signals[1][0], seen.signals[3][0]
    assert resumed_second >= seen.spans[first][1]   # only when the first job had ended
    assert seen.spans[third][0] >= resumed_second   # the third was admitted only after that
    assert resumed_third >= seen.spans[second][1]
    rows = records(tmp_path / "log.jsonl")
    assert [row["out"].rsplit("/", 1)[1] for row in rows] == ["0.json", "1.json", "2.json"]
    assert "suspended_seconds" not in rows[0]
    assert rows[1]["suspended_seconds"] >= 0.2 and rows[2]["suspended_seconds"] > 0


def test_the_guard_suspends_at_once_and_resumes_one_job_per_settle_interval(tmp_path, seen):
    # Three jobs start together, and memory is short from 0.1 s to 1.0 s. The two younger jobs are stopped at
    # successive polls. Once memory is back they are resumed 0.3 s apart, the first not sooner than 0.3 s after the
    # last stop.
    began = time.monotonic()
    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 2.0 if k == 0 else 1.0)) for k in range(3)]
    run_queue(jobs, workers=3, log_path=tmp_path / "log.jsonl", stop_file=tmp_path / "STOP",
              **{**LIMITS, "available_mb": lambda: 1000.0 if 0.1 <= time.monotonic() - began < 1.0 else 50_000.0},
              **{**GUARD, "settle_seconds": 0.3})
    oldest, middle, youngest = seen.spans
    assert seen.sent() == [(youngest, "SIGSTOP"), (middle, "SIGSTOP"), (middle, "SIGCONT"), (youngest, "SIGCONT")]
    stop_first, stop_second, resume_first, resume_second = [when for when, _, _ in seen.signals]
    assert stop_second - stop_first < 0.29  # no settle interval between suspensions
    assert resume_first - began >= 1.0 and resume_second - resume_first >= 0.3


def test_between_the_marks_nothing_is_suspended_or_resumed(tmp_path, seen):
    # Short (1,000) from 0.1 s to 0.4 s, then 3,000, between the marks of 2,000 and 4,000, until 1.0 s, then plenty.
    began = time.monotonic()

    def available():
        elapsed = time.monotonic() - began
        return 1000.0 if 0.1 <= elapsed < 0.4 else 3000.0 if 0.4 <= elapsed < 1.0 else 50_000.0

    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 1.6 if k == 0 else 0.5)) for k in range(2)]
    run_queue(jobs, workers=2, log_path=tmp_path / "log.jsonl", stop_file=tmp_path / "STOP",
              **{**LIMITS, "available_mb": available}, **GUARD)
    assert [name for _, name in seen.sent()] == ["SIGSTOP", "SIGCONT"]
    assert seen.signals[1][0] - began >= 1.0  # resumed only above the high mark, not in the band


def test_the_guard_takes_no_step_while_the_memory_figure_is_unknown(tmp_path, seen):
    # Both jobs start on plenty; from 0.1 s on, the figure is unknown in one run and short in the other. The guard
    # stops the younger job on the short figure only (and resumes it when the older has ended, so that the queue
    # does not stand still); on the unknown figure it sends nothing.
    def scenario(prefix, later):
        seen.clear()
        began = time.monotonic()
        jobs = [Job("a", str(tmp_path / f"{prefix}{k}.json"), writer(tmp_path / f"{prefix}{k}.json", 0.8 if k == 0 else 0.5))
                for k in range(2)]
        summary = run_queue(
            jobs, workers=2, log_path=tmp_path / f"{prefix}.jsonl", stop_file=tmp_path / "STOP", **GUARD,
            **{**LIMITS, "available_mb": lambda: 50_000.0 if time.monotonic() - began < 0.1 else later})
        assert summary["ran"] == 2 and not summary["failed"]
        return [name for _, name in seen.sent()]

    assert scenario("u", None) == []
    assert scenario("s", 1000.0) == ["SIGSTOP", "SIGCONT"]


def test_a_job_suspended_before_the_figure_became_unknown_stays_suspended_while_it_is_unknown(tmp_path, seen):
    # Both jobs start on plenty; the figure is short from 0.1 s to 0.3 s, so the younger job is stopped, and then
    # unknown (no fresh host reading). While it is unknown the guard resumes nothing: in one run the figure stays
    # unknown, and the stopped job is resumed only when the older has ended (so that the queue does not stand still);
    # in the other it is plentiful again from 0.6 s, and the stopped job is resumed then, before the older ends.
    def scenario(prefix, back_at):
        seen.clear()
        began = time.monotonic()

        def available():
            elapsed = time.monotonic() - began
            if elapsed < 0.1:
                return 50_000.0
            if elapsed < 0.3:
                return 1000.0
            return 50_000.0 if back_at is not None and elapsed >= back_at else None

        jobs = [Job("a", str(tmp_path / f"{prefix}{k}.json"), writer(tmp_path / f"{prefix}{k}.json", 1.2 if k == 0 else 0.4))
                for k in range(2)]
        summary = run_queue(jobs, workers=2, log_path=tmp_path / f"{prefix}.jsonl", stop_file=tmp_path / "STOP",
                            **GUARD, **{**LIMITS, "available_mb": available})
        assert summary["ran"] == 2 and not summary["failed"]
        older, younger = seen.spans
        assert seen.sent() == [(younger, "SIGSTOP"), (younger, "SIGCONT")]
        stopped_at, resumed_at = seen.signals[0][0] - began, seen.signals[1][0] - began
        assert 0.1 <= stopped_at < 0.3
        return resumed_at, seen.spans[older][1] - began

    resumed_at, older_ended = scenario("u", None)
    assert resumed_at >= older_ended  # never while unknown; only once nothing else was running
    resumed_at, older_ended = scenario("b", 0.6)
    assert 0.6 <= resumed_at < older_ended


def test_a_job_stopped_twice_carries_both_stops(tmp_path, seen):
    # Short from 0.1 s to 0.4 s and from 0.7 s to 1.0 s: the younger job is stopped twice, and its record carries
    # the sum of both stops.
    began = time.monotonic()

    def available():
        elapsed = time.monotonic() - began
        return 1000.0 if (0.1 <= elapsed < 0.4 or 0.7 <= elapsed < 1.0) else 50_000.0

    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 2.0 if k == 0 else 0.8)) for k in range(2)]
    run_queue(jobs, workers=2, log_path=tmp_path / "log.jsonl", stop_file=tmp_path / "STOP",
              **{**LIMITS, "available_mb": available}, **GUARD)
    assert [name for _, name in seen.sent()] == ["SIGSTOP", "SIGCONT", "SIGSTOP", "SIGCONT"]
    row = {r["out"].rsplit("/", 1)[1]: r for r in records(tmp_path / "log.jsonl")}["1.json"]
    assert row["suspended_seconds"] >= 0.35


def test_a_job_killed_while_stopped_does_not_hold_the_queue(tmp_path, seen):
    # Memory is short throughout. The younger job is stopped; then something else (the kernel's memory killer, a
    # person) kills it. The queue records it as failed, with the time it spent stopped, and goes on to the third job.
    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 0.6 if k == 0 else 0.2)) for k in range(3)]
    killed = []

    def available():
        stopped = [pid for _, pid, name in seen.signals if name == "SIGSTOP"]
        if stopped and not killed:
            os.killpg(stopped[0], signal.SIGKILL)
            killed.append(stopped[0])
        return 1000.0

    summary = run_queue(jobs, workers=3, log_path=tmp_path / "log.jsonl", stop_file=tmp_path / "STOP",
                        **{**LIMITS, "available_mb": available}, **GUARD)
    assert summary["ran"] == 2 and [out.rsplit("/", 1)[1] for out, _ in summary["failed"]] == ["1.json"]
    row = {r["out"].rsplit("/", 1)[1]: r for r in records(tmp_path / "log.jsonl")}["1.json"]
    assert row["rc"] == -9 and row["suspended_seconds"] >= 0


def test_a_queue_ended_by_sigterm_resumes_the_jobs_it_stopped(tmp_path):
    # The command line, with real memory readings: a suspend mark above any machine's memory stops the younger job
    # at once. SIGTERM then ends the queue with status 143, and the stopped job runs on and writes its output.
    import ipomdp.infra.job_queue as job_queue

    queue = tmp_path / "queue.tsv"
    queue.write_text("".join(f"a\t{tmp_path / name}\t{writer(tmp_path / name, 1.0)}\n" for name in ("0.json", "1.json")))
    source = str(Path(job_queue.__file__).resolve().parents[2])
    process = subprocess.Popen(
        [sys.executable, "-m", "ipomdp.infra.job_queue", str(queue), "--workers", "2", "--log", str(tmp_path / "log.jsonl"),
         "--stop-file", str(tmp_path / "STOP"), "--rss-cap-mb", "100000", "--min-available-mb", "0",
         "--suspend-below-mb", "1e12", "--resume-above-mb", "2e12", "--settle-seconds", "0"],
        env={**os.environ, "PYTHONPATH": source + os.pathsep + os.environ.get("PYTHONPATH", "")})

    def states():
        """The states of every process in the job groups of the queue. A job is a shell and the command it runs:
        when the stop arrives while the shell is starting its command, only the command shows as stopped."""
        groups = set(subprocess.run(["pgrep", "-P", str(process.pid)], capture_output=True, text=True).stdout.split())
        found = []
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    state, _parent, group = Path(f"/proc/{entry}/stat").read_text().rsplit(")", 1)[1].split()[:3]
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if group in groups:
                    found.append(state)
        return found

    deadline, stopped = time.monotonic() + 10.0, False
    while time.monotonic() < deadline and not stopped:
        stopped = "T" in states()
        time.sleep(0.02)
    assert stopped  # the younger job is stopped
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=10) == 143
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not all((tmp_path / name).exists() for name in ("0.json", "1.json")):
        time.sleep(0.05)
    assert all((tmp_path / name).exists() for name in ("0.json", "1.json"))


def test_a_guarded_queue_that_stops_with_an_error_leaves_no_job_stopped(tmp_path, seen):
    calls = [0]

    def available():
        calls[0] += 1
        if calls[0] > 12:
            raise RuntimeError("the memory reading failed")
        return 1000.0

    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 0.5)) for k in range(2)]
    with pytest.raises(RuntimeError):
        run_queue(jobs, workers=2, log_path=tmp_path / "log.jsonl", stop_file=tmp_path / "STOP",
                  **{**LIMITS, "available_mb": available}, **GUARD)
    # The younger job was stopped when the queue failed. It was resumed on the way out and writes its output.
    older, younger = seen.spans
    assert seen.sent() == [(younger, "SIGSTOP"), (younger, "SIGCONT")]
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not all((tmp_path / f"{k}.json").exists() for k in range(2)):
        time.sleep(0.05)
    assert all((tmp_path / f"{k}.json").exists() for k in range(2))


def test_the_guard_needs_both_marks_in_order(tmp_path):
    job = [Job("a", str(tmp_path / "row.json"), writer(tmp_path / "row.json"))]
    for marks in (dict(suspend_below_mb=2000), dict(resume_above_mb=4000),
                  dict(suspend_below_mb=4000, resume_above_mb=4000), dict(suspend_below_mb=0, resume_above_mb=4000)):
        with pytest.raises(ValueError):
            run_queue(job, workers=1, log_path=tmp_path / "log.jsonl", stop_file=tmp_path / "STOP", **LIMITS, **marks)
    assert not (tmp_path / "row.json").exists()


def test_jobs_wait_for_their_inputs_and_are_reported_blocked_when_those_never_appear(tmp_path):
    reference, arm, orphan = tmp_path / "ref.json", tmp_path / "arm.json", tmp_path / "orphan.json"
    jobs = [
        Job("arms", str(arm), writer(arm), needs=(str(reference),)),      # listed first, runs second
        Job("arms", str(orphan), writer(orphan), needs=(str(tmp_path / "never.json"),)),
        Job("refs", str(reference), writer(reference, 0.1)),
    ]
    summary = run(jobs, tmp_path)
    assert arm.exists() and reference.exists() and not orphan.exists()
    assert summary["ran"] == 2 and summary["blocked"] == [str(orphan)]
    assert [row["out"] for row in records(tmp_path / "log.jsonl")] == [str(reference), str(arm)]  # in that order


def test_queue_files_are_parsed_strictly_and_the_command_line_runs_a_queue(tmp_path):
    out = tmp_path / "row.json"
    queue = tmp_path / "queue.tsv"
    queue.write_text(f"cell:x\t{out}\t{writer(out)}\t250\t\n\ncell:y\t{tmp_path / 'b.json'}\t{writer(tmp_path / 'b.json')}\n")
    jobs = read_queue(queue)
    assert [(job.tag, job.peak_mb, job.needs) for job in jobs] == [("cell:x", 250.0, ()), ("cell:y", None, ())]
    status = main([str(queue), "--workers", "2", "--log", str(tmp_path / "cli.jsonl"), "--stop-file", str(tmp_path / "STOP"),
                   "--rss-cap-mb", "6000", "--min-available-mb", "0", "--tags", "cell", "--first", "1"])
    assert status == 0 and out.exists() and (tmp_path / "b.json").exists()
    queue.write_text(f"a\t{out}\ttrue\na\t{out}\ttrue\n")
    with pytest.raises(ValueError, match="appears twice"):
        read_queue(queue)
    queue.write_text("a\tonly-two-fields\n")
    with pytest.raises(ValueError, match="3 to 5"):
        read_queue(queue)
    with pytest.raises(ValueError):
        Job("a", str(out), "true", peak_mb=0)
    with pytest.raises(ValueError):
        run_queue([], workers=0, log_path=tmp_path / "x.jsonl", stop_file=tmp_path / "STOP", **LIMITS)


def test_jobs_run_niced_in_their_own_session_with_one_numerical_thread(tmp_path):
    out = tmp_path / "env.json"
    probe = ("import json, os; json.dump({'nice': os.nice(0), 'session': os.getsid(0) == os.getpid() or os.getsid(0) != "
             f"{__import__('os').getsid(0)}, 'threads': os.environ.get('OMP_NUM_THREADS')}}, open('{out}', 'w'))")
    run([Job("a", str(out), f'{sys.executable} -c "{probe}"')], tmp_path)
    seen = json.loads(out.read_text())
    assert seen["nice"] >= 10 and seen["session"] and seen["threads"] == "1"


def test_jobs_whose_outputs_share_a_file_name_keep_separate_console_files(tmp_path):
    first, second = tmp_path / "a/row.json", tmp_path / "b/row.json"
    jobs = [Job("a", str(first), f"echo first && {writer(first)}"),
            Job("b", str(second), f"echo second && {writer(second)}")]
    run(jobs, tmp_path)
    console = tmp_path / "log.out"
    assert sorted(path.read_text() for path in console.iterdir()) == ["first\n", "second\n"]
    assert (console / console_name(first)).read_text() == "first\n"
    assert console_name("results/x/a/row.json") == "results__x__a__row.json.out"
