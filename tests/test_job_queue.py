"""The job queue: every rule of ``ipomdp.infra.job_queue`` on tiny real processes.

Each job here is a shell command that sleeps briefly and writes a file, so the
tests exercise real process start, exit status, accounting and files, not a
mock of them. Memory rules are tested with small declared peaks and with the
two measurements (machine memory, process-tree memory) replaced by functions
the test controls; nothing here allocates real memory.
"""

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from ipomdp.infra.job_queue import Job, main, read_queue, run_queue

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
    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 0.15)) for k in range(6)]
    run(jobs, tmp_path, workers=2)
    assert len(seen.spans) == 6 and seen.overlap() == 2
    started = time.monotonic()
    run([Job("a", str(tmp_path / f"p{k}.json"), writer(tmp_path / f"p{k}.json", 0.2)) for k in range(4)], tmp_path, workers=4)
    assert time.monotonic() - started < 0.7  # four at once, not one after another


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
    jobs = [Job("a", str(tmp_path / f"s{k}.json"), writer(tmp_path / f"s{k}.json", 0.15), 400.0) for k in range(4)]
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
    assert second[1] - first[1] >= 0.12


def test_nothing_starts_while_the_machine_is_short_of_memory(tmp_path):
    readings = iter([100.0] * 8)  # eight polls below the threshold, then plenty

    def available():
        return next(readings, 50_000.0)

    out = tmp_path / "row.json"
    started = time.monotonic()
    summary = run_queue([Job("a", str(out), writer(out))], workers=1, log_path=tmp_path / "log.jsonl",
                        stop_file=tmp_path / "STOP", **{**LIMITS, "min_available_mb": 8000, "available_mb": available})
    assert summary["ran"] == 1 and time.monotonic() - started >= 8 * 0.02


def test_with_count_growth_the_available_memory_must_cover_the_growth_still_owed(tmp_path, seen):
    def jobs(prefix):
        return [Job("a", str(tmp_path / f"{prefix}{k}.json"), writer(tmp_path / f"{prefix}{k}.json", 0.15), 2500.0)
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

    jobs = [Job("a", str(tmp_path / f"c{k}.json"), writer(tmp_path / f"c{k}.json", 0.3), 1000.0 if k == 0 else 2500.0)
            for k in range(4)]
    run_queue(jobs, workers=4, log_path=tmp_path / "clamp.jsonl", stop_file=tmp_path / "STOP", count_growth=True,
              **{**LIMITS, "rss_cap_mb": 1e9, "min_available_mb": 4000, "available_mb": lambda: 10_000.0,
                 "tree_rss_mb": measured})
    assert seen.overlap() == 3
    # Exactly the reserve left is enough: with 5,000 to remain, the second job (10,000 - 2,500 - 2,500) starts.
    seen.clear()
    jobs = [Job("a", str(tmp_path / f"e{k}.json"), writer(tmp_path / f"e{k}.json", 0.15), 2500.0) for k in range(3)]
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


GUARD = dict(suspend_below_mb=2000, resume_above_mb=4000, settle_seconds=0.0)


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
        assert rows[name]["suspended_seconds"] >= 0.35 and rows[name]["wall_seconds"] >= 0.55
        assert rows[name]["ok"] and (tmp_path / name).read_text() == "done"  # stopped and resumed, not harmed
    # Without the guard the same memory readings stop nothing.
    _, rows = scenario("n")
    assert not seen.signals and all("suspended_seconds" not in row for row in rows.values())


def test_the_guard_keeps_the_oldest_job_running_and_admits_nothing_while_a_job_is_suspended(tmp_path, seen):
    # Memory is short throughout. Of two running jobs the younger is stopped and the older runs on; the third job
    # is not admitted while one is stopped, although a third worker is free. When the older ends, the stopped one
    # is resumed although memory is still short, so the queue cannot stand still. Every job ends, in queue order.
    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 0.3)) for k in range(3)]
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


def test_the_guard_takes_one_step_per_settle_interval(tmp_path, seen):
    # Three jobs start together, and memory is short from 0.1 s to 1.0 s. With 0.3 s between steps, the two younger
    # jobs are stopped 0.3 s apart and, once memory is back, resumed 0.3 s apart.
    began = time.monotonic()
    jobs = [Job("a", str(tmp_path / f"{k}.json"), writer(tmp_path / f"{k}.json", 2.0 if k == 0 else 1.0)) for k in range(3)]
    run_queue(jobs, workers=3, log_path=tmp_path / "log.jsonl", stop_file=tmp_path / "STOP",
              **{**LIMITS, "available_mb": lambda: 1000.0 if 0.1 <= time.monotonic() - began < 1.0 else 50_000.0},
              **{**GUARD, "settle_seconds": 0.3})
    oldest, middle, youngest = seen.spans
    assert seen.sent() == [(youngest, "SIGSTOP"), (middle, "SIGSTOP"), (middle, "SIGCONT"), (youngest, "SIGCONT")]
    times = [when for when, _, _ in seen.signals]
    assert all(later - earlier >= 0.3 for earlier, later in zip(times, times[1:]))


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
