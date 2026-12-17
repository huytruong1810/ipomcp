"""Runs a program on stored decisions and checks that every field comes out as Python stored it, bit for bit.

    port/verify.sh GATE [GATE ...] [--first N | --up-to SECONDS] [--above SECONDS] [--jobs J] [--recheck]

GATE is a list of golden/data/gates (see make_gates.py), e.g. intmcp_uav. --first N takes the N cheapest rows, --up-to S the rows whose
Python run took at most S CPU seconds. The program is called with the list's flags plus --problem and --out. Prints one line per row
that differs (its number for port/trace.sh and the fields, never a value), stops after ten of them, and adds a line to port/PASSED.tsv
when every row is equal; only then the exit status is 0.

--recheck: a row that differs from the stored one is run again with today's Python (the reference in src/), and the port's row is
compared with that one instead. Such a row is printed as STALE (the stored row came from older code) and counts as equal when the two
agree; the PASSED.tsv line then says how many rows were rechecked.

Not compared: CPU seconds, and the diagnostics that only Python writes (IGNORED).
"""
import argparse
import json
import os
import resource
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(os.environ["PORT_RESULTS"])
GATES = Path(__file__).parent / "golden" / "data" / "gates"
IGNORED = {"cpu_seconds", "history_cpu_seconds", "total_cpu_seconds", "reference_cpu_seconds", "source", "peak_mb",
           "intmcp_predictions", "intmcp_record_stride", "history_given"}
OPTIONAL = {"ladder"}  # compared when the program writes it
STOP_AFTER = 10


def same(a, b):
    """Equal types and values; floats by their 64 bits."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return struct.pack("<d", a) == struct.pack("<d", b)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def clean(value):
    """Without the CPU times inside a ladder's stages."""
    return [{k: v for k, v in s.items() if k not in IGNORED} for s in value]


def differences(stored, new):
    fields = []
    for k in {*stored, *new} - IGNORED:
        if k in OPTIONAL and (k not in new or k not in stored):
            continue
        if k not in stored or k not in new:
            fields.append(("missing " if k in stored else "extra ") + k)
        elif not same(*((clean(stored[k]), clean(new[k])) if k == "ladder" else (stored[k], new[k]))):
            fields.append(k)
    return sorted(fields)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gates", nargs="+")
    parser.add_argument("--binary", required=True)
    parser.add_argument("--first", type=int)
    parser.add_argument("--up-to", type=float)
    parser.add_argument("--above", type=float, help="only the rows whose Python run took more than this many CPU seconds")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--recheck", action="store_true")
    args = parser.parse_args()
    failed = 0
    for gate in args.gates:
        rows = [line.split("\t") for line in (GATES / f"{gate}.tsv").read_text().splitlines()]
        total = len(rows)
        rows = [r for r in rows if args.up_to is None or float(r[0]) <= args.up_to]
        rows = [r for r in rows if args.above is None or float(r[0]) > args.above][: args.first]

        def check(row):
            cpu, path, problem, flags = row
            with tempfile.TemporaryDirectory() as folder:
                out = Path(folder) / "row.json"
                command = [*args.binary.split(), *flags.split(), "--out", str(out)]
                if problem != "-":
                    command += ["--problem", str(R / problem)]
                run = subprocess.run(command, capture_output=True, text=True)
                if not out.exists():
                    return f"no row (exit {run.returncode}) {run.stderr.strip()[-200:]}"
                new = json.loads(out.read_text())
                stored = differences(json.loads((R / path).read_text()), new)
                if not stored or not args.recheck:
                    return ", ".join(stored)
                today = Path(folder) / "python.json"
                command = [*os.environ["PORT_PYTHON"].split(), "-m", "ipomdp.experiments.reachable_decisions", *flags.split(),
                           "--out", str(today)] + (["--problem", str(R / problem)] if problem != "-" else [])
                run = subprocess.run(command, capture_output=True, text=True)
                if not today.exists():
                    return f"stored: {', '.join(stored)}; today's Python wrote no row (exit {run.returncode})"
                now = differences(json.loads(today.read_text()), new)
                return ("STALE " + ", ".join(stored)) if not now else f"stored: {', '.join(stored)}; today: {', '.join(now)}"

        before, compared, bad, stale, python = children_seconds(), 0, 0, 0, 0.0
        with ThreadPoolExecutor(args.jobs) as pool:
            futures = [pool.submit(check, row) for row in rows]
            for number, (row, future) in enumerate(zip(rows, futures), 1):
                difference = future.result()
                compared, python = compared + 1, python + float(row[0])
                if difference.startswith("STALE "):
                    stale += 1
                    print(f"STALE row {number} {row[1]}: {difference[6:]}", flush=True)
                elif difference:
                    bad += 1
                    print(f"DIFFERENT row {number} {row[1]}: {difference}", flush=True)
                if bad == STOP_AFTER:
                    print(f"stopped after {bad} different rows")
                    for waiting in futures:
                        waiting.cancel()
                    break
        port = children_seconds() - before
        rechecked = f", {stale} of them equal to today's Python only" if stale else ""
        print(f"{gate}: {compared - bad} of {compared} equal{rechecked} ({total} in the list); CPU-s Python {python:.0f}, port {port:.1f}",
              flush=True)
        if compared and not bad:
            record(gate, args, compared, total, python, port, stale)
        failed += bad + (compared == 0)
    sys.exit(1 if failed else 0)


def children_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def record(gate, args, compared, total, python, port, stale=0):
    """Adds one line to port/PASSED.tsv."""
    def git(*words):
        return subprocess.run(["git", *words], capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD") + ("+changes" if git("status", "--porcelain", "--", "rust") else "")
    chosen = f"first {args.first}" if args.first else f"up to {args.up_to:g} s" if args.up_to else "all"
    if args.above is not None:
        chosen = f"above {args.above:g} s" + ("" if chosen == "all" else ", " + chosen)
    if stale:
        chosen += f", {stale} rechecked with today's Python"
    path = Path(__file__).parent / "PASSED.tsv"
    if not path.exists():
        path.write_text("date\tcommit\tgate\trows chosen\tequal\tin the list\tPython CPU-s\tport CPU-s\n")
    with path.open("a") as file:
        file.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{commit}\t{gate}\t{chosen}\t{compared}\t{total}\t{python:.0f}\t{port:.1f}\n")


if __name__ == "__main__":
    main()
