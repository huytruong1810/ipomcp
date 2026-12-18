"""Runs a program on stored decisions and checks that every field comes out as Python stored it, bit for bit.

    port/verify.sh GATE [GATE ...] [--first N | --up-to SECONDS] [--above SECONDS] [--jobs J] [--recheck]

GATE is a list of golden/data/gates (see make_gates.py), e.g. intmcp_uav. --first N takes the N cheapest rows, --up-to S the rows whose
Python run took at most S CPU seconds. The program is called with the list's flags plus --problem and --out. Prints one line per row
that differs (its number for port/trace.sh and the fields, never a value), stops after ten of them, and adds a line to port/PASSED.tsv
when every row is equal; only then the exit status is 0.

--recheck: a row that differs from the stored one is run again with today's Python (the reference in src/), and the port's row is
compared with that one instead. Such a row is printed as STALE (the stored row came from older code) and counts as equal when the two
agree; the PASSED.tsv line then says how many rows were rechecked.

GATE may also be a job table (a .tsv path under the stored results: TAG, OUT, COMMAND[, PEAK MB]), the form in which the owner hands
over the reference rows of a run. Each row's flags are read from its Python command (what follows reachable_decisions, without --out;
--problem is resolved from the repository root), and its stored row is OUT. Every row of the table needs a stored row with the same
set of fields as the port's; a row without one counts as different. Such reference rows may be sealed: this prints only equal or
different and field names, never a value.

Not compared: CPU seconds, and the diagnostics that only Python writes (IGNORED).
"""
import argparse
import hashlib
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
ROOT = Path(os.environ["PORT_MAIN"])
GATES = Path(__file__).parent / "golden" / "data" / "gates"
IGNORED = {"cpu_seconds", "history_cpu_seconds", "total_cpu_seconds", "reference_cpu_seconds", "source", "peak_mb",
           "intmcp_predictions", "intmcp_record_stride", "history_given", "failed_cpu_seconds"}
OPTIONAL = {"ladder"}  # compared when the program writes it
STOP_AFTER = 10


def same(a, b):
    """Equal types and values, dicts with their keys in the same order; floats by their 64 bits."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return struct.pack("<d", a) == struct.pack("<d", b)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    return a == b


def clean(value):
    """Without the CPU times inside a ladder's stages."""
    return [{k: v for k, v in s.items() if k not in IGNORED} for s in value]


def differences(stored, new, extra=()):
    fields = []
    for k in {*stored, *new} - IGNORED - (({*new} - {*stored}) & set(extra)):
        if k in OPTIONAL and (k not in new or k not in stored):
            continue
        if k not in stored or k not in new:
            fields.append(("missing " if k in stored else "extra ") + k)
        elif not same(*((clean(stored[k]), clean(new[k])) if k == "ladder" else (stored[k], new[k]))):
            fields.append(k)
    shared = [k for k in stored if k in new and k not in IGNORED]
    if shared != [k for k in new if k in stored and k not in IGNORED]:
        fields.append("(order of the fields)")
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
    parser.add_argument("--allow-extra", action="append", default=[],
                        help="a field that the port writes and rows of older code lack (e.g. returned_action)")
    args = parser.parse_args()
    failed = 0
    for gate in args.gates:
        rows = job_table(gate) if gate.endswith(".tsv") else [line.split("\t") for line in (GATES / f"{gate}.tsv").read_text().splitlines()]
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
                if not (R / path).exists():
                    return "no stored row"
                run = subprocess.run(command, capture_output=True, text=True)
                if not out.exists():
                    return f"no row (exit {run.returncode}) {run.stderr.strip()[-200:]}"
                new = json.loads(out.read_text())
                stored = differences(json.loads((R / path).read_text()), new, args.allow_extra)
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


def job_table(path):
    """Rows (0, OUT, problem, flags) of a job table, with OUT and the problem relative to the stored results."""
    table = Path(path) if Path(path).is_absolute() else R / path
    rows = []
    for line in table.read_text().splitlines():
        if not line.strip():
            continue
        tag, out, command = line.split("\t")[:3]
        words = command.split("reachable_decisions ", 1)[1].split()
        flags, problem, k = [], "-", 0
        while k < len(words):
            if words[k] == "--out":
                k += 2
                continue
            if words[k] == "--problem":
                problem = str((ROOT / words[k + 1]).relative_to(R))
                k += 2
                continue
            if words[k] in ("&&", ";", ">", "|"):
                raise ValueError(f"{tag}: a command that goes on after the decision")
            flags.append(words[k])
            k += 1
        rows.append(["0", str((ROOT / out).relative_to(R)), problem, " ".join(flags)])
    return rows


def children_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def record(gate, args, compared, total, python, port, stale=0):
    """Adds one line to port/PASSED.tsv."""
    def git(*words):
        return subprocess.run(["git", *words], capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD") + ("+changes" if git("status", "--porcelain", "--", "rust") else "")
    binary = Path(args.binary.split()[0])
    if binary.exists():
        commit += " bin " + hashlib.sha256(binary.read_bytes()).hexdigest()[:16]
    if gate.endswith(".tsv"):  # a job table: its file name only (PASSED.tsv is public)
        gate = Path(gate).name
    chosen = f"first {args.first}" if args.first else f"up to {args.up_to:g} s" if args.up_to else "all"
    if args.above is not None:
        chosen = f"above {args.above:g} s" + ("" if chosen == "all" else ", " + chosen)
    if stale:
        chosen += f", {stale} rechecked with today's Python"
    if args.allow_extra:
        chosen += ", new fields " + " ".join(args.allow_extra)
    path = Path(__file__).parent / "PASSED.tsv"
    if not path.exists():
        path.write_text("date\tcommit\tgate\trows chosen\tequal\tin the list\tPython CPU-s\tport CPU-s\n")
    with path.open("a") as file:
        file.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{commit}\t{gate}\t{chosen}\t{compared}\t{total}\t{python:.0f}\t{port:.1f}\n")


if __name__ == "__main__":
    main()
