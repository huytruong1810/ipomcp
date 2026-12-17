"""Runs Python and the port on the same rows, now and under the same conditions, and reports CPU time and peak memory.

    port/speed.sh [GATE ...] [--rows 20] [--jobs J] [--cap SECONDS] --out SPEED.md

For each list, ROWS rows spread evenly by rank from the cheapest to the dearest whose stored Python run took at most CAP CPU seconds
(run.sh stops any process after 7,200 CPU seconds). Each chosen row is run by Python and then by the port, J rows at a time; both
rows must be equal (as in verify.py). Reported per list: the process CPU seconds and peak resident memory of both (from wait4), and
the decision's own `cpu_seconds` field of both rows. Nothing but times, memory and "equal" is printed.
"""
import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verify import GATES, R, differences


def run(command):
    """(CPU seconds, peak MB) of one process."""
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    return usage.ru_utime + usage.ru_stime, usage.ru_maxrss / 1024, process.returncode


def chosen(rows, count, cap):
    rows = sorted((r for r in rows if float(r[0]) <= cap), key=lambda r: float(r[0]))
    if len(rows) <= count:
        return rows
    return [rows[round(k * (len(rows) - 1) / (count - 1))] for k in range(count)]


def measure(row, binary):
    _, path, problem, flags = row
    extra = ["--problem", str(R / problem)] if problem != "-" else []
    with tempfile.TemporaryDirectory() as folder:
        python_out, port_out = Path(folder) / "python.json", Path(folder) / "port.json"
        python = run([*os.environ["PORT_PYTHON"].split(), "-m", "ipomdp.experiments.reachable_decisions", *flags.split(),
                      *extra, "--out", str(python_out)])
        port = run([binary, *flags.split(), *extra, "--out", str(port_out)])
        if python[2] != 0 or port[2] != 0:
            # A killed run (memory, the CPU limit) has no time to report: it is listed and left out of every sum.
            return python, port, None, None, f"killed (exit Python {python[2]}, port {port[2]})"
        if not python_out.exists() or not port_out.exists():
            return python, port, None, None, "no row"
        a, b = json.loads(python_out.read_text()), json.loads(port_out.read_text())
        own = (a.get("cpu_seconds", a.get("reference_cpu_seconds")), b.get("cpu_seconds", b.get("reference_cpu_seconds")))
        return python, port, *own, "equal" if not differences(a, b) else "DIFFERENT"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gates", nargs="*")
    parser.add_argument("--rows", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cap", type=float, default=6000)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--python-label", default="the Python in PYTHONPATH", help="which Python code ran, for the report's first line")
    args = parser.parse_args()
    gates = args.gates or sorted(p.stem for p in GATES.glob("*.tsv"))
    out = Path(args.out)
    lines = [f"Measured {time.strftime('%Y-%m-%d %H:%M')}, {args.jobs} rows at a time, Python and the port on each row in turn; "
             f"Python: {args.python_label}; rows whose stored Python run took at most {args.cap:g} CPU-s.", "",
             "| list | rows | Python CPU-s | port CPU-s | ratio (median) | Python peak MB (median / max) | port peak MB (median / max) | "
             "decision CPU-s Python / port | equal |",
             "|---|---|---|---|---|---|---|---|---|"]
    detail = ["list\trow\tstored Python CPU-s\tPython CPU-s\tport CPU-s\tPython MB\tport MB\tdecision Python\tdecision port\tresult"]
    for gate in gates:
        rows = chosen([line.split("\t") for line in (GATES / f"{gate}.tsv").read_text().splitlines()], args.rows, args.cap)
        with ThreadPoolExecutor(args.jobs) as pool:
            results = list(pool.map(lambda r: measure(r, args.binary), rows))
        for row, (python, port, own_python, own_port, result) in zip(rows, results):
            detail.append(f"{gate}\t{row[1]}\t{row[0]}\t{python[0]:.2f}\t{port[0]:.2f}\t{python[1]:.0f}\t{port[1]:.0f}\t{own_python}\t{own_port}\t{result}")
        killed = sum(r[4].startswith("killed") for r in results)
        results = [r for r in results if not r[4].startswith("killed")] or results[:0]
        if not results:
            lines.append(f"| {gate} | 0 | | | | | | | every row killed ({killed}) |")
            out.write_text("\n".join(lines) + "\n")
            continue
        note = f", {killed} killed" if killed else ""
        cpu_python, cpu_port = sum(r[0][0] for r in results), sum(r[1][0] for r in results)
        ratio = statistics.median(r[0][0] / max(r[1][0], 1e-3) for r in results)
        mb_python, mb_port = [r[0][1] for r in results], [r[1][1] for r in results]
        own = [(r[2], r[3]) for r in results if r[2] is not None and r[3] is not None]
        equal = sum(r[4] == "equal" for r in results)
        lines.append(f"| {gate} | {len(results)} | {cpu_python:.0f} | {cpu_port:.1f} | {ratio:.1f} | {statistics.median(mb_python):.0f} / "
                     f"{max(mb_python):.0f} | {statistics.median(mb_port):.0f} / {max(mb_port):.0f} | {sum(a for a, _ in own):.0f} / "
                     f"{sum(b for _, b in own):.1f} | {equal} of {len(results)}{note} |")
        print(lines[-1], flush=True)
        out.write_text("\n".join(lines) + "\n")
        out.with_suffix(".tsv").write_text("\n".join(detail) + "\n")


if __name__ == "__main__":
    main()
