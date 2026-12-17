"""Runs `ipomcp batch` on rows of gate lists and checks every row against the stored one, as verify.py does (field names only).

    port/batch_check.sh GATE [GATE ...] (gate lists or job tables, as in verify.py) [--first N | --up-to SECONDS] [--threads N]

The batch is run twice on the same output file: the second run must find every task done and add nothing.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from verify import GATES, R, differences, job_table  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gates", nargs="+")
    parser.add_argument("--binary", required=True)
    parser.add_argument("--first", type=int)
    parser.add_argument("--up-to", type=float)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--allow-extra", action="append", default=[], help="as in verify.py")
    args = parser.parse_args()
    stored, lines = {}, []
    for gate in args.gates:
        rows = job_table(gate) if gate.endswith(".tsv") else [line.split("\t") for line in (GATES / f"{gate}.tsv").read_text().splitlines()]
        rows = [r for r in rows if args.up_to is None or float(r[0]) <= args.up_to][: args.first]
        for cpu, path, problem, flags in rows:
            words = flags.split() + (["--problem", str(R / problem)] if problem != "-" else [])
            tag = f"{gate}/{path}"
            stored[tag] = R / path
            lines.append(json.dumps({"tag": tag, "args": words}))
    with tempfile.TemporaryDirectory() as folder:
        tasks, out = Path(folder) / "tasks.jsonl", Path(folder) / "out.jsonl"
        tasks.write_text("\n".join(lines) + "\n")
        command = [*args.binary.split(), "batch", str(tasks), str(out), "--threads", str(args.threads)]
        first = subprocess.run(command, capture_output=True, text=True)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        again = subprocess.run(command, capture_output=True, text=True)
        added = len(out.read_text().splitlines()) - len(rows)
    print(first.stderr.strip()[-2000:])
    bad = 0
    found = {}
    for row in rows:
        tag = row.pop("batch")
        found[tag] = row
    for tag in stored:
        if tag not in found:
            bad += 1
            print(f"MISSING {tag}")
            continue
        difference = differences(json.loads(stored[tag].read_text()), found[tag], args.allow_extra)
        if difference:
            bad += 1
            print(f"DIFFERENT {tag}: {', '.join(difference)}")
    print(f"batch: {len(stored) - bad} of {len(stored)} equal, {len(rows)} rows written (exit {first.returncode}); "
          f"second run added {added} rows (exit {again.returncode})")
    sys.exit(1 if bad or added or first.returncode or again.returncode else 0)


if __name__ == "__main__":
    main()
