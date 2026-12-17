"""Writes port/SCOPE.md: the Python functions that run in the paper's configurations, so everything else can be left out.

    . port/env.sh; $PORT_RUN $PORT_PYTHON port/scope.py

For every gate it takes the cheapest row, the cheapest of each budget and particle count below 60 CPU-s and the cheapest above 5, runs them under
executed_lines.py and joins the lines that ran.
"""
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
R = Path(os.environ["PORT_RESULTS"])
GATES = HERE / "golden" / "data" / "gates"
SHORT = {"exact": "E", "mcts": "B", "ipf": "F", "intmcp": "N"}

runs = defaultdict(lambda: defaultdict(lambda: [0, set(), set()]))  # file -> function -> [line, {gate}, lines run]
size = {}
done = 0
for path in sorted(GATES.glob("*.tsv")):
    gate, rows, kinds = path.stem, [line.split("\t") for line in path.read_text().splitlines()], set()
    chosen = []
    for cpu, row, problem, flags in rows:
        words = flags.split()
        kind = tuple(words[words.index(w) + 1] for w in ("--budget", "--particles", "--horizon") if w in words)
        long = float(cpu) > 5 and "long" not in kinds
        if (float(cpu) < 60 or not chosen) and (kind not in kinds or long):
            kinds |= {kind} | ({"long"} if long else set())
            chosen.append((problem, flags))
    for problem, flags in chosen:
        with tempfile.TemporaryDirectory() as folder:
            command = [sys.executable, "-B", str(HERE / "executed_lines.py"), f"{folder}/lines.json", "--", *flags.split(), "--out", f"{folder}/row.json"]
            if problem != "-":
                command += ["--problem", str(R / problem)]
            run = subprocess.run(command, capture_output=True, text=True, env=os.environ)
            if run.returncode:
                print("failed", gate, flags, run.stderr[-300:])
                continue
            for name, functions in json.loads(Path(f"{folder}/lines.json").read_text()).items():
                name = name.split("/src/ipomdp/")[-1] if "/src/ipomdp/" in name else "i-ntmcp/" + name.split("/intmcp/")[-1]
                for function, (line, lines, inner) in functions.items():
                    entry = runs[name][function]
                    entry[0] = line
                    entry[1].add(gate)
                    entry[2] |= set(lines)
                    size[name, function] = len(inner)
            done += 1
print(done, "runs")

parts = defaultdict(set)
text = ["# What runs: the Python functions that the port must cover", "",
        f"Made by `port/scope.py` from {done} decisions and references in the paper's configurations. Leave out what is not listed, and the statements",
        "of a listed function that did not run. The sample can miss a rare branch: where one could be reached, write `unimplemented!` with the Python",
        "file and line in the message, and port it when a row reaches it.", "",
        "Used by: E exact solver, B our planner (`--planner mcts`), F IPF + RTS, N I-NTMCP; a lower-case `p` after the letter means that it runs on Pursuit-Evasion only.", ""]
total = [0, 0]
for name in sorted(runs):
    ran = sum(len(v[2]) for v in runs[name].values())
    total[0] += ran
    text += [f"## {name} ({ran} statements run)", "", "| Function | Line | Statements run | Used by |", "|---|---|---|---|"]
    for function, (line, gates, lines) in sorted(runs[name].items(), key=lambda kv: kv[1][0]):
        used = []
        for kind, letter in SHORT.items():
            domains = {g.split("_")[1] for g in gates if g.startswith(kind + "_")}
            if domains:
                used.append(letter + ("p" if domains == {"pe"} else ""))
        text.append(f"| `{function}` | {line} | {len(lines)} of {size[name, function]} | {' '.join(used)} |")
    text.append("")
text[6:6] = [f"In all {total[0]} statements run, in {sum(len(v) for v in runs.values())} functions and {len(runs)} files.", ""]
(HERE / "SCOPE.md").write_text("\n".join(text))
(HERE / "golden" / "data" / "executed.json").write_text(json.dumps({n: {f: [v[0], sorted(v[2])] for f, v in fs.items()} for n, fs in runs.items()}))
print(total[0], "statements,", sum(len(v) for v in runs.values()), "functions")
