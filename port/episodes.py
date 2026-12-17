"""Plays short episodes with the Python driver and with the port, and compares every field of every step except times and memory.

    port/episodes.sh [DOMAIN ...] [--steps T] [--episodes N]        all five domains, 3 steps, 2 episodes by default

The port is called like `ipomdp.experiments.online_episodes`:
    ipomcp episode --domain D --level L --horizon H --steps T --episode E --arm "FLAGS" --out FILE
It writes the same record to FILE, and one line per step to FILE.progress.jsonl as soon as the step is played. Python's episodes are
played once and kept in golden/data/episodes. Their numbers start at 900, so none of them belongs to a study. Values are never printed.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from verify import same

KEPT = Path(os.environ["EPISODES_KEPT"]) if os.environ.get("EPISODES_KEPT") else Path(__file__).parent / "golden" / "data" / "episodes"  # EPISODES_KEPT: Python episodes of another commit
NOT_COMPARED = {"decision_cpu_i", "update_cpu_i", "rss_mb", "total_cpu_seconds"}
SETTING = {"uav": (2, 3), "wumpus3": (2, 2), "tiger-joint": (2, 3), "rc-cap3": (2, 5), "pe": (2, 3)}  # level, lookahead
INTMCP = "--planner intmcp --budget 1000 --intmcp-variant rejection"
ARMS = {"mcts": "--planner mcts --budget 200 --modeled 100 --particles 0 --profile certified",
        "mcts64": "--planner mcts --budget 200 --modeled 100 --particles 64 --profile certified",
        "ipf": "--planner rts --budget 2 --particles 64 --particle-filter sampled --rts-published",
        "intmcp": INTMCP, "exact": "exact"}
LEFT_OUT = {("wumpus3", "mcts64")}  # Python itself ends with an error there: a belief of 64 particles can lose the true state
INTMCP_EXTRA = {"uav": " --intmcp-end-token", "wumpus3": " --intmcp-end-token", "pe": " --intmcp-model authors --intmcp-rollouts published"}


def clean(record):
    rows = [{k: v for k, v in row.items() if k not in NOT_COMPARED} for row in record["rows"]]
    return {**{k: v for k, v in record.items() if k not in NOT_COMPARED}, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("domains", nargs="*", default=list(SETTING))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--binary", default="rust/target/release/ipomcp")
    args = parser.parse_args()
    KEPT.mkdir(parents=True, exist_ok=True)
    played = equal = 0
    for domain in args.domains or list(SETTING):
        level, horizon = SETTING[domain]
        for arm, flags in ARMS.items():
            if (domain, arm) in LEFT_OUT:
                continue
            flags += INTMCP_EXTRA.get(domain, "") if arm == "intmcp" else ""
            for episode in range(900, 900 + args.episodes):
                words = ["--domain", domain, "--level", str(level), "--horizon", str(horizon), "--steps", str(args.steps),
                         "--episode", str(episode), "--arm", flags, "--out"]
                kept = KEPT / f"{domain}_{arm}_{args.steps}_{episode}.json"
                if not kept.exists():
                    subprocess.run([sys.executable, "-B", "-m", "ipomdp.experiments.online_episodes", *words, str(kept)], check=True)
                with tempfile.TemporaryDirectory() as folder:
                    out = Path(folder) / "episode.json"
                    run = subprocess.run([args.binary, "episode", *words, str(out)], capture_output=True, text=True)
                    played += 1
                    if not out.exists():
                        print(f"DIFFERENT {domain} {arm} {episode}: no record (exit {run.returncode}) {run.stderr.strip()[-200:]}")
                        continue
                    python, port = clean(json.loads(kept.read_text())), clean(json.loads(out.read_text()))
                if same(python, port):
                    equal += 1
                    continue
                where = next((f"step {a.get('step')}: {', '.join(sorted(k for k in {*a, *b} if k not in a or k not in b or not same(a[k], b[k])))}"
                              for a, b in zip(python["rows"], port["rows"]) if not same(a, b)), "the record's own fields or its number of steps")
                print(f"DIFFERENT {domain} {arm} {episode} at {where}")
    print(f"episodes: {equal} of {played} equal")
    sys.exit(equal != played)


if __name__ == "__main__":
    main()
