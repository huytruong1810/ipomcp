"""Lists of stored Python rows that the port must reproduce, cheapest first: golden/data/gates/<gate>_<domain>.tsv.

    . port/env.sh; $PORT_RUN $PORT_PYTHON port/golden/make_gates.py

One line per row: CPU seconds of the Python run, the stored row, its problem file ("-" for an exact reference), and the flags of
`reachable_decisions` without --problem and --out. Only the configurations that the paper uses are listed. Nothing about a
decision's quality is read or printed (Pursuit-Evasion is blind).
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ipomdp.experiments import profile  # noqa: E402

R = Path(os.environ["PORT_RESULTS"])
OUT = Path(__file__).parent / "data" / "gates"
REFS = ["s4_compute_benchmark_20261022/uav/refs", "s4_compute_benchmark_20261022/wumpus/refs", "r2b_scaling_uav_20261024/refs",
        "t1_tiger_m1_20261028/refs", "t1_tiger_m1_20261028/problems", "wide_prior_20261105/refs",
        *(f"rc_compute_20261210/refs/{c}" for c in ("cap3", "cap4", "cap7")),
        *sorted(str(p.relative_to(R)) for p in (R / "pe_compute_20261210/refs").iterdir() if p.is_dir())]
ROWS = ["s4_compute_benchmark_20261022/part2/uav/rows", "s4_compute_benchmark_20261022/part2/wumpus/rows",
        "r2b_scaling_uav_20261024/part2/rows", "t1_tiger_m1_20261028/part2/rows",
        "intmcp_end_adoption_20261212/rows/s4_compute_benchmark_20261022/uav/rows",
        "intmcp_end_adoption_20261212/rows/s4_compute_benchmark_20261022/wumpus/rows",
        "intmcp_end_adoption_20261212/rows/r2b_scaling_uav_20261024/part2/rows",
        "intmcp_end_adoption_20261212/rows/s4_seeds_20261102/part2/rows",
        "f3_ipf_rerun_20261106/t1/rows", "f3_ipf_rerun_20261106/uav/rows", "f3_ipf_rerun_20261106/uav_seeds/rows",
        "intmcp_end_adoption_20261212/rows/r2b_scaling_uav_20261024/part2/seeds/rows",
        "intmcp_end_adoption_20261212/rows/figures_20261115/part2/fig_a/rows",
        "wumpus_compute_20261210/ibds_capped/rows", "t1_compression_20261204/rows",
        "wide_prior_20261105/part2/rows", "f3_ipf_rerun_20261106/t4/rows", "f3_ipf_rerun_20261106/t4_seeds/rows",
        "f3_ipf_rerun_20261106/wumpus/rows", "ipf_particles_20261204/rows",
        *sorted(str(p.relative_to(R)) for d in ("rc_compute_20261210/arms", "pe_compute_20261210/arms")
                for p in (R / d).glob("*/*") if p.is_dir())]
FAMILY = {"uav": "uav", "wumpus3": "wumpus", "wumpus4": "wumpus", "tiger-joint": "tiger"}


def family(domain, prior=None):
    """The list's name: `wide` for the tiger problems whose prior spreads over M models of j."""
    return "wide" if prior else FAMILY.get(domain) or domain.split("-")[0]


def key(r, seed):
    return r["domain"], r["level"], r["horizon"], seed, r["steps"], r["digest"]


gates, problems, skipped = defaultdict(list), {}, defaultdict(int)
for folder in REFS:
    for path in sorted((R / folder).glob("*.json")):
        r = json.loads(path.read_text())
        if r.get("ended") or "digest" not in r:
            continue
        # Problems with a given history (wide prior) share the key of their prior; the rows name them, see below.
        problems.setdefault(key(r, r["seed"]), []).append((path.relative_to(R), r.get("prior")))
        if "q" not in r:
            continue
        flags = f"reference --domain {r['domain']} --level {r['level']} --horizon {r['horizon']} --seed {r['seed']} --steps {r['steps']}"
        if r.get("prior"):
            flags += f" --prior-m {r['prior']['M']} --prior-w0 {r['prior'].get('w0', 0.0)}"
        if r.get("history_given"):
            flags += f" --history-from {R / path.relative_to(R)}"
        if r.get("opponent_horizon"):
            flags += f" --opponent-horizon {r['opponent_horizon']}"
        gates["exact_" + family(r["domain"], r.get("prior"))].append((r["reference_cpu_seconds"], path.relative_to(R), "-", flags))

own = profile.recorded(profile.own_options("certified"))
seen = set()
for folder in ROWS:
    for path in sorted((R / folder).glob("*.json")):
        real = path.resolve()
        if real in seen or path.name.endswith(".end.json"):
            continue
        seen.add(real)
        r = json.loads(path.read_text())
        if "planner" not in r:
            skipped["not a decision"] += 1
            continue
        candidates = problems.get(key(r, r["problem_seed"]), [])
        if len(candidates) > 1:
            # The row's file is named after its problem's file (M128_h2_047.json gives M128_h2_047_n64_100.json).
            candidates = [c for c in candidates if path.name.startswith(c[0].stem + "_")]
            if len(candidates) != 1:
                skipped["problem file not certain"] += 1
                continue
        problem, prior = candidates[0] if candidates else (None, None)
        if problem is None:
            skipped["no problem file found"] += 1
            continue
        kind, name = r["planner"], family(r["domain"], prior)
        flags = f"decide --planner {kind} --budget {r['budget']} --seed {r['seed']}"
        if kind == "mcts":
            if r["modeled"] == "exact":
                skipped["another configuration of our planner"] += 1
                continue
            levels = profile.recorded(profile.level_options("certified", r["modeled"] or r["budget"]))
            if r.get("certified") != own or r.get("modeled_options") != levels or r.get("compression"):
                skipped["another configuration of our planner"] += 1
                continue
            flags += f" --modeled {r['modeled']} --particles {r['particles']} --profile certified"
            if "ladder" in r:
                flags += " --ladder " + " ".join(str(s["budget"]) for s in r["ladder"])
            gate = "mcts_" + name
        elif kind == "rts":
            if r.get("rts_variant") != "published" or r["particle_filter"] != "sampled":
                skipped["another IPF + RTS configuration"] += 1
                continue
            flags += f" --particles {r['particles']} --particle-filter sampled --rts-published"
            gate = "ipf_" + name
        else:
            token = name in ("uav", "wumpus")
            if (r.get("intmcp_variant") != "rejection" or r.get("intmcp_opponent") or r.get("intmcp_uct_c")
                    or bool(r.get("intmcp_end_token")) != token):
                skipped["another I-NTMCP configuration"] += 1
                continue
            flags += " --intmcp-variant rejection"
            flags += " --intmcp-end-token" if token else ""
            flags += " --intmcp-end-diag" if "intmcp_end_diag" in r else ""
            if r.get("intmcp_model"):
                flags += f" --intmcp-model {r['intmcp_model']} --intmcp-rollouts {r['intmcp_rollouts']}"
            gate = "intmcp_" + name
        cpu = r.get("total_cpu_seconds") or r.get("cpu_seconds", 0) + r.get("history_cpu_seconds", 0)
        gates[gate].append((cpu, path.relative_to(R), problem, flags))

OUT.mkdir(parents=True, exist_ok=True)
print(f"{'gate':16s} rows   CPU-h  cheapest s  median s  dearest s")
for gate, rows in sorted(gates.items()):
    rows.sort(key=lambda row: (row[0], str(row[1])))
    (OUT / f"{gate}.tsv").write_text("".join(f"{c:.2f}\t{p}\t{q}\t{f}\n" for c, p, q, f in rows))
    cpu = [row[0] for row in rows]
    print(f"{gate:16s} {len(rows):5d} {sum(cpu) / 3600:7.1f} {cpu[0]:9.2f} {cpu[len(cpu) // 2]:9.1f} {cpu[-1]:9.0f}")
print("left out:", dict(skipped))
