"""Which lines of the Python run in the configurations that the port must cover.

    run.sh .venv/bin/python -B port/executed_lines.py OUT.json -- decide --problem ... (the flags of reachable_decisions)

Uses sys.monitoring (each line reports once, so the run is hardly slower) and writes {file: {function: [first line, lines run,
lines in all]}} for our package and the I-NTMCP authors' code.
"""
import ast
import json
import sys
from pathlib import Path

out, sep, argv = sys.argv[1], sys.argv[2], sys.argv[3:]
assert sep == "--"
seen = {}
M = sys.monitoring
TOOL = M.COVERAGE_ID
M.use_tool_id(TOOL, "port")


def on_line(code, line):
    name = code.co_filename
    if "/ipomdp/" in name or "/intmcp/" in name:
        seen.setdefault(name, set()).add(line)
    return M.DISABLE


M.register_callback(TOOL, M.events.LINE, on_line)
M.set_events(TOOL, M.events.LINE)

from ipomdp.experiments import reachable_decisions  # noqa: E402

sys.argv = ["reachable_decisions", *argv]
Path(argv[argv.index("--out") + 1]).unlink(missing_ok=True)
reachable_decisions.main()
M.set_events(TOOL, 0)

result = {}
for name, lines in sorted(seen.items()):
    tree = ast.parse(Path(name).read_text())
    body = {}

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = {n.lineno for stmt in child.body for n in ast.walk(stmt)
                         if isinstance(n, ast.stmt) and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))}
                run = sorted(inner & lines)
                if run:
                    body[prefix + child.name] = [child.lineno, run, sorted(inner)]
                visit(child, prefix + child.name + ".")
            elif isinstance(child, ast.ClassDef):
                visit(child, prefix + child.name + ".")
            else:
                visit(child, prefix)

    visit(tree, "")
    if body:
        result[name] = body
Path(out).write_text(json.dumps(result))
print(sum(len(v[1]) for f in result.values() for v in f.values()), "lines run in", len(result), "files")
