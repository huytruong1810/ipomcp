#!/bin/bash
# Shows the first event in which the port departs from Python:
#   port/trace.sh draws|solves GATE N [LIMIT]      row N (from 1) of port/golden/data/gates/GATE.tsv, at most LIMIT events (200,000)
cd "$(dirname "$0")/.." || exit 1
. port/env.sh
IFS=$'\t' read -r _ row problem flags < <(sed -n "$3p" "port/golden/data/gates/$2.tsv")
[ -n "$flags" ] || { echo "no such row"; exit 1; }
[ "$problem" = - ] || flags="$flags --problem $PORT_RESULTS/$problem"
limit=${4:-200000}; d=port/golden/data/trace/$1_$2_$3; mkdir -p "$d"
echo "$row"
if [ "$(cat "$d/limit" 2> /dev/null)" != "$limit" ]; then
  $PORT_RUN $PORT_PYTHON port/trace.py "$1" "$d" --limit "$limit" -- $flags || exit 1
  echo "$limit" > "$d/limit"
fi
[ -x rust/target/trace/ipomcp ] || { echo "build it first: \$PORT_RUN cargo build --offline --profile trace --features trace --manifest-path rust/Cargo.toml"; exit 1; }
rm -f "$d/rust.json"
IPOMCP_TRACE=$1 $PORT_RUN rust/target/trace/ipomcp $flags --out "$d/rust.json" 2>&1 > /dev/null | head -n "$(wc -l < "$d/python.txt")" > "$d/rust.txt"
n=$(cmp "$d/python.txt" "$d/rust.txt" 2>&1 | sed -n 's/.*line \([0-9]*\).*/\1/p')
[ -z "$n" ] && { echo "the same $(wc -l < "$d/python.txt") events"; exit 0; }
echo "first difference at event $n"
for k in $((n - 1)) "$n"; do [ "$k" -gt 0 ] && echo "python $k: $(sed -n "${k}p" "$d/python.txt" | cut -c1-500)"; [ "$k" -gt 0 ] && echo "rust   $k: $(sed -n "${k}p" "$d/rust.txt" | cut -c1-500)"; done
echo "python was in: $(sed -n "${n}p" "$d/where.txt")"
exit 1
