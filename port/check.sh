#!/bin/bash
# Compares a text that Python writes with the text that the port writes:
#   port/check.sh primitives | domain NAME [STATES] | beliefs NAME LEVEL SEED STEPS
# The Python text is made once and kept in port/golden/data. Prints "equal", or the first line that differs in both versions.
cd "$(dirname "$0")/.." || exit 1
. port/env.sh
gold=port/golden/data/$(echo "$*" | tr ' ' _).txt; mine=${gold%.txt}.rust
mkdir -p port/golden/data
if [ ! -s "$gold" ]; then
  $PORT_RUN $PORT_PYTHON "port/golden/$1.py" "${@:2}" > "$gold.part" || { tail -5 "$gold.part"; rm -f "$gold.part"; exit 1; }
  mv "$gold.part" "$gold"
fi
$PORT_RUN rust/target/release/ipomcp dump "$@" > "$mine" || { tail -3 "$mine"; echo "the port did not finish"; exit 1; }
if cmp -s "$gold" "$mine"; then echo "equal: $* ($(wc -l < "$gold") lines)"; exit 0; fi
n=$(cmp "$gold" "$mine" 2> /dev/null | sed -n 's/.*line \([0-9]*\).*/\1/p'); n=${n:-$(( $(wc -l < "$mine") + 1 ))}
echo "DIFFERENT: $* at line $n"; echo "python: $(sed -n "${n}p" "$gold" | cut -c1-600)"; echo "rust:   $(sed -n "${n}p" "$mine" | cut -c1-600)"; exit 1
