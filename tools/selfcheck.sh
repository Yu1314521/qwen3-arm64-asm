#!/bin/sh
# Sanity check: build, verify invariants, run a smoke test.
set -e
cd "$(dirname "$0")/.."
echo "== 1/3 build =="
./tools/mk.sh
echo "== 2/3 static invariants =="
python3 tools/verify.py | tail -3
echo "== 3/3 smoke test (needs ./model.asmbin) =="
if [ -f model.asmbin ]; then
  ./qwen3 model.asmbin "3+4" | grep -q "3 + 4 = 7" && echo "  OK" || { echo "  FAIL"; exit 1; }
else
  echo "  skipped: model.asmbin not found (see README 'Model format')"
fi
echo "ALL OK"
