#!/bin/sh
# Build the ARM64 assembly engine.
# Layout assumed: repo root has src/*.s, this script lives in tools/.
set -e
cd "$(dirname "$0")/.."
mkdir -p build
cat src/core.s src/load.s src/fwd.s src/tok.s src/main.s > build/all.s
sed -i '1i .arch armv8.2-a+dotprod' build/all.s
# Special-token immediates cannot be encoded as a single MOV; use literal pool.
sed -i 's/    mov     x1, #151644/    ldr     x1, =151644/g; s/    mov     x1, #151645/    ldr     x1, =151645/g' build/all.s
as -o build/all.o build/all.s
ld -o build/qwen3 build/all.o
cp build/qwen3 ./qwen3
echo "BUILD_OK -> ./qwen3"
