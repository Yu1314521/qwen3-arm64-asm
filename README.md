# Qwen3-0.6B · Pure ARM64 Assembly Inference Engine

Running a 0.6B language model on an Android phone with a **100% hand-written ARM64 assembly** inference engine — no C, no Java, no Python, no libc. Only Linux syscalls.

**16 KB of assembly runs a 650 MB model at up to 67 tok/s.**

---

## What this is

A from-scratch reimplementation of [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (x86-64 Assembly LLM) for **ARM64 / Android**, optimized from 0.5 tok/s (emulated x86 under QEMU) to **67 tok/s native**.

| Stage | Speed | Notes |
|---|---:|---|
| x86 assembly under QEMU TCG | 0.5–0.7 tok/s | Original project, emulated |
| **Native ARM64 rewrite** | 26–34 tok/s | 9 bugs fixed, numpy-verified |
| 4 independent accumulators | 43–51 tok/s | The big one: peak was measured wrong |
| Scale vectorization + `ldp` | 60–68 tok/s | Final single-thread |

**~100x end-to-end.**

---

## Quick start

```bash
# 1. Build (needs binutils for aarch64 — the `as` and `ld` you already have)
cd tools && ./mk.sh          # produces ../qwen3

# 2. Get a model (see "Model format" below)

# 3. Run
./qwen3 model.asmbin "What is 2+2?"
```

Self-check everything:

```bash
cd tools && ./selfcheck.sh
```

---

## Model format

`.asmbin` — the format from `alesha-pro/llm.asm`. To produce one:

```bash
git clone https://github.com/alesha-pro/llm.asm
cd llm.asm
python3 scripts/export_weights.py \
  --model-dir /path/to/Qwen3-0.6B \
  --out qwen3-0.6b.asmbin \
  --scale-dtype fp32          # IMPORTANT: this engine requires fp32 scales
```

> **This engine only accepts `--scale-dtype fp32`.** fp16 scales will be rejected
> with a clear error. fp16 caused repeated bugs in hand-written assembly (fcvtl
> register aliasing), and since the engine is *compute-bound*, 5.9% more bytes
> cost nothing.

Model sources: `Qwen/Qwen3-0.6B` on HuggingFace, or `hf-mirror.com` (China).

---

## Architecture

```
main.s   (474 lines)  entry, argv, chat template, generation loop, output
load.s   (477 lines)  .asmbin parsing, header validation, workspace layout, RoPE tables
fwd.s    (653 lines)  28-layer forward pass
core.s   (871 lines)  GEMV, quantization, RMSNorm, SiLU, softmax, RoPE, attention
tok.s    (168 lines)  BPE tokenizer (Fibonacci hash, 524288 slots)
         ─────────
         3,718 lines of pure ARM64 assembly
```

Memory at runtime: 650 MB model (mmap, read-only) + 227 MB workspace (KV cache for 1024 ctx).

Key instruction: `sdot` (int8 dot product, 16 MACs per instruction).

---

## Design decisions (learned the hard way)

**1. Four independent accumulators, not one.**
A single `sdot` accumulator chain is latency-bound: 13.8 G MAC/s.
Four independent chains reach **56 G MAC/s**. This alone was 1.43x.

> Lesson: *measure peak throughput with enough independent accumulators, or you
> measure latency.*

**2. Keep a single sequential memory stream.**
Three multi-stream variants all lost:
| Variant | Result |
|---|---:|
| 4 rows interleaved | 0.91x |
| Weight rows interleaved on disk | 0.66x |
| 2 rows sharing activations | 0.56x |

On this SoC the hardware prefetcher falls apart with more than one stream.

**3. fp32 scales.**
fp16 in hand-written NEON caused register-aliasing bugs that took hours to find.

**4. `MAXSEQ = 1024`.**
4096 needs 902 MB workspace → OOM. 1024 needs 227 MB.

**5. Zeroing accumulators is not optional.**
`sdot` accumulates. A test once passed only because a fresh process had zeroed registers.

---

## What does NOT work (all measured, not guessed)

| Idea | Result | Why |
|---|---:|---|
| Q4 quantization | **0%** | Engine is compute-bound, DRAM traffic is ~0% |
| Multi-thread (PRoot) | 35x slower | PRoot serializes threads |
| Multi-process (fork) | OOM / deadlock | — |
| `smmla` / i8mm batch | 1.04x | At batch=1, effective throughput == `sdot` |
| Loop unrolling x2 | 0.85x | Register pressure |
| Radix change (ternary/decimal/RNS) | slower | Binary hardware |
| Vocab prune to 32k | slower | Chinese tokens ×2.89 |

The only two wins: **attention vectorization (1.18x)** and **vocab prune to 112k (1.12x)**.

---

## Verification

Two independent checks, both in `tools/`:

- **`ref.py`** — a NumPy reference implementation that reads the same `.asmbin` and
  prints intermediate values layer by layer. Used to hunt the 9 hardware bugs.
- **`verify.py`** — 5 static invariants over the assembly:
  global variable width vs `.skip`, stack frame closure + 16B alignment,
  `sdot` accumulator zeroing, stack slot bounds, caller-saved registers across `bl`.

Both run in CI-less fashion: `python3 tools/verify.py`.

---

## Known limitations

**The model is 0.6B. It lies.**

Ask it about weather and it will invent a plausible-looking forecast with
humidity, wind direction and air quality — with no network access. This is
inherent to the model size, not a bug in the engine.

| Task | Can it? |
|---|---|
| Arithmetic, time, simple code | Yes |
| Multi-step reasoning | Partially, often truncated |
| Drawing / SVG / animation | No |
| Any real-time fact | **No — it fabricates** |

The engine is the deliverable here, not the assistant.

---

## Environment notes

- **CPU frequency is the biggest variable.** Identical code measured 18–67 tok/s
  across sessions because the system throttles `scaling_max_freq`.
  Always report the frequency alongside any tok/s number.
- `targetSdkVersion 28` is required to `exec()` a binary from app storage on
  Android 10+ (W^X policy). Termux does the same.

---

## Credits

- [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) — the original
  x86-64 pure-assembly LLM and the `.asmbin` format. MIT.
- Qwen3-0.6B by Alibaba Qwen team.

## License

MIT — see [LICENSE](LICENSE).
