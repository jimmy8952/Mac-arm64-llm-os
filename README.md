# Mac-arm64-llm-os

**A 12 KB bare-metal operating system written in 100% pure ARM64 assembly that boots and runs `Qwen/Qwen3-0.6B` natively on Apple Silicon (M1/M2/M3/M4) via Hypervisor.framework (HVF).**

Zero C, zero C++, zero Rust, zero libc, zero libm, zero Linux, zero macOS inside the VM.

Assembled directly with macOS built-in `clang --target=aarch64-none-elf` (`2,824` lines of ARM64 assembly across 5 files → **12,288 bytes / 12.00 KiB** raw bootable kernel image).

---

## Highlights

- **12.00 KiB (`12,288 B`) bare-metal kernel** — includes ARM64 boot header, 1-level 1 GiB MMU + L1/L2 cache setup, Device Tree (FDT) parser, PSCI multi-core SMP wakeup, PL011 UART console, full math library (`expf`, `sincos_f64`, `RMSNorm`, `Softmax`, `SiLU`, `RoPE`, `argmax`), native `SDOT` + `FP16` Q8_0 matmul engine, BPE tokenizer, and full 28-layer Qwen3-0.6B Transformer with persistent multi-turn KV-cache.
- **0.76 ms cold boot** to interactive `arm64-llm>` chat on Apple M3 Max (8 cores, native HVF).
- **102.8 tok/s decode** on Apple M3 Max (8 cores, native HVF) — **84.8 GB/s** measured real `SDOT` LM-Head bandwidth (`151,936 × 1,024` in `1.9 ms`).
- **Silent & power-friendly**: secondary cores sleep in `WFE` and wake via `SEV` only during matmul — zero busy-wait fan spin when idle!
- **Full UTF-8 English & Chinese multi-turn chat** over PL011 UART, supporting `/think`, `/nothink`, `/clear`, `/info`, `/bench`, `/help`, `/halt`.

---

## Live Demo (Apple M3 Max, 8 HVF Cores)

```text
==============================================================================
  llm-arm64-os v1.0 | Bare-Metal Qwen3-0.6B in Pure ARM64 Assembly (M3 Max)
==============================================================================
  CPU    : Apple Silicon HVF (NEON+SDOT+MMU Cache) | Online Cores: 8 | Boot: 764 us
  Zone 1 : [Model Weights]  0x48000000 .. 0x6E5A90C0 (613 MiB, zero-copy)
  Zone 2 : [Compute Arena]  0x6E600000 .. 0x8E600000 (512 MiB, KV-Cache + Scratch)
  Model  : ASML v2 Verified! | Layers=28 Dim=1024 Vocab=151936
==============================================================================
  Type any message (EN/中文) to chat! Commands: /think /nothink /clear /bench /halt

arm64-llm> Explain what an operating system is in 2 simple sentences.
An operating system is a software that manages computer hardware and provides a platform for running applications.
  [arm64-llm] decode: 18 tok in 175 ms (102.8 tok/s, 8 cores) ctx=45/2048
arm64-llm> 用一句话介绍一下你自己。
我是一个智能助手，帮助你解决问题和提供支持。
  [arm64-llm] decode: 12 tok in 147 ms (81.3 tok/s, 8 cores) ctx=76/2048
arm64-llm> /bench
  [Bench] Running REAL 151,936x1,024 Qwen3 LM-Head Matmul (SDOT+FP16)...
  [Bench] Computed 157 MiB LM-Head in 1.9 ms  =>  84.8 GB/s (8 cores, native HVF)
  [Check] argmax(embed @ embed[42]) = 42  (expected 42 -> EXACT!)
arm64-llm> /halt
  [OS] Powering off cleanly via PSCI SYSTEM_OFF. Bye!
```

---

## Quick Start (Apple Silicon Mac)

### 1. Prerequisites
- Apple Silicon Mac (M1 / M2 / M3 / M4) with Xcode Command Line Tools (`clang`)
- QEMU (`brew install qemu`)
- Python 3 + `numpy` (only for one-time weight export & optional math unit tests)

### 2. Download & Export `Qwen/Qwen3-0.6B` to `.asmbin` v2 (Q8_0, FP16 scales)

```bash
mkdir -p models/qwen3-0.6b-bf16
curl -fSL -C - "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json" -o models/qwen3-0.6b-bf16/config.json
curl -fSL -C - "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/tokenizer.json" -o models/qwen3-0.6b-bf16/tokenizer.json
curl -fSL -C - "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors" -o models/qwen3-0.6b-bf16/model.safetensors

python3 scripts/export_weights.py \
  --model-dir models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q8_0.asmbin \
  --scale-dtype fp16
```

### 3. Build the 12 KB Kernel & Boot!

```bash
make
make run SMP=8
```

*(You can adjust `SMP=4`, `SMP=8`, or `SMP=12` — the kernel auto-discovers and wakes all assigned cores via PSCI. To exit QEMU anytime, type `/halt` or press `Ctrl+A` then `X`.)*

### 4. Optional: Run Native Math & SDOT Verification Suite

Compiles `math.S` + `matmul.S` into a native macOS dylib and verifies every kernel against NumPy FP64/FP32 reference (including real Qwen3-0.6B weights):

```bash
make test
```

Expected results:
- `arm_expf_scalar`, `arm_rmsnorm`, `arm_softmax`, `arm_silu_mul`, `arm_rope_apply`: max error `< 5e-7`
- `arm_dequant_q8_0`: max error `0.00e+00` (exact)
- `arm_matmul_q8_0` (real Qwen3 weights): exact Q8 error `4.77e-7`, cosine vs FP32 **`0.9999855`**

---

## Architecture & Two-Zone Memory Layout

With `-m 2G` (`0x40000000 .. 0xBFFFFFFF`), physical RAM is identity-mapped with 1 GiB Write-Back Cacheable Inner-Shareable blocks and cleanly partitioned into two zones:

| Zone | Physical Range (typical) | Size | Purpose |
|---|---|---:|---|
| **Zone 1** | `0x48000000 .. 0x6E5A90C0` | **613 MiB** | Zero-copy read-only `Qwen3-0.6B` `.asmbin` v2 weights (located via FDT `/chosen/linux,initrd-start`) |
| **Zone 2** | `0x6E600000 .. 0x8E600000` | **512 MiB** | Compute scratchpad (~2 MiB) + head-major contiguous KV-cache (448 MiB for `ctx=2048`) |

### Repository Layout

```text
llm-arm64-os/
├── kernel.S                 # 1,122 lines: ARM64 boot header, MMU, DTB parser, PSCI SMP, UART shell
├── math.S                   #   601 lines: NEON/FP64 expf, sincos, RMSNorm, Softmax, SiLU, RoPE, argmax
├── matmul.S                 #   282 lines: 4-block unrolled ARM64 SDOT + FCVTL (FP16->FP32) Q8_0 matmul
├── tokenizer.S              #   263 lines: Fibonacci-hashed BPE encoder, Qwen3 chat template, UTF-8 UART
├── transformer.S            #   556 lines: 28-layer Qwen3-0.6B forward pass, GQA, multi-core dispatcher
├── verify_m2.py             # Native macOS ctypes accuracy suite against NumPy
├── scripts/
│   └── export_weights.py    # Offline HuggingFace Qwen3-0.6B -> .asmbin v2 converter
├── Makefile                 # Single-command build, boot, and test
└── LICENSE                  # MIT License
```

---

## Acknowledgments

Inspired by [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) (x86-64 NASM bare-metal LLM OS). Reuses its `.asmbin` v2 weight format and `scripts/export_weights.py` (MIT License).

## License

MIT License. See [LICENSE](LICENSE).
