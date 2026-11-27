# Mac-arm64-llm-os

[中文介绍](#中文介绍) | [English](#english)

---

## 中文介绍

**一个仅 12 KB、用 100% 纯 ARM64 汇编手写的裸机大模型操作系统，在 Apple Silicon（M1/M2/M3/M4）上通过原生硬件虚拟化（HVF）直接开机运行 `Qwen/Qwen3-0.6B`。**

零 C、零 C++、零 Rust、零 `libc`、零 `libm`，虚拟机内**没有 Linux，也没有 macOS**。

直接用 macOS 自带的 `clang --target=aarch64-none-elf` 汇编构建（5 个文件共 `2,824` 行纯 ARM64 汇编 → 编译出 **12,288 字节 / 12.00 KiB** 的可启动裸机内核）。

### 核心亮点

- **12.00 KiB（`12,288 B`）极简裸机内核**：完整包含 ARM64 开机引导头、一级 1 GiB 恒等映射 MMU 与 L1/L2 缓存、设备树（FDT）解析、PSCI 多核自动探测与唤醒、PL011 串口控制台、全套数学算子库（`expf`、`sincos_f64`、`RMSNorm`、`Softmax`、`SiLU`、`RoPE`、`argmax`）、原生 `SDOT` + `FP16` Q8_0 矩阵乘法引擎、BPE 分词器，以及完整的 28 层 Qwen3-0.6B Transformer 多轮 KV-Cache 推理。
- **0.76 毫秒极速冷启动**：在 Apple M3 Max（8 核 HVF）上，不到 1 毫秒即进入 `arm64-llm>` 交互式聊天界面。
- **102.8 token/秒原生解码速度**：在 Apple M3 Max（8 核 HVF）上实测真实 `SDOT` LM-Head（`151,936 × 1,024`）仅需 **1.9 ms**（有效带宽 **84.8 GB/s**）。
- **低功耗静音设计**：辅助核心在空闲时通过 `WFE` 指令休眠，仅在矩阵计算时由 `SEV` 瞬间唤醒，避免无意义空转导致风扇狂转。
- **完整 UTF-8 中英文多轮对话**：支持 `/think`（开启深度思考）、`/nothink`、`/clear`（清空记忆）、`/info`、`/bench`（真实算力测速）、`/help`、`/halt`（优雅关机）。

### 两区内存架构（2 GiB 物理内存）

| 分区 | 典型物理地址范围 | 大小 | 用途 |
|---|---|---:|---|
| **Zone 1** | `0x48000000 .. 0x6E5A90C0` | **613 MiB** | 零拷贝只读 `Qwen3-0.6B` `.asmbin` v2 权重区（通过 FDT `/chosen/linux,initrd-start` 自动定位） |
| **Zone 2** | `0x6E600000 .. 0x8E600000` | **512 MiB** | 计算临时草稿区（~2 MiB）+ 连续 Head-Major 对话记忆区（KV-Cache，448 MiB，支持 `ctx=2048`） |

### 快速开始（Apple Silicon Mac）

1. **安装依赖**：只需 macOS 自带 `clang`、Homebrew 安装 `qemu`（`brew install qemu`），以及 Python 3 + `numpy`（仅用于一次性导出权重和可选单元测试）。
2. **下载并导出 `Qwen/Qwen3-0.6B` 权重为 `.asmbin` v2（Q8_0, FP16 scales）**：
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
3. **一键编译并开机聊天**：
   ```bash
   make
   make run SMP=8
   ```
   *(可自由调整 `SMP=4` / `SMP=8` / `SMP=12`，内核会自动探测并唤醒所有核心；输入 `/halt` 或按 `Ctrl+A` 再按 `X` 退出 QEMU。)*

---

## English

**A 12 KB bare-metal operating system written in 100% pure ARM64 assembly that boots and runs `Qwen/Qwen3-0.6B` natively on Apple Silicon (M1/M2/M3/M4) via Hypervisor.framework (HVF).**

Zero C, zero C++, zero Rust, zero libc, zero libm, zero Linux, zero macOS inside the VM.

Assembled directly with macOS built-in `clang --target=aarch64-none-elf` (`2,824` lines of ARM64 assembly across 5 files → **12,288 bytes / 12.00 KiB** raw bootable kernel image).

### Highlights

- **12.00 KiB (`12,288 B`) bare-metal kernel** — includes ARM64 boot header, 1-level 1 GiB MMU + L1/L2 cache setup, Device Tree (FDT) parser, PSCI multi-core SMP wakeup, PL011 UART console, full math library (`expf`, `sincos_f64`, `RMSNorm`, `Softmax`, `SiLU`, `RoPE`, `argmax`), native `SDOT` + `FP16` Q8_0 matmul engine, BPE tokenizer, and full 28-layer Qwen3-0.6B Transformer with persistent multi-turn KV-cache.
- **0.76 ms cold boot** to interactive `arm64-llm>` chat on Apple M3 Max (8 cores, native HVF).
- **102.8 tok/s decode** on Apple M3 Max (8 cores, native HVF) — **84.8 GB/s** measured real `SDOT` LM-Head bandwidth (`151,936 × 1,024` in `1.9 ms`).
- **Silent & power-friendly**: secondary cores sleep in `WFE` and wake via `SEV` only during matmul — zero busy-wait fan spin when idle.
- **Full UTF-8 English & Chinese multi-turn chat** over PL011 UART, supporting `/think`, `/nothink`, `/clear`, `/info`, `/bench`, `/help`, `/halt`.

### Live Demo (Apple M3 Max, 8 HVF Cores)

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

### Quick Start

```bash
# 1. Install QEMU on Apple Silicon Mac
brew install qemu

# 2. Download & export Qwen/Qwen3-0.6B -> models/qwen3-0.6b-q8_0.asmbin
#    (see Chinese Quick Start above for the exact curl + export_weights.py commands)

# 3. Build & boot!
make
make run SMP=8

# 4. Optional: run native macOS ARM64 math & SDOT accuracy verification vs NumPy
make test
```

### Repository Layout

```text
Mac-arm64-llm-os/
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

## Contributors / 贡献者

- **Jimmy ([@jimmy8952](https://github.com/jimmy8952))**
- **Gemini**

## Acknowledgments / 致谢

Inspired by [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) (x86-64 NASM bare-metal LLM OS). Reuses its `.asmbin` v2 weight format and `scripts/export_weights.py` (MIT License).

## License

MIT License. See [LICENSE](LICENSE).
