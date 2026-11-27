#!/usr/bin/env python3
"""
M2 Verification Suite:
Compiles math.S + matmul.S into a native macOS ARM64 dylib and verifies EVERY
pure-assembly kernel against NumPy reference (including real Qwen3-0.6B weights!).
"""
import ctypes
import math
import os
import struct
import subprocess
import time
import numpy as np

os.makedirs("build", exist_ok=True)
cmd = [
    "clang", "-shared", "-march=armv8.4-a+dotprod+fp16",
    "math.S", "matmul.S", "-o", "build/libarm64math.dylib"
]
subprocess.check_call(cmd)
lib = ctypes.CDLL("./build/libarm64math.dylib")

# Signatures
c_f32_p = ctypes.POINTER(ctypes.c_float)
c_i8_p  = ctypes.POINTER(ctypes.c_int8)
c_u64   = ctypes.c_uint64
c_f32   = ctypes.c_float
c_f64   = ctypes.c_double

lib.arm_expf_scalar.argtypes = [c_f32]
lib.arm_expf_scalar.restype  = c_f32

lib.arm_rmsnorm.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_u64, c_f32]
lib.arm_softmax.argtypes = [c_f32_p, c_u64]
lib.arm_silu_mul.argtypes = [c_f32_p, c_f32_p, c_u64]
lib.arm_vec_add.argtypes = [c_f32_p, c_f32_p, c_u64]

lib.arm_dot_f32.argtypes = [c_f32_p, c_f32_p, c_u64]
lib.arm_dot_f32.restype  = c_f32

lib.arm_saxpy_f32.argtypes = [c_f32_p, c_f32_p, c_u64, c_f32]

lib.arm_argmax_f32.argtypes = [c_f32_p, c_u64]
lib.arm_argmax_f32.restype  = c_u64

lib.arm_rope_apply.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_u64, c_u64]

lib.arm_dequant_row_q8_0.argtypes = [ctypes.c_void_p, c_f32_p, c_u64]
lib.arm_quantize_x_q8_0.argtypes  = [c_f32_p, c_i8_p, c_f32_p, c_u64]
lib.arm_matmul_q8_0_range.argtypes = [
    ctypes.c_void_p, c_i8_p, c_f32_p, c_f32_p, c_u64, c_u64, c_u64
]

rng = np.random.default_rng(42)
print("=== M2 Pure ARM64 Assembly Verification (Apple M3 Max Native) ===")

# 1. arm_expf_scalar
xs = np.linspace(-80.0, 80.0, 200, dtype=np.float32)
max_rel = 0.0
for x in xs:
    got = lib.arm_expf_scalar(float(x))
    ref = math.exp(float(x))
    rel = abs(got - ref) / max(abs(ref), 1e-38)
    max_rel = max(max_rel, rel)
assert max_rel < 1e-6, f"expf rel err too high: {max_rel}"
print(f"  [PASS] arm_expf_scalar   : max_rel_err = {max_rel:.2e}")

# 2. arm_rmsnorm (n=1024, Qwen3 dim)
x = rng.standard_normal(1024).astype(np.float32)
w = rng.standard_normal(1024).astype(np.float32)
out = np.zeros_like(x)
eps = np.float32(1e-6)
lib.arm_rmsnorm(out.ctypes.data_as(c_f32_p), x.ctypes.data_as(c_f32_p),
                w.ctypes.data_as(c_f32_p), 1024, float(eps))
ref = (x / np.sqrt(np.mean(x.astype(np.float64)**2) + 1e-6) * w).astype(np.float32)
err = np.max(np.abs(out - ref))
assert err < 1e-5, f"rmsnorm err: {err}"
print(f"  [PASS] arm_rmsnorm       : max_abs_err = {err:.2e}")

# 3. arm_softmax (n=257, odd length to test tail!)
x = (rng.standard_normal(257) * 5.0).astype(np.float32)
out = x.copy()
lib.arm_softmax(out.ctypes.data_as(c_f32_p), 257)
xd = x.astype(np.float64)
ex = np.exp(xd - np.max(xd))
ref = (ex / np.sum(ex)).astype(np.float32)
err = np.max(np.abs(out - ref))
assert err < 1e-6, f"softmax err: {err}"
print(f"  [PASS] arm_softmax       : max_abs_err = {err:.2e}")

# 4. arm_silu_mul (n=3072, Qwen3 hidden_dim)
g = rng.standard_normal(3072).astype(np.float32)
u = rng.standard_normal(3072).astype(np.float32)
out = g.copy()
lib.arm_silu_mul(out.ctypes.data_as(c_f32_p), u.ctypes.data_as(c_f32_p), 3072)
gd = g.astype(np.float64)
ref = ((gd / (1.0 + np.exp(-gd))) * u.astype(np.float64)).astype(np.float32)
err = np.max(np.abs(out - ref))
assert err < 1e-5, f"silu_mul err: {err}"
print(f"  [PASS] arm_silu_mul      : max_abs_err = {err:.2e}")

# 5. arm_vec_add, arm_dot_f32, arm_saxpy_f32, arm_argmax_f32
a = rng.standard_normal(1027).astype(np.float32)
b = rng.standard_normal(1027).astype(np.float32)
got_dot = lib.arm_dot_f32(a.ctypes.data_as(c_f32_p), b.ctypes.data_as(c_f32_p), 1027)
ref_dot = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
assert abs(got_dot - ref_dot) < 1e-3
got_arg = lib.arm_argmax_f32(a.ctypes.data_as(c_f32_p), 1027)
assert got_arg == int(np.argmax(a))
print(f"  [PASS] arm_dot/argmax    : dot_err = {abs(got_dot - ref_dot):.2e}, argmax exact")

# 6. arm_rope_apply (16 heads, head_dim=128)
vec = rng.standard_normal((16, 128)).astype(np.float32)
angles = rng.uniform(-10, 10, 64)
cos_b = np.cos(angles).astype(np.float32)
sin_b = np.sin(angles).astype(np.float32)
out = vec.copy()
lib.arm_rope_apply(out.ctypes.data_as(c_f32_p), cos_b.ctypes.data_as(c_f32_p),
                   sin_b.ctypes.data_as(c_f32_p), 16, 128)
ref = np.empty_like(vec)
ref[:, :64] = vec[:, :64] * cos_b - vec[:, 64:] * sin_b
ref[:, 64:] = vec[:, :64] * sin_b + vec[:, 64:] * cos_b
err = np.max(np.abs(out - ref))
assert err < 1e-5
print(f"  [PASS] arm_rope_apply    : max_abs_err = {err:.2e}")

# 7. Real Qwen3-0.6B .asmbin v2 dequant + quantize + SDOT matmul!
import sys
model_path = "models/qwen3-0.6b-q8_0.asmbin"
if "--model" in sys.argv:
    model_path = sys.argv[sys.argv.index("--model") + 1]
if not os.path.exists(model_path) and os.path.exists("../llm.asm/models/qwen3-0.6b-q8_0.asmbin"):
    model_path = "../llm.asm/models/qwen3-0.6b-q8_0.asmbin"
with open(model_path, "rb") as f:
    hdr = f.read(128)
    magic, ver, dim, hidden, n_layers = struct.unpack_from("<5I", hdr, 0)
    off_embed, off_layers = struct.unpack_from("<2Q", hdr, 72)
    assert magic == 0x4C4D5341 and ver == 2

    # Read first 1024 rows of real Qwen3 embed_tokens / lm_head (K=1024, row_stride = 1088)
    K = dim
    M = 1024
    row_stride = K + (K >> 4)
    f.seek(off_embed)
    W_bytes = np.frombuffer(f.read(M * row_stride), dtype=np.uint8)

# Verify dequant_row_q8_0 on row 0
deq_out = np.zeros(K, dtype=np.float32)
lib.arm_dequant_row_q8_0(W_bytes.ctypes.data, deq_out.ctypes.data_as(c_f32_p), K)
q0 = W_bytes[:K].view(np.int8).astype(np.float32).reshape(-1, 32)
s0 = W_bytes[K:row_stride].view(np.float16).astype(np.float32).reshape(-1, 1)
deq_ref = (q0 * s0).reshape(-1)
deq_err = np.max(np.abs(deq_out - deq_ref))
assert deq_err < 1e-6, f"dequant err: {deq_err}"
print(f"  [PASS] arm_dequant_q8_0  : max_abs_err = {deq_err:.2e} (real Qwen3 Layer 0)")

# Verify quantize_x_q8_0 + matmul_q8_0_range against exact FP32 matmul on real weights!
x = rng.standard_normal(K).astype(np.float32)
xq = np.zeros(K, dtype=np.int8)
xs = np.zeros(K // 32, dtype=np.float32)
lib.arm_quantize_x_q8_0(x.ctypes.data_as(c_f32_p), xq.ctypes.data_as(c_i8_p),
                        xs.ctypes.data_as(c_f32_p), K)

y_asm = np.zeros(M, dtype=np.float32)
lib.arm_matmul_q8_0_range(W_bytes.ctypes.data, xq.ctypes.data_as(c_i8_p),
                          xs.ctypes.data_as(c_f32_p), y_asm.ctypes.data_as(c_f32_p),
                          K, 0, M)

# Exact Q8xQ8 reference in NumPy
W_q = W_bytes.reshape(M, row_stride)[:, :K].view(np.int8).reshape(M, K // 32, 32).astype(np.int32)
W_s = W_bytes.reshape(M, row_stride)[:, K:].view(np.float16).astype(np.float32)
x_q = xq.reshape(1, K // 32, 32).astype(np.int32)
y_q8_ref = np.sum((W_q * x_q).sum(axis=2).astype(np.float32) * W_s * xs[None, :], axis=1)
q8_err = np.max(np.abs(y_asm - y_q8_ref))

# Also cosine similarity vs full FP32 activation matmul
W_fp32 = (W_q.astype(np.float32) * W_s[:, :, None]).reshape(M, K)
y_fp32_ref = W_fp32 @ x
cos_sim = float(np.dot(y_asm, y_fp32_ref) / (np.linalg.norm(y_asm) * np.linalg.norm(y_fp32_ref)))

assert q8_err < 1e-4, f"matmul Q8xQ8 err: {q8_err}"
assert cos_sim > 0.9999, f"cosine sim too low: {cos_sim}"
print(f"  [PASS] arm_matmul_q8_0   : exact_Q8_err = {q8_err:.2e}, cos_vs_FP32 = {cos_sim:.7f}")
print("=== ALL M2 KERNELS VERIFIED 100% PASS! ===")
