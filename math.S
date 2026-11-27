// ============================================================================
// math.S — Pure ARM64 NEON / FP64 Math Primitives (ZERO libm, ZERO libc!)
//
// Works identically in:
//   1. Bare-metal ARM64 OS (included in kernel.S)
//   2. macOS ARM64 native test dylib (clang -shared -DMACOS_TEST)
//
// Functions (AAPCS64):
//   arm_expf_v4      : v0.4s -> v0.4s (4x f32 exp, ~2e-7 rel err)
//   arm_expf_scalar  : s0 -> s0 (scalar f32 exp)
//   arm_rmsnorm      : (float *out, const float *x, const float *w, u64 n, float eps)
//   arm_softmax      : (float *x, u64 n)
//   arm_silu_mul     : (float *gate_inout, const float *up, u64 n)
//   arm_vec_add      : (float *dst_inout, const float *src, u64 n)
//   arm_dot_f32      : (const float *a, const float *b, u64 n) -> s0
//   arm_saxpy_f32    : (float *dst, const float *src, u64 n, float alpha)
//   arm_argmax_f32   : (const float *x, u64 n) -> x0
//   arm_sincos_f64   : (double x) -> d0=sin(x), d1=cos(x) (~1e-13 err)
//   arm_rope_apply   : (float *vec, const float *cos_b, const float *sin_b,
//                       u64 n_heads, u64 head_dim)
// ============================================================================

#ifdef __APPLE__
#define SYM(name) _##name
.section __TEXT,__text,regular,pure_instructions
#else
#define SYM(name) name
.section .text
#endif

.global SYM(arm_expf_v4)
.global SYM(arm_expf_scalar)
.global SYM(arm_rmsnorm)
.global SYM(arm_softmax)
.global SYM(arm_silu_mul)
.global SYM(arm_vec_add)
.global SYM(arm_dot_f32)
.global SYM(arm_saxpy_f32)
.global SYM(arm_argmax_f32)
.global SYM(arm_sincos_f64)
.global SYM(arm_rope_apply)

// ============================================================================
// v0.4s = arm_expf_v4(v0.4s)
// Preserves v8..v15 and all x-registers except x9. Clobbers v0..v7.
// ============================================================================
SYM(arm_expf_v4):
.Larm_expf_v4:
    adr     x9, .Lexp_consts
    ldp     q4, q5, [x9, #0]        // q4 = {lo, hi, log2e, ln2_hi}, q5 = {ln2_lo, c6, c5, c4}
    ldp     q6, q7, [x9, #32]       // q6 = {c3, c2, 1.0, 0},        q7 = {127, 127, 127, 127}

    dup     v1.4s, v4.s[0]          // exp_lo
    fcmge   v3.4s, v0.4s, v1.4s     // mask = (x >= exp_lo)
    fmax    v0.4s, v0.4s, v1.4s
    dup     v1.4s, v4.s[1]          // exp_hi
    fmin    v0.4s, v0.4s, v1.4s

    dup     v1.4s, v4.s[2]          // log2e
    fmul    v1.4s, v0.4s, v1.4s
    frintn  v1.4s, v1.4s            // k_f = round_even(x * log2e)
    fcvtzs  v2.4s, v1.4s            // k_i = (int32)k_f

    // Cody-Waite: r = (x - k_f*ln2_hi) - k_f*ln2_lo
    fmls    v0.4s, v1.4s, v4.s[3]
    fmls    v0.4s, v1.4s, v5.s[0]

    // Horner degree-6: 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*(c5 + r*c6)))))
    dup     v1.4s, v5.s[2]          // c5
    dup     v4.4s, v5.s[1]          // c6
    fmla    v1.4s, v4.4s, v0.4s     // c5 + r*c6
    dup     v4.4s, v5.s[3]          // c4
    fmla    v4.4s, v1.4s, v0.4s
    dup     v1.4s, v6.s[0]          // c3
    fmla    v1.4s, v4.4s, v0.4s
    dup     v4.4s, v6.s[1]          // c2
    fmla    v4.4s, v1.4s, v0.4s
    dup     v1.4s, v6.s[2]          // 1.0
    fmla    v1.4s, v4.4s, v0.4s
    dup     v4.4s, v6.s[2]          // 1.0
    fmla    v4.4s, v1.4s, v0.4s     // poly(r)

    // 2^k = (k_i + 127) << 23
    add     v2.4s, v2.4s, v7.4s
    shl     v2.4s, v2.4s, #23
    fmul    v0.4s, v4.4s, v2.4s
    and     v0.16b, v0.16b, v3.16b  // flush underflow to 0.0
    ret

// ============================================================================
// s0 = arm_expf_scalar(s0)
// ============================================================================
SYM(arm_expf_scalar):
.Larm_expf_scalar:
    stp     x29, x30, [sp, #-16]!
    dup     v0.4s, v0.s[0]
    bl      .Larm_expf_v4
    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// void arm_rmsnorm(float *out, const float *x, const float *w, u64 n, float eps)
// x0 = out, x1 = x, x2 = w, x3 = n, s0 = eps
// ============================================================================
SYM(arm_rmsnorm):
.Larm_rmsnorm:
    mov     x4, x1                  // ptr = x
    mov     x5, x3                  // rem = n
    movi    v1.4s, #0               // sum_sq0
    movi    v2.4s, #0               // sum_sq1

.Lrms_sum8:
    cmp     x5, #8
    b.lt    .Lrms_sum4
    ldp     q3, q4, [x4], #32
    fmla    v1.4s, v3.4s, v3.4s
    fmla    v2.4s, v4.4s, v4.4s
    sub     x5, x5, #8
    b       .Lrms_sum8

.Lrms_sum4:
    fadd    v1.4s, v1.4s, v2.4s
    cmp     x5, #4
    b.lt    .Lrms_sum_tail
    ldr     q3, [x4], #16
    fmla    v1.4s, v3.4s, v3.4s
    sub     x5, x5, #4

.Lrms_sum_tail:
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s               // s1 = sum of squares
.Lrms_sum1:
    cbz     x5, .Lrms_scale
    ldr     s3, [x4], #4
    fmadd   s1, s3, s3, s1
    sub     x5, x5, #1
    b       .Lrms_sum1

.Lrms_scale:
    ucvtf   s2, x3                  // (float)n
    fdiv    s1, s1, s2              // mean(x^2)
    fadd    s1, s1, s0              // mean(x^2) + eps
    fsqrt   s1, s1
    fmov    s2, #1.0
    fdiv    s1, s2, s1              // inv_rms = 1.0 / sqrt(mean + eps)
    dup     v1.4s, v1.s[0]

    mov     x4, x1                  // x ptr
    mov     x5, x2                  // w ptr
    mov     x6, x0                  // out ptr
    mov     x7, x3                  // rem

.Lrms_out8:
    cmp     x7, #8
    b.lt    .Lrms_out4
    ldp     q2, q3, [x4], #32
    ldp     q4, q5, [x5], #32
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v3.4s, v3.4s, v1.4s
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v5.4s
    stp     q2, q3, [x6], #32
    sub     x7, x7, #8
    b       .Lrms_out8

.Lrms_out4:
    cmp     x7, #4
    b.lt    .Lrms_out1
    ldr     q2, [x4], #16
    ldr     q4, [x5], #16
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v2.4s, v2.4s, v4.4s
    str     q2, [x6], #16
    sub     x7, x7, #4

.Lrms_out1:
    cbz     x7, .Lrms_done
    ldr     s2, [x4], #4
    ldr     s4, [x5], #4
    fmul    s2, s2, s1
    fmul    s2, s2, s4
    str     s2, [x6], #4
    sub     x7, x7, #1
    b       .Lrms_out1

.Lrms_done:
    ret

// ============================================================================
// void arm_softmax(float *x, u64 n)
// x0 = x, x1 = n
// ============================================================================
SYM(arm_softmax):
.Larm_softmax:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     d8, d9, [sp, #-16]!

    mov     x19, x0                 // x base
    mov     x20, x1                 // n
    cbz     x20, .Lsm_done

    // Pass 1: find max
    ldr     s8, [x19]
    dup     v8.4s, v8.s[0]
    mov     x2, x19
    mov     x3, x20
.Lsm_max4:
    cmp     x3, #4
    b.lt    .Lsm_max_reduce
    ldr     q0, [x2], #16
    fmax    v8.4s, v8.4s, v0.4s
    sub     x3, x3, #4
    b       .Lsm_max4
.Lsm_max_reduce:
    fmaxv   s8, v8.4s
.Lsm_max1:
    cbz     x3, .Lsm_exp
    ldr     s0, [x2], #4
    fmax    s8, s8, s0
    sub     x3, x3, #1
    b       .Lsm_max1

.Lsm_exp:
    // Pass 2: x[i] = exp(x[i] - max), accumulate sum in s9
    dup     v8.4s, v8.s[0]          // broadcast max (preserved across arm_expf_v4!)
    movi    v9.4s, #0               // sum_v (preserved across arm_expf_v4!)
    mov     x2, x19
    mov     x3, x20
.Lsm_exp4:
    cmp     x3, #4
    b.lt    .Lsm_exp_reduce
    ldr     q0, [x2]
    fsub    v0.4s, v0.4s, v8.4s
    bl      .Larm_expf_v4
    str     q0, [x2], #16
    fadd    v9.4s, v9.4s, v0.4s
    sub     x3, x3, #4
    b       .Lsm_exp4
.Lsm_exp_reduce:
    faddp   v9.4s, v9.4s, v9.4s
    faddp   s9, v9.2s               // s9 = sum
.Lsm_exp1:
    cbz     x3, .Lsm_norm
    ldr     s0, [x2]
    fsub    s0, s0, s8
    bl      .Larm_expf_scalar
    str     s0, [x2], #4
    fadd    s9, s9, s0
    sub     x3, x3, #1
    b       .Lsm_exp1

.Lsm_norm:
    // Pass 3: x[i] *= (1.0 / sum)
    fmov    s0, #1.0
    fdiv    s9, s0, s9
    dup     v9.4s, v9.s[0]
    mov     x2, x19
    mov     x3, x20
.Lsm_norm4:
    cmp     x3, #4
    b.lt    .Lsm_norm1
    ldr     q0, [x2]
    fmul    v0.4s, v0.4s, v9.4s
    str     q0, [x2], #16
    sub     x3, x3, #4
    b       .Lsm_norm4
.Lsm_norm1:
    cbz     x3, .Lsm_done
    ldr     s0, [x2]
    fmul    s0, s0, s9
    str     s0, [x2], #4
    sub     x3, x3, #1
    b       .Lsm_norm1

.Lsm_done:
    ldp     d8, d9, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// void arm_silu_mul(float *gate_inout, const float *up, u64 n)
// gate[i] = (gate[i] / (1.0 + exp(-gate[i]))) * up[i]
// x0 = gate, x1 = up, x2 = n
// ============================================================================
SYM(arm_silu_mul):
.Larm_silu_mul:
    stp     x29, x30, [sp, #-16]!
    stp     d8, d9, [sp, #-16]!
    stp     d10, d11, [sp, #-16]!

    fmov    v10.4s, #1.0

.Lsilu_4:
    cmp     x2, #4
    b.lt    .Lsilu_1
    ldr     q8, [x0]                // g
    ldr     q9, [x1], #16           // u
    fneg    v0.4s, v8.4s            // -g
    bl      .Larm_expf_v4           // exp(-g)
    fadd    v0.4s, v0.4s, v10.4s    // 1 + exp(-g)
    fdiv    v0.4s, v8.4s, v0.4s     // g / (1 + exp(-g))
    fmul    v0.4s, v0.4s, v9.4s     // * up
    str     q0, [x0], #16
    sub     x2, x2, #4
    b       .Lsilu_4

.Lsilu_1:
    cbz     x2, .Lsilu_done
    ldr     s8, [x0]
    ldr     s9, [x1], #4
    fneg    s0, s8
    bl      .Larm_expf_scalar
    fadd    s0, s0, s10
    fdiv    s0, s8, s0
    fmul    s0, s0, s9
    str     s0, [x0], #4
    sub     x2, x2, #1
    b       .Lsilu_1

.Lsilu_done:
    ldp     d10, d11, [sp], #16
    ldp     d8, d9, [sp], #16
    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// void arm_vec_add(float *dst_inout, const float *src, u64 n)
// ============================================================================
SYM(arm_vec_add):
.Larm_vec_add:
.Lvadd_8:
    cmp     x2, #8
    b.lt    .Lvadd_4
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x1], #32
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v1.4s, v1.4s, v3.4s
    stp     q0, q1, [x0], #32
    sub     x2, x2, #8
    b       .Lvadd_8
.Lvadd_4:
    cmp     x2, #4
    b.lt    .Lvadd_1
    ldr     q0, [x0]
    ldr     q2, [x1], #16
    fadd    v0.4s, v0.4s, v2.4s
    str     q0, [x0], #16
    sub     x2, x2, #4
.Lvadd_1:
    cbz     x2, .Lvadd_done
    ldr     s0, [x0]
    ldr     s2, [x1], #4
    fadd    s0, s0, s2
    str     s0, [x0], #4
    sub     x2, x2, #1
    b       .Lvadd_1
.Lvadd_done:
    ret

// ============================================================================
// float arm_dot_f32(const float *a, const float *b, u64 n) -> s0
// ============================================================================
SYM(arm_dot_f32):
.Larm_dot_f32:
    movi    v0.4s, #0
    movi    v1.4s, #0
.Ldot_8:
    cmp     x2, #8
    b.lt    .Ldot_4
    ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x1], #32
    fmla    v0.4s, v2.4s, v4.4s
    fmla    v1.4s, v3.4s, v5.4s
    sub     x2, x2, #8
    b       .Ldot_8
.Ldot_4:
    fadd    v0.4s, v0.4s, v1.4s
    cmp     x2, #4
    b.lt    .Ldot_reduce
    ldr     q2, [x0], #16
    ldr     q4, [x1], #16
    fmla    v0.4s, v2.4s, v4.4s
    sub     x2, x2, #4
.Ldot_reduce:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
.Ldot_1:
    cbz     x2, .Ldot_done
    ldr     s2, [x0], #4
    ldr     s4, [x1], #4
    fmadd   s0, s2, s4, s0
    sub     x2, x2, #1
    b       .Ldot_1
.Ldot_done:
    ret

// ============================================================================
// void arm_saxpy_f32(float *dst, const float *src, u64 n, float alpha)
// x0 = dst, x1 = src, x2 = n, s0 = alpha
// ============================================================================
SYM(arm_saxpy_f32):
.Larm_saxpy_f32:
    dup     v0.4s, v0.s[0]
.Lsax_8:
    cmp     x2, #8
    b.lt    .Lsax_4
    ldp     q1, q2, [x0]
    ldp     q3, q4, [x1], #32
    fmla    v1.4s, v3.4s, v0.4s
    fmla    v2.4s, v4.4s, v0.4s
    stp     q1, q2, [x0], #32
    sub     x2, x2, #8
    b       .Lsax_8
.Lsax_4:
    cmp     x2, #4
    b.lt    .Lsax_1
    ldr     q1, [x0]
    ldr     q3, [x1], #16
    fmla    v1.4s, v3.4s, v0.4s
    str     q1, [x0], #16
    sub     x2, x2, #4
.Lsax_1:
    cbz     x2, .Lsax_done
    ldr     s1, [x0]
    ldr     s3, [x1], #4
    fmadd   s1, s3, s0, s1
    str     s1, [x0], #4
    sub     x2, x2, #1
    b       .Lsax_1
.Lsax_done:
    ret

// ============================================================================
// u64 arm_argmax_f32(const float *x, u64 n) -> x0
// ============================================================================
SYM(arm_argmax_f32):
.Larm_argmax_f32:
    mov     x2, #0                  // best_idx = 0
    cbz     x1, .Larg_done
    ldr     s0, [x0]                // best_val = x[0]
    mov     x3, #1                  // i = 1
.Larg_loop:
    cmp     x3, x1
    b.ge    .Larg_done
    ldr     s1, [x0, x3, lsl #2]
    fcmp    s1, s0
    b.le    .Larg_next
    fmov    s0, s1
    mov     x2, x3
.Larg_next:
    add     x3, x3, #1
    b       .Larg_loop
.Larg_done:
    mov     x0, x2
    ret

// ============================================================================
// (d0=sin(x), d1=cos(x)) = arm_sincos_f64(double x)
// Cody-Waite range reduction + degree-11/10 Taylor (~1e-13 accuracy)
// ============================================================================
SYM(arm_sincos_f64):
.Larm_sincos_f64:
    adr     x9, .Lsc_consts
    ldr     d2, [x9, #0]            // 2/pi
    fmul    d1, d0, d2
    frintn  d1, d1                  // k_f = round_even(x * 2/pi)
    fcvtzs  x10, d1                 // k_i

    // r = (x - k*pi2_hi) - k*pi2_lo
    ldr     d2, [x9, #8]            // pi/2 hi
    fmsub   d0, d1, d2, d0          // d0 = d0 - d1*d2
    ldr     d2, [x9, #16]           // pi/2 lo
    fmsub   d0, d1, d2, d0

    fmul    d2, d0, d0              // r2 = r*r

    // sin(r) = r * (1 + r2*(s1 + r2*(s2 + r2*(s3 + r2*(s4 + r2*s5)))))
    ldr     d3, [x9, #56]           // s5
    ldr     d4, [x9, #48]           // s4
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #40]           // s3
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #32]           // s2
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #24]           // s1
    fmadd   d3, d3, d2, d4
    fmov    d4, #1.0
    fmadd   d3, d3, d2, d4
    fmul    d3, d3, d0              // d3 = sin(r)

    // cos(r) = 1 + r2*(c1 + r2*(c2 + r2*(c3 + r2*(c4 + r2*c5))))
    ldr     d4, [x9, #96]           // c5
    ldr     d5, [x9, #88]           // c4
    fmadd   d4, d4, d2, d5
    ldr     d5, [x9, #80]           // c3
    fmadd   d4, d4, d2, d5
    ldr     d5, [x9, #72]           // c2
    fmadd   d4, d4, d2, d5
    ldr     d5, [x9, #64]           // c1
    fmadd   d4, d4, d2, d5
    fmov    d5, #1.0
    fmadd   d4, d4, d2, d5          // d4 = cos(r)

    // Quadrant select: q = k_i & 3
    and     x10, x10, #3
    cmp     x10, #0
    b.eq    .Lsc_q0
    cmp     x10, #1
    b.eq    .Lsc_q1
    cmp     x10, #2
    b.eq    .Lsc_q2
    // q == 3: (-cos_r, sin_r)
    fneg    d0, d4
    fmov    d1, d3
    ret
.Lsc_q0:
    fmov    d0, d3
    fmov    d1, d4
    ret
.Lsc_q1:
    fmov    d0, d4
    fneg    d1, d3
    ret
.Lsc_q2:
    fneg    d0, d3
    fneg    d1, d4
    ret

// ============================================================================
// void arm_rope_apply(float *vec, const float *cos_b, const float *sin_b,
//                     u64 n_heads, u64 head_dim)
// Split-half NeoX RoPE (Qwen3):
//   x0 = vec[h*D + i], x1 = vec[h*D + half + i]
//   out0 = x0*cos - x1*sin, out1 = x0*sin + x1*cos
// ============================================================================
SYM(arm_rope_apply):
.Larm_rope_apply:
    lsr     x5, x4, #1              // half = head_dim / 2
    lsl     x10, x5, #2             // half_bytes = half * 4
    mov     x6, #0                  // h = 0
.Lrope_head:
    cmp     x6, x3
    b.ge    .Lrope_done
    mul     x7, x6, x4
    add     x7, x0, x7, lsl #2      // p0 = vec + h*head_dim
    add     x8, x7, x10             // p1 = p0 + half_bytes
    mov     x9, #0                  // byte_off = 0
.Lrope_i4:
    cmp     x9, x10
    b.ge    .Lrope_next_head
    ldr     q0, [x7, x9]            // v_x0
    ldr     q1, [x8, x9]            // v_x1
    ldr     q2, [x1, x9]            // v_cos
    ldr     q3, [x2, x9]            // v_sin

    fmul    v4.4s, v0.4s, v2.4s     // x0*cos
    fmls    v4.4s, v1.4s, v3.4s     // x0*cos - x1*sin
    fmul    v5.4s, v0.4s, v3.4s     // x0*sin
    fmla    v5.4s, v1.4s, v2.4s     // x0*sin + x1*cos

    str     q4, [x7, x9]
    str     q5, [x8, x9]
    add     x9, x9, #16
    b       .Lrope_i4
.Lrope_next_head:
    add     x6, x6, #1
    b       .Lrope_head
.Lrope_done:
    ret

// ============================================================================
// Constants (in .text for PC-relative adr)
// ============================================================================
.align 4
.Lexp_consts:
    // q4: exp_lo, exp_hi, log2e, ln2_hi
    .word   0xC2AEAC50, 0x42B0C0A5, 0x3FB8AA3B, 0x3F317200
    // q5: ln2_lo, c6, c5, c4
    .word   0x35BFBE8E, 0x3AB60B61, 0x3C088889, 0x3D2AAAAB
    // q6: c3, c2, 1.0, 0
    .word   0x3E2AAAAB, 0x3F000000, 0x3F800000, 0x00000000
    // q7: 127 x 4
    .word   127, 127, 127, 127

.align 3
.Lsc_consts:
    .double 0.63661977236758134308          // [0]  2 / pi
    .double 1.57079632673412561417          // [8]  pi/2 hi
    .double 6.07710050650619224932e-11      // [16] pi/2 lo
    .double -0.16666666666666666667         // [24] s1 = -1/3!
    .double  0.00833333333333333333         // [32] s2 = +1/5!
    .double -1.9841269841269841270e-4       // [40] s3 = -1/7!
    .double  2.7557319223985890653e-6       // [48] s4 = +1/9!
    .double -2.5052108385441718775e-8       // [56] s5 = -1/11!
    .double -0.5                            // [64] c1 = -1/2!
    .double  0.04166666666666666667         // [72] c2 = +1/4!
    .double -0.00138888888888888889         // [80] c3 = -1/6!
    .double  2.4801587301587301587e-5       // [88] c4 = +1/8!
    .double -2.7557319223985890653e-7       // [96] c5 = -1/10!
