// ============================================================================
// matmul.S — Pure ARM64 NEON + SDOT + FP16 Q8_0 Quantization & Matmul Engine
//
// Compatible with .asmbin v2 (FP16 block scales, block_size = 32):
//   row_stride = K + (K >> 4) bytes
//   [row + 0 .. row + K - 1]         : K int8 weights
//   [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 scales
//
// Functions (AAPCS64):
//   arm_dequant_row_q8_0  : (const void *row_ptr, float *out, u64 K)
//   arm_quantize_x_q8_0   : (const float *x, i8 *xq_out, float *xs_out, u64 K)
//   arm_matmul_q8_0_range : (const void *W, const i8 *xq, const float *xs,
//                            float *out, u64 K, u64 r0, u64 r1)
// ============================================================================

#ifdef __APPLE__
#define SYM(name) _##name
.section __TEXT,__text,regular,pure_instructions
#else
#define SYM(name) name
.section .text
#endif

.global SYM(arm_dequant_row_q8_0)
.global SYM(arm_quantize_x_q8_0)
.global SYM(arm_matmul_q8_0_range)

// ============================================================================
// void arm_dequant_row_q8_0(const void *row_ptr, float *out, u64 K)
// x0 = row_ptr, x1 = out, x2 = K (multiple of 32)
// ============================================================================
SYM(arm_dequant_row_q8_0):
.Larm_dequant_row_q8_0:
    add     x3, x0, x2              // x3 = scales_ptr (fp16)
    lsr     x4, x2, #5              // x4 = nb = K / 32
.Ldq_block:
    cbz     x4, .Ldq_done
    ldr     h4, [x3], #2
    fcvt    s4, h4
    dup     v4.4s, v4.s[0]          // broadcast fp32 scale

    // First 16 int8s -> 16 fp32s
    ldr     q0, [x0], #16
    sxtl    v1.8h, v0.8b
    sxtl2   v2.8h, v0.16b
    sxtl    v5.4s, v1.4h
    sxtl2   v6.4s, v1.8h
    sxtl    v7.4s, v2.4h
    sxtl2   v3.4s, v2.8h
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    scvtf   v3.4s, v3.4s
    fmul    v5.4s, v5.4s, v4.4s
    fmul    v6.4s, v6.4s, v4.4s
    fmul    v7.4s, v7.4s, v4.4s
    fmul    v3.4s, v3.4s, v4.4s
    stp     q5, q6, [x1], #32
    stp     q7, q3, [x1], #32

    // Second 16 int8s -> 16 fp32s
    ldr     q0, [x0], #16
    sxtl    v1.8h, v0.8b
    sxtl2   v2.8h, v0.16b
    sxtl    v5.4s, v1.4h
    sxtl2   v6.4s, v1.8h
    sxtl    v7.4s, v2.4h
    sxtl2   v3.4s, v2.8h
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    scvtf   v3.4s, v3.4s
    fmul    v5.4s, v5.4s, v4.4s
    fmul    v6.4s, v6.4s, v4.4s
    fmul    v7.4s, v7.4s, v4.4s
    fmul    v3.4s, v3.4s, v4.4s
    stp     q5, q6, [x1], #32
    stp     q7, q3, [x1], #32

    sub     x4, x4, #1
    b       .Ldq_block
.Ldq_done:
    ret

// ============================================================================
// void arm_quantize_x_q8_0(const float *x, i8 *xq_out, float *xs_out, u64 K)
// x0 = x, x1 = xq_out, x2 = xs_out, x3 = K (multiple of 32)
// ============================================================================
SYM(arm_quantize_x_q8_0):
.Larm_quantize_x_q8_0:
    lsr     x4, x3, #5              // nb = K / 32
    mov     w5, #127
    scvtf   s19, w5                 // s19 = 127.0f
    fmov    s20, #1.0
    fdiv    s20, s20, s19           // s20 = 1.0f / 127.0f

.Lqx_block:
    cbz     x4, .Lqx_done
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x0], #32

    // Compute max(abs(x[0..31]))
    fabs    v16.4s, v0.4s
    fabs    v17.4s, v1.4s
    fmax    v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v2.4s
    fmax    v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v3.4s
    fmax    v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v4.4s
    fmax    v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v5.4s
    fmax    v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v6.4s
    fmax    v16.4s, v16.4s, v17.4s
    fabs    v17.4s, v7.4s
    fmax    v16.4s, v16.4s, v17.4s
    fmaxv   s16, v16.4s             // s16 = amax

    fcmp    s16, #0.0
    b.eq    .Lqx_zero

    fmul    s17, s16, s20           // scale = amax / 127.0f
    fdiv    s18, s19, s16           // inv_scale = 127.0f / amax
    b       .Lqx_quant

.Lqx_zero:
    fmov    s17, wzr
    fmov    s18, wzr

.Lqx_quant:
    str     s17, [x2], #4           // xs_out[b] = scale
    dup     v18.4s, v18.s[0]

    // Scale, round-to-nearest-even (fcvtns), saturating narrow to int8
    fmul    v0.4s, v0.4s, v18.4s
    fmul    v1.4s, v1.4s, v18.4s
    fmul    v2.4s, v2.4s, v18.4s
    fmul    v3.4s, v3.4s, v18.4s
    fcvtns  v0.4s, v0.4s
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    sqxtn   v0.4h, v0.4s
    sqxtn2  v0.8h, v1.4s
    sqxtn   v2.4h, v2.4s
    sqxtn2  v2.8h, v3.4s
    sqxtn   v0.8b, v0.8h
    sqxtn2  v0.16b, v2.8h

    fmul    v4.4s, v4.4s, v18.4s
    fmul    v5.4s, v5.4s, v18.4s
    fmul    v6.4s, v6.4s, v18.4s
    fmul    v7.4s, v7.4s, v18.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    fcvtns  v6.4s, v6.4s
    fcvtns  v7.4s, v7.4s
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    sqxtn   v6.4h, v6.4s
    sqxtn2  v6.8h, v7.4s
    sqxtn   v4.8b, v4.8h
    sqxtn2  v4.16b, v6.8h

    stp     q0, q4, [x1], #32
    sub     x4, x4, #1
    b       .Lqx_block
.Lqx_done:
    ret

// ============================================================================
// void arm_matmul_q8_0_range(const void *W, const i8 *xq, const float *xs,
//                            float *out, u64 K, u64 r0, u64 r1)
// x0 = W, x1 = xq, x2 = xs, x3 = out, x4 = K, x5 = r0, x6 = r1
//
// 4-block (128B) unrolled native ARM64 SDOT + FCVTL (FP16->FP32) + FMLA
// ============================================================================
SYM(arm_matmul_q8_0_range):
.Larm_matmul_q8_0_range:
    // row_stride = K + (K >> 4)  (v2 FP16 scales)
    add     x7, x4, x4, lsr #4      // x7 = row_stride
    mul     x8, x5, x7
    add     x8, x0, x8              // x8 = cur_row_ptr = W + r0 * row_stride
    lsr     x9, x4, #5              // x9 = total_blocks = K / 32

.Lmm_row:
    cmp     x5, x6
    b.ge    .Lmm_done

    mov     x10, x8                 // w_ptr
    add     x11, x8, x4             // ws_ptr (fp16 scales)
    mov     x12, x1                 // xq_ptr
    mov     x13, x2                 // xs_ptr
    mov     x14, x9                 // rem_blocks

    // Prefetch next row start
    add     x15, x8, x7
    prfm    pldl1strm, [x15]
    prfm    pldl1strm, [x15, #64]

    movi    v20.4s, #0              // row fp32 accumulator (4 lanes)

.Lmm_blk4:
    cmp     x14, #4
    b.lt    .Lmm_blk1

    // Block 0 (32 int8s)
    ldp     q0, q1, [x10], #32
    ldp     q2, q3, [x12], #32
    movi    v4.4s, #0
    sdot    v4.4s, v0.16b, v2.16b
    sdot    v4.4s, v1.16b, v3.16b

    // Block 1 (32 int8s)
    ldp     q0, q1, [x10], #32
    ldp     q2, q3, [x12], #32
    movi    v5.4s, #0
    sdot    v5.4s, v0.16b, v2.16b
    sdot    v5.4s, v1.16b, v3.16b

    // Block 2 (32 int8s)
    ldp     q0, q1, [x10], #32
    ldp     q2, q3, [x12], #32
    movi    v6.4s, #0
    sdot    v6.4s, v0.16b, v2.16b
    sdot    v6.4s, v1.16b, v3.16b

    // Block 3 (32 int8s)
    ldp     q0, q1, [x10], #32
    ldp     q2, q3, [x12], #32
    movi    v7.4s, #0
    sdot    v7.4s, v0.16b, v2.16b
    sdot    v7.4s, v1.16b, v3.16b

    // Reduce 4 blocks -> v4.4s = [dot0, dot1, dot2, dot3]
    addp    v4.4s, v4.4s, v5.4s
    addp    v6.4s, v6.4s, v7.4s
    addp    v4.4s, v4.4s, v6.4s
    scvtf   v4.4s, v4.4s

    // Load 4 fp16 weight scales -> fp32, multiply by 4 fp32 x scales, accumulate
    ldr     d16, [x11], #8
    fcvtl   v16.4s, v16.4h
    ldr     q17, [x13], #16
    fmul    v16.4s, v16.4s, v17.4s
    fmla    v20.4s, v4.4s, v16.4s

    sub     x14, x14, #4
    b       .Lmm_blk4

.Lmm_blk1:
    // Horizontal reduce v20.4s -> s20
    faddp   v20.4s, v20.4s, v20.4s
    faddp   s20, v20.2s
.Lmm_blk1_loop:
    cbz     x14, .Lmm_store
    ldp     q0, q1, [x10], #32
    ldp     q2, q3, [x12], #32
    movi    v4.4s, #0
    sdot    v4.4s, v0.16b, v2.16b
    sdot    v4.4s, v1.16b, v3.16b
    addv    s4, v4.4s
    scvtf   s4, s4
    ldr     h16, [x11], #2
    fcvt    s16, h16
    ldr     s17, [x13], #4
    fmul    s16, s16, s17
    fmadd   s20, s4, s16, s20
    sub     x14, x14, #1
    b       .Lmm_blk1_loop

.Lmm_store:
    str     s20, [x3, x5, lsl #2]
    add     x8, x8, x7              // next row
    add     x5, x5, #1
    b       .Lmm_row

.Lmm_done:
    ret
