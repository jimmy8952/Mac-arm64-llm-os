// ============================================================================
// transformer.S — Full 28-Layer Qwen3-0.6B Transformer Forward Pass (ARM64)
//
// Exact Qwen3-0.6B architecture:
//   - Q8_0 v2 tied embeddings + LM-Head (151,936 x 1,024)
//   - 28 identical layers:
//       1. Input RMSNorm (eps=1e-6)
//       2. Fused Q+K+V parallel SDOT matmul (4096 x 1024)
//       3. Per-head QK-Norm (RMSNorm over head_dim=128)
//       4. Split-half NeoX RoPE (theta=1e6, FP64-precomputed inv_freq)
//       5. Head-major contiguous KV-cache store + GQA Attention (16Q / 8KV)
//       6. O-proj parallel SDOT matmul (1024 x 2048) + Residual Add
//       7. Post-Attention RMSNorm
//       8. Fused Gate+Up parallel SDOT matmul (6144 x 1024) + SwiGLU
//       9. Down-proj parallel SDOT matmul (1024 x 3072) + Residual Add
//   - Final RMSNorm + Tied LM-Head parallel SDOT matmul (151,936 x 1,024)
// ============================================================================

.equ Z2_X,          0x000000
.equ Z2_XB,         0x001000
.equ Z2_Q,          0x002000
.equ Z2_K,          0x004000
.equ Z2_V,          0x005000
.equ Z2_ATT_OUT,    0x006000
.equ Z2_GATE,       0x008000
.equ Z2_UP,         0x00B000
.equ Z2_XQ,         0x010000
.equ Z2_XS,         0x011000
.equ Z2_ROPE_INV,   0x012000
.equ Z2_ROPE_COS,   0x013000
.equ Z2_ROPE_SIN,   0x014000
.equ Z2_ATT_SCR,    0x015000
.equ Z2_TOKS,       0x040000
.equ Z2_LOGITS,     0x100000
.equ Z2_K_CACHE,    0x200000
.equ Z2_V_CACHE,    0x0E200000

.equ Q3_DIM,        1024
.equ Q3_HIDDEN,     3072
.equ Q3_LAYERS,     28
.equ Q3_HEADS,      16
.equ Q3_KV_HEADS,   8
.equ Q3_HEAD_DIM,   128
.equ Q3_Q_DIM,      2048
.equ Q3_KV_DIM,     1024
.equ Q3_MAX_SEQ,    2048

// ============================================================================
// void .Ltransformer_init(void)
// Precomputes RoPE FP64 inv_freq[0..63] = (1e6)^(-2i/128) into Z2_ROPE_INV
// ============================================================================
.Ltransformer_init:
    adr     x0, .Lg_zone2_start
    ldr     x0, [x0]
    add     x0, x0, #Z2_ROPE_INV
    fmov    d0, #1.0                // cur = 1.0
    adr     x1, .Lrope_step_f64
    ldr     d1, [x1]                // r = 1000000^(-1/64) = 0.8058421877614801
    mov     x2, #64
.Linit_rope_lp:
    str     d0, [x0], #8
    fmul    d0, d0, d1
    sub     x2, x2, #1
    cbnz    x2, .Linit_rope_lp
    ret

// ============================================================================
// void .Ldispatch_matmul(const void *W, const float *x_fp32, float *out, u64 M, u64 K)
// Quantizes x_fp32 once, then dispatches [0, M) across all online M3 Max cores!
// ============================================================================
.Ldispatch_matmul:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!

    mov     x19, x0                 // W
    mov     x20, x1                 // x_fp32
    mov     x21, x2                 // out
    mov     x22, x3                 // M
    mov     x23, x4                 // K

    // 1. Quantize x_fp32 -> Z2_XQ & Z2_XS once
    adr     x5, .Lg_zone2_start
    ldr     x24, [x5]
    mov     x0, x20
    add     x1, x24, #Z2_XQ
    add     x2, x24, #Z2_XS
    mov     x3, x23
    bl      .Larm_quantize_x_q8_0

    // 2. Publish matmul job descriptors
    adr     x5, .Lg_mm_W
    str     x19, [x5]
    adr     x5, .Lg_mm_out
    str     x21, [x5]
    adr     x5, .Lg_mm_M
    str     x22, [x5]
    adr     x5, .Lg_mm_K
    str     x23, [x5]

    // Clear done flags for workers 1..num_cores-1
    adr     x5, .Lg_num_cores
    ldr     x20, [x5]               // x20 = num_cores
    adr     x21, .Lg_job_done
    mov     x2, #1
.Ldmm_clr:
    cmp     x2, x20
    b.ge    .Ldmm_clr_done
    strb    wzr, [x21, x2]
    add     x2, x2, #1
    b       .Ldmm_clr
.Ldmm_clr_done:
    dsb     ish

    // Wake all WFE worker cores via SEV!
    adr     x5, .Lg_job_gen
    ldr     x6, [x5]
    add     x6, x6, #1
    str     x6, [x5]
    dsb     ish
    sev

    // Core 0 runs slice 0
    mov     x0, #0
    bl      .Lrun_matmul_slice

    // Wait for all workers
    mov     x2, #1
.Ldmm_wait:
    cmp     x2, x20
    b.ge    .Ldmm_done
    ldrb    w3, [x21, x2]
    cbnz    w3, .Ldmm_next
    wfe
    b       .Ldmm_wait
.Ldmm_next:
    add     x2, x2, #1
    b       .Ldmm_wait

.Ldmm_done:
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// Worker & Core-0 matmul slice runner (x0 = core_id)
// ============================================================================
.Lrun_matmul_slice:
    stp     x29, x30, [sp, #-16]!
    mov     x9, x0                  // core_id

    adr     x1, .Lg_mm_M
    ldr     x10, [x1]               // M
    adr     x1, .Lg_num_cores
    ldr     x11, [x1]               // n_cores

    udiv    x12, x10, x11           // rows_per_core
    mul     x5, x9, x12             // r0
    add     x6, x5, x12             // r1
    sub     x13, x11, #1
    cmp     x9, x13
    b.ne    .Lrms_go
    mov     x6, x10                 // last core takes remainder

.Lrms_go:
    adr     x1, .Lg_zone2_start
    ldr     x14, [x1]
    adr     x1, .Lg_mm_W
    ldr     x0, [x1]                // W
    add     x1, x14, #Z2_XQ         // xq
    add     x2, x14, #Z2_XS         // xs
    adr     x7, .Lg_mm_out
    ldr     x3, [x7]                // out
    adr     x7, .Lg_mm_K
    ldr     x4, [x7]                // K
    // x5 = r0, x6 = r1
    bl      .Larm_matmul_q8_0_range

    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// void .Ltransformer_forward(u32 token_id, u64 pos, u64 compute_logits)
// x0 = token_id, x1 = pos, x2 = compute_logits (0 during non-final prefill)
// ============================================================================
.Ltransformer_forward:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!
    stp     x27, x28, [sp, #-16]!
    sub     sp, sp, #128            // local pointers for current layer

    // Locals on stack:
    //   [sp + 0]  = pos
    //   [sp + 8]  = compute_logits
    //   [sp + 16] = p_in_norm
    //   [sp + 24] = p_q_norm
    //   [sp + 32] = p_k_norm
    //   [sp + 40] = p_post_norm
    //   [sp + 48] = p_q_proj (contiguous with k_proj, v_proj)
    //   [sp + 56] = p_o_proj
    //   [sp + 64] = p_gate_proj (contiguous with up_proj)
    //   [sp + 72] = p_down_proj
    //   [sp + 80] = rms_eps (f32 in low 32 bits)
    str     x1, [sp, #0]            // pos
    str     x2, [sp, #8]            // compute_logits

    adr     x3, .Lg_zone1_start
    ldr     x19, [x3]               // x19 = hdr base (Zone 1)
    adr     x3, .Lg_zone2_start
    ldr     x20, [x3]               // x20 = arena base (Zone 2)

    ldr     w3, [x19, #40]          // HDR_RMS_EPS (1e-6f)
    str     w3, [sp, #80]

    // 1. Embedding lookup: dequantize embed_tokens[token_id] -> Z2_X
    ldr     x3, [x19, #72]          // off_embed
    add     x3, x19, x3             // embed_base
    mov     x4, #1088               // dim=1024 v2 row_stride = 1024 + 64
    mul     x5, x0, x4
    add     x0, x3, x5              // row_ptr
    add     x1, x20, #Z2_X          // out = buf_x
    mov     x2, #Q3_DIM
    bl      .Larm_dequant_row_q8_0

    // 2. Compute RoPE cos/sin tables ONCE for this pos (64 pairs)
    ldr     x21, [sp, #0]           // pos
    ucvtf   d8, x21                 // (double)pos
    add     x22, x20, #Z2_ROPE_INV
    add     x23, x20, #Z2_ROPE_COS
    add     x24, x20, #Z2_ROPE_SIN
    mov     x25, #0
.Lrope_cs_lp:
    cmp     x25, #64
    b.ge    .Lrope_cs_done
    ldr     d0, [x22, x25, lsl #3]
    fmul    d0, d0, d8              // angle = pos * inv_freq[i]
    bl      .Larm_sincos_f64        // d0 = sin, d1 = cos
    fcvt    s0, d0
    fcvt    s1, d1
    str     s1, [x23, x25, lsl #2]  // cos[i]
    str     s0, [x24, x25, lsl #2]  // sin[i]
    add     x25, x25, #1
    b       .Lrope_cs_lp
.Lrope_cs_done:

    // 3. Main 28-Layer Transformer Loop!
    mov     x21, #0                 // x21 = layer index (0..27)

.Llayer_loop:
    cmp     x21, #Q3_LAYERS
    b.ge    .Llayers_done

    // Compute all tensor pointers for layer x21 (exact Qwen3-0.6B v2 layout)
    ldr     x3, [x19, #80]          // off_layers
    add     x3, x19, x3             // layers_base
    ldr     x4, [x19, #88]          // layer_stride (16,720,896)
    mul     x5, x21, x4
    add     x3, x3, x5              // cur_ptr = layer base

    str     x3, [sp, #16]           // p_in_norm (4096 B)
    add     x3, x3, #4096
    str     x3, [sp, #24]           // p_q_norm (512 B)
    add     x3, x3, #512
    str     x3, [sp, #32]           // p_k_norm (512 B)
    add     x3, x3, #512
    str     x3, [sp, #40]           // p_post_norm (4096 B)
    add     x3, x3, #4096
    // Already 64-byte aligned (9216 % 64 == 0)
    str     x3, [sp, #48]           // p_q_proj (2048*1088 = 2228224) + k_proj (1114112) + v_proj (1114112) = 4,456,448
    movz    x4, #0x0000
    movk    x4, #0x0044, lsl #16    // 4,456,448 = 0x440000
    add     x3, x3, x4
    str     x3, [sp, #56]           // p_o_proj (1024*2176 = 2,228,224 = 0x220000)
    movz    x4, #0x0000
    movk    x4, #0x0022, lsl #16
    add     x3, x3, x4
    str     x3, [sp, #64]           // p_gate_proj + p_up_proj (6144*1088 = 6,684,672 = 0x660000)
    movz    x4, #0x0000
    movk    x4, #0x0066, lsl #16
    add     x3, x3, x4
    str     x3, [sp, #72]           // p_down_proj (1024*3264 = 3,342,336)

    // --- 3a. Input RMSNorm: Z2_XB = rmsnorm(Z2_X, in_norm) ---
    add     x0, x20, #Z2_XB
    add     x1, x20, #Z2_X
    ldr     x2, [sp, #16]
    mov     x3, #Q3_DIM
    ldr     s0, [sp, #80]
    bl      .Larm_rmsnorm

    // --- 3b. Fused Q+K+V parallel SDOT matmul (4096 x 1024) ---
    ldr     x0, [sp, #48]           // W = q_proj (contiguous with k, v)
    add     x1, x20, #Z2_XB
    add     x2, x20, #Z2_Q          // contiguous Q, K, V
    mov     x3, #4096               // M = 2048 + 1024 + 1024
    mov     x4, #Q3_DIM
    bl      .Ldispatch_matmul

    // --- 3c. Qwen3 QK-Norm (RMSNorm per head over head_dim=128) ---
    mov     x22, #0                 // h = 0..15 for Q
.Lqnorm_lp:
    cmp     x22, #Q3_HEADS
    b.ge    .Lknorm_init
    add     x0, x20, #Z2_Q
    add     x0, x0, x22, lsl #9     // h * 512 bytes (128 floats)
    mov     x1, x0
    ldr     x2, [sp, #24]           // q_norm
    mov     x3, #Q3_HEAD_DIM
    ldr     s0, [sp, #80]
    bl      .Larm_rmsnorm
    add     x22, x22, #1
    b       .Lqnorm_lp

.Lknorm_init:
    mov     x22, #0                 // h = 0..7 for K
.Lknorm_lp:
    cmp     x22, #Q3_KV_HEADS
    b.ge    .Lqk_rope
    add     x0, x20, #Z2_K
    add     x0, x0, x22, lsl #9
    mov     x1, x0
    ldr     x2, [sp, #32]           // k_norm
    mov     x3, #Q3_HEAD_DIM
    ldr     s0, [sp, #80]
    bl      .Larm_rmsnorm
    add     x22, x22, #1
    b       .Lknorm_lp

    // --- 3d. Split-half NeoX RoPE on Q (16 heads) and K (8 heads) ---
.Lqk_rope:
    add     x0, x20, #Z2_Q
    add     x1, x20, #Z2_ROPE_COS
    add     x2, x20, #Z2_ROPE_SIN
    mov     x3, #Q3_HEADS
    mov     x4, #Q3_HEAD_DIM
    bl      .Larm_rope_apply

    add     x0, x20, #Z2_K
    add     x1, x20, #Z2_ROPE_COS
    add     x2, x20, #Z2_ROPE_SIN
    mov     x3, #Q3_KV_HEADS
    mov     x4, #Q3_HEAD_DIM
    bl      .Larm_rope_apply

    // --- 3e. Store K & V into head-major KV-cache ---
    // slot_offset(l, kv_h, pos) = ((l * 8 + kv_h) * 2048 + pos) * 512
    ldr     x22, [sp, #0]           // pos
    mov     x23, #0                 // kv_h = 0..7
    movz    x24, #0x0000
    movk    x24, #0x0020, lsl #16   // Z2_K_CACHE = 0x200000
    add     x24, x20, x24           // k_cache_base
    movz    x25, #0x0000
    movk    x25, #0x0E20, lsl #16   // Z2_V_CACHE = 0x0E200000
    add     x25, x20, x25           // v_cache_base

.Lkv_store_lp:
    cmp     x23, #Q3_KV_HEADS
    b.ge    .Lgqa_attn
    // idx = (l * 8 + kv_h) * 2048 + pos
    lsl     x3, x21, #3
    add     x3, x3, x23
    lsl     x3, x3, #11             // * 2048
    add     x3, x3, x22             // + pos
    lsl     x3, x3, #9              // * 512 bytes

    // Copy 512 bytes (128 floats) from Z2_K + kv_h*512 -> k_cache + x3
    add     x4, x20, #Z2_K
    add     x4, x4, x23, lsl #9
    add     x5, x24, x3
    // Copy 512 bytes from Z2_V + kv_h*512 -> v_cache + x3
    add     x6, x20, #Z2_V
    add     x6, x6, x23, lsl #9
    add     x7, x25, x3
    mov     x8, #16                 // 16 * 32B = 512B
.Lkv_cp:
    ldp     q0, q1, [x4], #32
    stp     q0, q1, [x5], #32
    ldp     q2, q3, [x6], #32
    stp     q2, q3, [x7], #32
    sub     x8, x8, #1
    cbnz    x8, .Lkv_cp

    add     x23, x23, #1
    b       .Lkv_store_lp

    // --- 3f. GQA Attention (16 Q heads, 8 KV heads, ratio = 2) ---
.Lgqa_attn:
    // att_scale = 1.0 / sqrt(128.0) = 0.0883883476f
    adr     x3, .Latt_scale_f32
    ldr     s15, [x3]               // s15 = 1/sqrt(128) (preserved if not clobbered; reload per head)

    mov     x23, #0                 // h = 0..15 (Q head)
.Lgqa_head_lp:
    cmp     x23, #Q3_HEADS
    b.ge    .Lgqa_done

    lsr     x26, x23, #1            // kv_h = h / 2
    // head_cache_off = (l * 8 + kv_h) * 2048 * 512 = (l*8 + kv_h) << 20 (1 MiB per kv_head!)
    lsl     x27, x21, #3
    add     x27, x27, x26
    lsl     x27, x27, #20           // exact 1 MiB stride per (l, kv_h)!

    add     x28, x24, x27           // k_head_base = k_cache + (l*8+kv_h)*1MiB

    // Compute scores[0..pos] = dot(q[h], k[t]) * att_scale
    mov     x26, #0                 // t = 0..pos
.Lgqa_scr_lp:
    cmp     x26, x22
    b.gt    .Lgqa_softmax
    add     x0, x20, #Z2_Q
    add     x0, x0, x23, lsl #9     // q[h]
    add     x1, x28, x26, lsl #9    // k[t]
    mov     x2, #Q3_HEAD_DIM
    bl      .Larm_dot_f32           // s0 = dot
    adr     x3, .Latt_scale_f32
    ldr     s1, [x3]
    fmul    s0, s0, s1
    add     x4, x20, #Z2_ATT_SCR
    str     s0, [x4, x26, lsl #2]
    add     x26, x26, #1
    b       .Lgqa_scr_lp

.Lgqa_softmax:
    add     x0, x20, #Z2_ATT_SCR
    add     x1, x22, #1             // len = pos + 1
    bl      .Larm_softmax

    // Zero att_out[h] (512 bytes)
    add     x4, x20, #Z2_ATT_OUT
    add     x4, x4, x23, lsl #9
    movi    v0.16b, #0
    mov     x5, #16
.Lgqa_zero:
    stp     q0, q0, [x4], #32
    sub     x5, x5, #1
    cbnz    x5, .Lgqa_zero

    // Weighted sum: att_out[h] += scr[t] * v[t]
    add     x28, x25, x27           // v_head_base = v_cache + (l*8+kv_h)*1MiB
    mov     x26, #0
.Lgqa_val_lp:
    cmp     x26, x22
    b.gt    .Lgqa_next_head
    add     x0, x20, #Z2_ATT_OUT
    add     x0, x0, x23, lsl #9     // dst = att_out[h]
    add     x1, x28, x26, lsl #9    // src = v[t]
    mov     x2, #Q3_HEAD_DIM
    add     x4, x20, #Z2_ATT_SCR
    ldr     s0, [x4, x26, lsl #2]   // alpha = scr[t]
    bl      .Larm_saxpy_f32
    add     x26, x26, #1
    b       .Lgqa_val_lp

.Lgqa_next_head:
    add     x23, x23, #1
    b       .Lgqa_head_lp

.Lgqa_done:
    // --- 3g. O-proj parallel SDOT matmul (1024 x 2048) + Residual Add ---
    ldr     x0, [sp, #56]           // o_proj
    add     x1, x20, #Z2_ATT_OUT
    add     x2, x20, #Z2_XB
    mov     x3, #Q3_DIM             // M = 1024
    mov     x4, #Q3_Q_DIM           // K = 2048
    bl      .Ldispatch_matmul

    add     x0, x20, #Z2_X
    add     x1, x20, #Z2_XB
    mov     x2, #Q3_DIM
    bl      .Larm_vec_add

    // --- 3h. Post-Attention RMSNorm: Z2_XB = rmsnorm(Z2_X, post_norm) ---
    add     x0, x20, #Z2_XB
    add     x1, x20, #Z2_X
    ldr     x2, [sp, #40]
    mov     x3, #Q3_DIM
    ldr     s0, [sp, #80]
    bl      .Larm_rmsnorm

    // --- 3i. Fused Gate+Up parallel SDOT matmul (6144 x 1024) + SwiGLU ---
    ldr     x0, [sp, #64]           // gate_proj (contiguous with up_proj)
    add     x1, x20, #Z2_XB
    add     x2, x20, #Z2_GATE       // contiguous GATE + UP
    mov     x3, #6144               // M = 3072 + 3072
    mov     x4, #Q3_DIM             // K = 1024
    bl      .Ldispatch_matmul

    add     x0, x20, #Z2_GATE
    add     x1, x20, #Z2_UP
    mov     x2, #Q3_HIDDEN
    bl      .Larm_silu_mul

    // --- 3j. Down-proj parallel SDOT matmul (1024 x 3072) + Residual Add ---
    ldr     x0, [sp, #72]           // down_proj
    add     x1, x20, #Z2_GATE
    add     x2, x20, #Z2_XB
    mov     x3, #Q3_DIM             // M = 1024
    mov     x4, #Q3_HIDDEN          // K = 3072
    bl      .Ldispatch_matmul

    add     x0, x20, #Z2_X
    add     x1, x20, #Z2_XB
    mov     x2, #Q3_DIM
    bl      .Larm_vec_add

    add     x21, x21, #1
    b       .Llayer_loop

.Llayers_done:
    // 4. If compute_logits == 0 (non-final prefill token), skip final norm + LM-Head!
    ldr     x3, [sp, #8]
    cbz     x3, .Ltf_exit

    // Final RMSNorm: Z2_X = rmsnorm(Z2_X, final_norm)
    add     x0, x20, #Z2_X
    add     x1, x20, #Z2_X
    ldr     x2, [x19, #96]          // off_final_norm
    add     x2, x19, x2
    mov     x3, #Q3_DIM
    ldr     s0, [sp, #80]
    bl      .Larm_rmsnorm

    // Tied LM-Head parallel SDOT matmul (151,936 x 1,024) -> Z2_LOGITS
    ldr     x0, [x19, #72]          // off_embed
    add     x0, x19, x0             // W = embed_tokens
    add     x1, x20, #Z2_X
    add     x2, x20, #Z2_LOGITS
    ldr     w3, [x19, #32]          // M = 151936
    mov     x4, #Q3_DIM             // K = 1024
    bl      .Ldispatch_matmul

.Ltf_exit:
    add     sp, sp, #128
    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// Constants
// ============================================================================
.align 3
.Lrope_step_f64:
    .double 0.8058421877614801      // 1000000^(-1/64)
.align 2
.Latt_scale_f32:
    .word   0x3DB504F3              // 1.0f / sqrt(128.0f) = 0.0883883476f
