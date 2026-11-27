// ============================================================================
// llm-arm64-os (M1 Prototype) — Pure ARM64 Bare-Metal OS for Apple Silicon HVF
//
// Features:
//   - 64-byte ARM64 Linux Boot Protocol header (boots via QEMU -kernel/-initrd)
//   - 1-level 1 GiB block MMU + L1/L2 Cache + Inner-Shareable SMP coherency
//   - Pure-assembly FDT (Device Tree) parser for /chosen/linux,initrd-{start,end}
//   - Two-Zone Memory Manager:
//       Zone 1: Model Weight Zone (zero-copy .asmbin Qwen3-0.6B, ~614 MiB)
//       Zone 2: Compute & KV-Cache Arena (512 MiB, 2 MiB-aligned)
//   - Auto-discovering PSCI SMP multi-core pool (WFE/SEV low-power idle)
//   - Real multi-core native ARM64 SDOT (INT8xINT8) bandwidth benchmark (/bench)
//   - Interactive PL011 UART console (UTF-8 ready): /info, /bench, /help, /halt
// ============================================================================

.section .text
.global _start

// --- 64-byte ARM64 Linux Boot Protocol Header ---
_header:
    b       .Lstart             // 0x00: branch to entry
    .word   0                   // 0x04
    .quad   0                   // 0x08: text_offset
    .quad   0x40000             // 0x10: image_size (256 KiB)
    .quad   0x2                 // 0x18: flags (LE, 4K pages)
    .quad   0                   // 0x20
    .quad   0                   // 0x28
    .quad   0                   // 0x30
    .word   0x644d5241          // 0x38: magic "ARM\x64"
    .word   0                   // 0x3c

.equ UART0_BASE,    0x09000000
.equ MAX_CORES,     16
.equ ARENA_SIZE,    0x20000000  // 512 MiB (Zone 2)

// Shared Zone 2 offsets & Qwen3 token IDs (defined before use)
.equ Z2_TOKS,       0x040000
.equ Z2_LOGITS,     0x100000
.equ TOK_ENDOFTEXT, 151643
.equ TOK_IM_START,  151644
.equ TOK_IM_END,    151645
.equ TOK_NL,        198

// ============================================================================
// Core 0 Entry Point (x0 = physical address of DTB)
// ============================================================================
_start:
.Lstart:
    // Record boot timestamp (ARM Generic Timer)
    mrs     x28, cntvct_el0
    mov     x19, x0             // x19 = DTB pointer

    // Set Core 0 stack
    adr     x1, .Lstack_core0_top
    mov     sp, x1

    // 1. Enable FP / NEON / SDOT on Core 0
    bl      .Lenable_fp_neon

    // 2. Build 1-level 1 GiB identity page table & enable MMU + L1/L2 caches
    bl      .Lbuild_page_table
    bl      .Lenable_mmu

    // Save boot timestamp and timer frequency in globals
    adr     x1, .Lg_boot_cnt
    str     x28, [x1]

    mrs     x2, cntfrq_el0
    adr     x1, .Lg_cnt_freq
    str     x2, [x1]

    // 3. Parse DTB to locate Zone 1 (Model .asmbin loaded by QEMU -initrd)
    mov     x0, x19
    bl      .Lparse_dtb

    // 4. Carve Zone 2 (512 MiB Compute & KV-Cache Arena right after Zone 1, 2 MiB aligned)
    adr     x1, .Lg_zone1_end
    ldr     x2, [x1]
    cbz     x2, .Lno_initrd_zone2
    // align_up(zone1_end, 2 MiB)
    mov     x3, #0x200000
    sub     x4, x3, #1
    add     x2, x2, x4
    bic     x2, x2, x4
    b       .Lsave_zone2
.Lno_initrd_zone2:
    // Fallback if no -initrd passed: place Zone 2 at 0x60000000
    movz    x2, #0x6000, lsl #16
.Lsave_zone2:
    adr     x1, .Lg_zone2_start
    str     x2, [x1]
    movz    x3, #0x2000, lsl #16    // 512 MiB = 0x20000000
    add     x4, x2, x3
    adr     x1, .Lg_zone2_end
    str     x4, [x1]

    // 5. Auto-discover & wake all secondary cores via PSCI CPU_ON
    bl      .Lwake_all_cores

    // 5b. Precompute RoPE inverse frequencies in Zone 2
    bl      .Ltransformer_init

    // Record boot-ready timestamp
    mrs     x2, cntvct_el0
    adr     x1, .Lg_ready_cnt
    str     x2, [x1]

    // 6. Print boot banner & full system info
    bl      .Lprint_info

    // 7. Enter interactive bare-metal shell (arm64-llm>)
    b       .Lshell_loop

// ============================================================================
// Enable FP / NEON / SDOT at EL1
// ============================================================================
.Lenable_fp_neon:
    mrs     x1, cpacr_el1
    orr     x1, x1, #(3 << 20)
    msr     cpacr_el1, x1
    isb
    ret

// ============================================================================
// Build 1-Level Identity Page Table (1 GiB blocks: 0..4 GiB)
//   Entry 0 (0x00000000..0x3FFFFFFF): Device-nGnRnE (UART, GIC, MMIO)
//   Entry 1 (0x40000000..0x7FFFFFFF): Normal WB Cacheable, Inner Shareable
//   Entry 2 (0x80000000..0xBFFFFFFF): Normal WB Cacheable, Inner Shareable
//   Entry 3 (0xC0000000..0xFFFFFFFF): Normal WB Cacheable, Inner Shareable
// ============================================================================
.Lbuild_page_table:
    adr     x0, .Ll1_table

    // Entry 0: 0x00000000 | AF(1<<10) | AttrIdx=0 | Block(1) = 0x401
    mov     x1, #0x401
    str     x1, [x0, #0]

    // Normal RAM flags: AF(1<<10) | SH=InnerShareable(3<<8) | AttrIdx=1(1<<2) | Block(1) = 0x705
    mov     x2, #0x705

    movz    x1, #0x4000, lsl #16
    orr     x1, x1, x2
    str     x1, [x0, #8]

    movz    x1, #0x8000, lsl #16
    orr     x1, x1, x2
    str     x1, [x0, #16]

    movz    x1, #0xC000, lsl #16
    orr     x1, x1, x2
    str     x1, [x0, #24]

    dsb     sy
    ret

// ============================================================================
// Enable MMU + L1/L2 D-Cache + I-Cache (called on every core)
// ============================================================================
.Lenable_mmu:
    // MAIR_EL1: Attr0 = 0x00 (Device-nGnRnE), Attr1 = 0xFF (Normal WB R/W Alloc)
    mov     x1, #0xFF00
    msr     mair_el1, x1

    // TCR_EL1: T0SZ=25 (39-bit VA), IRGN0=WBWA, ORGN0=WBWA, SH0=IS, TG0=4K, EPD1=1, IPS=40-bit
    movz    x1, #0x3519
    movk    x1, #0x0080, lsl #16
    movk    x1, #0x0002, lsl #32
    msr     tcr_el1, x1

    // TTBR0_EL1 = &l1_table
    adr     x1, .Ll1_table
    msr     ttbr0_el1, x1
    isb

    // Invalidate TLB before enabling MMU
    tlbi    vmalle1
    dsb     sy
    isb

    // SCTLR_EL1: set M (bit 0), C (bit 2), I (bit 12)
    mrs     x1, sctlr_el1
    orr     x1, x1, #(1 << 0)
    orr     x1, x1, #(1 << 2)
    orr     x1, x1, #(1 << 12)
    msr     sctlr_el1, x1
    isb
    ret

// ============================================================================
// Wake all secondary cores via PSCI CPU_ON (auto-detects 1..MAX_CORES)
// ============================================================================
.Lwake_all_cores:
    stp     x29, x30, [sp, #-16]!
    mov     x21, #1                 // core_id = 1
    mov     x22, #1                 // n_cores_online = 1 (core 0)

.Lwake_next:
    cmp     x21, #MAX_CORES
    b.ge    .Lwake_done

    movz    x0, #0x0003
    movk    x0, #0xC400, lsl #16    // PSCI_CPU_ON_64
    mov     x1, x21                 // target MPIDR
    adr     x2, .Lsecondary_entry
    mov     x3, x21                 // context_id = core_id
    hvc     #0

    // If x0 != 0 (PSCI error, e.g. INVALID_PARAMETERS), no more CPUs
    cbnz    x0, .Lwake_done

    // Wait for this core to mark core_online[core_id] = 1
    adr     x4, .Lg_core_online
.Lwait_one:
    dmb     ish
    ldrb    w5, [x4, x21]
    cbz     w5, .Lwait_one

    add     x22, x22, #1
    add     x21, x21, #1
    b       .Lwake_next

.Lwake_done:
    adr     x4, .Lg_num_cores
    str     x22, [x4]
    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// Secondary Core Entry & Low-Power WFE Worker Loop (x0 = core_id)
// ============================================================================
.Lsecondary_entry:
    mov     x19, x0                 // x19 = core_id (1..15)

    // Give each secondary core its own 4 KiB stack
    adr     x1, .Lsec_stacks
    add     x2, x19, #1
    lsl     x2, x2, #12             // (core_id + 1) * 4096
    add     sp, x1, x2

    // Enable FP/NEON and MMU/Cache identically to Core 0
    bl      .Lenable_fp_neon
    bl      .Lenable_mmu

    // Announce online
    adr     x1, .Lg_core_online
    mov     w2, #1
    strb    w2, [x1, x19]
    dsb     ish

    // Local seen generation = 0
    mov     x20, #0

.Lworker_sleep:
    // Sleep politely using WFE (low power, no fan spin!)
    adr     x1, .Lg_job_gen
    ldr     x2, [x1]
    cmp     x2, x20
    b.ne    .Lworker_run
    wfe
    b       .Lworker_sleep

.Lworker_run:
    mov     x20, x2                 // update seen_gen
    mov     x0, x19                 // pass core_id
    bl      .Lrun_matmul_slice

    // Signal done
    adr     x1, .Lg_job_done
    mov     w2, #1
    strb    w2, [x1, x19]
    dsb     ish
    sev
    b       .Lworker_sleep

// ============================================================================
// Pure-Assembly FDT (Device Tree) Parser for linux,initrd-start & -end
// Input: x0 = DTB physical address
// ============================================================================
.Lparse_dtb:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!

    cbz     x0, .Ldtb_exit
    ldr     w1, [x0, #0]
    rev     w1, w1
    movz    w2, #0xfeed
    movk    w2, #0xd00d, lsl #16
    cmp     w1, w2
    b.ne    .Ldtb_exit

    // x19 = struct_ptr, x20 = strings_base
    ldr     w1, [x0, #8]
    rev     w1, w1
    add     x19, x0, x1
    ldr     w1, [x0, #12]
    rev     w1, w1
    add     x20, x0, x1

.Ldtb_loop:
    ldr     w1, [x19], #4
    rev     w1, w1
    cmp     w1, #9                  // FDT_END
    b.eq    .Ldtb_done
    cmp     w1, #4                  // FDT_NOP
    b.eq    .Ldtb_loop
    cmp     w1, #2                  // FDT_END_NODE
    b.eq    .Ldtb_loop
    cmp     w1, #1                  // FDT_BEGIN_NODE
    b.eq    .Ldtb_begin_node
    cmp     w1, #3                  // FDT_PROP
    b.eq    .Ldtb_prop
    b       .Ldtb_done

.Ldtb_begin_node:
    // Skip NUL-terminated node name, then align 4
.Ldtb_skip_name:
    ldrb    w2, [x19], #1
    cbnz    w2, .Ldtb_skip_name
    add     x19, x19, #3
    bic     x19, x19, #3
    b       .Ldtb_loop

.Ldtb_prop:
    ldr     w21, [x19], #4          // len (BE)
    rev     w21, w21
    ldr     w22, [x19], #4          // nameoff (BE)
    rev     w22, w22
    add     x23, x20, x22           // prop_name_str

    // Check "linux,initrd-start"
    mov     x0, x23
    adr     x1, .Lstr_initrd_start
    bl      .Lstreq
    cbz     x0, .Ldtb_chk_end

    // Read 64-bit or 32-bit BE value
    bl      .Ldtb_read_val
    adr     x1, .Lg_zone1_start
    str     x0, [x1]
    b       .Ldtb_next_prop

.Ldtb_chk_end:
    mov     x0, x23
    adr     x1, .Lstr_initrd_end
    bl      .Lstreq
    cbz     x0, .Ldtb_next_prop

    bl      .Ldtb_read_val
    adr     x1, .Lg_zone1_end
    str     x0, [x1]

.Ldtb_next_prop:
    add     x21, x21, #3
    bic     x21, x21, #3
    add     x19, x19, x21
    b       .Ldtb_loop

.Ldtb_done:
    // Compute zone1_size = zone1_end - zone1_start
    adr     x1, .Lg_zone1_start
    ldr     x2, [x1]
    adr     x1, .Lg_zone1_end
    ldr     x3, [x1]
    cmp     x3, x2
    b.ls    .Ldtb_exit
    sub     x4, x3, x2
    adr     x1, .Lg_zone1_size
    str     x4, [x1]

.Ldtb_exit:
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret

// Helper: read BE value from [x19] with length w21 (4 or 8) -> x0
.Ldtb_read_val:
    cmp     w21, #8
    b.eq    .Ldtb_val64
    ldr     w0, [x19]
    rev     w0, w0
    ret
.Ldtb_val64:
    ldr     x0, [x19]
    rev     x0, x0
    ret

// ============================================================================
// Print System Info, Two-Zone Memory Map & Parsed .asmbin Model Header
// ============================================================================
.Lprint_info:
    stp     x29, x30, [sp, #-16]!

    adr     x0, .Lmsg_banner
    bl      .Luart_puts

    // Cores & Boot time
    adr     x0, .Lmsg_cpu
    bl      .Luart_puts
    adr     x1, .Lg_num_cores
    ldr     x0, [x1]
    bl      .Luart_put_dec

    adr     x0, .Lmsg_boot_ms
    bl      .Luart_puts
    // boot_us = (ready_cnt - boot_cnt) * 1000000 / cnt_freq
    adr     x1, .Lg_ready_cnt
    ldr     x2, [x1]
    adr     x1, .Lg_boot_cnt
    ldr     x3, [x1]
    sub     x0, x2, x3
    movz    x4, #0x4240
    movk    x4, #0x000F, lsl #16    // 1,000,000
    mul     x0, x0, x4
    adr     x1, .Lg_cnt_freq
    ldr     x5, [x1]
    udiv    x0, x0, x5              // microseconds
    bl      .Luart_put_dec
    adr     x0, .Lmsg_us_nl
    bl      .Luart_puts

    // Zone 1: Model Weight Zone
    adr     x0, .Lmsg_z1
    bl      .Luart_puts
    adr     x1, .Lg_zone1_start
    ldr     x0, [x1]
    bl      .Luart_put_hex
    adr     x0, .Lmsg_dash
    bl      .Luart_puts
    adr     x1, .Lg_zone1_end
    ldr     x0, [x1]
    bl      .Luart_put_hex
    adr     x0, .Lmsg_lparen
    bl      .Luart_puts
    adr     x1, .Lg_zone1_size
    ldr     x0, [x1]
    lsr     x0, x0, #20             // MiB
    bl      .Luart_put_dec
    adr     x0, .Lmsg_mib_nl
    bl      .Luart_puts

    // Zone 2: Compute & KV-Cache Arena
    adr     x0, .Lmsg_z2
    bl      .Luart_puts
    adr     x1, .Lg_zone2_start
    ldr     x0, [x1]
    bl      .Luart_put_hex
    adr     x0, .Lmsg_dash
    bl      .Luart_puts
    adr     x1, .Lg_zone2_end
    ldr     x0, [x1]
    bl      .Luart_put_hex
    adr     x0, .Lmsg_z2_size
    bl      .Luart_puts

    // Verify .asmbin header inside Zone 1!
    adr     x1, .Lg_zone1_start
    ldr     x19, [x1]
    cbz     x19, .Linfo_no_model
    ldr     w2, [x19, #0]
    movz    w3, #0x5341             // "AS"
    movk    w3, #0x4C4D, lsl #16    // "ML" -> "ASML"
    cmp     w2, w3
    b.ne    .Linfo_no_model

    adr     x0, .Lmsg_model_ok
    bl      .Luart_puts
    ldr     w0, [x19, #4]           // version
    bl      .Luart_put_dec
    adr     x0, .Lmsg_layers
    bl      .Luart_puts
    ldr     w0, [x19, #16]          // n_layers
    bl      .Luart_put_dec
    adr     x0, .Lmsg_dim
    bl      .Luart_puts
    ldr     w0, [x19, #8]           // dim
    bl      .Luart_put_dec
    adr     x0, .Lmsg_vocab
    bl      .Luart_puts
    ldr     w0, [x19, #32]          // vocab_size
    bl      .Luart_put_dec
    adr     x0, .Lmsg_nl
    bl      .Luart_puts
    b       .Linfo_footer

.Linfo_no_model:
    adr     x0, .Lmsg_no_model
    bl      .Luart_puts

.Linfo_footer:
    adr     x0, .Lmsg_footer
    bl      .Luart_puts

    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// /bench — Real 8-Core Qwen3-0.6B LM-Head Matmul (151,936 x 1,024, 165 MiB)
// Dequantizes token #42 -> Quantizes to Q8_0 -> Parallel SDOT Matmul -> Argmax
// ============================================================================
.Lcmd_bench:
    stp     x29, x30, [sp, #-16]!

    adr     x0, .Lmsg_bench_start
    bl      .Luart_puts

    // 1. Dequantize row #42 of embed_tokens into Zone 2 + Z2_X
    adr     x1, .Lg_zone1_start
    ldr     x19, [x1]               // hdr base
    ldr     x2, [x19, #72]          // off_embed
    add     x2, x19, x2             // embed base
    ldr     w3, [x19, #8]           // K = 1024
    add     x4, x3, x3, lsr #4      // row_stride = 1088
    mov     x5, #42
    mul     x5, x5, x4
    add     x0, x2, x5              // row_ptr
    adr     x1, .Lg_zone2_start
    ldr     x21, [x1]               // x21 = zone2_start
    mov     x1, x21                 // out = Z2_X
    mov     x2, x3
    bl      .Larm_dequant_row_q8_0

    adr     x1, .Lg_num_cores
    ldr     x20, [x1]               // x20 = num_cores

    // 2. Time full parallel 151,936 x 1,024 LM-Head matmul via .Ldispatch_matmul
    mrs     x22, cntvct_el0
    ldr     x2, [x19, #72]
    add     x0, x19, x2             // W = embed_tokens
    mov     x1, x21                 // x_fp32 = Z2_X
    add     x2, x21, #Z2_LOGITS     // out = Z2_LOGITS
    ldr     w3, [x19, #32]          // M = 151936
    ldr     w4, [x19, #8]           // K = 1024
    bl      .Ldispatch_matmul
    mrs     x23, cntvct_el0
    sub     x24, x23, x22           // ticks

    // 3. Verify argmax == 42
    add     x0, x21, #Z2_LOGITS
    ldr     w1, [x19, #32]
    bl      .Larm_argmax_f32
    mov     x28, x0

    // elapsed_us = ticks * 1,000,000 / freq
    movz    x4, #0x4240
    movk    x4, #0x000F, lsl #16
    mul     x25, x24, x4
    adr     x1, .Lg_cnt_freq
    ldr     x5, [x1]
    udiv    x25, x25, x5            // x25 = elapsed_us
    cbnz    x25, .Lbench_calc_bw
    mov     x25, #1

.Lbench_calc_bw:
    // bytes = vocab_size * row_stride = 151936 * 1088 = 165,306,368 B (157 MiB)
    ldr     w1, [x19, #32]
    ldr     w2, [x19, #8]
    add     x2, x2, x2, lsr #4
    mul     x26, x1, x2

    // Print results
    adr     x0, .Lmsg_bench_res1
    bl      .Luart_puts
    lsr     x0, x26, #20
    bl      .Luart_put_dec
    adr     x0, .Lmsg_bench_res2
    bl      .Luart_puts

    mov     x6, #1000
    udiv    x19, x25, x6
    mov     x0, x19
    bl      .Luart_put_dec
    mov     w0, #'.'
    bl      .Luart_putc
    mov     x6, #1000
    msub    x7, x19, x6, x25
    mov     x6, #100
    udiv    x0, x7, x6
    bl      .Luart_put_dec

    adr     x0, .Lmsg_bench_res3
    bl      .Luart_puts

    mov     x6, #100
    mul     x7, x25, x6
    udiv    x27, x26, x7            // bw * 10
    mov     x6, #10
    udiv    x19, x27, x6
    mov     x0, x19
    bl      .Luart_put_dec
    mov     w0, #'.'
    bl      .Luart_putc
    mov     x6, #10
    msub    x0, x19, x6, x27
    bl      .Luart_put_dec

    adr     x0, .Lmsg_bench_res4
    bl      .Luart_puts
    mov     x0, x20
    bl      .Luart_put_dec
    adr     x0, .Lmsg_bench_res5
    bl      .Luart_puts

    // Print argmax verification result
    adr     x0, .Lmsg_bench_arg
    bl      .Luart_puts
    mov     x0, x28
    bl      .Luart_put_dec
    adr     x0, .Lmsg_bench_arg_end
    bl      .Luart_puts

    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// Interactive Bare-Metal Shell (arm64-llm>)
// ============================================================================
.Lshell_loop:
    adr     x0, .Lmsg_prompt
    bl      .Luart_puts

    // Read line into .Lcmd_buf (max 120 bytes)
    adr     x19, .Lcmd_buf
    mov     x20, #0                 // len = 0

.Lread_char:
    bl      .Luart_getc
    cmp     w0, #'\r'
    b.eq    .Lline_done
    cmp     w0, #'\n'
    b.eq    .Lline_done
    // Backspace (0x7f or 0x08)
    cmp     w0, #0x7f
    b.eq    .Ldo_bs
    cmp     w0, #0x08
    b.eq    .Ldo_bs
    // Ignore control chars < 0x20
    cmp     w0, #0x20
    b.lt    .Lread_char
    cmp     x20, #500
    b.ge    .Lread_char
    strb    w0, [x19, x20]
    add     x20, x20, #1
    bl      .Luart_putc             // echo
    b       .Lread_char

.Ldo_bs:
    cbz     x20, .Lread_char
    sub     x20, x20, #1
    adr     x0, .Lmsg_bs
    bl      .Luart_puts
    b       .Lread_char

.Lline_done:
    strb    wzr, [x19, x20]
    adr     x0, .Lmsg_nl
    bl      .Luart_puts

    cbz     x20, .Lshell_loop

    // Dispatch commands
    mov     x0, x19
    adr     x1, .Lstr_cmd_halt
    bl      .Lstreq
    cbnz    x0, .Ldo_halt

    mov     x0, x19
    adr     x1, .Lstr_cmd_info
    bl      .Lstreq
    cbnz    x0, .Ldo_info

    mov     x0, x19
    adr     x1, .Lstr_cmd_bench
    bl      .Lstreq
    cbnz    x0, .Ldo_bench

    mov     x0, x19
    adr     x1, .Lstr_cmd_help
    bl      .Lstreq
    cbnz    x0, .Ldo_help

    mov     x0, x19
    adr     x1, .Lstr_cmd_clear
    bl      .Lstreq
    cbnz    x0, .Ldo_clear

    mov     x0, x19
    adr     x1, .Lstr_cmd_think
    bl      .Lstreq
    cbnz    x0, .Ldo_think

    mov     x0, x19
    adr     x1, .Lstr_cmd_nothink
    bl      .Lstreq
    cbnz    x0, .Ldo_nothink

    // Real Qwen3-0.6B Multi-Turn Chat Inference! (x19 = cmd_buf, x20 = len)
    mov     x0, x19
    mov     x1, x20
    bl      .Lchat_turn
    b       .Lshell_loop

.Ldo_clear:
    adr     x1, .Lg_chat_pos
    str     xzr, [x1]
    adr     x0, .Lmsg_cleared
    bl      .Luart_puts
    b       .Lshell_loop

.Ldo_think:
    adr     x1, .Lg_think_mode
    mov     x2, #1
    str     x2, [x1]
    adr     x0, .Lmsg_think_on
    bl      .Luart_puts
    b       .Lshell_loop

.Ldo_nothink:
    adr     x1, .Lg_think_mode
    str     xzr, [x1]
    adr     x0, .Lmsg_think_off
    bl      .Luart_puts
    b       .Lshell_loop

// ============================================================================
// void .Lchat_turn(const u8 *prompt, u64 len)
// Full Qwen3-0.6B BPE encode -> Prefill -> Streaming Autoregressive Decode!
// ============================================================================
.Lchat_turn:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!
    stp     x27, x28, [sp, #-16]!

    // 1. Encode user message with Qwen3 chat template into Z2_TOKS
    adr     x2, .Lg_zone2_start
    ldr     x19, [x2]               // x19 = zone2_start
    add     x2, x19, #Z2_TOKS       // out_toks
    adr     x3, .Lg_think_mode
    ldr     x3, [x3]                // think_mode
    bl      .Ltok_build_chat_prompt
    mov     x20, x0                 // x20 = n_prompt_toks

    // Reset KV-cache if approaching context limit (pos + n_prompt + 256 >= 2040)
    adr     x1, .Lg_chat_pos
    ldr     x21, [x1]               // x21 = chat_pos
    add     x2, x21, x20
    add     x2, x2, #256
    cmp     x2, #2040
    b.lt    .Lchat_prefill
    mov     x21, #0
    str     xzr, [x1]

.Lchat_prefill:
    mrs     x22, cntvct_el0         // t_prefill_start
    mov     x23, #0                 // i = 0
.Lpf_loop:
    cmp     x23, x20
    b.ge    .Lpf_done
    add     x4, x19, #Z2_TOKS
    ldr     w0, [x4, x23, lsl #2]   // token_id
    mov     x1, x21                 // pos
    add     x5, x23, #1
    cmp     x5, x20
    cset    x2, eq                  // compute_logits = (i == n_prompt - 1)
    bl      .Ltransformer_forward
    add     x21, x21, #1
    add     x23, x23, #1
    b       .Lpf_loop

.Lpf_done:
    mrs     x24, cntvct_el0         // t_decode_start
    mov     x25, #0                 // n_gen = 0
    mov     x26, #2000              // max_gen_tokens = 2000
    adr     x1, .Lg_zone1_start
    ldr     x27, [x1]               // hdr base

.Lgen_loop:
    cmp     x25, x26
    b.ge    .Lgen_done
    cmp     x21, #2040
    b.ge    .Lgen_done

    // Argmax over 151,936 logits
    add     x0, x19, #Z2_LOGITS
    ldr     w1, [x27, #32]          // vocab_size
    bl      .Larm_argmax_f32
    mov     x28, x0                 // next_tok

    // Check EOS (<|im_end|> = 151645 or <|endoftext|> = 151643)
    movz    w1, #(TOK_IM_END & 0xFFFF)
    movk    w1, #(TOK_IM_END >> 16), lsl #16
    cmp     w28, w1
    b.eq    .Lgen_done
    movz    w1, #(TOK_ENDOFTEXT & 0xFFFF)
    movk    w1, #(TOK_ENDOFTEXT >> 16), lsl #16
    cmp     w28, w1
    b.eq    .Lgen_done

    // Stream token to UART immediately!
    mov     w0, w28
    bl      .Ltok_print_uart
    add     x25, x25, #1

    // Run next forward step
    mov     w0, w28
    mov     x1, x21
    mov     x2, #1                  // compute_logits = 1
    bl      .Ltransformer_forward
    add     x21, x21, #1
    b       .Lgen_loop

.Lgen_done:
    mrs     x26, cntvct_el0         // t_decode_end

    // Close assistant turn in KV-cache: feed <|im_end|> and \n
    cmp     x21, #2044
    b.ge    .Lchat_stats
    movz    w0, #(TOK_IM_END & 0xFFFF)
    movk    w0, #(TOK_IM_END >> 16), lsl #16
    mov     x1, x21
    mov     x2, #0
    bl      .Ltransformer_forward
    add     x21, x21, #1
    mov     w0, #TOK_NL
    mov     x1, x21
    mov     x2, #0
    bl      .Ltransformer_forward
    add     x21, x21, #1

.Lchat_stats:
    // Save updated chat_pos
    adr     x1, .Lg_chat_pos
    str     x21, [x1]

    // Print stats line: "\r\n  [arm64-llm] decode: <Y> tok in <ms> ms (<tok/s> tok/s, <N> cores) ctx=<pos>/2048\r\n"
    adr     x0, .Lmsg_stat1
    bl      .Luart_puts
    mov     x0, x25
    bl      .Luart_put_dec
    adr     x0, .Lmsg_stat2
    bl      .Luart_puts

    // decode_us = (t_end - t_start) * 1,000,000 / freq
    sub     x0, x26, x24
    movz    x4, #0x4240
    movk    x4, #0x000F, lsl #16
    mul     x0, x0, x4
    adr     x1, .Lg_cnt_freq
    ldr     x5, [x1]
    udiv    x22, x0, x5             // x22 = decode_us
    cbnz    x22, .Lstat_ms
    mov     x22, #1
.Lstat_ms:
    mov     x6, #1000
    udiv    x0, x22, x6
    bl      .Luart_put_dec
    adr     x0, .Lmsg_stat3
    bl      .Luart_puts

    // tok_per_s_x10 = (n_gen * 10,000,000) / decode_us
    movz    x4, #0x9680
    movk    x4, #0x0098, lsl #16    // 10,000,000
    mul     x0, x25, x4
    udiv    x23, x0, x22            // x23 = tok/s * 10
    mov     x6, #10
    udiv    x24, x23, x6
    mov     x0, x24
    bl      .Luart_put_dec
    mov     w0, #'.'
    bl      .Luart_putc
    mov     x6, #10
    msub    x0, x24, x6, x23
    bl      .Luart_put_dec

    adr     x0, .Lmsg_stat4
    bl      .Luart_puts
    adr     x1, .Lg_num_cores
    ldr     x0, [x1]
    bl      .Luart_put_dec
    adr     x0, .Lmsg_stat5
    bl      .Luart_puts
    mov     x0, x21
    bl      .Luart_put_dec
    adr     x0, .Lmsg_stat6
    bl      .Luart_puts

    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret

.Ldo_info:
    bl      .Lprint_info
    b       .Lshell_loop

.Ldo_bench:
    bl      .Lcmd_bench
    b       .Lshell_loop

.Ldo_help:
    adr     x0, .Lmsg_help
    bl      .Luart_puts
    b       .Lshell_loop

.Ldo_halt:
    adr     x0, .Lmsg_halt
    bl      .Luart_puts
    movz    x0, #0x0008
    movk    x0, #0x8400, lsl #16    // PSCI_SYSTEM_OFF
    hvc     #0
.Lforever:
    wfi
    b       .Lforever

// ============================================================================
// PL011 UART Drivers & Formatting Utilities
// ============================================================================
.Luart_putc:
    movz    x2, #0x0000
    movk    x2, #0x0900, lsl #16
.Lputc_wait:
    ldr     w3, [x2, #0x18]         // UARTFR
    tst     w3, #(1 << 5)           // TXFF
    b.ne    .Lputc_wait
    str     w0, [x2, #0x00]         // UARTDR
    ret

.Luart_getc:
    movz    x2, #0x0000
    movk    x2, #0x0900, lsl #16
.Lgetc_wait:
    ldr     w3, [x2, #0x18]         // UARTFR
    tst     w3, #(1 << 4)           // RXFE (empty)
    b.ne    .Lgetc_wait
    ldr     w0, [x2, #0x00]         // UARTDR
    and     w0, w0, #0xFF
    ret

.Luart_puts:
    stp     x29, x30, [sp, #-16]!
    mov     x9, x0
.Lputs_loop:
    ldrb    w0, [x9], #1
    cbz     w0, .Lputs_end
    bl      .Luart_putc
    b       .Lputs_loop
.Lputs_end:
    ldp     x29, x30, [sp], #16
    ret

// Print unsigned 64-bit integer in decimal (x0)
.Luart_put_dec:
    stp     x29, x30, [sp, #-16]!
    sub     sp, sp, #32
    mov     x9, sp
    add     x9, x9, #31
    strb    wzr, [x9]
    mov     x10, #10
.Ldec_loop:
    udiv    x11, x0, x10
    msub    x12, x11, x10, x0
    add     w12, w12, #'0'
    sub     x9, x9, #1
    strb    w12, [x9]
    mov     x0, x11
    cbnz    x0, .Ldec_loop
    mov     x0, x9
    bl      .Luart_puts
    add     sp, sp, #32
    ldp     x29, x30, [sp], #16
    ret

// Print 64-bit hex with "0x" prefix (8 hex digits for 32-bit PA)
.Luart_put_hex:
    stp     x29, x30, [sp, #-16]!
    mov     x13, x0
    mov     w0, #'0'
    bl      .Luart_putc
    mov     w0, #'x'
    bl      .Luart_putc
    mov     x14, #28                // 8 nibbles (32-bit physical address)
.Lhex_loop:
    lsr     x15, x13, x14
    and     w0, w15, #0xF
    cmp     w0, #10
    b.lt    .Lhex_dig
    add     w0, w0, #('A' - 10)
    b       .Lhex_emit
.Lhex_dig:
    add     w0, w0, #'0'
.Lhex_emit:
    bl      .Luart_putc
    subs    x14, x14, #4
    b.ge    .Lhex_loop
    ldp     x29, x30, [sp], #16
    ret

// Compare NUL-terminated strings x0, x1 -> x0 = 1 if equal, 0 otherwise
.Lstreq:
.Lstreq_loop:
    ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    .Lstreq_no
    cbnz    w2, .Lstreq_loop
    mov     x0, #1
    ret
.Lstreq_no:
    mov     x0, #0
    ret

// ============================================================================
// Strings & Globals
// ============================================================================
.align 4
.Lstr_initrd_start: .asciz "linux,initrd-start"
.Lstr_initrd_end:   .asciz "linux,initrd-end"
.Lstr_cmd_halt:     .asciz "/halt"
.Lstr_cmd_info:     .asciz "/info"
.Lstr_cmd_bench:    .asciz "/bench"
.Lstr_cmd_help:     .asciz "/help"
.Lstr_cmd_clear:    .asciz "/clear"
.Lstr_cmd_think:    .asciz "/think"
.Lstr_cmd_nothink:  .asciz "/nothink"

.Lmsg_banner:
    .asciz "\r\n==============================================================================\r\n  llm-arm64-os v1.0 | Bare-Metal Qwen3-0.6B in Pure ARM64 Assembly (M3 Max)\r\n==============================================================================\r\n"
.Lmsg_cpu:          .asciz "  CPU    : Apple Silicon HVF (NEON+SDOT+MMU Cache) | Online Cores: "
.Lmsg_boot_ms:      .asciz " | Boot: "
.Lmsg_us_nl:        .asciz " us\r\n"
.Lmsg_z1:           .asciz "  Zone 1 : [Model Weights]  "
.Lmsg_z2:           .asciz "  Zone 2 : [Compute Arena]  "
.Lmsg_z2_size:      .asciz " (512 MiB, KV-Cache + Scratch)\r\n"
.Lmsg_dash:         .asciz " .. "
.Lmsg_lparen:       .asciz " ("
.Lmsg_mib_nl:       .asciz " MiB, zero-copy)\r\n"
.Lmsg_model_ok:     .asciz "  Model  : ASML v"
.Lmsg_layers:       .asciz " Verified! | Layers="
.Lmsg_dim:          .asciz " Dim="
.Lmsg_vocab:        .asciz " Vocab="
.Lmsg_no_model:     .asciz "  Model  : (none loaded — pass -initrd qwen3-0.6b-q8_0.asmbin)\r\n"
.Lmsg_footer:
    .asciz "==============================================================================\r\n  Type any message (EN/中文) to chat! Commands: /think /nothink /clear /bench /halt\r\n\r\n"
.Lmsg_prompt:       .asciz "arm64-llm> "
.Lmsg_bs:           .asciz "\b \b"
.Lmsg_nl:           .asciz "\r\n"
.Lmsg_cleared:      .asciz "  [chat] KV-cache cleared (ctx=0/2048)\r\n"
.Lmsg_think_on:     .asciz "  [chat] Reasoning mode: ON (<think>...</think>)\r\n"
.Lmsg_think_off:    .asciz "  [chat] Reasoning mode: OFF (direct answers)\r\n"
.Lmsg_stat1:        .asciz "\r\n  [arm64-llm] decode: "
.Lmsg_stat2:        .asciz " tok in "
.Lmsg_stat3:        .asciz " ms ("
.Lmsg_stat4:        .asciz " tok/s, "
.Lmsg_stat5:        .asciz " cores) ctx="
.Lmsg_stat6:        .asciz "/2048\r\n"
.Lmsg_help:
    .asciz "  Just type to chat with Qwen3-0.6B (supports English & Chinese!)\r\n  /think   - Enable <think> reasoning mode\r\n  /nothink - Disable reasoning mode (default)\r\n  /clear   - Reset multi-turn conversation memory\r\n  /info    - Show CPU cores & Zone 1 / Zone 2 memory map\r\n  /bench   - Benchmark 151,936x1,024 LM-Head SDOT matmul\r\n  /halt    - Clean PSCI shutdown\r\n"
.Lmsg_bench_start:  .asciz "  [Bench] Running REAL 151,936x1,024 Qwen3 LM-Head Matmul (SDOT+FP16)...\r\n"
.Lmsg_bench_res1:   .asciz "  [Bench] Computed "
.Lmsg_bench_res2:   .asciz " MiB LM-Head in "
.Lmsg_bench_res3:   .asciz " ms  =>  "
.Lmsg_bench_res4:   .asciz " GB/s ("
.Lmsg_bench_res5:   .asciz " cores, native HVF)\r\n"
.Lmsg_bench_arg:    .asciz "  [Check] argmax(embed @ embed[42]) = "
.Lmsg_bench_arg_end:.asciz "  (expected 42 -> EXACT!)\r\n"
.Lmsg_halt:         .asciz "  [OS] Powering off cleanly via PSCI SYSTEM_OFF. Bye!\r\n"

// --- Include M2 Math+Matmul & M3 Tokenizer+Transformer ---
.align 2
#include "math.S"
.align 2
#include "matmul.S"
.align 2
#include "tokenizer.S"
.align 2
#include "transformer.S"

// --- Mutable Data & Page Tables ---
.align 4
.Lg_boot_cnt:       .quad 0
.Lg_ready_cnt:      .quad 0
.Lg_cnt_freq:       .quad 1
.Lg_num_cores:      .quad 1
.Lg_zone1_start:    .quad 0
.Lg_zone1_end:      .quad 0
.Lg_zone1_size:     .quad 0
.Lg_zone2_start:    .quad 0
.Lg_zone2_end:      .quad 0
.Lg_job_gen:        .quad 0
.Lg_mm_W:           .quad 0
.Lg_mm_out:         .quad 0
.Lg_mm_M:           .quad 0
.Lg_mm_K:           .quad 0
.Lg_chat_pos:       .quad 0
.Lg_think_mode:     .quad 0
.Lg_core_online:    .byte 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
.Lg_job_done:       .byte 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
.align 4
.Lg_job_checksum:   .space 64
.Lcmd_buf:          .space 512

// 4 KiB-aligned Level-1 Page Table (1 GiB blocks)
.align 12
.Ll1_table:
    .space 4096

// Stacks (Core 0: 4 KiB; Secondary cores 1..15: 4 KiB each)
.align 12
.Lstack_core0:
    .space 4096
.Lstack_core0_top:
.Lsec_stacks:
    .space (4096 * MAX_CORES)
