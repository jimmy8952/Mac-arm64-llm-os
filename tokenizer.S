// ============================================================================
// tokenizer.S — Pure ARM64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
//
// Reads directly from Zone 1's .asmbin tokenizer tables (zero heap, zero libc):
//   tok_base = zone1_start + hdr.off_tokenizer (offset 64)
//   b2t_ptr  = tok_base + [tok_base + 0]   (u32 byte_to_tok[256])
//   offs_ptr = tok_base + [tok_base + 8]   (u32 tok_offsets[vocab+1])
//   bytes_ptr= tok_base + [tok_base + 16]  (u8  tok_bytes[])
//   ht_ptr   = tok_base + [tok_base + 24]  (MergeEntry[524288], 16B each)
// ============================================================================

.equ TOK_ENDOFTEXT,     151643
.equ TOK_IM_START,      151644
.equ TOK_IM_END,        151645
.equ TOK_THINK_START,   151667
.equ TOK_THINK_END,     151668
.equ TOK_USER,          872
.equ TOK_ASSISTANT,     77091
.equ TOK_NL,            198
.equ TOK_NL2,           271

// ============================================================================
// u64 .Ltok_encode_bpe(const u8 *text, u64 len, u32 *out_toks, u64 max_toks)
// x0 = text, x1 = len, x2 = out_toks, x3 = max_toks -> x0 = n_tokens
// ============================================================================
.Ltok_encode_bpe:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!

    cmp     x1, x3
    b.ls    .Lbpe_len_ok
    mov     x1, x3
.Lbpe_len_ok:
    cbz     x1, .Lbpe_ret0

    // Resolve tokenizer pointers from Zone 1 header
    adr     x4, .Lg_zone1_start
    ldr     x4, [x4]                // hdr
    ldr     x5, [x4, #64]           // off_tokenizer
    add     x5, x4, x5              // tok_base
    ldr     x6, [x5, #0]
    add     x6, x5, x6              // x6 = b2t_ptr
    ldr     x19, [x5, #24]
    add     x19, x5, x19            // x19 = ht_ptr
    ldr     w20, [x4, #56]          // x20 = ht_mask (524287)

    mov     x21, x2                 // x21 = out_toks
    mov     x22, x1                 // x22 = n = len

    // Step 1: map each UTF-8 byte -> single-byte base token ID
    mov     x7, #0
.Lbpe_map:
    cmp     x7, x22
    b.ge    .Lbpe_main
    ldrb    w8, [x0, x7]
    ldr     w8, [x6, x8, lsl #2]
    str     w8, [x21, x7, lsl #2]
    add     x7, x7, #1
    b       .Lbpe_map

    // Load Fibonacci multiplier 0x9E3779B97F4A7C15 into x23
.Lbpe_main:
    movz    x23, #0x7C15
    movk    x23, #0x7F4A, lsl #16
    movk    x23, #0x79B9, lsl #32
    movk    x23, #0x9E37, lsl #48

    // Step 2: Greedy lowest-rank BPE merge loop
.Lbpe_loop:
    cmp     x22, #2
    b.lt    .Lbpe_done

    mov     w24, #0xFFFFFFFF        // best_rank = HT_EMPTY_RANK
    mov     x25, #-1                // best_idx = -1
    mov     w26, #0                 // best_merged = 0

    sub     x7, x22, #1             // limit = n - 1
    mov     x8, #0                  // i = 0

.Lbpe_scan:
    cmp     x8, x7
    b.ge    .Lbpe_scan_done

    // key = ((u64)toks[i] << 32) | toks[i+1]
    ldr     w9, [x21, x8, lsl #2]
    add     x10, x8, #1
    ldr     w10, [x21, x10, lsl #2]
    orr     x9, x10, x9, lsl #32    // x9 = key

    // slot = (key * FIB_MULT_64) >> 45
    mul     x11, x9, x23
    lsr     x11, x11, #45

.Lbpe_probe:
    add     x12, x19, x11, lsl #4   // &ht[slot] (16B entry)
    ldr     w13, [x12, #12]         // rank
    cmn     w13, #1                 // rank == 0xFFFFFFFF?
    b.eq    .Lbpe_scan_next         // empty slot -> not found
    ldr     x14, [x12, #0]          // entry.key
    cmp     x14, x9
    b.eq    .Lbpe_found
    add     x11, x11, #1
    and     x11, x11, x20           // (slot + 1) & ht_mask
    b       .Lbpe_probe

.Lbpe_found:
    cmp     w13, w24                // rank < best_rank?
    b.hs    .Lbpe_scan_next
    mov     w24, w13
    mov     x25, x8
    ldr     w26, [x12, #8]          // merged_id

.Lbpe_scan_next:
    add     x8, x8, #1
    b       .Lbpe_scan

.Lbpe_scan_done:
    cmp     x25, #0
    b.lt    .Lbpe_done              // no mergeable pair found

    // Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    str     w26, [x21, x25, lsl #2]
    add     x8, x25, #1
    sub     x7, x22, #1
.Lbpe_shift:
    cmp     x8, x7
    b.ge    .Lbpe_shift_done
    add     x9, x8, #1
    ldr     w10, [x21, x9, lsl #2]
    str     w10, [x21, x8, lsl #2]
    add     x8, x8, #1
    b       .Lbpe_shift
.Lbpe_shift_done:
    sub     x22, x22, #1
    b       .Lbpe_loop

.Lbpe_ret0:
    mov     x22, #0
.Lbpe_done:
    mov     x0, x22
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// u64 .Ltok_build_chat_prompt(const u8 *text, u64 len, u32 *out_toks, u64 think)
// Builds Qwen3 chat turn:
//   <|im_start|> user \n [BPE(text)] <|im_end|> \n <|im_start|> assistant \n
//   [if think==0: <think> \n\n </think> \n\n]
// Returns total token count in x0.
// ============================================================================
.Ltok_build_chat_prompt:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!

    mov     x19, x2                 // out_toks
    mov     x20, x3                 // think_mode

    // Prefix: <|im_start|> user \n
    movz    w4, #(TOK_IM_START & 0xFFFF)
    movk    w4, #(TOK_IM_START >> 16), lsl #16
    str     w4, [x19, #0]
    mov     w4, #TOK_USER
    str     w4, [x19, #4]
    mov     w4, #TOK_NL
    str     w4, [x19, #8]

    // Encode user text at out_toks + 12 (max 512 tokens)
    add     x2, x19, #12
    mov     x3, #512
    bl      .Ltok_encode_bpe
    add     x5, x0, #3              // count = n + 3

    // Suffix: <|im_end|> \n <|im_start|> assistant \n
    add     x6, x19, x5, lsl #2
    movz    w4, #(TOK_IM_END & 0xFFFF)
    movk    w4, #(TOK_IM_END >> 16), lsl #16
    str     w4, [x6, #0]
    mov     w4, #TOK_NL
    str     w4, [x6, #4]
    movz    w4, #(TOK_IM_START & 0xFFFF)
    movk    w4, #(TOK_IM_START >> 16), lsl #16
    str     w4, [x6, #8]
    movz    w4, #(TOK_ASSISTANT & 0xFFFF)
    movk    w4, #(TOK_ASSISTANT >> 16), lsl #16
    str     w4, [x6, #12]
    mov     w4, #TOK_NL
    str     w4, [x6, #16]
    add     x5, x5, #5

    // If think == 0, append <think>\n\n</think>\n\n
    cbnz    x20, .Lchat_done
    add     x6, x19, x5, lsl #2
    movz    w4, #(TOK_THINK_START & 0xFFFF)
    movk    w4, #(TOK_THINK_START >> 16), lsl #16
    str     w4, [x6, #0]
    mov     w4, #TOK_NL2
    str     w4, [x6, #4]
    movz    w4, #(TOK_THINK_END & 0xFFFF)
    movk    w4, #(TOK_THINK_END >> 16), lsl #16
    str     w4, [x6, #8]
    mov     w4, #TOK_NL2
    str     w4, [x6, #12]
    add     x5, x5, #4

.Lchat_done:
    mov     x0, x5
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret

// ============================================================================
// void .Ltok_print_uart(u32 token_id)
// Decodes token_id -> raw UTF-8 bytes and streams directly to PL011 UART!
// ============================================================================
.Ltok_print_uart:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!

    adr     x4, .Lg_zone1_start
    ldr     x4, [x4]
    ldr     w5, [x4, #32]           // vocab_size
    cmp     w0, w5
    b.hs    .Ltokp_done

    ldr     x6, [x4, #64]           // off_tokenizer
    add     x6, x4, x6              // tok_base
    ldr     x7, [x6, #8]
    add     x7, x6, x7              // offs_ptr
    ldr     x8, [x6, #16]
    add     x8, x6, x8              // bytes_ptr

    mov     w9, w0
    ldr     w10, [x7, x9, lsl #2]   // start
    add     x11, x9, #1
    ldr     w11, [x7, x11, lsl #2]  // end
    sub     x20, x11, x10           // len
    add     x19, x8, x10            // ptr

.Ltokp_loop:
    cbz     x20, .Ltokp_done
    ldrb    w0, [x19], #1
    // Convert \n -> \r\n for clean terminal formatting
    cmp     w0, #'\n'
    b.ne    .Ltokp_emit
    mov     w0, #'\r'
    bl      .Luart_putc
    mov     w0, #'\n'
.Ltokp_emit:
    bl      .Luart_putc
    sub     x20, x20, #1
    b       .Ltokp_loop

.Ltokp_done:
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret
