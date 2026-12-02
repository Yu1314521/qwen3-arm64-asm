// ============================================================================
// tok.s — BPE 分词器（纯汇编）+ 主循环
// ============================================================================

// ----------------------------------------------------------------------------
// tok_encode: x0=text, x1=len, x2=out(u32*), x3=max → x0 = n
// ----------------------------------------------------------------------------
tok_encode:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    str     x27, [sp, #80]

    adrp    x19, g_base
    add     x19, x19, :lo12:g_base
    ldr     x20, [x19]                    // base
    ldr     x9, [x19, #(g_off_tok-g_base)]
    add     x20, x20, x9                  // tok blob

    ldr     x21, [x20]                    // off_byte_to_tok
    add     x21, x20, x21
    ldr     x22, [x20, #8]                // off_tok_offsets
    add     x22, x20, x22
    ldr     x23, [x20, #24]               // off_merge_ht
    add     x23, x20, x23
    ldr     x24, [x19, #(g_htmask-g_base)] // mask

    mov     x25, x0                       // text
    mov     x26, x1                       // len
    cbz     x26, tok_ret0                 // 空串直接返回 0
    mov     x27, x2                       // out
    cmp     x1, x3
    b.le    1f
    mov     x26, x3
1:  // 字节 → 基础 token
    mov     x9, #0
2:  cmp     x9, x26
    b.hs    3f
    ldrb    w10, [x25, x9]
    ldr     w10, [x21, x10, lsl #2]
    str     w10, [x27, x9, lsl #2]
    add     x9, x9, #1
    b       2b
3:
    // ---- BPE 合并循环 ----
4:  mov     x9, #0                       // i
    ldr     w11, =0xFFFFFFFF
    mov     w11, #-1                     // best_rank = -1
    mov     x12, #-1                     // best_i
    mov     x13, #0                      // best_merged
    ldr     x14, =0x9E3779B97F4A7C15
bpe_scan:
    sub     x10, x26, #1
    cmp     x9, x10
    b.hs    bpe_scan_done

    ldr     w15, [x27, x9, lsl #2]       // a
    add     x10, x9, #1
    ldr     w16, [x27, x10, lsl #2]      // b
    // key = (a<<32)|b
    lsl     x17, x15, #32
    orr     x17, x17, x16
    // slot = ((key * FIB) >> 45) & mask
    mul     x18, x17, x14
    lsr     x18, x18, #45
    and     x18, x18, x24
bpe_probe:
    lsl     x0, x18, #4
    add     x0, x23, x0                  // entry
    ldr     w1, [x0, #12]                // rank
    cmp     w1, #-1
    b.eq    bpe_next                     // 空槽，没找到
    ldr     x2, [x0]                     // key
    cmp     x2, x17
    b.eq    bpe_hit
    add     x18, x18, #1
    and     x18, x18, x24
    b       bpe_probe
bpe_hit:
    // rank(w1) 是否更小？
    cmp     w11, #-1
    b.eq    bpe_take
    cmp     w1, w11
    b.hs    bpe_next
bpe_take:
    mov     w11, w1
    mov     x12, x9
    ldr     w13, [x0, #8]                // merged id
bpe_next:
    add     x9, x9, #1
    b       bpe_scan
bpe_scan_done:
    cmp     x12, #-1
    b.eq    bpe_final
    // 合并：out[i] = merged，删除 i+1
    str     w13, [x27, x12, lsl #2]
    add     x9, x12, #1
bpe_shift:
    sub     x10, x26, #1
    cmp     x9, x10
    b.hs    bpe_shift_done
    add     x10, x9, #1
    ldr     w15, [x27, x10, lsl #2]
    str     w15, [x27, x9, lsl #2]
    add     x9, x9, #1
    b       bpe_shift
bpe_shift_done:
    sub     x26, x26, #1
    b       4b
tok_ret0:
    mov     x0, #0
    b       1f
bpe_final:
    mov     x0, x26
1:
    ldr     x27, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// tok_write: x0 = token id → 写 token 字节到 stdout，x0 = 长度
// ----------------------------------------------------------------------------
tok_write:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    adrp    x19, g_base
    add     x19, x19, :lo12:g_base
    ldr     x20, [x19]
    ldr     x9, [x19, #(g_off_tok-g_base)]
    add     x20, x20, x9
    ldr     x21, [x20, #8]               // off_tok_offsets
    add     x21, x20, x21
    ldr     x22, [x20, #16]              // off_tok_bytes
    add     x22, x20, x22

    // 防御：id 越界直接返回 0（正常由 argmax 保证 < vocab）
    ldr     x9, [x19, #(g_vocab-g_base)]
    cmp     x0, x9
    b.hs    9f
    ldr     w9, [x21, x0, lsl #2]        // start
    add     x10, x0, #1
    ldr     w10, [x21, x10, lsl #2]      // end
    subs    x11, x10, x9
    b.le    1f
    add     x0, x22, x9
    mov     x1, x11
    str     x11, [sp, #56]      // 存到栈（防 print 将来改动破坏 x11）
    bl      print
    ldr     x0, [sp, #56]
    b       2f
1:  mov     x0, #0
2:  ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
9:  mov     x0, #0
    b       2b
