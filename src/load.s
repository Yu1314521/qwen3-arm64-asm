// ============================================================================
// main.s — 加载 / 前向 / 分词器 / 主循环
// ============================================================================

// ----------------------------------------------------------------------------
// kinit_rope: inv_freq[i] = exp(-(2i/hd)*ln(theta))
//   x0=invfreq, x1=head_dim
// ----------------------------------------------------------------------------
kinit_rope:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    lsr     x20, x1, #1
    mov     x21, x1
    mov     x9, #0
1:  cmp     x9, x20
    b.hs    2f
    lsl     x10, x9, #1
    scvtf   s0, x10
    scvtf   s1, x21
    fdiv    s0, s0, s1
    ldr     w11, =0xC15D0931      // -13.8155106 = -ln(1e6)
    fmov    s1, w11
    fmul    s0, s0, s1
    str     x9, [sp, #40]
    bl      kexpf
    ldr     x9, [sp, #40]
    str     s0, [x19, x9, lsl #2]
    add     x9, x9, #1
    b       1b
2:  // ---- 顺便用 fdiv 算出泰勒系数，避免手写浮点常数出错 ----
    adrp    x19, g_f1
    add     x19, x19, :lo12:g_f1
    ldr     w9, =0x3F800000      // 1.0
    fmov    s0, w9
    ldr     w9, =0x459D5000      // 5040.0
    fmov    s1, w9
    fdiv    s2, s0, s1
    str     s2, [x19]            // 1/5040
    ldr     w9, =0x42F00000      // 120.0
    fmov    s1, w9
    fdiv    s2, s0, s1
    str     s2, [x19, #4]        // 1/120
    ldr     w9, =0x40C00000      // 6.0
    fmov    s1, w9
    fdiv    s2, s0, s1
    str     s2, [x19, #8]        // 1/6
    ldr     w9, =0x44340000      // 720.0
    fmov    s1, w9
    fdiv    s2, s0, s1
    str     s2, [x19, #12]       // 1/720
    ldr     w9, =0x41C00000      // 24.0
    fmov    s1, w9
    fdiv    s2, s0, s1
    str     s2, [x19, #16]       // 1/24
    ldr     w9, =0x40000000      // 2.0
    fmov    s1, w9
    fdiv    s2, s0, s1
    str     s2, [x19, #20]       // 1/2
    // 1/362880 = (1/5040)/72
    ldr     s2, [x19]            // 1/5040
    ldr     w9, =0x42900000      // 72.0
    fmov    s1, w9
    fdiv    s2, s2, s1
    str     s2, [x19, #24]
    // 1/40320 = (1/720)/56
    ldr     s2, [x19, #12]       // 1/720
    ldr     w9, =0x42600000      // 56.0
    fmov    s1, w9
    fdiv    s2, s2, s1
    str     s2, [x19, #28]
    // 2π 与 1/(2π)
    ldr     w9, =0x40C90FDB      // 6.2831855
    str     w9, [x19, #32]
    ldr     w9, =0x3E22F983      // 0.15915494
    str     w9, [x19, #36]
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
krope_cs:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    str     x25, [sp, #64]
    mov     x19, x0              // cos 输出
    mov     x20, x1              // sin 输出
    mov     x21, x2              // invfreq
    mov     x22, x3              // half
    mov     x23, x4              // pos
    adrp    x25, g_f1
    add     x25, x25, :lo12:g_f1
    mov     x9, #0
1:  cmp     x9, x22
    b.hs    9f
    ldr     s20, [x21, x9, lsl #2]
    scvtf   s1, x23
    fmul    s20, s20, s1          // a = pos*invfreq

    // ---- 范围规约：a -= round(a/(2π)) * 2π ----
    ldr     s1, [x25, #36]        // 1/(2π)
    fmul    s2, s20, s1
    frintn  s2, s2                // k
    ldr     s1, [x25, #32]        // 2π
    fmul    s2, s2, s1
    fsub    s20, s20, s2          // a ∈ [-π, π]

    fmul    s21, s20, s20         // s = a²

    // ---- sin = a*(1 - s/6 + s²/120 - s³/5040 + s⁴/362880) ----
    ldr     s2, [x25, #24]        // 1/362880
    ldr     s3, [x25, #0]         // 1/5040
    fmsub   s2, s21, s2, s3       // s3 - s*1/362880
    ldr     s3, [x25, #4]         // 1/120
    fmsub   s2, s21, s2, s3
    ldr     s3, [x25, #8]         // 1/6
    fmsub   s2, s21, s2, s3
    mov     w10, #0x3F800000
    fmov    s3, w10
    fmsub   s2, s21, s2, s3       // 1 - s*(...)
    fmul    s2, s2, s20           // * a
    str     s2, [x20, x9, lsl #2]

    // ---- cos = 1 - s/2 + s²/24 - s³/720 + s⁴/40320 ----
    ldr     s2, [x25, #28]        // 1/40320
    ldr     s3, [x25, #12]        // 1/720
    fmsub   s2, s21, s2, s3
    ldr     s3, [x25, #16]        // 1/24
    fmsub   s2, s21, s2, s3
    ldr     s3, [x25, #20]        // 1/2
    fmsub   s2, s21, s2, s3
    mov     w10, #0x3F800000
    fmov    s3, w10
    fmsub   s2, s21, s2, s3
    str     s2, [x19, x9, lsl #2]

    add     x9, x9, #1
    b       1b
9:  ldr     x25, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// kload: 解析头 + 分配工作区
// ----------------------------------------------------------------------------
kload:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    str     x25, [sp, #64]

    adrp    x19, g_base
    add     x19, x19, :lo12:g_base
    ldr     x20, [x19]

    ldr     w0, [x20, #8]
    str     x0, [x19, #(g_dim-g_base)]
    ldr     w0, [x20, #12]
    str     x0, [x19, #(g_hidden-g_base)]
    ldr     w0, [x20, #16]
    str     x0, [x19, #(g_nlayers-g_base)]
    ldr     w0, [x20, #20]
    str     x0, [x19, #(g_nheads-g_base)]
    ldr     w0, [x20, #24]
    str     x0, [x19, #(g_nkv-g_base)]
    ldr     w0, [x20, #28]
    str     x0, [x19, #(g_headdim-g_base)]
    ldr     w0, [x20, #32]
    str     x0, [x19, #(g_vocab-g_base)]
    ldr     x0, =MAXSEQ
    str     x0, [x19, #(g_maxseq-g_base)]
    ldr     x0, [x20, #64]
    str     x0, [x19, #(g_off_tok-g_base)]
    ldr     x0, [x20, #72]
    str     x0, [x19, #(g_off_emb-g_base)]
    ldr     x0, [x20, #80]
    str     x0, [x19, #(g_off_layers-g_base)]
    ldr     x0, [x20, #88]
    str     x0, [x19, #(g_stride-g_base)]
    ldr     x0, [x20, #96]
    str     x0, [x19, #(g_off_norm-g_base)]
    ldr     w0, [x20, #56]
    str     x0, [x19, #(g_htmask-g_base)]
    ldr     w0, [x20, #60]
    str     x0, [x19, #(g_flags-g_base)]
    // 本引擎只支持 fp32 scale（bit2 = FLAG_FP16_SCALES 必须为 0）
    tst     w0, #4
    b.eq    9f
    adrp    x0, msg_efp16
    add     x0, x0, :lo12:msg_efp16
    bl      printz
    mov     x0, #7
    mov     x8, #93
    svc     #0
9:
    ldr     s0, [x20, #40]
    str     s0, [x19, #(g_eps-g_base)]
    ldr     s0, [x20, #44]
    str     s0, [x19, #(g_rope-g_base)]
    ldr     w0, [x20, #48]
    str     x0, [x19, #(g_eos1-g_base)]
    ldr     w0, [x20, #52]
    str     x0, [x19, #(g_eos2-g_base)]
    // kv_stride = nkv * head_dim
    ldr     x0, [x19, #(g_nkv-g_base)]
    ldr     x1, [x19, #(g_headdim-g_base)]
    mul     x0, x0, x1
    str     x0, [x19, #(g_kvstride-g_base)]

    // ==================== 头部字段校验 ====================
    // (a) 维度必须非零
    ldr     x0, [x19, #(g_dim-g_base)]
    cbz     x0, hdr_bad
    ldr     x0, [x19, #(g_hidden-g_base)]
    cbz     x0, hdr_bad
    ldr     x0, [x19, #(g_nlayers-g_base)]
    cbz     x0, hdr_bad
    ldr     x0, [x19, #(g_nheads-g_base)]
    cbz     x0, hdr_bad
    ldr     x0, [x19, #(g_nkv-g_base)]
    cbz     x0, hdr_bad
    ldr     x0, [x19, #(g_headdim-g_base)]
    cbz     x0, hdr_bad
    ldr     x0, [x19, #(g_vocab-g_base)]
    cbz     x0, hdr_bad
    // (b) dim 必须是 32 的倍数（Q8_0 分块）
    ldr     x0, [x19, #(g_dim-g_base)]
    tst     x0, #31
    b.ne    hdr_bad
    // (c) head_dim 必须是 4 的倍数（attention/RoPE 向量循环）
    ldr     x0, [x19, #(g_headdim-g_base)]
    tst     x0, #3
    b.ne    hdr_bad
    // (d) nheads % nkv == 0（GQA 比例）
    ldr     x0, [x19, #(g_nheads-g_base)]
    ldr     x1, [x19, #(g_nkv-g_base)]
    udiv    x2, x0, x1
    msub    x3, x2, x1, x0        // 余数 = nheads - (nheads/nkv)*nkv
    cbnz    x3, hdr_bad
    // (e) 各段必须落在真实文件范围内
    adrp    x9, g_filesize
    add     x9, x9, :lo12:g_filesize
    ldr     x21, [x9]             // 真实文件大小
    //   off_tok < filesize
    ldr     x0, [x19, #(g_off_tok-g_base)]
    cmp     x0, x21
    b.hs    hdr_bad
    //   off_emb + vocab*(dim+dim/8) <= filesize
    ldr     x0, [x19, #(g_off_emb-g_base)]
    ldr     x1, [x19, #(g_dim-g_base)]
    lsr     x2, x1, #3
    add     x2, x1, x2
    ldr     x3, [x19, #(g_vocab-g_base)]
    mul     x2, x2, x3
    add     x0, x0, x2
    cmp     x0, x21
    b.hi    hdr_bad
    //   off_layers + nlayers*stride <= filesize
    ldr     x0, [x19, #(g_off_layers-g_base)]
    ldr     x1, [x19, #(g_nlayers-g_base)]
    ldr     x2, [x19, #(g_stride-g_base)]
    mul     x2, x1, x2
    add     x0, x0, x2
    cmp     x0, x21
    b.hi    hdr_bad
    //   off_norm + dim*4 <= filesize
    ldr     x0, [x19, #(g_off_norm-g_base)]
    ldr     x1, [x19, #(g_dim-g_base)]
    lsl     x1, x1, #2
    add     x0, x0, x1
    cmp     x0, x21
    b.hi    hdr_bad

    bl mk1
    // ---- 估算工作区大小 ----
    mov     x21, #0
    ldr     x9, [x19, #(g_dim-g_base)]       // dim
    ldr     x10, [x19, #(g_hidden-g_base)]   // hidden
    ldr     x11, [x19, #(g_nheads-g_base)]
    ldr     x12, [x19, #(g_headdim-g_base)]
    ldr     x13, [x19, #(g_nkv-g_base)]
    ldr     x14, [x19, #(g_vocab-g_base)]
    ldr     x15, [x19, #(g_maxseq-g_base)]

    mul     x16, x11, x12            // qdim = nheads*hd
    mul     x17, x13, x12            // kvdim = nkv*hd

    // x, xn (dim*4 each)
    lsl     x0, x9, #3
    add     x21, x21, x0
    // xq (hidden，因为 o_proj 的 K=2048、down_proj 的 K=3072) + xs (hidden/8)
    add     x21, x21, x10
    lsr     x0, x10, #3
    add     x21, x21, x0
    add     x21, x21, #64          // 与切分段的 64 字节对齐填充保持一致
    // q, ao (qdim*4 each)
    lsl     x0, x16, #3
    add     x21, x21, x0
    // k, v (kvdim*4 each)
    lsl     x0, x17, #3
    add     x21, x21, x0
    // kc, vc：每层独立，nlayers*maxseq*kvdim*4 ×2
    mul     x0, x15, x17
    ldr     x1, [x19, #(g_nlayers-g_base)]
    mul     x0, x0, x1
    lsl     x0, x0, #3
    add     x21, x21, x0
    // att (maxseq*4)
    lsl     x0, x15, #2
    add     x21, x21, x0
    // logits (vocab*4)
    lsl     x0, x14, #2
    add     x21, x21, x0
    // gate, up (hidden*4 each)
    lsl     x0, x10, #3
    add     x21, x21, x0
    // cos, sin (maxseq*hd/2*4 each) + invfreq
    lsr     x0, x12, #1
    lsl     x0, x0, #2
    mov     x1, x15
    mul     x0, x0, x1
    add     x21, x21, x0
    add     x21, x21, x0
    add     x21, x21, x0
    // toks 16KB + txt 64KB
    mov     x0, #16384
    add     x21, x21, x0
    mov     x0, #65536
    add     x21, x21, x0
    add     x21, x21, #2097152      // 2 MiB 余量，防切分算漏

    mov     x0, x21
    mov     x1, x0
    mov     x0, #0
    mov     x2, #3
    mov     x3, #0x22
    mov     x4, #-1
    mov     x5, #0
    mov     x8, #222
    svc     #0
    cmp     x0, #0
    b.lt    kload_fail
    mov     x22, x0
    adrp    x9, g_wssize
    add     x9, x9, :lo12:g_wssize
    str     x21, [x9]

    // ---- 切分指针 ----
    mov     x23, x22
    ldr     x9, [x19, #(g_dim-g_base)]
    ldr     x10, [x19, #(g_hidden-g_base)]
    ldr     x11, [x19, #(g_nheads-g_base)]
    ldr     x12, [x19, #(g_headdim-g_base)]
    ldr     x13, [x19, #(g_nkv-g_base)]
    ldr     x14, [x19, #(g_vocab-g_base)]
    ldr     x15, [x19, #(g_maxseq-g_base)]
    mul     x16, x11, x12
    mul     x17, x13, x12

    str     x23, [x19, #(g_x-g_base)]
    lsl     x0, x9, #2
    add     x23, x23, x0
    str     x23, [x19, #(g_xn-g_base)]
    add     x23, x23, x0
    str     x23, [x19, #(g_xq-g_base)]
    add     x23, x23, x10
    str     x23, [x19, #(g_xs-g_base)]
    lsr     x0, x10, #3
    add     x23, x23, x0
    add     x23, x23, #64

    lsl     x0, x16, #2
    str     x23, [x19, #(g_q-g_base)]
    add     x23, x23, x0
    str     x23, [x19, #(g_ao-g_base)]
    add     x23, x23, x0

    lsl     x0, x17, #2
    str     x23, [x19, #(g_k-g_base)]
    add     x23, x23, x0
    str     x23, [x19, #(g_v-g_base)]
    add     x23, x23, x0

    mul     x0, x15, x17
    ldr     x1, [x19, #(g_nlayers-g_base)]
    mul     x0, x0, x1
    lsl     x0, x0, #2
    str     x23, [x19, #(g_kc-g_base)]
    add     x23, x23, x0
    str     x23, [x19, #(g_vc-g_base)]
    add     x23, x23, x0

    lsl     x0, x15, #2
    str     x23, [x19, #(g_att-g_base)]
    add     x23, x23, x0

    lsl     x0, x14, #2
    str     x23, [x19, #(g_logits-g_base)]
    add     x23, x23, x0

    lsl     x0, x10, #2
    str     x23, [x19, #(g_gate-g_base)]
    add     x23, x23, x0
    str     x23, [x19, #(g_up-g_base)]
    add     x23, x23, x0

    lsr     x0, x12, #1
    lsl     x0, x0, #2
    mul     x0, x0, x15
    str     x23, [x19, #(g_cos-g_base)]
    add     x23, x23, x0
    str     x23, [x19, #(g_sin-g_base)]
    add     x23, x23, x0
    str     x23, [x19, #(g_invfreq-g_base)]
    add     x23, x23, x0

    str     x23, [x19, #(g_toks-g_base)]
    add     x23, x23, #16384
    str     x23, [x19, #(g_txt-g_base)]

    bl mk3
    // inv_freq
    ldr     x0, [x19, #(g_invfreq-g_base)]
    ldr     x1, [x19, #(g_headdim-g_base)]
    bl      kinit_rope
    bl      mk4
    ldr     x25, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret

hdr_bad:
    adrp    x0, msg_ehdr
    add     x0, x0, :lo12:msg_ehdr
    bl      printz
    mov     x0, #8
    mov     x8, #93
    svc     #0

kload_fail:
    adrp    x0, msg_ews
    add     x0, x0, :lo12:msg_ews
    bl      printz
    mov     x0, #6
    mov     x8, #93
    svc     #0

.text
mk1:
    adrp x0, k1
    add x0, x0, :lo12:k1
    b printz
mk3:
    adrp x0, k3
    add x0, x0, :lo12:k3
    b printz
mk4:
    adrp x0, k4
    add x0, x0, :lo12:k4
    b printz
.section .rodata
k1: .asciz "[hdr]\n"
k3: .asciz "[split]\n"
k4: .asciz "[rope]\n"
