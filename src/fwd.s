// ============================================================================
// fwd.s — 前向传播（用全局 scratch 代替栈槽，避免偏移冲突）
//   x0 = token_id, x1 = pos → 结果写入 g_logits
// ============================================================================

// scratch 全局（单线程安全）
// g_s1..g_s8 : 整数/指针
// g_f1..g_f4 : 浮点

.section .bss
.balign 8
g_s1: .skip 8
g_s2: .skip 8
g_s3: .skip 8
g_s4: .skip 8
g_s5: .skip 8
g_s6: .skip 8
g_s7: .skip 8
g_s8: .skip 8
g_dbg: .skip 16
g_dbg2: .skip 128
g_dbg3: .skip 32
g_f1: .skip 4
g_f2: .skip 4
.balign 4
g_fc: .skip 64

.text
kforward:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    str     x25, [sp, #64]

    adrp    x19, g_base
    add     x19, x19, :lo12:g_base
    mov     x22, x0              // token
    mov     x23, x1              // pos

    // ---- embedding ----
    ldr     x20, [x19]           // g_base 是第一个字段
    ldr     x9,  [x19, #(g_dim-g_base)]
    ldr     x10, [x19, #(g_off_emb-g_base)]
    add     x10, x20, x10
    lsr     x11, x9, #3
    add     x11, x9, x11          // 行宽 = dim + dim/8
    ldr     x12, [x19, #(g_vocab-g_base)]
    cmp     x22, x12              // 防御：token_id 越界则用 0 号行
    b.lo    emb_ok
    mov     x22, #0
emb_ok:
    mul     x11, x22, x11
    add     x1, x10, x11
    ldr     x0, [x19, #(g_x-g_base)]
    mov     x2, x9
    bl      kdequant_row
    // DEBUG: pos==0 时保存 embedding 前 4 个值
    cbnz    x23, 8f
    ldr     x10, [x19, #(g_x-g_base)]
    adrp    x11, g_dbg
    add     x11, x11, :lo12:g_dbg
    ldr     s0, [x10]
    str     s0, [x11]
    ldr     s0, [x10, #4]
    str     s0, [x11, #4]
    ldr     s0, [x10, #8]
    str     s0, [x11, #8]
    ldr     s0, [x10, #12]
    str     s0, [x11, #12]
8:

    // ---- cos/sin ----
    ldr     x0, [x19, #(g_cos-g_base)]
    ldr     x1, [x19, #(g_sin-g_base)]
    ldr     x2, [x19, #(g_invfreq-g_base)]
    ldr     x3, [x19, #(g_headdim-g_base)]
    lsr     x3, x3, #1
    mov     x4, x23
    bl      krope_cs

    mov     x21, #0
L_loop:
    ldr     x9, [x19, #(g_nlayers-g_base)]
    cmp     x21, x9
    b.hs    L_done

    // ---- 层指针 ----
    ldr     x10, [x19, #(g_stride-g_base)]
    mul     x10, x21, x10
    ldr     x11, [x19, #(g_off_layers-g_base)]
    add     x10, x11, x10
    add     x24, x20, x10        // x24 = 层基址

    ldr     x25, [x19, #(g_dim-g_base)]

    // 每层的 KV cache 基址 = base + layer*maxseq*kv_stride
    ldr     x9, [x19, #(g_maxseq-g_base)]
    ldr     x10, [x19, #(g_kvstride-g_base)]
    mul     x9, x9, x10
    mul     x9, x21, x9
    lsl     x9, x9, #2
    ldr     x10, [x19, #(g_kc-g_base)]
    add     x10, x10, x9
    str     x10, [x19, #(g_kcl-g_base)]
    ldr     x10, [x19, #(g_vc-g_base)]
    add     x10, x10, x9
    str     x10, [x19, #(g_vcl-g_base)]

    mov     x9, x24                         // in_norm
    str     x9,  [x19, #(g_s1-g_base)]
    lsl     x10, x25, #2
    add     x11, x24, x10
    str     x11, [x19, #(g_s2-g_base)]      // q_norm
    ldr     x10, [x19, #(g_headdim-g_base)]
    lsl     x10, x10, #2
    add     x12, x11, x10
    str     x12, [x19, #(g_s3-g_base)]      // k_norm
    add     x13, x12, x10
    str     x13, [x19, #(g_s4-g_base)]      // post_norm
    lsl     x10, x25, #2
    add     x14, x13, x10
    add     x14, x14, #63
    and     x14, x14, #-64
    mov     x9, x14
    str     x9,  [x19, #(g_s5-g_base)]      // q_proj

    // ---- RMSNorm(x) ----
    ldr     x0, [x19, #(g_xn-g_base)]
    ldr     x1, [x19, #(g_x-g_base)]
    ldr     x2, [x19, #(g_s1-g_base)]
    mov     x3, x25
    ldr     s0, [x19, #(g_eps-g_base)]
    bl      krmsnorm

    // SNAP0: xs[0..1] 与 xq[0..3]
    cbnz    x23, 6f
    cbnz    x21, 6f
    adrp    x11, g_dbg2
    add     x11, x11, :lo12:g_dbg2
    ldr     x10, [x19, #(g_xs-g_base)]
    ldr     s0, [x10]
    str     s0, [x11, #32]
    ldr     s0, [x10, #4]
    str     s0, [x11, #36]
    ldr     x10, [x19, #(g_xq-g_base)]
    ldrsb   w12, [x10]
    scvtf   s0, w12
    str     s0, [x11, #40]
    ldrsb   w12, [x10, #1]
    scvtf   s0, w12
    str     s0, [x11, #44]
6:
    // SNAP1 xn
    cmp     x23, #1
    b.ne    7f
    cbnz    x21, 7f
    adrp    x11, g_dbg2
    add     x11, x11, :lo12:g_dbg2
    ldr     x10, [x19, #(g_xn-g_base)]
    ldr     s0, [x10]
    str     s0, [x11]
    ldr     s0, [x10, #4]
    str     s0, [x11, #4]
7:
    ldr     x0, [x19, #(g_xn-g_base)]
    ldr     x1, [x19, #(g_xq-g_base)]
    ldr     x2, [x19, #(g_xs-g_base)]
    mov     x3, x25
    bl      kquant_x

    // ---- q ----
    ldr     x9, [x19, #(g_nheads-g_base)]
    ldr     x10, [x19, #(g_headdim-g_base)]
    mul     x9, x9, x10
    str     x9, [x19, #(g_s6-g_base)]       // qdim
    ldr     x0, [x19, #(g_q-g_base)]
    ldr     x1, [x19, #(g_s5-g_base)]
    mov     x2, x9
    mov     x3, x25
    ldr     x4, [x19, #(g_xq-g_base)]
    ldr     x5, [x19, #(g_xs-g_base)]
    bl      kvec_gemv

    // SNAP2 q
    cmp     x23, #1
    b.ne    7f
    cbnz    x21, 7f
    adrp    x11, g_dbg2
    add     x11, x11, :lo12:g_dbg2
    ldr     x10, [x19, #(g_q-g_base)]
    ldr     s0, [x10]
    str     s0, [x11, #8]
    ldr     s0, [x10, #4]
    str     s0, [x11, #12]
7:
    // stride = dim + dim/16
    lsr     x10, x25, #3
    add     x10, x25, x10
    mov     x9, x10
    str     x9, [x19, #(g_s7-g_base)]       // row stride

    // ---- k ----
    ldr     x9, [x19, #(g_s6-g_base)]
    ldr     x10, [x19, #(g_s7-g_base)]
    mul     x9, x9, x10
    ldr     x1, [x19, #(g_s5-g_base)]
    add     x1, x1, x9
    mov     x9, x1
    str     x9, [x19, #(g_s8-g_base)]       // k_proj

    ldr     x9, [x19, #(g_nkv-g_base)]
    ldr     x10, [x19, #(g_headdim-g_base)]
    mul     x9, x9, x10
    str     x9, [x19, #(g_s1-g_base)]       // kvdim  (s1 已用完)
    ldr     x0, [x19, #(g_k-g_base)]
    ldr     x1, [x19, #(g_s8-g_base)]
    mov     x2, x9
    mov     x3, x25
    ldr     x4, [x19, #(g_xq-g_base)]
    ldr     x5, [x19, #(g_xs-g_base)]
    bl      kvec_gemv

    // ---- v ----
    ldr     x9, [x19, #(g_s1-g_base)]
    ldr     x10, [x19, #(g_s7-g_base)]
    mul     x9, x9, x10
    ldr     x1, [x19, #(g_s8-g_base)]
    add     x1, x1, x9
    str     x1, [x19, #(g_s2-g_base)]       // v_proj
    ldr     x0, [x19, #(g_v-g_base)]
    ldr     x2, [x19, #(g_s1-g_base)]
    mov     x3, x25
    ldr     x4, [x19, #(g_xq-g_base)]
    ldr     x5, [x19, #(g_xs-g_base)]
    bl      kvec_gemv

    // SNAP10: v @ layer0 pos1
    cmp     x23, #1
    b.ne    6f
    cbnz    x21, 6f
    adrp    x11, g_dbg2
    add     x11, x11, :lo12:g_dbg2
    ldr     x10, [x19, #(g_v-g_base)]
    ldr     s0, [x10]
    str     s0, [x11, #88]
    ldr     s0, [x10, #4]
    str     s0, [x11, #92]
6:
    // ---- QK-Norm ----
    // q_norm 权重在 s3，k_norm 在 s4 —— 重新算（s2/s3 被覆盖）
    mov     x9, x24
    lsl     x10, x25, #2
    add     x2, x24, x10                // q_norm
    str     x2, [x19, #(g_s3-g_base)]
    ldr     x10, [x19, #(g_headdim-g_base)]
    lsl     x10, x10, #2
    add     x2, x2, x10
    str     x2, [x19, #(g_s4-g_base)]   // k_norm
    add     x2, x2, x10
    str     x2, [x19, #(g_s2-g_base)]   // post_norm

    ldr     x9, [x19, #(g_nheads-g_base)]
    str     x9, [x19, #(g_s5-g_base)]
    mov     x9, #0
qn_lp:
    ldr     x10, [x19, #(g_s5-g_base)]
    cmp     x9, x10
    b.hs    qn_done
    ldr     x10, [x19, #(g_headdim-g_base)]
    mul     x10, x9, x10
    ldr     x0, [x19, #(g_q-g_base)]
    add     x0, x0, x10, lsl #2
    mov     x1, x0
    ldr     x2, [x19, #(g_s3-g_base)]
    ldr     x3, [x19, #(g_headdim-g_base)]
    ldr     s0, [x19, #(g_eps-g_base)]
    str     x9, [x19, #(g_s6-g_base)]
    bl      krmsnorm
    ldr     x9, [x19, #(g_s6-g_base)]
    add     x9, x9, #1
    b       qn_lp
qn_done:
    ldr     x9, [x19, #(g_nkv-g_base)]
    str     x9, [x19, #(g_s5-g_base)]
    mov     x9, #0
kn_lp:
    ldr     x10, [x19, #(g_s5-g_base)]
    cmp     x9, x10
    b.hs    kn_done
    ldr     x10, [x19, #(g_headdim-g_base)]
    mul     x10, x9, x10
    ldr     x0, [x19, #(g_k-g_base)]
    add     x0, x0, x10, lsl #2
    mov     x1, x0
    ldr     x2, [x19, #(g_s4-g_base)]
    ldr     x3, [x19, #(g_headdim-g_base)]
    ldr     s0, [x19, #(g_eps-g_base)]
    str     x9, [x19, #(g_s6-g_base)]
    bl      krmsnorm
    ldr     x9, [x19, #(g_s6-g_base)]
    add     x9, x9, #1
    b       kn_lp
kn_done:

    // ---- RoPE ----
    ldr     x0, [x19, #(g_q-g_base)]
    ldr     x1, [x19, #(g_cos-g_base)]
    ldr     x2, [x19, #(g_sin-g_base)]
    ldr     x3, [x19, #(g_nheads-g_base)]
    ldr     x4, [x19, #(g_headdim-g_base)]
    bl      krope

    ldr     x0, [x19, #(g_k-g_base)]
    ldr     x1, [x19, #(g_cos-g_base)]
    ldr     x2, [x19, #(g_sin-g_base)]
    ldr     x3, [x19, #(g_nkv-g_base)]
    ldr     x4, [x19, #(g_headdim-g_base)]
    bl      krope

    // ---- KV cache ----
    ldr     x9, [x19, #(g_kvstride-g_base)]
    mul     x11, x23, x9
    ldr     x12, [x19, #(g_kcl-g_base)]
    add     x12, x12, x11, lsl #2
    ldr     x13, [x19, #(g_k-g_base)]
    mov     x14, #0
kvc1:
    cmp     x14, x9
    b.hs    kvc1d
    ldr     s0, [x13, x14, lsl #2]
    str     s0, [x12, x14, lsl #2]
    add     x14, x14, #1
    b       kvc1
kvc1d:
    ldr     x12, [x19, #(g_vcl-g_base)]
    add     x12, x12, x11, lsl #2
    ldr     x13, [x19, #(g_v-g_base)]
    mov     x14, #0
kvc2:
    cmp     x14, x9
    b.hs    kvc2d
    ldr     s0, [x13, x14, lsl #2]
    str     s0, [x12, x14, lsl #2]
    add     x14, x14, #1
    b       kvc2
kvc2d:

    // SNAP11: k cache @ layer0 pos1
    cmp     x23, #1
    b.ne    6f
    cbnz    x21, 6f
    adrp    x11, g_dbg2
    add     x11, x11, :lo12:g_dbg2
    ldr     x10, [x19, #(g_kcl-g_base)]
    ldr     s0, [x10]
    str     s0, [x11, #96]
    ldr     s0, [x10, #4]
    str     s0, [x11, #100]
    ldr     x12, [x19, #(g_kvstride-g_base)]
    ldr     s1, [x10, x12, lsl #2]
    str     s1, [x11, #104]
    add     x12, x12, #1
    ldr     s1, [x10, x12, lsl #2]
    str     s1, [x11, #108]
6:
    // ---- attention ----
    ldr     x9, [x19, #(g_nheads-g_base)]
    ldr     x10, [x19, #(g_nkv-g_base)]
    udiv    x10, x9, x10
    str     x10, [x19, #(g_s5-g_base)]      // ratio
    mov     x15, #0
att_lp:
    ldr     x9, [x19, #(g_nheads-g_base)]
    cmp     x15, x9
    b.hs    att_done
    ldr     x10, [x19, #(g_s5-g_base)]
    udiv    x16, x15, x10
    ldr     x11, [x19, #(g_headdim-g_base)]
    mul     x12, x15, x11
    ldr     x0, [x19, #(g_ao-g_base)]
    add     x0, x0, x12, lsl #2
    ldr     x1, [x19, #(g_q-g_base)]
    add     x1, x1, x12, lsl #2
    ldr     x2, [x19, #(g_kcl-g_base)]
    ldr     x3, [x19, #(g_vcl-g_base)]
    mov     x4, x23
    ldr     x5, [x19, #(g_kvstride-g_base)]
    mov     x6, x11
    mov     x7, x16
    str     x15, [x19, #(g_s6-g_base)]
    bl      kattn
    ldr     x15, [x19, #(g_s6-g_base)]
    add     x15, x15, #1
    b       att_lp
att_done:

    // SNAP3 ao @ layer0 pos1
    cmp     x23, #1
    b.ne    7f
    cbnz    x21, 7f
    adrp    x11, g_dbg2
    add     x11, x11, :lo12:g_dbg2
    ldr     x10, [x19, #(g_ao-g_base)]
    ldr     s0, [x10]
    str     s0, [x11, #16]
    ldr     s0, [x10, #4]
    str     s0, [x11, #20]
7:
    // ---- o_proj + 残差 ----
    ldr     x9, [x19, #(g_nheads-g_base)]
    ldr     x10, [x19, #(g_headdim-g_base)]
    mul     x9, x9, x10
    str     x9, [x19, #(g_s6-g_base)]
    ldr     x0, [x19, #(g_ao-g_base)]
    ldr     x1, [x19, #(g_xq-g_base)]
    ldr     x2, [x19, #(g_xs-g_base)]
    mov     x3, x9
    bl      kquant_x

    // o_proj = q_proj + (qdim + 2*kvdim)*stride
    ldr     x9, [x19, #(g_s6-g_base)]
    ldr     x10, [x19, #(g_s1-g_base)]
    add     x9, x9, x10
    add     x9, x9, x10
    ldr     x10, [x19, #(g_s7-g_base)]
    mul     x9, x9, x10
    ldr     x1, [x24]            // 占位（下面重算）
    mov     x9, x9
    // 重算 q_proj 指针
    mov     x1, x24
    lsl     x10, x25, #2
    add     x1, x24, x10
    ldr     x10, [x19, #(g_headdim-g_base)]
    lsl     x10, x10, #2
    add     x1, x1, x10
    add     x1, x1, x10
    lsl     x10, x25, #2
    add     x1, x1, x10
    add     x1, x1, #63
    and     x1, x1, #-64         // q_proj
    str     x1, [x19, #(g_s5-g_base)]
    // o_proj
    ldr     x9, [x19, #(g_s6-g_base)]
    ldr     x10, [x19, #(g_s1-g_base)]
    add     x9, x9, x10
    add     x9, x9, x10
    ldr     x10, [x19, #(g_s7-g_base)]
    mul     x9, x9, x10
    add     x1, x1, x9
    str     x1, [x19, #(g_s8-g_base)]      // o_proj

    ldr     x0, [x19, #(g_xn-g_base)]
    ldr     x2, [x19, #(g_dim-g_base)]
    ldr     x3, [x19, #(g_s6-g_base)]
    ldr     x4, [x19, #(g_xq-g_base)]
    ldr     x5, [x19, #(g_xs-g_base)]
    bl      kvec_gemv

    ldr     x0, [x19, #(g_x-g_base)]
    ldr     x1, [x19, #(g_xn-g_base)]
    mov     x9, x25
    mov     x10, #0
r1:
    cmp     x10, x9
    b.hs    r1d
    ldr     s0, [x0, x10, lsl #2]
    ldr     s1, [x1, x10, lsl #2]
    fadd    s0, s0, s1
    str     s0, [x0, x10, lsl #2]
    add     x10, x10, #1
    b       r1
r1d:

    // SNAP7: 残差后 x
    cbnz    x23, 6f
    cbnz    x21, 6f
    adrp    x11, g_dbg2
    add     x11, x11, :lo12:g_dbg2
    ldr     x10, [x19, #(g_x-g_base)]
    ldr     s0, [x10]
    str     s0, [x11, #64]
    ldr     s0, [x10, #4]
    str     s0, [x11, #68]
6:
    // ---- MLP ----
    ldr     x0, [x19, #(g_xn-g_base)]
    ldr     x1, [x19, #(g_x-g_base)]
    ldr     x2, [x19, #(g_s2-g_base)]      // post_norm
    mov     x3, x25
    ldr     s0, [x19, #(g_eps-g_base)]
    bl      krmsnorm

    ldr     x0, [x19, #(g_xn-g_base)]
    ldr     x1, [x19, #(g_xq-g_base)]
    ldr     x2, [x19, #(g_xs-g_base)]
    mov     x3, x25
    bl      kquant_x

    // gate_proj = o_proj + dim * o_stride
    // 注意：o_proj 的 K = nheads*hd = 2048，行宽 = 2048 + 128 = 2176，不是 dim+dim/16
    ldr     x1, [x19, #(g_s8-g_base)]
    ldr     x9, [x19, #(g_dim-g_base)]
    ldr     x10, [x19, #(g_s6-g_base)]      // qdim = 2048
    lsr     x11, x10, #3
    add     x10, x10, x11                    // o_stride = 2176
    mul     x9, x9, x10
    add     x1, x1, x9
    str     x1, [x19, #(g_s5-g_base)]      // gate_proj
    // SNAP6: gate_proj 相对层基址偏移（整数）
    cbnz    x23, 6f
    cbnz    x21, 6f
    sub     x12, x1, x24
    adrp    x11, g_dbg3
    add     x11, x11, :lo12:g_dbg3
    str     x12, [x11]
    // 顺便存 o_proj 偏移
    ldr     x13, [x19, #(g_s8-g_base)]
    sub     x13, x13, x24
    str     x13, [x11, #8]
    // 存 post_norm 相对偏移（g_s2）
    ldr     x14, [x19, #(g_s2-g_base)]
    sub     x14, x14, x24
    str     x14, [x11, #16]
6:
    ldr     x0, [x19, #(g_gate-g_base)]
    ldr     x2, [x19, #(g_hidden-g_base)]
    mov     x3, x25
    ldr     x4, [x19, #(g_xq-g_base)]
    ldr     x5, [x19, #(g_xs-g_base)]
    bl      kvec_gemv

    // SNAP5 gate(预 silu)
    cbnz    x23, 6f
    cbnz    x21, 6f
    adrp    x11, g_dbg2
    add     x11, x11, :lo12:g_dbg2
    ldr     x10, [x19, #(g_gate-g_base)]
    ldr     s0, [x10]
    str     s0, [x11, #48]
    ldr     s0, [x10, #4]
    str     s0, [x11, #52]
6:
    // up_proj = gate_proj + hidden*stride
    ldr     x1, [x19, #(g_s5-g_base)]
    ldr     x9, [x19, #(g_hidden-g_base)]
    ldr     x10, [x19, #(g_s7-g_base)]
    mul     x9, x9, x10
    add     x1, x1, x9
    str     x1, [x19, #(g_s5-g_base)]      // up_proj
    ldr     x0, [x19, #(g_up-g_base)]
    ldr     x2, [x19, #(g_hidden-g_base)]
    mov     x3, x25
    ldr     x4, [x19, #(g_xq-g_base)]
    ldr     x5, [x19, #(g_xs-g_base)]
    bl      kvec_gemv

    // SNAP9: up
    cbnz    x23, 6f
    cbnz    x21, 6f
    adrp    x11, g_dbg2
    add     x11, x11, :lo12:g_dbg2
    ldr     x10, [x19, #(g_up-g_base)]
    ldr     s0, [x10]
    str     s0, [x11, #80]
    ldr     s0, [x10, #4]
    str     s0, [x11, #84]
6:
    ldr     x0, [x19, #(g_gate-g_base)]
    ldr     x1, [x19, #(g_up-g_base)]
    ldr     x2, [x19, #(g_hidden-g_base)]
    bl      ksilu_mul

    // SNAP4 gate
    cbnz    x23, 7f
    cbnz    x21, 7f
    adrp    x11, g_dbg2
    add     x11, x11, :lo12:g_dbg2
    ldr     x10, [x19, #(g_gate-g_base)]
    ldr     s0, [x10]
    str     s0, [x11, #24]
    ldr     s0, [x10, #4]
    str     s0, [x11, #28]
7:
    ldr     x0, [x19, #(g_gate-g_base)]
    ldr     x1, [x19, #(g_xq-g_base)]
    ldr     x2, [x19, #(g_xs-g_base)]
    ldr     x3, [x19, #(g_hidden-g_base)]
    bl      kquant_x

    // down_proj = up_proj + hidden*stride
    ldr     x1, [x19, #(g_s5-g_base)]
    ldr     x9, [x19, #(g_hidden-g_base)]
    ldr     x10, [x19, #(g_s7-g_base)]
    mul     x9, x9, x10
    add     x1, x1, x9
    ldr     x0, [x19, #(g_xn-g_base)]
    ldr     x2, [x19, #(g_dim-g_base)]
    ldr     x3, [x19, #(g_hidden-g_base)]
    ldr     x4, [x19, #(g_xq-g_base)]
    ldr     x5, [x19, #(g_xs-g_base)]
    bl      kvec_gemv

    ldr     x0, [x19, #(g_x-g_base)]
    ldr     x1, [x19, #(g_xn-g_base)]
    mov     x9, x25
    mov     x10, #0
r2:
    cmp     x10, x9
    b.hs    r2d
    ldr     s0, [x0, x10, lsl #2]
    ldr     s1, [x1, x10, lsl #2]
    fadd    s0, s0, s1
    str     s0, [x0, x10, lsl #2]
    add     x10, x10, #1
    b       r2
r2d:

    add     x21, x21, #1
    b       L_loop

L_done:
    ldr     x0, [x19, #(g_xn-g_base)]
    ldr     x1, [x19, #(g_x-g_base)]
    ldr     x9, [x19, #(g_off_norm-g_base)]
    add     x2, x20, x9
    ldr     x3, [x19, #(g_dim-g_base)]
    ldr     s0, [x19, #(g_eps-g_base)]
    bl      krmsnorm

    ldr     x0, [x19, #(g_xn-g_base)]
    ldr     x1, [x19, #(g_xq-g_base)]
    ldr     x2, [x19, #(g_xs-g_base)]
    ldr     x3, [x19, #(g_dim-g_base)]
    bl      kquant_x

    ldr     x9, [x19, #(g_dim-g_base)]
    ldr     x10, [x19, #(g_off_emb-g_base)]
    add     x1, x20, x10
    ldr     x0, [x19, #(g_logits-g_base)]
    ldr     x2, [x19, #(g_vocab-g_base)]
    mov     x3, x9
    ldr     x4, [x19, #(g_xq-g_base)]
    ldr     x5, [x19, #(g_xs-g_base)]
    bl      kvec_gemv

    ldr     x25, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
