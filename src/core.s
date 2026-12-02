.set MAXSEQ, 1024
// NWORKERS: worker 线程数（总线程 = 1 + NWORKERS）
//   实测 PRoot 沙箱里 >0 会因自旋屏障退化而变慢；原生环境（APK）可试 1~3
.set NWORKERS, 0

// ============================================================================
// qwen3-arm64 — Qwen3-0.6B 推理引擎，100% 纯 ARM64 汇编
// 零 C、零 libc、零 Python、零 Java。只用 Linux syscall + NEON sdot。
// 权重：项目已有的 .asmbin v2（Q8_0 + fp16 block scales）
// 加速来源：原生执行，不经 QEMU 翻译
// ============================================================================

.section .bss
.balign 8
g_t0:       .skip 8
.balign 64
g_base:       .skip 8
g_ws:         .skip 8
g_dim:        .skip 8
g_hidden:     .skip 8
g_nlayers:    .skip 8
g_nheads:     .skip 8
g_nkv:        .skip 8
g_headdim:    .skip 8
g_vocab:      .skip 8
g_maxseq:     .skip 8
g_off_tok:    .skip 8
g_off_emb:    .skip 8
g_off_layers: .skip 8
g_stride:     .skip 8
g_off_norm:   .skip 8
g_htmask:     .skip 8
g_flags:      .skip 8
g_eps:        .skip 4
g_rope:       .skip 4
g_eos1:       .skip 8
g_eos2:       .skip 8
g_kvstride:   .skip 8
g_x:          .skip 8
g_xn:         .skip 8
g_xq:         .skip 8
g_xs:         .skip 8
g_q:          .skip 8
g_k:          .skip 8
g_v:          .skip 8
g_ao:         .skip 8
g_kc:         .skip 8
g_kcl:        .skip 8
g_vcl:        .skip 8
g_vc:         .skip 8
g_att:        .skip 8
g_logits:     .skip 8
g_gate:       .skip 8
g_up:         .skip 8
g_cos:        .skip 8
g_sin:        .skip 8
g_invfreq:    .skip 8
g_toks:       .skip 8
g_txt:        .skip 8

hexbuf:       .skip 32
decbuf:       .skip 40
tmp_stat:     .skip 256

.balign 64
g_nthr:       .skip 64
g_filesize:   .skip 64
g_maxgen:     .skip 64
g_think:      .skip 64
g_ts:         .skip 64
g_ts2:        .skip 64
g_wssize:     .skip 64
g_seq:        .skip 64
g_done:       .skip 64
g_tidctr:     .skip 64
g_jy:         .skip 64

.section .rodata
msg_usage:  .asciz "用法: qwen3-arm64 <model.asmbin> [prompt]\n"
msg_load:   .asciz "加载: "
msg_ok:     .asciz "就绪\n"
msg_beam:   .asciz "\n--- 回答 ---\n"
msg_stat:   .asciz "\n\n["
msg_fwd:    .asciz "\n[单次前向 "
msg_nl2:    .asciz " ns]\n"
.balign 4
msg_tps:    .asciz " tok in "
msg_ms:     .asciz " ms = "
msg_tps2:   .asciz " tok/s, 原生 ARM64]\n"
msg_el:     .asciz "\n[耗时 "
msg_el2:    .asciz " ms, "
msg_tps3:   .asciz "\n[实际 "
msg_tps4:   .asciz " tok/s]\n"
msg_nl:     .asciz "\n"
msg_eopen:  .asciz "错误: 打不开文件\n"
msg_emap:   .asciz "错误: mmap 失败\n"
msg_emagic: .asciz "错误: magic 不是 ASML\n"
msg_ews:    .asciz "错误: 工作区分配失败\n"
msg_efp16:  .asciz "错误: fp16 scale 格式，本引擎只支持 fp32\n"
.balign 4
msg_ehdr:   .asciz "错误: .asmbin 头部字段非法（维度为0/未对齐/段越界）\n"
.balign 4
msg_tk:     .asciz "tokenizer: "
msg_pos:    .asciz "prompt tokens: "

.text
.global _start

// ============================================================================
// I/O
// ============================================================================
print:
    mov     x2, x1
    mov     x1, x0
    mov     x0, #1
    mov     x8, #64
    svc     #0
    ret

printz:
    mov     x1, x0
    mov     x2, #0
1:  ldrb    w3, [x1, x2]
    cbz     w3, 2f
    add     x2, x2, #1
    b       1b
2:  mov     x0, #1
    mov     x8, #64
    svc     #0
    ret

putdec:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    adrp    x1, decbuf
    add     x1, x1, :lo12:decbuf
    add     x1, x1, #31
    mov     x2, #0
    mov     x4, #10
    mov     x19, x0
    cbz     x19, 5f
3:  udiv    x3, x19, x4
    msub    x5, x3, x4, x19
    add     w5, w5, #'0'
    strb    w5, [x1, #-1]!
    add     x2, x2, #1
    mov     x19, x3
    cbnz    x19, 3b
    b       6f
5:  mov     w5, #'0'
    strb    w5, [x1, #-1]!
    mov     x2, #1
6:  mov     x0, x1
    mov     x1, x2
    bl      print
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

puthex:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x0
    adrp    x1, hexbuf
    add     x1, x1, :lo12:hexbuf
    mov     x2, #8
7:  lsr     x3, x19, #28
    and     x3, x3, #0xf
    cmp     x3, #9
    b.hi    8f
    add     w3, w3, #'0'
    b       9f
8:  add     w3, w3, #('a'-10)
9:  strb    w3, [x1], #1
    lsl     x19, x19, #4
    subs    x2, x2, #1
    b.ne    7b
    adrp    x0, hexbuf
    add     x0, x0, :lo12:hexbuf
    mov     x1, #8
    bl      print
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ============================================================================
// kexpf: s0 = exp(s0)
// ============================================================================
kexpf:
    ldr     w9, =0xC2AE0000      // -87.0
    fmov    s18, w9
    fmaxnm  s0, s0, s18            // NaN 安全版
    ldr     w9, =0x42AE0000      // 87.0
    fmov    s18, w9
    fminnm  s0, s0, s18            // NaN 安全版
    ldr     w9, =0x3FB8AA3B
    fmov    s1, w9
    fmul    s1, s0, s1
    frintn  s1, s1
    fcvtzs  w10, s1
    ldr     w9, =0x3F317218
    fmov    s2, w9
    fmul    s2, s1, s2
    fsub    s2, s0, s2
    ldr     w9, =0x3C088889
    fmov    s3, w9
    ldr     w9, =0x3D2AAAAB
    fmov    s4, w9
    fmadd   s3, s3, s2, s4
    ldr     w9, =0x3E2AAAAB
    fmov    s4, w9
    fmadd   s3, s3, s2, s4
    ldr     w9, =0x3F000000
    fmov    s4, w9
    fmadd   s3, s3, s2, s4
    mov     w9, #0x3F800000
    fmov    s4, w9
    fmadd   s3, s3, s2, s4
    fmadd   s3, s2, s3, s4
    add     w11, w10, #127
    lsl     w11, w11, #23
    fmov    s5, w11
    fmul    s0, s3, s5
    ret

// ============================================================================
// kvec_gemv: y[n] = sum_k W[n][k]*x[k]   (Q8_0, fp16 scales)
//   x0=y, x1=W, x2=n_rows, x3=K, x4=xq, x5=xs
// ============================================================================
// ---------------------------------------------------------------------------
// gemv_rows: 计算行 [r0, r1)
//   x0=y, x1=W, x2=K, x3=xq, x4=xs, x5=r0, x6=r1
// ---------------------------------------------------------------------------
gemv_rows:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x22, x2
    mov     x23, x3
    mov     x24, x4
    mov     x27, x5
    mov     x21, x6
    lsr     x25, x22, #3
    add     x25, x22, x25
    lsr     x26, x22, #5
1:  cmp     x27, x21
    b.hs    9f
    mul     x9, x27, x25
    add     x9, x20, x9
    add     x10, x9, x22
    fmov    s0, wzr
    mov     x11, #0
    mov     x12, x9
    mov     x13, x23
    // 4 条独立链：每次处理 4 个 block，各自用独立的 int/fp32 累加器
    movi    v6.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    mov     x11, #0
4:  sub     x0, x26, x11
    cmp     x0, #4
    b.lo    5f
    movi    v5.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    ldp     q1, q3, [x12], #32
    ldp     q2, q4, [x13], #32
    sdot    v5.4s, v1.16b, v2.16b
    sdot    v5.4s, v3.16b, v4.16b
    ldp     q1, q3, [x12], #32
    ldp     q2, q4, [x13], #32
    sdot    v16.4s, v1.16b, v2.16b
    sdot    v16.4s, v3.16b, v4.16b
    ldp     q1, q3, [x12], #32
    ldp     q2, q4, [x13], #32
    sdot    v17.4s, v1.16b, v2.16b
    sdot    v17.4s, v3.16b, v4.16b
    ldp     q1, q3, [x12], #32
    ldp     q2, q4, [x13], #32
    sdot    v18.4s, v1.16b, v2.16b
    sdot    v18.4s, v3.16b, v4.16b
    // 一次加载 4 个权重 scale 和 4 个激活 scale，向量相乘得到 4 个组合 scale
    ld1     {v25.4s}, [x10], #16      // ws[i..i+3]
    add     x0, x24, x11, lsl #2
    ld1     {v24.4s}, [x0]            // xs[i..i+3]
    fmul    v26.4s, v24.4s, v25.4s    // 4 个组合 scale
    scvtf   v5.4s, v5.4s
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    // 向量按元素乘加：省掉 4 条 dup
    fmla    v6.4s, v5.4s, v26.s[0]
    fmla    v19.4s, v16.4s, v26.s[1]
    fmla    v20.4s, v17.4s, v26.s[2]
    fmla    v21.4s, v18.4s, v26.s[3]
    add     x11, x11, #4
    b       4b
5:  cmp     x11, x26
    b.hs    3f
    movi    v5.4s, #0
    ldp     q1, q3, [x12], #32
    ldp     q2, q4, [x13], #32
    sdot    v5.4s, v1.16b, v2.16b
    sdot    v5.4s, v3.16b, v4.16b
    ldr     s22, [x10], #4
    ldr     s23, [x24, x11, lsl #2]
    fmul    s22, s22, s23
    scvtf   v5.4s, v5.4s
    dup     v7.4s, v22.s[0]
    fmla    v6.4s, v5.4s, v7.4s
    add     x11, x11, #1
    b       5b
3:  fadd    v6.4s, v6.4s, v19.4s
    fadd    v6.4s, v6.4s, v20.4s
    fadd    v6.4s, v6.4s, v21.4s
    faddp   v6.4s, v6.4s, v6.4s
    faddp   v6.4s, v6.4s, v6.4s
    str     s6, [x19, x27, lsl #2]
    add     x27, x27, #1
    b       1b
9:  ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret

// ---------------------------------------------------------------------------
// kvec_gemv: 分发到 4 个线程，按行切分
//   x0=y, x1=W, x2=n_rows, x3=K, x4=xq, x5=xs
// ---------------------------------------------------------------------------
kvec_gemv:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    adrp    x19, g_nthr
    add     x19, x19, :lo12:g_nthr
    ldr     x9, [x19]
    cmp     x9, #2
    b.lo    gemv_serial

    // 发布任务
    adrp    x10, g_jy
    add     x10, x10, :lo12:g_jy
    str     x0, [x10]
    str     x1, [x10, #8]
    str     x2, [x10, #16]
    str     x3, [x10, #24]
    str     x4, [x10, #32]
    str     x5, [x10, #40]
    // seg = ceil(n_rows / nthr)，让每个线程分到接近相等的行数
    adrp    x11, g_nthr
    add     x11, x11, :lo12:g_nthr
    ldr     x11, [x11]
    add     x12, x2, x11
    sub     x12, x12, #1
    udiv    x12, x12, x11
    str     x12, [x10, #48]        // g_jy[48] = seg
    adrp    x10, g_done
    add     x10, x10, :lo12:g_done
    str     xzr, [x10]
    dmb     ish
    adrp    x10, g_seq
    add     x10, x10, :lo12:g_seq
    ldr     x11, [x10]
    add     x11, x11, #1
    stlr    x11, [x10]             // release 发布任务
    sev
    // 主线程算第 0 段
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x24, x5
    adrp    x9, g_jy
    add     x9, x9, :lo12:g_jy
    ldr     x6, [x9, #48]        // seg
    cmp     x6, x21
    b.ls    mt_r1ok
    mov     x6, x21              // seg 超过总行数就截断
mt_r1ok:
    mov     x5, #0               // r0 = 0
    mov     x0, x19
    mov     x1, x20
    mov     x2, x22
    mov     x3, x23
    mov     x4, x24
    bl      gemv_rows
    // 主线程也算一个完成
    adrp    x9, g_done
    add     x9, x9, :lo12:g_done
2:  ldaxr   x11, [x9]
    add     x12, x11, #1
    stlxr   w13, x12, [x9]
    cbnz    w13, 2b
    // 等 worker
    adrp    x9, g_done
    add     x9, x9, :lo12:g_done
    adrp    x10, g_nthr
    add     x10, x10, :lo12:g_nthr
    ldr     x10, [x10]
1:  ldar    x11, [x9]            // acquire：确保看到 worker 写的 y
    cmp     x11, x10
    b.lo    1b
    dmb     ishld
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

gemv_serial:
    // 入参：x0=y x1=W x2=n_rows x3=K x4=xq x5=xs
    mov     x6, x2
    mov     x2, x3
    mov     x3, x4
    mov     x4, x5
    mov     x5, #0
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    b       gemv_rows

// ---------------------------------------------------------------------------
// worker_loop: 工作线程主体（tid 在 g_myid 里按原子分配）
// ---------------------------------------------------------------------------
worker_entry:
    adrp    x9, g_tidctr
    add     x9, x9, :lo12:g_tidctr
we_retry:
    ldaxr   x10, [x9]
    add     x11, x10, #1
    stlxr   w12, x11, [x9]
    cbnz    w12, we_retry
    mov     x19, x10               // my tid (1..3)
    mov     x20, #0
we_spin:
    adrp    x9, g_seq
    add     x9, x9, :lo12:g_seq
    ldr     x10, [x9]
    cmp     x10, x20
    b.ne    we_work
    wfe
    b       we_spin
we_work:
    dmb     ish
    mov     x20, x10
    // 从共享区取任务
    adrp    x9, g_jy
    add     x9, x9, :lo12:g_jy
    ldr     x0, [x9]
    ldr     x1, [x9, #8]
    ldr     x21, [x9, #16]         // n_rows
    ldr     x22, [x9, #24]         // K
    ldr     x3, [x9, #32]          // xq
    ldr     x4, [x9, #40]          // xs
    // 我的行段：[tid*seg, min((tid+1)*seg, n_rows))
    ldr     x23, [x9, #48]         // seg
    mul     x5, x23, x19           // r0 = tid*seg
    add     x6, x5, x23            // r1 = r0 + seg
    cmp     x6, x21
    b.ls    we_go
    mov     x6, x21                // 截断到总行数
we_go:
    mov     x5, x23
    mov     x2, x22
    bl      gemv_rows
    // 完成计数
    adrp    x9, g_done
    add     x9, x9, :lo12:g_done
we_cnt:
    ldaxr   x10, [x9]
    add     x11, x10, #1
    stlxr   w12, x11, [x9]
    cbnz    w12, we_cnt
    sev
    b       we_spin


// ============================================================================
// kquant_x: f32 → Q8_0
//   x0=src, x1=dst_q, x2=dst_s, x3=K
// ============================================================================
kquant_x:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    lsr     x22, x3, #5
    mov     x23, #0
1:  cmp     x23, x22
    b.hs    9f
    lsl     x4, x23, #5
    add     x4, x19, x4, lsl #2
    fmov    s0, wzr
    mov     x5, #0
2:  cmp     x5, #32
    b.hs    3f
    ldr     s1, [x4, x5, lsl #2]
    fabs    s1, s1
    fmaxnm  s0, s0, s1
    add     x5, x5, #1
    b       2b
3:  ldr     w6, =0x42FE0000     // 127.0f
    fmov    s3, w6
    fdiv    s2, s0, s3
    fmov    s4, wzr
    fcmpe   s2, s4
    b.ne    4f
    mov     w6, #0x3F800000
    fmov    s2, w6
4:  str     s2, [x21, x23, lsl #2]
    mov     w6, #0x3F800000
    fmov    s3, w6
    fdiv    s3, s3, s2
    mov     x5, #0
    // 向量化：每次 8 个元素，精确等价于标量版的「乘 → 取整 → 截断 → 夹到 ±127」
    dup     v20.4s, v3.s[0]        // inv_scale
    mov     w9, #127
    dup     v21.4s, w9             // +127
    mov     w9, #-127
    dup     v22.4s, w9             // -127
    lsl     x8, x23, #5            // 本 block 在输出里的起始偏移
    mov     x5, #0
5:  cmp     x5, #32
    b.hs    8f
    add     x12, x4, x5, lsl #2         // &x[x5]
    ldr     q1, [x12]                  // 元素 x5..x5+3
    ldr     q2, [x12, #16]             // 元素 x5+4..x5+7
    fmul    v1.4s, v1.4s, v20.4s
    fmul    v2.4s, v2.4s, v20.4s
    frinti  v1.4s, v1.4s
    frinti  v2.4s, v2.4s
    fcvtzs  v1.4s, v1.4s
    fcvtzs  v2.4s, v2.4s
    smax    v1.4s, v1.4s, v22.4s
    smax    v2.4s, v2.4s, v22.4s
    smin    v1.4s, v1.4s, v21.4s
    smin    v2.4s, v2.4s, v21.4s
    sqxtn   v3.4h, v1.4s               // 32→16
    sqxtn2  v3.8h, v2.4s
    sqxtn   v4.8b, v3.8h               // 16→8
    add     x13, x20, x8
    add     x13, x13, x5
    str     d4, [x13]                  // 存 8 个 int8
    add     x5, x5, #8
    b       5b
8:  add     x23, x23, #1
    b       1b
9:  ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ============================================================================
// krmsnorm: out = x / sqrt(mean(x²)+eps) * w
//   x0=out, x1=x, x2=w, x3=n, s0=eps
// ============================================================================
krmsnorm:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    fmov    s19, s0
    fmov    s0, wzr
    mov     x9, #0
1:  cmp     x9, x22
    b.hs    2f
    ldr     s1, [x20, x9, lsl #2]
    fmadd   s0, s1, s1, s0
    add     x9, x9, #1
    b       1b
2:  scvtf   s1, x22
    fdiv    s0, s0, s1
    fadd    s0, s0, s19
    fsqrt   s0, s0
    mov     w9, #0x3F800000
    fmov    s2, w9
    fdiv    s0, s2, s0
    mov     x9, #0
3:  cmp     x9, x22
    b.hs    4f
    ldr     s1, [x20, x9, lsl #2]
    fmul    s1, s1, s0
    ldr     s2, [x21, x9, lsl #2]
    fmul    s1, s1, s2
    str     s1, [x19, x9, lsl #2]
    add     x9, x9, #1
    b       3b
4:  ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ============================================================================
// ksilu_mul: gate = silu(gate)*up
// ============================================================================
ksilu_mul:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
1:  cbz     x21, 2f
    ldr     s0, [x19]
    fneg    s0, s0
    bl      kexpf
    mov     w9, #0x3F800000
    fmov    s1, w9
    fadd    s0, s0, s1
    ldr     s2, [x19]
    fdiv    s0, s2, s0
    ldr     s3, [x20]
    fmul    s0, s0, s3
    str     s0, [x19]
    add     x19, x19, #4
    add     x20, x20, #4
    sub     x21, x21, #1
    b       1b
2:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ============================================================================
// ksoftmax: x0=arr, x1=n
// ============================================================================
ksoftmax:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    ldr     s16, [x19]
    mov     x9, #1
1:  cmp     x9, x20
    b.hs    2f
    ldr     s0, [x19, x9, lsl #2]
    fmaxnm  s16, s16, s0
    add     x9, x9, #1
    b       1b
2:  fmov    s17, wzr
    mov     x21, #0
3:  cmp     x21, x20
    b.hs    4f
    ldr     s0, [x19, x21, lsl #2]
    fsub    s0, s0, s16
    bl      kexpf
    str     s0, [x19, x21, lsl #2]
    fadd    s17, s17, s0
    add     x21, x21, #1
    b       3b
4:  mov     w9, #0x3F800000
    fmov    s18, w9
    fdiv    s18, s18, s17
    mov     x21, #0
5:  cmp     x21, x20
    b.hs    6f
    ldr     s0, [x19, x21, lsl #2]
    fmul    s0, s0, s18
    str     s0, [x19, x21, lsl #2]
    add     x21, x21, #1
    b       5b
6:  ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ============================================================================
// kdequant_row: Q8_0 行 → f32
//   x0=dst, x1=rowptr, x2=K
// ============================================================================
kdequant_row:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    lsr     x4, x2, #5
    add     x5, x20, x2
    mov     x9, #0
1:  cmp     x9, x4
    b.hs    2f
    ldr     s1, [x5, x9, lsl #2]
    lsl     x10, x9, #5
    mov     x11, #0
3:  cmp     x11, #32
    b.hs    4f
    add     x12, x10, x11
    ldrsb   w13, [x20, x12]
    scvtf   s2, w13
    fmul    s2, s2, s1
    str     s2, [x19, x12, lsl #2]
    add     x11, x11, #1
    b       3b
4:  add     x9, x9, #1
    b       1b
2:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ============================================================================
// krope: NeoX split-half RoPE
//   x0=vec, x1=cos, x2=sin, x3=n_heads, x4=head_dim
// ============================================================================
krope:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    lsr     x9, x23, #1
1:  cbz     x22, 9f
    mov     x10, #0
    // 向量化主体：每次 4 个元素对
    lsr     x12, x9, #2          // 4 元素块的个数
    mov     x13, x19             // 指向 x[i]
    add     x14, x19, x9, lsl #2 // 指向 x[i+half]
    mov     x15, x20
    mov     x16, x21
    mov     x17, #0
5:  cmp     x17, x12
    b.hs    6f
    ldr     q0, [x13]
    ldr     q1, [x14]
    ldr     q2, [x15], #16
    ldr     q3, [x16], #16
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s   // out_lo = x*cos - xh*sin
    fmul    v5.4s, v0.4s, v3.4s
    fmla    v5.4s, v1.4s, v2.4s   // out_hi = x*sin + xh*cos
    str     q4, [x13], #16
    str     q5, [x14], #16
    add     x17, x17, #1
    b       5b
6:  // 尾部（half 不是 4 的倍数时）
    lsl     x10, x12, #2
2:  cmp     x10, x9
    b.hs    3f
    ldr     s0, [x19, x10, lsl #2]
    add     x11, x10, x9
    ldr     s1, [x19, x11, lsl #2]
    ldr     s2, [x20, x10, lsl #2]
    ldr     s3, [x21, x10, lsl #2]
    fmul    s4, s0, s2
    fmul    s5, s1, s3
    fsub    s4, s4, s5
    fmul    s6, s0, s3
    fmul    s7, s1, s2
    fadd    s6, s6, s7
    str     s4, [x19, x10, lsl #2]
    str     s6, [x19, x11, lsl #2]
    add     x10, x10, #1
    b       2b
3:  lsl     x11, x23, #2
    add     x19, x19, x11
    sub     x22, x22, #1
    b       1b
9:  ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ============================================================================
// kattn: 单头注意力
//   x0=out, x1=q, x2=kc, x3=vc, x4=pos, x5=kv_stride, x6=hd, x7=kvhead
// ============================================================================
kattn:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x24, x5
    mov     x25, x6
    mov     x26, x7
    adrp    x9, g_att
    add     x9, x9, :lo12:g_att
    ldr     x27, [x9]
    scvtf   s0, x25
    fsqrt   s0, s0
    mov     w9, #0x3F800000
    fmov    s1, w9
    fdiv    s20, s1, s0
    mov     x9, #0
1:  cmp     x9, x23
    b.hi    2f
    mul     x10, x9, x24
    mul     x12, x26, x25
    add     x10, x10, x12
    add     x10, x21, x10, lsl #2
    movi    v0.4s, #0
    mov     x11, #0
    mov     x12, x20
    mov     x13, x10
3:  ldr     q1, [x12], #16
    ldr     q2, [x13], #16
    fmla    v0.4s, v1.4s, v2.4s
    add     x11, x11, #4
    cmp     x11, x25
    b.lo    3b
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    fmul    s0, s0, s20
    str     s0, [x27, x9, lsl #2]
    add     x9, x9, #1
    b       1b
2:  mov     x0, x27
    add     x1, x23, #1
    bl      ksoftmax
    movi    v0.4s, #0
    mov     x9, #0
    mov     x12, x19
5:  str     q0, [x12], #16
    add     x9, x9, #4
    cmp     x9, x25
    b.lo    5b
6:  mov     x9, #0
7:  cmp     x9, x23
    b.hi    9f
    ldr     s0, [x27, x9, lsl #2]
    mul     x10, x9, x24
    mul     x12, x26, x25
    add     x10, x10, x12
    add     x10, x22, x10, lsl #2
    dup     v1.4s, v0.s[0]
    mov     x11, #0
    mov     x12, x10
    mov     x13, x19
8:  ldr     q2, [x12], #16
    ldr     q3, [x13]
    fmla    v3.4s, v1.4s, v2.4s
    str     q3, [x13], #16
    add     x11, x11, #4
    cmp     x11, x25
    b.lo    8b
10: add     x9, x9, #1
    b       7b
9:  ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret
