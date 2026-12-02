.set MAXGEN, 400

// ============================================================================
// main.s — 入口：加载、编码 prompt、prefill、贪心生成
// ============================================================================

// argmax: x0=arr, x1=n → x0 = 下标
argmax:
    cbz     x1, 2f               // 长度 0：直接返回 0（防御）
    ldr     w9, =0xFF800000      // -Inf 作为初始最大值
    fmov    s0, w9
    mov     x9, #0
    mov     x10, #0
1:  cmp     x9, x1
    b.hs    2f
    ldr     s1, [x0, x9, lsl #2]
    fcmpe   s1, s0
    b.le    3f
    fmov    s0, s1
    mov     x10, x9
3:  add     x9, x9, #1
    b       1b
2:  mov     x0, x10
    ret

// 把常量追加到 token 缓冲：x0=cursor, x1=value → x0 = 新 cursor
push_tok:
    str     w1, [x0]
    add     x0, x0, #4
    ret

_start:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    str     x25, [sp, #64]

    ldr     x0, [sp, #80+8*2+8]   // 错误：argc 在原始 sp。改用 x29 偏移
    // 重新取：_start 时 sp 指向 argc，但我们压了栈。用 x29 + 80 = 原始 sp
    add     x9, x29, #80
    ldr     x0, [x9]              // argc
    cmp     x0, #2
    b.lt    usage
    ldr     x21, [x9, #16]        // argv[1] = 模型路径
    // prompt
    cmp     x0, #3
    b.lt    def_prompt
    ldr     x22, [x9, #24]        // argv[2] = prompt
    b       have_prompt
def_prompt:
    adrp    x22, def_prompt_str
    add     x22, x22, :lo12:def_prompt_str
have_prompt:
    // 可选 argv[3] = maxgen
    add     x9, x29, #80
    ldr     x0, [x9]              // argc
    ldr     x10, =MAXGEN
    cmp     x0, #4
    b.lt    1f
    ldr     x11, [x9, #32]        // argv[3]
    mov     x12, xzr
    mov     w13, #10
2:  ldrb    w14, [x11], #1
    cbz     w14, 3f
    sub     w14, w14, #'0'
    cmp     w14, #9
    b.hi    3f
    mul     x12, x12, x13
    add     x12, x12, x14
    b       2b
3:  cbz     x12, 1f
    mov     x10, x12
1:  adrp    x9, g_maxgen
    add     x9, x9, :lo12:g_maxgen
    str     x10, [x9]

    // 可选 argv[4] = think（1 = 思考模式，不追加「不思考」token）
    mov     x15, #0
    add     x9, x29, #80
    ldr     x0, [x9]
    cmp     x0, #5
    b.lt    21f
    ldr     x11, [x9, #40]
    ldrb    w14, [x11]
    cmp     w14, #'1'
    b.ne    21f
    mov     x15, #1
21: adrp    x9, g_think
    add     x9, x9, :lo12:g_think
    str     x15, [x9]

    // prompt 长度
    mov     x23, #0
1:  ldrb    w9, [x22, x23]
    cbz     w9, 2f
    add     x23, x23, #1
    b       1b
2:
    // ---- 打开模型 ----
    mov     x0, #-100
    mov     x1, x21
    mov     x2, #0
    mov     x3, #0
    mov     x8, #56
    svc     #0
    cmp     x0, #0
    b.lt    err_open
    mov     x19, x0

    // fstat 拿大小
    sub     sp, sp, #256
    mov     x0, x19
    mov     x1, sp
    mov     x8, #80
    svc     #0
    ldr     x20, [sp, #48]
    add     sp, sp, #256

    // 存真实文件大小，供 kload 校验用
    adrp    x9, g_filesize
    add     x9, x9, :lo12:g_filesize
    str     x20, [x9]
    // mmap
    mov     x0, #0
    mov     x1, x20
    mov     x2, #1
    mov     x3, #2
    mov     x4, x19
    mov     x5, #0
    mov     x8, #222
    svc     #0
    cmp     x0, #0
    b.lt    err_map
    adrp    x9, g_base
    add     x9, x9, :lo12:g_base
    str     x0, [x9]

    // 校验 magic
    ldr     w10, [x0]
    ldr     w11, =0x4c4d5341
    cmp     w10, w11
    b.ne    err_magic

    // ---- 加载 ----
    adrp    x0, msg_load
    add     x0, x0, :lo12:msg_load
    bl      printz
    mov     x0, x20
    bl      putdec
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      printz
    bl      kload
    bl      mkA
    bl      spawn_workers

    // ---- 构造 chat token ----
    adrp    x19, g_base
    add     x19, x19, :lo12:g_base
    ldr     x9, [x19, #(g_vocab-g_base)]
    ldr     x10, =293
    cmp     x9, x10                // vocab 必须 >= 293（特殊 token 区）
    b.hs    vocab_ok
    mov     x0, #9
    mov     x8, #93
    svc     #0
vocab_ok:
    ldr     x24, [x19, #(g_toks-g_base)]   // 缓冲

    // <|im_start|> = 151644
    mov     x0, x24
    ldr     x9, [x19, #(g_vocab-g_base)]
    ldr     x1, =151644
    bl      push_tok
    mov     x25, x0
    // "user\n" + prompt  → 直接拼进一个临时区（用 g_txt）
    ldr     x9, [x19, #(g_txt-g_base)]
    // 写 "user\n"
    mov     w10, #'u'
    strb    w10, [x9]
    mov     w10, #'s'
    strb    w10, [x9, #1]
    mov     w10, #'e'
    strb    w10, [x9, #2]
    mov     w10, #'r'
    strb    w10, [x9, #3]
    mov     w10, #10
    strb    w10, [x9, #4]
    // 追加 prompt —— 先检查长度，防写爆 g_txt(64KB)
    ldr     x9, =32768
    cmp     x23, x9
    b.ls    cp_ok
    mov     x23, x9                // 超长则截断，避免越界
cp_ok:
    ldr     x9, [x19, #(g_txt-g_base)]
    mov     x11, #0
cp1:
    cmp     x11, x23
    b.hs    cp1d
    ldrb    w10, [x22, x11]
    add     x12, x9, #5
    strb    w10, [x12, x11]
    add     x11, x11, #1
    b       cp1
cp1d:
    add     x11, x23, #5
    // 编码
    mov     x0, x9
    mov     x1, x11
    mov     x2, x25
    mov     x3, #2048
    bl      tok_encode
    lsl     x9, x0, #2
    add     x25, x25, x9
    mov     x20, x0               // n_prompt_text

    // <|im_end|> = 151645
    mov     x0, x25
    ldr     x9, [x19, #(g_vocab-g_base)]
    ldr     x1, =151645
    bl      push_tok
    mov     x25, x0
    // "\n"
    ldr     x9, [x19, #(g_txt-g_base)]
    mov     w10, #10
    strb    w10, [x9]
    mov     x0, x9
    mov     x1, #1
    mov     x2, x25
    mov     x3, #8
    bl      tok_encode
    lsl     x9, x0, #2
    add     x25, x25, x9
    // <|im_start|>
    mov     x0, x25
    ldr     x9, [x19, #(g_vocab-g_base)]
    ldr     x1, =151644
    bl      push_tok
    mov     x25, x0
    // "assistant\n"
    ldr     x9, [x19, #(g_txt-g_base)]
    // 逐个写更简单
    mov     w10, #'a'
    strb    w10, [x9]
    mov     w10, #'s'
    strb    w10, [x9, #1]
    mov     w10, #'s'
    strb    w10, [x9, #2]
    mov     w10, #'i'
    strb    w10, [x9, #3]
    mov     w10, #'s'
    strb    w10, [x9, #4]
    mov     w10, #'t'
    strb    w10, [x9, #5]
    mov     w10, #'a'
    strb    w10, [x9, #6]
    mov     w10, #'n'
    strb    w10, [x9, #7]
    mov     w10, #'t'
    strb    w10, [x9, #8]
    mov     w10, #10
    strb    w10, [x9, #9]
    mov     x0, x9
    mov     x1, #10
    mov     x2, x25
    mov     x3, #8
    bl      tok_encode
    lsl     x9, x0, #2
    add     x25, x25, x9

    // 非思考模式：直接在 assistant\n 后追加 "\n\n"（Qwen3 官方模板如此）
    adrp    x9, g_think
    add     x9, x9, :lo12:g_think
    ldr     x9, [x9]
    cbnz    x9, 31f
    ldr     x9, [x19, #(g_txt-g_base)]
    mov     w10, #10
    strb    w10, [x9]
    strb    w10, [x9, #1]
    mov     x0, x9
    mov     x1, #2
    mov     x2, x25
    mov     x3, #8
    bl      tok_encode
    lsl     x9, x0, #2
    add     x25, x25, x9

31:
    // 总 token 数
    ldr     x9, [x19, #(g_toks-g_base)]
    sub     x26, x25, x9
    lsr     x26, x26, #2          // n_tokens
    adrp    x0, msg_pos
    add     x0, x0, :lo12:msg_pos
    bl      printz
    mov     x0, x26
    bl      putdec
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      printz

    bl      mkB
    // ---- 计时起点：clock_gettime(CLOCK_MONOTONIC)，结果存 g_t0（x28 会被前向覆盖）----
    sub     sp, sp, #32
    mov     x0, #1
    mov     x1, sp
    mov     x8, #113
    svc     #0
    ldr     x9, [sp]
    ldr     x10, =1000000000
    mul     x9, x9, x10
    ldr     x10, [sp, #8]
    add     x9, x9, x10
    add     sp, sp, #32
    ldr     x10, =g_t0
    str     x9, [x10]
    // ---- prefill ----
    mov     x27, #0
pf_lp:
    cmp     x27, x26
    b.hs    pf_done
    ldr     x9, [x19, #(g_maxseq-g_base)]
    cmp     x27, x9                // pos >= maxseq 就停（防写爆 KV cache）
    b.hs    pf_done
    ldr     x9, [x19, #(g_toks-g_base)]
    ldr     w0, [x9, x27, lsl #2]
    mov     x1, x27
    bl      kforward
    add     x27, x27, #1
    b       pf_lp
pf_done:

    bl      mkC
    adrp    x0, msg_beam
    add     x0, x0, :lo12:msg_beam
    bl      printz

    // ---- 生成 ----
    mov     x27, #0               // 已生成数
gen_lp:
    adrp    x9, g_maxgen
    add     x9, x9, :lo12:g_maxgen
    ldr     x9, [x9]
    cmp     x27, x9
    b.hs    gen_done
    // 采样（贪心）
    ldr     x0, [x19, #(g_logits-g_base)]
    ldr     x1, [x19, #(g_vocab-g_base)]
    bl      argmax
    mov     x24, x0               // token id
    // EOS？
    ldr     x9, [x19, #(g_eos1-g_base)]
    cmp     x24, x9
    b.eq    gen_done
    ldr     x9, [x19, #(g_eos2-g_base)]
    cmp     x24, x9
    b.eq    gen_done
    mov     x0, x24
    bl      tok_write
    // 下一轮
    add     x9, x26, x27          // pos
    ldr     x10, [x19, #(g_maxseq-g_base)]
    cmp     x9, x10                // pos >= maxseq 就停
    b.hs    gen_done
    mov     x0, x24
    mov     x1, x9
    bl      kforward
    add     x27, x27, #1
    b       gen_lp
gen_done:
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      printz
    adrp    x0, msg_stat
    add     x0, x0, :lo12:msg_stat
    bl      printz
    mov     x0, x27
    bl      putdec
    adrp    x0, msg_tps2
    add     x0, x0, :lo12:msg_tps2
    bl      printz
    // ---- 实际耗时与 tok/s：t0 在 x28 ----
    sub     sp, sp, #32
    mov     x0, #1
    mov     x1, sp
    mov     x8, #113
    svc     #0
    ldr     x9, [sp]
    ldr     x10, =1000000000
    ldr     x11, =1000000
    mul     x9, x9, x10
    mov     x12, xzr
    mov     x12, x9
    ldr     x10, [sp, #8]
    add     x9, x12, x10
    add     sp, sp, #32
    ldr     x12, =g_t0
    ldr     x12, [x12]
    sub     x9, x9, x12            // 经过的纳秒
    cbz     x9, tps_done
    // ms = ns / 1000000
    udiv    x10, x9, x11
    adrp    x0, msg_el
    add     x0, x0, :lo12:msg_el
    bl      printz
    mov     x0, x10
    bl      putdec
    adrp    x0, msg_el2
    add     x0, x0, :lo12:msg_el2
    bl      printz
    // tok/s = gen * 1000 / ms  （整数，先除后乘防溢出）
    mov     x11, #1000
    mul     x12, x27, x11
    cbz     x10, tps_done
    udiv    x12, x12, x10
    adrp    x0, msg_tps3
    add     x0, x0, :lo12:msg_tps3
    bl      printz
    mov     x0, x12
    bl      putdec
    adrp    x0, msg_tps4
    add     x0, x0, :lo12:msg_tps4
    bl      printz
tps_done:

    mov     x0, #0
    mov     x8, #93
    svc     #0

usage:
    adrp    x0, msg_usage
    add     x0, x0, :lo12:msg_usage
    bl      printz
    mov     x0, #2
    mov     x8, #93
    svc     #0
err_open:
    adrp    x0, msg_eopen
    add     x0, x0, :lo12:msg_eopen
    bl      printz
    mov     x0, #3
    mov     x8, #93
    svc     #0
err_map:
    adrp    x0, msg_emap
    add     x0, x0, :lo12:msg_emap
    bl      printz
    mov     x0, #4
    mov     x8, #93
    svc     #0
err_magic:
    adrp    x0, msg_emagic
    add     x0, x0, :lo12:msg_emagic
    bl      printz
    mov     x0, #5
    mov     x8, #93
    svc     #0

.section .rodata
def_prompt_str: .asciz "你好"

.text
mkA:
    adrp x0, sA
    add x0, x0, :lo12:sA
    b printz
mkB:
    adrp x0, sB
    add x0, x0, :lo12:sB
    b printz
mkC:
    adrp x0, sC
    add x0, x0, :lo12:sC
    b printz
.section .rodata
sA: .asciz "[loaded]\n"
sB: .asciz "[tok ok]\n"
sC: .asciz "[prefill ok]\n"

.text
putch:
    adrp    x2, onech
    add     x2, x2, :lo12:onech
    strb    w0, [x2]
    mov     x1, x2
    mov     x0, #1
    mov     x2, #1
    mov     x8, #64
    svc     #0
    ret
.section .rodata
dL:  .asciz "logits[0..3] = "
dNL: .asciz "\n"
dM:  .asciz "argmax = "
.section .bss
onech: .skip 8

.section .rodata
dE: .asciz "embed[0..3] = "

.section .rodata
dS: .asciz "xn,q,ao,gate = "

.section .rodata
dG: .asciz "o_proj_off gate_off post_norm_off = "

.section .rodata
dT: .asciz "== 反解 prompt ==\n"

.section .rodata
dCS: .asciz "cos/sin @pos1 = "

.section .rodata
dI: .asciz "token ids = "

// ============================================================================
// spawn_workers — 建 3 个工作线程（共 4 线程），失败则 g_nthr=1
// ============================================================================
spawn_workers:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    adrp    x9, g_nthr
    add     x9, x9, :lo12:g_nthr
    mov     x10, #1
    str     x10, [x9]              // 默认单线程
    adrp    x9, g_tidctr
    add     x9, x9, :lo12:g_tidctr
    mov     x10, #1
    str     x10, [x9]              // tid 从 1 开始分配
    mov     x19, #0                // 已建数量
sw_loop:
    ldr     x20, =NWORKERS
    cmp     x19, x20
    b.hs    sw_done
    adrp     x1, wstacks
    add     x1, x1, :lo12:wstacks
    add     x2, x19, #1
    mov     x3, #65536
    mul     x2, x2, x3
    add     x1, x1, x2
    and     x1, x1, #-16
    ldr     x0, =0x50F00
    mov     x2, #0
    mov     x3, #0
    mov     x4, #0
    mov     x8, #220
    svc     #0
    cbnz    x0, sw_next
    b       worker_entry           // 子线程
sw_next:
    cmp     x0, #0
    b.lt    sw_done                // clone 失败：保持单线程
    add     x19, x19, #1
    b       sw_loop
sw_done:
    // g_nthr = 1 + 成功建立的线程数
    adrp    x9, g_nthr
    add     x9, x9, :lo12:g_nthr
    add     x10, x19, #1
    str     x10, [x9]
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

.section .bss
.balign 64
wstacks: .skip 4*65536
