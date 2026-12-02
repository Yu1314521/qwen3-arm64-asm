#!/usr/bin/env python3
"""参考实现：只用 numpy 复现 .asmbin 的 layer0 前几步，跟汇编引擎的中间值比对。
离线校验工具，不参与引擎运行时。"""
import numpy as np, struct, sys

BIN = "/var/minis/shared/llmasm/qwen3-0.6b-q8_0.asmbin"
mm = np.memmap(BIN, dtype=np.uint8, mode="r")

def u32(off): return struct.unpack_from("<I", mm, off)[0]
def u64(off): return struct.unpack_from("<Q", mm, off)[0]
def f32(off): return struct.unpack_from("<f", mm, off)[0]

magic = bytes(mm[0:4])
dim      = u32(8);   hidden = u32(12); nlayers = u32(16)
nheads   = u32(20);  nkv    = u32(24); hd      = u32(28)
vocab    = u32(32);  eps    = f32(40)
off_emb  = u64(72);  off_layers = u64(80); stride = u64(88)
off_norm = u64(96)

print(f"magic={magic} dim={dim} hidden={hidden} nlayers={nlayers} heads={nheads}/{nkv} hd={hd} eps={eps:.3e}")
print(f"off_emb={off_emb} off_layers={off_layers} stride={stride}")

def dequant_row(base, K, rows=1):
    """从 base 起解 rows 行 Q8_0 → (rows, K) float32"""
    st = K + (K // 32) * 2
    out = np.empty((rows, K), dtype=np.float32)
    for r in range(rows):
        p = base + r * st
        q = mm[p:p+K].view(np.int8).astype(np.float32)
        sc = mm[p+K:p+st].view(np.float16).astype(np.float32)
        out[r] = q.reshape(-1, 32) * sc[:, None] if False else (q.reshape(-1,32) * sc[:,None]).reshape(-1)
    return out

def dequant_mat(base, R, K):
    st = K + (K // 32) * 2
    out = np.empty((R, K), dtype=np.float32)
    for r in range(R):
        p = base + r * st
        q = mm[p:p+K].view(np.int8).astype(np.float32)
        sc = mm[p+K:p+st].view(np.float16).astype(np.float32)
        out[r] = (q.reshape(-1,32) * sc[:,None]).reshape(-1)
    return out

def rmsnorm(x, w, eps):
    ss = np.sum(x*x) / len(x)
    return (x / np.sqrt(ss + eps)) * w

# ---- 手工构造和汇编引擎一样的 prompt tokens（只跑前几个）----
# 只需 layer0/pos0 的中间值，所以取第一个 token = 151644
tok0 = 151644
K = dim
st_emb = K + K//16
row = dequant_row(off_emb + tok0*st_emb, K)[0]
print(f"\n[embed] x[0..3] = {row[0]:.6g} {row[1]:.6g} {row[2]:.6g} {row[3]:.6g}")

L0 = off_layers
in_norm  = np.frombuffer(mm[L0:L0+dim*4], dtype=np.float32).copy()
p = L0 + dim*4
q_norm_w = np.frombuffer(mm[p:p+hd*4], dtype=np.float32).copy(); p += hd*4
k_norm_w = np.frombuffer(mm[p:p+hd*4], dtype=np.float32).copy(); p += hd*4
post_norm_w = np.frombuffer(mm[p:p+dim*4], dtype=np.float32).copy(); p += dim*4
p = (p + 63) & ~63
qproj_base = p
kproj_base = qproj_base + nheads*hd*(dim + dim//16)
vproj_base = kproj_base + nkv*hd*(dim + dim//16)
oproj_base = vproj_base + nkv*hd*(dim + dim//16)
gate_base  = oproj_base + dim*((nheads*hd) + (nheads*hd)//16)
print(f"[layout] q={qproj_base-L0} k={kproj_base-L0} v={vproj_base-L0} o={oproj_base-L0} gate={gate_base-L0}")
print(f"[期望]   q=9216 k=2237440 v=3351552 o=4465664 gate=6693888")

xn = rmsnorm(row, in_norm, eps)
print(f"[xn] xn[0..3] = {xn[0]:.6g} {xn[1]:.6g} {xn[2]:.6g} {xn[3]:.6g}")

# 量化（和 kquant_x 一致的规则）
def quant(x):
    K = len(x)
    xq = np.zeros(K, dtype=np.int8); xs = np.zeros(K//32, dtype=np.float32)
    for b in range(K//32):
        blk = x[b*32:(b+1)*32]
        mx = np.max(np.abs(blk))
        sc = mx / 127.0
        if sc == 0: sc = 1.0
        xs[b] = sc
        v = np.rint(blk / sc)
        v = np.clip(v, -127, 127)
        xq[b*32:(b+1)*32] = v.astype(np.int8)
    return xq, xs

xq, xs = quant(xn)
print(f"[quant] xs[0..1] = {xs[0]:.6g} {xs[1]:.6g}  xq[0..3] = {xq[0]} {xq[1]} {xq[2]} {xq[3]}")

# q = q_proj · xn，用反量化权重 + float 计算（与 int8×int8 有微小差）
Wq = dequant_mat(qproj_base, nheads*hd, dim)
q = Wq @ xn
print(f"[q] q[0..3] = {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}")
print(f"     汇编引擎得到 0.30785 0.72629")

# ============ 继续：k/v 投影 + 注意力(pos=0 时 out=v) + o_proj + MLP ============
print("\n=== layer0 后续 ===")
Wk = dequant_mat(kproj_base, nkv*hd, dim)
Wv = dequant_mat(vproj_base, nkv*hd, dim)
k = Wk @ xn
v = Wv @ xn
print(f"[k] k[0..3] = {k[0]:.6f} {k[1]:.6f} {k[2]:.6f} {k[3]:.6f}")
print(f"[v] v[0..3] = {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {v[3]:.6f}")

# QK-norm（每个 head 单独）
def qk_norm(vec, w, nh, hd, eps):
    out = vec.copy().reshape(nh, hd)
    for i in range(nh):
        h = out[i]
        ss = np.sum(h*h)/hd
        out[i] = (h/np.sqrt(ss+eps))*w
    return out.reshape(-1)

k2 = qk_norm(k, k_norm_w, nkv, hd, eps)
q2 = qk_norm(q, q_norm_w, nheads, hd, eps)
print(f"[k after qk-norm] {k2[0]:.6f} {k2[1]:.6f}")
print(f"[q after qk-norm] {q2[0]:.6f} {q2[1]:.6f}")

# pos=0：只有一个位置，attention out = v（每头）
ao = np.zeros(nheads*hd, dtype=np.float32)
ratio = nheads//nkv
for h in range(nheads):
    kvh = h//ratio
    ao[h*hd:(h+1)*hd] = v[kvh*hd:(kvh+1)*hd]
print(f"[ao] ao[0..3] = {ao[0]:.6f} {ao[1]:.6f} {ao[2]:.6f} {ao[3]:.6f}")
print(f"     汇编引擎 ao = -0.15939 0.078078")

Wo = dequant_mat(oproj_base, dim, nheads*hd)
o = Wo @ ao
x1 = row + o
print(f"[x after o_proj resid] {x1[0]:.6f} {x1[1]:.6f}   (引擎: -1.6936 1.5194)")

xn2 = rmsnorm(x1, post_norm_w, eps)
print(f"[xn2] {xn2[0]:.6f} {xn2[1]:.6f}")

Wg = dequant_mat(gate_base, hidden, dim)
Wu = dequant_mat(gate_base + hidden*(dim+dim//16), hidden, dim)
Wd = dequant_mat(gate_base + 2*hidden*(dim+dim//16), dim, hidden)
g_ = Wg @ xn2
u_ = Wu @ xn2
act = (g_/(1+np.exp(-g_)))*u_
print(f"[gate pre-silu] {g_[0]:.6f} {g_[1]:.6f}   (引擎: 12.65 -0.136)")
print(f"[act[0..1]] {act[0]:.6f} {act[1]:.6f}")
d_ = Wd @ act
x2 = x1 + d_
print(f"[x after layer0] {x2[0]:.6f} {x2[1]:.6f}")

# ============ layer 1（pos=0）：验证层间切换 ============
print("\n=== layer1 pos=0 ===")
L1 = off_layers + stride
p = L1
in1 = np.frombuffer(mm[p:p+dim*4], dtype=np.float32).copy(); p += dim*4
q1w = np.frombuffer(mm[p:p+hd*4], dtype=np.float32).copy(); p += hd*4
k1w = np.frombuffer(mm[p:p+hd*4], dtype=np.float32).copy(); p += hd*4
post1w = np.frombuffer(mm[p:p+dim*4], dtype=np.float32).copy(); p += dim*4
p = (p + 63) & ~63
qb = p
kb = qb + nheads*hd*(dim+dim//16)
vb = kb + nkv*hd*(dim+dim//16)
ob = vb + nkv*hd*(dim+dim//16)
gb = ob + dim*((nheads*hd)+(nheads*hd)//16)
print(f"[L1 偏移] in_norm={L1-off_layers} q_proj={qb-L1} o={ob-L1} gate={gb-L1}")

x_in = x2                      # 上一层输出
xn = rmsnorm(x_in, in1, eps)
print(f"[L1 xn] {xn[0]:.6f} {xn[1]:.6f}")
Wq1 = dequant_mat(qb, nheads*hd, dim); q1 = Wq1 @ xn
Wk1 = dequant_mat(kb, nkv*hd, dim);    k1 = Wk1 @ xn
Wv1 = dequant_mat(vb, nkv*hd, dim);    v1 = Wv1 @ xn
q1 = qk_norm(q1, q1w, nheads, hd, eps)
k1 = qk_norm(k1, k1w, nkv, hd, eps)
ao1 = np.zeros(nheads*hd, dtype=np.float32)
for h in range(nheads):
    kvh = h//ratio
    ao1[h*hd:(h+1)*hd] = v1[kvh*hd:(kvh+1)*hd]
Wo1 = dequant_mat(ob, dim, nheads*hd); o1 = Wo1 @ ao1
x1_1 = x_in + o1
xn2_1 = rmsnorm(x1_1, post1w, eps)
Wg1 = dequant_mat(gb, hidden, dim)
Wu1 = dequant_mat(gb + hidden*(dim+dim//16), hidden, dim)
Wd1 = dequant_mat(gb + 2*hidden*(dim+dim//16), dim, hidden)
g1_ = Wg1 @ xn2_1; u1_ = Wu1 @ xn2_1
act1 = (g1_/(1+np.exp(-g1_)))*u1_
x2_1 = x1_1 + Wd1 @ act1
print(f"[L1] xn[0..1]={xn[0]:.6f} {xn[1]:.6f}")
print(f"[L1] q[0..1]={q1[0]:.6f} {q1[1]:.6f}  ao[0..1]={ao1[0]:.6f} {ao1[1]:.6f}")
print(f"[L1] gate(pre)={g1_[0]:.6f} {g1_[1]:.6f}  up={u1_[0]:.6f} {u1_[1]:.6f}")
print(f"[L1] x_out={x2_1[0]:.6f} {x2_1[1]:.6f}")

# ============ layer0 pos=0..1 的完整注意力 ============
print("\n=== layer0 多位置注意力 ===")
TOKS = [151644, 872, 198, 108386, 151645, 198, 151644, 395, 8944]

def embed(tid):
    return dequant_row(off_emb + tid*st_emb, K)[0]

def rope(x, pos, nh, hd_):
    out = x.copy().reshape(nh, hd_)
    half = hd_//2
    i = np.arange(half)
    invf = np.power(1e6, -2.0*i/hd_)
    ang = pos * invf
    c = np.cos(ang); s = np.sin(ang)
    for h in range(nh):
        a = out[h, :half].copy(); b = out[h, half:].copy()
        out[h, :half] = a*c - b*s
        out[h, half:] = a*s + b*c
    return out.reshape(-1)

x0 = embed(TOKS[0]); x1 = embed(TOKS[1])
xn0 = rmsnorm(x0, in_norm, eps); xn1 = rmsnorm(x1, in_norm, eps)

Wq = dequant_mat(qproj_base, nheads*hd, dim)
Wk = dequant_mat(kproj_base, nkv*hd, dim)
Wv = dequant_mat(vproj_base, nkv*hd, dim)

q0 = qk_norm(Wq @ xn0, q_norm_w, nheads, hd, eps)
q1 = qk_norm(Wq @ xn1, q_norm_w, nheads, hd, eps)
k0 = qk_norm(Wk @ xn0, k_norm_w, nkv, hd, eps)
k1 = qk_norm(Wk @ xn1, k_norm_w, nkv, hd, eps)
v0 = Wv @ xn0
v1 = Wv @ xn1

q0 = rope(q0, 0, nheads, hd); q1 = rope(q1, 1, nheads, hd)
k0 = rope(k0, 0, nkv, hd);    k1 = rope(k1, 1, nkv, hd)

print(f"[pos1] q1[0..2] = {q1[0]:.6f} {q1[1]:.6f}")
print(f"[pos1] k0[0..2] = {k0[0]:.6f} {k0[1]:.6f}   k1[0..2] = {k1[0]:.6f} {k1[1]:.6f}")

ao_p1 = np.zeros(nheads*hd, dtype=np.float32)
scale = 1.0/np.sqrt(hd)
for h in range(nheads):
    kvh = h//ratio
    qh = q1[h*hd:(h+1)*hd]
    s0 = np.dot(qh, k0[kvh*hd:(kvh+1)*hd]) * scale
    s1 = np.dot(qh, k1[kvh*hd:(kvh+1)*hd]) * scale
    m = max(s0, s1)
    e0, e1 = np.exp(s0-m), np.exp(s1-m)
    w0, w1 = e0/(e0+e1), e1/(e0+e1)
    ao_p1[h*hd:(h+1)*hd] = w0*v0[kvh*hd:(kvh+1)*hd] + w1*v1[kvh*hd:(kvh+1)*hd]

print(f"[pos1] ao[0..3] = {ao_p1[0]:.6f} {ao_p1[1]:.6f} {ao_p1[2]:.6f} {ao_p1[3]:.6f}")
print(f"       汇编引擎 ao[0..1] = -0.0579 0.5178")

# 反推：引擎的 ao = w0*v0 + w1*v1 ?
print("\n=== 反推引擎的注意力权重 ===")
v0h = v0[0:2]; v1h = v1[0:2]
print(f"v0[0..1] = {v0h[0]:.6f} {v0h[1]:.6f}")
print(f"v1[0..1] = {v1h[0]:.6f} {v1h[1]:.6f}")
A = np.array([[v0h[0], v1h[0]],[v0h[1], v1h[1]]], dtype=np.float64)
b_ = np.array([-0.0579, 0.5178], dtype=np.float64)
try:
    w = np.linalg.solve(A, b_)
    print(f"解出 w0={w[0]:.4f} w1={w[1]:.4f}  (和为 {w[0]+w[1]:.4f})")
except Exception as e:
    print("无解", e)
# 参考的权重
s0 = np.dot(q1[0:hd], k0[0:hd]) * scale
s1 = np.dot(q1[0:hd], k1[0:hd]) * scale
m = max(s0,s1); e0,e1 = np.exp(s0-m), np.exp(s1-m)
print(f"参考 head0: s0={s0:.4f} s1={s1:.4f} → w0={e0/(e0+e1):.4f} w1={e1/(e0+e1):.4f}")

print("\n=== pos1 各阶段 ===")
print(f"x1(embed 872)  = {x1[0]:.6f} {x1[1]:.6f}")
print(f"xn1            = {xn1[0]:.6f} {xn1[1]:.6f}")
qb_pre = qk_norm(Wq @ xn1, q_norm_w, nheads, hd, eps)
print(f"q1(rope 前)    = {qb_pre[0]:.6f} {qb_pre[1]:.6f}")
print(f"q1(rope 后)    = {q1[0]:.6f} {q1[1]:.6f}")
