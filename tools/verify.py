#!/usr/bin/env python3
"""按 GPT 6.2 设计的不变式，对汇编源码做机械化静态检查。

检查 1：全局变量访问宽度（.skip N 能否容纳 ldr/str 的实际宽度）
检查 2：栈帧闭合（stp/ldp 配对、帧大小一致、所有 ret 路径恢复）
检查 3：sdot 累积器必须先清零
"""
import re, sys, collections

FILES = ["core.s", "load.s", "fwd.s", "tok.s", "main.s"]
BASE = "/var/minis/shared/qwen3-arm64/src/"

src = ""
for f in FILES:
    src += open(BASE + f).read() + "\n"
lines = src.split("\n")

problems = []

# ---------------------------------------------------------------------------
# 检查 1：全局变量宽度
# ---------------------------------------------------------------------------
# 1a. 解析 .bss 里的 g_xxx: .skip N
gvar_size = {}
for m in re.finditer(r'^(g_[a-z0-9_]+):\s*\.skip\s+(\d+)', src, re.M):
    gvar_size[m.group(1)] = int(m.group(2))
# 也处理 .skip 8*N 之类
for m in re.finditer(r'^(g_[a-z0-9_]+):\s*\.skip\s+([0-9]+)\s*\*\s*([0-9]+)', src, re.M):
    gvar_size[m.group(1)] = int(m.group(2)) * int(m.group(3))

print(f"[1] 解析到 {len(gvar_size)} 个 .bss 全局变量")

# 1b. 找 [xNN, #(g_xxx-g_base)] 形式的访存，判断指令宽度
WIDTH = {
    'b': 1, 'h': 2, 'w': 4, 's': 4, 'x': 8, 'd': 8, 'q': 16,
}
cnt = 0
for i, ln in enumerate(lines):
    m = re.search(r'\b(ldr|str|ldrb|strb|ldrh|strh|ldrsw|ldrsb|ldrsh)\s+([xbwhsdq])(\d+)\s*,\s*\[x\d+,\s*#\((g_[a-z0-9_]+)-g_base\)\]', ln)
    if not m:
        continue
    op, regcls = m.group(1), m.group(2)
    name = m.group(4)
    w = WIDTH.get(regcls)
    if w is None:
        continue
    # ldrb/strb 强制 1，ldrh/strh 强制 2
    if op in ('ldrb', 'strb', 'ldrsb'): w = 1
    if op in ('ldrh', 'strh', 'ldrsh'): w = 2
    cnt += 1
    size = gvar_size.get(name)
    if size is None:
        continue
    if w > size:
        problems.append(f"  ❌ 行{i+1}: {op} {regcls} = {w}字节 > {name} 的 .skip {size}\n     {ln.strip()}")
    # 写 8 字节到 .skip 4 的变量：会覆盖下一个变量
    if op.startswith('str') and w > size:
        problems.append(f"      ↑ 这是写越界，会覆盖相邻全局变量")

print(f"[1] 检查了 {cnt} 处全局变量访存")

# 也检查 stp 到全局（16 字节写）
for i, ln in enumerate(lines):
    m = re.search(r'\bstp\s+x\d+,\s*x\d+\s*,\s*\[x\d+,\s*#\((g_[a-z0-9_]+)-g_base\)\]', ln)
    if m:
        name = m.group(1)
        size = gvar_size.get(name, 0)
        if size < 16:
            problems.append(f"  ❌ 行{i+1}: stp 写 16 字节 > {name} 的 .skip {size}")

# ---------------------------------------------------------------------------
# 检查 3：sdot 之前必须清零累积器
# ---------------------------------------------------------------------------
print("\n[3] 检查 sdot 累积器初始化")
# 对每个函数边界内的 sdot 使用，回溯找累加器是否被清零
func_bounds = []
for i, ln in enumerate(lines):
    m = re.match(r'^([a-z_][a-z_0-9]*):\s*$', ln)
    if m and 'stp     x29, x30, [sp' in "\n".join(lines[i:i+6]):
        func_bounds.append((m.group(1), i))
func_bounds.append(("__EOF__", len(lines)))

sdot_sites = 0
for idx in range(len(func_bounds) - 1):
    fname, start = func_bounds[idx]
    end = func_bounds[idx + 1][1]
    body = lines[start:end]
    # 找出所有 sdot，往上看 40 行内有没有清零同一寄存器
    for j, ln in enumerate(body):
        m = re.search(r'\bsdot\s+v(\d+)\.4s', ln)
        if not m:
            continue
        sdot_sites += 1
        acc = m.group(1)
        found = False
        for k in range(max(0, j - 40), j):
            if re.search(r'\b(movi|eor|fmov)\s+v%s\.(4s|16b|2d)' % acc, body[k]) and \
               ('#0' in body[k] or 'wzr' in body[k] or 'vector' in body[k].lower()):
                found = True; break
            if re.search(r'\bmovi\s+v%s\.4s,\s*#0' % acc, body[k]):
                found = True; break
            if re.search(r'\beor\s+v%s\.16b,\s*v%s\.16b,\s*v%s\.16b' % (acc, acc, acc), body[k]):
                found = True; break
            if re.search(r'\b(mov|movi)\s+v%s\.16b,\s*' % acc, body[k]) and '#0' in body[k]:
                found = True; break
        if not found:
            problems.append(f"  ❌ {fname} 行{start+j+1}: sdot v{acc} 前 40 行内没看到清零\n     {ln.strip()}")
print(f"[3] 检查了 {sdot_sites} 处 sdot")

# ---------------------------------------------------------------------------
# 检查 2：栈帧闭合
# ---------------------------------------------------------------------------
print("\n[2] 检查栈帧闭合")
for idx in range(len(func_bounds) - 1):
    fname, start = func_bounds[idx]
    end = func_bounds[idx + 1][1]
    body = "\n".join(lines[start:end])
    # 找序言帧大小
    m = re.search(r'stp\s+x29,\s*x30,\s*\[sp,\s*#-(\d+)\]!', body)
    if not m:
        continue
    frame = int(m.group(1))
    # 找收尾
    m2 = re.search(r'ldp\s+x29,\s*x30,\s*\[sp\],\s*#(\d+)', body)
    if not m2:
        # 不返回的函数（以 exit/exit_group 结尾）不需要收尾
        if 'mov     x8, #93' in body or 'mov     x8, #94' in body:
            pass
        else:
            problems.append(f"  ❌ {fname}: 有 stp x29,x30 建帧但找不到对应 ldp 收尾")
        continue
    if int(m2.group(1)) != frame:
        problems.append(f"  ❌ {fname}: 帧大小不一致 建={frame} 收={m2.group(1)}")
    # 检查 SP 是否 16 字节对齐
    if frame % 16 != 0:
        problems.append(f"  ❌ {fname}: 帧 {frame} 字节不是 16 的倍数（AAPCS64 要求）")

print(f"[2] 检查了 {len(func_bounds)-1} 个有栈帧的函数")

# ---------------------------------------------------------------------------
# 检查 4：栈槽偏移是否在帧内
# ---------------------------------------------------------------------------
print("\n[4] 检查栈槽偏移")
slot_cnt = 0
for idx in range(len(func_bounds) - 1):
    fname, start = func_bounds[idx]
    end = func_bounds[idx + 1][1]
    body = "\n".join(lines[start:end])
    m = re.search(r'stp\s+x29,\s*x30,\s*\[sp,\s*#-(\d+)\]!', body)
    if not m:
        continue
    frame = int(m.group(1))
    # 找 [sp, #N] 形式（不含前/后写回的 ! 形式）
    for mm in re.finditer(r'\b(str|ldr|stp|ldp)\s+[a-z]?\d+.*?,\s*\[sp(?:,\s*#(\d+))?\]', body):
        off = int(mm.group(2)) if mm.group(2) else 0
        # 判断宽度
        line = mm.group(0)
        w = 4
        if re.search(r'\b(str|ldr)\s+x\d', line): w = 8
        elif re.search(r'\b(stp|ldp)\s+x\d', line): w = 16
        elif re.search(r'\b(str|ldr)\s+q\d', line): w = 16
        elif re.search(r'\b(str|ldr)\s+d\d', line): w = 8
        slot_cnt += 1
        if off + w > frame:
            problems.append(f"  ❌ {fname}: [sp, #{off}] 写 {w} 字节超出帧大小 {frame}")
print(f"[4] 检查了 {slot_cnt} 处栈槽访问")

# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
if problems:
    print(f"发现 {len(problems)} 个问题：\n")
    for p in problems:
        print(p)
else:
    print("✅ 三项检查全部通过")
