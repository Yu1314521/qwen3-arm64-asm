#!/usr/bin/env python3
"""本地 agent：用纯汇编引擎驱动的 ReAct 循环，零外部 API。

    python3 agent.py "北京到上海多少公里？如果用高铁 300km/h 要几小时？"

引擎没有多轮对话能力，所以每轮把完整历史拼进 prompt（上限 512 token）。
"""
import json, os, re, subprocess, sys

D = "/var/minis/shared/qwen3-arm64"
ENGINE = f"{D}/qwen3"
MODEL = "/var/minis/shared/llmasm/qwen3-0.6b-q8_0-fp32s.asmbin"

SYSTEM = """你是会使用工具的助手。可用工具：
calc(表达式) 计算数学
time() 获取当前时间
ls(路径) 列出目录
read(路径) 读文件
search(关键词) 网上搜索
fetch(网址) 打开网页看内容
py(代码) 写 Python 代码并运行，用 ```python 包起来

需要工具时只输出：{"tool":"工具名","arg":"参数"}
能回答时只输出：{"answer":"回答"}
不要输出其他内容。不要把示例当成答案。
重要：只要涉及具体数字计算、查资料、看文件，必须先调用工具，不要自己心算。
"""


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def t_calc(arg):
    a = (arg or "").strip()
    # 宽容：去掉嵌套的 calc(...)
    while a.lower().startswith("calc(") and a.endswith(")"):
        a = a[5:-1].strip()
    a = a.replace("^", "**").replace("×", "*").replace("÷", "/").replace(" ", "")
    if not re.fullmatch(r"[0-9+\-*/().%]+", a):
        return "错误：表达式含非法字符"
    arg = a
    try:
        v = eval(arg, {"__builtins__": {}}, {})
        return str(v)
    except Exception as e:
        return f"错误：{e}"


def t_time(_=""):
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def t_ls(arg):
    p = arg or "."
    try:
        return " ".join(sorted(os.listdir(p))[:20])
    except Exception as e:
        return f"错误：{e}"


def t_read(arg):
    try:
        with open(arg, "r", errors="replace") as f:
            return f.read(500)
    except Exception as e:
        return f"错误：{e}"


def t_search(q):
    import web
    res, err = web.search(q, n=3)
    if err:
        return err
    if not res:
        return "没搜到结果"
    out = []
    for i, (t, sn, l) in enumerate(res, 1):
        out.append(f"{i}.{t[:40]}｜{sn[:60]}｜{l[:70]}")
    return "\n".join(out)


def t_fetch(url):
    import web
    if not url.startswith("http"):
        url = "https://" + url
    title, text = web.fetch(url, max_chars=6000)
    if text.startswith("抓取失败"):
        return text
    # 上下文有限，只留最相关的一小段（prefill 是 O(n²)，长内容很慢）
    frag = web.relevant(text, title or "", max_chars=600)
    return f"{title[:50]}：{frag}"


def t_py(code):
    """运行 Python 代码，返回输出（限 10 秒、限 500 字）"""
    import re as _re, sys, tempfile, os
    # 从 markdown 代码块里抠出代码
    m = _re.search(r"```(?:python)?\s*\n(.*?)```", code, _re.S)
    if m:
        code = m.group(1)
    code = code.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    if not code.strip():
        return "错误：没有代码"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(code)
            path = f.name
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=10)
        os.unlink(path)
        out = (r.stdout + r.stderr).decode("utf-8", "replace").strip()
        if not out:
            return "代码跑完了但没有输出。请加上 print() 把结果打印出来，然后重写代码。"
        return out[:500]
    except subprocess.TimeoutExpired:
        return "错误：代码运行超过 10 秒"
    except Exception as e:
        return f"错误：{e}"


TOOLS = {"calc": t_calc, "time": t_time, "ls": t_ls, "read": t_read,
         "search": t_search, "fetch": t_fetch, "py": t_py}


# --------------------------------------------------------------------------
# 调用引擎
# --------------------------------------------------------------------------
def ask_engine(prompt):
    # 引擎只接受一个 argv，把 prompt 压成单行
    p = " ".join(prompt.split())
    r = subprocess.run([ENGINE, MODEL, p], capture_output=True, timeout=240)
    out = r.stdout.decode("utf-8", "replace")
    lines = []
    for ln in out.split("\n"):
        s = ln.rstrip()               # 只去行尾，保留缩进
        if not s.strip():
            continue
        t = s.strip()
        if t.startswith(("[", "加载:", "prompt", "---")) or t == "</think>":
            continue
        lines.append(s)
    return "\n".join(lines)


def _scan_objects(text):
    """扫描出所有顶层 {...}，允许字符串里含换行和括号。"""
    out, i = [], 0
    while i < len(text):
        if text[i] != "{":
            i += 1; continue
        depth, j, in_str, esc = 0, i, False, False
        while j < len(text):
            c = text[j]
            if in_str:
                if esc: esc = False
                elif c == "\\": esc = True
                elif c == '"': in_str = False
            else:
                if c == '"': in_str = True
                elif c == "{": depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        out.append(text[i:j+1]); i = j; break
            j += 1
        i += 1
    return out


def parse_json(text):
    """从模型输出里抠出 JSON，容忍字符串内换行。优先 tool，其次 answer。"""
    objs = []
    for raw in _scan_objects(text):
        # JSON 字符串里不允许裸换行：把裸换行转成 \n 转义，而不是换成空格
        escaped = raw.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "").replace("\t", "\\t")
        # 上面把合法转义也二次转义了，这里用更稳的做法：
        cands = (raw,
                 re.sub(r'(?<!\\)\n', r'\\n', raw).replace('\r', ''))
        for cand in cands:
            try:
                objs.append(json.loads(cand)); break
            except Exception:
                continue
    for o in objs:
        if isinstance(o, dict) and "tool" in o:
            return o
    for o in objs:
        if isinstance(o, dict) and "answer" in o:
            return o
    return objs[0] if objs else None


# --------------------------------------------------------------------------
def run(task, max_steps=4, verbose=True):
    history = []
    for step in range(1, max_steps + 1):
        # 拼 prompt（受 512 token 限制，历史只留最近几轮）
        prompt = SYSTEM + "\n任务：" + task + "\n"
        for h in history[-3:]:
            prompt += h + "\n"
        if history:
            prompt += "不要再重复上面的工具调用。给出最终答案。\n"
        prompt += "输出："

        if verbose:
            print(f"\n\033[90m── 第 {step} 步 ──\033[0m")
        raw = ask_engine(prompt)
        obj = parse_json(raw)

        if obj is None:
            # 模型没按格式输出，直接当答案
            if verbose:
                print(f"\033[33m(没解析出 JSON，直接返回)\033[0m")
            return raw

        if "answer" in obj:
            return obj["answer"]

        name = str(obj.get("tool", "")).strip()
        arg = str(obj.get("arg", "")).strip()

        # —— 宽容化：0.6B 经常写错工具名/嵌套，这里兜底 ——
        low = (name + " " + arg).lower()
        if name == "calc" and ("time" in low):
            name, arg = "time", ""
        elif name == "time" and arg:
            arg = ""
        elif name not in TOOLS:
            # 工具名写错时，按关键字猜
            if "time" in low: name, arg = "time", ""
            elif "calc" in low or any(c in arg for c in "+-*/"): name = "calc"
            elif "py" in low or "code" in low or "python" in low or "```" in arg: name = "py"
            elif "search" in low: name = "search"
            elif "fetch" in low or "url" in low: name = "fetch"
            elif "ls" in low: name = "ls"
            elif "read" in low: name = "read"
        # 网址直接当 fetch 参数
        if name == "fetch" and "http" not in arg:
            m = __import__("re").search(r"https?://[^\s\"']+", arg)
            if m: arg = m.group(0)
        if verbose:
            print(f"  \033[36m调用工具\033[0m {name}({arg})")
        fn = TOOLS.get(name)
        result = fn(arg) if fn else f"错误：没有工具 {name}"
        if result.startswith("错误"):
            history.append(f'（上次 {name} 失败了：{result}，换个方式）')
        if verbose:
            print(f"  \033[90m→ {result[:120]}\033[0m")
        history.append(f'工具{name}返回：{result[:300]}')

    return "（达到最大步数，未能得出结论）"


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "现在几点了？"
    print(f"\033[1m任务：{task}\033[0m")
    ans = run(task)
    print(f"\n\033[32m\033[1m答案：{ans}\033[0m\n")
