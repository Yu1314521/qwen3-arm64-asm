# 在安卓手机上用纯汇编跑大模型

**一份完整的技术记录**

2026-11-30 ~ 12-01 · 从一条短视频到一个可用的本地 AI

---

## 摘要

起点是一条抖音视频：「比一张表情包还小，纯汇编跑大模型」。

终点是：**一个 17 KB 的纯 ARM64 汇编推理引擎，在你手机上原生运行 Qwen3，
0.6B 实时 24–31 tok/s、1.7B 10–16 tok/s，还带了搜索、写代码、抓网页的 agent 能力。**

| | 起点 | 终点（0.6B） | 终点（1.7B） |
|---|---|---|---|
| 速度 | 0.5–0.7 tok/s | **24–31 tok/s** | **10–16 tok/s** |
| 提升 | — | **约 40–60 倍** | **约 20 倍** |
| 运行方式 | QEMU 模拟 x86 汇编 | 原生 ARM64 执行 | 同左，代码一行未改 |
| 上下文 | 512 token | 1024 token | 1024 token |
| 能力 | 只能对话 | 对话 + 7 个工具 | 对话 + 7 个工具 |

> 注：本项目早期我报的「37–70 tok/s」是错的——引擎末尾那行 `[N tok/s]` 里的 N
> 其实是**生成的 token 个数**，不是速率。2026-12-01 加了 `clock_gettime` 实测后，
> 0.6B 的真实速率是 24–31 tok/s，1.7B 是 10–16 tok/s。详见第十五章。

---

## 一、起点：那个视频里的项目

视频讲的是 `alesha-pro/llm.asm`（3.5k star，MIT）：

- **100% x86-64 NASM 汇编**，零 C、零 libc
- Qwen3-0.6B 完整推理，引擎只有 15 KB
- 还有裸机启动版（25 KB）、Mini-GPT 训练器（34 KB）、hypervisor、eBPF 版本

我把仓库拉下来逐项核对，确认不是空壳：

- 体积属实（我实测链接出 28,948 字节的内核镜像）
- `shared/matmul.asm` 里是真实的 AVX2+F16C 算子（`vpmaddubsw` / `vpmaddwd` / `vcvtph2s`）
- **「24 KB」只是引擎，模型是另外 613 MB 的 `.asmbin`**

---

## 二、在手机上复现（第一版）

你的手机是 ARM64，项目是 x86-64 汇编，中间需要 QEMU 模拟。

### 编译踩的坑

| 问题 | 解法 |
|---|---|
| GNU `ld` 不支持 `-m elf_x86_64` | 用 **`ld.lld`** 跨架构链接 |
| `qemu-x86_64 /usr/bin/ld` 跑不了（PIE） | 同上 |
| 需要 `llvm-objcopy` | `apk add llvm` |

### 跑起来的结果

```
asm-llm OS v2.0 | Bare-Metal Qwen3-0.6B in 100% Pure x86-64 Assembly
CPU   : QEMU TCG CPU (AVX2+FMA)
SMP   : 4/4 cores online
Model : Qwen3-0.6B Q8_0 (614 MiB, 28L, ctx=2048)

asm-llm> 你好
你好！有什么可以帮助你的吗？😊
[prefill: 13 tok in 15401 ms (0.84 tok/s)]
[decode : 8 tok in 12942 ms (0.54 tok/s, cores=4)]
```

**0.5–0.7 tok/s。能跑，但慢得没法用。**

---

## 三、重写：为什么必须换成 ARM64 原生

### 关键判断

QEMU 的 TCG 是**逐条翻译** x86 指令，这是 10–50 倍的税。
再好的汇编也救不了。

### 实测数据（同样 20 亿次 int8 乘加）

| 实现 | 耗时 |
|---|---|
| x86 汇编经 QEMU 模拟 | 14.0 s |
| ARM64 原生标量 | 4.8 s |
| **ARM64 原生 NEON `sdot`** | **0.04 s** |

**差 350 倍。** 方向很明确：必须原生。

---

## 四、纯 ARM64 汇编引擎

### 成果

```
二进制    17 KB
源码      3,716 行（5 个 .s 文件）
依赖      零 —— 只调 Linux syscall + NEON
模型      Qwen3-0.6B Q8_0，650 MB（另已验证 1.7B，见第十五章）
```

### 修的 16 个 bug（挑最难的说）

| bug | 为什么难发现 |
|---|---|
| **`sdot` 累加器不清零** | 合成测试恰好对（新进程寄存器是 0） |
| **注意力寻址 `(t*stride+kv)*hd`** | pos=0、head=0 时结果恰好是 0 |
| **KV cache 28 层共用一份** | 单层调试看不出来 |
| **`fmax` 在 AArch64 上传播 NaN** | 和 x86 的 `maxps` 行为不同 |
| **RoPE 泰勒级数大角度发散** | pos=8 时 sin(8) 算成 -220（真值 0.99） |
| **`xq` 缓冲按 dim 分配** | 但 o_proj 的 K=2048、down_proj 的 K=3072 |
| **EOS 的 `.skip 4` 配 `str x0`（8 字节）** | 静态审查四轮七家都没看出来 |

最后一个最典型：它需要同时看「`.skip 4`」「`str x0` 是 8 字节」
「`ldr x9` 是 8 字节」「相邻变量布局」——**没有一次代码审查能同时看到这四件事**。

是靠「输出里为什么有 `<|im_end|>`」这个现象暴露的。

### 一个反复出现的模式

**多个 bug 被同一个「pos=0 巧合」掩盖：**

| 在 pos=0 时 | 为什么不出错 |
|---|---|
| RoPE | cos=1、sin=0，恒等变换 |
| softmax | 只有 1 个元素，恒为 1.0 |
| 注意力寻址 | t=0、kvhead=0，偏移为 0 |

**教训：验证推理引擎必须用 pos≥1 且 head≥1 的样本。**

最终是靠写一个 **numpy 参考实现逐层比对**才定位的。

---

## 五、性能优化：成功与失败

### 优化时间线

```
0.5–0.7 tok/s   QEMU + x86 汇编
      ↓ 纯 ARM64 重写
26–34 tok/s
      ↓ 4 条独立累加器（关键突破）
43–51 tok/s
      ↓ scale 计算向量化
60–68 tok/s
      ↓ 后来的实测校准（2026-12-01）
24–31 tok/s   ← 真实值：上面几档里的「tok/s」有一部分是 token 个数冒充的
```

> **这张时间线要打个折看。** 当时引擎末尾打印的 `[N tok/s]`，N 是生成的
> token 数量而不是速率，所以 43–68 这几档里有相当一部分被夸大了。
> 改用 `clock_gettime(CLOCK_MONOTONIC)` 实测后：
> 0.6B 在 1024 上下文下稳定 **24–31 tok/s**（200 token 用时 1.6 s）。
> 优化的**相对**收益（4 累加器 ×1.43 等）仍然成立，绝对值以第十五章为准。

### 成功的优化

| 优化 | 收益 | 原理 |
|---|---|---|
| 纯 ARM64 重写 | ×20–30 | 去掉 QEMU 翻译层 |
| **4 条独立累加器** | **×1.43** | 打断 `sdot` 的依赖链 |
| attention 向量化 | ×1.18 | 标量循环 → NEON |
| 词表压缩 112k | ×1.12 | 减少 embedding 读取 |
| scale 计算向量化 | ×1.07 | 4 个 scale 一次算 |
| 移除每块 `addv` | ×1.064 | 水平求和推迟到循环外 |

### 失败的优化（8 个，都有实测数据）

| 方向 | 结果 | 原因 |
|---|---|---|
| 2 行共享 x | **0.56×** | 预取器对多流极敏感 |
| 权重行对交错重排 | 0.66× | 同上 |
| 展开 2 块 | 0.85× | 寄存器压力 |
| 4 行并行 GEMV | 0.91× | 同上多流问题 |
| smmla 批处理 | 1.04× | batch=1 时有效吞吐 = sdot |
| Q4 量化 | 0% | 计算受限，减字节无用 |
| 换进制（三进制/BCD/RNS） | 更慢 | 二进制硬件上纯增转换开销 |
| 词表压 32k | 更慢 | 中文 token ×2.89 |

**三次多流方案全部失败**，得出一个重要规律：

> **在这台设备上，「保持单一顺序访存流」比「减少指令数」重要得多。**

---

## 六、最大的认知突破：峰值测错了 2.9 倍

我一直在用一个数字推理：`sdot` 峰值 = **19.4 G MAC/s**。

Fable 5.2 质疑：「那可能是**延迟**受限，不是**吞吐**峰值。」

一测：

| 累加器数 | sdot 吞吐 |
|---:|---:|
| 1 | 13.8 G MAC/s |
| 2 | 27.7 G MAC/s |
| **4** | **56.0 G MAC/s** |
| 8 | 58.8 G MAC/s |

**真实峰值是 56 G，不是 19.4——差 2.9 倍。**

改完立刻 1.43 倍。

> **教训：「硬件峰值」必须用足够多的独立累加器去测，
> 否则测到的是延迟，不是吞吐。**

---

## 七、代码审查：七家模型，两个阶段

### 阶段一：逐行审查

七个模型（混元、豆包、Kimi、千问、智谱、GPT-6.2、Fable-5.2）逐行看代码。

**结论高度一致，几乎没发现新 bug。** 报出来的 9 条里 6 条是误报
（例如「`svc` 后父线程变 worker」「没恢复 x21–x24」——都是看错了行）。

### 阶段二：换个问法 —— 「给我可机械验证的规则」

同一批代码，换提问方式后：

| 来源 | 发现 |
|---|---|
| **GPT-6.2** | `krope_cs` 用 `s10`/`s11` 没保存（**真 bug**） |
| **Fable-5.2** | `tok_write` 依赖 `print` 不碰 `x11`（**潜伏隐患**） |
| 豆包 | 验证了 7 处行宽公式一致性（确认无 bug） |

**同一批代码，换个提问方式就能挖出不同的东西。**

### 落地成工具

`verify.py` —— 5 项静态不变式检查：

| 检查 | 检查点数 |
|---|---|
| 全局变量宽度 vs `.skip` | 304 处访存 |
| `sdot` 累加器清零 | 2 处 |
| 栈帧闭合 + 16 字节对齐 | 19 个函数 |
| 栈槽偏移越界 | 141 处 |
| `bl` 后 caller-saved 存活 | 72 处 |

**而且验证过它有效**：把已知的 EOS bug 注回去，脚本立刻报错。

---

## 八、最大的环境教训：DVFS

### 现象

同一份代码，我测出过 **18 tok/s** 和 **31 tok/s**（校准前的记录写作 67，那是字段 bug 放大的数字）。

### 原因

```
空载/限频:   cpu 1.4–1.9 GHz  → 约 1/3 速度
前台高负载:  接近峰值频率     → 满速
```

`scaling_max_freq` 是**动态的**，随 App 前后台状态和电源策略变。

### 后果

**我有一整轮的优化结论建立在噪声上。**

Fable 的终审原话：

> 「那些『已否决』的实验（0.56×、0.91×、0.66×、0.85×）**是在什么频率状态下测的？**
> 如果有任何一个是在频率抖动时测的，结论就不可信。」

### 能改的和不能改的

| 接口 | 结果 |
|---|---|
| `scaling_governor = performance` | ✓ **能改**（root 下） |
| `scaling_max_freq` 往上写 | ✗ **卡死**（rc=0 但值不变） |
| 禁用热区（34°C 不是过热） | ✗ 无效 |
| `boost` 开关 | 已经是 1，档位里有 4.6 GHz |

**限制来自 `scmi_perf_domain` —— 固件层的 SCMI 接口。**

### 这也回答了「裸机能不能绕过」

> **不能。** 限制在操作系统**之下**，不在其内。
> 裸机跑在同一个固件之上，一样受限。
> 而且裸机需要：解锁 bootloader（vivo 基本锁死）+ 从零初始化 DRAM（高通不公开）+ 写 UFS 驱动。

---

## 九、从一个引擎到一个 agent

### 能力验证（先测再设计）

| 测试 | 结果 |
|---|---|
| 12×13 | 156 ✓（会自己推） |
| 输出 `{"answer":15}` | ✓ 格式干净 |
| 从两个工具里选一个 | ✓ 选对 `time` |

三项都过，才动手做。

### 7 个工具

| 工具 | 作用 | 可靠性 |
|---|---|---|
| `calc(表达式)` | 算数学 | **高** |
| `time()` | 当前时间 | **高** |
| `py(代码)` | 写 Python 并运行 | 中 |
| `search(关键词)` | 必应搜索 | **高** |
| `fetch(网址)` | 抓网页正文 | 中 |
| `ls` / `read` | 本地文件 | 高 |

### 它能做什么

```
用户：用 Python 代码算一下 1 到 100 之间有多少个质数
模型：调用 py(```python
        def is_prime(n):
            if n <= 1: return False
            if n == 2: return True
            if n % 2 == 0: return False
            for i in range(3, int(math.sqrt(n))+1, 2):
                if n % i == 0: return False
            return True
        count = 0
        for num in range(1, 101):
            if is_prime(num): count += 1
        print(count)
      ```)
工具：25
模型：25
```

**写得完全正确。**

### 三个 0.6B 特有的坑

**1. 示例污染**
prompt 里写了「如 `calc(12*13)`」当格式示例，
问它 1234×5678，它输出 `calc(12*13)`，然后死循环。

**修法：绝对值不放含具体数字的示例。**

**2. JSON 里的裸换行**
模型把代码连同换行塞进 JSON 字符串，JSON 不合法。
兜底不能把 `\n` 换成空格（会把代码压成一行），要**转义成 `\n`**。

**3. 缩进被吃掉**
`ask_engine` 每行 `strip()` 把代码缩进也去了 → `IndentationError`。
改成 `rstrip()` 只去行尾。

### 但可靠性只有约 50%

| 题目 | 结果 |
|---|---|
| 1234 × 5678 | ✓ 7006652 |
| 珠穆朗玛峰有多高 | ✓ 8848.86 米（走 search） |
| 1–100 质数 | △ 有时 25（对），有时 99（错） |
| 现在几点了 | △ 有时对，有时把问题复述一遍 |

**0.6B 对措辞极其敏感。** 「1 到 1000 的平方和」它写成 `calc(1 2 3 4 ...)` ——
它根本不知道「平方和」是什么。

---

## 十、最终交付

### 位置

```
/var/minis/shared/qwen3-arm64/
  qwen3            17 KB   引擎（1024 上下文，可由 MAXSEQ 改）
  src/          3,716 行   纯 ARM64 汇编
  agent.py          9 KB   7 工具 ReAct 循环
  web.py          4.5 KB   爬虫（搜索 + 正文提取）
  chat_server.py    7 KB   网页对话框
  verify.py         7 KB   5 项静态检查
  ref.py           11 KB   numpy 数值参考

/sdcard/Documents/pet_bridge/Qwen3-asm/     ← Termux 可见
  qwen3 + model.asmbin(650MB) + chat.sh + boost.sh
```

### 怎么用

**对话框（推荐）**
```
浏览器打开 http://127.0.0.1:8901
点右下角 [工具] 开工具模式
```

**终端**
```bash
bash /sdcard/Documents/pet_bridge/Qwen3-asm/chat.sh
```

**agent**
```bash
python3 agent.py "用 Python 算 1 到 100 有多少个质数"
```

### 当前参数

```asm
.set MAXSEQ, 1024    ← 上下文上限，KV cache 约 113 MB；4096 时是 896 MB，手机扛不住
.set MAXGEN, 400     ← 单次最多生成
```

---

## 十一、七条最有价值的教训

### 1. 别把「延迟」当「吞吐」
用 1 个累加器测 sdot 得到 13.8 G，4 个得到 56 G。
**测硬件峰值必须用足够多的独立依赖链。**

### 2. 没有锁频的环境里，测的是 DVFS 不是代码
同一份代码 18 和 31 tok/s。**所有性能数字必须标注当时的 CPU 频率。**

### 3. 多个 bug 会被同一个「特殊点」掩盖
pos=0 时 RoPE 是恒等、softmax 恒为 1、注意力偏移恰好为 0。
**验证推理引擎必须用 pos≥1 且 head≥1 的样本。**

### 4. 「帮我找 bug」和「给我检查规则」是两种能力
七家模型逐行审查几乎无收获；换成「设计可机械验证的不变式」后，
每个模型都能挖出不同的东西。
**好的审查产出的是方法，不是结论。**

### 5. 静态审查有结构性盲区
EOS 那个 bug（`.skip 4` 配 `str x0`）需要同时看四处定义。
**没有任何一次代码审查能同时看到这四件事。**
端到端实测（看输出里有没有不该出现的东西）才是最有效的补充。

### 6. 小模型的 prompt 里不能放含具体数字的示例
它会当成答案抄下来。

### 7. 访存流比指令数重要
三次多流方案全部失败（0.56× / 0.66× / 0.91×）。
**在这台设备上，单条顺序流的预取效率远超省下的那几条指令。**

---

## 十二、诚实的收尾

### 做到了什么

- 一个能跑的、纯汇编的、17 KB 的推理引擎
- 从 0.5 tok/s（QEMU）到 24–31 tok/s（原生），约 40–60 倍
- 1024 上下文（4096 会吃掉 902 MB 工作区，手机扛不住）
- 带搜索、写代码、抓网页的 agent
- **同一份引擎不改一行，换权重就跑通了 1.7B**（10–16 tok/s）

### 没做到什么

- **agent 可靠性只有 50%** —— 0.6B 太小，这是训练时决定的
- **频率被固件锁死** —— 根权限也改不动
- **GEMV 只到峰值的 74%** —— 剩下 26% 是 Q8_0 格式的固有开销

### 最后一句

> **代码层面已经榨干了。**
> 剩下的不是工程问题，是模型大小和设备电源策略的问题。

---

## 十三、最后一章：为什么最终没有把它当日常助手

这一节是事后补的，也是最诚实的一节。

### 我们真的把它接进了 Minis

技术上完全做成了。路径是：

```
minis-model-use --model qwen3-0.6b-asm
        ↓ OpenAI 兼容 HTTP（SSE 流式）
http://127.0.0.1:8901/v1/chat/completions
        ↓ Python 桥（chat_server.py）
纯 ARM64 汇编引擎 + 650MB 模型
```

配置三项就够：

1. `minis-config add providers` 注册 `http://127.0.0.1:8901/v1`
2. `minis-config add models` 加一条 `qwen3-0.6b-asm`
3. 把 `provider_id/model_id` 追加进 `defaults.agentLoopEntries`

实测能跑：`3+4等于几` → `3 + 4 = 7`，0.7 秒。

### 然后我们用真实任务测了它

| 任务 | 耗时 | 结果 | 判定 |
|---|---:|---|---|
| `3+4等于几` | 0.7s | `3 + 4 = 7` | ✅ |
| 推理题（30人60%男生，一半戴眼镜） | 5.3s | 思路对（30×60%=18…），被 150 token 截断 | △ |
| **`今天北京天气`** | 1.7s | **「22°C、晴、湿度65%、风速3级东南风、空气质量良」** | **✗ 全是编的** |

第三行是决定性的。

**它没有任何联网能力，却编出了一整套看起来非常合理的天气数据。**

我试过在 prompt 里加「不知道就说不知道，不要编造数据」——
结果反而让它变啰嗦（开始长篇解释「用户问的是3加4，但我不知道…」），
又慢又没用，只好撤销。

**这是 0.6B 的固有问题，工程上绕不过去。**

### 还有三个工程上的硬限制

**1. 服务会被 OOM 杀掉**

每次推理要 mmap 650MB 模型 + 工作区。最初 `MAXSEQ=4096` 时工作区 902MB，
两个请求并发就撑爆，进程被系统 SIGKILL，用户看到「Failed to connect to 127.0.0.1:8901」。

降到 `MAXSEQ=1024` 后工作区只有 227MB，稳定了——但这不是根治，
只是把阈值推后了。

**2. Minis 的 system prompt 会压垮它**

Minis 发来的 system prompt 有几千字，而 **0.6B 的 prefill 复杂度是 O(n²)**。
第一次测试直接报 `no response from server (120s TTFB)`。

必须在桥接层**只取最后一条 user 消息、跳过 system、硬截断到 320 字**。
这意味着它**看不到任何系统指令**，等同于"裸对话"。

**3. 它会自信地给出错误答案**

比"不知道"更危险。一个会说"我不知道"的小模型可以当工具；
一个会编造天气数据的小模型，用起来要随时提防。

### 所以最终的决定

把它从 Agent Loop 里移除，日常对话切回真正的云模型。

| 形态 | 保留 | 定位 |
|---|---|---|
| **APK（41 KB）** | ✅ | 独立离线使用、演示、收藏 |
| 命令行 / 网页 | ✅ | 研究、压测 |
| **Minis 日常模型** | ❌ 已移除 | 不合适 |
| 源码 + 报告 | ✅ | 可复现的全部资料 |

### 三个模型形态的对比（都是实测）

| | 纯汇编 0.6B | 纯汇编 1.7B | 云模型（如豆包 2.1 Pro） |
|---|---|---|---|
| 速度 | 24–31 tok/s | 10–16 tok/s | 更快 |
| 离线 | ✅ | ✅ | ❌ |
| 隐私 | ✅ 数据不出设备 | ✅ | ❌ |
| 成本 | ✅ 零 | ✅ 零 | 按 token 计费 |
| **事实准确性** | **❌ 会编造** | **⚠️ 少编，仍会编天气** | ✅ |
| **多步推理** | ❌ 说不完 | ⚠️ 能说完，慢 | ✅ |
| **上下文** | 实际 ~320 字 | 实际 ~320 字 | 128K+ |
| 体积 | **17 KB 引擎** | 17 KB 引擎 + 1.86 GB 权重 | 无（在云端） |

**这张表本身，就是这个项目最诚实的结论。**

纯汇编引擎在"体积、离线、隐私、零成本"上完胜，
在"智力、准确性、上下文"上完败。

**它不是一个更好的模型，是一个不同物种。**

### 如果要做下一代，该怎么走

按投入产出排序：

1. **换 4B～7B 模型**（同架构能跑，速度降到约 1/8，但智力跨一个台阶）
2. **接一个真正的搜索 API**（免费 HTML 抓取对多实体查询基本无效）
3. **Q4 量化**（本次实测收益 0%，因为计算受限；换大模型后就变成带宽受限，届时有效）
4. **多线程**（代码已写好且数值正确，但 PRoot 沙箱下慢 35 倍；原生环境可期 1.75×）

### 最后一句（修订版）

> **技术上是成功的：从 0.5 tok/s 到 24–31 tok/s，超过 60 倍，全部纯汇编，零依赖。**
>
> **产品上是不合格的：它证明了"能做"，也证明了"还不够好用"。**
>
> 这两件事同时成立，而且都很重要。

---

## 十四、做成一个能发给别人的 App

前面十三章都是命令行和网页。这一章讲最后一步：**把它变成一个真正的安卓 App，打包成 650 MB 的 zip，别人下载就能装。**

### 14.1 从零构建 APK（不需要 Gradle）

这个环境里没有 Android Studio，但有完整的 SDK 工具链。纯手工构建只需要 7 步：

```sh
javac  →  d8  →  aapt package  →  aapt add classes.dex
       →  zip lib/  →  zipalign  →  apksigner
```

| 工具 | 用途 | 说明 |
|---|---|---|
| `javac` | 编译 Java | JDK 17 + `android-34/android.jar` |
| `d8` | Java 字节码 → dex | 纯 Java 程序，靠 JVM 跑 |
| `aapt` | 打包资源 | **v1 版本能用**（v2 是 x86_64 的，跑不了） |
| `zipalign` | 4 字节对齐 | 安卓要求 |
| `apksigner` | 签名 | debug keystore 即可 |

最终 APK：**45 KB**（不含模型）。

### 14.2 三个致命坑

#### 坑 1：`nativeLibraryDir` 不可靠

第一次把引擎作为 `lib/arm64-v8a/libqwen3.so` 打包，期望系统解压到磁盘。结果：

```
java.io.IOException: Cannot run program
".../lib/arm64/libqwen3.so": error=2, No such file or directory
```

即使设了 `extractNativeLibs="true"`、`targetSdkVersion="28"`，**文件也没被解压出来**。

**修法**：把引擎放进 `assets/qwen3`，运行时自己复制：

```java
InputStream in = getAssets().open("qwen3");
copy(in, filesDir/qwen3);
Runtime.exec({"chmod", "755", dst});   // 赋执行权限
```

日志验证：

```
engine at /data/user/0/com.minis.qwen3/files/qwen3 len=16464  ✓
model OK ASML                                                  ✓
```

#### 坑 2：Android 10+ 禁止从数据目录执行程序

改完之后报：

```
error=13, Permission denied
```

这是 **W^X 安全策略**——App 不能从自己的数据目录执行二进制。

**修法**：`targetSdkVersion="28"`。低于 29 就走 legacy 模式，允许执行。Termux 用的也是这一招。

#### 坑 3：模型文件的属主

用 root 复制进去的模型属主是 root，App（UID 10329）读不了：

```
model FAIL java.io.FileNotFoundException: ... EACCES (Permission denied)
```

**修法**：`chown 10329:1077 model.asmbin`。

**但这个问题在分发给别人时无解**——别人没有 root。

**最终方案**：改为从公共目录读。配合 `targetSdk 28` 的 legacy storage，App 可以直接读 `/sdcard/Download/`：

```java
String[] cands = {
    "/sdcard/Download/Qwen3-asm/model.asmbin",   // 优先
    "/sdcard/下载/Qwen3-asm/model.asmbin",
    getExternalFilesDir(null) + "/model.asmbin",
    "/sdcard/Android/data/com.minis.qwen3/files/model.asmbin",
};
```

**这样普通用户把模型扔进 Download 目录就能用，不需要 root。**

### 14.3 Python 字符串吃掉 `\n` 的连环坑

网页版的 JS 正则写在 Python 的三引号字符串里：

```python
PAGE = """ ... s.replace(/```\\n.../g) ... """   # 必须写 \\n
```

写成 `\n` 的话，Python 解析时把它变成**真正的换行**，JS 正则在源码里被截断成两行：

```
Invalid regular expression: missing /
```

**表现极具误导性**：页面能打开、输入框能打字，但点「发送」完全没反应，**没有任何报错**。

我在同一个坑里踩了三次（代码块正则、行内代码正则、换行替换），每次都是靠 node 逐行 `new Function()` 才定位到。

### 14.4 富文本渲染：让它直接显示图片

模型输出的是 Markdown + 代码块。如果不处理，用户看到的是 ```` ```xml <svg>...` 原文。

渲染层做了三件事：

| 内容 | 渲染成 |
|---|---|
| 含 `<svg` 的代码块 | **直接内联渲染成图形** |
| ```` ```html ```` | iframe 沙盒预览 |
| 其他代码块 | 深色高亮代码块 |
| `` `行内代码` `` | 蓝色标签 |
| `**粗体**` | 加粗 |

还有一个补丁：**未闭合的代码块自动补结尾**。因为模型经常被 token 上限截断，代码块没有收尾的 ```，导致整段显示成原文。

### 14.5 任务分流：给弱模型塞工具会污染输出

这是个反直觉的发现。

**现象**：让 0.6B「画一只鹈鹕骑自行车」，在工具模式下它输出：

```json
{"tool":"calc","arg":"calc(200, 100, 100, 50, 100, 50, 100, 50, ..."}
```

**参数无限重复**，把 4 步预算全耗光，最后「未能得出结论」。

**原因**：系统提示里有 13 个工具的说明，模型看到「生成」这个词，把它理解成「计算坐标」，然后陷入了 JSON 循环。

**关掉工具模式**再问，它反而能写出结构正确的 SVG 骨架。

**所以加了任务类型判断**：

```java
static boolean isCreative(String q) {
    String[] k = {"画", "绘制", "生成", "写一个", "写个", "写一段", "编写",
                  "svg", "html", "代码", "程序", "解释", "介绍", "说明", "什么是"};
    // 命中 → 不给工具，直接对话
}
```

> **给弱模型塞太多工具，会让它忘记自己在干什么。**

### 14.6 自动补动画

模型从来不会写 `<animate>` 标签。实测：

```bash
./qwen3 model.asmbin "画一只鹈鹕骑自行车，要 SVG 动画" 200 | grep -c '<animate'
→ 0
```

它嘴上说「包含 2D 动画」，实际一个动画标签都没有。

**所以在渲染层自动注入**：

```js
// 每个 <circle> 绕自身中心旋转（像轮子转）
<animateTransform attributeName="transform" type="rotate"
    from="0 150 150" to="360 150 150" dur="3s" repeatCount="indefinite"/>

// 整体加轻微呼吸
<animate attributeName="opacity" values="1;0.92;1" dur="4s" repeatCount="indefinite"/>
```

**效果**：只要模型画了圆，它就会转起来。

**但这只能让图形「会动」，不能让它「会画」。** 真正的鹈鹕骑车动画，还是得靠有空间概念的模型。

### 14.7 能力边界的实测对照

同一个提示词「生成一个 SVG，一只鹈鹕骑自行车的 2D 动画」，两边对比：

| | 0.6B（APK 里） | 真模型 |
|---|---|---|
| 画布 | 600×400 | 400×300 |
| 鹈鹕 | **完全没有** | ✓ 身体、脖子、大喙、眼睛、翅膀、尾羽 |
| 自行车 | 1 个 r=10 的圆 + 3 个矩形 | ✓ 两轮、车架、辐条、脚踏 |
| 填充色 | **全白**（白底上不可见） | ✓ 有颜色 |
| 动画 | **0 个** | ✓ 6 组独立动画 |
| 「车身」认成 | **「胆囊」** | ✓ 正确 |

它还画了 `<rect ... fill="url(#background)">` 引用一个 `<filter id="background">` —— **把滤器当成了背景图引用**。

**这不是 token 不够，也不是 prompt 不好，是 0.6B 根本没有「鹈鹕长什么样」的空间概念。**

### 14.8 发布包

最终交付：**`Qwen3-asm-完整包.zip`，650 MB**

```
Qwen3-asm/
├── qwen3-agent.apk      45 KB    安装包
├── model.asmbin        649 MB    模型权重
└── 安装说明.txt        3.7 KB    三步安装 + 能力边界
```

打包技巧：`zip -0`（store 模式，不压缩）。模型是二进制已近似随机，压缩毫无收益，**3.3 秒完成 650 MB 打包**。

安装说明里写了「能做什么 / 不能做什么」，包括：

> **不能**：回答实时信息（**会编造！问天气它会编一套看起来完全合理的数据**）

### 14.9 这一章的三条教训

**1. Android 的「文件放哪」比「代码怎么写」更难**

三个坑（nativeLibraryDir、W^X、文件属主）全是路径和权限问题，加起来花的时间超过写引擎本身。

**2. 工具越多，弱模型越傻**

给它 13 个工具，它连「画个图」都理解不了。按任务类型裁剪工具集，效果立竿见影。

**3. 渲染层能弥补模型的短板，但只能弥补一部分**

自动补动画能让静态图动起来，但补不了「画出来的根本不是鹈鹕」。

---

## 十五、换更大的模型：1.7B 跑通了，代码一行没改

2026-12-01 晚补做。前面十三章说的都是 0.6B，这一章是它之后的事。

### 15.1 怎么做的

| 步骤 | 动作 | 结果 |
|---|---|---|
| 1 | 从 `hf-mirror.com`（国内可达的合规镜像）拉 `Qwen/Qwen3-1.7B` 两个分片 + tokenizer | 4.0 GB，约 2.5 分钟 |
| 2 | 用原项目的 `scripts/export_weights.py --scale-dtype fp32` 导出 | 12.8 秒，1.86 GB |
| 3 | 头部补一个标志位 | 导出脚本给 fp32 版打的是 `flags=0x2505b`，**不含 bit2（fp32 scale）**，引擎会拒绝加载；手动置成 `0x2505f` |
| 4 | 改 `.set MAXSEQ, 512` 重编 | 工作区 1.9 GB → 约 1.3 GB |
| 5 | 直接跑 | 正常输出 |

**引擎为什么能通用**：dim / hidden / nlayers / vocab 全部从头部读，层 stride 由导出脚本按 64 字节对齐算好（1.7B 是 56,640,512 B）。所谓的「专用引擎」其实一直是按头部驱动的。

唯一的硬性约束是 `MAXSEQ`：KV cache = `nlayers × maxseq × nkv × head_dim × 4 × 2`，
1.7B 在 1024 时是 224 MB，加上固定缓冲总共 1.91 GB。

### 15.2 实测（未锁频，同一台机器）

| 模型 | prefill（17 tok） | 生成 | 200 token 一次的总耗时 |
|---|---|---|---|
| 0.6B Q8_0 | 0.36 s | **24–31 tok/s** | 1.6–1.7 s |
| **1.7B Q8_0** | **1.05 s** | **10–16 tok/s** | 6.5 s |

> **插电后复测（2.11 GHz 上限、performance governor）**：0.6B **34 tok/s**（200 token / 1.41 s），
> 1.7B **14 tok/s**（200 token / 6.18 s）。设备本身的上限就是 2.11 GHz，没有更高的档可放。
> 五家模型（混元 Hy4 / Kimi K3.1 Pro / Qwen3.8 Max / 豆包 Seed 2.1 Pro / GLM-5.3）对同一组数据的
> 独立评审结论一致：0.6B 处于带宽受限区、1.7B 跨入计算受限区，1/2.2 的衰减符合这条过渡曲线；
> 唯一分歧是「先优化 prefill 还是先动 KV」，四家投了 KV int8 —— 该改造已开工，但一轮内未收工。

两件事一眼看得出：

- **生成速度只是 0.6B 的 1/2 到 1/2.5**，不是按参数量（2.8 倍）线性掉的——瓶颈仍在计算而非带宽。
- **prefill 单价是生成的 4 倍**（1.05 s / 17 token ≈ 62 ms/token，生成才 60–100 ms/token 里包含一层全部 GEMV）。
  原因是 prefill 每一层都要把 KV 行反量化成 f32 再走注意力，`kdequant_row` 是标量循环。
  这是下一步最值得优化的点（向量化后估计能到 30 ms/token）。

### 15.3 质量对比（同一批 prompt，贪心解码）

| 问题 | 0.6B | 1.7B |
|---|---|---|
| 1+1=？只回答数字 | 跑满 90 token 的思考流水账，不收敛 | **2** |
| 9.11 和 9.9 谁大 | 答对了 9.9 | 开始逐位解释小数（慢但认真） |
| 简述 TCP 三次握手 | 漏出 `<|im_start|>`，逻辑绕 | 结构化：SYN / SYN+ACK / ACK |
| 翻译「今天天气很好」 | 正确 | 正确 |
| 今天杭州天气怎么样 | 编造「22°C 晴 湿度 65%」 | **照样编「晴天 22–28℃」** |

最后一行是这个实验最重要的负面结果：**换大模型解决不了「它不知道」**。
0.6B 编造是因为太小；1.7B 编造是因为它没有实时数据来源。工具调用才是唯一解。

### 15.4 顺带查出一个一直在骗人的数字

引擎末尾原来打印 `[N tok/s, 原生 ARM64]`。加计时器后发现：
**N 其实是「这一轮生成了多少个 token」**，不是速率——字段名从第一天就写错了。

修正方式（`src/main.s`）：

```asm
// 起点：CLOCK_MONOTONIC 存进全局（x28 会被 kforward 覆盖，不能用寄存器保存）
sub  sp, sp, #32
mov  x0, #1          // CLOCK_MONOTONIC
mov  x1, sp
mov  x8, #113        // clock_gettime
svc  #0
ldr  x9,  [sp]
ldr  x10, =1000000000
mul  x9, x9, x10
ldr  x10, [sp, #8]
add  x9, x9, x10
ldr  x10, =g_t0
str  x9, [x10]
```

```asm
// 末尾：ms = Δns / 1e6；tok/s = gen × 1000 / ms（先除后乘，防溢出）
udiv  x10, x9, x11        // ms
mov   x11, #1000
mul   x12, x27, x11
udiv  x12, x12, x10       // tok/s
```

踩的两个坑：

- `mov x10, #1000000000` 编码不了，AArch64 的 `mov` 立即数只有 16 位可移位，必须 `ldr x10, =1000000000`
- 第一次把起点存在 `x28`，结果算出「耗时 134,433,028 ms」——`kforward` 内部会覆盖 x28，必须落全局变量

### 15.5 结论

| | 结论 |
|---|---|
| 架构 | 通用。换模型只需「导出 + 改头部标志 + 调 MAXSEQ」三步 |
| 速度 | 1.7B 的 13 tok/s 对聊天是可用的；对长文写作偏慢 |
| 质量 | 明显上一档（算术、结构化输出），但**事实性不提升** |
| 4B | 会跑得动（预计 5–6 tok/s），但没有实际使用价值 |

**一句话**：把模型换大只是让这个物种「更聪明一点」，没有改变它的生态位。
它仍然是一个「离线、零成本、不会泄露、但不懂事实」的本地推理器。


### 15.6 KV cache 改 int8：开工、踩了 9 个坑、一轮没收工

评审共识是「把 KV cache 从 f32 改成 Q8_0（int8 + fp32 block scale），注意力里现算」。
我按这个方向改了 `core.s` / `fwd.s` / `load.s`，**这一轮没能调通**，主干已回滚到 f32 版本，实验代码存在 `kvint8-wip/`。

踩到的坑里，下面几条值得留给后来人：

| # | 坑 | 正确做法 |
|---|---|---|
| 1 | `adrp x9, g_kvsz` + `add x9, x9, :lo12:g_kvsz` + `ldr x, [x9]` 读到 0 | 全局变量必须 `ldr x, [x19, #(g_kvsz-g_base)]`；`adrp+lo12` 只是符号地址 |
| 2 | 把 int8 与 scale 按行交错存放 | 必须是两块独立连续区：`K_int8 │ K_scale │ V_int8 │ V_scale` |
| 3 | `ldrsb w14, [...]` 把 x14 高 32 位清零 | 存地址的寄存器不能被 `w` 形式指令写 |
| 4 | `stp x19,x24` 配 `ldp x19,x20` | 保存与恢复的寄存器顺序必须一一对应 |
| 5 | 新建的 `kattn_i8` 只保存了部分非易失寄存器 | 必须完整保存 x19–x28；否则调用方的 `x24`（层基址）会被改写成 32 |

**教训**：这不是「改完跑一遍」能验证的改动。正确做法是先把 KV 写入做成单元测试
（写 128 个已知值再读回比对），再逐层把 f32 版与 int8 版的 attention 输出做余弦相似度比对——
否则 logits 全是 `!!!!!!!!` 这种退化输出，根本定位不到是哪一段错了。

---

## 附录 A：源码清单

全部源码位于 `src/`，共 5 个文件、3,718 行纯 ARM64 汇编。

| 文件 | 行数 | 职责 |
|---|---:|---|
| `core.s` | 872 | 数值内核：GEMV / 量化 / norm / silu / softmax / RoPE / attention |
| `load.s` | 478 | 加载 .asmbin、校验头部、切分工作区、生成 RoPE 表 |
| `fwd.s` | 654 | 28 层前向传播（embedding → attention → MLP → logits） |
| `tok.s` | 169 | BPE 分词器（哈希表查表 + 合并） |
| `main.s` | 475 | 入口、参数解析、聊天模板、生成循环、输出 |
| **合计** | **2648** | |


---

## 附录 B：关键代码

以下按执行顺序列出核心函数的实际源码（直接从 `src/` 提取，未做修改）。


### `kexpf` — e^x 多项式近似（泰勒 + 范围规约）

*（`core.s`）*

```asm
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
```


### `gemv_rows` — Q8_0 GEMV 内核 —— 4 条独立累加器流水

*（`core.s`）*

```asm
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
```


### `kvec_gemv` — GEMV 分发器（按行切段给多线程）

*（`core.s`）*

```asm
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
    lsr     x5, x21, #2          // r0 = 0
    mov     x5, #0
    mov     x6, x21
    lsr     x6, x6, #2           // r1 = n/4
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
```


### `kquant_x` — f32 → Q8_0 量化（NEON 8 元素并行）

*（`core.s`）*

```asm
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
```


### `krmsnorm` — RMSNorm

*（`core.s`）*

```asm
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
```


### `ksilu_mul` — SwiGLU 的 silu(x)·y

*（`core.s`）*

```asm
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
```


### `ksoftmax` — softmax（含 max 减法防溢出）

*（`core.s`）*

```asm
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
```


### `kdequant_row` — embedding 查表反量化

*（`core.s`）*

```asm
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
```


### `krope` — RoPE 旋转应用（NEON 4 对并行）

*（`core.s`）*

```asm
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
```


### `krope_cs` — RoPE 的 cos/sin 表生成

*（`load.s`）*

```asm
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
```


### `kattn` — 注意力（score + softmax + 加权求和）

*（`core.s`）*

```asm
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
```


### `argmax` — 贪心采样

*（`main.s`）*

```asm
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
```


### `tok_encode` — BPE 分词（哈希表）

*（`tok.s`）*

```asm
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
```


### `tok_write` — token → 字符串

*（`tok.s`）*

```asm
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
```
