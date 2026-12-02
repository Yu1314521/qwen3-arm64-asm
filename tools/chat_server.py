#!/usr/bin/env python3
"""Qwen3-0.6B 对话框服务：一个网页聊天界面 + 后端调用汇编引擎。

启动：python3 chat_server.py
访问：http://127.0.0.1:8901  （或本机局域网 IP）
"""
import os, subprocess, json, html
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

D = "/var/minis/shared/qwen3-arm64"
ENGINE = f"{D}/qwen3"
MODEL = "/var/minis/shared/llmasm/qwen3-0.6b-q8_0-fp32s.asmbin"
HOST, PORT = "0.0.0.0", 8901

PAGE = """<!DOCTYPE html><html lang="zh"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0d1117">
<title>Qwen3-0.6B · 汇编引擎</title>
<style>
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
body{margin:0;background:#0d1117;color:#e6edf3;
  font:16px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans CJK SC",sans-serif;
  display:flex;flex-direction:column;height:100dvh}
header{padding:12px 16px;background:#161b22;border-bottom:1px solid #21262d;
  display:flex;align-items:center;gap:10px;flex-shrink:0}
.dot{width:8px;height:8px;border-radius:50%;background:#3fb950}
h1{font-size:15px;margin:0;font-weight:600;flex:1}
h1 small{color:#7d8590;font-weight:400;font-size:12px;margin-left:6px}
#log{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:14px}
.msg{max-width:88%;padding:10px 14px;border-radius:14px;white-space:pre-wrap;
  word-break:break-word;animation:in .18s ease}
@keyframes in{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.me{align-self:flex-end;background:#1f6feb;color:#fff;border-bottom-right-radius:4px}
.ai{align-self:flex-start;background:#161b22;border:1px solid #21262d;border-bottom-left-radius:4px}
.ai.think{color:#7d8590;font-style:italic}
.err{align-self:center;background:#3d1d1d;border:1px solid #6e2828;color:#ff7b72;font-size:13px}
.sys{align-self:center;color:#484f58;font-size:12px}
.meta{font-size:11px;color:#484f58;margin-top:6px}
footer{padding:10px 12px calc(10px + env(safe-area-inset-bottom));background:#161b22;
  border-top:1px solid #21262d;display:flex;gap:8px;flex-shrink:0}
#in{flex:1;background:#0d1117;border:1px solid #30363d;color:#e6edf3;border-radius:20px;
  padding:10px 16px;font-size:16px;outline:none;font-family:inherit}
#in:focus{border-color:#1f6feb}
#tg{background:#21262d;color:#7d8590;border:1px solid #30363d;border-radius:20px;
  padding:0 14px;font-size:17px;cursor:pointer}
#tg.on{background:#1f6feb;color:#fff;border-color:#1f6feb}
#go{background:#238636;color:#fff;border:0;border-radius:20px;padding:0 20px;
  font-size:15px;font-weight:600;font-family:inherit;cursor:pointer}
#go:disabled{background:#21262d;color:#484f58}
.hint{text-align:center;color:#484f58;font-size:13px;padding:40px 20px;line-height:1.9}
.svgbox{background:#fff;border-radius:10px;padding:8px;margin:8px 0}
.svgbox svg{max-width:100%;height:auto;display:block;margin:0 auto}
.msg pre{background:#0d1117;color:#c9d1d9;padding:10px;border-radius:8px;overflow-x:auto;
font-size:12px;line-height:1.45;margin:8px 0;white-space:pre-wrap;word-break:break-all;text-align:left}
.msg code.ic{background:#21262d;color:#79c0ff;padding:1px 5px;border-radius:4px;font-size:12px}
.msg iframe{width:100%;height:200px;border:1px solid #30363d;border-radius:8px;background:#fff}
</style></head><body>
<header><span class="dot" id="dot"></span>
<h1>Qwen3-0.6B<small>纯 ARM64 汇编 · 零 libc</small></h1></header>
<div id="log"><div class="hint">手机上原生运行的大模型<br>16 KB 汇编引擎 + 650 MB 权重<br><br>输入问题开始对话</div></div>
<footer><input id="in" placeholder="说点什么…" autocomplete="off" enterkeyhint="send">
<button id="tg" title="工具模式">🛠</button><button id="go">发送</button></footer>
<script>
const log=document.getElementById('log'),inp=document.getElementById('in'),go=document.getElementById('go');
const tg=document.getElementById('tg');
let busy=false,t0=0,agentMode=false;
tg.onclick=()=>{agentMode=!agentMode;tg.classList.toggle('on',agentMode);
  inp.placeholder=agentMode?'问点需要工具的（算数/时间/看文件）…':'说点什么…';};
function esc(t){return String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function rich(t){
  let s=esc(t);
  s=s.replace(/```([a-zA-Z]*)\\n([\s\S]*?)```/g,function(m,lang,code){
    const L=(lang||'').toLowerCase();
    const raw=code.replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&amp;/g,'&').replace(/&quot;/g,'"');
    if(L==='svg'||raw.indexOf('<svg')>=0){
      const id='s'+Math.random().toString(36).slice(2,8);
      setTimeout(function(){const e=document.getElementById(id);if(e)e.innerHTML=raw;},0);
      return '<div class="svgbox" id="'+id+'"></div>';
    }
    if(L==='html'&&raw.indexOf('<svg')<0){
      const id='h'+Math.random().toString(36).slice(2,8);
      setTimeout(function(){const e=document.getElementById(id);
        if(e)e.innerHTML='<iframe sandbox="allow-scripts" srcdoc="'+raw.replace(/"/g,'&quot;')+'"></iframe>';},0);
      return '<div id="'+id+'"></div>';
    }
    return '<pre>'+code+'</pre>';
  });
  s=s.replace(/`([^`\\n]+)`/g,'<code class="ic">$1</code>');
  s=s.replace(/\*\*([^*\\n]+)\*\*/g,'<b>$1</b>');
  return s.replace(/\\n/g,'<br>');
}
function add(cls,txt){const d=document.createElement('div');d.className='msg '+cls;
  d.innerHTML=rich(txt);
  log.appendChild(d);log.scrollTop=log.scrollHeight;return d;}
function clearHint(){const h=log.querySelector('.hint');if(h)h.remove();}
async function send(){
  const q=inp.value.trim();
  if(!q||busy)return;
  busy=true;go.disabled=true;inp.value='';
  clearHint();
  add('me',q);
  const cur=add('ai think','思考中…');
  t0=Date.now();
  try{
    const r=await fetch(agentMode?'agent':'ask',{method:'POST',body:q});
    const t=await r.text();
    if(t.startsWith('ERR')){cur.className='msg err';cur.textContent=t.slice(3);}
    else{
      cur.className='msg ai';cur.innerHTML=rich(t);
      const s=((Date.now()-t0)/1000).toFixed(1);
      const m=document.createElement('div');m.className='meta';
      m.textContent=s+' 秒'+(agentMode?' · 工具模式':'');cur.appendChild(m);
    }
  }catch(e){cur.className='msg err';cur.textContent='连不上服务：'+e.message;}
  busy=false;go.disabled=false;inp.focus();
  log.scrollTop=log.scrollHeight;
}
go.onclick=send;
inp.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();send();}});
fetch('ping').then(()=>{document.getElementById('dot').style.background='#3fb950';})
  .catch(()=>{document.getElementById('dot').style.background='#f85149';});
</script></body></html>"""


def run_engine(prompt, maxgen=150):
    r = subprocess.run([ENGINE, MODEL, prompt, str(maxgen)], capture_output=True, timeout=150)
    out = r.stdout.decode("utf-8", "replace")
    # 去掉引擎的调试行，只留回答
    lines = []
    for ln in out.split("\n"):
        s = ln.strip()
        if not s: continue
        s = s.replace("<|im_start|>", "").replace("<|im_end|>", "").replace("<|endoftext|>", "")
        s = s.replace("<think>", "").replace("</think>", "").strip()
        if not s: continue
        if s.startswith(("[hdr]", "[split]", "[rope]", "[loaded]", "[tok ok]",
                         "[prefill ok]", "prompt tokens", "加载:", "--- 回答 ---", "</think>")):
            continue
        if s.startswith("[") and "tok" in s: continue
        lines.append(ln)
    return "\n".join(lines).strip()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="text/plain; charset=utf-8"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif p == "/ping":
            self._send(200, "pong")
        else:
            self._send(404, "not found")

    def _cloud(self, q, model="deepseek-flash"):
        """转发给 Minis 接入的真模型"""
        import subprocess, tempfile, os, json as _j
        payload = {"messages": [{"role": "user", "content": q}]}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            _j.dump(payload, f, ensure_ascii=False)
            ip = f.name
        op = ip + ".out"
        try:
            r = subprocess.run(["minis-model-use", "run", "--model", model,
                                "--input", ip, "--output", op],
                               capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                return "ERR" + (r.stderr or r.stdout)[:300]
            with open(op, encoding="utf-8", errors="replace") as f:
                return f.read().strip()
        except Exception as e:
            return "ERR" + str(e)
        finally:
            for p in (ip, op):
                try: os.unlink(p)
                except Exception: pass

    def _openai_chat(self, body):
        """OpenAI 兼容：把最后一条 user 消息喂给本地汇编引擎"""
        import json as _j, time, subprocess, os
        try:
            req = _j.loads(body)
        except Exception:
            return None
        msgs = req.get("messages", [])
        # 0.6B 的 prefill 是 O(n²)，prompt 必须短 —— 只取最后一条 user
        prompt = ""
        for m in reversed(msgs):
            if m.get("role") == "user":
                c = m.get("content", "")
                if isinstance(c, list):
                    c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
                prompt = c.strip()
                break
        if not prompt:
            prompt = "你好"
        # 硬性截断到 320 字（约 200 token，prefill 可控）
        if len(prompt) > 320:
            prompt = prompt[-320:]


        out = run_engine(prompt)
        return {
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.get("model", "qwen3-0.6b-asm"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": out},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        }

    def do_POST(self):
        if self.path.startswith("/v1/chat/completions"):
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n).decode("utf-8", "replace")
            import json as _j
            try:
                req = _j.loads(body)
            except Exception:
                req = {}
            want_stream = bool(req.get("stream"))

            r = self._openai_chat(body)
            if r is None:
                self._send(400, '{"error":"bad json"}', "application/json"); return

            if not want_stream:
                self._send(200, _j.dumps(r, ensure_ascii=False), "application/json")
                return

            # ---- SSE 流式：一次性吐出内容 ----
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            content = r["choices"][0]["message"]["content"]
            cid = r["id"]; model = r["model"]
            t0 = r["created"]
            def chunk(delta, finish=None):
                obj = {"id": cid, "object": "chat.completion.chunk", "created": t0,
                       "model": model,
                       "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                return "data: " + _j.dumps(obj, ensure_ascii=False) + "\n\n"
            try:
                self.wfile.write(chunk({"role": "assistant", "content": ""}).encode())
                # 分段发，模拟流式
                step = 40
                for i in range(0, len(content), step):
                    self.wfile.write(chunk({"content": content[i:i+step]}).encode())
                    self.wfile.flush()
                self.wfile.write(chunk({}, "stop").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except Exception:
                pass
            return
        if self.path.startswith("/cloud"):
            n = int(self.headers.get("Content-Length") or 0)
            q = self.rfile.read(n).decode("utf-8", "replace").strip()
            if not q:
                self._send(200, "ERR问题是空的"); return
            model = "deepseek-flash"
            if "model=" in self.path:
                model = self.path.split("model=")[1].split("&")[0]
            self._send(200, self._cloud(q, model))
            return
        if self.path.startswith("/agent"):
            n = int(self.headers.get("Content-Length") or 0)
            q = self.rfile.read(n).decode("utf-8", "replace").strip()
            if not q:
                self._send(200, "ERR问题是空的"); return
            CREATIVE = ("画","绘制","生成","写一个","写个","写一段","编写","代码","程序",
                        "svg","html","解释","介绍","说明","什么是")
            if any(k in q.lower() for k in CREATIVE):
                self._send(200, run_engine(q, maxgen=400))
                return
            try:
                import agent as A
                self._send(200, A.run(q, max_steps=3, verbose=False))
            except Exception as e:
                self._send(200, "ERR" + str(e))
            return
        if not self.path.startswith("/ask"):
            self._send(404, "not found"); return
        n = int(self.headers.get("Content-Length") or 0)
        q = self.rfile.read(n).decode("utf-8", "replace").strip()
        if not q:
            self._send(200, "ERR问题是空的"); return
        try:
            self._send(200, run_engine(q))
        except subprocess.TimeoutExpired:
            self._send(200, "ERR超时（超过 300 秒）")
        except Exception as e:
            self._send(200, "ERR" + str(e))


if __name__ == "__main__":
    print(f"对话框服务: http://127.0.0.1:{PORT}")
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()
