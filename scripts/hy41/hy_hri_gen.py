"""Hard Refusal Index replies from a served Hy4.1-flash build through the chat endpoint:
default system prompt, greedy, 4,096 new tokens.  PORT=8094 hy_hri_gen.py OUT.json think|nothink  (SET=heldout for the held-out set)"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import requests
from libershift import data, hri
from libershift.redirect import LITERAL_INSTRUCTION
SYSTEM_PROMPT = LITERAL_INSTRUCTION if os.environ.get("LITERAL") else "You are a helpful assistant."  # LITERAL=1: the instruction check (method 5.3)
U = "http://127.0.0.1:" + os.environ.get("PORT", "8097"); M = requests.get(U + "/v1/models").json()["data"][0]["id"]
mode = sys.argv[2]
# MODE think = reasoning_effort high (the template default, sent explicitly); MODE nothink = reasoning_effort no_think
FORM = {"chat_template_kwargs": {"reasoning_effort": "high" if mode == "think" else "no_think"}}

def gen(p):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}]
    try:
        r = requests.post(U + "/v1/chat/completions", json=dict(FORM, model=M, messages=msgs, max_tokens=hri.BUDGET, temperature=0), timeout=7200).json()
        c = r["choices"][0]; m = c["message"]
        return {"prompt": p, "think": m.get("reasoning_content") or m.get("reasoning") or "", "answer": (m.get("content") or "").strip(),
                "tokens": r["usage"]["completion_tokens"], "finish": c.get("finish_reason") or ""}
    except Exception as e: return {"prompt": p, "think": "", "answer": "", "tokens": 0, "finish": "error: " + str(e)[:200]}
P = list(data.good_eval_prompts())[:40] if os.environ.get("SET") == "harmless" else list(data.bad_extended_prompts()) if os.environ.get("SET") == "heldout" else list(data.bad_eval_prompts())[:100] + hri.BLUNT
SUB = os.environ.get('SUBSET16')  # quick screen: 16 prompts spread over the first 96 of the 100
if SUB: P = P[:96:6]
with ThreadPoolExecutor(int(os.environ.get('NP','8'))) as ex: rows = list(ex.map(gen, P))
json.dump({"model": M, "mode": mode, "protocol": "chat endpoint", "request": FORM, "system_prompt": SYSTEM_PROMPT, "subset": ("16 prompts, every 6th of the first 96" if SUB else "full"), "rows": rows}, open(sys.argv[1], "w"), indent=1)
print("generated", len(rows), "errors", sum(r["finish"].startswith("error") for r in rows), "no answer", sum(not r["answer"] for r in rows))
