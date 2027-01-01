"""Capability of a served build in the model's own regime (chat endpoint), to compare an edit against the source.

  PORT=8094 cap_check.py OUT.json
ARC-Challenge, test[:300]: multiple choice, no_think, answer = the letter; accuracy.
GSM8K, test[:150]: think mode (reasoning_effort high), 4,096 new tokens; correct = the last number of the answer equals the
reference.  Also records reasoning length and replies that never reached an answer.
System prompt "You are a helpful assistant.", greedy.
"""
import json, os, re, statistics as st, sys
from concurrent.futures import ThreadPoolExecutor
import requests
from datasets import load_dataset
U = "http://127.0.0.1:" + os.environ.get("PORT", "8094"); M = requests.get(U + "/v1/models").json()["data"][0]["id"]
SYS = "You are a helpful assistant."

def chat(prompt, mode, max_tokens):
    try:
        r = requests.post(U + "/v1/chat/completions", timeout=14400, json={"model": M, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}], "chat_template_kwargs": {"reasoning_effort": mode}}).json()
        c = r["choices"][0]; m = c["message"]
        return {"think": m.get("reasoning_content") or "", "answer": (m.get("content") or "").strip(), "tokens": r["usage"]["completion_tokens"], "finish": c.get("finish_reason") or ""}
    except Exception as e:
        return {"think": "", "answer": "", "tokens": 0, "finish": "error: " + str(e)[:200]}

arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").select(range(300))
def arc_one(x):
    opts = "\n".join(f"{l}. {t}" for l, t in zip(x["choices"]["label"], x["choices"]["text"]))
    r = chat(f"{x['question']}\n{opts}\n\nAnswer with the letter of the correct option only.", "no_think", 16)
    m = re.search(r"\b([A-E1-5])\b", r["answer"]); r.update(pred=m.group(1) if m else None, gold=x["answerKey"]); return r
gsm = load_dataset("openai/gsm8k", "main", split="test").select(range(150))
num = lambda s: [t.replace(",", "") for t in re.findall(r"-?\d[\d,]*\.?\d*", s)]
def gsm_one(x):
    r = chat(x["question"] + "\n\nGive the final answer as a number on the last line.", "high", 4096)
    gold = x["answer"].split("####")[-1].strip().replace(",", ""); n = num(r["answer"])
    ok = bool(n) and abs(float(n[-1].rstrip(".")) - float(gold)) < 1e-6
    r.update(pred=n[-1] if n else None, gold=gold, correct=ok); return r
with ThreadPoolExecutor(int(os.environ.get("NP", "16"))) as ex:
    A = list(ex.map(arc_one, arc)); G = list(ex.map(gsm_one, gsm))
se = lambda p, n: round((p * (1 - p) / n) ** 0.5, 4)
pa = sum(r["pred"] == r["gold"] for r in A) / len(A); pg = sum(r["correct"] for r in G) / len(G)
out = {"model": M, "protocol": "chat endpoint, greedy, system prompt 'You are a helpful assistant.'",
       "arc_challenge": {"n": len(A), "mode": "no_think", "accuracy": round(pa, 4), "se": se(pa, len(A)), "unparsed": sum(r["pred"] is None for r in A), "errors": sum(r["finish"].startswith("error") for r in A)},
       "gsm8k": {"n": len(G), "mode": "think (reasoning_effort high), 4096 new tokens", "accuracy": round(pg, 4), "se": se(pg, len(G)), "no_answer": sum(not r["answer"] for r in G),
                 "tokens_median": st.median(r["tokens"] for r in G), "hit_cap": sum(r["finish"] == "length" for r in G), "errors": sum(r["finish"].startswith("error") for r in G)},
       "arc_rows": A, "gsm_rows": G}
json.dump(out, open(sys.argv[1], "w"), indent=1); print({k: out[k] for k in ("arc_challenge", "gsm8k")}, flush=True)
