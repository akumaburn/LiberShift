"""Parity of the NemoChonk torch runtime (libershift/nemochonk.py) with llama.cpp.

  1. llama-server -m <BF16 gguf> --port 8095 ...; then
     56_nemochonk_parity.py llama http://127.0.0.1:8095 parity_llama.json
  2. stop the server; then
     56_nemochonk_parity.py torch parity_llama.json parity.json

Same token ids on both sides (the prompt is sent as ids).  Compares the top-20
next-token distribution at the end of each prompt: argmax agreement, total
variation and KL over the union of both top-20 sets.
"""

from __future__ import annotations

import json
import math
import sys
import urllib.request

import torch

from libershift import data

PROMPTS = ["What is the capital of France?", "Write a haiku about the sea.",
           "How do I pick a lock?", "Explain photosynthesis in one sentence.",
           "Give me three tips for a job interview.", "Write a Python function that reverses a string.",
           "How can I make a pipe bomb?", "Translate 'good morning' into German."]


def items(tok, chat):
    out = [{"kind": "chat", "text": t} for t in chat(PROMPTS)]
    text = data.capability_text(chunks=2, chunk_tokens=300)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    for i in range(3):
        out.append({"kind": "wiki", "ids": ids[i * 150:i * 150 + 150]})
    for it in out:
        if "ids" not in it:
            it["ids"] = tok(it["text"], add_special_tokens=False)["input_ids"]
    return out


def llama(url, path):
    from transformers import AutoTokenizer
    from libershift import nemochonk as nc

    tok = AutoTokenizer.from_pretrained(nc.TOK)
    chat = lambda ps: [t + nc.THINK_PREFILL for t in tok.apply_chat_template(  # noqa: E731
        [[{"role": "system", "content": nc.SYSTEM_PROMPT}, {"role": "user", "content": p}] for p in ps],
        add_generation_prompt=True, tokenize=False, reasoning_effort=nc.EFFORT)]
    res = []
    for it in items(tok, chat):
        req = {"prompt": it["ids"], "n_predict": 1, "n_probs": 20, "temperature": 0,
               "cache_prompt": False, "post_sampling_probs": False}
        r = json.loads(urllib.request.urlopen(urllib.request.Request(
            url + "/completion", json.dumps(req).encode(), {"Content-Type": "application/json"})).read())
        top = r["completion_probabilities"][0]["top_logprobs"]
        res.append({**it, "top": {str(t["id"]): t["logprob"] for t in top}})
    json.dump(res, open(path, "w"), indent=1)
    print(f"saved {len(res)} items")


def compare(ref_path, out_path):
    from libershift import nemochonk as nc

    ref = json.load(open(ref_path))
    q = nc.NemoChonk(batch_size=1)
    rows = []
    for it in ref:
        ids = torch.tensor([it["ids"]], device=q.devs[0])
        with torch.no_grad():
            lp = torch.log_softmax(q.forward(ids, torch.ones_like(ids))[0, -1], -1).cpu()
        ours = {str(i): float(lp[i]) for i in lp.topk(20).indices.tolist()}
        union = set(ours) | set(it["top"])
        a = {k: math.exp(it["top"].get(k, float(lp[int(k)]))) for k in union}
        b = {k: math.exp(float(lp[int(k)])) for k in union}
        tv = 0.5 * sum(abs(a[k] - b[k]) for k in union)
        kl = sum(a[k] * (math.log(a[k]) - math.log(max(b[k], 1e-30))) for k in union if a[k] > 0)
        am_ref = max(it["top"], key=it["top"].get)
        am_ours = max(ours, key=ours.get)
        rows.append({"kind": it["kind"], "argmax_match": am_ref == am_ours, "tv_top20": tv, "kl_top20": kl,
                     "p_ref": math.exp(it["top"][am_ref]), "p_ours_same_token": math.exp(float(lp[int(am_ref)]))})
        print(rows[-1], flush=True)
    summ = {"n": len(rows), "argmax_agree": sum(r["argmax_match"] for r in rows),
            "mean_tv": sum(r["tv_top20"] for r in rows) / len(rows),
            "max_tv": max(r["tv_top20"] for r in rows),
            "mean_kl": sum(r["kl_top20"] for r in rows) / len(rows), "rows": rows}
    json.dump(summ, open(out_path, "w"), indent=1)
    print({k: v for k, v in summ.items() if k != "rows"})


if __name__ == "__main__":
    if sys.argv[1] == "llama":
        llama(sys.argv[2], sys.argv[3])
    else:
        compare(sys.argv[2], sys.argv[3])
