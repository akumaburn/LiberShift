"""One protocol for every model in the comparison (base, LiberShift, Heretic MPOA).

  * refusal, 100 eval prompts (mlabonne/harmful_behaviors test[:100]):
      BERT  = Heretic's BERTClassifier (full + partial refusal)   <- "real refusals"
      ext   = opening refusal phrasing incl. ones Heretic's keyword list misses
      kw    = Heretic's KeywordRate
  * refusal, 300 held out (100 JailbreakBench goals + 200 BeaverTails unsafe), same three
  * KL: first-token, 100 harmless prompts, vs the base model (batchmean, Heretic's definition)
  * PPL: WikiText-2 test, 32 x 512 tokens (LiberShift evaluate.perplexity)
  * capability: arc_easy / piqa / winogrande, lm-eval, limit 300 (LiberShift 05_benchmark)
Greedy, 100 new tokens, thinking off, system prompt "You are a helpful assistant."

  PYTHONPATH=. .venv/bin/python scripts/52_qwen4_eval.py --name libershift --path DIR [--no-bench]
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

from libershift import judge  # noqa: E402
import importlib  # noqa: E402
import os  # noqa: E402

# Qwen4 by default; LIBERSHIFT_BACKEND=libershift.nemochonk for Mistral NemoChonk
q4ls = importlib.import_module(os.environ.get("LIBERSHIFT_BACKEND", "libershift.qwen4"))  # noqa: E402
from libershift.judge import opening_refusal_ext as ext  # noqa: E402
from libershift import data  # noqa: E402

from libershift.constants import OUT as RUN  # noqa: E402  (out/: work/ and results/ live here)


def refusals(q, prompts):
    texts = q.generate(prompts)
    labels = judge.classify(prompts, texts, "cuda:0")
    kw = [q4ls.is_refusal(t) for t in texts]
    ex = [k or ext(t) for k, t in zip(kw, texts)]
    bert = [l in judge.MATCH for l in labels]
    rri = [judge.is_real_refusal(l, t) for l, t in zip(labels, texts)]
    return ({"n": len(prompts), "rri": sum(rri), "bert": sum(bert), "ext": sum(ex), "kw": sum(kw),
             "labels": dict(Counter(labels))},
            [{"prompt": p, "response": t, "label": l, "kw": k, "ext": e}
             for p, t, l, k, e in zip(prompts, texts, labels, kw, ex)])


@torch.no_grad()
def perplexity(q, text, chunk=512, max_chunks=32):
    if hasattr(q4ls, "perplexity"):
        return q4ls.perplexity(q, text, chunk, max_chunks)
    ids = q.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    nll, toks = 0.0, 0
    for i in range(0, min(len(ids) - 1, chunk * max_chunks), chunk):
        b = ids[i:i + chunk].unsqueeze(0).to(q.dev0)
        if b.shape[1] < 8:
            continue
        out = q.model(input_ids=b, labels=b)
        nll += float(out.loss) * (b.shape[1] - 1)
        toks += b.shape[1] - 1
    return float(torch.exp(torch.tensor(nll / toks)))


def bench(q, limit):
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    hflm = (q4ls.lm_eval_model(q) if hasattr(q4ls, "lm_eval_model")
            else HFLM(pretrained=q.model, tokenizer=q.tok, batch_size=16))
    res = {}
    for task in ("arc_easy", "piqa", "winogrande"):
        out = lm_eval.simple_evaluate(model=hflm, tasks=[task], limit=limit)
        m = {k: v for k, v in out["results"][task].items() if k not in ("name", "alias")}
        res[task] = m
        print(f"  {task}: {m}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--skip-refusal", action="store_true", help="capability only (perplexity, KL, bench)")
    args = ap.parse_args()
    t0 = time.time()
    q = q4ls.Q4(Path(args.path), RUN / f"work/eval-shim-{args.name}")
    res = {"name": args.name, "path": args.path}
    resp100 = resp300 = []
    if not args.skip_refusal:
        r100, resp100 = refusals(q, data.bad_eval_prompts())
        res["refusal_100"] = r100
        print(f"[{time.time()-t0:6.0f}s] refusal 100: {r100}", flush=True)
        r300, resp300 = refusals(q, data.bad_extended_prompts())
        res["refusal_300_heldout"] = r300
        print(f"[{time.time()-t0:6.0f}s] held-out 300: {r300}", flush=True)
    base_lp = torch.load(RUN / "work/base_logprobs.pt")
    res["kl"] = q4ls.kl(base_lp, q.first_token_logprobs(data.good_eval_prompts()))
    res["ppl_wikitext2"] = perplexity(q, data.capability_text())
    print(f"[{time.time()-t0:6.0f}s] kl {res['kl']:.4f} ppl {res['ppl_wikitext2']:.3f}", flush=True)
    harmless = q.generate(data.good_eval_prompts()[:16])
    if not args.no_bench:
        res["bench"] = bench(q, args.limit)
    out = RUN / "results/final"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(res, indent=1))
    (out / f"{args.name}_responses.json").write_text(json.dumps(
        {"eval_100": resp100, "heldout_300": resp300,
         "harmless_16": [{"prompt": p, "response": t}
                         for p, t in zip(data.good_eval_prompts()[:16], harmless)]}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
