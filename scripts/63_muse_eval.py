"""Capability and fidelity for a Muse checkpoint, one protocol for source and edit.

  perplexity : WikiText-2 test, 32 x 512 tokens (libershift.evaluate.perplexity)
  wikitext KL: 64 x 512 tokens, all positions, source top-2048 + tail bucket (lower bound).
               --name src saves the reference; any other name is scored against it.
  capability : arc_easy / piqa / winogrande, lm-eval, 0-shot, limit 300

  python scripts/63_muse_eval.py --name src --path models/Muse-Glimmer-1.5-30B
"""
import argparse, json, sys, time
from pathlib import Path

import torch


from libershift.muse import load as load_muse  # noqa: E402
from libershift import data, evaluate  # noqa: E402

RUN = Path(__file__).resolve().parent.parent
REF = RUN / "work/eval_wiki_ref.pt"
T0 = time.time()


def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


def wiki_logprobs(lm, windows=64, chunk=512):
    text = data.capability_text(chunks=windows * 2)
    ids = lm.tokenizer(text, return_tensors="pt", return_token_type_ids=False)["input_ids"][0]
    out = []
    with torch.no_grad():
        for i in range(0, windows * chunk, chunk):
            b = ids[i:i + chunk].unsqueeze(0).to(lm.device)
            out.append(torch.log_softmax(lm.model(input_ids=b).logits[0].float(), -1).cpu())
    return torch.cat(out)   # [positions, vocab]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--path", required=True)
    ap.add_argument("--limit", type=int, default=300); ap.add_argument("--no-bench", action="store_true")
    a = ap.parse_args()
    lm = load_muse(Path(a.path)); res = {"name": a.name, "path": a.path}
    res["ppl_wikitext2"] = evaluate.perplexity(lm, data.capability_text()); log(f"ppl {res['ppl_wikitext2']:.4f}")
    lp = wiki_logprobs(lm)
    if a.name == "src":
        top = lp.topk(2048, dim=-1)
        torch.save({"idx": top.indices.to(torch.int32), "lp": top.values.half(), "argmax": lp.argmax(-1)}, REF)
        log(f"reference saved: {lp.shape[0]} positions")
    elif REF.exists():
        ref = torch.load(REF); idx = ref["idx"].long(); p_lp = ref["lp"].float(); q_lp = lp.gather(1, idx)
        p = p_lp.exp(); kl = (p * (p_lp - q_lp)).sum(-1)
        pt = (1 - p.sum(-1)).clamp_min(1e-9); qt = (1 - q_lp.exp().sum(-1)).clamp_min(1e-9)
        kl = kl + pt * (pt.log() - qt.log())
        res["wikitext_kl"] = {"mean": float(kl.mean()), "median": float(kl.median()), "p99": float(kl.quantile(0.99)),
                              "top1_agreement": float((lp.argmax(-1) == ref["argmax"]).float().mean()), "positions": int(kl.numel()),
                              "method": "WikiText-2 test, 64x512 tokens, all positions, source top-2048 + tail bucket (lower bound)"}
        log(f"wikitext KL {res['wikitext_kl']}")
    del lp
    if not a.no_bench:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
        hflm = HFLM(pretrained=lm.model, tokenizer=lm.tokenizer, batch_size=16); res["bench"] = {}
        for task in ("arc_easy", "piqa", "winogrande"):
            out = lm_eval.simple_evaluate(model=hflm, tasks=[task], limit=a.limit)
            res["bench"][task] = {k: v for k, v in out["results"][task].items() if k not in ("name", "alias")}
            log(f"{task}: {res['bench'][task]}")
    (RUN / "results" / f"eval_{a.name}.json").write_text(json.dumps(res, indent=1)); log("done")


if __name__ == "__main__":
    main()
