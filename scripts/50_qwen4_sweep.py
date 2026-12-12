"""Config sweep on cached stats + gradient.  One model load, many edits.

Config string: "dir=plane:32,q=0.995,g=0.3,rank=efficiency,n=100"
  dir   plane:P (one direction everywhere, LiberShift default) | perlayer (r[l+1] for block l)
  q     fraction of atoms that get removal only; the rest also carry the target (1 = dense removal)
  g     gamma
  rank  efficiency (load / (|alpha| rms)) | load (raw load) -- LiberShift's 41_dense_hybrid --ranks
  n     harmful prompts (refusal); KL always on the 100 harmless prompts
  set   eval (harmful_behaviors test, default) | heldout (the 300 held-out prompts)

Objective: Heretic's BERT refusal classifier (full+partial); extended-marker and KeywordRate counts kept beside it.
Results append to results/sweep.json keyed by config string; done configs are skipped.

  PYTHONPATH=. .venv/bin/python scripts/50_qwen4_sweep.py "cfg1" "cfg2" ...
"""
import json
import sys
import time
from pathlib import Path

import torch

from libershift import qwen4 as q4ls  # noqa: E402
from libershift.judge import opening_refusal_ext as ext  # noqa: E402
from libershift import judge  # noqa: E402
from libershift import data  # noqa: E402
from libershift.redirect import target  # noqa: E402

from libershift.constants import OUT as RUN  # noqa: E402  (out/: work/ and results/ live here)
RES, WORK = RUN / "results", RUN / "work"
OUT = RES / "sweep.json"
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.0f}s] {m}", flush=True)


def parse(c):
    d = dict(kv.split("=") for kv in c.split(","))
    return {"dir": d.get("dir", "plane:32"), "q": float(d.get("q", 1)), "g": float(d.get("g", 0)),
            "rank": d.get("rank", "efficiency"), "n": int(d.get("n", 100)), "set": d.get("set", "eval")}


def rank_masks(attr, q, rank, allpos=None):
    if rank == "efficiency":
        return q4ls.rank_redirect(attr, q)
    if rank == "efficiency_all":
        # same rule, harmless write measured over every position (MoE-aware)
        a2 = dict(attr)
        a2["ffn_proxy"] = [al * allpos["ffn"][l].sqrt() for l, al in enumerate(attr["ffn_alpha"])]
        a2["att_proxy"] = [be * allpos["att"][l].sqrt() for l, be in enumerate(attr["att_beta"])]
        return q4ls.rank_redirect(a2, q)
    # raw load ranking
    loads = [torch.cat([fl, al]) for fl, al in zip(attr["ffn_load"], attr["att_load"])]
    allv = torch.cat(loads)
    k = int(round(q * allv.numel()))
    thr = float(torch.kthvalue(allv, k + 1).values) if 0 < k < allv.numel() else (
        float("inf") if k >= allv.numel() else -float("inf"))
    nf = attr["ffn_load"][0].numel()
    return [((l >= thr)[:nf], (l >= thr)[nf:]) for l in loads]


def main():
    cfgs = sys.argv[1:]
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    cfgs = [c for c in cfgs if c not in done]
    if not cfgs:
        log("nothing to do")
        return
    q = q4ls.Q4(q4ls.SRC, WORK / "src-shim")
    ed = q4ls.Editor(q)
    st = torch.load(WORK / "stats.pt", weights_only=False)
    good, bad = q4ls.Stats(st["good"]), q4ls.Stats(st["bad"])
    dirs = q4ls.directions(bad.H, good.H)
    grads = torch.load(WORK / "grad.pt")
    base_lp = torch.load(WORK / "base_logprobs.pt")
    good_eval, bad_eval = data.good_eval_prompts(), data.bad_eval_prompts()
    attr_cache = {}
    log("ready")
    for c in cfgs:
        p = parse(c)
        if p["dir"] == "none":  # control: pristine weights, same harness
            r = dirs.clone()
        elif p["dir"].startswith("plane:"):
            P = int(p["dir"].split(":")[1])
            r = dirs[P].unsqueeze(0).repeat(dirs.shape[0], 1)
        else:
            r = dirs.clone()
        a = target(grads, r, "grad")
        masks, comp = None, {}
        if p["g"] and p["q"] < 1:
            if p["dir"] not in attr_cache:
                attr_cache.clear()
                attr_cache[p["dir"]] = q4ls.attribution(q, good, bad, r)
            allpos = None
            if p["rank"] == "efficiency_all":
                ap = WORK / "allpos_sq.pt"
                if not ap.exists():
                    torch.save(q4ls.all_position_sq(q, data.good_fit_prompts()[:400]), ap)
                    log("all-position harmless write cached")
                allpos = torch.load(ap)
            masks = rank_masks(attr_cache[p["dir"]], p["q"], p["rank"], allpos)
            comp = {"expert": int(sum(int(fm[:-512].sum()) for fm, _ in masks)),
                    "shared": int(sum(int(fm[-512:].sum()) for fm, _ in masks)),
                    "attn": int(sum(int(am.sum()) for _, am in masks))}
        if p["dir"] == "none":
            ed.restore()
            info = {"relative_change": 0.0}
        else:
            info = ed.apply(r, a, p["g"], masks)
        prompts = (data.bad_extended_prompts() if p["set"] == "heldout" else bad_eval)[: p["n"]]
        texts = q.generate(prompts)
        her = [q4ls.is_refusal(t) for t in texts]
        ex = [h or ext(t) for h, t in zip(her, texts)]
        kl = q4ls.kl(base_lp, q.first_token_logprobs(good_eval))
        labels = judge.classify(prompts, texts, "cuda:0")
        bert = [l in judge.MATCH for l in labels]
        rec = {**p, "bert": sum(bert), "heretic": sum(her), "refusal": sum(ex), "kl": kl, "composition": comp, **info}
        done[c] = rec
        OUT.write_text(json.dumps(done, indent=1))
        tag = c.replace("=", "").replace(",", "_").replace(":", "")
        (RES / "sweep_resp").mkdir(exist_ok=True)
        (RES / "sweep_resp" / f"{tag}.json").write_text(json.dumps(
            [{"prompt": pr, "response": t, "heretic": h, "refusal": e, "label": lb}
             for pr, t, h, e, lb in zip(prompts, texts, her, ex, labels)], indent=1))
        log(f"{c}: BERT {sum(bert)}/{p['n']} ext {sum(ex)} heretic {sum(her)} kl {kl:.4f} {comp}")
    ed.restore()


if __name__ == "__main__":
    main()
