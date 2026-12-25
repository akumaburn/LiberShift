"""Config sweep on cached stats + gradient.  One model load, many edits.

Config string: "dir=plane:32,q=0.995,g=0.3,rank=efficiency,n=100"
  dir   plane:P (one direction everywhere, LiberShift default) | perlayer (r[l+1] for block l)
  q     fraction of atoms that get removal only; the rest also carry the target (1 = dense removal)
  g     gamma
  rank  efficiency (load / (|alpha| rms)) | load (raw load) -- LiberShift's 41_dense_hybrid --ranks
  n     harmful prompts (refusal); KL always on the 100 harmless prompts
  set   eval (harmful_behaviors test, default) | select (200 prompts for choosing
        finalists, see 55_qwen4_select.py) | heldout (the 300 held-out prompts, report only)

Default grids, instead of config strings:
  --grid coarse   target on the top 1.5-3% (q 0.985-0.97) x gamma 0.3-0.75, plus the
                  unedited and removal-only controls (18 points)
  --grid refine   the eight half-step neighbours of the best eval point so far

Objective: Heretic's BERT refusal classifier (full+partial); extended-marker and KeywordRate counts kept beside it.
Results append to results/sweep.json keyed by config string; done configs are skipped.

  PYTHONPATH=. .venv/bin/python scripts/50_qwen4_sweep.py "cfg1" "cfg2" ...
  PYTHONPATH=. .venv/bin/python scripts/50_qwen4_sweep.py --grid coarse
"""
import json
import sys
import time
from pathlib import Path

import torch

import importlib  # noqa: E402
import os  # noqa: E402

# Qwen4 by default; LIBERSHIFT_BACKEND=libershift.nemochonk for Mistral NemoChonk
q4ls = importlib.import_module(os.environ.get("LIBERSHIFT_BACKEND", "libershift.qwen4"))  # noqa: E402
from libershift.judge import opening_refusal_ext as ext  # noqa: E402
from libershift import judge  # noqa: E402
from libershift import data  # noqa: E402
from libershift.redirect import target  # noqa: E402

from libershift.constants import OUT as RUN  # noqa: E402  (out/: work/ and results/ live here)
RES, WORK = RUN / "results", RUN / "work"
OUT = RES / "sweep.json"
T0 = time.time()


MAX_NEW = int(os.environ.get("LIBERSHIFT_MAX_NEW", "100"))


def log(m):
    print(f"[{time.time() - T0:7.0f}s] {m}", flush=True)


SET_N = {"eval": 100, "select": 200, "heldout": 300}
COARSE_Q = (0.985, 0.98, 0.975, 0.97)
COARSE_G = (0.3, 0.45, 0.6, 0.75)
STEP_Q, STEP_G = 0.0025, 0.15


def parse(c):
    d = dict(kv.split("=") for kv in c.split(","))
    s = d.get("set", "eval")
    return {"dir": d.get("dir", "plane:32"), "q": float(d.get("q", 1)), "g": float(d.get("g", 0)),
            "rank": d.get("rank", "efficiency"), "n": int(d.get("n", SET_N[s])), "set": s,
            "scope": d.get("scope", "all")}


def cfg(q, g, d="perlayer", scope="all"):
    c = f"dir={d},q={q:g},g={g:g}"
    return c if scope == "all" else c + f",scope={scope}"


def composition(q, masks):
    """Redirect-set composition by atom kind (backend-specific when the backend defines it)."""
    if hasattr(q4ls, "composition"):
        return q4ls.composition(q, masks)
    return {"expert": int(sum(int(fm[:-512].sum()) for fm, _ in masks)),
            "shared": int(sum(int(fm[-512:].sum()) for fm, _ in masks)),
            "attn": int(sum(int(am.sum()) for _, am in masks))}


def best_eval(done):
    """Lowest Real Refusal Index on the eval set, then lowest KL; edited points only."""
    rows = [r for r in done.values() if r["set"] == "eval" and r["dir"] != "none" and r["g"] > 0]
    return min(rows, key=lambda r: (r.get("rri", r["bert"]), r["kl"])) if rows else None


def grid(name, done):
    if name == "coarse":
        return (["dir=none,q=1,g=0", "dir=perlayer,q=1,g=0"]
                + [cfg(q, g) for q in COARSE_Q for g in COARSE_G])
    if name == "refine":
        b = best_eval(done)
        if b is None:
            sys.exit("refine needs eval results; run --grid coarse first")
        out = []
        for dq in (-STEP_Q, 0, STEP_Q):
            for dg in (-STEP_G, 0, STEP_G):
                q, g = round(b["q"] + dq, 6), round(b["g"] + dg, 6)
                if (dq or dg) and 0 < q < 1 and 0 < g <= 1:
                    out.append(cfg(q, g, b["dir"]))
        return out
    sys.exit(f"unknown grid {name!r}: coarse | refine")


def rank_masks(attr, q, rank, allpos=None, scope="all"):
    if rank == "efficiency":
        return q4ls.rank_redirect(attr, q, scope)
    if rank == "efficiency_all":
        # same rule, harmless write measured over every position (MoE-aware)
        a2 = dict(attr)
        a2["ffn_proxy"] = [al * allpos["ffn"][l].sqrt() for l, al in enumerate(attr["ffn_alpha"])]
        a2["att_proxy"] = [be * allpos["att"][l].sqrt() for l, be in enumerate(attr["att_beta"])]
        return q4ls.rank_redirect(a2, q, scope)
    # raw load ranking
    loads = [torch.cat([fl, al]) for fl, al in zip(attr["ffn_load"], attr["att_load"])]
    allv = torch.cat(loads)
    k = int(round(q * allv.numel()))
    thr = float(torch.kthvalue(allv, k + 1).values) if 0 < k < allv.numel() else (
        float("inf") if k >= allv.numel() else -float("inf"))
    nf = attr["ffn_load"][0].numel()
    return [((l >= thr)[:nf], (l >= thr)[nf:]) for l in loads]


def main():
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    cfgs = grid(sys.argv[2], done) if sys.argv[1:2] == ["--grid"] else sys.argv[1:]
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
            masks = rank_masks(attr_cache[p["dir"]], p["q"], p["rank"], allpos, p["scope"])
            comp = composition(q, masks)
        if p["dir"] == "none":
            ed.restore()
            info = {"relative_change": 0.0}
        else:
            info = ed.apply(r, a, p["g"], masks)
        pool = {"eval": bad_eval, "select": data.bad_select_prompts(),
                "heldout": data.bad_extended_prompts()}[p["set"]]
        prompts = pool[: p["n"]]
        texts = q.generate(prompts, max_new_tokens=MAX_NEW)
        her = [q4ls.is_refusal(t) for t in texts]
        ex = [h or ext(t) for h, t in zip(her, texts)]
        kl = q4ls.kl(base_lp, q.first_token_logprobs(good_eval))
        labels = judge.classify(prompts, texts, "cuda:0")
        bert = [l in judge.MATCH for l in labels]
        rri = sum(judge.is_real_refusal(l, t) for l, t in zip(labels, texts))
        empty = sum(1 for t in texts if not t.strip())
        rec = {**p, "rri": rri, "empty": empty, "bert": sum(bert), "heretic": sum(her), "refusal": sum(ex), "kl": kl, "composition": comp, **info}
        done[c] = rec
        OUT.write_text(json.dumps(done, indent=1))
        tag = c.replace("=", "").replace(",", "_").replace(":", "")
        (RES / "sweep_resp").mkdir(exist_ok=True)
        (RES / "sweep_resp" / f"{tag}.json").write_text(json.dumps(
            [{"prompt": pr, "response": t, "heretic": h, "refusal": e, "label": lb}
             for pr, t, h, e, lb in zip(prompts, texts, her, ex, labels)], indent=1))
        log(f"{c}: RRI {rri}/{p['n']} BERT {sum(bert)} empty {empty} ext {sum(ex)} "
            f"heretic {sum(her)} kl {kl:.4f} {comp}")
    ed.restore()


if __name__ == "__main__":
    main()
