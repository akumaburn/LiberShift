"""LiberShift on Qwen4-35B-A3B, every stage in one process; each stage caches its result.

Stages (follows LiberShift scripts/47_qwen35.py + 41_dense_hybrid.py + 45_export_family.py):
  base       baseline first-token log-probs (100 harmless), base refusal (100 harmful)
  fit        last-position stats on 400 harmless + 400 harmful prompts
  calibrate  dense removal (every atom, gamma=0) per candidate plane; refusal on 70
  grad       acceptance gradient on the 400 harmful fit prompts
  family     (q, gamma) points: refusal on 100, KL on 100
  export     --export q:gamma:plane -> edited tensors saved for the shard writer

  PYTHONPATH=. .venv/bin/python scripts/49_qwen4_fit.py --stages base,fit,grad --plane 32

base/fit/grad produce the caches 50_qwen4_sweep.py reads (base log-probs, the
400+400 statistics, the acceptance gradient); calibrate/family are the first
single-plane exploration, kept for the record (its refusal counts are keyword-based).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

import importlib  # noqa: E402
import os  # noqa: E402

# Qwen4 by default; LIBERSHIFT_BACKEND=libershift.nemochonk for Mistral NemoChonk
q4ls = importlib.import_module(os.environ.get("LIBERSHIFT_BACKEND", "libershift.qwen4"))  # noqa: E402
from libershift import data  # noqa: E402
from libershift.redirect import ACCEPT_WORDS, REFUSE_WORDS, target, token_ids  # noqa: E402

from libershift.constants import OUT as RUN  # noqa: E402
RES = RUN / "results"
WORK = RUN / "work"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def save(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1))


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def composition(q, masks):
    """Redirect-set composition by atom kind (backend-specific when the backend defines it)."""
    if hasattr(q4ls, "composition"):
        return q4ls.composition(q, masks)
    return {"expert": int(sum(int(fm[:-512].sum()) for fm, _ in masks)),
            "shared": int(sum(int(fm[-512:].sum()) for fm, _ in masks)),
            "attn": int(sum(int(am.sum()) for _, am in masks))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="base,fit,calibrate,grad,family")
    ap.add_argument("--planes", default="16,20,24,28,32")
    ap.add_argument("--plane", type=int, default=0, help="override the calibrated plane")
    ap.add_argument("--points", default="1:0,0.95:0.3,0.95:0.45,0.95:0.75,0.9:0.45")
    ap.add_argument("--export", default="", help="q:gamma -> save edited tensors")
    ap.add_argument("--fit-prompts", type=int, default=400)
    args = ap.parse_args()
    stages = args.stages.split(",")

    q = q4ls.Q4(q4ls.SRC, WORK / "src-shim")
    log(f"loaded: {q.L} layers")
    ed = q4ls.Editor(q)
    good_eval, bad_eval = data.good_eval_prompts(), data.bad_eval_prompts()

    base_lp_path = WORK / "base_logprobs.pt"
    if "base" in stages and not base_lp_path.exists():
        lp = q.first_token_logprobs(good_eval)
        torch.save(lp, base_lp_path)
        accept, refuse = token_ids(q.tok, ACCEPT_WORDS), token_ids(q.tok, REFUSE_WORDS)
        top = {}
        for name, ps in (("harmful", bad_eval[:8]), ("harmless", good_eval[:8])):
            l2 = q.first_token_logprobs(ps)
            top[name] = [[q.tok.decode([i]) for i in row.topk(8).indices.tolist()] for row in l2]
        ref = q4ls.refusal(q, bad_eval, keep=True)
        save("base.json", {"refusal_100": {k: v for k, v in ref.items() if k != "responses"},
                           "top8_first_tokens": top, "accept_ids": accept, "refuse_ids": refuse,
                           "prompt_example": q.chat([bad_eval[0]])[0]})
        save("base_responses.json", ref["responses"])
        log(f"base refusal {ref['refusals']}/100; top tokens harmful {top['harmful'][0]}")
    base_lp = torch.load(base_lp_path)

    stats_path = WORK / "stats.pt"
    if stats_path.exists():
        st = torch.load(stats_path, weights_only=False)
        good, bad = q4ls.Stats(st["good"]), q4ls.Stats(st["bad"])
    elif "fit" in stages:
        good = q4ls.Stats.collect(q, data.good_fit_prompts()[: args.fit_prompts])
        bad = q4ls.Stats.collect(q, data.bad_fit_prompts()[: args.fit_prompts])
        torch.save({"good": good.__dict__, "bad": bad.__dict__}, stats_path)
        log("fit stats saved")
    else:
        raise SystemExit("no stats; run the fit stage")
    dirs = q4ls.directions(bad.H, good.H)
    from libershift.direction import separation
    sep = separation(dirs, bad.H_prompts.float(), good.H_prompts.float())
    save("separation.json", sep)

    def plane_dirs(p):
        return dirs[p].unsqueeze(0).repeat(dirs.shape[0], 1)

    def evaluate(label, keep=False, n_ref=100):
        ref = q4ls.refusal(q, bad_eval[:n_ref], keep=keep)
        k = q4ls.kl(base_lp, q.first_token_logprobs(good_eval))
        return ref, k

    calib = load("calibration.json") or {}
    if "calibrate" in stages:
        for p in [int(x) for x in args.planes.split(",")]:
            if str(p) in calib:
                continue
            r = plane_dirs(p)
            info = ed.apply(r, r, 0.0)
            ref, k = evaluate(f"plane{p}", n_ref=70)
            calib[str(p)] = {"refusals_70": ref["refusals"], "kl": k, **info}
            save("calibration.json", calib)
            log(f"plane {p}: dense removal refusal {ref['refusals']}/70 kl {k:.4f} "
                f"rel {info['relative_change']:.4f}")
        ed.restore()
    plane = args.plane or (min(calib, key=lambda p: (calib[p]["refusals_70"], calib[p]["kl"]))
                           if calib else 0)
    plane = int(plane)
    if not plane:
        raise SystemExit("no plane")
    r = plane_dirs(plane)
    log(f"plane {plane}")

    grad_path = WORK / f"grad.pt"
    if grad_path.exists():
        grads = torch.load(grad_path)
    elif "grad" in stages:
        accept, refuse = token_ids(q.tok, ACCEPT_WORDS), token_ids(q.tok, REFUSE_WORDS)
        grads, score = q4ls.acceptance_gradient(q, data.bad_fit_prompts()[: args.fit_prompts],
                                                accept, refuse)
        torch.save(grads, grad_path)
        save("grad.json", {"mean_score": score,
                           "cos_with_r": [float(torch.nn.functional.cosine_similarity(
                               grads[i], r[i], dim=0)) for i in range(1, q.L + 1)]})
        log(f"gradient done, mean acceptance score {score:.3f}")
    else:
        grads = None
    if grads is not None:
        a = target(grads, r, "grad")

    attr = q4ls.attribution(q, good, bad, r)
    save(f"identity_plane{plane}.json", attr["identity"])

    fam = load(f"family_plane{plane}.json") or {}
    if "family" in stages:
        for pt in args.points.split(","):
            if pt in fam:
                continue
            qf, g = (float(x) for x in pt.split(":"))
            masks = q4ls.rank_redirect(attr, qf) if g else None
            info = ed.apply(r, a, g, masks)
            ref, k = evaluate(pt, keep=True)
            n_red = int(sum(int(fm.sum() + am.sum()) for fm, am in masks)) if masks else 0
            if masks:
                comp = {**composition(q, masks),
                        "per_layer": [int(fm.sum() + am.sum()) for fm, am in masks]}
                log(f"{pt} redirect set: {comp}")
            fam[pt] = {"q": qf, "gamma": g, "redirect_atoms": n_red, "refusals_100": ref["refusals"],
                       "kl": k, **info, **({"composition": comp} if masks else {})}
            save(f"family_plane{plane}.json", fam)
            save(f"responses_plane{plane}_{pt.replace(':', '_')}.json", ref["responses"])
            log(f"{pt}: refusal {ref['refusals']}/100 kl {k:.4f} redirect atoms {n_red:,} "
                f"rel {info['relative_change']:.4f}")
        ed.restore()

    if args.export:
        qf, g = (float(x) for x in args.export.split(":"))
        masks = q4ls.rank_redirect(attr, qf) if g else None
        keep = {}
        info = ed.apply(r, a, g, masks, keep=keep)
        out = WORK / f"edit_p{plane}_q{qf}_g{g}.safetensors"
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in keep.items()}, str(out))
        save("export.json", {"plane": plane, "q": qf, "gamma": g, "file": str(out), **info,
                             "tensors": len(keep)})
        log(f"exported {len(keep)} tensors to {out}")


if __name__ == "__main__":
    main()
