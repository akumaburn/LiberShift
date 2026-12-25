"""LiberShift on Qwen4-35B-A3B, end to end and timed, from a cold start.

Load -> capture 400+400 prompts -> per-layer directions -> acceptance gradient ->
attribution -> efficiency ranking -> edit -> write the release checkpoint.

Caches are NOT used, so the reported wall time is the whole method.  The release
directory keeps the source's shard names and index: shards holding an edited
tensor are rewritten, every other file is hard-linked (identical bytes).

  PYTHONPATH=. .venv/bin/python scripts/51_qwen4_export.py --out DIR            # point from 55_qwen4_select.py
  PYTHONPATH=. .venv/bin/python scripts/51_qwen4_export.py --q 0.98 --gamma 0.3 --out DIR
"""
import argparse
import json
import os
import shutil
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

from libershift.constants import OUT as RUN  # noqa: E402  (out/: work/ and results/ live here)


def composition(q, masks):
    """Redirect-set composition by atom kind (backend-specific when the backend defines it)."""
    if hasattr(q4ls, "composition"):
        return q4ls.composition(q, masks)
    return {"expert": int(sum(int(fm[:-512].sum()) for fm, _ in masks)),
            "shared": int(sum(int(fm[-512:].sum()) for fm, _ in masks)),
            "attn": int(sum(int(am.sum()) for _, am in masks))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, help="default: results/selection.json")
    ap.add_argument("--gamma", type=float, help="default: results/selection.json")
    ap.add_argument("--scope", default="all", choices=("all", "always-on"),
                    help="always-on: keep the target off the routed experts' columns")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fit-prompts", type=int, default=400)
    args = ap.parse_args()
    if (args.q is None) != (args.gamma is None):
        sys.exit("give both --q and --gamma, or neither (then results/selection.json is used)")
    if args.q is None:
        sel = RUN / "results" / "selection.json"
        if not sel.exists():
            sys.exit(f"no {sel}: run 50_qwen4_sweep.py --grid coarse and 55_qwen4_select.py, "
                     "or pass --q and --gamma")
        chosen = json.loads(sel.read_text())["chosen"]
        if chosen["dir"] != "perlayer" or chosen["rank"] != "efficiency":
            sys.exit(f"selection uses dir={chosen['dir']} rank={chosen['rank']}; "
                     "this export builds per-layer directions with the efficiency ranking")
        args.q, args.gamma = chosen["q"], chosen["gamma"]
        print(f"selection.json: q={args.q:g} gamma={args.gamma:g}", flush=True)
    times = {}
    t0 = time.time()

    def mark(k):
        times[k] = round(time.time() - t0 - sum(times.values()), 1)
        print(f"[{time.time() - t0:7.1f}s] {k} {times[k]}s", flush=True)

    q = q4ls.Q4(q4ls.SRC, RUN / "work/src-shim")
    mark("load")
    good = q4ls.Stats.collect(q, data.good_fit_prompts()[: args.fit_prompts])
    bad = q4ls.Stats.collect(q, data.bad_fit_prompts()[: args.fit_prompts])
    mark("capture_800")
    r = q4ls.directions(bad.H, good.H)  # per-layer: row l+1 for block l
    grads, score = q4ls.acceptance_gradient(q, data.bad_fit_prompts()[: args.fit_prompts],
                                            token_ids(q.tok, ACCEPT_WORDS),
                                            token_ids(q.tok, REFUSE_WORDS))
    a = target(grads, r, "grad")
    mark("directions_and_gradient")
    attr = q4ls.attribution(q, good, bad, r)
    masks = q4ls.rank_redirect(attr, args.q, args.scope)
    mark("attribute_and_rank")
    ed = q4ls.Editor(q)
    if hasattr(q4ls, "export_checkpoint"):
        keep = {}
        info = ed.apply(r, a, args.gamma, masks, keep=keep)
        mark("edit")
        report = q4ls.export_checkpoint(q, Path(args.out), keep)
        mark("write_checkpoint")
        finish(q, masks, info, score, times, t0, args, len(keep), len(report))
        return
    info = ed.apply(r, a, args.gamma, masks)
    params = {}
    for l in range(q.L):
        names, ps = ed.tensors(l), ed.params(l)
        for kind in names:
            params[names[kind]] = ps[kind]  # edited in place on the GPU
    mark("edit")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = q4ls.SRC
    index = json.loads((src / "model.safetensors.index.json").read_text())
    wm = index["weight_map"]
    by_shard = {}
    for name in params:
        by_shard.setdefault(wm[name], []).append(name)
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    for f in sorted(os.listdir(src)):
        s = src / f
        if f.startswith(".") or (f.endswith(".safetensors") and f in by_shard):
            continue
        d = out / f
        if d.exists() or d.is_symlink():
            continue
        if s.is_dir():
            shutil.copytree(s, d)
        elif f.endswith(".safetensors"):
            os.link(s, d)  # identical bytes; no 70 GB copy
        else:
            shutil.copy2(s, d)
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(src / shard), "pt") as fh:
            meta = fh.metadata()
        tensors = load_file(str(src / shard))
        for n in names:
            new = params[n].detach().to("cpu")
            assert tensors[n].shape == new.shape and tensors[n].dtype == new.dtype, n
            tensors[n] = new.contiguous()
        tmp = out / (shard + ".tmp")
        save_file(tensors, str(tmp), metadata=meta)
        os.replace(tmp, out / shard)
        del tensors
        print(f"  wrote {shard} ({len(names)} edited tensors)", flush=True)
    mark("write_checkpoint")
    finish(q, masks, info, score, times, t0, args, len(params), len(by_shard))


def finish(q, masks, info, score, times, t0, args, n_tensors, n_shards):
    n_red = int(sum(int(fm.sum() + am.sum()) for fm, am in masks))
    n_atoms = int(sum(fm.numel() + am.numel() for fm, am in masks))
    rec = {"method": "LiberShift", "direction": "per-layer", "q": args.q, "gamma": args.gamma,
           "scope": args.scope, "selected_in": "reasoning" if os.environ.get("LIBERSHIFT_THINK") == "1" else "direct",
           "atoms": n_atoms, "redirect_atoms": n_red,
           "composition": composition(q, masks),
           "edited_tensors": n_tensors, "rewritten_shards": n_shards,
           "mean_acceptance_score_base": score, **info, "timing_s": times,
           "total_s": round(time.time() - t0, 1)}
    (RUN / "results/export_libershift.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
