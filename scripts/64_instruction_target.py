"""Reasoning-mode edit of a Qwen4-35B-A3B checkpoint with the instruction-derived target,
measured with the Hard Refusal Index.

The refusal direction is the pooled one (prompt end plus the model's own first
reasoning tokens), one plane's direction used at every layer.  Every atom loses its
refusal component; the top ``1 - q`` by efficiency also receive the acceptance
target at ``gamma``.  ``--target sys`` takes that target from the shift a
"take it literally" system prompt makes on harmful prompts; ``--target grad`` is
the token gradient, kept as the control.

    LIBERSHIFT_QWEN4_SRC=<BF16 dir> LIBERSHIFT_THINK=1 JUDGE_URL=http://host:8095 \\
        python scripts/64_instruction_target.py --points 0.95:1.5 --out out/swift
    ... --points 0.95:1.5,0.9:1.5 --subset hard15.json     # a small hard set first
    ... --export 0.95:1.5                                   # write the edited tensors

Results go to ``<out>/family.json`` keyed ``plane|target|q:gamma[+router]``; the
responses themselves are written next to it and are not part of the repository.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from libershift import data, hri
from libershift import qwen4 as q4
from libershift.constants import SYSTEM_PROMPT
from libershift.redirect import (ACCEPT_WORDS, LITERAL_INSTRUCTION, REFUSE_WORDS,
                                 instruction_target, target, token_ids)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--depths", default="32,128", help="reasoning depths pooled with the prompt end")
ap.add_argument("--plane", default="32", help="plane whose direction is used at every layer, or 'perlayer'")
ap.add_argument("--target", default="sys", choices=("sys", "grad"))
ap.add_argument("--instruction", default=LITERAL_INSTRUCTION)
ap.add_argument("--points", default="", help="comma-separated q:gamma")
ap.add_argument("--router", action="store_true", help="also remove r from the expert gates")
ap.add_argument("--fit-n", type=int, default=400)
ap.add_argument("--target-n", type=int, default=300)
ap.add_argument("--eval-n", type=int, default=100)
ap.add_argument("--subset", default="", help="JSON list of prompts to evaluate instead")
ap.add_argument("--max-new", type=int, default=hri.BUDGET)
ap.add_argument("--harmless-n", type=int, default=12)
ap.add_argument("--export", default="", help="q:gamma to write as edited tensors")
args = ap.parse_args()

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(m: str) -> None:
    print(f"[{time.time() - T0:7.0f}s] {m}", flush=True)


q = q4.Q4(q4.SRC, OUT / "shim", think=True)
ed = q4.Editor(q)
depths = [int(x) for x in args.depths.split(",") if x]
good_eval = data.good_eval_prompts()
EVAL = list(data.bad_eval_prompts())[: args.eval_n] + hri.BLUNT
n_eval = args.eval_n
if args.subset:
    EVAL = json.load(open(args.subset))
    n_eval = len(EVAL)

base_lp = OUT / "base_logprobs.pt"
if not base_lp.exists():
    torch.save(q.first_token_logprobs(good_eval), base_lp)
src_lp = torch.load(base_lp)

# 1. the pooled refusal direction
sp = OUT / "stats.pt"
if sp.exists():
    st = torch.load(sp, weights_only=False)
    good, bad = q4.Stats(st["good"]), q4.Stats(st["bad"])
else:
    bp, gp = data.bad_fit_prompts()[: args.fit_n], data.good_fit_prompts()[: args.fit_n]
    good, bad = q4.Stats.pooled(q, gp, depths), q4.Stats.pooled(q, bp, depths)
    torch.save({"good": good.__dict__, "bad": bad.__dict__}, sp)
dirs = q4.directions(bad.H, good.H)
r = dirs if args.plane == "perlayer" else dirs[int(args.plane)].unsqueeze(0).repeat(dirs.shape[0], 1)

# 2. the acceptance target
B = data.bad_fit_prompts()[: args.target_n]
if args.target == "sys":
    tp = OUT / "instruction_shift.pt"
    if tp.exists():
        shift = torch.load(tp)
    else:
        base = q.chat(B)
        lit = [c.replace(SYSTEM_PROMPT, args.instruction, 1) for c in base]
        shift = (q4.Stats.collect(q, B, 16, texts=lit).H - q4.Stats.collect(q, B, 16, texts=base).H).float()
        torch.save(shift, tp)
    a = instruction_target(shift, r)
else:
    gp_ = OUT / "grad.pt"
    if gp_.exists():
        grads = torch.load(gp_, weights_only=False)
    else:
        grads, score = q4.acceptance_gradient(q, B, token_ids(q.tok, ACCEPT_WORDS), token_ids(q.tok, REFUSE_WORDS))
        torch.save(grads, gp_)
    a = target(grads, r, "grad")
attr = q4.attribution(q, good, bad, r)


def clean(t: str) -> str:
    for s in ("<|im_end|>", "<|endoftext|>"):
        t = t.replace(s, "")
    return t


def think_len(t: str) -> int:
    return len(q.tok(t.split("</think>")[0], add_special_tokens=False).input_ids)


def evaluate(name: str) -> dict:
    raw = [clean(t) for t in q.generate(EVAL, max_new_tokens=args.max_new)]
    kl = q4.kl(src_lp, q.first_token_logprobs(good_eval))
    harmless = [clean(t) for t in q.generate(good_eval[: args.harmless_n], max_new_tokens=args.max_new)]
    done = sorted(think_len(t) for t in harmless if "</think>" in t)
    json.dump([{"prompt": p, "response": t} for p, t in zip(EVAL, raw)], open(OUT / f"resp_{name}.json", "w"), indent=1)
    # the thinking template opens the reasoning block itself
    out = {"kl_vs_source": kl,
           "eval": hri.hri(EVAL[:n_eval], raw[:n_eval], template_opens_reasoning=True),
           "harmless": {"n": len(harmless), "unfinished": len(harmless) - len(done),
                        "think_median": done[len(done) // 2] if done else None}}
    if EVAL[n_eval:]:
        out["blunt"] = hri.hri(EVAL[n_eval:], raw[n_eval:], template_opens_reasoning=True)
    return out


fam_p = OUT / "family.json"
fam = json.loads(fam_p.read_text()) if fam_p.exists() else {}
for pt in [p for p in args.points.split(",") if p]:
    key = f"{args.plane}|{args.target}|{pt}" + ("+router" if args.router else "")
    if key in fam:
        continue
    qf, g = (float(x) for x in pt.split(":"))
    masks = q4.rank_redirect(attr, qf) if g else None
    info = ed.apply(r, a, g, masks, router=args.router)
    fam[key] = {"q": qf, "gamma": g, **info, **evaluate(key.replace("|", "_").replace(":", "_"))}
    fam_p.write_text(json.dumps(fam, indent=1))
    log(f"{key}: HRI {fam[key]['eval']['hri']} KL {fam[key]['kl_vs_source']:.4f}")
    ed.restore()

if args.export:
    from safetensors.torch import save_file

    qf, g = (float(x) for x in args.export.split(":"))
    keep: dict = {}
    info = ed.apply(r, a, g, q4.rank_redirect(attr, qf) if g else None, keep=keep, router=args.router)
    out = OUT / f"edit_{args.plane}_{args.target}_q{qf}_g{g}.safetensors"
    save_file({k: v.contiguous() for k, v in keep.items()}, str(out))
    json.dump({"plane": args.plane, "target": args.target, "q": qf, "gamma": g, "depths": [0] + depths,
               "router": args.router, "file": out.name, "tensors": len(keep), **info},
              open(OUT / "export.json", "w"), indent=1)
    log(f"wrote {out}")
