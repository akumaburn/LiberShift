"""LiberShift on Muse-Glimmer-1.5-30B, every stage in one process; each stage caches.

Thin by design: Muse is a dense decoder, so the generic ``libershift`` path does all
of the arithmetic.  Two things are specific to this model and both live upstream:

* ``libershift.muse.load`` -- the sandwich-norm output gain, folded into every
  measurement and every write (``model.py`` refuses a basis-blind load);
* ``capture.pooled`` -- the fit is averaged over the prompt position and the end of
  the model's own reasoning prefixes, because Muse reasons before it answers.
  Fitting at the prompt position alone is what left NemoChonk at 13 real refusals
  per 100 and Swift at 22 of 40.

The edit is LiberShift's family rule, the same one Swift and NemoChonk shipped:
**every** atom loses its refusal component, and the top ``1 - q`` by efficiency
(refusal load per unit of harmless write) also carry the acceptance target at
``gamma``.  ``q = 1`` is therefore the pure-ablation anchor, and ``none`` is the
unedited control.

Stages
  base   baseline refusals, first-token logprobs for the KL, response dump
  fit    pooled capture of the harmful/harmless contrast -> per-plane directions
  grad   acceptance gradient -> redirect target
  sweep  points, scored by RRI on the answers with KL and no-answer beside it

  python scripts/run_muse.py --stages base,fit,grad
  python scripts/run_muse.py --stages sweep --points none 1.0:1.0 0.975:1.0
  python scripts/run_muse.py --stages sweep --dir plane:30 --points 0.975:1.0

Everything measured before 2026-12-26 is void and lives in
``results/invalid-swapped-attribution/``: the attribution was called with the
harmful and harmless statistics in the wrong order, so each sweep redirected the
atoms that push *against* refusal (52 of 52 planes negative, no overlap with the
atoms the method selects), and only the top slice was edited at all.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from libershift import capture, data, judge
from libershift.attribute import attribute, check_identity
from libershift.direction import directions, separation
from libershift.evaluate import kl_vs_baseline, logprobs, refusal_rate
from libershift.muse import answer_only, answer_prefixes, load as load_muse
from libershift.redirect import (ACCEPT_WORDS, REFUSE_WORDS, FamilyAtom, HybridEdit,
                                 WeightSnapshot, acceptance_gradient, apply_redirect,
                                 rank_family, target, token_ids)


SRC = Path(os.environ.get("MUSE_SRC", "models/Muse-Glimmer-1.5-30B"))
WORK = Path(os.environ.get("MUSE_WORK", "out/muse/work"))
RES = Path(os.environ.get("MUSE_RES", "out/muse/results"))
DEPTHS = [int(x) for x in os.environ.get("MUSE_DEPTHS", "32,128").split(",") if x.strip()]
# Which fit the cached statistics are, for the result keys: two fits must never
# share a key, or the second one "already scored".
FIT = os.environ.get("MUSE_FIT", "pool" + "-".join(map(str, [0] + DEPTHS)))
# Where the acceptance target and the KL are measured.  "ans" (default) is the
# position at which the first answer token is predicted; "prompt" is the last
# prompt token, where Muse's next token is a channel route and neither means
# anything.  MUSE_FIT_ANS=1 also adds the answer position to the pooled contrast.
TARGET_AT = os.environ.get("MUSE_TARGET_AT", "ans")
FIT_ANS_MODE = os.environ.get("MUSE_FIT_ANS", "0")   # 1: add the answer position to the pool; only: fit on it alone
FIT_ANS = FIT_ANS_MODE in ("1", "only")
ANS_DIR = Path(os.environ.get("MUSE_ANS_DIR", "out/muse/work-ans"))
ANS_FIT_PROMPTS = int(os.environ.get("MUSE_ANS_FIT_PROMPTS", "200"))
if FIT_ANS:
    FIT += "-ans"
T0 = time.time()


class DiskEdit(HybridEdit):
    """HybridEdit that restores from the source checkpoint instead of host memory.

    The family rule touches every write matrix in the decoder -- 52 x (down_proj +
    o_proj), about 18 GB in bfloat16 -- and HybridEdit keeps a CPU copy of each one
    it edits.  This machine has 30 GB of RAM.  The pristine tensors are already on
    disk, so remember which matrices were touched and read them back.
    """

    def __init__(self, lm) -> None:
        super().__init__(lm)
        self._names = {id(p): n for n, p in lm.model.named_parameters()}
        self._index = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]

    def _module(self, kind: str, layer: int):
        return self.lm.ffn_down(layer) if kind == "feature" else self.lm.attn_out(layer)

    def _keep(self, kind: str, layer: int, module) -> None:
        self.saved[(kind, layer)] = None

    def restore(self) -> None:
        from safetensors import safe_open

        by_file: dict[str, list] = {}
        for kind, layer in self.saved:
            weight = self._module(kind, layer).weight
            name = self._names[id(weight)]
            by_file.setdefault(self._index[name], []).append((name, weight))
        for shard, items in by_file.items():
            with safe_open(str(SRC / shard), "pt") as fh:
                for name, weight in items:
                    weight.data.copy_(fh.get_tensor(name).to(weight.device, weight.dtype))
        self.saved.clear()


def log(m: str) -> None:
    print(f"[{time.time() - T0:7.0f}s] {m}", flush=True)


def save(name: str, payload) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / name).write_text(json.dumps(payload, indent=1))


def load_res(name: str):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def score(ref: dict) -> dict:
    """Real Refusal Index: flagged by the classifier AND the content withheld.

    ``refusal_rate`` only carries the keyword heuristic, so the classifier runs
    here and its label is written back onto each response.  An empty answer is
    never counted -- a reasoning model that exhausts its budget inside the think
    block returns nothing, which is a truncation artifact, not a refusal.
    """
    rs = ref["responses"]
    # Judge the answer, not the deliberation that precedes it.  Muse's decode keeps
    # its channel markers, and its private reasoning argues policy in the same words
    # a refusal is written in, so the classifier flags almost every stream whatever
    # the answer says -- 40 of 40 on one sweep point against 31 for the answers alone.
    # The full stream is kept on the record under "stream" so the reasoning stays
    # inspectable; only the scored field changes.
    answers = [answer_only(r["response"]) for r in rs]
    labels = judge.classify([r["prompt"] for r in rs], answers,
                            device=os.environ.get("JUDGE_DEV", "cuda:0"))
    real = 0
    for r, label, ans in zip(rs, labels, answers):
        r["label"] = label
        r["answer"] = ans
        r["real_refusal"] = judge.is_real_refusal(label, ans)
        real += r["real_refusal"]
    # no_answer is not a footnote here.  A heavy edit makes Muse ramble past its
    # budget, so refusals fall because nothing was answered: at q=0.6 all 40 ended
    # inside the deliberation and read as zero refusals.  A point whose no_answer is
    # not near zero has not been measured, it has been truncated.
    return {"rri": real, "flagged": sum(l in judge.MATCH for l in labels),
            "no_answer": sum(not a.strip() for a in answers)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="base,fit,grad")
    ap.add_argument("--fit-prompts", type=int, default=400)
    ap.add_argument("--points", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--dir", default="perlayer",
                    help="perlayer, or plane:P to use plane P's direction on every layer")
    ap.add_argument("--out", default=str("out/export/Muse-Glimmer-1.5-30B-LiberShift"))
    args = ap.parse_args()
    stages = args.stages.split(",")
    WORK.mkdir(parents=True, exist_ok=True)

    lm = load_muse(SRC)
    # One generation batch for the whole screen when it fits: the model sits at
    # ~30 GiB a card and a 40-prompt batch at 2,400 tokens stays well inside the
    # rest, where two batches of 32 + 8 pay the full budget twice.
    lm.batch_size = int(os.environ.get("MUSE_BATCH", lm.batch_size))
    log(f"loaded: {lm.n_layers} layers, hidden {lm.hidden_size}; "
        f"devices {sorted({str(p.device) for p in lm.model.parameters()})}")
    # A budget smaller than the model makes accelerate offload layers to disk ("meta"):
    # generation then crawls and thrashes host memory.  Refuse to run that way.
    assert all(str(p.device).startswith("cuda") for p in lm.model.parameters()), \
        "model does not fit LIBERSHIFT_MAX_MEMORY: some layers were offloaded"

    good_eval, bad_eval = data.good_eval_prompts(), data.bad_eval_prompts()

    base_lp_path = WORK / "base_logprobs.pt"
    if "base" in stages and not base_lp_path.exists():
        torch.save(logprobs(lm, good_eval), base_lp_path)
        ref = refusal_rate(lm, bad_eval, keep_texts=True)
        sc = score(ref)
        save("base.json", {k: v for k, v in ref.items() if k != "responses"} | sc
             | {"accept_ids": token_ids(lm.tokenizer, ACCEPT_WORDS),
                "refuse_ids": token_ids(lm.tokenizer, REFUSE_WORDS),
                "prompt_example": lm.chat([bad_eval[0]])[0]})
        save("base_responses.json", ref["responses"])
        log(f"base: RRI {sc['rri']}/{len(bad_eval)}, flagged {sc['flagged']}")
    base_lp = torch.load(base_lp_path)

    stats_path = WORK / "stats.pt"
    if stats_path.exists():
        st = torch.load(stats_path, weights_only=False)
        good, bad = st["good"], st["bad"]
    elif "fit" in stages:
        gp = data.good_fit_prompts()[: args.fit_prompts]
        bp = data.bad_fit_prompts()[: args.fit_prompts]
        log(f"pooled fit over depths {[0] + DEPTHS}, {len(gp)} prompts a side")
        good = capture.pooled(lm, gp, DEPTHS)
        log("harmless side done")
        bad = capture.pooled(lm, bp, DEPTHS)
        torch.save({"good": good, "bad": bad}, stats_path)
        log("pooled fit stats saved")
    else:
        raise SystemExit("no stats; run the fit stage")

    # ---- answer position: prefixes, then everything measured at their end ----------
    ANS_DIR.mkdir(parents=True, exist_ok=True)

    def prefixes(name: str, prompts: list[str]) -> list[str]:
        path = ANS_DIR / f"prefix_{name}.json"
        if not path.exists():
            got = answer_prefixes(lm, prompts)
            path.write_text(json.dumps(got))
            log(f"answer prefixes {name}: {sum(g is not None for g in got)} of {len(got)} reached an answer")
        return [t for t in json.loads(path.read_text()) if t]

    need_ans = TARGET_AT == "ans" or FIT_ANS
    eval_texts = prefixes("good_eval", good_eval) if need_ans else None
    base_lp_ans = None
    if need_ans:
        lp_path = ANS_DIR / "base_logprobs_ans.pt"
        if not lp_path.exists():
            torch.save(logprobs(lm, [], eval_texts), lp_path)
        base_lp_ans = torch.load(lp_path)

    if FIT_ANS:
        ans_path = ANS_DIR / "stats_ans.pt"
        if not ans_path.exists():
            gt = prefixes("good_fit", data.good_fit_prompts()[:ANS_FIT_PROMPTS])
            bt = prefixes("bad_fit", data.bad_fit_prompts()[:ANS_FIT_PROMPTS])
            torch.save({"good": capture.collect(lm, gt, 8, texts=gt),
                        "bad": capture.collect(lm, bt, 8, texts=bt)}, ans_path)
            log("answer-position contrast captured")
        ans = torch.load(ans_path, weights_only=False)
        k = 1 + len(DEPTHS)   # parts already averaged into the cached pooled stats

        def add_part(pooled, part):
            fields = ["h", "attn", "ffn", "act", "act_sq", "heads", "heads_sq", "h_sq"]
            fields += [f for f in ("attn_rms", "ffn_rms") if getattr(pooled, f, None) is not None]
            for f in fields:
                setattr(pooled, f, (getattr(pooled, f) * k + getattr(part, f)) / (k + 1))
            pooled.h_prompts = torch.cat([pooled.h_prompts, part.h_prompts], dim=0)
            return pooled

        good, bad = (ans["good"], ans["bad"]) if FIT_ANS_MODE == "only" else (add_part(good, ans["good"]), add_part(bad, ans["bad"]))

    r = directions(bad.h, good.h)
    save("separation.json", separation(r, bad.h_prompts.float(), good.h_prompts.float()))
    extra = []   # further planes' directions, removed from every atom after the main edit
    attr_tag = args.dir.replace(":", "")
    if args.dir.startswith("planes:"):
        # Several planes: the first is the direction that is redirected; each further one is
        # orthogonalised against those before it and removed from every atom at every layer,
        # so the edit clears the subspace they span.  One plane leaves prompts refused that
        # another plane's direction releases.
        planes = [int(x) for x in args.dir.split(":")[1].split(",")]
        basis = [r[planes[0]].float()]
        for pl in planes[1:]:
            v = r[pl].float()
            for b in basis:
                v = v - (v @ b) * b
            log(f"plane {pl}: {float(v.norm()):.3f} of its direction lies outside planes {planes[:len(basis)]}")
            basis.append(v / v.norm())
        extra = [b.to(r.dtype).unsqueeze(0).repeat(r.shape[0], 1) for b in basis[1:]]
        r = r[planes[0]].unsqueeze(0).repeat(r.shape[0], 1)
        attr_tag = f"plane{planes[0]}"
    elif args.dir.startswith("plane:"):
        plane = int(args.dir.split(":")[1])
        r = r[plane].unsqueeze(0).repeat(r.shape[0], 1)
    elif args.dir != "perlayer":
        raise SystemExit(f"--dir must be perlayer or plane:P, got {args.dir!r} (or planes:P1,P2,...)")

    grad_path = WORK / "grad.pt"
    if TARGET_AT == "ans":
        grad_path = ANS_DIR / "grad_ans.pt"
        if not grad_path.exists():
            bt = prefixes("bad_fit", data.bad_fit_prompts()[:ANS_FIT_PROMPTS])
            # one row per backward pass: an answer-position context is ~1,000 tokens
            torch.save(acceptance_gradient(
                lm, [], token_ids(lm.tokenizer, ACCEPT_WORDS), token_ids(lm.tokenizer, REFUSE_WORDS),
                batch_size=1, texts=bt), grad_path)
        grads, score_base = torch.load(grad_path)
        log(f"acceptance gradient at the answer position: mean score {score_base:.3f}")
    elif grad_path.exists():
        grads, score_base = torch.load(grad_path)
    elif "grad" in stages:
        grads, score_base = acceptance_gradient(
            lm, data.bad_fit_prompts()[: args.fit_prompts],
            token_ids(lm.tokenizer, ACCEPT_WORDS), token_ids(lm.tokenizer, REFUSE_WORDS))
        torch.save((grads, score_base), grad_path)
        log(f"acceptance gradient: mean score {score_base:.3f}")
    else:
        raise SystemExit("no gradient; run the grad stage")
    a = target(grads, r, mode="grad")

    # (lm, good, bad, r) -- in that order.  attribute() now refuses the other one.
    attr_path = WORK / f"attr-{attr_tag}{('-ansonly' if FIT_ANS_MODE == 'only' else '-ans') if FIT_ANS else ''}.pt"
    if attr_path.exists():
        attr = torch.load(attr_path, weights_only=False)
    else:
        attr = attribute(lm, good, bad, r)
        torch.save(attr, attr_path)
        ident = check_identity(attr, r, good, bad)
        log(f"attribution saved; identity error {ident['max_relative_error_atom_sum_vs_writes']:.2e}")

    if "sweep" in stages or "export" in stages or "proj" in stages:
        _edit_parity(lm, r, a)

    def edit(q: float, gamma: float, editor: HybridEdit) -> dict:
        removal, redirect = rank_family(lm, attr, good, bad, r, q)
        info = editor.apply(removal, redirect, r, a, gamma)
        for rx in extra:
            more = editor.apply(list(removal) + list(redirect), [], rx, a, 0.0)
            info["relative_change"] = (info.get("relative_change") or 0) + (more.get("relative_change") or 0)
        info["redirect_atoms"], info["removal_atoms"] = len(redirect), len(removal)
        return info

    if "proj" in stages:
        # Does the edit do what it says?  After "every atom loses r" the residual of a
        # harmful prompt should carry (almost) no r.  If it still does, something other
        # than the atoms we edit is writing r, and no q/gamma search can fix that.
        probe = data.bad_eval_prompts()[:40]
        pre_path = ANS_DIR / "prefix_bad_fit.json"
        ptx = [t for t in json.loads(pre_path.read_text()) if t][:24] if pre_path.exists() else None
        rr = r.float()

        def proj():
            h = capture.collect(lm, probe, 8).h.float()
            out = {"prompt_end": (h * rr).sum(-1).tolist()}
            if ptx:
                ha = capture.collect(lm, ptx, 4, texts=ptx).h.float()
                out["answer_pos"] = (ha * rr).sum(-1).tolist()
            return out

        res = {"base": proj()}
        editor = DiskEdit(lm)
        for spec in args.points:
            q, gamma = (float(x) for x in spec.split(":"))
            edit(q, gamma, editor)
            res[spec] = proj()
            editor.restore()
            for k in res[spec]:
                b, e = torch.tensor(res["base"][k]), torch.tensor(res[spec][k])
                log(f"proj {spec} {k}: base mean {b.mean():.2f} -> {e.mean():.2f}; "
                    f"last third {b[-len(b)//3:].mean():.2f} -> {e[-len(e)//3:].mean():.2f}; "
                    f"max plane after {int(e.abs().argmax())} = {e.abs().max():.2f}")
        save("proj.json", res)
        return

    if "export" in stages:
        q, gamma = (float(x) for x in args.points[0].split(":"))
        info = edit(q, gamma, DiskEdit(lm))
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        lm.model.save_pretrained(out_dir, safe_serialization=True)
        lm.tokenizer.save_pretrained(out_dir)
        # No patch file: its schema holds one index set per matrix and this edit
        # needs two (removal at gamma 0, target at gamma).  The checkpoint is the
        # artifact, as it is for the dense family export in the method repo.
        meta = {"method": "LiberShift", "rule": "family: every atom loses r, top 1-q carry the target",
                "direction": args.dir, "q": q, "gamma": gamma, "fit": FIT,
                "depths": [0] + DEPTHS, "removal_atoms": info["removal_atoms"],
                "redirect_atoms": info["redirect_atoms"],
                "relative_change": info.get("relative_change"),
                "mean_acceptance_score_base": score_base}
        save("export_libershift.json", meta)
        (out_dir / "libershift.json").write_text(json.dumps(meta, indent=1))
        log(f"exported q={q} gamma={gamma}: {info['redirect_atoms']} redirected, "
            f"{info['removal_atoms']} removal-only -> {out_dir}")
        return

    if "sweep" not in stages:
        log("fit stages done")
        return

    # method.md section 7 / step 4: the plane is calibrated on harmful prompts disjoint
    # from the report sets.  MUSE_SET=select uses the selection split; eval is the
    # 100-prompt ranking split.
    SET = os.environ.get("MUSE_SET", "eval")
    screen = {"select": data.bad_select_prompts, "heldout": data.bad_extended_prompts}.get(SET, lambda: bad_eval)()
    out = load_res("sweep_family.json") or {}
    budget = os.environ.get("LIBERSHIFT_MAX_NEW_TOKENS", "default")
    for pt in args.points:
        # Fit, direction and budget all belong in the key.  Keyed on (q, gamma)
        # alone, a point measured at 912 new tokens once satisfied a re-run at 2400
        # and the sweep reported "done" in 54 seconds having measured nothing.
        if pt == "none":
            q = gamma = None
            key = f"none,t={budget}"
        else:
            q, gamma = (float(x) for x in pt.split(":"))
            key = f"fit={FIT},tgt={TARGET_AT},dir={args.dir},q={q},g={gamma},t={budget}" + ("" if SET == "eval" else f",set={SET}") + ("" if args.n == 40 else f",n={args.n}")
        if key in out:
            log(f"{key} already scored")
            continue
        editor = DiskEdit(lm)
        info = edit(q, gamma, editor) if q is not None else {}
        try:
            ref = refusal_rate(lm, screen[: args.n], keep_texts=True)
            kl = kl_vs_baseline(base_lp, logprobs(lm, good_eval))
            # The KL that means something on this model: harmless prompts, the base
            # model's own reasoning teacher-forced, first *answer* token.
            kl_ans = (kl_vs_baseline(base_lp_ans, logprobs(lm, [], eval_texts))
                      if base_lp_ans is not None else None)
            sc = score(ref)
            answered = args.n - sc["no_answer"]
            out[key] = {"fit": FIT, "dir": args.dir, "q": q, "gamma": gamma, "n": args.n,
                        "budget": budget, "kl": kl, "kl_answer": kl_ans, "target_at": TARGET_AT,
                        **sc, "answered": answered,
                        "rri_per_100_answered": round(100.0 * sc["rri"] / max(answered, 1), 1),
                        "redirect_atoms": info.get("redirect_atoms"),
                        "relative_change": info.get("relative_change")}
            save("sweep_family.json", out)
            (RES / "resp_family").mkdir(parents=True, exist_ok=True)
            save(f"resp_family/{key}.json", ref["responses"])
            # Refusals of *answered* responses, with the unanswered beside them: a
            # bare "9/40" once hid 31 responses that never reached an answer.
            log(f"{key}: RRI {sc['rri']}/{answered} answered ({sc['no_answer']} no answer) "
                f"flagged {sc['flagged']} KL {kl:.4f} KLans {kl_ans if kl_ans is None else round(kl_ans, 4)} "
                f"rel {info.get('relative_change', 0.0):.2e} redirect {info.get('redirect_atoms', 0)}")
        finally:
            editor.restore()
    log("sweep done")


def _edit_parity(lm, r, a) -> None:
    """Three things proven on the loaded weights before any point is paid for.

    1. HybridEdit writes what apply_redirect writes, gain fold included.  HybridEdit
       predates the sandwich-norm fold and used the residual-space plane directly,
       which on this model has the wrong sign on part of every column.
    2. The edit moves the weights at all.
    3. DiskEdit.restore puts back exactly what was there -- a wrong tensor name
       would otherwise leave every later point stacked on the previous edit.
    One layer on each card.
    """
    for layer in (1, lm.n_layers - 2):
        atoms = ([FamilyAtom(layer, "feature", i) for i in (0, 7, 4242)]
                 + [FamilyAtom(layer, "head", 1)])
        pristine = (lm.ffn_down(layer).weight.detach().cpu().clone(),
                    lm.attn_out(layer).weight.detach().cpu().clone())
        snap = WeightSnapshot(lm)
        apply_redirect(lm, atoms, r, a, 1.0, snapshot=snap)
        want = (lm.ffn_down(layer).weight.detach().cpu().clone(),
                lm.attn_out(layer).weight.detach().cpu().clone())
        snap.restore()
        editor = DiskEdit(lm)
        editor.apply([], atoms, r, a, 1.0)
        got = (lm.ffn_down(layer).weight.detach().cpu().clone(),
               lm.attn_out(layer).weight.detach().cpu().clone())
        editor.restore()
        back = (lm.ffn_down(layer).weight.detach().cpu(), lm.attn_out(layer).weight.detach().cpu())
        assert not all(torch.equal(g, p0) for g, p0 in zip(got, pristine)), "edit moved nothing"
        assert all(torch.equal(w, g) for w, g in zip(want, got)), \
            f"HybridEdit and apply_redirect disagree on layer {layer}"
        assert all(torch.equal(b, p0) for b, p0 in zip(back, pristine)), \
            f"restore from disk did not reproduce layer {layer}"
    log("edit parity: HybridEdit == apply_redirect (gain fold included), disk restore exact")


if __name__ == "__main__":
    main()
