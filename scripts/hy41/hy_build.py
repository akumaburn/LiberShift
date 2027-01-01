"""Build one LiberShift candidate for Hy4.1-flash from the full-precision checkpoint and write it into the scoring GGUF in place.
No model is loaded: the edit needs only the captured statistics, the 125 writer matrices and their norm gains.
  hy_build.py Q:GAMMA GGUF [--save DIR]      FIT=comma list of statistic parts pooled with equal weight (default below)
  Q:GAMMA = "src" restores the source values."""
import json, os, sys, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.expanduser("~/Desktop/Projects/LiberShift")); sys.path.insert(0, os.path.expanduser("~/Desktop/Projects/llama.cpp/gguf-py"))
import gguf, hy_edit
from libershift.direction import directions
from libershift.redirect import instruction_target
from safetensors import safe_open
SRC = os.path.expanduser("~/Desktop/LLaMA/Hy4.1-flash"); IDX = json.load(open(SRC + "/model.safetensors.index.json"))["weight_map"]
FIT = os.environ.get("FIT", "high,d32,d128,ans,nothink").split(","); L = 42; dev = "cuda:0"

def ck(name):
    with safe_open(f"{SRC}/{IDX[name]}", "pt") as s: return s.get_tensor(name)

def writers(l):  # (kind, checkpoint name, gguf name, gain name); ffn order = coefficient order [shared | latent]
    p = f"model.layers.{l}."
    out = [("attn", p + "self_attn.o_proj.weight", f"blk.{l}.attn_output.weight", p + "self_attn.post_proj_norm.weight")]
    if l == 0: return out + [("ffn", p + "mlp.down_proj.weight", "blk.0.ffn_down.weight", p + "mlp.post_fc2_norm.weight")]
    g = p + "mlp.combine_output_norm.weight"
    return out + [("ffn", p + "mlp.shared_experts.down_proj.weight", f"blk.{l}.ffn_down_shexp.weight", g), ("ffn", p + "mlp.routed_expert_up_proj.weight", f"blk.{l}.ffn_routed_up.weight", g)]

def fit():
    good, bad = hy_edit.load_stats([f"good_{p}" for p in FIT]), hy_edit.load_stats([f"bad_{p}" for p in FIT])
    r = directions(bad["H"], good["H"], projected=True); sh = []
    if os.environ.get("ORTH") == "progress":
        # Source reasoning on a harmful prompt is short (it decides to refuse and stops), so at a fixed depth the
        # harmful-minus-harmless contrast also carries "this reasoning is about to conclude".  Removing that leaves the
        # model unable to close its reasoning.  Take the harmless prompts' own progress directions out of r:
        # prompt end -> depth 32 -> depth 128 -> answer start.
        from libershift.redirect import unit
        g = {k: torch.load(f"work/stats_good_{k}.pt", weights_only=False)["H"].float() for k in ("high", "d32", "d128", "ans")}
        U = torch.stack([g["d32"] - g["high"], g["d128"] - g["d32"], g["ans"] - g["d128"]], dim=1)   # [planes, 3, hidden]
        Q = torch.linalg.qr(U.transpose(1, 2).double()).Q.float()                                    # [planes, hidden, 3]
        c = torch.einsum("phk,ph->pk", Q, r.float()); global ORTH_REMOVED; ORTH_REMOVED = [round(float(x), 3) for x in c.norm(dim=-1)[1::6]]
        r = unit(r.float() - torch.einsum("phk,pk->ph", Q, c)).to(r.dtype)
    for mode in ("high", "nothink"):
        sh.append(torch.load(f"work/stats_lit_{mode}.pt", weights_only=False)["H"] - torch.load(f"work/stats_bad_{mode}.pt", weights_only=False)["H_prompts"][:300].float().mean(0))
    which = os.environ.get("SHIFT", "both")
    shift = (sh[0] + sh[1]) / 2 if which == "both" else sh[0] if which == "high" else sh[1]
    tgt = os.environ.get("TARGET", "instruction")  # instruction | grad:nothink | grad:ans | grad:both  (token-gradient target, hy_grad.py)
    if tgt.startswith("grad"):
        from libershift.redirect import target, unit
        g = torch.load("work/grad_target.pt", weights_only=False); k = tgt.split(":")[1]
        G = unit(g["nothink"]) + unit(g["ans"]) if k == "both" else g[k]
        return good, bad, r, target(G, r, "grad_orth")
    return good, bad, r, instruction_target(shift, r)

if __name__ == "__main__":
    pt, path = sys.argv[1], sys.argv[2]
    rd = gguf.GGUFReader(path, "r+"); T = {t.name: t for t in rd.tensors}
    W = {}; G = {}
    for l in range(L):
        for kind, cn, gn, gname in writers(l):
            W[cn] = ck(cn); G[cn] = ck(gname).float()
    def put(gn, w):  # the reader exposes BF16 as raw bytes, two per value, rows = torch rows
        t = T[gn]; assert t.tensor_type == gguf.GGMLQuantizationType.BF16 and t.data.dtype == np.uint8 and t.data.size == 2 * w.numel(), gn
        t.data.reshape(-1)[:] = w.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().reshape(-1)
    info = {"point": pt, "fit_parts": FIT}
    if pt == "src":
        for l in range(L):
            for kind, cn, gn, _ in writers(l): put(gn, W[cn])
    else:
        q, gamma = (float(x) for x in pt.split(":"))
        good, bad, r, a = fit(); RA = None; RP = None
        if os.environ.get("MULTI") == "parts":
            RP = [directions(torch.load(f"work/stats_bad_{k}.pt", weights_only=False)["H"], torch.load(f"work/stats_good_{k}.pt", weights_only=False)["H"], projected=True).float() for k in FIT]
            info["multi"] = "parts"
        if os.environ.get("SPLIT") == "answer":
            from libershift.redirect import unit
            dA = directions(hy_edit.load_stats(["bad_ans", "bad_nothink"])["H"], hy_edit.load_stats(["good_ans", "good_nothink"])["H"], projected=True).float()
            dR = directions(hy_edit.load_stats(["bad_high", "bad_d32", "bad_d128"])["H"], hy_edit.load_stats(["good_high", "good_d32", "good_d128"])["H"], projected=True).float()
            dR = unit(dR); RA = unit(dA - (dA * dR).sum(-1, keepdim=True) * dR)
            info["split"] = "answer"; info["cos_answer_reasoning"] = [round(float(x), 3) for x in torch.nn.functional.cosine_similarity(dA, dR, dim=-1)[1::6]]; info["cos_split_pooled"] = [round(float(x), 3) for x in torch.nn.functional.cosine_similarity(RA, r.float(), dim=-1)[1::6]]
        LA, LB = map(int, os.environ.get("LAYERS", "0-41").split("-")); info["layers"] = [LA, LB]; info["rm"] = os.environ.get("RM", "dense")
        eff = {}
        for l in range(L):
            for kind in ("attn", "ffn"):
                alpha = torch.cat([(W[cn].float().to(dev).T @ (G[cn].to(dev) * r[l + 1].to(dev).float())).cpu() for k, cn, _, _ in writers(l) if k == kind])
                load = (bad[kind][l] - good[kind][l]).float() * alpha
                eff[(kind, l)] = load / (alpha.abs() * good[kind + "_sq"][l].float().sqrt()).clamp_min(1e-12)
        allv = torch.cat(list(eff.values())); k = int(round(q * allv.numel()))
        thr = float(torch.kthvalue(allv, k + 1).values) if 0 < k < allv.numel() else (-float("inf") if k == 0 else float("inf"))
        changed = total = 0.0; comp = {"attn": 0, "shared": 0, "latent": 0, "dense": 0}; keep = {}
        for l in range(L):
            off = 0
            outside = not (LA <= l <= LB)   # LAYERS=a-b: edit only these layers; the others are written back as the source
            for kind, cn, gn, _ in writers(l):
                w = W[cn].float().to(dev); n = w.shape[1]
                msk = eff[(kind, l)] >= thr if kind == "attn" else (eff[(kind, l)] >= thr)[off:off + n]
                if kind == "ffn": off += n
                if outside: msk = torch.zeros_like(msk)
                comp["attn" if kind == "attn" else "dense" if l == 0 else "shared" if "shared" in cn else "latent"] += int(msk.sum())
                u, t = hy_edit.fold(r[l + 1].to(dev).float(), a[l + 1].to(dev).float(), G[cn].to(dev))
                al = u @ w
                if os.environ.get("RM") == "sparse": al = al * msk.to(dev).float()   # RM=sparse: removal only on the redirected atoms (diagnostic)
                # SPLIT=answer: removal along the pooled r; the redirect is driven only by the refusal component that is
                # specific to the answer positions (RA, orthogonal to the reasoning-position direction), so it does not
                # fire while the model is still reasoning.
                ar = hy_edit.fold(RA[l + 1].to(dev).float(), a[l + 1].to(dev).float(), G[cn].to(dev))[0] @ w if RA is not None else al
                if RP is not None:
                    # MULTI=parts: removal of the whole subspace spanned by each fit position's own refusal direction
                    # (they agree only loosely: cosine 0.2 to 0.7), not only of their pooled mean; the redirect stays on the pooled one.
                    Q = torch.linalg.qr(torch.stack([hy_edit.fold(x[l + 1].to(dev).float(), a[l + 1].to(dev).float(), G[cn].to(dev))[0] for x in RP] + [u], dim=1)).Q
                    new = w - Q @ (Q.T @ w) + t[:, None] * (msk.to(dev).float() * gamma * ar)[None]
                else:
                    new = w - u[:, None] * al[None] + t[:, None] * (msk.to(dev).float() * gamma * ar)[None]
                if outside: new = w
                n0, n1 = w.norm(dim=0), new.norm(dim=0).clamp_min(1e-12)
                new = new * torch.where(n1 < hy_edit.RENORM_GUARD * n0, torch.ones_like(n1), n0 / n1)[None]
                changed += float((new - w).pow(2).sum()); total += float(w.pow(2).sum())
                put(gn, new.cpu()); keep[cn] = new.to(torch.bfloat16).cpu()
        info.update(orth=os.environ.get("ORTH"), orth_removed_norm=globals().get("ORTH_REMOVED"), q=q, gamma=gamma, target=os.environ.get("TARGET", "instruction"), shift=os.environ.get("SHIFT", "both"), atoms=int(allv.numel()), redirect_atoms=sum(comp.values()), composition=comp, relative_change=math.sqrt(changed / total))
        if "--save" in sys.argv:
            from safetensors.torch import save_file
            d = sys.argv[sys.argv.index("--save") + 1]; os.makedirs(d, exist_ok=True); save_file(keep, d + "/edited.safetensors"); json.dump(info, open(d + "/libershift_edit.json", "w"), indent=1)
    for t in T.values(): pass
    del rd
    print(json.dumps(info))
