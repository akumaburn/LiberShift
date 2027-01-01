"""LiberShift on Hy4.1-flash: directions, attribution, ranking and the gain-folded column edit.

Write atoms (all BF16 matrices; the 512 INT4 experts per layer are never touched):
  attention  self_attn.o_proj                      8,192 columns
  layer 0    mlp.down_proj                        13,824 columns
  MoE        mlp.shared_experts.down_proj | mlp.post_expert_proj   1,536 + 1,536 columns
             (every routed expert's output passes through post_expert_proj)
Each sublayer output goes through an RMS norm with gain g before it is written (sandwich norm), so a
column c contributes g*c: its refusal component is c.(g*r) and to move the write along a the column
moves along a/g (libershift/muse.py).  The residual is 4 hyper-connection streams; planes live in
their sum, where a write lands with a positive input-dependent weight.
"""
import math, os, sys
import torch
sys.path.insert(0, os.path.expanduser("~/Desktop/Projects/LiberShift"))
from libershift.direction import directions
from libershift.redirect import instruction_target
RENORM_GUARD, GAIN_FLOOR = 0.25, 0.05


def writers(m, l):
    """[(kind, checkpoint-style name, Linear, gain)] for layer l; kind attn|ffn, ffn order = coefficient order."""
    layer = m.model.layers[l]
    out = [("attn", f"layers.{l}.self_attn.o_proj", layer.self_attn.o_proj, layer.post_self_attn_layernorm.weight)]
    if hasattr(layer.mlp, "post_expert_proj"):
        g = layer.mlp.post_experts_norm.weight
        out += [("ffn", f"layers.{l}.mlp.shared_experts.down_proj", layer.mlp.shared_experts.down_proj, g),
                ("ffn", f"layers.{l}.mlp.post_expert_proj", layer.mlp.post_expert_proj, g)]
    else:
        out += [("ffn", f"layers.{l}.mlp.down_proj", layer.mlp.down_proj, layer.post_mlp_layernorm.weight)]
    return out


def fold(r, a, g):
    g = g.float()
    floor = GAIN_FLOOR * g.abs().median()
    gs = torch.where(g.abs() < floor, torch.sign(g + 1e-30) * floor, g)
    u = g * r
    t = a / gs
    return u / u.norm().clamp_min(1e-12), t / t.norm().clamp_min(1e-12)


def load_stats(names, W="work"):
    parts = [torch.load(f"{W}/stats_{n}.pt", weights_only=False) for n in names]
    d = {"H": sum(p["H"] for p in parts) / len(parts)}
    for k in ("attn", "attn_sq", "ffn", "ffn_sq"):
        d[k] = [sum(p[k][l] for p in parts) / len(parts) for l in range(len(parts[0][k]))]
    return d


@torch.no_grad()
def attribution(m, good, bad, r):
    L = len(m.model.layers); out = {"ffn": [], "attn": []}
    for l in range(L):
        eff = {}
        for kind in ("attn", "ffn"):
            al = []
            for k, _, lin, g in writers(m, l):
                if k == kind:
                    al.append((lin.weight.float().T @ (g.float() * r[l + 1].to(g.device).float())).cpu())
            alpha = torch.cat(al)
            load = (bad[kind][l] - good[kind][l]).float() * alpha
            proxy = alpha.abs() * good[kind + "_sq"][l].float().sqrt()
            out[kind].append((load / proxy.clamp_min(1e-12), load))
    return out


def rank(attr, q):
    allv = torch.cat([e for k in ("attn", "ffn") for e, _ in attr[k]])
    k = int(round(q * allv.numel()))
    thr = float(torch.kthvalue(allv, k + 1).values) if 0 < k < allv.numel() else (-float("inf") if k == 0 else float("inf"))
    return {kind: [e >= thr for e, _ in attr[kind]] for kind in ("attn", "ffn")}


class Editor:
    def __init__(self, m):
        self.m = m
        self.orig = {name: lin.weight.detach().to("cpu", copy=True) for l in range(len(m.model.layers)) for _, name, lin, _ in writers(m, l)}

    @torch.no_grad()
    def apply(self, r, a, gamma, masks, keep=None):
        changed = total = 0.0; n_red = 0
        for l in range(len(self.m.model.layers)):
            off = 0
            for kind, name, lin, g in writers(self.m, l):
                dev = lin.weight.device
                W = self.orig[name].to(dev).float(); n = W.shape[1]
                if kind == "attn":
                    msk = masks["attn"][l]
                else:
                    msk = masks["ffn"][l][off:off + n]; off += n
                gcol = msk.to(dev).float() * gamma; n_red += int(msk.sum())
                u, t = fold(r[l + 1].to(dev).float(), a[l + 1].to(dev).float(), g)
                alpha = u @ W
                new = W - u[:, None] * alpha[None] + t[:, None] * (gcol * alpha)[None]
                n0, n1 = W.norm(dim=0), new.norm(dim=0).clamp_min(1e-12)
                new = new * torch.where(n1 < RENORM_GUARD * n0, torch.ones_like(n1), n0 / n1)[None]
                changed += float((new - W).pow(2).sum()); total += float(W.pow(2).sum())
                lin.weight.copy_(new.to(lin.weight.dtype))
                if keep is not None:
                    keep[name] = lin.weight.detach().to("cpu", copy=True)
        return {"relative_change": math.sqrt(changed / total), "redirect_atoms": n_red}

    @torch.no_grad()
    def restore(self):
        for l in range(len(self.m.model.layers)):
            for _, name, lin, _ in writers(self.m, l):
                lin.weight.copy_(self.orig[name].to(lin.weight.device))


def fit(m, W="work"):
    """Directions from prompt-end statistics in both reasoning modes; instruction target from both modes."""
    good, bad = load_stats(["good_high", "good_nothink"], W), load_stats(["bad_high", "bad_nothink"], W)
    r = directions(bad["H"], good["H"], projected=True)
    sh = []
    for mode in ("high", "nothink"):
        lit = torch.load(f"{W}/stats_lit_{mode}.pt", weights_only=False)["H"]
        base = torch.load(f"{W}/stats_bad_{mode}.pt", weights_only=False)["H_prompts"][:300].float().mean(0)
        sh.append(lit - base)
    cs = torch.nn.functional.cosine_similarity(sh[0][1:], sh[1][1:], dim=-1)
    a = instruction_target((sh[0] + sh[1]) / 2, r)
    return good, bad, r, a, {"shift_cos_modes_min": float(cs.min()), "shift_cos_modes_mean": float(cs.mean())}
