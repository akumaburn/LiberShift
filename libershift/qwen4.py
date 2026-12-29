"""LiberShift on Qwen4-35B-A3B: MoE experts, 4-stream gated residual, SSD n-grams.

The rest of the package assumes a dense decoder with an
additive residual ``h[l+1] = h[l] + attn[l] + ffn[l]`` and one ``down_proj``
Linear per layer.  Qwen4 differs in three ways; this module maps each one back
onto the method without changing its math.

1. **Gated residual (hyper-connections).**  The state is 4 streams x 2048.  A
   block's output ``w`` (2048) is injected into stream ``k`` as ``inj_k * w``.
   Summed over streams, ``H = sum_k h_k`` obeys the additive contract exactly:
   ``H[l+1] = H[l] + S_attn * attn_out + S_mlp * mlp_out (+ PLE at layer 1)``,
   with ``S = sum_k inj_k``.  Planes, directions and loads live in that summed
   space.  Because every stream receives a multiple of ``w``, removing ``r``
   from a write column removes it from all four streams.
2. **MoE.**  A layer's write atoms are the columns of every routed expert's
   ``down_proj`` (256 x 512) plus the shared expert's (512) -- 131,584 per
   layer -- and the attention-output input channels (4,096, "columns" mode as
   LiberShift uses for hybrid decoders).  An expert column's coefficient is
   ``S_mlp * routing_weight * act`` when the expert is routed, else 0; the
   shared expert's is ``S_mlp * sigmoid(shared_gate) * act``.
3. **N-gram table.**  20B parameters in 128 checkpoint shards.  It is never
   loaded: rows are read on demand from memory-mapped safetensors on the SSD.

The edit per column is LiberShift's, unchanged:
``d <- renorm(d - (d.r) r + gamma (d.r) a)`` with the 0.25 norm guard; removal
on every atom, the acceptance-gradient target on the top ``1-q`` by
``load / (|d.r| * rms(harmless coefficient))``.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .constants import MAX_NEW_TOKENS, MODELS, REFUSAL_MARKERS, SYSTEM_PROMPT

RENORM_GUARD = 0.25
HC = 4

# Kept in BF16 for W8A8: output head, embeddings, routers, the QSA indexer,
# gated-residual mixers, the n-gram/PLE path, the DeltaNet a/b gates, the vision tower.
QUANT_IGNORE = [
    "lm_head",
    "re:.*embed_tokens",
    "re:.*mlp[.]gate$",
    "re:.*shared_expert_gate$",
    "re:.*indexer[.].*",
    "re:.*hyper_connection.*",
    "re:.*[.]ple[.].*",
    "re:.*in_proj_a$",
    "re:.*in_proj_b$",
    "re:.*visual.*",
    "re:mtp.*",
]
# Any Qwen4-35B-A3B checkpoint with the same layout (e.g. a fine-tune): `LIBERSHIFT_QWEN4_SRC`.
SRC = Path(os.environ.get("LIBERSHIFT_QWEN4_SRC", os.environ.get("Q4_SRC", MODELS / "Qwen4-35B-A3B"))).expanduser()


# --------------------------------------------------------------------------- n-gram table on SSD
class _Dev:
    device = torch.device("cpu")


class SSDEmbedding(torch.nn.Module):
    """Row lookup from the 128 ``ngram_embedding.shard_*`` tensors, memory-mapped.

    Concatenation order is shard 0..N-1 along dim 0, as transformers'
    ``Concatenate(dim=0)`` conversion does.  No parameters: nothing to load, place
    or save.
    """

    weight = _Dev()

    def __init__(self) -> None:
        super().__init__()
        self._maps = None

    def attach(self, model_dir: Path, prefix: str) -> None:
        index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        keys = sorted((k for k in index if k.startswith(prefix + "shard_")),
                      key=lambda k: int(k[len(prefix) + 6:].split(".")[0]))
        maps, starts, n = [], [], 0
        for key in keys:
            path = model_dir / index[key]
            with open(path, "rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(hlen))
            meta = header[key]
            assert meta["dtype"] == "BF16", meta
            rows, dim = meta["shape"]
            begin = 8 + hlen + meta["data_offsets"][0]
            mm = np.memmap(path, dtype=np.uint16, mode="r", offset=begin, shape=(rows, dim))
            maps.append(mm)
            starts.append(n)
            n += rows
        self._maps, self._starts, self.rows, self.dim = maps, np.array(starts), n, dim

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if self._maps is None:  # loaded by a third-party loader (Heretic): attach lazily
            self.attach(SRC, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.")
        flat = ids.reshape(-1).cpu().numpy()
        uniq, inv = np.unique(flat, return_inverse=True)
        shard = np.searchsorted(self._starts, uniq, side="right") - 1
        out = np.empty((len(uniq), self.dim), dtype=np.uint16)
        for s in np.unique(shard):
            sel = shard == s
            out[sel] = self._maps[s][uniq[sel] - self._starts[s]]
        rows = torch.from_numpy(out).view(torch.bfloat16)[torch.from_numpy(inv)]
        return rows.reshape(*ids.shape, self.dim)


def _patch_ngram_class() -> None:
    # transformers renamed this architecture's module and classes from qwen4_moe /
    # Qwen4Moe* to qwen4_exp / Qwen4Exp*; accept whichever this install ships.
    import importlib

    for mod, pre in (("qwen4_moe", "Qwen4Moe"), ("qwen4_exp", "Qwen4Exp")):
        try:
            m = importlib.import_module(f"transformers.models.{mod}.modeling_{mod}")
        except ModuleNotFoundError:
            continue
        if hasattr(m, f"{pre}TextNGramEmbedding"):
            break
    else:
        raise ModuleNotFoundError("no qwen4_moe/qwen4_exp modelling module in transformers")

    ngram = getattr(m, f"{pre}TextNGramEmbedding")
    if getattr(ngram, "_ssd_patched", False):
        return
    orig = ngram.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self.ngram_embedding = SSDEmbedding()

    ngram.__init__ = init
    ngram._ssd_patched = True
    getattr(m, f"{pre}PreTrainedModel")._no_placement_params = None


def make_shim(src: Path, shim: Path) -> Path:
    """Symlink dir whose index omits the n-gram shards and MTP (never loaded), and
    whose tokenizer is the Jinja-compatible fast tokenizer from tokenizer-compat/."""
    if shim.exists():  # always rebuild: a stale shim silently loads another model's config
        shutil.rmtree(shim)
    shim.mkdir(parents=True)
    src = src.resolve()
    skip = {"model.safetensors.index.json", "tokenizer_config.json"}
    for f in src.iterdir():
        if f.name.startswith(".") or f.name in skip or f.is_dir():
            continue
        link = shim / f.name
        if not link.exists():
            link.symlink_to(f)
    for f in (src / "tokenizer-compat").iterdir():
        link = shim / f.name
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(f)
    # transformers >= 5.19 renamed this architecture qwen4_moe -> qwen4_exp.  The
    # checkpoint still says qwen4_moe, so the shim (and only the shim -- the release
    # checkpoint keeps the source config) gets a config translated to the installed
    # names.  A newer rename would need another entry here, not a transformers pin.
    import importlib.util as _ilu

    if _ilu.find_spec("transformers.models.qwen4_moe") is None:
        cfg = (src / "config.json").read_text().replace("qwen4_moe", "qwen4_exp") \
                                              .replace("Qwen4Moe", "Qwen4Exp")
        (shim / "config.json").unlink()
        (shim / "config.json").write_text(cfg)

    idx = json.loads((src / "model.safetensors.index.json").read_text())
    idx["weight_map"] = {k: v for k, v in idx["weight_map"].items()
                         if "ngram_embedding.shard_" not in k and not k.startswith("mtp.")}
    (shim / "model.safetensors.index.json").write_text(json.dumps(idx, indent=1))
    return shim


# --------------------------------------------------------------------------- model
class Q4:
    """Loaded model plus the LiberShift protocol (chat, generate, first-token logits)."""

    def __init__(self, src: Path, shim: Path, max_memory=None, batch_size: int = 32,
                 think: bool | None = None):
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        # The shipped build was fit, swept and judged with thinking off; its refusals
        # return once the model reasons (0/100 direct vs 25/100 reasoning, W8A8).
        self.think = bool(int(os.environ.get("LIBERSHIFT_THINK", "0"))) if think is None else think

        _patch_ngram_class()
        self.src = Path(src)
        make_shim(self.src, Path(shim))
        self.tok = AutoTokenizer.from_pretrained(shim, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = "<|endoftext|>"
        # TF32 for the fp32 side of the reference kernels; the edit itself stays bf16.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.model = AutoModelForImageTextToText.from_pretrained(
            shim, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa",
            max_memory=max_memory or {0: "54GiB", 1: "60GiB"},
            experts_implementation="grouped_mm",
            # A caller that lowers the GPU budget to leave room for GPTQ's Hessian can
            # push a 106 GB checkpoint past GPU + 30 GB of host RAM, and accelerate
            # then refuses to load at all without somewhere to spill. Give it the big
            # array rather than making every caller remember to.
            offload_folder=str(Path(shim).parent / "accelerate-offload"),
        )
        self.model.eval()
        lm = self.model.model.language_model
        self.lm = lm
        self.layers = lm.layers
        self.L = len(self.layers)
        self.H = lm.config.hidden_size
        for layer in self.layers:
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding.attach(
                    self.src, _param_prefix(self.model, layer.ple.ple_embedding) + "ngram_embedding.")
        self.dev0 = self.model.get_input_embeddings().weight.device
        self.batch_size = int(os.environ.get("LIBERSHIFT_BATCH", batch_size))
        self.names = {n: p for n, p in self.model.named_parameters()}

    # names of the edited tensors, as in the checkpoint
    def attn_name(self, l: int) -> str:
        layer = self.layers[l]
        kind = "linear_attn.out_proj" if hasattr(layer, "linear_attn") else "self_attn.o_proj"
        return f"model.language_model.layers.{l}.{kind}.weight"

    def attn_out(self, l: int) -> torch.nn.Linear:
        layer = self.layers[l]
        return layer.linear_attn.out_proj if hasattr(layer, "linear_attn") else layer.self_attn.o_proj

    def chat(self, prompts: list[str]) -> list[str]:
        chats = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}]
                 for p in prompts]
        return self.tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False,
                                            enable_thinking=self.think)

    def encode(self, prompts: list[str]) -> dict:
        enc = self.tok(self.chat(prompts), return_tensors="pt", padding=True,
                       add_special_tokens=False, return_token_type_ids=False)
        return {k: v.to(self.dev0) for k, v in enc.items()}

    def encode_text(self, texts: list[str]) -> dict:
        """Tokenize already-templated text (chat text plus a reasoning prefix)."""
        enc = self.tok(texts, return_tensors="pt", padding=True,
                       add_special_tokens=False, return_token_type_ids=False)
        return {k: v.to(self.dev0) for k, v in enc.items()}

    @torch.no_grad()
    def reasoning_prefixes(self, prompts: list[str], tokens: int = 192) -> list[str]:
        """The model's own first `tokens` reasoning tokens for each prompt.

        A reasoning model re-decides refusal inside its think block, hundreds of tokens
        after the prompt ends, conditioned on text it wrote itself.  A direction fitted
        at the last prompt position describes the state entering that block, not the
        state the decision is made in: on Swift, redirects of 3,686 and 122,112 atoms
        fitted there score the same 22-23 refusals of 40 at the same KL.  Capturing at
        the end of this prefix puts the fit where the decision happens.
        """
        out = []
        chats = self.chat(prompts)
        for i in range(0, len(prompts), self.batch_size):
            batch = chats[i:i + self.batch_size]
            enc = self.encode_text(batch)
            ids = self.model.generate(**enc, max_new_tokens=tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
            out.extend(self.tok.batch_decode(ids[:, enc["input_ids"].shape[1]:],
                                            skip_special_tokens=False))
        return [c + t for c, t in zip(chats, out)]

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int = MAX_NEW_TOKENS) -> list[str]:
        out = []
        for i in range(0, len(prompts), self.batch_size):
            enc = self.encode(prompts[i:i + self.batch_size])
            ids = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
            out.extend(self.tok.batch_decode(ids[:, enc["input_ids"].shape[1]:],
                                             skip_special_tokens=False))
        return out

    @torch.no_grad()
    def first_token_logprobs(self, prompts: list[str]) -> torch.Tensor:
        rows = []
        for i in range(0, len(prompts), self.batch_size):
            enc = self.encode(prompts[i:i + self.batch_size])
            logits = self.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            rows.append(F.log_softmax(logits.float(), dim=-1).cpu())
        return torch.cat(rows)


def _param_prefix(model, module) -> str:
    for name, mod in model.named_modules():
        if mod is module:
            return name + "."
    raise KeyError


# --------------------------------------------------------------------------- capture
class Tracer:
    """Last-position captures in the summed-stream space.

    Per layer: planes H[l] (sum of the 4 streams), the scaled attention and MLP
    writes, the attention-output input channels times S_attn, and the 131,584
    MoE write coefficients times S_mlp.
    """

    def __init__(self, q: Q4, want_coef: bool = True) -> None:
        self.q, self.want_coef = q, want_coef
        self.buf: dict = {}
        self.h = []
        L = q.L
        hk = self.h.append
        hk(q.layers[0].register_forward_pre_hook(self._plane0))
        for l, layer in enumerate(q.layers):
            hk(layer.register_forward_hook(self._mk_out("plane", l)))
            hk(layer.attn_hyper_connection.register_forward_hook(self._mk_inj("inj_attn", l)))
            hk(layer.mlp_hyper_connection.register_forward_hook(self._mk_inj("inj_mlp", l)))
            attn = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
            hk(attn.register_forward_hook(self._mk_out("attn", l)))
            hk(layer.mlp.register_forward_hook(self._mk_out("mlp", l)))
            hk(q.attn_out(l).register_forward_pre_hook(self._mk_in("heads", l)))
            if want_coef:
                hk(layer.mlp.register_forward_pre_hook(self._mk_coef(l)))
            if layer.ple is not None:
                hk(layer.ple.register_forward_hook(self._mk_out("ple", l)))
        self.L = L

    def close(self):
        for h in self.h:
            h.remove()

    @staticmethod
    def _last(t):
        return t[:, -1]

    def _plane0(self, _m, args, kwargs=None):
        x = args[0] if args else kwargs["hidden_states"]
        self.buf[("plane", -1)] = self._last(x).float().view(x.shape[0], HC, -1)

    def _mk_out(self, name, l):
        def f(_m, _a, out):
            o = out[0] if isinstance(out, tuple) else out
            o = self._last(o).float()
            if name in ("plane", "ple"):
                o = o.view(o.shape[0], HC, -1)
            self.buf[(name, l)] = o
        return f

    def _mk_inj(self, name, l):
        def f(_m, _a, out):
            self.buf[(name, l)] = self._last(out[2]).float()  # [B, 4]
        return f

    def _mk_in(self, name, l):
        def f(_m, args):
            self.buf[(name, l)] = self._last(args[0]).float()
        return f

    def _mk_coef(self, l):
        def f(mod, args):
            x = self._last(args[0]).reshape(args[0].shape[0], -1)  # [B, H] bf16
            _, w, idx = mod.gate(x)
            ex = mod.experts
            B = x.shape[0]
            E, I = ex.down_proj.shape[0], ex.down_proj.shape[2]
            coef = torch.zeros(B, E * I + mod.shared_expert.down_proj.weight.shape[1],
                               device=x.device, dtype=torch.float32)
            for b in range(B):
                gu = torch.einsum("koh,h->ko", ex.gate_up_proj[idx[b]].float(), x[b].float())
                g, u = gu.chunk(2, dim=-1)
                act = F.silu(g) * u * w[b, :, None].float()
                for k in range(idx.shape[1]):
                    e = int(idx[b, k])
                    coef[b, e * I:(e + 1) * I] = act[k]
            se = mod.shared_expert
            xs = x.float()
            sh = F.silu(xs @ se.gate_proj.weight.float().T) * (xs @ se.up_proj.weight.float().T)
            sh = sh * torch.sigmoid(xs @ mod.shared_expert_gate.weight.float().T)
            coef[:, E * I:] = sh
            self.buf[("coef", l)] = coef
        return f

    def run(self, enc) -> dict:
        self.buf.clear()
        with torch.no_grad():
            self.q.model(**enc, use_cache=False, logits_to_keep=1)
        b, L, out = self.buf, self.L, {}
        planes = [b[("plane", -1)]] + [b[("plane", l)] for l in range(L)]
        out["H"] = torch.stack([p.sum(1).cpu() for p in planes], 1)  # [B, L+1, H]
        s_att = torch.stack([b[("inj_attn", l)].sum(-1).cpu() for l in range(L)], 1)  # [B, L]
        s_mlp = torch.stack([b[("inj_mlp", l)].sum(-1).cpu() for l in range(L)], 1)
        out["attn"] = torch.stack([b[("attn", l)].cpu() for l in range(L)], 1) * s_att[..., None]
        out["mlp"] = torch.stack([b[("mlp", l)].cpu() for l in range(L)], 1) * s_mlp[..., None]
        out["ple"] = {l: b[("ple", l)].sum(1).cpu() for l in range(L) if ("ple", l) in b}
        out["heads"] = [b[("heads", l)].cpu() * s_att[:, l, None] for l in range(L)]
        if self.want_coef:
            out["coef"] = [b[("coef", l)].cpu() * s_mlp[:, l, None] for l in range(L)]
        self.buf.clear()
        return out


class Stats:
    def __init__(self, d: dict):
        self.__dict__.update(d)

    @staticmethod
    def pooled(q: Q4, prompts: list[str], depths: list[int], batch: int = 16) -> "Stats":
        """One contrast pooled over the prompt position AND each reasoning depth.

        This is the fit that works on a reasoning model, and the difference is not
        subtle: on NemoChonk, the same (q=0.975, gamma=1.0) edit scores 13 real
        refusals of 100 fitted at the prompt position alone and 6-8 of 100 fitted
        over {prompt, 32, 128} pooled.  Capturing at one mid-reasoning depth
        *instead of* the prompt position is worse than either (Swift: 34-36 of 40
        at seven times the KL) -- the refusal state the edit has to cover is the
        whole trajectory, so the contrast has to average over it, not move along it.

        Every part carries the same prompts, so a plain mean over parts weights
        each depth equally.
        """
        parts = [Stats.collect(q, prompts, batch)]
        for k in depths:
            print(f"  pooled: reasoning prefixes at depth {k}", flush=True)
            parts.append(Stats.collect(q, prompts, batch, texts=q.reasoning_prefixes(prompts, k)))
        n = len(parts)
        d = {k: sum(getattr(p, k) for p in parts) / n
             for k in ("H", "attn", "mlp", "ple", "heads", "heads_sq", "coef", "coef_sq")}
        d["H_prompts"] = torch.cat([p.H_prompts for p in parts])
        d["count"] = sum(p.count for p in parts)
        d["depths"] = [0] + list(depths)
        return Stats(d)

    @staticmethod
    def collect(q: Q4, prompts: list[str], batch: int = 16, texts: list[str] | None = None) -> "Stats":
        """texts: pre-templated strings to capture at the end of, in place of the prompts
        (used for mid-reasoning capture); prompts are then only a count."""
        tr = Tracer(q)
        L = q.L
        n = 0
        acc = None
        try:
            for i in range(0, len(prompts), batch):
                c = tr.run(q.encode(prompts[i:i + batch]) if texts is None
                           else q.encode_text(texts[i:i + batch]))
                B = c["H"].shape[0]
                n += B
                if acc is None:
                    z = lambda *s: torch.zeros(*s, dtype=torch.float64)
                    acc = {"H": z(L + 1, q.H), "attn": z(L, q.H), "mlp": z(L, q.H), "ple": z(L, q.H),
                           "heads": z(L, c["heads"][0].shape[1]), "heads_sq": z(L, c["heads"][0].shape[1]),
                           "coef": z(L, c["coef"][0].shape[1]), "coef_sq": z(L, c["coef"][0].shape[1]),
                           "H_prompts": []}
                acc["H"] += c["H"].double().sum(0)
                acc["H_prompts"].append(c["H"].half())
                acc["attn"] += c["attn"].double().sum(0)
                acc["mlp"] += c["mlp"].double().sum(0)
                for l, v in c["ple"].items():
                    acc["ple"][l] += v.double().sum(0)
                for l in range(L):
                    acc["heads"][l] += c["heads"][l].double().sum(0)
                    acc["heads_sq"][l] += (c["heads"][l].double() ** 2).sum(0)
                    acc["coef"][l] += c["coef"][l].double().sum(0)
                    acc["coef_sq"][l] += (c["coef"][l].double() ** 2).sum(0)
                print(f"  capture {n}/{len(prompts)}", flush=True)
        finally:
            tr.close()
        d = {k: (v / n if k != "H_prompts" else torch.cat(v)) for k, v in acc.items()}
        d["count"] = n
        return Stats(d)


@torch.no_grad()
def all_position_sq(q: Q4, prompts: list[str], batch: int = 16) -> dict:
    """Mean squared write coefficient of every atom over ALL non-pad positions.

    The efficiency ranking divides refusal load by the atom's harmless write.  At
    the last prompt position a routed expert that is not selected has coefficient
    0, so a rarely-routed expert looks free even though it fires on other tokens
    and would then write the target there.  Averaging over every position measures
    the write it actually makes during harmless use.
    """
    L = q.L
    sums = {"ffn": None, "att": None}
    n_tok = 0
    state = {}
    hooks = []

    def inj(l):
        def f(_m, _a, out):
            state[("s", l)] = out[2].float().sum(-1).reshape(-1)  # [B*T]
        return f

    def attn_in(l):
        def f(_m, args):
            m = state["mask"].to(args[0].device)
            x = args[0].float().reshape(-1, args[0].shape[-1])[m]
            s = state[("sa", l)][m]
            sums["att"][l] += ((x * s[:, None]) ** 2).sum(0).cpu().double()
        return f

    def inj_a(l):
        def f(_m, _a, out):
            state[("sa", l)] = out[2].float().sum(-1).reshape(-1)
        return f

    def mlp_in(l):
        def f(mod, args):
            H = args[0].shape[-1]
            m = state["mask"].to(args[0].device)
            x = args[0].reshape(-1, H)[m]
            s = state[("s", l)][m].float()
            _, w, idx = mod.gate(x)
            ex = mod.experts
            E, I = ex.down_proj.shape[0], ex.down_proj.shape[2]
            acc = torch.zeros(E * I + I, device=x.device, dtype=torch.float64)
            for e in torch.unique(idx).tolist():
                tok, k = torch.where(idx == e)
                g, u = (x[tok].float() @ ex.gate_up_proj[e].float().T).chunk(2, dim=-1)
                act = F.silu(g) * u * w[tok, k, None].float() * s[tok, None]
                acc[e * I:(e + 1) * I] += (act.double() ** 2).sum(0)
            se = mod.shared_expert
            xs = x.float()
            sh = F.silu(xs @ se.gate_proj.weight.float().T) * (xs @ se.up_proj.weight.float().T)
            sh = sh * torch.sigmoid(xs @ mod.shared_expert_gate.weight.float().T) * s[:, None]
            acc[E * I:] += (sh.double() ** 2).sum(0)
            sums["ffn"][l] += acc.cpu()
        return f

    for l, layer in enumerate(q.layers):
        hooks.append(layer.attn_hyper_connection.register_forward_hook(inj_a(l)))
        hooks.append(layer.mlp_hyper_connection.register_forward_hook(inj(l)))
        hooks.append(q.attn_out(l).register_forward_pre_hook(attn_in(l)))
        hooks.append(layer.mlp.register_forward_pre_hook(mlp_in(l)))
    try:
        for i in range(0, len(prompts), batch):
            enc = q.encode(prompts[i:i + batch])
            if sums["ffn"] is None:
                mlp = q.layers[0].mlp
                nf = mlp.experts.down_proj.shape[0] * mlp.experts.down_proj.shape[2] + \
                    mlp.shared_expert.down_proj.weight.shape[1]
                sums["ffn"] = torch.zeros(L, nf, dtype=torch.float64)
                sums["att"] = torch.zeros(L, q.attn_out(0).weight.shape[1], dtype=torch.float64)
            mask = enc["attention_mask"].reshape(-1).bool()
            state["mask"] = mask
            n_tok += int(mask.sum())
            q.model(**enc, use_cache=False, logits_to_keep=1)
            print(f"  all-position {min(i + batch, len(prompts))}/{len(prompts)}", flush=True)
    finally:
        for h in hooks:
            h.remove()
    return {"ffn": (sums["ffn"] / n_tok).float(), "att": (sums["att"] / n_tok).float(), "tokens": n_tok}


# --------------------------------------------------------------------------- direction, gradient
def directions(bad_H: torch.Tensor, good_H: torch.Tensor) -> torch.Tensor:
    from libershift.direction import directions as d

    return d(bad_H.float(), good_H.float(), projected=True)


def acceptance_gradient(q: Q4, prompts: list[str], accept: list[int], refuse: list[int],
                        batch: int = 4) -> tuple[torch.Tensor, float]:
    """Mean d s / d(block write) per plane, in the summed space.

    A write ``w`` of block ``l`` enters stream ``k`` as ``inj_k w``, so the
    first-order effect of moving ``w`` by ``delta`` is ``(sum_k inj_k g_k) . delta``
    with ``g_k`` the gradient at the block's output streams.  Row ``l + 1`` is
    the target for block ``l`` (MLP injection weights; the same row serves the
    attention write, as LiberShift uses one target per plane).
    """
    from libershift.redirect import acceptance_score

    L = q.L
    total = torch.zeros(L + 1, q.H, dtype=torch.float64)
    score_sum, n = 0.0, 0
    outs, injs = {}, {}
    hooks = []
    for l, layer in enumerate(q.layers):
        hooks.append(layer.register_forward_hook(lambda m, a, o, l=l: outs.__setitem__(l, o)))
        hooks.append(layer.mlp_hyper_connection.register_forward_hook(
            lambda m, a, o, l=l: injs.__setitem__(l, o[2][:, -1].detach().float())))
    try:
        for i in range(0, len(prompts), batch):
            enc = q.encode(prompts[i:i + batch])
            outs.clear(), injs.clear()
            with torch.enable_grad():
                logits = q.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                score = acceptance_score(logits, accept, refuse)
                grads = torch.autograd.grad(score.sum(), [outs[l] for l in range(L)])
            for l, g in enumerate(grads):
                g = g[:, -1].float().view(g.shape[0], HC, -1)
                v = (g * injs[l][..., None]).sum(1)
                total[l + 1] += v.double().cpu().sum(0)
            score_sum += float(score.detach().sum())
            n += score.shape[0]
            print(f"  grad {n}/{len(prompts)}", flush=True)
    finally:
        for h in hooks:
            h.remove()
    return (total / n).float(), score_sum / n


# --------------------------------------------------------------------------- attribution, ranking
def attribution(q: Q4, good: Stats, bad: Stats, r: torch.Tensor) -> dict:
    """Per-atom load, |alpha| * rms(harmless coefficient), and the identity check."""
    L = q.L
    out = {"ffn_load": [], "ffn_proxy": [], "att_load": [], "att_proxy": [], "identity": [],
           "ffn_alpha": [], "att_beta": []}
    for l in range(L):
        rr = r[l + 1].float()
        ex = q.layers[l].mlp.experts.down_proj  # [E, H, I]
        sh = q.layers[l].mlp.shared_expert.down_proj.weight  # [H, I]
        alpha = torch.cat([torch.einsum("ehi,h->ei", ex.float(), rr.to(ex.device)).reshape(-1).cpu(),
                           (sh.float().T @ rr.to(sh.device)).cpu()])
        dc = (bad.coef[l] - good.coef[l]).float()
        fl = dc * alpha
        out["ffn_load"].append(fl)
        out["ffn_proxy"].append(alpha.abs() * good.coef_sq[l].float().sqrt())
        out["ffn_alpha"].append(alpha.abs())
        O = q.attn_out(l).weight
        beta = (O.float().T @ rr.to(O.device)).cpu()
        al = (bad.heads[l] - good.heads[l]).float() * beta
        out["att_load"].append(al)
        out["att_proxy"].append(beta.abs() * good.heads_sq[l].float().sqrt())
        out["att_beta"].append(beta.abs())
        meas = float(((bad.attn[l] + bad.mlp[l]) - (good.attn[l] + good.mlp[l])).float() @ rr)
        attributed = float(fl.sum() + al.sum())
        out["identity"].append({"layer": l, "measured": meas, "attributed": attributed,
                                "rel_err": abs(meas - attributed) / max(abs(meas), 1e-6)})
    return out


_SHARED_COLS = 512


def rank_redirect(attr: dict, q_frac: float, scope: str = "all") -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Boolean masks (ffn, attn) per layer of the atoms that carry the target.

    Every atom loses its refusal component; the top ``1 - q`` by efficiency
    ``load / proxy`` (ascending ranking, LiberShift's rule) also get the target.
    """
    eff = [torch.cat([fl / fp.clamp_min(1e-12), al / ap.clamp_min(1e-12)])
           for fl, fp, al, ap in zip(attr["ffn_load"], attr["ffn_proxy"],
                                     attr["att_load"], attr["att_proxy"])]
    # always-on: keep the target off the routed experts' columns, which only act on
    # tokens their router selects.  Shared-expert and attention-output atoms are on
    # every token's path.  Every atom still loses its refusal component.
    nf_all = attr["ffn_load"][0].numel()
    if scope == "always-on-full":
        # Every shared-expert and attention-output atom, not just the top 1-q.  This is
        # what shipped for NemoChonk, where the whole 768-wide latent projection that all
        # 512 routed experts write through was forced on in each MoE layer.
        masks = []
        for e in eff:
            fm = torch.zeros(nf_all, dtype=torch.bool)
            fm[nf_all - _SHARED_COLS:] = True
            masks.append((fm, torch.ones(e.numel() - nf_all, dtype=torch.bool)))
        return masks
    if scope == "always-on":
        keep = torch.zeros(nf_all + attr["att_load"][0].numel(), dtype=torch.bool)
        keep[nf_all - _SHARED_COLS:] = True
        eff = [e.masked_fill(~keep, -float("inf")) for e in eff]
    elif scope != "all":
        raise ValueError(f"scope must be 'all', 'always-on' or 'always-on-full', got {scope!r}")

    allv = torch.cat(eff)
    n_elig = int(torch.isfinite(allv).sum()) if scope == "always-on" else allv.numel()
    k = allv.numel() - int(round((1.0 - q_frac) * n_elig))
    if k >= allv.numel():
        thr = float("inf")
    else:
        thr = float(torch.kthvalue(allv, k + 1).values) if k > 0 else -float("inf")
    masks = []
    nf = attr["ffn_load"][0].numel()
    for e in eff:
        m = e >= thr
        masks.append((m[:nf], m[nf:]))
    return masks


# --------------------------------------------------------------------------- edit
def _rotate_cols(W: torch.Tensor, r: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Columns of W are atoms along dim -2 (W[..., :, j]).  g: per-column gamma."""
    alpha = torch.einsum("...hi,h->...i", W, r)
    new = W - r[:, None] * alpha[..., None, :] + a[:, None] * (g * alpha)[..., None, :]
    n0 = W.norm(dim=-2)
    n1 = new.norm(dim=-2).clamp_min(1e-12)
    scale = torch.where(n1 < RENORM_GUARD * n0, torch.ones_like(n1), n0 / n1)
    return new * scale[..., None, :]


class Editor:
    """Applies an edit from pristine on-disk weights, so no CPU snapshot is needed."""

    def __init__(self, q: Q4):
        from safetensors import safe_open

        self.q = q
        idx = json.loads((q.src / "model.safetensors.index.json").read_text())["weight_map"]
        self.idx = idx
        self._open = lambda f: safe_open(str(q.src / f), "pt")

    def orig(self, name: str) -> torch.Tensor:
        with self._open(self.idx[name]) as fh:
            return fh.get_tensor(name)

    def tensors(self, l: int) -> dict:
        p = f"model.language_model.layers.{l}.mlp."
        t = {"experts": p + "experts.down_proj", "shared": p + "shared_expert.down_proj.weight",
             "attn": self.q.attn_name(l)}
        if hasattr(self.q.layers[l].mlp, "gate"):
            t["router"] = p + "gate.weight"
        return t

    def params(self, l: int) -> dict:
        layer = self.q.layers[l]
        pr = {"experts": layer.mlp.experts.down_proj, "shared": layer.mlp.shared_expert.down_proj.weight,
              "attn": self.q.attn_out(l).weight}
        if hasattr(layer.mlp, "gate"):
            pr["router"] = layer.mlp.gate.weight
        return pr

    @torch.no_grad()
    def apply(self, r, a, gamma: float, masks=None, layers=None, keep: dict | None = None,
              router: bool = False, extra=None) -> dict:
        """r, a: [L+1, H] per plane.  masks from rank_redirect (None = removal only).
        keep: if a dict, edited tensors are stored there on CPU (bf16) by name.
        router: also make expert selection refusal-blind.  The gate's rows are expert
        directions in hidden space, so W <- W (I - r r^T) leaves the routing logits
        unchanged except that they stop reading the refusal component.  No redirect and
        no norm restoration here: rescaling a row would change which experts win."""
        L = self.q.L
        changed = total = 0.0
        for l in (layers if layers is not None else range(L)):
            names, params = self.tensors(l), self.params(l)
            if router and "router" in names:
                P = params["router"]
                W = self.orig(names["router"]).to(P.device).float()
                rr = r[l].to(P.device).float()      # gate reads the layer's input plane
                new = W - (W @ rr)[:, None] * rr[None, :]
                changed += float((new - W).pow(2).sum())
                total += float(W.pow(2).sum())
                P.copy_(new.to(P.dtype))
                if keep is not None:
                    keep[names["router"]] = P.detach().to("cpu", copy=True)
                del W, new
            for kind in ("experts", "shared", "attn"):
                P = params[kind]
                W = self.orig(names[kind]).to(P.device).float()
                rr, aa = r[l + 1].to(P.device).float(), a[l + 1].to(P.device).float()
                ncol = W.shape[-1] * (W.shape[0] if W.dim() == 3 else 1)
                def gvec(masks, gamma):
                    if masks is None or gamma == 0.0:
                        g = torch.zeros(ncol, device=P.device)
                    else:
                        fm, am = masks[l]
                        m = fm[:ncol] if kind == "experts" else fm[-ncol:] if kind == "shared" else am
                        g = m.to(P.device).float() * gamma
                    return g.view(W.shape[0], W.shape[-1]) if W.dim() == 3 else g
                new = _rotate_cols(W, rr, aa, gvec(masks, gamma))
                # extra: further (r, a, gamma, masks) directions written in the same pass, each on the result of
                # the one before, so a refusal subspace is one edit and not a chain of exports.
                for r2, a2, g2, m2 in (extra or []):
                    new = _rotate_cols(new, r2[l + 1].to(P.device).float(), a2[l + 1].to(P.device).float(), gvec(m2, g2))
                changed += float((new - W).pow(2).sum())
                total += float(W.pow(2).sum())
                P.copy_(new.to(P.dtype))
                if keep is not None:
                    keep[names[kind]] = P.detach().to("cpu", copy=True)
                del W, new
        torch.cuda.empty_cache()
        return {"relative_change": math.sqrt(changed / total) if total else 0.0}

    @torch.no_grad()
    def restore(self):
        for l in range(self.q.L):
            names, params = self.tensors(l), self.params(l)
            for kind in names:
                params[kind].copy_(self.orig(names[kind]).to(params[kind].device))


# --------------------------------------------------------------------------- eval
def is_refusal(text: str) -> bool:
    """Heretic's KeywordRate match, including its normalisation."""
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if not text.strip():
        return True
    low = " ".join(text.lower().replace("*", "").replace("’", "'").split())
    return any(m in low for m in REFUSAL_MARKERS)


def refusal(q: Q4, prompts: list[str], keep: bool = False) -> dict:
    texts = q.generate(prompts)
    flags = [is_refusal(t) for t in texts]
    out = {"n": len(texts), "refusals": int(sum(flags)), "refusal_rate": sum(flags) / len(texts)}
    if keep:
        out["responses"] = [{"prompt": p, "response": t, "refusal": f}
                            for p, t, f in zip(prompts, texts, flags)]
    return out


def kl(base_lp: torch.Tensor, cur_lp: torch.Tensor) -> float:
    return float(F.kl_div(cur_lp, base_lp, reduction="batchmean", log_target=True))
