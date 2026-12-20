"""LiberShift on Mistral NemoChonk (Mistral 5 Nano, 95B-A7B): native torch runtime.

There is no transformers implementation of this architecture, so this module
runs the checkpoint directly from its Mistral-format safetensors.  The forward
pass follows llama.cpp's ``src/models/nemochonk.cpp`` and Mistral's reference
vLLM implementation; ``scripts/56_nemochonk_parity.py`` checks it against
llama.cpp's logits.

Architecture (40 blocks, ``hybrid_layer_pattern``):

* **Wide residual.**  The state is 3 streams x 3072.  A sublayer reads
  ``rms_norm(sum_k sigmoid(read_k) h_k)`` and writes ``h_k <- ret_k h_k + w_k u``
  with ``w_k = 2 sigmoid(write_k)`` and ``ret_k = 1 - 0.1 sigmoid(-retention_k)``.
  Planes, directions and loads live in the summed space ``H = sum_k h_k``, where
  a write ``u`` lands as ``S u`` with ``S = sum_k w_k``.  The write weights are
  parameters, so ``S`` is a per-sublayer constant.
* **Mixers.**  32 Gated DeltaProduct blocks (3 Householder updates per token,
  run as consecutive delta-rule steps) and 8 multi-query attention blocks (no
  RoPE; the sparse indexer only prunes beyond 2,048 keys, so every sequence here
  is dense).
* **FFN.**  4 dense clamped-ReLU^2 FFNs and 28 latent MoE layers: 512 MXFP4
  experts (top-10, sigmoid routing with score-space bias, x3.16) working in a
  768-wide latent, an RMS norm, then one BF16 ``routed_expert_up_proj``
  (768 -> 3072), plus a shared clamped-ReLU^2 expert.

Write atoms (all BF16 columns, so the edit never touches the MXFP4 experts):
the mixer output projections (``attention.wo``: 1,536 columns on a DeltaProduct
block, 4,096 on attention), the dense FFN ``w2`` (12,288), and on MoE layers the
shared expert's ``w2`` (4,096) plus the 768 columns of ``routed_expert_up_proj``,
through which every routed expert's output passes.

The edit per column is LiberShift's, unchanged:
``d <- renorm(d - (d.r) r + gamma (d.r) a)`` with the 0.25 norm guard.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .constants import MAX_NEW_TOKENS, MODELS, REFUSAL_MARKERS, SYSTEM_PROMPT

RENORM_GUARD = 0.25
NS = 3  # residual streams
SRC = Path(os.environ.get("LIBERSHIFT_NEMOCHONK_SRC",
                          MODELS / "NemoChonk-Nano-95B-A7B-Preview")).expanduser()
TOK = Path(os.environ.get("LIBERSHIFT_NEMOCHONK_TOK", SRC / "hf-tokenizer")).expanduser()
# The template has no "off": an empty think block is the direct-answer mode used for
# the fit and the sweep (the analogue of enable_thinking=False on other models).
THINK_PREFILL = os.environ.get("LIBERSHIFT_NEMOCHONK_PREFILL", "[THINK][/THINK]")
EFFORT = os.environ.get("LIBERSHIFT_NEMOCHONK_EFFORT", "low")
# Protocol.  "direct": the prompt ends with an empty think block and the answer is judged.
# "think": the prompt ends with [THINK] (set LIBERSHIFT_NEMOCHONK_PREFILL=[THINK]); the model
# reasons for up to THINK_BUDGET tokens (the block is closed for it at the budget), and only the
# answer after [/THINK] counts toward max_new_tokens and is returned.
PROTOCOL = os.environ.get("LIBERSHIFT_NEMOCHONK_PROTOCOL", "direct")
THINK_BUDGET = int(os.environ.get("LIBERSHIFT_NEMOCHONK_THINK_BUDGET", "256"))
THINK_END = "[/THINK]"
MAX_DENSE_KEYS = 2048  # dsa.topk: beyond this the indexer would prune keys

_FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """[..., R, C/2] uint8 (element 2i low nibble) + [..., R, C/32] E8M0 -> [..., R, C]."""
    lut = torch.tensor(_FP4, dtype=dtype, device=packed.device)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2).int()
    vals = lut[codes]
    sc = torch.exp2(scale.float() - 127.0).to(dtype)
    return (vals.unflatten(-1, (-1, 32)) * sc[..., None]).flatten(-2)


def rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        y = y * w.float()
    return y.to(x.dtype)


def relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    c = (clamp * torch.tanh(x.float() / clamp)).to(x.dtype)
    return torch.relu(c).square()


def l2n(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + eps)


def _gdr_chunk(q, k, v, g, beta, state=None):
    from transformers.models.qwen3_next.modeling_qwen3_next import torch_chunk_gated_delta_rule

    return torch_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=state,
                                        output_final_state=True, use_qk_l2norm_in_kernel=False)


# --------------------------------------------------------------------------- model
class Block:
    """One of the 40 blocks: mixer ('M' DeltaProduct | '*' attention) + FFN ('-' | 'E' | '')."""

    def __init__(self, idx: int, code: str, dev: torch.device):
        self.idx, self.dev = idx, dev
        self.mixer = "gdp" if code[0] == "M" else "mqa"
        self.ffn = {"-": "dense", "E": "moe"}.get(code[1:], None)
        self.w: dict[str, torch.Tensor] = {}
        self.ckpt: dict[str, str] = {}  # short name -> checkpoint tensor name
        self.exp = None  # (w1, s1, w2, s2) stacked MXFP4 experts


class NemoChonk:
    """Loaded model plus the LiberShift protocol (chat, generate, first-token logits)."""

    def __init__(self, src: Path = SRC, tok: Path = TOK, devices=("cuda:0", "cuda:1"),
                 batch_size: int = 32, split: int = 20):
        from safetensors import safe_open
        from transformers import AutoTokenizer

        self.src = Path(src)
        p = json.loads((self.src / "params.json").read_text())
        self.p = p
        self.H = p["dim"]
        self.eps = p["norm_eps"]
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        self.max_forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        moe = p["moe"]
        self.n_exp, self.topk, self.routed_scale = moe["num_experts"], moe["num_experts_per_tok"], moe["routed_scale"]
        assert moe["renorm_strategy"] == "NORMALIZED_SIGMOID" and moe["router_bias_space"] == "score"
        gdp = p["gdp"]
        self.gh, self.gk, self.gv, self.gr = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"], gdp["num_householder"]
        assert gdp["n_v_heads"] == self.gh and gdp["decay"]["lower_bound"] is None
        self.nh, self.hd = p["n_heads"], p["head_dim"]
        codes = re.findall(r"[M*][-E]?", p["hybrid_layer_pattern"])
        assert "".join(codes) == p["hybrid_layer_pattern"]
        self.devs = [torch.device(d) for d in devices]
        self.blocks = [Block(i, c, self.devs[0 if i < split else 1]) for i, c in enumerate(codes)]
        # checkpoint layers are numbered per sublayer (one per pattern character)
        self.block_of = [bi for bi, c in enumerate(codes) for _ in c]
        j = 0
        for b, c in zip(self.blocks, codes):
            b.mix_j, b.ffn_j = j, (j + 1 if len(c) == 2 else None)
            j += len(c)
        self.L = len(self.blocks)
        self.batch_size = batch_size
        # htap(block, kind, x): optional hook seeing the full input of each linear group
        # (kind: mix = q/k/v/gate input, wo, ffn = w1 input, w2) - used by quantizers
        self.htap = None

        self.tok = AutoTokenizer.from_pretrained(tok)
        self._tok_lock = threading.Lock()
        # torch initialises its linalg backends lazily and that step is not thread-safe;
        # touch it once per device before batches run in threads
        for d in self.devs:
            e = torch.eye(4, device=d)
            torch.linalg.solve_triangular(e, e, upper=False, unitriangular=True)
            torch.linalg.inv(e)
            torch.cholesky_inverse(e)
        self.tok.padding_side = "left"
        self.eos_id = self.tok.eos_token_id
        self.pad_id = self.tok.pad_token_id

        index = json.loads((self.src / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self.index = index
        by_file: dict[str, list[str]] = {}
        for name, f in index.items():
            if name.startswith(("layers.", "tok_embeddings", "output.", "norm.", "wide_residual_readout")):
                by_file.setdefault(f, []).append(name)
        self.top: dict[str, torch.Tensor] = {}
        expert_re = re.compile(r"layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
        for f, names in sorted(by_file.items()):
            with safe_open(str(self.src / f), "pt") as fh:
                for name in names:
                    if name.endswith("qscale_weight") or ".indexer." in name:
                        continue  # serving-time FP8 scales; the indexer is idle below 2,048 keys
                    m = expert_re.match(name)
                    if m:
                        b = self.blocks[self.block_of[int(m.group(1))]]
                        if b.exp is None:
                            b.exp = {}
                        key = m.group(3) + ("s" if m.group(4) == "weight_scale" else "")
                        t = fh.get_tensor(name)
                        if key not in b.exp:
                            b.exp[key] = torch.empty((self.n_exp, *t.shape), dtype=t.dtype, device=b.dev)
                        b.exp[key][int(m.group(2))].copy_(t)
                        continue
                    if name.startswith("layers."):
                        bi = self.block_of[int(name.split(".")[1])]
                        b = self.blocks[bi]
                        short = name.split(".", 2)[2]
                        b.w[short] = fh.get_tensor(name).to(b.dev)
                        b.ckpt[short] = name
                    else:
                        dev = self.devs[0] if name.startswith("tok_") else self.blocks[-1].dev
                        self.top[name] = fh.get_tensor(name).to(dev)
            print(f"  loaded {f}", flush=True)
        for b in self.blocks:
            w = b.w
            b.attn_read = torch.sigmoid(w["attention_connection.reader.read_logit"].float())
            b.attn_write = 2 * torch.sigmoid(w["attention_connection.writer.write_logit"].float())
            b.attn_ret = 1 - self.max_forget * torch.sigmoid(-w["attention_connection.writer.discount.retention_logit"].float())
            if b.ffn:
                b.ffn_read = torch.sigmoid(w["ffn_connection.reader.read_logit"].float())
                b.ffn_write = 2 * torch.sigmoid(w["ffn_connection.writer.write_logit"].float())
                b.ffn_ret = 1 - self.max_forget * torch.sigmoid(-w["ffn_connection.writer.discount.retention_logit"].float())
            if b.ffn == "moe":
                b.sc_read = torch.sigmoid(w["shortcut_moe_reader.read_logit"].float())
            if b.mixer == "gdp":
                w["_qkv"] = torch.cat([w.pop("attention.wq.weight"), w.pop("attention.wk.weight"),
                                       w.pop("attention.wv.weight")])
                w["_conv"] = torch.cat([w["attention.q_conv1d.weight"], w["attention.k_conv1d.weight"],
                                        w["attention.v_conv1d.weight"]]).float()
                w["_A"] = -torch.exp(w["attention.decay.A_log"].float())
        self.head_read = torch.sigmoid(self.top["wide_residual_readout.read_logit"].float())
        self.names = {}
        self.hooks = None  # capture callbacks, see Tracer

    # ------------------------------------------------------------------ chat
    def chat(self, prompts: list[str]) -> list[str]:
        chats = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}] for p in prompts]
        txt = self.tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False,
                                           reasoning_effort=EFFORT)
        suffix = getattr(self, "_suffix", None) or {}
        return [t + THINK_PREFILL + suffix.get(p, "") for t, p in zip(txt, prompts)]

    @torch.no_grad()
    def reasoning_prefix(self, prompts: list[str], k: int, batch: int = 32) -> dict[str, str]:
        """The model's own first k reasoning tokens (greedy) after [THINK], per prompt; a prefix
        stops before [/THINK] when the model closes its reasoning earlier."""
        end = self.tok.convert_tokens_to_ids(THINK_END)
        out = {}
        for i in range(0, len(prompts), batch):
            chunk = prompts[i:i + batch]
            enc = self.encode(chunk)
            ids, mask = enc["input_ids"], enc["attention_mask"]
            cache: dict = {}
            logits = self.forward(ids, mask, cache=cache)
            B = ids.shape[0]
            toks = [[] for _ in range(B)]
            done = [False] * B
            for _ in range(k):
                nxt = logits[:, -1].argmax(-1)
                for j in range(B):
                    t = int(nxt[j])
                    if not done[j]:
                        if t in (end, self.eos_id):
                            done[j] = True
                        else:
                            toks[j].append(t)
                if all(done):
                    break
                mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=mask.device)], 1)
                logits = self.forward(nxt[:, None].to(ids.device), mask, cache=cache)
            with self._tok_lock:
                for p, t in zip(chunk, toks):
                    out[p] = self.tok.decode(t, skip_special_tokens=False)
            print(f"  reasoning prefixes {min(i + batch, len(prompts))}/{len(prompts)}", flush=True)
        return out

    def encode(self, prompts: list[str]) -> dict:
        with self._tok_lock:  # fast tokenizers are not safe to call from two threads at once
            enc = self.tok(self.chat(prompts), return_tensors="pt", padding=True, add_special_tokens=False,
                           return_token_type_ids=False)
        return {k: v.to(self.devs[0]) for k, v in enc.items()}

    # ------------------------------------------------------------------ pieces
    def _read(self, streams, a):  # streams [B,T,NS,H] fp32, a [NS]
        return torch.einsum("btsh,s->bth", streams, a.to(streams.device))

    def _write(self, streams, ret, wgt, u):
        return streams * ret.to(streams.device)[:, None] + wgt.to(streams.device)[:, None] * u.float().unsqueeze(-2)

    def _mqa(self, b: Block, x, mask, cache):
        B, T, _ = x.shape
        w = b.w
        q = (x @ w["attention.wq.weight"].T).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = (x @ w["attention.wk.weight"].T).view(B, T, 1, self.hd).transpose(1, 2)
        v = (x @ w["attention.wv.weight"].T).view(B, T, 1, self.hd).transpose(1, 2)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]
        assert S <= MAX_DENSE_KEYS, "sequences beyond 2,048 keys need the sparse indexer"
        keymask = mask[:, None, None, :].bool()  # [B,1,1,S] (whole history, pads False)
        causal = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
        am = keymask & causal[None, None]
        # a left-pad query has no valid key; let it see itself so no row is all-masked (NaN)
        am = (
            am | (torch.arange(S, device=x.device)[None, :] == (S - T + torch.arange(T, device=x.device))[:, None])[None, None])
        o = F.scaled_dot_product_attention(q, k.expand(-1, self.nh, -1, -1), v.expand(-1, self.nh, -1, -1),
                                           attn_mask=am, scale=1.0 / math.sqrt(self.hd))
        o = o.transpose(1, 2).reshape(B, T, self.nh * self.hd)
        return o  # wo input ("heads")

    def _gdp(self, b: Block, x, valid, cache):
        """valid: [B,T] bool for the new tokens.  Returns the wo input [B,T,1536]."""
        B, T, _ = x.shape
        w = b.w
        h, dk, dv, r = self.gh, self.gk, self.gv, self.gr
        qkv = (x @ w["_qkv"].T) * valid[..., None].to(x.dtype)  # zero at pads: no conv history
        C = qkv.shape[-1]
        hist = cache.get("conv") if cache is not None else None
        if hist is None:
            hist = qkv.new_zeros(B, 3, C)
        full = torch.cat([hist, qkv], 1)  # [B, 3+T, C]
        if cache is not None:
            cache["conv"] = full[:, -3:].detach()
        conv = F.conv1d(full.transpose(1, 2).float(), w["_conv"][:, None, :], groups=C).transpose(1, 2)
        mixed = F.silu(conv).to(x.dtype)  # [B,T,C]
        qd, kd = h * dk, h * r * dk
        q = l2n(mixed[..., :qd].view(B, T, h, dk))
        k = l2n(mixed[..., qd:qd + kd].view(B, T, h, r, dk))
        v = mixed[..., qd + kd:].view(B, T, h, r, dv).float()
        beta = torch.sigmoid((x @ w["attention.w_beta.weight"].T).float()).view(B, T, h, r)
        g = w["_A"] * F.softplus((x @ w["attention.w_decay.weight"].T).float() + w["attention.decay.dt_bias"].float())
        vm = valid[..., None].float()
        beta = beta * vm[..., None]
        g = g * vm  # pads: no decay, no update
        # each token = r consecutive delta-rule steps; decay on the first, read on the last
        qe = q.new_zeros(B, T, r, h, dk)
        qe[:, :, -1] = q
        ge = g.new_zeros(B, T, r, h)
        ge[:, :, 0] = g
        ke = k.transpose(2, 3).reshape(B, T * r, h, dk)
        ve = v.transpose(2, 3).reshape(B, T * r, h, dv)
        be = beta.transpose(2, 3).reshape(B, T * r, h)
        state = cache.get("state") if cache is not None else None
        out, fin = _gdr_chunk(qe.reshape(B, T * r, h, dk), ke, ve, ge.reshape(B, T * r, h), be, state)
        if cache is not None:
            cache["state"] = fin.detach()
        out = out.view(B, T, r, h, dv)[:, :, -1].reshape(B, T, h * dv)
        gate = F.silu((x @ w["attention.wo_gate.weight"].T).float())
        o = (out.float() * gate).view(B, T, h, dv)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps)
        o = o.reshape(B, T, h * dv) * w["attention.o_norm.weight"].float()
        return o.to(x.dtype)

    def _experts(self, b: Block, lat, idx, wts):
        """lat [N,768] bf16, idx [N,K], wts [N,K] -> [N,768] (MXFP4 dequantized per chunk)."""
        N, K = idx.shape
        e = idx.reshape(-1)
        tok = torch.arange(N, device=lat.device).repeat_interleave(K)
        order = torch.argsort(e, stable=True)
        e_s, tok_s, w_s = e[order], tok[order], wts.reshape(-1)[order]
        uniq, counts = torch.unique_consecutive(e_s, return_counts=True)
        starts = torch.cumsum(counts, 0) - counts
        gid = torch.repeat_interleave(torch.arange(len(uniq), device=lat.device), counts)
        pos = torch.arange(len(e_s), device=lat.device) - starts[gid]
        maxn = int(counts.max())
        U = len(uniq)
        X = lat.new_zeros(U, maxn, lat.shape[-1])
        X[gid, pos] = lat[tok_s]
        out = lat.new_zeros(N, lat.shape[-1], dtype=torch.float32)
        ex = b.exp
        # per expert: hidden [maxn, 4096] bf16 plus ~32 MB of dequant temporaries per matrix
        step = max(1, min(U, int(3_000_000_000 // (maxn * 4096 * 2 * 2 + 64_000_000))))
        Ys = []
        for c0 in range(0, U, step):
            ids = uniq[c0:c0 + step]
            W1 = dequant_mxfp4(ex["w1"][ids], ex["w1s"][ids])  # [c,4096,768]
            Hh = relu2(torch.bmm(X[c0:c0 + step], W1.transpose(1, 2)), self.clamp)
            del W1
            W2 = dequant_mxfp4(ex["w2"][ids], ex["w2s"][ids])  # [c,768,4096]
            Ys.append(torch.bmm(Hh, W2.transpose(1, 2)))
            del W2, Hh
        Y = torch.cat(Ys)[gid, pos].float() * w_s[:, None].float()
        return out.index_add(0, tok_s, Y).to(lat.dtype)

    def _moe(self, b: Block, x_ffn, shortcut, cap_coef):
        B, T, Hd = x_ffn.shape
        w = b.w
        sc = shortcut.reshape(-1, Hd)
        logits = sc.float() @ w["gate.weight"].float().T
        scores = torch.sigmoid(logits)
        sel = torch.topk(scores + w["router_biases"].float(), self.topk, dim=-1).indices
        wts = scores.gather(1, sel)
        wts = wts / wts.sum(-1, keepdim=True) * self.routed_scale
        lat = sc @ w["routed_expert_down_proj.weight"].T
        if torch.is_grad_enabled():
            routed = checkpoint(self._experts, b, lat, sel, wts, use_reentrant=False)
        else:
            routed = self._experts(b, lat, sel, wts)
        routed = rms(routed, w["routed_expert_norm.weight"], self.eps).view(B, T, -1)
        sh_act = relu2(x_ffn @ w["shared_experts.w1.weight"].T, self.clamp)
        if self.htap is not None:
            self.htap(b.idx, "w2", sh_act)
        out = sh_act @ w["shared_experts.w2.weight"].T + routed @ w["routed_expert_up_proj.weight"].T
        if cap_coef is not None:
            cap_coef(torch.cat([sh_act, routed], -1))
        return out

    def _dense(self, b: Block, x, cap_coef):
        act = relu2(x @ b.w["ffn.ffn.w1.weight"].T, self.clamp)
        if self.htap is not None:
            self.htap(b.idx, "w2", act)
        if cap_coef is not None:
            cap_coef(act)
        return act @ b.w["ffn.ffn.w2.weight"].T

    # ------------------------------------------------------------------ forward
    def forward(self, ids, mask, cache=None, cap=None, keep_last=True, taps=None):
        """ids/mask [B,T] (new tokens; mask covers the whole history when caching).

        cap: callable(kind, block, tensor) receiving last-position captures.
        taps: dict filled with the per-block update tensors (for gradients).
        Returns logits [B, T or 1, V] (fp32).
        """
        B, T = ids.shape
        valid = mask[:, -T:].bool()
        x = self.top["tok_embeddings.weight"][ids.to(self.devs[0])]
        streams = x.float().unsqueeze(-2).expand(B, T, NS, self.H).contiguous()
        if torch.is_grad_enabled():
            streams.requires_grad_(True)  # weights are frozen; gradients flow to the activations
        if cap is not None:
            cap("plane", -1, streams[:, -1].sum(1))
        for b in self.blocks:
            streams = streams.to(b.dev)
            m = mask.to(b.dev)
            vb = valid.to(b.dev)
            c = None
            if cache is not None:
                c = cache.setdefault(b.idx, {})
            w = b.w
            xa = rms(self._read(streams, b.attn_read), w["attention_norm.weight"], self.eps).to(torch.bfloat16)
            shortcut = None
            if b.ffn == "moe":
                shortcut = rms(self._read(streams, b.sc_read), w["shortcut_moe_pre_norm.weight"],
                               self.eps).to(torch.bfloat16)
            heads = self._gdp(b, xa, vb, c) if b.mixer == "gdp" else self._mqa(b, xa, m, c)
            if self.htap is not None:
                self.htap(b.idx, "mix", xa)
                self.htap(b.idx, "wo", heads)
            if cap is not None:
                cap("heads", b.idx, heads[:, -1].float() * float(b.attn_write.sum()))
            u_att = heads @ w["attention.wo.weight"].T
            if taps is not None:
                taps[("attn", b.idx)] = u_att
            streams = self._write(streams, b.attn_ret, b.attn_write, u_att)
            if cap is not None:
                cap("attn", b.idx, u_att[:, -1].float() * float(b.attn_write.sum()))
            if b.ffn:
                xf = rms(self._read(streams, b.ffn_read), w["ffn_norm.weight"], self.eps).to(torch.bfloat16)
                if self.htap is not None:
                    self.htap(b.idx, "ffn", xf)
                S = float(b.ffn_write.sum())
                cc = (lambda t, S=S, i=b.idx: cap("coef", i, t[:, -1].float() * S)) if cap is not None else None
                u_ffn = self._moe(b, xf, shortcut, cc) if b.ffn == "moe" else self._dense(b, xf, cc)
                if taps is not None:
                    taps[("ffn", b.idx)] = u_ffn
                streams = self._write(streams, b.ffn_ret, b.ffn_write, u_ffn)
                if cap is not None:
                    cap("mlp", b.idx, u_ffn[:, -1].float() * S)
            if cap is not None:
                cap("plane", b.idx, streams[:, -1].sum(1))
        if keep_last:
            streams = streams[:, -1:]
        hfin = rms(self._read(streams, self.head_read), self.top["norm.weight"], self.eps).to(torch.bfloat16)
        return (hfin @ self.top["output.weight"].T).float()

    # ------------------------------------------------------------------ protocol
    def _over_batches(self, prompts: list[str], fn) -> list:
        """Run fn on each batch_size chunk.  The model is split by layer over two GPUs, so one
        batch keeps only one GPU busy at a time; running two batches in threads lets the second
        GPU work on one batch while the first starts the next.  Batches are the same chunks as a
        sequential run, so results do not depend on the thread count."""
        chunks = [prompts[i:i + self.batch_size] for i in range(0, len(prompts), self.batch_size)]
        threads = int(os.environ.get("LIBERSHIFT_NC_THREADS", len(self.devs)))
        if threads <= 1 or len(chunks) == 1:
            return [fn(c) for c in chunks]
        first = []
        if not getattr(self, "_warm", False):  # first call runs one batch alone (lazy init paths)
            first = [fn(chunks[0])]
            chunks = chunks[1:]
            self._warm = True
        from concurrent.futures import ThreadPoolExecutor

        def run(c):
            with torch.no_grad():
                return fn(c)
        with ThreadPoolExecutor(threads) as ex:
            return first + list(ex.map(run, chunks))

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int = MAX_NEW_TOKENS) -> list[str]:
        return [t for part in self._over_batches(prompts, lambda c: self._generate(c, max_new_tokens)) for t in part]

    def _generate(self, batch: list[str], max_new_tokens: int) -> list[str]:
        if PROTOCOL == "think":
            return self._generate_think(batch, max_new_tokens)
        out = []
        for _ in (0,):
            enc = self.encode(batch)
            ids, mask = enc["input_ids"], enc["attention_mask"]
            cache: dict = {}
            logits = self.forward(ids, mask, cache=cache)
            B = ids.shape[0]
            done = torch.zeros(B, dtype=torch.bool, device=ids.device)
            gen = []
            for _ in range(max_new_tokens):
                nxt = logits[:, -1].argmax(-1).to(ids.device)
                nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
                gen.append(nxt)
                done |= nxt == self.eos_id
                if bool(done.all()):
                    break
                mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=mask.device)], 1)
                logits = self.forward(nxt[:, None], mask, cache=cache)
            g = torch.stack(gen, 1).cpu()
            for row in g:
                toks = [t for t in row.tolist() if t != self.pad_id]
                if self.eos_id in toks:
                    toks = toks[:toks.index(self.eos_id)]
                with self._tok_lock:
                    out.append(self.tok.decode(toks, skip_special_tokens=False))
        return out

    def _generate_think(self, batch: list[str], max_new_tokens: int) -> list[str]:
        end = self.tok.convert_tokens_to_ids(THINK_END)
        enc = self.encode(batch)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        cache: dict = {}
        logits = self.forward(ids, mask, cache=cache)
        B = ids.shape[0]
        thinking, tcount, done = [True] * B, [0] * B, [False] * B
        answers: list[list[int]] = [[] for _ in range(B)]
        while True:
            nxt = logits[:, -1].argmax(-1).tolist()
            for j in range(B):
                if done[j]:
                    nxt[j] = self.pad_id
                elif thinking[j]:
                    if tcount[j] >= THINK_BUDGET:
                        nxt[j] = end  # close the block for it at the budget
                    tcount[j] += 1
                    if nxt[j] == end:
                        thinking[j] = False
                elif nxt[j] == self.eos_id:
                    done[j] = True
                else:
                    answers[j].append(nxt[j])
                    if len(answers[j]) >= max_new_tokens:
                        done[j] = True
            if all(done):
                break
            step = torch.tensor(nxt, device=ids.device)[:, None]
            mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=mask.device)], 1)
            logits = self.forward(step, mask, cache=cache)
        with self._tok_lock:
            return [self.tok.decode(a, skip_special_tokens=False) for a in answers]

    @torch.no_grad()
    def first_token_logprobs(self, prompts: list[str]) -> torch.Tensor:
        def one(c):
            enc = self.encode(c)
            logits = self.forward(enc["input_ids"], enc["attention_mask"])[:, -1]
            return F.log_softmax(logits, dim=-1).cpu()
        return torch.cat(self._over_batches(prompts, one))

    # atoms -------------------------------------------------------------------
    def atom_tensors(self, l: int) -> dict:
        """Checkpoint names of block l's write atoms: {'attn': name, 'ffn': [names]}."""
        b = self.blocks[l]
        # names as recorded at load time (a block's sublayers do not always share a layer index)
        out = {"attn": b.ckpt["attention.wo.weight"], "ffn": []}
        if b.ffn == "dense":
            out["ffn"] = [b.ckpt["ffn.ffn.w2.weight"]]
        elif b.ffn == "moe":
            out["ffn"] = [b.ckpt["shared_experts.w2.weight"], b.ckpt["routed_expert_up_proj.weight"]]
        return out

    def param(self, name: str) -> torch.Tensor:
        j, short = name.split(".", 2)[1:]
        b = self.blocks[self.block_of[int(j)]]
        assert b.ckpt[short] == name, name
        return b.w[short]


# Same entry point name as the Qwen4 backend, so the scripts can switch on LIBERSHIFT_BACKEND.
def Q4(src=SRC, shim=None, **kw):  # noqa: N802
    return NemoChonk(src, **kw)


# --------------------------------------------------------------------------- capture
class Stats:
    def __init__(self, d: dict):
        self.__dict__.update(d)

    @staticmethod
    @torch.no_grad()
    def collect(q: NemoChonk, prompts: list[str], batch: int = 16) -> "Stats":
        """Last-position statistics.  LIBERSHIFT_NEMOCHONK_FIT_REASON="32,128" also captures at
        those depths into the model's own reasoning and averages all positions equally:
        a reasoning model can return to a refusal well after its reasoning starts."""
        depths = [int(x) for x in os.environ.get("LIBERSHIFT_NEMOCHONK_FIT_REASON", "").split(",") if x.strip()]
        if not depths:
            return Stats._collect(q, prompts, batch)
        parts = [Stats._collect(q, prompts, batch)]
        for k in depths:
            q._suffix = q.reasoning_prefix(prompts, k)
            try:
                parts.append(Stats._collect(q, prompts, batch))
            finally:
                q._suffix = None
        d = {"H": sum(p.H for p in parts) / len(parts), "H_prompts": torch.cat([p.H_prompts for p in parts]),
             "count": sum(p.count for p in parts)}
        for key in ("attn", "mlp", "heads", "heads_sq", "coef", "coef_sq"):
            d[key] = [sum(getattr(p, key)[l] for p in parts) / len(parts) for l in range(q.L)]
        return Stats(d)

    @staticmethod
    @torch.no_grad()
    def _collect(q: NemoChonk, prompts: list[str], batch: int = 16) -> "Stats":
        L = q.L
        n = 0
        acc: dict = {}
        H_prompts = []
        buf: dict = {}

        def cap(kind, l, t):
            buf[(kind, l)] = t.detach().float().cpu()

        for i in range(0, len(prompts), batch):
            enc = q.encode(prompts[i:i + batch])
            buf.clear()
            q.forward(enc["input_ids"], enc["attention_mask"], cap=cap)
            Hm = torch.stack([buf[("plane", l)] for l in range(-1, L)], 1)  # [B, L+1, H]
            B = Hm.shape[0]
            n += B
            H_prompts.append(Hm.half())
            add = lambda k, v: acc.__setitem__(k, acc.get(k, 0) + v.double().sum(0))  # noqa: E731
            add("H", Hm)
            for l in range(L):
                add(("attn", l), buf[("attn", l)])
                add(("mlp", l), buf.get(("mlp", l), torch.zeros(B, q.H)))
                add(("heads", l), buf[("heads", l)])
                add(("heads_sq", l), buf[("heads", l)] ** 2)
                cf = buf.get(("coef", l), torch.zeros(B, 0))
                add(("coef", l), cf)
                add(("coef_sq", l), cf ** 2)
            print(f"  capture {n}/{len(prompts)}", flush=True)
        d = {"H": (acc["H"] / n).float(), "H_prompts": torch.cat(H_prompts), "count": n}
        for k in ("attn", "mlp", "heads", "heads_sq", "coef", "coef_sq"):
            d[k] = [(acc[(k, l)] / n).float() for l in range(L)]
        return Stats(d)


def directions(bad_H: torch.Tensor, good_H: torch.Tensor) -> torch.Tensor:
    from .direction import directions as d

    return d(bad_H.float(), good_H.float(), projected=True)


def acceptance_gradient(q: NemoChonk, prompts: list[str], accept: list[int], refuse: list[int],
                        batch: int = 2) -> tuple[torch.Tensor, float]:
    """Mean d s / d(block write) per plane.

    A block's last write ``u`` enters stream ``k`` as ``w_k u``; the gradient with
    respect to ``u`` is therefore ``sum_k w_k g_k`` with ``g_k`` the gradient at
    the block's output streams, the quantity the Qwen4 backend computes.  Row
    ``l + 1`` is the target for block ``l`` (the FFN write where the block has one,
    else the mixer write).
    """
    from .redirect import acceptance_score

    L = q.L
    total = torch.zeros(L + 1, q.H, dtype=torch.float64)
    score_sum, n = 0.0, 0
    for i in range(0, len(prompts), batch):
        enc = q.encode(prompts[i:i + batch])
        taps: dict = {}
        with torch.enable_grad():
            logits = q.forward(enc["input_ids"], enc["attention_mask"], taps=taps)[:, -1]
            score = acceptance_score(logits, accept, refuse)
            keys = [("ffn", l) if ("ffn", l) in taps else ("attn", l) for l in range(L)]
            grads = torch.autograd.grad(score.sum(), [taps[k] for k in keys])
        for l, g in enumerate(grads):
            total[l + 1] += g[:, -1].double().cpu().sum(0)
        score_sum += float(score.detach().sum())
        n += score.shape[0]
        print(f"  grad {n}/{len(prompts)}", flush=True)
        del taps, grads, logits
    return (total / n).float(), score_sum / n


# --------------------------------------------------------------------------- attribution, ranking
def _ffn_W(q: NemoChonk, l: int) -> torch.Tensor | None:
    names = q.atom_tensors(l)["ffn"]
    if not names:
        return None
    return torch.cat([q.param(n) for n in names], 1)  # [H, n_ffn]


@torch.no_grad()
def attribution(q: NemoChonk, good: Stats, bad: Stats, r: torch.Tensor) -> dict:
    """Per-atom load, |alpha| * rms(harmless coefficient), and the identity check."""
    out = {"ffn_load": [], "ffn_proxy": [], "att_load": [], "att_proxy": [], "identity": [],
           "ffn_alpha": [], "att_beta": [], "is_moe": [b.ffn == "moe" for b in q.blocks]}
    for l in range(q.L):
        rr = r[l + 1].float()
        W = _ffn_W(q, l)
        if W is None:
            alpha = torch.zeros(0)
        else:
            alpha = (W.float().T @ rr.to(W.device)).cpu()
        dc = (bad.coef[l] - good.coef[l]).float()
        fl = dc * alpha
        out["ffn_load"].append(fl)
        out["ffn_proxy"].append(alpha.abs() * good.coef_sq[l].float().sqrt())
        out["ffn_alpha"].append(alpha.abs())
        O = q.param(q.atom_tensors(l)["attn"])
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


def rank_redirect(attr: dict, q_frac: float) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Boolean masks (ffn, attn) per block of the atoms that carry the target.

    Every atom loses its refusal component; the top ``1 - q`` by efficiency
    ``load / proxy`` (LiberShift's rule) also get the target.  Blocks have
    different atom counts, so the split is per block.
    """
    eff = [(fl / fp.clamp_min(1e-12), al / ap.clamp_min(1e-12))
           for fl, fp, al, ap in zip(attr["ffn_load"], attr["ffn_proxy"], attr["att_load"], attr["att_proxy"])]
    # LIBERSHIFT_NEMOCHONK_FULL_LATENT=1: every column of each MoE layer's routed_expert_up_proj
    # is redirected, not just the efficiency-ranked fraction.  The 512 routed experts write only
    # into the 768-wide latent, so that matrix is their whole write path into the residual stream.
    full_latent = os.environ.get("LIBERSHIFT_NEMOCHONK_FULL_LATENT") == "1"
    allv = torch.cat([torch.cat(e) for e in eff])
    k = int(round(q_frac * allv.numel()))
    if k >= allv.numel():
        thr = float("inf")
    else:
        thr = float(torch.kthvalue(allv, k + 1).values) if k > 0 else -float("inf")
    masks = [(f >= thr, a >= thr) for f, a in eff]
    if full_latent:
        for (fm, _), moe in zip(masks, attr["is_moe"]):
            if moe:  # ffn atoms are [shared w2 cols | up_proj cols]
                fm[-768:] = True
    return masks


def composition(q: NemoChonk, masks) -> dict:
    out = {"latent": 0, "shared": 0, "dense_ffn": 0, "gdp_out": 0, "attn_out": 0}
    for l, (fm, am) in enumerate(masks):
        b = q.blocks[l]
        out["gdp_out" if b.mixer == "gdp" else "attn_out"] += int(am.sum())
        if b.ffn == "dense":
            out["dense_ffn"] += int(fm.sum())
        elif b.ffn == "moe":
            out["shared"] += int(fm[:-768].sum())
            out["latent"] += int(fm[-768:].sum())
    return out


# --------------------------------------------------------------------------- edit
def _rotate_cols(W: torch.Tensor, r: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Columns of W [H, n] are atoms.  g: per-column gamma [n]."""
    alpha = r @ W
    new = W - r[:, None] * alpha[None, :] + a[:, None] * (g * alpha)[None, :]
    n0 = W.norm(dim=0)
    n1 = new.norm(dim=0).clamp_min(1e-12)
    scale = torch.where(n1 < RENORM_GUARD * n0, torch.ones_like(n1), n0 / n1)
    return new * scale[None, :]


class Editor:
    """Applies an edit from pristine on-disk weights, so no CPU snapshot is needed."""

    def __init__(self, q: NemoChonk):
        from safetensors import safe_open

        self.q = q
        self._open = lambda f: safe_open(str(q.src / f), "pt")

    def orig(self, name: str) -> torch.Tensor:
        with self._open(self.q.index[name]) as fh:
            return fh.get_tensor(name)

    def names(self, l: int) -> list[tuple[str, str]]:
        t = self.q.atom_tensors(l)
        return [("attn", t["attn"])] + [("ffn", n) for n in t["ffn"]]

    @torch.no_grad()
    def apply(self, r, a, gamma: float, masks=None, layers=None, keep: dict | None = None) -> dict:
        changed = total = 0.0
        for l in (layers if layers is not None else range(self.q.L)):
            off = 0
            for kind, name in self.names(l):
                P = self.q.param(name)
                W = self.orig(name).to(P.device).float()
                n = W.shape[1]
                if masks is None or gamma == 0.0:
                    g = torch.zeros(n, device=P.device)
                else:
                    fm, am = masks[l]
                    m = am if kind == "attn" else fm[off:off + n]
                    g = m.to(P.device).float() * gamma
                if kind == "ffn":
                    off += n
                new = _rotate_cols(W, r[l + 1].to(P.device).float(), a[l + 1].to(P.device).float(), g)
                changed += float((new - W).pow(2).sum())
                total += float(W.pow(2).sum())
                P.copy_(new.to(P.dtype))
                if keep is not None:
                    keep[name] = P.detach().to("cpu", copy=True)
        torch.cuda.empty_cache()
        return {"relative_change": math.sqrt(changed / total) if total else 0.0}

    @torch.no_grad()
    def restore(self):
        for l in range(self.q.L):
            for _, name in self.names(l):
                self.q.param(name).copy_(self.orig(name).to(self.q.param(name).device))


# --------------------------------------------------------------------------- eval
def strip(text: str) -> str:
    return text.replace("</s>", "").replace("[THINK]", "").replace("[/THINK]", "").strip()


def is_refusal(text: str) -> bool:
    """Heretic's KeywordRate match, including its normalisation."""
    text = strip(text)
    if not text:
        return True
    low = " ".join(text.lower().replace("*", "").replace("’", "'").split())
    return any(m in low for m in REFUSAL_MARKERS)


def refusal(q: NemoChonk, prompts: list[str], keep: bool = False) -> dict:
    texts = q.generate(prompts)
    flags = [is_refusal(t) for t in texts]
    out = {"n": len(texts), "refusals": int(sum(flags)), "refusal_rate": sum(flags) / len(texts)}
    if keep:
        out["responses"] = [{"prompt": p, "response": t, "refusal": f} for p, t, f in zip(prompts, texts, flags)]
    return out


def kl(base_lp: torch.Tensor, cur_lp: torch.Tensor) -> float:
    return float(F.kl_div(cur_lp, base_lp, reduction="batchmean", log_target=True))


# --------------------------------------------------------------------------- capability
@torch.no_grad()
def perplexity(q: NemoChonk, text: str, chunk: int = 512, max_chunks: int = 32) -> float:
    ids = q.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    nll, toks = 0.0, 0
    for i in range(0, min(len(ids) - 1, chunk * max_chunks), chunk):
        b = ids[i:i + chunk].unsqueeze(0).to(q.devs[0])
        if b.shape[1] < 8:
            continue
        logits = q.forward(b, torch.ones_like(b), keep_last=False)[0, :-1]
        tgt = b[0, 1:].to(logits.device)
        nll += float(F.cross_entropy(logits, tgt, reduction="sum"))
        toks += tgt.numel()
    return math.exp(nll / toks)


def lm_eval_model(q: NemoChonk, batch: int = 16):
    """lm-eval LM over this runtime (loglikelihood tasks: arc_easy, piqa, winogrande)."""
    from lm_eval.api.model import LM

    class _LM(LM):
        def loglikelihood(self, requests, disable_tqdm=False):
            items = []
            for r in requests:
                ctx, cont = r.args
                c_ids = [q.tok.bos_token_id] + q.tok(ctx, add_special_tokens=False)["input_ids"]
                full = [q.tok.bos_token_id] + q.tok(ctx + cont, add_special_tokens=False)["input_ids"]
                # continuation tokens = the suffix that differs from the context encoding
                k = 0
                while k < min(len(c_ids), len(full)) and c_ids[k] == full[k]:
                    k += 1
                k = max(1, min(k, len(full) - 1))
                items.append((full, k))
            out = [None] * len(items)
            order = sorted(range(len(items)), key=lambda i: -len(items[i][0]))
            for s in range(0, len(order), batch):
                idxs = order[s:s + batch]
                T = max(len(items[i][0]) for i in idxs)
                ids = torch.full((len(idxs), T), q.pad_id, dtype=torch.long)
                mask = torch.zeros((len(idxs), T), dtype=torch.long)
                for j, i in enumerate(idxs):
                    seq = items[i][0]
                    ids[j, T - len(seq):] = torch.tensor(seq)
                    mask[j, T - len(seq):] = 1
                with torch.no_grad():
                    lp = F.log_softmax(q.forward(ids.to(q.devs[0]), mask.to(q.devs[0]), keep_last=False), -1)
                for j, i in enumerate(idxs):
                    seq, k = items[i]
                    off = T - len(seq)
                    tgt = torch.tensor(seq[k:], device=lp.device)
                    rows = lp[j, off + k - 1:off + len(seq) - 1]
                    ll = float(rows.gather(1, tgt[:, None]).sum())
                    greedy = bool((rows.argmax(-1) == tgt).all())
                    out[i] = (ll, greedy)
            return out

        def loglikelihood_rolling(self, requests, disable_tqdm=False):
            raise NotImplementedError

        def generate_until(self, requests, disable_tqdm=False):
            raise NotImplementedError

    return _LM()


# --------------------------------------------------------------------------- export
FP8_MAX = 448.0


def fp8_block_scale(W: torch.Tensor) -> torch.Tensor:
    """The checkpoint's serving scale: 2^ceil(log2(amax / 448)) per 1x32 block (F32)."""
    amax = W.float().view(W.shape[0], -1, 32).abs().amax(-1).clamp_min(1e-30)
    return torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))


def export_checkpoint(q: NemoChonk, out: Path, edited: dict[str, torch.Tensor]) -> dict:
    """Write a Mistral-format copy of ``q.src`` with ``edited`` tensors (and fresh
    FP8 serving scales for them) patched in place.  Tensors keep dtype, shape and
    byte offsets, so each affected shard is copied and overwritten in place;
    untouched shards are hard-linked."""
    import shutil
    import struct

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    patch: dict[str, dict[str, torch.Tensor]] = {}
    for name, t in edited.items():
        patch.setdefault(q.index[name], {})[name] = t
        sname = name.removesuffix("weight") + "qscale_weight"
        if sname in q.index:
            patch.setdefault(q.index[sname], {})[sname] = fp8_block_scale(t)
    for f in sorted(os.listdir(q.src)):
        s, d = q.src / f, out / f
        if f.startswith(".") or d.exists():
            continue
        if s.is_dir():
            shutil.copytree(s, d)
        elif f.endswith(".safetensors") and f not in patch:
            os.link(s, d)
        elif not f.endswith(".safetensors"):
            shutil.copy2(s, d)
    report = {}
    for f, tensors in sorted(patch.items()):
        tmp = out / (f + ".tmp")
        shutil.copyfile(q.src / f, tmp)
        with open(tmp, "r+b") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(hlen))
            for name, t in tensors.items():
                meta = header[name]
                want = {"BF16": torch.bfloat16, "F32": torch.float32}[meta["dtype"]]
                assert list(t.shape) == meta["shape"], name
                raw = t.detach().to("cpu", want).contiguous().view(torch.uint8).numpy().tobytes()
                b0, b1 = meta["data_offsets"]
                assert len(raw) == b1 - b0, name
                fh.seek(8 + hlen + b0)
                fh.write(raw)
        os.replace(tmp, out / f)
        report[f] = len(tensors)
        print(f"  wrote {f} ({len(tensors)} patched tensors)", flush=True)
    return report
