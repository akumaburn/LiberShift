"""Low-memory torch runtime for Hy4.1-flash (220B) on two 64 GB cards.

The reference text model is built on meta tensors and filled from the official
INT4 checkpoint with three substitutions, none of which changes the math:

1. **Routed experts stay packed.**  512 experts x 41 layers are INT4
   (compressed-tensors pack-quantized, group 128, symmetric).  They are kept on
   the card as packed int32 + per-group scales (76.6 GB in all) and an expert is
   unpacked only when a token routes to it.
2. **N-gram tables stay on disk.**  Four BF16 tables (126.7 GB) are read through
   a memory map; only looked-up rows are copied to the card.
3. **FP8 linears are dequantized at load** (block 128x128 scales) to BF16.

Everything that writes into the residual stream -- ``mlp.post_expert_proj``
(``routed_expert_up_proj`` in the checkpoint), ``mlp.shared_experts.down_proj``,
``self_attn.o_proj`` and layer 0's dense ``mlp.down_proj`` -- is an ordinary
BF16 ``nn.Linear`` here, so an edit can be applied in memory.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open

RENAMES = [
    (r"\.self_attn\.learnable_sink_param", ".self_attn.sinks"),
    (r"\.self_attn\.linear_gate\.weight", ".self_attn.gate_proj.weight"),
    (r"\.self_attn\.post_proj_norm\.weight", ".post_self_attn_layernorm.weight"),
    (r"\.mlp\.post_fc2_norm\.weight", ".post_mlp_layernorm.weight"),
    (r"\.mlp\.routed_expert_down_proj\.weight", ".mlp.pre_expert_proj.weight"),
    (r"\.mlp\.routed_expert_up_proj\.weight", ".mlp.post_expert_proj.weight"),
    (r"\.mlp\.combine_output_norm\.weight", ".mlp.post_experts_norm.weight"),
    (r"\.self_attn\.compressed_indexer\.query_projection\.weight", ".self_attn.indexer.wq_b.weight"),
    (r"\.self_attn\.compressed_indexer\.head_weight_projection\.weight", ".self_attn.indexer.selector.weights_proj.weight"),
    (r"\.self_attn\.compressed_indexer\.token_key_projection\.weight", ".self_attn.indexer.wk.weight"),
    (r"\.self_attn\.compressed_indexer\.token_key_norm\.weight", ".self_attn.indexer.k_norm.weight"),
    (r"\.self_attn\.compressed_indexer\.intra_group_ape", ".self_attn.indexer.key_compressor.position_bias"),
    (r"\.self_attn\.compressed_indexer\.key_gate_projection\.weight", ".self_attn.indexer.key_compressor.gate_proj.weight"),
    (r"\.self_attn\.compressed_indexer\.key_value_projection\.weight", ".self_attn.indexer.key_compressor.value_proj.weight"),
    (r"\.self_attn\.compressed_indexer\.key_norm\.weight", ".self_attn.indexer.key_compressor.norm.weight"),
    (r"\.hc_attn_layer\.hc_pre\.hc_fn", ".attn_hc.fn"),
    (r"\.hc_attn_layer\.hc_pre\.hc_base", ".attn_hc.base"),
    (r"\.hc_attn_layer\.hc_pre\.hc_scale", ".attn_hc.scale"),
    (r"\.hc_mlp_layer\.hc_pre\.hc_fn", ".ffn_hc.fn"),
    (r"\.hc_mlp_layer\.hc_pre\.hc_base", ".ffn_hc.base"),
    (r"\.hc_mlp_layer\.hc_pre\.hc_scale", ".ffn_hc.scale"),
    (r"hc_head\.hc_head_fn", "hc_head.hc_fn"),
    (r"hc_head\.hc_head_base", "hc_head.hc_base"),
    (r"hc_head\.hc_head_scale", "hc_head.hc_scale"),
]


def rename(key: str) -> str:
    key = key.removeprefix("model.")
    for a, b in RENAMES:
        key = re.sub(a, b, key)
    return key


def st_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), 8 + n


def unpack4(packed: torch.Tensor, cols: int) -> torch.Tensor:
    """int32 [..., cols/8] -> int8 [..., cols]; element i sits at bit 4*i, stored with +8 offset.
    Done on the bytes (little-endian: byte k holds elements 2k and 2k+1), a quarter of the memory
    traffic of shifting int32 words."""
    b = packed.contiguous().view(torch.uint8)
    q = torch.stack((b & 0xF, b >> 4), dim=-1).reshape(*packed.shape[:-1], -1)[..., :cols]
    return q.to(torch.int8) - 8


class PackedExperts(nn.Module):
    """Drop-in for the reference routed experts, weights kept as packed INT4."""

    GROUP = 128
    CHUNK = 32

    def __init__(self, num_experts, hidden_dim, intermediate_dim, swiglu_limit):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = num_experts, hidden_dim, intermediate_dim
        self.swiglu_limit = swiglu_limit
        self.gu_p = self.gu_s = self.dn_p = self.dn_s = None

    def weight(self, which: str, e: int) -> torch.Tensor:
        p, s, cols = (self.gu_p, self.gu_s, self.hidden_dim) if which == "gu" else (self.dn_p, self.dn_s, self.intermediate_dim)
        q = unpack4(p[e], cols).to(torch.bfloat16)
        return q * s[e].repeat_interleave(self.GROUP, dim=1)[:, :cols]

    def weights(self, which: str, ids: torch.Tensor) -> torch.Tensor:
        """Unpacked weights of several experts at once: [n, out, in]."""
        p, s, cols = (self.gu_p, self.gu_s, self.hidden_dim) if which == "gu" else (self.dn_p, self.dn_s, self.intermediate_dim)
        q = unpack4(p[ids], cols).to(torch.bfloat16)
        return (q.view(*q.shape[:-1], -1, self.GROUP) * s[ids].unsqueeze(-1)).view(q.shape)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        """Tokens are grouped by expert and padded to the busiest expert of each chunk, so a chunk of
        experts is two batched matmuls instead of a Python loop over experts (512 x 41 per forward)."""
        out = torch.zeros_like(hidden_states)
        dev = hidden_states.device
        flat_e = top_k_index.reshape(-1)
        tok = torch.arange(hidden_states.shape[0], device=dev).repeat_interleave(top_k_index.shape[1])
        w = top_k_weights.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        flat_e, tok, w = flat_e[order], tok[order], w[order]
        ids, counts = torch.unique_consecutive(flat_e, return_counts=True)
        starts = torch.cumsum(counts, 0) - counts
        for c in range(0, ids.numel(), self.CHUNK):
            e, n, st = ids[c:c + self.CHUNK], counts[c:c + self.CHUNK], starts[c:c + self.CHUNK]
            m = int(n.max())
            col = torch.arange(m, device=dev)[None]
            valid = col < n[:, None]
            pos = (st[:, None] + col).clamp_max(flat_e.numel() - 1)
            x = hidden_states[tok[pos]] * valid[..., None]
            gate, up = torch.bmm(x, self.weights("gu", e).transpose(1, 2)).chunk(2, dim=-1)
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            y = torch.bmm(F.silu(gate) * up, self.weights("dn", e).transpose(1, 2)) * w[pos][..., None]
            out.index_add_(0, tok[pos][valid], y[valid].to(out.dtype))
        return out


class MmapEmbedding(nn.Module):
    """BF16 table read through a memory map; only looked-up rows reach the card."""

    def __init__(self, path, offset, rows, dim):
        super().__init__()
        self.table = np.memmap(path, dtype=np.uint16, mode="r", offset=offset, shape=(rows, dim))
        self.dim = dim
        self.anchor = nn.Buffer(torch.zeros(1), persistent=False)
        self._idx = np.zeros(0, dtype=np.int64); self._rows = np.zeros((0, dim), dtype=np.uint16)

    @property
    def weight(self):  # the reference only asks the weight for its device
        return self.anchor

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        flat = indices.reshape(-1).cpu().numpy()
        uniq, inv = np.unique(flat, return_inverse=True)
        # rows already read stay in RAM: generation re-reads the same prefixes every step, and the
        # table sits on a disk that other jobs are using
        miss = uniq[~np.isin(uniq, self._idx, assume_unique=True)]
        if miss.size:
            new = np.ascontiguousarray(self.table[miss])
            idx = np.concatenate([self._idx, miss]); rows = np.concatenate([self._rows, new])
            o = np.argsort(idx, kind="stable"); self._idx, self._rows = idx[o], rows[o]
        rows = torch.from_numpy(self._rows[np.searchsorted(self._idx, uniq)].view(np.int16)).view(torch.bfloat16)
        return rows[torch.from_numpy(inv)].reshape(*indices.shape, self.dim)


def _to(x, dev):
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, tuple):
        return tuple(_to(v, dev) for v in x)
    if isinstance(x, list):
        return [_to(v, dev) for v in x]
    if isinstance(x, dict):
        return {k: _to(v, dev) for k, v in x.items()}
    return x


class Hy41:
    def __init__(self, path, devices=("cuda:0", "cuda:1"), split=None, verbose=True):
        from transformers.models.hy_v4_flash.configuration_hy_v4_flash import HYV4FlashConfig
        from transformers.models.hy_v4_flash.modeling_hy_v4_flash import HYV4FlashTextModel

        self.path = Path(path)
        cfg = HYV4FlashConfig.from_pretrained(path)
        self.cfg = tc = cfg.text_config
        self.devices = devices
        n = tc.num_hidden_layers
        self.split = split if split is not None else n // 2
        with init_empty_weights():
            model = HYV4FlashTextModel(tc)
        self.model = model.eval()
        index = json.load(open(self.path / "model.safetensors.index.json"))["weight_map"]
        self.index = index

        def dev_of(key):
            m = re.match(r"layers\.(\d+)\.", key)
            if m:
                return devices[0] if int(m.group(1)) < self.split else devices[-1]
            return devices[-1] if key.startswith(("norm", "hc_head")) else devices[0]

        for i, layer in enumerate(model.layers):
            if hasattr(layer.mlp, "experts"):
                layer.mlp.experts = PackedExperts(tc.num_local_experts, tc.moe_hidden_size, tc.moe_intermediate_size, tc.swiglu_limit)

        by_file = {}
        for k, f in index.items():
            by_file.setdefault(f, []).append(k)
        want = {k for k, _ in model.named_parameters()} | {k for k, _ in model.named_buffers()}
        loaded, skipped = set(), []
        self.lm_head = None
        for fi, (f, keys) in enumerate(sorted(by_file.items())):
            header, base = st_header(self.path / f)
            with safe_open(self.path / f, "pt") as st:
                for k in keys:
                    if k.startswith(("vit.", "model.dfly", "model.vit", "vision", "model.mm", "mm_")) or ".dfly" in k:
                        skipped.append(k)
                        continue
                    if k.endswith("_scale") and (".experts." in k or k.endswith("weight_scale")):
                        continue  # consumed with its weight
                    if k == "lm_head.weight":
                        self.lm_head = st.get_tensor(k).to(devices[-1])
                        continue
                    r = rename(k)
                    dev = dev_of(r)
                    m = re.match(r"layers\.(\d+)\.mlp\.experts\.(gate_up|down)_proj_packed", r)
                    if m:
                        ex = model.layers[int(m.group(1))].mlp.experts
                        p = st.get_tensor(k).to(dev)
                        s = self._get(k.replace("_packed", "_scale")).to(dev)
                        if m.group(2) == "gate_up":
                            ex.gu_p, ex.gu_s = p, s
                        else:
                            ex.dn_p, ex.dn_s = p, s
                        loaded.add(r)
                        continue
                    if r.endswith("multi_head_embedding.embedding.weight"):
                        info = header[k]
                        rows, dim = info["shape"]
                        li = int(re.match(r"layers\.(\d+)\.", r).group(1))
                        emb = MmapEmbedding(self.path / f, base + info["data_offsets"][0], rows, dim)
                        model.layers[li].engram_layer.multi_head_embedding.embedding = emb.to(dev)
                        loaded.add(r)
                        continue
                    t = st.get_tensor(k)
                    if t.dtype == torch.float8_e4m3fn:
                        sc = self._get(k + "_scale").float()
                        t = (t.float() * sc.repeat_interleave(128, 0).repeat_interleave(128, 1)[: t.shape[0], : t.shape[1]]).to(torch.bfloat16)
                    if r not in want:
                        skipped.append(k)
                        continue
                    set_module_tensor_to_device(model, r, dev, value=t, dtype=t.dtype)
                    loaded.add(r)
            if verbose and fi % 16 == 0:
                print(f"  loaded {fi + 1}/{len(by_file)} shards", flush=True)
        missing = sorted(k for k in want - loaded if "experts" not in k and "rotary" not in k and "inv_freq" not in k
                         and not k.endswith(("offsets", "head_vocab_sizes", "hash_multipliers", "anchor")))
        self.missing, self.skipped = missing, skipped
        # non-persistent buffers built at construction are meta: rebuild on device
        for mname, module in model.named_modules():
            for bname, buf in list(module._buffers.items()):
                if buf is None:
                    continue
                if buf.is_meta:
                    raise RuntimeError(f"meta buffer left: {mname}.{bname}")
                module._buffers[bname] = buf.to(dev_of(f"{mname}.{bname}"))
        for i, layer in enumerate(model.layers):
            eg = layer.engram_layer
            if eg is not None:
                d = dev_of(f"layers.{i}.")
                mult = eg.draw_hash_multipliers(int(eg.lookup_table.max()) + 1)
                eg.hash_multipliers = nn.Buffer(mult.to(d), persistent=False)
            if i >= self.split:
                layer.register_forward_pre_hook(self._mover(devices[-1]), with_kwargs=True)
        model.hc_head.register_forward_pre_hook(self._mover(devices[-1]), with_kwargs=True)

    def _get(self, key):
        with safe_open(self.path / self.index[key], "pt") as st:
            return st.get_tensor(key)

    @staticmethod
    def _mover(dev):
        def hook(module, args, kwargs):
            return _to(args, dev), _to(kwargs, dev)
        return hook

    @torch.no_grad()
    def hidden(self, input_ids, attention_mask=None):
        out = self.model(input_ids=input_ids.to(self.devices[0]), attention_mask=None if attention_mask is None else attention_mask.to(self.devices[0]))
        return out.last_hidden_state

    @torch.no_grad()
    def logits(self, input_ids, attention_mask=None, last_only=True):
        h = self.hidden(input_ids, attention_mask)
        if last_only:
            h = h[:, -1]
        return F.linear(h, self.lm_head)
