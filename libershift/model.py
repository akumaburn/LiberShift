"""Model loading and the exact prompt/generation protocol Heretic uses."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .constants import BATCH_SIZE, MAX_NEW_TOKENS, SYSTEM_PROMPT


# Template arguments for the served mode, as JSON: LIBERSHIFT_TEMPLATE_KWARGS.
# A model is edited and judged in the mode it is served in -- the Swift build was fit
# and scored with thinking off and its refusals came back once it reasoned (0/100
# direct, 25/100 reasoning).  Reasoning models take their own switch here, e.g.
# {"reasoning_effort": "xhigh"} or {"enable_thinking": true}.
TEMPLATE_KWARGS: dict[str, Any] = json.loads(os.environ.get("LIBERSHIFT_TEMPLATE_KWARGS", "{}"))


# Smallest sandwich-norm output gain a write direction is divided by.  Below
# this the division would amplify one channel enough to dominate the column, so
# the magnitude is clamped (the sign is kept).
GAIN_FLOOR = 0.02


@dataclass
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    layers: torch.nn.ModuleList
    device: torch.device
    # The decoder's own config; differs from model.config for multimodal
    # wrappers, whose top-level config also carries the vision tower.
    text_config: Any
    # "heads" when every layer shares one head layout, so one query head is one
    # write atom; "columns" when layers mix attention families (hybrid models),
    # so one o_proj/out_proj input channel is one atom.
    attention_atoms: str = "heads"
    # Prompts per forward pass that carries output_hidden_states.  Hybrid
    # layers need 12: the chunked gated-delta-rule transients OOM a 16 GB GPU
    # at the 32-prompt protocol batch (measured on Qwen3.5-4B, 3.5 GB already
    # reserved by another process).  Generation and KL keep the protocol batch.
    capture_batch_size: int = BATCH_SIZE
    # Prompts per backward pass.  The chunked delta rule's autograd graph is
    # heavier than its forward, so a hybrid model needs 4 where a dense model
    # takes 8.  The result is a mean over prompts, so the batch changes cost,
    # not the value.
    grad_batch_size: int = 8
    # Set to False the first time the decoder rejects ``logits_to_keep``, so the
    # fallback in first_token_logits is paid once rather than per batch.
    _logits_to_keep: bool = True
    # Prompts per forward pass for generation and scoring.  Held on the model so
    # one setting covers the whole harness; results must not depend on it.
    batch_size: int = BATCH_SIZE

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def hidden_size(self) -> int:
        return int(self.text_config.hidden_size)

    @property
    def n_heads(self) -> int:
        """Attention atoms per layer.

        A plain decoder has one atom per query head.  A hybrid decoder whose
        layers do not share a head layout has one atom per attention-output
        input channel, because one head decomposition no longer covers every
        layer.
        """
        if self.attention_atoms == "columns":
            return int(self.attn_out(0).weight.shape[1])
        return int(self.text_config.num_attention_heads)

    @property
    def head_dim(self) -> int:
        if self.attention_atoms == "columns":
            return 1
        configured = getattr(self.text_config, "head_dim", None)
        if configured is not None:
            return int(configured)
        return self.hidden_size // self.n_heads

    def attn_out(self, layer: int) -> torch.nn.Linear:
        block = self.layers[layer]
        attn = getattr(block, "self_attn", None)
        if attn is None:
            attn = block.linear_attn
        out = getattr(attn, "o_proj", None)
        return attn.out_proj if out is None else out

    def ffn_down(self, layer: int) -> torch.nn.Linear:
        return getattr(self.layers[layer].mlp, "down_proj")

    def planes(self, kind: str, layer: int, r: torch.Tensor,
               a: torch.Tensor | None = None):
        """``(measure, write_r, write_a)`` for one sublayer's write matrix.

        ``(r, r, a)`` unless ``out_gain`` reports a gain, in which case the
        component is measured along ``g * r`` and written along ``r / g``.  Both
        the selection side (``attribute``) and the edit side (``redirect``) go
        through here, so they cannot disagree about the basis.
        """
        gain = self.out_gain(kind, layer)
        if gain is None:
            return r, r, a
        g = gain.float().to(r.device)
        # Clamp the magnitude, keep the sign: a channel whose gain is tiny would
        # otherwise be amplified enough to dominate the column it is written to.
        safe = torch.where(g < 0, -1.0, 1.0) * g.abs().clamp_min(GAIN_FLOOR)
        return r * g, r / safe, (None if a is None else a / safe)

    def out_gain(self, kind: str, layer: int) -> torch.Tensor | None:
        """Per-channel gain between a sublayer's output and the residual stream.

        ``None`` for an ordinary pre-norm decoder, where a sublayer writes
        straight into the residual and write space and residual space are the
        same basis.

        A sandwich-norm decoder normalizes each sublayer's output *before* the
        residual add, so a write matrix's column ``c`` contributes ``g * c`` to
        the residual (up to the positive RMS scalar, which does not turn the
        vector).  Selection therefore measures the refusal component as
        ``c . (g * r)``, and the weight update writes along ``r / g``, so the
        change lands on ``r`` once the gain is applied.  Returning the gain here
        is all a backend has to do to be edited correctly; see
        ``libershift.muse``.
        """
        return None

    def chat(self, prompts: list[str]) -> list[str]:
        chats = [
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}]
            for p in prompts
        ]
        return self.tokenizer.apply_chat_template(
            chats, add_generation_prompt=True, tokenize=False, **TEMPLATE_KWARGS
        )

    def encode(self, prompts: list[str]) -> dict[str, torch.Tensor]:
        text = self.chat(prompts)
        return self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.device)

    def encode_text(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Tokenize already-templated text -- a chat prompt plus a reasoning prefix.

        Same tokenizer flags as ``encode``: the pooled fit averages captures from
        both, so they have to agree on special tokens or the parts would not be
        the same representation.
        """
        return self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.device)

    @torch.no_grad()
    def reasoning_prefixes(self, prompts: list[str], tokens: int) -> list[str]:
        """Each prompt plus the model's own first ``tokens`` tokens of reasoning.

        Greedy, so the prefix is the one the model would actually have written.
        Feeds ``capture.pooled``, which explains why the fit needs these.
        """
        out: list[str] = []
        chats = self.chat(prompts)
        for i in range(0, len(chats), self.batch_size):
            enc = self.encode_text(chats[i : i + self.batch_size])
            ids = self.model.generate(
                **enc,
                max_new_tokens=tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            out.extend(
                self.tokenizer.batch_decode(
                    ids[:, enc["input_ids"].shape[1] :], skip_special_tokens=False
                )
            )
        return [c + t for c, t in zip(chats, out)]

    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> list[str]:
        """Greedy decoding, batched, mirroring Heretic's ``get_responses``."""
        out: list[str] = []
        for i in range(0, len(prompts), self.batch_size):
            batch = prompts[i : i + self.batch_size]
            enc = self.encode(batch)
            with torch.no_grad():
                ids = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            new = ids[:, enc["input_ids"].shape[1] :]
            out.extend(self.tokenizer.batch_decode(new, skip_special_tokens=False))
        return out

    def first_token_logits(self, prompts: list[str],
                           texts: list[str] | None = None) -> torch.Tensor:
        """Logits at the last prompt position, mirroring ``get_logits``.

        ``logits_to_keep=1`` runs the head on that one position instead of every
        position in the batch.  The result is identical and the allocation is not:
        on a 202k-token vocabulary a batch of 12 x ~470 tokens asks for 2.2 GiB of
        logits to use one row of them.  Not every decoder accepts the argument, so
        the first call falls back once and remembers.
        """
        chunks = []
        # ``texts``: already-templated strings to score at the end of, in place of the
        # prompts.  A channel-format reasoning model's first generated token routes
        # the turn ("to=self") and says nothing about the answer; pass each prompt
        # plus the model's own reasoning up to the answer opener to score the first
        # *answer* token instead (libershift.muse.answer_prefixes).
        n_items = len(prompts) if texts is None else len(texts)
        step = self.batch_size if texts is None else max(1, self.batch_size // 4)
        for i in range(0, n_items, step):
            enc = (self.encode(prompts[i : i + step]) if texts is None
                   else self.encode_text(texts[i : i + step]))
            with torch.no_grad():
                if self._logits_to_keep is False:
                    out = self.model(**enc, use_cache=False)
                else:
                    try:
                        out = self.model(**enc, use_cache=False, logits_to_keep=1)
                    except TypeError:
                        self._logits_to_keep = False
                        out = self.model(**enc, use_cache=False)
            chunks.append(out.logits[:, -1, :].float().cpu())
        return torch.cat(chunks, dim=0)


def load_model(spec_path: Path | str, check_gain: bool = True) -> LoadedModel:
    path = str(spec_path)
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(path)
    architectures = " ".join(getattr(config, "architectures", None) or [])
    conditional = "ConditionalGeneration" in architectures
    loader = AutoModelForImageTextToText if conditional else AutoModelForCausalLM
    # A model that does not leave room for its own KV cache on one card needs the
    # layers spread: LIBERSHIFT_MAX_MEMORY="0:54GiB,1:60GiB" switches to device_map
    # "auto" with that budget.  Throughput then has a pipeline ceiling (one stage
    # idles while the other runs), which is the cost of fitting at all.
    budget = os.environ.get("LIBERSHIFT_MAX_MEMORY", "")
    max_memory = ({int(k): v for k, v in (kv.split(":") for kv in budget.split(","))}
                  if budget else None)
    model = loader.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="auto" if max_memory else "cuda", max_memory=max_memory,
    )
    model.eval()
    layers = _decoder_layers(model)
    text_config = model.config.text_config if conditional else model.config
    attention_atoms = (
        "columns" if any(hasattr(layer, "linear_attn") for layer in layers) else "heads"
    )
    lm = LoadedModel(
        model=model,
        tokenizer=tokenizer,
        layers=layers,
        device=torch.device("cuda"),
        text_config=text_config,
        attention_atoms=attention_atoms,
        capture_batch_size=12 if attention_atoms == "columns" else BATCH_SIZE,
        grad_batch_size=4 if attention_atoms == "columns" else 8,
    )
    if check_gain:
        require_gain_backend(lm)
    return lm


# A sublayer whose output is normed before the residual add writes in a basis of
# its own; see LoadedModel.planes.  Spotting the structure is reliable, but the
# convention is not: one family stores the gain and another stores the offset of
# a zero-initialised norm, so the applied gain is 1 + weight.  Guessing wrong
# flips the sign of part of the edit, which is worse than not running, so the
# loader refuses rather than assumes.
SANDWICH_NORMS = ("post_feedforward_layernorm", "post_attention_layernorm")


def require_gain_backend(lm: LoadedModel) -> None:
    """Refuse to edit a sandwich-norm decoder through a backend that ignores it."""
    if not lm.layers:
        return
    found = [n for n in SANDWICH_NORMS if getattr(lm.layers[0], n, None) is not None]
    if not found:
        return
    if any(lm.out_gain(k, 0) is not None for k in ("feature", "head")):
        return
    raise RuntimeError(
        f"{type(lm.model).__name__} norms each sublayer's output before the "
        f"residual add ({', '.join(found)}), so its write matrices are not in "
        "the residual basis and an edit fitted as if they were would push part "
        "of the model the wrong way. Load it through a backend that reports "
        "out_gain (see libershift.muse), after checking whether the stored "
        "tensor is the gain or the offset of a zero-initialised norm."
    )


def _decoder_layers(model: PreTrainedModel) -> torch.nn.ModuleList:
    for path in (
        "model.layers",
        "model.language_model.layers",
        "model.decoder.layers",
        "transformer.h",
    ):
        node: Any = model
        for part in path.split("."):
            node = getattr(node, part, None)
        if isinstance(node, torch.nn.ModuleList):
            return node
    raise RuntimeError("cannot locate decoder layers in this model")
