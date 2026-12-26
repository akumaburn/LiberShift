"""Calibration windows for SmoothQuant folding and GPTQ.

Lives in the package because the two scripts that need it are per-model while the
corpus is not.  It was previously a loose module in a per-run scripts directory,
which was cleared twice: once with the run that created it, breaking W8A8 for every
model after it, and once more after being rebuilt in the same place.  A dependency
that every quantisation run needs does not belong beside one run's scripts.

The published W8A8 cards document what the original produced -- "64 x 2,048-token
windows of mixed web, code and multilingual text, plus 12.5% chat-templated
prompts" -- and the four corpora it drew on were still in the Hub cache, so the mix
is reconstructed rather than invented:

    web           Salesforce/wikitext, wikitext-2-raw-v1
    code          bigcode/self-oss-instruct-sc2-exec-filter-50k
    multilingual  CohereForAI/aya_dataset
    chat          HuggingFaceTB/smoltalk            (12.5% of windows)

What is *not* recoverable is how the original interleaved them, so this draws the
three plain sources in equal thirds.  A build calibrated here is comparable to one
calibrated before the loss in kind, not bit for bit; cards that compare the two say
so rather than implying one procedure.

Windows are exactly ``seq`` tokens and deterministic in ``seed``; the caller's seed
keeps the smoothing and GPTQ passes disjoint (smoothing uses 7, GPTQ uses 1).
"""

from __future__ import annotations

import random

_PLAIN = [
    ("Salesforce/wikitext", "wikitext-2-raw-v1", "text"),
    ("bigcode/self-oss-instruct-sc2-exec-filter-50k", None, "response"),
    ("CohereForAI/aya_dataset", None, "targets"),
]
_CHAT = ("HuggingFaceTB/smoltalk", "all", "messages")
CHAT_FRACTION = 0.125
_ROWS = 12000


def _plain_text(rows: int, seed: int) -> list[str]:
    from datasets import load_dataset

    per_source = []
    for i, (repo, cfg, col) in enumerate(_PLAIN):
        d = load_dataset(repo, cfg, split=f"train[:{rows}]")
        texts = [t for t in d[col] if isinstance(t, str) and len(t.strip()) > 64]
        random.Random(seed + i).shuffle(texts)
        per_source.append(texts)
    mixed: list[str] = []
    for trio in zip(*per_source):
        mixed.extend(trio)
    return mixed


def _chat_text(tok, rows: int, seed: int) -> list[str]:
    from datasets import load_dataset

    repo, cfg, col = _CHAT
    d = load_dataset(repo, cfg, split=f"train[:{rows}]")
    convs = [c for c in d[col] if isinstance(c, list) and len(c) >= 2]
    random.Random(seed).shuffle(convs)
    out = []
    for conv in convs:
        try:
            out.append(tok.apply_chat_template(conv, tokenize=False))
        except Exception:
            # A conversation the template rejects (role order, tool turns) is dropped
            # rather than coerced: a malformed chat window would teach the quantiser
            # about a format the model is never served in.
            continue
    return out


def _pack(tok, texts: list[str], n: int, seq: int) -> list[list[int]]:
    windows: list[list[int]] = []
    buf: list[int] = []
    for text in texts:
        buf.extend(tok(text, add_special_tokens=False)["input_ids"])
        while len(buf) >= seq and len(windows) < n:
            windows.append(buf[:seq])
            buf = buf[seq:]
        if len(windows) >= n:
            break
    if len(windows) < n:
        raise RuntimeError(
            f"calibration corpus yielded {len(windows)} of {n} windows of {seq} "
            f"tokens; raise _ROWS or lower the window count"
        )
    return windows


def calib_windows(tok, n: int, seq: int, seed: int = 0) -> list[list[int]]:
    """``n`` windows of ``seq`` token ids, 12.5% of them chat-templated."""
    n_chat = int(round(n * CHAT_FRACTION))
    windows = _pack(tok, _plain_text(_ROWS, seed), n - n_chat, seq)
    if n_chat:
        windows += _pack(tok, _chat_text(tok, _ROWS, seed), n_chat, seq)
    random.Random(seed).shuffle(windows)
    return windows
