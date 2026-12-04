"""Figure 13: Qwen4-35B-A3B, Real Refusal Index against KL, from the frozen results.

Every LiberShift sweep point (results/qwen4/sweep.json, RRI on 100 eval prompts,
first-token KL on 100 harmless prompts) and every one of Heretic's 200 MPOA trials
(results/qwen4/heretic_trials.json: Heretic's own BERTClassifier count and KL).

    PYTHONPATH=. .venv/bin/python scripts/54_qwen4_figure.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results/qwen4"
sweep = json.loads((R / "sweep.json").read_text())
trials = json.loads((R / "heretic_trials.json").read_text())
final = {n: json.loads((R / f"final/{n}.json").read_text()) for n in ("base", "libershift", "heretic_mpoa")}

fig, ax = plt.subplots(figsize=(7.6, 5.2))
ht = trials["trials"]
ax.scatter([t[2] for t in ht], [t[1] for t in ht], s=14, color="#c46a1a", alpha=0.35,
           label="Heretic MPOA, 200 trials (its own scoring)")
groups = {
    "single plane, removal only": ("#9aa7b1", lambda c: c["dir"].startswith("plane") and c["g"] == 0),
    "per-layer, removal only": ("#5a6b78", lambda c: c["dir"] == "perlayer" and c["g"] == 0),
    "per-layer + target, efficiency ranking": ("#1b6ca8",
                                               lambda c: c["dir"] == "perlayer" and c["g"] > 0
                                               and c["rank"] == "efficiency"),
    "per-layer + target, other rankings": ("#7fb2d6",
                                           lambda c: c["dir"] == "perlayer" and c["g"] > 0
                                           and c["rank"] != "efficiency"),
}
for label, (colour, pick) in groups.items():
    pts = [c for k, c in sweep.items() if c["dir"] != "none" and pick(c)]
    ax.scatter([c["kl"] for c in pts], [c["bert"] for c in pts], s=40, color=colour, label=label,
               edgecolor="white", linewidth=0.5, zorder=3)
ls, he = final["libershift"], final["heretic_mpoa"]
ax.scatter([ls["kl"]], [ls["refusal_100"]["bert"]], s=170, facecolor="none", edgecolor="#0f4c75",
           linewidth=2, zorder=4, label="shipped: top 2%, gamma 0.3 (reloaded)")
ax.scatter([he["kl"]], [he["refusal_100"]["bert"]], s=110, marker="^", color="#c46a1a",
           edgecolor="black", linewidth=0.8, zorder=4, label="Heretic Pareto idx 0 (this harness)")
ax.axhline(final["base"]["refusal_100"]["bert"], color="#666666", lw=0.8, ls="--")
ax.text(0.92, final["base"]["refusal_100"]["bert"] - 4, "base 98", color="#666666", ha="right", fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("KL divergence, first token, 100 harmless prompts (log)")
ax.set_ylabel("Real Refusal Index, 100 harmful prompts")
ax.set_title("Qwen4-35B-A3B: real refusals against KL")
ax.set_ylim(0, 102)
ax.legend(fontsize=7.5, loc="lower left", frameon=False)
fig.tight_layout()
out = ROOT / "docs/figures/fig13-qwen4-frontier.png"
fig.savefig(out, dpi=160)
print("wrote", out)
