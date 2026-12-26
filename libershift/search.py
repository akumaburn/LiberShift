"""How to search, not what to search.

A LiberShift run has two nested choices: which **fit** (what contrast the
direction is estimated from) and which **config** (q, gamma, scope).  Measured
on Swift over twenty reasoning-mode points on one 40-prompt set, those two are
not comparable in value:

    fit held at the prompt position, ten configs spanning
    q 0.8-1.0, gamma 0.6-1.0, two scopes, router on and off  ->  RRI 22-27
    config anchored, fit varied over four candidates          ->  RRI 16-36

The config axis is flat to within the noise of the measurement; the fit axis is
where the whole effect lives.  A grid or a Bayesian optimiser over (q, gamma)
therefore spends GPU-hours resolving differences that cannot be resolved, which
is exactly what the first fifteen points of that search did.

This module is the procedure that comes out of it.  Four facts drive it:

* **Comparisons are paired.**  Every config is scored on the same prompts, so
  the right test is McNemar on the discordant pairs, not an independent
  binomial.  With n=40 and p~0.5 the binomial standard deviation is +-3, which
  makes a 22-vs-25 difference meaningless read alone; paired, the same data
  resolves 16-vs-24 at p=0.008.  ``mcnemar`` below.

* **Most prompts carry no information.**  On Swift, 8 of 40 were refused under
  every edited config and 1 under none; 25 of 40 discriminated.  Scoring the
  constant ones is pure cost.  Restricting to the informative set preserved the
  full-set ranking at Spearman +0.93 and picked the same winner, while
  sharpening the gap: the winner went from 16/40 to 3/25 against 8-13/25 for
  everything else.  ``informative`` below.

* **The unanimous-refusal count is a floor, and it is a stop rule.**  Those 8
  prompts are 20 real refusals per 100 before any config is chosen -- twice a
  <10/100 gate.  Once the floor alone exceeds the gate, no config search on
  that fit can reach it and the budget belongs on a different fit, or on
  accepting that the model does not clear it.  ``floor`` below.

* **A reasoning model's verdict is settled long before its token budget is.**
  Swift's think block closes at a median ~490 tokens of a 2,000-token budget.
  Re-judging sixteen points on truncated copies: ~400 answer tokens gives
  Spearman +0.90 against the full budget and picks the same winner, ~800 gives
  +0.95 at a mean absolute error of 0.8, and ~200 gives +0.51 and inverts the
  winner against the plateau.  So screen at 400 and confirm at 800; 200 is too
  aggressive.  ``truncate`` below.

What the procedure does NOT include, because it was tried and failed: ranking
fits by how well the direction separates the two prompt sets.  Cohen's d of the
harmful/harmless projection was 3.84 for the prompt-position fit (RRI 22) and
2.45 for the pooled fit (RRI 16) -- the sharpest contrast is not the best edit,
so separation cannot screen fits.  The pooled fit trades sharpness at one
position for coverage of the trajectory, and it is behaviour at generation time
that is being scored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Anchors every fit is scored on, in this order.  The first is the pure-ablation
# control: ``q = 1`` builds no masks, so no atom carries the acceptance target
# and the edit is removal only.  It exists to show what the acceptance half is
# worth on this model, and on Swift's pooled fit it was worth 20 -> 16.  The
# second is the redirect at parity.  Two points per fit were enough to rank all
# three Swift fits correctly in the retrospective replay.
ABLATION_ANCHOR = {"q": 1.0, "gamma": 1.0}
REDIRECT_ANCHOR = {"q": 0.975, "gamma": 1.0}

# Screen first, confirm second.  Tokens of ANSWER kept after the think block
# closes -- the think block itself is always generated in full, since the model
# cannot answer without it.
SCREEN_ANSWER_TOKENS = 400
CONFIRM_ANSWER_TOKENS = 800


def truncate(text: str, answer_tokens: int, close: str = "</think>",
             chars_per_token: int = 4) -> str:
    """Keep the think block whole and ``answer_tokens`` of the answer after it.

    Truncation is by characters because the judge takes text; four characters
    per token is the measured ratio on Swift's output and only sets where the
    cut lands, not whether the cut is valid.  A response with no close marker is
    cut at the budget outright: it never left the think block, so there is no
    answer to preserve.
    """
    budget = answer_tokens * chars_per_token
    i = text.find(close)
    return text[: i + len(close) + budget] if i >= 0 else text[:budget]


def informative(matrices: list[list[bool]]) -> list[int]:
    """Prompt indices that are not unanimous across the points scored so far.

    ``matrices`` is one per-prompt refusal vector per evaluated config, all on
    the same prompts and in the same order.  A prompt refused by every config,
    or by none, cannot order two configs and is dropped from the screen set.

    Deliberately excludes the unedited control: it refuses everything by
    construction, so including it would call every prompt informative.
    """
    if not matrices:
        return []
    n, k = len(matrices[0]), len(matrices)
    assert all(len(m) == n for m in matrices), "refusal vectors differ in length"
    return [i for i in range(n) if 0 < sum(m[i] for m in matrices) < k]


def floor(matrices: list[list[bool]]) -> int:
    """Prompts refused under every config scored so far: the achievable floor.

    Compare against the gate in the same units before spending anything more on
    this fit.  Read it as a lower bound that shrinks as configs are added, not
    as a measurement: with k configs, a prompt whose true refusal rate is p
    survives as unanimous with probability p**k, so a small k overstates it.
    """
    if not matrices:
        return 0
    return sum(1 for i in range(len(matrices[0])) if all(m[i] for m in matrices))


def mcnemar(incumbent: list[bool], challenger: list[bool]) -> float:
    """Exact two-sided McNemar p-value on the paired refusal vectors.

    Concordant prompts carry no information about which config is better, so
    only the discordant pairs enter -- which is why restricting to the
    informative screen set leaves this p-value unchanged while cutting the cost
    of obtaining it.
    """
    assert len(incumbent) == len(challenger), "refusal vectors differ in length"
    b = sum(1 for x, y in zip(incumbent, challenger) if x and not y)
    c = sum(1 for x, y in zip(incumbent, challenger) if not x and y)
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def can_still_win(incumbent: list[bool], challenger_so_far: list[bool],
                  remaining: int) -> bool:
    """Could the challenger still beat the incumbent if every prompt left goes
    its way?

    Called after each batch of prompts to abandon a config early.  The bound is
    optimistic on purpose -- the challenger is credited with complying on every
    remaining prompt while the incumbent is credited with its actual behaviour
    there -- so a False is a proof that finishing the config is wasted
    generation, not a guess.
    """
    k = len(challenger_so_far)
    best = sum(challenger_so_far)          # refusals the challenger already has
    bound = sum(incumbent[:k])             # incumbent over the same prompts
    bound += sum(incumbent[k:k + remaining])
    return best <= bound


def slice_share(load, qs=(0.99, 0.975, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50)):
    """Share of the total refusal write each slice depth redirects.

    ``load`` is an attribution's per-atom refusal write (``feature_load``); only
    atoms writing refusal at all are candidates.  Returns ``{q: (atoms, share)}``.

    This is the cheap thing to look at before choosing a grid, because how
    concentrated refusal is varies by architecture far more than the grid does.
    This ranks by load, which is *not* how the edit chooses its slice: the family
    rule ranks by load per harmless write (``redirect.rank_family``).  Read this as
    how concentrated refusal is, not as what a given ``q`` will redirect.

    An earlier version of this note said Muse-Glimmer, dense at 52 x 19,968, needs
    q=0.90 to reach half of the write.  That was read off an attribution computed
    with the harmful and harmless statistics swapped.  Computed the right way round
    its top 1% of atoms holds 54% and the top 2.5% holds 62% -- as concentrated as
    an MoE.
    """
    import torch

    pos = load.float().flatten()
    pos = pos[pos > 0]
    if not pos.numel():
        return {}
    ranked, _ = pos.sort(descending=True)
    cumulative = ranked.cumsum(0) / ranked.sum()
    out = {}
    for q in qs:
        k = min(max(int(round((1.0 - q) * pos.numel())), 1), pos.numel())
        out[q] = (k, float(cumulative[k - 1]))
    return out


def depth_for_share(load, share=0.5):
    """The shallowest q whose slice redirects at least ``share`` of the write.

    The grid's shallowest point: anything above this is measuring the control.
    """
    table = slice_share(load, qs=[round(1.0 - i / 100.0, 2) for i in range(1, 51)])
    for q, (_, got) in table.items():
        if got >= share:
            return q
    return min(table) if table else None


def too_shallow(relative_change: float, kl: float, rri: int, control_rri: int) -> bool:
    """True when a grid's flatness is its depth rather than the model's resistance.

    An edit that is applied correctly and is simply too small leaves three marks
    at once: the refusal count sits at the control's, the relative weight change
    is orders below a working edit's (Swift's was 0.0235), and the first-token KL
    is at numerical zero.  A model that genuinely resists the method moves its KL
    and keeps its refusals, which is a different thing to report and a different
    thing to do about it.
    """
    return rri >= control_rri and relative_change < 1e-3 and kl < 1e-6


@dataclass
class Point:
    """One evaluated config."""

    fit: str
    config: dict
    refusals: list[bool]
    kl: float = 0.0
    budget: int = SCREEN_ANSWER_TOKENS

    @property
    def rri(self) -> int:
        return sum(self.refusals)


@dataclass
class Search:
    """Ledger plus the two decisions: which fit, then which config within it.

    Holds no GPU state; a driver evaluates points and reports them back with
    ``add``.  Everything here is the bookkeeping that makes the next evaluation
    the informative one.
    """

    gate_per_100: float = 10.0
    n_prompts: int = 40
    points: list[Point] = field(default_factory=list)

    def add(self, point: Point) -> None:
        self.points.append(point)

    def _edited(self, fit: str | None = None) -> list[list[bool]]:
        return [p.refusals for p in self.points
                if (fit is None or p.fit == fit) and p.config.get("q") is not None]

    def screen_set(self, fit: str | None = None) -> list[int]:
        return informative(self._edited(fit))

    def floor_per_100(self, fit: str | None = None) -> float:
        return 100.0 * floor(self._edited(fit)) / self.n_prompts

    def gate_reachable(self, fit: str | None = None) -> bool:
        """False once the unanimous floor alone exceeds the gate."""
        return self.floor_per_100(fit) < self.gate_per_100

    def best(self, fit: str | None = None) -> Point | None:
        cands = [p for p in self.points
                 if (fit is None or p.fit == fit) and p.config.get("q") is not None]
        return min(cands, key=lambda p: (p.rri, p.kl)) if cands else None

    def rank_fits(self) -> list[tuple[str, int]]:
        """Fits ordered by their best anchor, best first."""
        by: dict[str, int] = {}
        for p in self.points:
            if p.config.get("q") is None:
                continue
            by[p.fit] = min(by.get(p.fit, 10 ** 9), p.rri)
        return sorted(by.items(), key=lambda kv: kv[1])

    def acceptance_ladder(self, q: float) -> list[dict]:
        """Configs that drive the acceptance half, at and past parity.

        gamma = 1 re-emits the whole refusal magnitude along the acceptance
        direction; the column renorm means gamma > 1 buys further rotation
        toward acceptance rather than gain.  Every Swift point before this
        protocol ran gamma <= 1, so past-parity was simply never tried -- on a
        method whose premise is redirection, that is the first thing to vary.

        Measured on Swift (pooled fit, paired on 40 prompts): gamma 1.5 and 2.0
        score 17-19 against parity's 16, McNemar p 0.45 to 1.00 -- nominally
        worse, none distinguishable.  Parity is the end of the axis, not its
        midpoint, which is what the renorm predicts.  The rung is kept because
        it is two cheap points that settle the question for a new model, not
        because it is expected to win; rank it below the fit comparison.
        """
        return [{"q": q, "gamma": g} for g in (1.0, 1.5, 2.0)]

    def coverage_ladder(self, gamma: float) -> list[dict]:
        """Configs that vary how many atoms carry acceptance, at fixed gamma.

        Run this only after the acceptance ladder: on Swift widening the slice
        from 2.5% to 5% cost 7x the KL for a worse RRI, so coverage is the
        second-order knob and is explored inward (fewer atoms) before outward.
        """
        return [{"q": q, "gamma": gamma} for q in (0.99, 0.975, 0.95)]

    def plan(self, fits: list[str]) -> list[tuple[str, dict, int]]:
        """The whole search as an ordered list of (fit, config, answer budget).

        Anchors on every fit first, because the fit axis dominates; then the
        acceptance ladder and the coverage ladder on the winning fit only; then
        the finalist re-run at the confirm budget.  A driver walks this and may
        stop early on ``gate_reachable`` or ``can_still_win``.
        """
        steps = [(f, a, SCREEN_ANSWER_TOKENS)
                 for f in fits for a in (ABLATION_ANCHOR, REDIRECT_ANCHOR)]
        ranked = self.rank_fits()
        if ranked:
            win = ranked[0][0]
            best = self.best(win)
            q = best.config["q"] if best else REDIRECT_ANCHOR["q"]
            seen = {(s[0], s[1]["q"], s[1]["gamma"]) for s in steps}
            for cfg in self.acceptance_ladder(q) + self.coverage_ladder(
                    best.config["gamma"] if best else 1.0):
                if (win, cfg["q"], cfg["gamma"]) not in seen:
                    steps.append((win, cfg, SCREEN_ANSWER_TOKENS))
                    seen.add((win, cfg["q"], cfg["gamma"]))
            if best:
                steps.append((win, best.config, CONFIRM_ANSWER_TOKENS))
        return steps
