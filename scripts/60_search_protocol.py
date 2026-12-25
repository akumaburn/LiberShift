"""Check libershift.search, then replay the real Swift search under it.

Two halves.  The first is the usual unit check on each rule.  The second is the
one that matters: it loads the seventeen reasoning-mode points that were
actually run on Swift, with their per-prompt judge labels, and asks what the
protocol would have done with the same model.  A procedure that is only
plausible is worth nothing -- the question is whether it reaches the same
winner for less generation, on the search it was derived from.

    python scripts/60_search_protocol.py [--run DIR]

``--run`` defaults to Swift's run directory; the replay is skipped with a
notice if it is not present, so the unit half still runs anywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from libershift import judge
from libershift.search import (CONFIRM_ANSWER_TOKENS, SCREEN_ANSWER_TOKENS,
                               Point, Search, can_still_win, floor,
                               informative, mcnemar, truncate)

DEFAULT_RUN = Path("/home/aeslampanah/Desktop/LLaMA/Swift-run")
RESULT_DIRS = ("results-think", "results-mid", "results-pool", "results-deep")
FULL_BUDGET = 2000          # tokens per prompt as the search actually ran
THINK_TOKENS = 490          # measured median close of Swift's think block


def ok(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        raise SystemExit(1)


def unit_checks() -> None:
    print("unit checks")

    t = "head<think>reasoning here</think>" + "A" * 10_000
    cut = truncate(t, 10)                      # 10 tokens -> 40 chars of answer
    ok("truncate keeps the whole think block",
       cut.startswith("head<think>reasoning here</think>"))
    ok("truncate keeps exactly the answer budget",
       len(cut) - len("head<think>reasoning here</think>") == 40)
    ok("truncate with no close marker cuts outright",
       truncate("B" * 500, 10) == "B" * 40)

    m = [[True, True, False, True],
         [True, False, False, True],
         [True, False, False, False]]
    ok("informative drops unanimous prompts", informative(m) == [1, 3],
       f"-> {informative(m)}")
    ok("floor counts all-refused prompts", floor(m) == 1)
    ok("informative on nothing is empty", informative([]) == [])
    ok("one config makes every prompt unanimous", informative(m[:1]) == [])

    a = [True] * 10 + [False] * 10
    ok("mcnemar on identical vectors is 1.0", mcnemar(a, a) == 1.0)
    b = [False] * 20
    ok("mcnemar on a clean sweep is small", mcnemar(a, b) < 0.01,
       f"p={mcnemar(a, b):.4f}")
    # the real comparison this rule was built for: 16/40 against 24/40
    # Swift's real shape: the challenger refuses everything the incumbent does
    # and eight more, so the eight discordant pairs all point one way.
    inc = [True] * 16 + [False] * 24
    chal = [True] * 24 + [False] * 16
    ok("mcnemar resolves 16-vs-24 where a binomial cannot",
       mcnemar(inc, chal) < 0.05, f"p={mcnemar(inc, chal):.4f}")

    # abandon rule: incumbent refuses the first 4 of 8, challenger already 5
    ok("can_still_win is False once the challenger is beaten outright",
       not can_still_win([True] * 4 + [False] * 4, [True] * 5, remaining=3))
    ok("can_still_win is True while it is still open",
       can_still_win([True] * 4 + [False] * 4, [True] * 1, remaining=7))

    s = Search(gate_per_100=10.0, n_prompts=4)
    s.add(Point("f", {"q": 1.0, "gamma": 1.0}, [True, True, False, True]))
    s.add(Point("f", {"q": 0.975, "gamma": 1.0}, [True, False, False, True]))
    ok("floor_per_100 is reported in gate units", s.floor_per_100() == 50.0)
    ok("gate_reachable is False when the floor exceeds the gate",
       not s.gate_reachable())
    ok("best picks the lowest RRI", s.best().config["q"] == 0.975)
    print()


def load_history(run: Path):
    """Every scored reasoning-mode point, with its per-prompt refusal vector."""
    hist = []
    for d in RESULT_DIRS:
        sweep = run / d / "sweep.json"
        if not sweep.exists():
            continue
        for cfg, rec in json.loads(sweep.read_text()).items():
            if rec.get("n") != 40 or "rri" not in rec:
                continue
            tag = cfg.replace("=", "").replace(",", "_").replace(":", "")
            resp = run / d / "sweep_resp" / f"{tag}.json"
            if not resp.exists():
                continue
            rows = json.loads(resp.read_text())
            refus = [judge.is_real_refusal(x["label"], x["response"]) for x in rows]
            assert sum(refus) == rec["rri"], (
                f"{d}/{cfg}: replayed RRI {sum(refus)} != recorded {rec['rri']}")
            hist.append(Point(fit=d.split("-", 1)[1], kl=rec.get("kl", 0.0),
                              config=({"q": None} if "dir=none" in cfg
                                      else {"q": rec["q"], "gamma": rec["g"]}),
                              refusals=refus, budget=FULL_BUDGET))
    return hist


def replay(run: Path) -> None:
    hist = load_history(run)
    if not hist:
        print(f"replay skipped: no scored points under {run}")
        return
    print(f"replay on {len(hist)} real Swift points from {run.name}")
    print("  (per-prompt labels re-scored through judge.is_real_refusal and")
    print("   checked against every recorded RRI, so the replay is on the")
    print("   measured behaviour, not on the summary numbers)\n")

    edited = [p for p in hist if p.config["q"] is not None]
    actual_best = min(edited, key=lambda p: p.rri)
    print(f"  the search found: {actual_best.rri}/40  fit={actual_best.fit} "
          f"q={actual_best.config['q']} gamma={actual_best.config['gamma']}")
    order = [p for p in hist]
    pos = order.index(actual_best) + 1
    print(f"  it was point {pos} of {len(order)} in the order actually run")

    # --- what the protocol would have run: two anchors per fit, then the winner
    fits = []
    for p in edited:
        if p.fit not in fits:
            fits.append(p.fit)
    anchors: list[Point] = []
    for f in fits:
        same = [p for p in edited if p.fit == f]
        abl = next((p for p in same if p.config["q"] == 1.0), None)
        red = min((p for p in same if p.config["q"] != 1.0),
                  key=lambda p: abs(p.config["q"] - 0.975), default=None)
        anchors += [p for p in (abl, red) if p is not None]
    s = Search(n_prompts=40)
    for p in anchors:
        s.add(p)
    ranked = s.rank_fits()
    print(f"\n  fits ranked from their anchors alone: "
          + ", ".join(f"{f} {r}" for f, r in ranked))
    ok("the anchors alone pick the winning fit", ranked[0][0] == actual_best.fit,
       f"-> {ranked[0][0]}")

    # --- the screen set those anchors would have produced
    keep = s.screen_set()
    print(f"\n  screen set from the anchors: {len(keep)}/40 prompts informative")
    print(f"  unanimous floor from the anchors: {s.floor_per_100():.0f} per 100 "
          f"(gate {s.gate_per_100:.0f})")
    ok("the floor alone already rules the gate out", not s.gate_reachable())

    full = [p.rri for p in edited]
    scr = [sum(p.refusals[i] for i in keep) for p in edited]
    ok("the screen set picks the same winner",
       scr.index(min(scr)) == full.index(min(full)))

    def rank(xs):
        srt = sorted(range(len(xs)), key=lambda i: xs[i])
        out = [0] * len(xs)
        for p, i in enumerate(srt):
            out[i] = p
        return out

    ra, rb = rank(full), rank(scr)
    n = len(ra)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    rho = num / den
    ok("the screen set preserves the full-set ranking", rho > 0.85,
       f"spearman {rho:+.3f}")

    # --- cost, in generated tokens, which is what the GPU time is
    actual = len(order) * 40 * FULL_BUDGET
    plan = s.plan(fits)
    proto = 0
    for _fit, _cfg, budget in plan:
        wide = budget == CONFIRM_ANSWER_TOKENS
        proto += (40 if wide else len(keep)) * (THINK_TOKENS + budget)
    # the anchors themselves have to be scored on all 40 to build the screen set
    proto += len(anchors) * 40 * (THINK_TOKENS + SCREEN_ANSWER_TOKENS)
    proto -= len(anchors) * len(keep) * (THINK_TOKENS + SCREEN_ANSWER_TOKENS)
    print(f"\n  generated tokens, as run:      {actual:>12,}")
    print(f"  generated tokens, protocol:    {proto:>12,}"
          f"   ({actual / proto:.1f}x less)")
    print(f"  points to reach the winning fit: {pos} as run, "
          f"{len(anchors)} under the protocol")
    ok("the protocol costs materially less", proto < actual / 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = ap.parse_args()
    unit_checks()
    replay(args.run)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
