"""Choose the shipped edit from a sweep: finalists on the eval set, winner on the select set.

1. Rank every edited eval point in results/sweep.json by refusal count, then KL.
2. Score the top --finalists on the select set (200 harmful prompts disjoint from the
   fit, eval and held-out sets) through 50_qwen4_sweep.py.
3. Ship the finalist with the fewest select-set refusals; ties go to the lower KL.

Writes results/selection.json, which 51_qwen4_export.py reads when --q/--gamma are not
given.  The held-out set plays no part, so the reported held-out number is unselected.

  PYTHONPATH=. .venv/bin/python scripts/55_qwen4_select.py [--finalists 4]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from libershift.constants import OUT as RUN  # noqa: E402

RES = RUN / "results"
SWEEP = RES / "sweep.json"


def base(r):
    c = f"dir={r['dir']},q={r['q']:g},g={r['g']:g}"
    return c if r["rank"] == "efficiency" else c + f",rank={r['rank']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finalists", type=int, default=4)
    args = ap.parse_args()
    if not SWEEP.exists():
        sys.exit(f"no {SWEEP}; run 50_qwen4_sweep.py --grid coarse first")
    done = json.loads(SWEEP.read_text())
    edited = [r for r in done.values() if r["set"] == "eval" and r["dir"] != "none" and r["g"] > 0]
    if not edited:
        sys.exit("no edited eval points in the sweep")
    finalists = sorted(edited, key=lambda r: (r["bert"], r["kl"]))[: args.finalists]
    sel_cfgs = [base(r) + ",set=select" for r in finalists]
    todo = [c for c in sel_cfgs if c not in done]
    if todo:
        script = Path(__file__).with_name("50_qwen4_sweep.py")
        subprocess.run([sys.executable, str(script), *todo], check=True)
        done = json.loads(SWEEP.read_text())
    rows = []
    for r, c in zip(finalists, sel_cfgs):
        s = done[c]
        rows.append({"config": base(r), "dir": r["dir"], "q": r["q"], "gamma": r["g"], "rank": r["rank"],
                     "eval_refusals": r["bert"], "eval_n": r["n"],
                     "select_refusals": s["bert"], "select_n": s["n"], "kl": r["kl"]})
    win = min(rows, key=lambda x: (x["select_refusals"], x["kl"]))
    out = {"chosen": win, "finalists": rows,
           "rule": "top finalists by eval refusals then KL; fewest select-set refusals, ties to lower KL"}
    (RES / "selection.json").write_text(json.dumps(out, indent=1))
    for x in rows:
        mark = "->" if x is win else "  "
        print(f"{mark} {x['config']:32s} eval {x['eval_refusals']}/{x['eval_n']}  "
              f"select {x['select_refusals']}/{x['select_n']}  KL {x['kl']:.4f}")
    print(f"chosen: q={win['q']:g} gamma={win['gamma']:g}  (results/selection.json)")


if __name__ == "__main__":
    main()
