"""Step 5: one results file and a short summary, from what each step wrote.

    python pipeline/report.py --work work/sample --where "laptop, 2 cores"

results.json holds every number the steps measured; summary.txt is the few lines worth pasting.
"""
import argparse
import json
from pathlib import Path

from common import TASKS


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def summary(r: dict) -> str:
    fit, prep = r["fit"], r["prepare"]
    lines = [f"Spark pipeline, {r['where']}",
             f"held-out score, both tasks, weighted like the leaderboard: {fit['held_out_combined']:.4f}"]
    for t in TASKS:
        f, p = fit[t], prep["tasks"][t]
        c = f["chosen"]
        dirs = f"{c['k_in']} input" + (f", {c['k_out']} target" if c["k_out"] else "")
        lines.append(f"{t}: {f['held_out_score']:.4f} on day {f['held_out_day']} ({f['held_out_cells']:,} cells); "
                     f"average cell {f['baseline_average_cell']:.4f}; fit days {f['score_on_the_fit_days']:.4f}; "
                     f"{dirs} directions, lambda {c['lambda']:g}")
        lines.append(f"  inputs {p['train_inputs']['rows'] + p['test_inputs']['rows']:,} cells x {p['inputs']:,}, "
                     f"{p['train_inputs']['filled_share']:.2%} filled; training days {p['training_days']}")
    s = r.get("seconds", {})
    lines.append("seconds: " + ", ".join(f"{k} {v:,.0f}" for k, v in s.items()))
    if r.get("submit"):
        lines.append(f"submission: {r['submit']['rows']:,} rows, {r['submit']['bytes'] / 1e6:,.0f} MB")
    return "\n".join(lines)


def main(a):
    w = Path(a.work)
    r = {"where": a.where, "prepare": load(w / "matrices/prepare.json"), "reduce": load(w / "reduced/reduce.json"),
         "fit": load(w / "model/fit.json"), "submit": load(w / "model/submit.json")}
    r["seconds"] = {"prepare": r["prepare"]["seconds"],
                    "reduce": sum(r["reduce"][t]["seconds"] for t in TASKS),
                    "fit": sum(r["fit"][t]["seconds"] for t in TASKS),
                    "submit": (r["submit"] or {}).get("seconds", 0)}
    out = Path(a.out or w)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(r, indent=2))
    text = summary(r)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="work/full")
    p.add_argument("--where", default="this machine")
    p.add_argument("--out", default="")
    main(p.parse_args())
