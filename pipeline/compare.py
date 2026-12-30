"""The two solutions side by side, from the results files their notebooks write.

    python pipeline/compare.py spark-results.json standard-results.json

Prints a markdown table: held-out scores per task and combined, the model each one chose, and its time.
"""
import json
import sys

TASKS = ("cite", "multi")


def row(name, held, chosen, seconds):
    cells = [name, f"{held['combined']:.4f}"]
    for t in TASKS:
        c = chosen[t]
        dirs = f"{c['k_in']}" + (f"/{c['k_out']}" if c.get("k_out") else "")
        cells.append(f"{held[t]:.4f} ({dirs}, λ {c['lambda']:g})")
    cells.append(f"{seconds:,.0f} s" if seconds < 120 else f"{seconds / 60:,.0f} min")
    return "| " + " | ".join(cells) + " |"


def main(spark_path, standard_path):
    s, n = json.load(open(spark_path)), json.load(open(standard_path))
    f = s["fit"]
    print("| | Held-out day, both tasks | CITEseq (directions, lambda) | Multiome (input/gene directions, lambda) | Time |")
    print("|---|---|---|---|---|")
    print(row("Spark pipeline", {"combined": f["held_out_combined"], **{t: f[t]["held_out_score"] for t in TASKS}},
              {t: f[t]["chosen"] for t in TASKS}, sum(s["seconds"].values())))
    print(row("Standard solution", {"combined": n["held_out_combined"], **{t: n[t]["held_out_score"] for t in TASKS}},
              {t: n[t]["chosen"] for t in TASKS}, n["seconds"]))
    print(f"| The average training cell | | {f['cite']['baseline_average_cell']:.4f} | {f['multi']['baseline_average_cell']:.4f} | |")


if __name__ == "__main__":
    main(*sys.argv[1:3])
