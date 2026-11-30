"""Group one (or more) probe.csv files across seeds: one row per experiment and
label fraction, each cell "mean ± spread" over the seeds.

    python seed_table.py dsert_results/final_crossmae/probe.csv
    python seed_table.py dsert_stability/crossmae/s6_lowlabel_seed*/probe.csv --var
    python seed_table.py probe.csv --cols mAP50 AP50_Vehicle --md table.md

Spread is the standard deviation (same units as the score); --var shows the
variance instead. A cell with one run shows just the value. Every run is
included, collapsed or not (probe_report.py is the tool that filters those).
Standard library only.
"""
import argparse
import csv
import statistics
from collections import defaultdict

DEFAULT_COLS = ["mAP50", "AP50_Vehicle", "AP50_Bike", "AP50_Pedestrian", "train_mAP50"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", help="probe.csv file(s)")
    p.add_argument("--cols", nargs="+", default=DEFAULT_COLS, help="columns to summarise")
    p.add_argument("--var", action="store_true", help="show variance instead of std")
    p.add_argument("--digits", type=int, default=3)
    p.add_argument("--md", default=None, help="also write the table to this markdown file")
    a = p.parse_args()

    groups = defaultdict(list)
    for fn in a.files:
        with open(fn, newline="") as fh:
            for r in csv.DictReader(fh):
                groups[(r["experiment"], float(r["fraction"]))].append(r)

    def cell(rows, col):
        v = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
        if not v:
            return "-"
        m = statistics.mean(v)
        if len(v) == 1:
            return f"{m:.{a.digits}f}"
        s = statistics.variance(v) if a.var else statistics.stdev(v)
        return f"{m:.{a.digits}f} ± {s:.{a.digits + (2 if a.var else 0)}f}"

    spread = "variance" if a.var else "std"
    head = ["experiment", "labels", "runs"] + [f"{c} (mean ± {spread})" for c in a.cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (exp, frac), rows in sorted(groups.items()):
        lines.append("| " + " | ".join([exp, f"{frac:.0%}", str(len(rows))] +
                                       [cell(rows, c) for c in a.cols]) + " |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        with open(a.md, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
