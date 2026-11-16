import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

folder = Path(__file__).resolve().parent
with (folder / "results.csv").open(encoding="utf-8-sig", newline="") as source:
    groups = defaultdict(list)
    for row in csv.DictReader(source):
        key = tuple(row[field] for field in ("n", "k", "d", "seed", "mode", "threads"))
        groups[key].append(row)

def phase(rows, field):
    return f"{median(float(row[field]) for row in rows):.4f}" if rows[0][field] else ""

def baseline(key):
    return median(float(row["ms"]) for row in groups[(*key[:4], "serial", "1")])

with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as target:
    out = csv.writer(target)
    out.writerow(["n", "k", "d", "seed", "mode", "threads", "iterations", "converged",
                  "median_ms", "min_ms", "max_ms", "assign_ms", "update_ms", "speedup", "efficiency"])
    for key, rows in groups.items():
        times = [float(row["ms"]) for row in rows]
        speedup = baseline(key) / median(times)
        out.writerow([*key, rows[0]["iterations"], rows[0]["converged"], f"{median(times):.4f}",
                      f"{min(times):.4f}", f"{max(times):.4f}", phase(rows, "assign_ms"),
                      phase(rows, "update_ms"), f"{speedup:.4f}", f"{speedup / int(key[-1]):.4f}"])
