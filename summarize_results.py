"""Summarise results/results.csv: mean and standard deviation per setup.

Usage:
    python summarize_results.py                 # all metrics as a text table
    python summarize_results.py --latex latency_ms
"""

import argparse
import csv
import statistics
from collections import defaultdict

METRICS = ["latency_ms", "throughput_ips", "peak_rss_mib", "added_rss_mib",
           "gpu_mem_mib", "energy_j_per_image", "model_load_ms", "first_result_ms",
           "max_abs_diff"]

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results/results.csv")
parser.add_argument("--latex", metavar="METRIC", help="print one metric as LaTeX table rows")
args = parser.parse_args()

# Group the runs by framework, device and batch size
groups = defaultdict(lambda: defaultdict(list))
with open(args.results, newline="") as f:
    for row in csv.DictReader(f):
        key = (row["framework"], row["device"], int(row["batch_size"]))
        for metric in METRICS:
            if row[metric] != "":
                groups[key][metric].append(float(row[metric]))


def mean_std(values):
    if not values:
        return None, None
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.mean(values), std


if args.latex:
    # Rows like: Apache TVM & cpu & 8 & 85.20 $\pm$ 1.30 \\
    for (framework, device, bs), metrics in sorted(groups.items()):
        mean, std = mean_std(metrics[args.latex])
        value = "--" if mean is None else f"{mean:.2f} $\\pm$ {std:.2f}"
        print(f"{framework} & {device} & {bs} & {value} \\\\")
else:
    for (framework, device, bs), metrics in sorted(groups.items()):
        n = len(metrics["latency_ms"])
        print(f"\n{framework} | {device} | batch size {bs} | {n} runs")
        for metric in METRICS:
            mean, std = mean_std(metrics[metric])
            if mean is None:
                continue
            if metric == "max_abs_diff":
                print(f"  {metric:20s} {mean:12.2e} +- {std:.2e}")
            else:
                print(f"  {metric:20s} {mean:12.4f} +- {std:.4f}")
