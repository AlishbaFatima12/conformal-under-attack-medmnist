"""Aggregate results/metrics.csv over seeds, draw the figures and write results/summary.md.

Usage:  python -m cua.report
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import DATASETS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
NICE = {"pneumoniamnist": "PneumoniaMNIST (chest X-ray)", "dermamnist": "DermaMNIST (skin lesions)",
        "bloodmnist": "BloodMNIST (blood cells)"}
METRICS = ["accuracy", "coverage", "mean_set_size", "singleton_rate", "silent_error_rate", "referral_rate"]


def load():
    rows = list(csv.DictReader(open(RES / "metrics.csv")))
    for r in rows:
        for m in METRICS + ["strength", "qhat"]:
            r[m] = float(r[m])
    return rows


def agg(rows):
    """(dataset, score, calibration, condition, strength) -> metric -> (mean, ci_halfwidth, n)."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["dataset"], r["score"], r["calibration"], r["condition"], r["strength"])
        for m in METRICS:
            groups[key][m].append(r[m])
    out = {}
    for key, ms in groups.items():
        out[key] = {}
        for m, v in ms.items():
            out[key][m] = (sum(v) / len(v), min(v), max(v), len(v))
    return out


def curve(a, ds, score, cal, metric):
    keys = [(ds, score, cal, "clean", 0.0)] + sorted(k for k in a if k[:4] == (ds, score, cal, "pgd"))
    xs = [k[4] for k in keys]
    ys = [a[k][metric][0] for k in keys]
    lo = [a[k][metric][0] - a[k][metric][1] for k in keys]
    hi = [a[k][metric][2] - a[k][metric][0] for k in keys]
    return xs, ys, [lo, hi]


def figure(a, metric, ylabel, fname, score="LAC", target=None):
    names = list(DATASETS)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.4), sharey=(metric == "coverage"))
    for ax, ds in zip(axes, names):
        for cal, style in (("standard", dict(color="#c0392b", marker="o")),
                           ("adversarial", dict(color="#2c7fb8", marker="s"))):
            xs, ys, es = curve(a, ds, score, cal, metric)
            ax.errorbar(xs, ys, yerr=es, capsize=3, lw=1.6, ms=5, label=f"{cal} calibration", **style)
        if target is not None:
            ax.axhline(target, ls="--", color="gray", lw=1)
            ax.text(0.1, target + 0.01, "promised 90%", color="gray", fontsize=8)
        ax.set_title(NICE[ds], fontsize=10)
        ax.set_xlabel("PGD attack strength, eps x 255 (0 = clean)")
        ax.set_xticks([0, 1, 2, 4, 8])
        if metric in ("coverage", "silent_error_rate"):
            ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=8, loc="lower left" if metric == "coverage" else "upper left")
    fig.tight_layout()
    fig.savefig(RES / fname, dpi=160)
    plt.close(fig)


def fmt(x):
    mu, lo, hi, n = x
    return f"{mu:.2f} ({lo:.2f}–{hi:.2f})" if n > 1 else f"{mu:.2f}"


def tables(a):
    lines = []
    lines.append("### A. Official MedMNIST splits, no attack (calibrate on val, test on test)\n")
    lines.append("Mean over seeds, with the lowest and highest seed in brackets.\n")
    lines.append("| Dataset | Score | Accuracy | Coverage (target 0.90) | Mean set size |")
    lines.append("|---|---|---|---|---|")
    for ds in DATASETS:
        for score in ("LAC", "APS"):
            v = a[(ds, score, "standard", "clean_official_split", 0.0)]
            lines.append(f"| {NICE[ds]} | {score} | {fmt(v['accuracy'])} | {fmt(v['coverage'])} | {fmt(v['mean_set_size'])} |")
    lines.append("\n### B. Exchangeable split, LAC score: clean, noise and PGD attack\n")
    lines.append("Mean over seeds, with the lowest and highest seed in brackets. *Silent error* = the set holds "
                 "exactly one label and it is wrong, i.e. the system would decide alone and be wrong.\n")
    lines.append("| Dataset | Condition | Calibration | Accuracy | Coverage | Mean set size | Silent error rate |")
    lines.append("|---|---|---|---|---|---|---|")
    for ds in DATASETS:
        keys = sorted({k[3:] for k in a if k[0] == ds and k[1] == "LAC" and k[3] != "clean_official_split"},
                      key=lambda c: ({"clean": 0, "noise": 1, "pgd": 2}[c[0]], c[1]))
        for cond, s in keys:
            label = "clean" if cond == "clean" else (f"noise σ={s}" if cond == "noise" else f"PGD ε={s:g}/255")
            for cal in ("standard", "adversarial"):
                v = a[(ds, "LAC", cal, cond, s)]
                lines.append(f"| {NICE[ds]} | {label} | {cal} | {fmt(v['accuracy'])} | {fmt(v['coverage'])} | "
                             f"{fmt(v['mean_set_size'])} | {fmt(v['silent_error_rate'])} |")
    lines.append("\nAPS results are in `results/metrics.csv` and follow the same pattern.")
    return "\n".join(lines)


def main():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = agg(load())
    figure(a, "coverage", "coverage on attacked test images", "coverage_under_attack.png", target=0.9)
    figure(a, "silent_error_rate", "silent error rate", "silent_errors.png")
    figure(a, "mean_set_size", "mean prediction-set size", "set_size.png")
    md = tables(a)
    (RES / "summary.md").write_text(md + "\n", encoding="utf-8")
    readme = ROOT / "README.md"
    if readme.exists():
        t = readme.read_text(encoding="utf-8")
        s, e = "<!-- results:start -->", "<!-- results:end -->"
        if s in t and e in t:
            t = t[:t.index(s) + len(s)] + "\n" + md + "\n" + t[t.index(e):]
            readme.write_text(t, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
