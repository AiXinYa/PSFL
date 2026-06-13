"""Reporting: CSV writers, console summaries, and plots."""

import csv
import os
from collections import defaultdict

import numpy as np


# ----------------------------- CSV / console --------------------------------
def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_paper_table(summary_rows, out, partition_by):
    """Wide table: rows = method, cols = alpha; mean & std of high-SNR acc."""
    alphas = sorted(set(r["alpha"] for r in summary_rows))
    methods = sorted(set(r["method"] for r in summary_rows))
    agg = defaultdict(list)
    for r in summary_rows:
        agg[(r["method"], r["alpha"])].append(r["high_snr_acc"])
    path = os.path.join(out, f"r32_paper_table_{partition_by}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + [f"alpha={a}_mean" for a in alphas]
                   + [f"alpha={a}_std" for a in alphas])
        for m in methods:
            row = [m]
            for a in alphas:
                v = agg.get((m, a), [])
                row.append(f"{np.mean(v):.4f}" if v else "")
            for a in alphas:
                v = agg.get((m, a), [])
                row.append(f"{np.std(v):.4f}" if v else "")
            w.writerow(row)
    print(f"[report] wrote {path}")
    return path


def summarize(rows, group_keys, value_keys):
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = tuple(r[k] for k in group_keys)
        for vk in value_keys:
            agg[key][vk].append(r[vk])
    print("\n=== Summary (mean +/- std over seeds) ===")
    print(" | ".join(group_keys) + " || " + " | ".join(value_keys))
    for key in sorted(agg.keys(), key=lambda t: tuple(str(x) for x in t)):
        parts = [str(x) for x in key]
        for vk in value_keys:
            v = np.array(agg[key][vk], float)
            parts.append(f"{v.mean():.4f}+/-{v.std():.4f}")
        print(" | ".join(parts))


# -------------------------------- plotting ----------------------------------
def _mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def plot_acc_vs_snr(curve_rows, alphas, methods, out, partition_by):
    plt = _mpl()
    if plt is None:
        return
    for alpha in alphas:
        plt.figure(figsize=(7, 4.5))
        for m in methods:
            snr_vals = sorted(set(r["snr"] for r in curve_rows
                                  if r["alpha"] == alpha and r["method"] == m))
            means = [np.mean([r["acc"] for r in curve_rows if r["alpha"] == alpha
                              and r["method"] == m and r["snr"] == s]) * 100
                     for s in snr_vals]
            plt.plot(snr_vals, means, marker="o", markersize=3, label=m)
        plt.xlabel("SNR (dB)"); plt.ylabel("Accuracy (%)")
        plt.title(f"Acc vs SNR  (Dir(alpha={alpha}), by {partition_by})")
        plt.legend(fontsize=8, ncol=2); plt.grid(True, alpha=0.3)
        plt.tight_layout()
        p = os.path.join(out, f"r32_acc_vs_snr_{partition_by}_alpha{alpha}.png")
        plt.savefig(p, dpi=150); plt.close()
        print(f"[plot] wrote {p}")


def plot_alpha_vs_acc(summary_rows, alphas, methods, out, partition_by):
    plt = _mpl()
    if plt is None:
        return
    plt.figure(figsize=(7, 4.5))
    for m in methods:
        means = [np.mean([r["high_snr_acc"] for r in summary_rows
                          if r["alpha"] == a and r["method"] == m]) * 100
                 for a in alphas]
        stds = [np.std([r["high_snr_acc"] for r in summary_rows
                        if r["alpha"] == a and r["method"] == m]) * 100
                for a in alphas]
        plt.errorbar([str(a) for a in alphas], means, yerr=stds,
                     marker="o", capsize=3, label=m)
    plt.xlabel("Dirichlet alpha (smaller = more heterogeneous)")
    plt.ylabel("High-SNR accuracy >=0 dB (%)")
    plt.title(f"alpha vs Acc  (by {partition_by})")
    plt.legend(fontsize=8, ncol=2); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    p = os.path.join(out, f"r32_alpha_vs_acc_{partition_by}.png")
    plt.savefig(p, dpi=150); plt.close()
    print(f"[plot] wrote {p}")


def plot_ablation(rows, out):
    plt = _mpl()
    if plt is None:
        return
    configs = sorted(set(r["config"] for r in rows))
    means = [np.mean([r["high_snr_acc"] for r in rows if r["config"] == c]) * 100
             for c in configs]
    stds = [np.std([r["high_snr_acc"] for r in rows if r["config"] == c]) * 100
            for c in configs]
    plt.figure(figsize=(6, 4))
    plt.bar(configs, means, yerr=stds, capsize=4)
    plt.ylabel("High-SNR accuracy >=0 dB (%)")
    plt.title("R3-3: ablation of the adversarial mechanism")
    plt.grid(True, axis="y", alpha=0.3); plt.tight_layout()
    p = os.path.join(out, "r33_ablation.png")
    plt.savefig(p, dpi=150); plt.close()
    print(f"[plot] wrote {p}")


def plot_advantage_heatmap(grid, hets, snrs, primary, sweep_dim, out):
    plt = _mpl()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    finite = np.abs(grid)[np.isfinite(grid)]
    vmax = float(np.max(finite)) if finite.size else 0.1
    vmax = max(vmax, 1e-3)
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(snrs)))
    ax.set_xticklabels(snrs, fontsize=7, rotation=45)
    ax.set_yticks(range(len(hets)))
    ax.set_yticklabels(hets)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(f"heterogeneity ({sweep_dim})")
    ax.set_title(f"{primary} minus best baseline  (red = {primary} leads)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("accuracy gap")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]*100:.0f}", ha="center", va="center",
                        fontsize=5,
                        color="black" if abs(grid[i, j]) < vmax * 0.6 else "white")
    plt.tight_layout()
    p = os.path.join(out, f"sweep_advantage_heatmap_{sweep_dim}.png")
    plt.savefig(p, dpi=150); plt.close()
    print(f"[plot] wrote {p}")
