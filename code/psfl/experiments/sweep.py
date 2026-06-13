"""Condition sweep + advantage-region analysis.

Sweeps a heterogeneity axis (classes-per-client C, or Dirichlet alpha) x SNR,
and for each cell computes the accuracy gap between the primary method (PSFL)
and the best baseline. Locates and delimits the conditions under which the
primary method is the top performer.
"""

import os
from collections import defaultdict

import numpy as np

from ..config import TrainConfig
from ..federated import run_method
from ..reporting import write_csv, plot_advantage_heatmap
from .common import load_and_split, build_sweep_partition


def run(args):
    train_split, test_split, mods = load_and_split(args)
    num_classes = len(mods)
    cfg = _cfg(args)

    het_values = args.sweep_values if args.sweep_values is not None else (
        [3, 5, 7, 9, 11] if args.sweep_dim == "C" else args.alphas)
    primary = args.primary_method
    baselines = [m for m in args.methods if m != primary]

    long_rows = []
    print(f"[sweep] dim={args.sweep_dim} values={het_values} "
          f"methods={args.methods} primary={primary}")
    for het in het_values:
        for seed in args.seeds:
            parts = build_sweep_partition(train_split, args, het, seed)
            ss = [len(p) for p in parts]
            print(f"\n[sweep] {args.sweep_dim}={het} seed={seed} "
                  f"sizes(min/mean/max)={min(ss)}/{int(np.mean(ss))}/{max(ss)}")
            for method in args.methods:
                res = run_method(method, train_split, test_split, parts,
                                 num_classes, args.clients, cfg, seed)
                print(f"   {method:10s} overall={res['overall_acc']:.4f} "
                      f"hiSNR={res['high_snr_acc']:.4f}")
                for s, a in res["by_snr"].items():
                    long_rows.append({"het": het, "method": method,
                                      "seed": seed, "snr": s, "acc": a})

    long_csv = os.path.join(args.out, f"sweep_long_{args.sweep_dim}.csv")
    write_csv(long_csv, long_rows, ["het", "method", "seed", "snr", "acc"])
    print(f"\n[sweep] wrote {long_csv}")

    adv_rows, grid, snrs = _advantage(long_rows, het_values, primary, baselines,
                                      args.advantage_threshold)
    adv_csv = os.path.join(args.out, f"sweep_advantage_{args.sweep_dim}.csv")
    write_csv(adv_csv, adv_rows,
              ["het", "snr", f"{primary}_acc", "best_baseline",
               "best_baseline_acc", "gap", "primary_leads"])
    print(f"[sweep] wrote {adv_csv}")

    _print_region(adv_rows, primary, args)
    plot_advantage_heatmap(grid, het_values, snrs, primary, args.sweep_dim, args.out)
    return adv_rows


def _advantage(long_rows, het_values, primary, baselines, threshold):
    acc = defaultdict(list)
    for r in long_rows:
        acc[(r["het"], r["method"], r["snr"])].append(r["acc"])
    mean_acc = {k: float(np.mean(v)) for k, v in acc.items()}
    snrs = sorted(set(r["snr"] for r in long_rows))
    adv_rows = []
    grid = np.full((len(het_values), len(snrs)), np.nan)
    for i, het in enumerate(het_values):
        for j, s in enumerate(snrs):
            p_acc = mean_acc.get((het, primary, s), np.nan)
            base_vals = {b: mean_acc.get((het, b, s), np.nan) for b in baselines}
            base_vals = {b: v for b, v in base_vals.items() if not np.isnan(v)}
            if np.isnan(p_acc) or not base_vals:
                continue
            best_b = max(base_vals, key=base_vals.get)
            best_v = base_vals[best_b]
            gap = p_acc - best_v
            grid[i, j] = gap
            adv_rows.append({"het": het, "snr": s,
                             f"{primary}_acc": round(p_acc, 4),
                             "best_baseline": best_b,
                             "best_baseline_acc": round(best_v, 4),
                             "gap": round(gap, 4),
                             "primary_leads": int(gap > threshold)})
    return adv_rows, grid, snrs


def _print_region(adv_rows, primary, args):
    leads = [r for r in adv_rows if r["primary_leads"] == 1]
    total = len(adv_rows)
    print(f"\n=== Advantage region for {primary} "
          f"(gap > {args.advantage_threshold}) ===")
    print(f"{primary} leads in {len(leads)}/{total} grid cells "
          f"({100.0*len(leads)/max(1,total):.1f}%).")
    if leads:
        lead_hets = sorted(set(r["het"] for r in leads))
        lead_snrs = sorted(set(r["snr"] for r in leads))
        best = max(leads, key=lambda r: r["gap"])
        print(f"  conditions where {primary} leads: "
              f"{args.sweep_dim} in {lead_hets}, "
              f"SNR in [{min(lead_snrs)},{max(lead_snrs)}] dB")
        print(f"  largest margin: gap={best['gap']:.4f} at "
              f"{args.sweep_dim}={best['het']}, SNR={best['snr']} dB "
              f"(vs {best['best_baseline']})")
    else:
        print("  (no cell exceeds the threshold at this scale — expected on "
              "tiny/synthetic runs; rerun on RML2016a at scale.)")


def _cfg(args):
    return TrainConfig(rounds=args.rounds, local_epochs=args.local_epochs,
                       batch_size=args.batch_size, lr=args.lr,
                       lambda_adv=args.lambda_adv, grl_max=args.grl_max,
                       prox_mu=args.prox_mu, decorr_mu=args.decorr_mu,
                       num_workers=args.num_workers, pin_memory=args.pin_memory,
                       verbose=args.verbose)
