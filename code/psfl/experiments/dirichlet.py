"""R3-2: Dirichlet Dir(alpha) study across the full Fig. 8 baseline set."""

import os

import numpy as np

from ..config import TrainConfig
from ..federated import run_method
from ..reporting import (write_csv, write_paper_table, summarize,
                         plot_acc_vs_snr, plot_alpha_vs_acc)
from .common import load_and_split, build_partition


def run(args):
    train_split, test_split, mods = load_and_split(args)
    num_classes = len(mods)
    cfg = _cfg(args)
    summary_rows, curve_rows = [], []

    for alpha in args.alphas:
        for seed in args.seeds:
            parts = build_partition(train_split, args, alpha, seed)
            ss = [len(p) for p in parts]
            print(f"\n[Dir] alpha={alpha} by={args.partition_by} seed={seed} "
                  f"sizes(min/mean/max)={min(ss)}/{int(np.mean(ss))}/{max(ss)}")
            for method in args.methods:
                res = run_method(method, train_split, test_split, parts,
                                 num_classes, args.clients, cfg, seed)
                print(f"   {method:10s} overall={res['overall_acc']:.4f} "
                      f"hiSNR={res['high_snr_acc']:.4f} F1={res['avg_f1']:.4f}")
                summary_rows.append({"alpha": alpha, "method": method,
                                     "seed": seed,
                                     "overall_acc": res["overall_acc"],
                                     "high_snr_acc": res["high_snr_acc"],
                                     "avg_f1": res["avg_f1"]})
                for s, a in res["by_snr"].items():
                    curve_rows.append({"alpha": alpha, "method": method,
                                       "seed": seed, "snr": s, "acc": a})

    sp = os.path.join(args.out, f"r32_dirichlet_summary_{args.partition_by}.csv")
    cp = os.path.join(args.out, f"r32_dirichlet_curve_{args.partition_by}.csv")
    write_csv(sp, summary_rows, ["alpha", "method", "seed",
                                 "overall_acc", "high_snr_acc", "avg_f1"])
    write_csv(cp, curve_rows, ["alpha", "method", "seed", "snr", "acc"])
    print(f"\n[Dir] wrote {sp}\n[Dir] wrote {cp}")
    write_paper_table(summary_rows, args.out, args.partition_by)
    summarize(summary_rows, ("alpha", "method"),
              ("overall_acc", "high_snr_acc", "avg_f1"))
    plot_acc_vs_snr(curve_rows, args.alphas, args.methods, args.out,
                    args.partition_by)
    plot_alpha_vs_acc(summary_rows, args.alphas, args.methods, args.out,
                      args.partition_by)
    return summary_rows


def _cfg(args):
    return TrainConfig(rounds=args.rounds, local_epochs=args.local_epochs,
                       batch_size=args.batch_size, lr=args.lr,
                       lambda_adv=args.lambda_adv, grl_max=args.grl_max,
                       prox_mu=args.prox_mu, decorr_mu=args.decorr_mu,
                       num_workers=args.num_workers, pin_memory=args.pin_memory,
                       verbose=args.verbose)
