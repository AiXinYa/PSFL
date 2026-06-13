"""R3-3: ablation isolating the adversarial mechanism."""

import os

from ..config import TrainConfig
from ..federated import run_ablation_config
from ..reporting import write_csv, summarize, plot_ablation
from .common import load_and_split, build_partition


def run(args):
    train_split, test_split, mods = load_and_split(args)
    num_classes = len(mods)
    cfg = _cfg(args)
    rows = []
    for seed in args.seeds:
        parts = build_partition(train_split, args, args.ablation_alpha, seed)
        for mode in args.configs:
            print(f"\n[Ablation] config={mode} seed={seed}")
            res = run_ablation_config(mode, train_split, test_split, parts,
                                      num_classes, args.clients, cfg, seed)
            print(f"   {mode:8s} overall={res['overall_acc']:.4f} "
                  f"hiSNR={res['high_snr_acc']:.4f} F1={res['avg_f1']:.4f}")
            rows.append({"config": mode, "seed": seed,
                         "overall_acc": res["overall_acc"],
                         "high_snr_acc": res["high_snr_acc"],
                         "avg_f1": res["avg_f1"]})
    p = os.path.join(args.out, "r33_ablation_results.csv")
    write_csv(p, rows, ["config", "seed", "overall_acc", "high_snr_acc", "avg_f1"])
    print(f"\n[Ablation] wrote {p}")
    summarize(rows, ("config",), ("overall_acc", "high_snr_acc", "avg_f1"))
    plot_ablation(rows, args.out)
    return rows


def _cfg(args):
    return TrainConfig(rounds=args.rounds, local_epochs=args.local_epochs,
                       batch_size=args.batch_size, lr=args.lr,
                       lambda_adv=args.lambda_adv, grl_max=args.grl_max,
                       prox_mu=args.prox_mu, decorr_mu=args.decorr_mu,
                       num_workers=args.num_workers, pin_memory=args.pin_memory,
                       verbose=args.verbose)
