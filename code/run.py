#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PSFL experiments — thin CLI entry point.

Parses arguments, configures the device (CPU/GPU), and dispatches to one of the
experiment modules. All logic lives in the `psfl` package.

Examples
--------
Quick pipeline check (synthetic, auto device):
    python run.py --quick

R3-2 Dirichlet study with the full baseline set, forcing GPU:
    python run.py --experiment dirichlet --device cuda \
        --data ./RML2016.10a_dict.pkl \
        --methods FL FedeAMC FedProx FedBN FedDecorr FedPAC PSFL PSFL-BCE \
        --alphas 0.1 0.5 1.0 --partition_by label \
        --clients 10 --rounds 30 --seeds 0 1 2 --out ./psfl_out --verbose

R3-3 ablation:
    python run.py --experiment ablation --configs fedavg no_disc no_grl psfl ...

Condition sweep + advantage analysis:
    python run.py --experiment sweep --sweep_dim C --sweep_values 3 5 7 9 11 ...
"""

import argparse
import os
import time

from psfl import configure_device, device_summary
from psfl.config import ALL_METHODS, ABLATION_CONFIGS
from psfl.experiments import dirichlet, ablation, sweep


def parse_args():
    ap = argparse.ArgumentParser(
        description="PSFL experiments: R3-2 Dirichlet, R3-3 ablation, "
                    "condition sweep. CPU/GPU.")
    ap.add_argument("--experiment",
                    choices=["dirichlet", "ablation", "sweep", "both"],
                    default="dirichlet")

    # device
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto = use CUDA if available, else CPU")
    ap.add_argument("--cpu_threads", type=int, default=None,
                    help="cap intra-op threads when on CPU")

    # data
    ap.add_argument("--data", default="./RML2016.10a_dict.pkl")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="./psfl_out")
    ap.add_argument("--max_per_class_snr", type=int, default=None)
    ap.add_argument("--syn_per_class", type=int, default=600)

    # method / partition
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS,
                    choices=ALL_METHODS)
    ap.add_argument("--partition_by", choices=["label", "snr"], default="label",
                    help="label => LDS (Fig.8); snr => FDS heterogeneity")
    ap.add_argument("--snr_bins", type=int, default=8)

    # federated / training
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--lambda_adv", type=float, default=1.0)
    ap.add_argument("--grl_max", type=float, default=1.0)
    ap.add_argument("--prox_mu", type=float, default=0.01, help="FedProx mu")
    ap.add_argument("--decorr_mu", type=float, default=0.1, help="FedDecorr weight")
    ap.add_argument("--num_workers", type=int, default=0,
                    help="DataLoader workers (try 2-4 on GPU)")
    ap.add_argument("--pin_memory", action="store_true",
                    help="pin host memory (recommended with --device cuda)")

    # R3-2
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    ap.add_argument("--min_client_size", type=int, default=10)

    # R3-3
    ap.add_argument("--configs", nargs="+", default=ABLATION_CONFIGS,
                    choices=ABLATION_CONFIGS)
    ap.add_argument("--ablation_alpha", type=float, default=0.1)

    # sweep
    ap.add_argument("--sweep_dim", choices=["alpha", "C"], default="alpha")
    ap.add_argument("--sweep_values", type=float, nargs="+", default=None)
    ap.add_argument("--primary_method", default="PSFL", choices=ALL_METHODS)
    ap.add_argument("--advantage_threshold", type=float, default=0.0)

    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args()


def apply_quick(args):
    args.synthetic = True
    args.clients = 5
    args.rounds = 6
    args.seeds = [0]
    args.alphas = [0.1, 1.0]
    args.methods = ["FL", "FedProx", "FedBN", "PSFL"]
    args.configs = ["fedavg", "no_grl", "psfl"]
    args.syn_per_class = 220
    args.verbose = True
    if args.experiment == "sweep" and args.sweep_values is None:
        args.sweep_values = [3, 7, 11] if args.sweep_dim == "C" else [0.1, 1.0]
    print("[quick] tiny synthetic smoke test.")


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.quick:
        apply_quick(args)

    # auto-enable pin_memory on CUDA unless explicitly off
    configure_device(args.device, cpu_threads=args.cpu_threads)
    from psfl import get_device
    if get_device().type == "cuda" and not args.pin_memory:
        args.pin_memory = True
        if args.num_workers == 0:
            args.num_workers = 2

    if args.sweep_values is not None and args.sweep_dim == "C":
        args.sweep_values = [int(v) for v in args.sweep_values]

    print(f"[env] {device_summary()}")
    t0 = time.time()

    if args.experiment in ("dirichlet", "both"):
        print("\n###### R3-2: Dirichlet partitioning (full baselines) ######")
        dirichlet.run(args)
    if args.experiment in ("ablation", "both"):
        print("\n###### R3-3: adversarial-mechanism ablation ######")
        ablation.run(args)
    if args.experiment == "sweep":
        print("\n###### Condition sweep + advantage-region analysis ######")
        sweep.run(args)

    print(f"\n[done] wall {time.time()-t0:.1f}s  outputs in {args.out}/")


if __name__ == "__main__":
    main()
