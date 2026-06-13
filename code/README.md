# PSFL Experiments — modular package (CPU / GPU)

Refactored, high-cohesion / low-coupling implementation of the reviewer-requested
experiments for *"Personalization Suppressed Federated Learning for Robust
Recognition with Heterogeneous Data"* (IEEE TIFS). Runs on **CPU or GPU**.

## Package layout

```
run.py                       thin CLI entry point (arg parsing + dispatch only)
psfl/
├── __init__.py
├── device.py                CPU/CUDA selection — single source of truth
├── config.py                TrainConfig dataclass, method registries, set_seed
├── losses.py                balanced CE weights, feature-decorrelation loss
├── evaluation.py            accuracy-by-SNR, macro-F1, high-SNR accuracy
├── reporting.py             CSV writers, console summaries, all plots
├── models/
│   ├── grl.py               gradient reversal layer
│   ├── networks.py          FeatureExtractor / TaskNetwork / DistributionNetwork
│   └── psfl_model.py        combined model (F + T + optional D)
├── data/
│   ├── loaders.py           RML2016a + synthetic loaders, normalize, split
│   └── partition.py         Dirichlet, SNR-bin, shard-by-C partitioning
├── federated/
│   ├── aggregation.py       FedAvg / FedBN / FedPAC aggregation, GRL schedule
│   ├── local_train.py       per-method local update + ablation local update
│   └── trainer.py           full federated run for a method / ablation config
└── experiments/
    ├── common.py            shared data-prep + partition builders
    ├── dirichlet.py         R3-2 driver
    ├── ablation.py          R3-3 driver
    └── sweep.py             condition sweep + advantage-region analysis
```

Each module has one responsibility; cross-module use goes through clean
imports (e.g. every device decision flows through `psfl.device`, so no module
hard-codes CPU/GPU).

## Install

CPU:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

GPU (CUDA 12.1 example — pick the build matching your driver):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Device selection
- `--device auto` (default): use CUDA if available, else CPU.
- `--device cpu`: force CPU (`--cpu_threads N` to cap threads).
- `--device cuda`: force GPU; errors clearly if no CUDA is present.

On CUDA the CLI auto-enables `--pin_memory` and sets `--num_workers 2` (override
either explicitly). The model, batches, and class-weight tensors all move to the
selected device automatically.

## Quick start
```bash
python run.py --quick                       # ~1-2 min synthetic pipeline check
python run.py --quick --experiment ablation
python run.py --quick --experiment sweep --sweep_dim C
```
**Do not interpret accuracy from `--quick`/synthetic runs** — they only verify
the pipeline. Real conclusions require RML2016a at sufficient scale/rounds.

## Experiments

### R3-2 — Dirichlet study (full Fig. 8 baselines)
```bash
python run.py --experiment dirichlet --device auto \
    --data ./RML2016.10a_dict.pkl \
    --methods FL FedeAMC FedProx FedBN FedDecorr FedPAC PSFL PSFL-BCE \
    --alphas 0.1 0.5 1.0 --partition_by label \
    --clients 10 --rounds 30 --seeds 0 1 2 --out ./psfl_out --verbose
```
`--partition_by label` (LDS, Fig. 8) or `snr` (FDS). Outputs Acc-vs-SNR curves,
an alpha-vs-Acc summary, and a paper-ready wide CSV table.

### R3-3 — Adversarial-mechanism ablation
```bash
python run.py --experiment ablation \
    --configs fedavg no_disc no_grl psfl \
    --clients 10 --rounds 30 --ablation_alpha 0.1 --seeds 0 1 2
```
Key contrast `no_grl` vs `psfl`: identical parameters, only the gradient
reversal differs — isolates the adversarial mechanism from capacity.

### Condition sweep + advantage region
```bash
python run.py --experiment sweep --sweep_dim C --sweep_values 3 5 7 9 11 \
    --methods FL FedeAMC FedProx FedBN FedDecorr FedPAC PSFL PSFL-BCE \
    --primary_method PSFL --advantage_threshold 0.0 \
    --clients 10 --rounds 30 --seeds 0 1 2
```
Outputs a (PSFL − best baseline) heatmap (red = PSFL leads), an advantage CSV,
and a printed summary of the conditions under which PSFL is the top method.

## Scaling (CPU vs GPU)
| stage  | flags | note |
|--------|-------|------|
| smoke  | `--quick` | synthetic |
| small  | `--clients 10 --rounds 30 --max_per_class_snr 200` | CPU OK |
| paper  | `--clients 50 --rounds 150` | use `--device cuda` |

Mapping: paper "epochs" ≈ `--rounds` × `--local_epochs`; LR base for first 1/3
of rounds then /10 (use `--lr 0.001` to match the paper). GRL ramps 0→`--grl_max`.

## Honesty notes
- Synthetic numbers are pipeline checks, not results.
- Baselines are faithful but compact reimplementations on a shared backbone;
  FedPAC is a simplified variant. Tune each baseline fairly and state
  simplifications in the rebuttal.
- Manuscript-unspecified details (padding, pooling, normalization, GRL ramp)
  use standard choices — verify against your own implementation.
- The sweep is for locating and honestly bounding PSFL's advantage region, not
  for claiming uniform superiority.
