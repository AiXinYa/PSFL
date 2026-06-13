# PSFL — Reviewer Response & Experiment Package

Supporting materials for the revision of the IEEE TIFS manuscript
*"Personalization Suppressed Federated Learning for Robust Recognition with
Heterogeneous Data."*

This package bundles (a) the point-by-point reviewer response and (b) a
CPU-runnable PyTorch codebase implementing the new experiments the reviewers
asked for.

## Layout

```
psfl_project/
├── PROJECT_OVERVIEW.md          <- you are here
├── rebuttal/
│   └── PSFL_Response_to_Reviewers.docx   point-by-point response (R1/R2/R3)
├── code/
│   ├── run.py                   single-file experiment script (CPU)
│   ├── requirements.txt         dependencies
│   └── README.md                full usage guide
└── results_example/             sample outputs from a tiny synthetic run
    ├── sweep_advantage_alpha.csv
    ├── sweep_advantage_heatmap_alpha.png
    └── sweep_long_alpha.csv
```

## What's inside

### 1. Rebuttal (`rebuttal/`)
A complete, editable point-by-point response letter addressing all three
reviewers, including the mechanistic FedDecorr/FedPAC comparison (R2-1), the
two-client-vs-large-M argument (R3-1), the Dirichlet experiment plan (R3-2),
the adversarial-mechanism ablation (R3-3), the Eq. (6) correction (R3-4), and
the added citations (Qiao et al. TNSE; Zhang et al. CFSL).

### 2. Code (`code/`)
A single file, `run.py`, with three experiment modes. CPU-only; no GPU needed.

- **`--experiment dirichlet`** — R3-2. Dir(alpha) partitioning compared across
  the full Fig. 8 baseline set (FL, FedeAMC, FedProx, FedBN, FedDecorr, FedPAC,
  PSFL, PSFL-BCE). Partition by class label (LDS) or binned SNR (FDS). Emits
  Acc-vs-SNR curves, an alpha-vs-Acc summary, and a paper-ready wide CSV table.

- **`--experiment ablation`** — R3-3. Four configs (fedavg / no_disc / no_grl /
  psfl) isolating the adversarial mechanism; the `no_grl` vs `psfl` contrast
  controls for capacity.

- **`--experiment sweep`** — condition sweep + advantage-region analysis. Sweeps
  a heterogeneity axis (classes-per-client C, or Dirichlet alpha) × SNR, and for
  each cell computes PSFL's accuracy gap over the best baseline. Produces a
  red/blue heatmap (red = PSFL leads), an advantage CSV, and a printed summary
  of the conditions under which PSFL is the top method. This is the tool for
  identifying and honestly delimiting PSFL's region of superiority.

See `code/README.md` for full commands, the CPU scaling ladder, and the
hyperparameters for each baseline.

## Quick start
```bash
cd code
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python run.py --quick                       # ~2 min pipeline check (synthetic)
python run.py --quick --experiment sweep    # ~1 min advantage-analysis demo
```

## Important honesty notes (read before using results)
- The numbers in `results_example/` and from any `--quick`/`--synthetic` run are
  **pipeline checks only**, not scientific results. Synthetic toy data has no
  real "personalized" feature for the adversarial branch to suppress, so PSFL's
  measured advantage there is not meaningful. Real conclusions require the
  RML2016a dataset run at sufficient scale and rounds.
- Several baselines are faithful but **compact reimplementations** on a shared
  backbone (FedPAC in particular is a simplified variant). Tune each baseline's
  hyperparameters fairly and state simplifications in the rebuttal; a margin that
  only appears against under-tuned baselines will not survive review.
- Details not specified in the manuscript (conv padding, pooling geometry,
  feature normalization, GRL ramp) were filled with standard choices. Verify
  against your own implementation before quoting any number.
- The condition sweep is meant to *locate and bound* PSFL's advantage region
  (e.g. high heterogeneity + high SNR), then report that boundary candidly —
  including where methods are comparable — rather than to claim uniform
  superiority.
```
