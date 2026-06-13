# PSFL Experiments (CPU) — R3-2 Dirichlet (full baselines) & R3-3 Ablation

Single-file PyTorch code (`run.py`) implementing the two reviewer-requested
experiments for the manuscript *"Personalization Suppressed Federated Learning
for Robust Recognition with Heterogeneous Data"* (IEEE TIFS). CPU-only.

## Files
- `run.py` — everything.
- `requirements.txt` — dependencies.
- `README.md` — this file.

## Install
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 0. Verify it runs (synthetic, ~2 min)
```bash
python run.py --quick
```
Uses **synthetic** IQ data only to prove the pipeline works.
**Do not interpret accuracy from `--quick` or any synthetic run** — toy
sinusoids have no real "personalized" feature for the adversarial branch to
suppress, so PSFL can look no better (or worse) than FL there. Real
conclusions require RML2016a at sufficient scale/rounds.

---

## R3-2 — Dirichlet Dir(alpha) study with the FULL Fig. 8 baseline set

Eight methods, all sharing the same F/T backbone for a fair comparison:

| method     | what it does | source |
|------------|--------------|--------|
| `FL`       | standard FedAvg, task CE | McMahan et al. |
| `FedeAMC`  | FedAvg + balanced CE (inverse-frequency class weights) | Wang et al. |
| `FedProx`  | FedAvg + proximal term `mu/2‖w−w_global‖²` (`--prox_mu`) | Li et al. |
| `FedBN`    | FedAvg but BatchNorm params/buffers kept **local** (not aggregated) | Li et al. |
| `FedDecorr`| FedAvg + feature-decorrelation regularizer (`--decorr_mu`) | Shi et al., ICLR'23 |
| `FedPAC`   | shared extractor aggregated globally; **per-client classifier head kept local** (simplified) | Xu et al., ICLR'23 |
| `PSFL`     | full adversarial personalization suppression (GRL) | this paper |
| `PSFL-BCE` | PSFL with the task loss swapped to FedeAMC's balanced CE | this paper |

```bash
python run.py --experiment dirichlet \
    --data ./RML2016.10a_dict.pkl \
    --methods FL FedeAMC FedProx FedBN FedDecorr FedPAC PSFL PSFL-BCE \
    --alphas 0.1 0.5 1.0 \
    --partition_by label \
    --clients 10 --rounds 30 --local_epochs 1 \
    --seeds 0 1 2 --out ./psfl_out --verbose
```

### Partition dimension (`--partition_by`)
- `label` — Dir(alpha) over **modulation class** → label distribution shift (LDS), matches paper Fig. 8.
- `snr`   — Dir(alpha) over **binned SNR** (`--snr_bins`, default 8) → feature/environment shift (FDS). Use this to show the conclusion also holds under SNR heterogeneity.

### Outputs (both figure types + paper-ready CSVs)
- `r32_acc_vs_snr_<dim>_alpha<a>.png` — Accuracy-vs-SNR curve per alpha (one line per method; aligns with Fig. 8/9).
- `r32_alpha_vs_acc_<dim>.png` — high-SNR accuracy vs alpha (one line per method; shows PSFL's margin grows as alpha shrinks).
- `r32_dirichlet_summary_<dim>.csv` — per-(alpha, method, seed) overall acc, high-SNR acc, macro-F1.
- `r32_dirichlet_curve_<dim>.csv` — per-(alpha, method, seed, SNR) accuracy, for custom plotting.
- `r32_paper_table_<dim>.csv` — **wide table**: rows = method, cols = alpha (mean & std of high-SNR acc over seeds). Drop-in for a rebuttal table.

Expected qualitative result on real data: PSFL / PSFL-BCE lead the baselines,
with the largest margin at `alpha=0.1` (most skewed) and convergence of all
methods toward `alpha=1.0`.

---

## R3-3 — Adversarial-mechanism ablation

Four configurations, identical backbone/budget:

| config    | distribution net | GRL (adversarial) | isolates |
|-----------|-------------------|-------------------|----------|
| `fedavg`  | none              | n/a               | plain baseline |
| `no_disc` | none              | n/a               | == fedavg backbone (sanity) |
| `no_grl`  | present, trained  | **off (coeff=0)** | same params as PSFL, no adversarial signal → *capacity* control |
| `psfl`    | present, trained  | **on**            | full method |

Key contrast: **`no_grl` vs `psfl`** — identical parameter count; only the
gradient reversal differs. If `psfl > no_grl`, the gain is from the adversarial
mechanism, not extra capacity.

```bash
python run.py --experiment ablation \
    --data ./RML2016.10a_dict.pkl \
    --configs fedavg no_disc no_grl psfl \
    --clients 10 --rounds 30 --ablation_alpha 0.1 \
    --partition_by label --seeds 0 1 2 --out ./psfl_out --verbose
```
Outputs: `r33_ablation_results.csv` + `r33_ablation.png`.

---

## Condition sweep + advantage-region analysis

Find and *delimit* the conditions under which PSFL is the best method, rather
than asserting it. Sweeps a heterogeneity axis × SNR grid, and for every cell
computes the accuracy gap between PSFL and the **best** baseline at that cell.

```bash
# sweep classes-per-client C (label heterogeneity knob)
python run.py --experiment sweep \
    --data ./RML2016.10a_dict.pkl \
    --sweep_dim C --sweep_values 3 5 7 9 11 \
    --methods FL FedeAMC FedProx FedBN FedDecorr FedPAC PSFL PSFL-BCE \
    --primary_method PSFL --advantage_threshold 0.0 \
    --clients 10 --rounds 30 --seeds 0 1 2 --out ./psfl_out --verbose

# or sweep Dirichlet alpha
python run.py --experiment sweep --sweep_dim alpha --sweep_values 0.05 0.1 0.5 1.0 ...
```

Knobs:
- `--sweep_dim {C, alpha}` — heterogeneity axis. `C` = classes-per-client (shard partition, smaller = more heterogeneous); `alpha` = Dirichlet.
- `--sweep_values` — grid points (ints for `C`, floats for `alpha`).
- `--primary_method` — the method analyzed (default `PSFL`).
- `--advantage_threshold` — minimum gap over the best baseline to count a cell as a "lead" (e.g. `0.01` for a 1-point margin).

Outputs:
- `sweep_long_<dim>.csv` — per (condition, method, SNR, seed) accuracy.
- `sweep_advantage_<dim>.csv` — per cell: PSFL acc, best baseline + its acc, gap, and `psfl_leads` flag.
- `sweep_advantage_heatmap_<dim>.png` — heatmap of (PSFL − best baseline) over the condition × SNR grid; **red = PSFL leads**.
- printed summary: the fraction of cells PSFL leads, the condition ranges where it leads, and the single largest margin and where it occurs.

This is the honest way to support a claim like *"under high heterogeneity
(small C / small alpha) and high SNR, PSFL achieves the best accuracy"*: the
heatmap and CSV show exactly where the claim holds. Use it to choose which
operating points to foreground in the paper/rebuttal, and report the boundary
candidly (e.g. that at very low SNR all methods are comparable).

---

## Scaling toward the paper's setting (CPU)
The paper uses M up to 100, 150 epochs, full 220k samples — heavy on CPU.
Ladder:

| stage  | flags | rough CPU cost |
|--------|-------|----------------|
| smoke  | `--quick` | ~2 min |
| small  | `--clients 10 --rounds 30 --max_per_class_snr 200` | tens of min |
| medium | `--clients 25 --rounds 80` (full data) | hours |
| paper  | `--clients 50 --rounds 150` | many hours (prefer GPU: set `DEVICE='cuda'`) |

Mapping notes:
- "epochs" in the paper ≈ `--rounds` × `--local_epochs`. For 150 epochs with 1 local epoch, use `--rounds 150`.
- LR schedule mirrors the paper (base `--lr` for first 1/3 of rounds, then /10). Use `--lr 0.001` to match exactly.
- GRL coefficient ramps 0→`--grl_max` (DANN-style). `--lambda_adv` weights the distribution loss (paper's lambda).
- `--max_per_class_snr N` subsamples per (modulation, SNR) cell to keep CPU runs tractable; drop it for final numbers.

Baseline hyperparameters you may want to tune for the rebuttal:
`--prox_mu` (FedProx, default 0.01), `--decorr_mu` (FedDecorr, default 0.1),
`--lambda_adv` (PSFL adversarial weight, default 1.0).

---

## Honest caveats
- Details not stated in the manuscript (exact conv padding, AvgPool geometry,
  feature normalization, GRL ramp schedule) were filled with standard choices.
  **Verify against your own implementation before quoting numbers.**
- `FedPAC` here is a **simplified** version (global feature extractor +
  per-client classifier head); the full method adds classifier collaboration.
  Stated as simplified in the rebuttal is advisable, or replace with your own.
- `FedeAMC`/`FedDecorr`/`FedProx`/`FedBN` are faithful but compact
  reimplementations on the shared backbone, not the authors' original code.
- The synthetic generator is a pipeline check only, **not** a stand-in for RML2016a.
- This covers the **AMC/LDS** task (R3-2 + core of R3-3). For the SD/FDS task
  (Pd/Pf, ROC-AUC, noise "absent" class), tell me how you build the SD data and
  I'll extend the same file.
