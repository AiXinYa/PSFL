# PSFL — Reviewer Response & Experiment Package (modular, CPU/GPU)

Supporting materials for the revision of the IEEE TIFS manuscript
*"Personalization Suppressed Federated Learning for Robust Recognition with
Heterogeneous Data."*

## Layout
```
psfl_project/
├── PROJECT_OVERVIEW.md       <- you are here
├── rebuttal/
│   └── PSFL_Response_to_Reviewers.docx    point-by-point response (R1/R2/R3)
└── code/
    ├── run.py                thin CLI entry point
    ├── setup.py              pip-installable package
    ├── requirements.txt
    ├── README.md             full usage guide (CPU & GPU)
    └── psfl/                 modular library
        ├── device.py         CPU/CUDA selection (single source of truth)
        ├── config.py         TrainConfig + registries
        ├── losses.py, evaluation.py, reporting.py
        ├── models/           grl, networks, combined model
        ├── data/             loaders, partition
        ├── federated/        aggregation, local_train, trainer
        └── experiments/      dirichlet (R3-2), ablation (R3-3), sweep
```

## What changed from the single-file version
- **Refactored into a cohesive package**: each module has one responsibility
  (models / data / federated / experiments / reporting / device), with clean
  imports and no cross-cutting globals. `run.py` is now a thin CLI that only
  parses args, configures the device, and dispatches.
- **GPU support added**: `--device {auto,cpu,cuda}`. `auto` uses CUDA when
  available. All tensors/models route through `psfl.device`, so the same code
  runs on CPU or GPU. On CUDA, pin-memory and DataLoader workers auto-enable.
- **Pip-installable**: `pip install -e code/` exposes the `psfl` package.

## Quick start
```bash
cd code
# CPU:
pip install torch --index-url https://download.pytorch.org/whl/cpu
# or GPU (match your CUDA): 
# pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

python run.py --quick                       # pipeline check (synthetic)
python run.py --experiment dirichlet --device auto --data ./RML2016.10a_dict.pkl ...
```

See `code/README.md` for full commands, the three experiment modes
(R3-2 Dirichlet / R3-3 ablation / condition sweep), and scaling guidance.

## Honesty notes (unchanged, still important)
- Synthetic / `--quick` numbers are pipeline checks, not scientific results;
  real conclusions need RML2016a at scale.
- Baselines are faithful but compact reimplementations (FedPAC simplified);
  tune them fairly and disclose simplifications.
- Manuscript-unspecified architecture details use standard choices — verify
  against your own implementation before quoting numbers.
- The condition sweep is for locating and honestly bounding PSFL's advantage
  region, not for asserting uniform superiority.
