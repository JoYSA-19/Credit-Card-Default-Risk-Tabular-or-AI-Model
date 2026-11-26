# Can a Pretrained Tabular Foundation Model Reliably Estimate Credit-Card Default Risk?

CMPT 983 G500 Course Project evaluating **TabPFN v2** (a pretrained tabular foundation model using in-context learning) against **Logistic Regression**, **MLP** (Yeh & Lien, 2009), and **XGBoost** on the **UCI Default of Credit Card Clients** dataset, focusing on both **discrimination** and **probability calibration** for financial risk management.

---

## Research Questions

1. **Performance:** Can TabPFN v2 outperform traditional Logistic Regression, a neural network baseline (MLP), and a strong gradient-boosted decision tree model (XGBoost) in credit-default prediction?
2. **Calibration:** Does TabPFN v2's pretrained in-context approach produce better-calibrated default probabilities without task-specific weight updates?
3. **Risk Stratification:** Are models equally reliable across borrower repayment histories—particularly borrowers with recent delinquencies vs. non-delinquent borrowers—and what are the implications for Expected Loss ($EL = PD \times LGD \times EAD$)?

---

## Course Alignment: Tabular Foundation Models vs. Finance LLMs

- Course modules cover foundation models, transfer learning, in-context learning vs. fine-tuning, and finance-specific LLMs such as **FinGPT** and **FinBERT**.
- Finance LLMs are specialized for **unstructured financial text** (news, filings, sentiment). Because the UCI dataset consists strictly of structured numeric and categorical borrower records, converting rows into text prompts would not add financial information and would confound the controlled comparison.
- **TabPFN v2** is a **tabular foundation model (not an LLM)** pretrained on synthetic tabular distributions. Comparing it against LR, MLP, and XGBoost tests the core course principle—whether large-scale pretraining + in-context learning transfers effectively to a specialized financial prediction task when matched to the **structured tabular data modality**.

---

## Team Roles

| Member | Primary Ownership | Key Directories / Outputs |
| :--- | :--- | :--- |
| **Jiayi Guan** | Data Engineering & Benchmark Setup | `src/data/`, `data/processed/` (`cleaned.parquet`, `splits.json`) |
| **Max Zhao** | Model Integration & Baseline Training (GPU) | `src/models/`, `results/predictions/` (LR, MLP, XGBoost, TabPFN v2) |
| **Jonathan Yang** | Evaluation, Risk Stratification & Visualizations | `src/evaluation/`, `src/viz/`, `results/metrics/`, `results/figures/` |
| **All Members** | Result interpretation, Tabular FM vs. LLM analysis, slides & presentation | `EXPERIMENTS.md`, final deck |

---

## Quickstart Setup

Requires **Python 3.10+**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### GPU & TabPFN v2 Note (Max's Environment)

- On CUDA machines, install the CUDA-matched `torch` wheel before or alongside `requirements.txt`.
- Ensure network/HuggingFace access is configured so `tabpfn` can download the pretrained TabPFN v2 checkpoint on first run.
- All experiment defaults (splits, seeds, preprocessing rules, subgroup definitions, and EL parameters) are centralized in [`configs/experiments.yaml`](configs/experiments.yaml).

---

## Repository Layout

```text
Credit-Card-Default-Risk-Tabular-or-AI-Model/
├── README.md                  # Project overview, setup, team roles
├── PLAN.md                    # Roadmap, teammate handoff contracts, experiment matrix
├── DECISIONS.md               # Methodological & data decision log (DEC-001..DEC-010)
├── EXPERIMENTS.md             # Standardized run log & results tables
├── requirements.txt           # Python dependencies
├── configs/
│   └── experiments.yaml       # Single source of truth for splits, models, and eval config
├── data/
│   ├── raw/                   # Raw UCI download (gitignored)
│   └── processed/             # Cleaned parquet + frozen split indices (gitignored)
├── src/
│   ├── data/                  # Ingestion, cleaning, stratified split generation
│   ├── models/                # LR, MLP, XGBoost, TabPFN v2 runners & CLI
│   ├── evaluation/            # Discrimination, calibration, Platt/Isotonic, subgroups, EL
│   └── viz/                   # Reliability diagrams, learning curves, subgroup plots
└── results/
    ├── predictions/           # Per-run val/test probability parquets & metadata (gitignored)
    ├── metrics/               # Aggregated CSV/JSON metric tables (tracked)
    └── figures/               # Publication-ready PNG/PDF charts for slides (tracked)
```

---

## Key Project Documents

- [`PLAN.md`](PLAN.md) — Weekly schedule, data/prediction contracts, experiment matrix, and task checklist.
- [`DECISIONS.md`](DECISIONS.md) — Locked-in choices on baselines, LLM vs. TabPFN framing, UCI code cleanup, splits, calibration, and EL calculation.
- [`EXPERIMENTS.md`](EXPERIMENTS.md) — Experiment naming scheme and live results tables.
