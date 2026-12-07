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

Requires **Python 3.10+**. Run from the repository root. Install all project and test dependencies once from `requirements.txt`; subsequent steps use the same environment.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

**Linux (Bash):**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The commands below call the virtual environment's Python directly, so activation is optional.

### GPU & TabPFN v2 Note (Max's Environment)

- On CUDA machines, install the CUDA-matched `torch` wheel before or alongside `requirements.txt`.
- The training runner explicitly selects the [TabPFN v2 classifier checkpoint](https://huggingface.co/Prior-Labs/TabPFN-v2-clf). It downloads the checkpoint on first use and scores evaluation rows in batches of up to 1,024.
- All experiment defaults (splits, seeds, preprocessing rules, subgroup definitions, and EL parameters) are centralized in [`configs/experiments.yaml`](configs/experiments.yaml).

### Data ingestion (Jiayi)

Ingestion downloads the original ZIP from [UCI dataset 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), preserves its Excel workbook, and checks the raw-data contract. After the one-time setup above, run from the repository root.

**Windows (PowerShell):**

```powershell
.venv/Scripts/python.exe -m src.data.ingest
.venv/Scripts/python.exe -m pytest tests/test_ingest.py -q
```

**Linux (Bash):**

```bash
.venv/bin/python -m src.data.ingest
.venv/bin/python -m pytest tests/test_ingest.py -q
```

The offline tests use synthetic inputs; the ingestion command validates the real workbook.

Successful ingestion creates these gitignored files under `data/raw/`:

- `uci_350_original.zip`: unchanged source download.
- `default of credit card clients.xls`: unchanged workbook from the ZIP.
- `ingestion_manifest.json`: acquisition source/time, dataset attribution, parser details, validation contract, and SHA-256 checksums. Written last to mark completion.
- `raw_profile.json`: shape, missing counts, class counts, category codes, numeric ranges, and duplicate counts.

Checks require 30,000 rows, the identifier plus 23 features and target, unique IDs, no missing/nonfinite values, binary labels containing both classes, and expected raw categorical domains. Parsing uses the descriptive second header row; no rows are reordered, dropped, encoded, or recoded. Negative bill balances are preserved. Duplicate predictor rows are reported and retained.

Rerunning the command verifies cached checksums and validates the workbook without network access or changing the snapshot. To ingest a previously downloaded original UCI ZIP offline:

**Windows (PowerShell):**

```powershell
.venv/Scripts/python.exe -m src.data.ingest --source "C:/path/to/uci-download.zip"
```

**Linux (Bash):**

```bash
.venv/bin/python -m src.data.ingest --source "/path/to/uci-download.zip"
```

Changed or incomplete cached artifacts cause an error rather than automatic replacement. Inspect those files first; use `--raw-dir data/raw/review_snapshot` for a separate acquisition if needed.

### Cleaning and frozen benchmark splits (Jiayi)

After ingestion, run:

**Windows (PowerShell):**

```powershell
.venv/Scripts/python.exe -m src.data.prepare
.venv/Scripts/python.exe -m pytest tests -q
```

**Linux (Bash):**

```bash
.venv/bin/python -m src.data.prepare
.venv/bin/python -m pytest tests -q
```

Preparation reads the workbook inside the preserved original ZIP and verifies both against the ingestion manifest. It leaves any separately opened or edited Excel copy untouched. It drops `ID`, assigns stable source-order `row_id` values `0..29999`, renames the target, recodes `EDUCATION` `{0,5,6}->4` and `MARRIAGE` `0->3`, and preserves all other values and all 30,000 rows. Every output column is `int64`. Encoding/scaling must still be fitted on training data inside each model run.

Outputs under `data/processed/` (tracked benchmark artifacts):

- `cleaned.parquet`: `row_id`, the 23 predictors, and `default_payment_next_month`.
- `splits.json`: `val_idx`, `test_idx`, `pool_idx`, `primary_train_idx`, `nested_train_idx` keyed by size strings, and `robustness_train_idx` keyed by seed strings. Metadata records the configuration, algorithm, and source/parquet checksums.
- `split_report.json`: row/class counts, default rates, overlap counts, and nesting checks for every partition and training subset.

The base-seed-42 partition contains 2,000 validation rows, 6,000 test rows, and a 22,000-row training pool. Training samples use only the pool. Learning-curve sizes are nested (`500 < 1000 < 2000 < 5000 < 10000 < 22000`); the 2,000-row nested sample and seed-42 robustness sample equal the primary sample. Robustness draws can overlap each other; every draw excludes validation and test.

Stratification uses independent per-class shuffles with NumPy's seeded generator and nearest-integer positive counts (half rounded up). Validation/test counts use the full-data rate; training counts use the pool rate. Exact identical class ratios are generally impossible with fixed integer split sizes: validation permits at most one borrower from the ideal class count, and the report shows actual rates. No rows are resampled or removed to force equality.

Rerunning verifies byte-identical artifacts. Existing changed or incomplete outputs are rejected; `--output-dir data/processed/another_snapshot` creates a separate set without replacing frozen splits. All index lists contain `row_id` values, not the original Excel IDs. Model code can load the primary training data with:

```python
import json
from pathlib import Path
import pandas as pd

data = pd.read_parquet("data/processed/cleaned.parquet").set_index("row_id")
splits = json.loads(Path("data/processed/splits.json").read_text())
train = data.loc[splits["primary_train_idx"]]
X_train = train.drop(columns="default_payment_next_month")
y_train = train["default_payment_next_month"]
```

### Use the fitted models on new data

**Built with PriorLabs-TabPFN**

The primary experiment (`exp1_primary_n2000_s42`) includes fitted Logistic Regression, MLP, XGBoost, and TabPFN v2 artifacts under `results/models/exp1_primary_n2000_s42/`. All use the frozen 2,000-row training split and seed 42. The [TabPFN v2 artifact](results/models/exp1_primary_n2000_s42/tabpfn_v2_model.joblib) repackages the fitted CUDA estimator for CPU and includes the pretrained weights and fitted training context. It uses Prior Labs' `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` under the [Prior Labs License](results/models/exp1_primary_n2000_s42/TabPFN-v2-LICENSE.txt).

Use Python 3.12. Install the dependencies for TabPFN v2 inference, then run the example from the repository root. CPU inference uses the bundled artifact and needs no Hugging Face token or checkpoint download.

```bash
python -m pip install tabpfn==10.3.0 torch==2.15.0 scikit-learn==1.9.1 joblib==1.6.0 PyYAML==6.0.4
```

For the three baseline models, use the following environment.

```bash
python -m pip install numpy==2.5.5 scipy==1.18.1 pandas==3.0.1 scikit-learn==1.9.1 joblib==1.6.0 xgboost==3.4.1 PyYAML==6.0.4
```

Provide a CSV containing the [23 UCI features](src/data/ingest.py), from `LIMIT_BAL` through `PAY_AMT6`. The helper selects them in training order and applies the category remapping from `configs/experiments.yaml`. The LR and MLP artifacts include their fitted scaling and one-hot encoding. XGBoost and TabPFN v2 use the cleaned integer features. Extra columns such as `ID` and the target are ignored.

```python
import pandas as pd
from src.models.predict import predict_default_probability

rows = pd.read_csv("new_customers.csv")
scores = predict_default_probability(rows, "tabpfn_v2")
rows.assign(prob_default_next_month=scores).to_csv("scored_customers.csv", index=False)
```

Each score is the raw predicted probability of default next month (class `1`), in input row order. Load joblib artifacts only from a trusted checkout.

### Model training and prediction runs (Max)

After the processed data artifacts exist, run models separately for an experiment:

**Windows (PowerShell):**

```powershell
.venv/Scripts/python.exe -m src.models.train --exp-id exp1_primary_n2000_s42 --model logistic_regression
.venv/Scripts/python.exe -m src.models.train --exp-id exp1_primary_n2000_s42 --model mlp
.venv/Scripts/python.exe -m src.models.train --exp-id exp1_primary_n2000_s42 --model xgboost
.venv/Scripts/python.exe -m src.models.train --exp-id exp1_primary_n2000_s42 --model tabpfn_v2 --device cuda
```

The runner selects CUDA when available and CPU otherwise. Use CUDA for the primary TabPFN v2 experiment because the package defaults to a 1,000-row CPU limit. The benchmark uses up to 10,000 training rows for TabPFN v2. On the primary experiment, MLP and XGBoost are tuned on validation AUROC. Later size and robustness runs reuse those hyperparameters.

Exp 2 uses `exp2_size_n<N>_s42` for each configured training size; Exp 3 uses `exp3_robust_n2000_s<SEED>` for each configured robustness seed. At `n_train=22000`, run only LR, MLP, and XGBoost.

Each run writes Contract 2 files under `results/predictions/<exp_id>/`:

- `<model>_val.parquet`
- `<model>_test.parquet`
- `<model>_metadata.json`

### Evaluation and visualization (Jonathan)

The repository includes the cleaned data, frozen splits, and saved validation and test predictions for all 47 planned model runs. You can evaluate all four models on CPU from a fresh clone using these commands at the repository root.

```bash
python -m pip install numpy pandas pyarrow scikit-learn pyyaml matplotlib seaborn
python -m src.evaluation.run_eval
python -m src.viz.plots
```

The input dataset is I-Cheng Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The processed copy normalizes the column names and the education and marital-status codes described in [DECISIONS.md](DECISIONS.md).

With the project virtual environment already set up, use the corresponding Python executable.

**Windows (PowerShell):**

```powershell
.venv/Scripts/python.exe -m src.evaluation.run_eval
.venv/Scripts/python.exe -m src.viz.plots
.venv/Scripts/python.exe -m pytest tests -q
```

**Linux / macOS (Bash):**

```bash
.venv/bin/python -m src.evaluation.run_eval
.venv/bin/python -m src.viz.plots
.venv/bin/python -m pytest tests -q
```

The evaluation command records coverage (including Exp 1 `subgroup_platt` fits) in `results/metrics/evaluation_manifest.json`. The two commands refresh the CSVs and 300-DPI figures below.

- `results/metrics/`: `exp1_overall_metrics.csv` (raw, global Platt, Isotonic, and `subgroup_platt`), `exp1_reliability_bins.csv`, `exp1_subgroups_binary.csv`, `exp1_subgroups_three_tier.csv`, `exp1_portfolio_el.csv`, `exp2_size_sensitivity.csv`, `exp3_robustness_runs.csv`, `exp3_robustness_summary.csv`, `evaluation_manifest.json`.
- `results/figures/`: `exp1_reliability_diagrams.png`, `exp1_metrics_comparison.png`, `exp1_subgroup_calibration_el.png`, `exp2_learning_curves.png`, `exp3_robustness.png`.

---

## Repository Layout

```text
Credit-Card-Default-Risk-Tabular-or-AI-Model/
├── README.md                  # Project overview, setup, team roles
├── PLAN.md                    # Roadmap, teammate handoff contracts, experiment matrix
├── DECISIONS.md               # Methodological & data decision log (DEC-001..DEC-013)
├── EXPERIMENTS.md             # Standardized run log & results tables
├── requirements.txt           # Python dependencies
├── configs/
│   └── experiments.yaml       # Single source of truth for splits, models, and eval config
├── data/
│   ├── raw/                   # Raw UCI download (gitignored)
│   └── processed/             # Cleaned parquet + frozen split indices (tracked)
├── docs/
│   ├── overleaf_report/       # Formal ACL LaTeX report source & figures (tracked)
│   ├── Presentation_Simple_TabPFN_Credit_Risk.pptx   # Final presentation deck (tracked)
│   └── Revised_Credit_Default_Risk_Project_Proposal.pdf  # Project proposal (tracked)
├── src/
│   ├── data/                  # Ingestion, cleaning, stratified split generation
│   ├── models/                # LR, MLP, XGBoost, TabPFN v2 runners & CLI
│   ├── evaluation/            # Discrimination, calibration, Platt/Isotonic/Subgroup Platt, EL
│   └── viz/                   # Reliability diagrams, learning curves, subgroup plots
├── tests/                     # 65 unit & integration tests across data, models, eval, viz
└── results/
    ├── models/                # Fitted Exp 1 models & license (tracked)
    ├── predictions/           # Per-run val/test probability parquets & metadata (tracked)
    ├── metrics/               # Aggregated CSV/JSON metric tables (tracked)
    └── figures/               # Publication-ready 300-DPI charts (tracked)
```

---

## Key Project Documents & Deliverables

- [`docs/overleaf_report/main.tex`](docs/overleaf_report/main.tex) — Final ACL-formatted project report (Overleaf-ready source + `figures/`).
- [`docs/Presentation_Simple_TabPFN_Credit_Risk.pptx`](docs/Presentation_Simple_TabPFN_Credit_Risk.pptx) — Final group presentation deck.
- [`docs/Revised_Credit_Default_Risk_Project_Proposal.pdf`](docs/Revised_Credit_Default_Risk_Project_Proposal.pdf) — Approved project proposal.
- [`PLAN.md`](PLAN.md) — Weekly schedule, data/prediction contracts, experiment matrix, and task checklist.
- [`DECISIONS.md`](DECISIONS.md) — Locked-in choices on baselines, LLM vs. TabPFN framing, UCI code cleanup, splits, calibration, and EL calculation.
- [`EXPERIMENTS.md`](EXPERIMENTS.md) — Experiment naming scheme and live results tables.
