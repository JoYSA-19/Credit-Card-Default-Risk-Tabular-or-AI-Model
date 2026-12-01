# Project Plan & Architecture

Master execution plan for **"Can a Pretrained Tabular Foundation Model Reliably Estimate Credit-Card Default Risk?"**
Configuration defaults live in [`configs/experiments.yaml`](configs/experiments.yaml); methodological rationales live in [`DECISIONS.md`](DECISIONS.md).

---

## 1. Model Lineup

1. **Logistic Regression (`logistic_regression`)** — Interpretable linear credit-scoring baseline.
2. **Multilayer Perceptron (`mlp`)** — Neural network tabular baseline motivated by Yeh & Lien (2009) and professor feedback.
3. **XGBoost (`xgboost`)** — Strong supervised gradient-boosted decision tree baseline (hyperparameters tuned on `val`).
4. **TabPFN v2 (`tabpfn_v2`)** — Pretrained tabular foundation model performing in-context inference on GPU with frozen pretrained weights.

---

## 2. Teammate Handoff Contracts

Strict file contracts allow Jiayi, Max, and Jonathan to work in parallel without blocking each other.

### Contract 1: Jiayi → Max & Jonathan (`data/processed/`)

1. **`data/processed/cleaned.parquet`**
   - All **30,000** UCI rows with `ID` dropped and zero missing values.
   - Columns:
     - `row_id` (`int64`, `0..29999`) — stable join key across splits and predictions.
     - 23 predictive features (`LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, `PAY_0`, `PAY_2`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6`).
     - `default_payment_next_month` (`int64`, `0` or `1`).
   - Cleaning applied per `DEC-003`: `EDUCATION` `{0, 5, 6} -> 4`, `MARRIAGE` `{0} -> 3`, `PAY_0..PAY_6` codes (`-2, -1, 0, 1..9`) kept intact.
2. **`data/processed/splits.json`**
   - Frozen stratified partitions generated with `base_seed = 42`:
     - `val_idx`: **2,000** rows (held-out validation set for tuning & recalibration).
     - `test_idx`: **6,000** rows (held-out final test set — never touched during training, tuning, or recalibration).
     - `pool_idx`: remaining **22,000** rows (exclusive source for all training/reference subsets).
     - `primary_train_idx`: **2,000** rows drawn stratified from `pool_idx` (seed `42`).
     - `nested_train_idx`: nested stratified subsets from `pool_idx` (`500 ⊂ 1000 ⊂ 2000 ⊂ 5000 ⊂ 10000 ⊂ 22000`, seed `42`, where `2000` matches `primary_train_idx`).
     - `robustness_train_idx`: 5 independent stratified `2,000`-row draws from `pool_idx` for seeds `[42, 101, 202, 303, 404]` (seed `42` matches `primary_train_idx`).

### Contract 2: Max → Jonathan (`results/predictions/<exp_id>/`)

For every `(exp_id, model)` run, output three files:

1. **`<model>_val.parquet`** and **`<model>_test.parquet`**
   - Exact schema: `["row_id", "y_true", "y_prob_raw"]`
   - `row_id`: `int64` matching `val_idx` / `test_idx`
   - `y_true`: `int64` (`0` or `1`)
   - `y_prob_raw`: `float64` in `[0.0, 1.0]` (raw predicted probability of class `1`, before post-hoc recalibration)
2. **`<model>_metadata.json`**
   - Keys: `exp_id`, `model`, `n_train`, `seed`, `device`, `train_time_sec`, `predict_time_sec`, `hyperparams`.

---

## 3. Experiment Matrix

| Experiment ID | Scope | Train Size(s) | Seed(s) | Models | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exp 1 (Primary)** | `exp1_primary_n2000_s42` | `2,000` | `42` | LR, MLP, XGBoost, TabPFN v2 | Head-to-head discrimination, raw vs. Platt calibration, subgroups, & EL |
| **Exp 2 (Size Sensitivity)** | `exp2_size_n<N>_s42` | `500, 1000, 2000, 5000, 10000, 22000` | `42` | All 4 up to `10,000`; LR, MLP, XGBoost at `22,000` | Data-efficiency curve vs. full-pool supervised ceiling (`TabPFN v2` capped at `10k`) |
| **Exp 3 (Robustness)** | `exp3_robust_n2000_s<SEED>` | `2,000` | `42, 101, 202, 303, 404` | LR, MLP, XGBoost, TabPFN v2 | Stability across training draws (mean ± std AUROC & Brier) |

---

## 4. Evaluation & Financial Analysis Spec

### Discrimination & Calibration Metrics
- **Discrimination:** **AUROC** (primary), **PR-AUC** (secondary, given ~22.1% positive rate).
- **Calibration:**
  - **Brier Score**
  - **Expected Calibration Error (ECE)** (10 bins)
  - **Calibration Slope & Intercept** (logistic recalibration fit on logit-probabilities; Van Calster et al., 2019)
  - **Reliability Diagrams** (10-bin observed default frequency vs. mean predicted PD)
  - **Expected vs. Actual Defaults (`E/O` ratio)** = $\sum \hat{p}_i / \sum y_i$
- **Post-hoc Recalibration:** Fit **Platt scaling** (primary) and **Isotonic regression** (secondary check) strictly on `val` predictions (`<model>_val.parquet`); apply to `test` predictions. Always report **raw** and **recalibrated** metrics side by side.

### Risk Stratification (Delinquency Subgroups)
- **Primary (Binary):**
  - `recent_delinquency`: `PAY_0 >= 1`
  - `no_recent_delinquency`: `PAY_0 <= 0` (explicitly includes `-2` inactive, `-1` paid in full, `0` revolving/minimum paid)
- **Secondary (3-Tier):**
  - `never_delinquent`: `max(PAY_0..PAY_6) <= 0`
  - `past_only_delinquent`: `PAY_0 <= 0` and `max(PAY_2..PAY_6) >= 1`
  - `currently_delinquent`: `PAY_0 >= 1`
- Compare observed default rate, mean predicted PD, `E/O` ratio, Brier score, and AUROC within each subgroup.

### Illustrative Portfolio Expected Loss (`EL = PD × LGD × EAD`)
- Compute portfolio and subgroup predicted vs. realized Expected Loss using fixed illustrative `LGD = 0.80`:
  - **Primary EAD proxy:** `max(BILL_AMT1, 0)` (latest statement exposure clamped at 0)
  - **Secondary EAD check:** `LIMIT_BAL` (credit limit exposure)
- Report total predicted EL, realized loss ($\sum y_i \cdot LGD \cdot EAD_i$), absolute/percentage EL error, and subgroup EL bias.

---

## 5. Conceptual & Course-Alignment Deliverable

Dedicate an explicit section in the final presentation and analysis to **Tabular Foundation Models vs. Financial LLMs**:
- Explain why **TabPFN v2** is a *tabular foundation model* (not an LLM) and directly address data-modality suitability vs. domain adaptation (**FinGPT** / **FinBERT**).
- Synthesize what the empirical results show about **in-context learning (frozen weights)** vs. **task-specific supervised training (LR, MLP, XGBoost)** across data regimes (`n = 500` to `22,000`).

---

## 6. Weekly Checklist

### Week 1 — Data Preparation & Model Integration
- [x] `[Jiayi]` Download UCI Default of Credit Card Clients dataset (`id=350`) to `data/raw/`.
- [x] `[Jiayi]` Implement `src/data/` cleaning + stratified split generator producing `cleaned.parquet` and `splits.json`; verify zero index overlap and class ratios within one-row rounding tolerance (see `data/processed/split_report.json`).
- [x] `[Max]` Implement `src/models/` unified runner & zero-leakage preprocessing pipelines (OHE + `StandardScaler` fit on train only for LR/MLP; native/clean features for XGBoost & TabPFN v2).
- [ ] `[Max]` Run end-to-end smoke test on `exp1_primary_n2000_s42` for LR, MLP, XGBoost, and TabPFN v2 (GPU) and emit Contract 2 artifacts. *(LR/MLP/XGBoost predictions generated; TabPFN pending license acceptance/checkpoint access.)*
- [x] `[Jonathan]` Build `src/evaluation/` metric, Platt/Isotonic recalibration, subgroup, and EL scripts against LR/baseline Contract 2 outputs.

### Week 2 — Core Evaluation & Financial Analysis
- [x] `[Max]` Tune XGBoost and MLP on `val` (`exp1_primary_n2000_s42`) and finalize primary predictions for the available supervised models. *(TabPFN remains pending license acceptance/checkpoint access.)*
- [x] `[Jonathan]` Compute Exp 1 raw vs. Platt-recalibrated metrics (AUROC, PR-AUC, Brier, ECE, Slope/Intercept, `E/O`). *(Complete for LR, MLP, and XGBoost; auto-refreshes once TabPFN v2 predictions are added.)*
- [x] `[Jonathan]` Run binary & 3-tier delinquency subgroup evaluation and illustrative EL analysis. *(Complete for LR, MLP, and XGBoost across `BILL_AMT1` and `LIMIT_BAL`.)*
- [x] `[Jonathan]` Generate publication-ready reliability diagrams and subgroup calibration/EL figures in `results/figures/`; populate `EXPERIMENTS.md`. *(Complete for LR, MLP, and XGBoost; `tabpfn_v2` rows marked Pending.)*

### Week 3 — Sensitivity, Robustness & Presentation
- [ ] `[Max]` Run Exp 2 training-size sensitivity (`500, 1000, 2000, 5000, 10000`, plus `22000` for LR/MLP/XGBoost) and Exp 3 5-seed robustness (`n = 2,000`). *(LR/MLP/XGBoost complete on CPU; TabPFN pending license acceptance/checkpoint access.)*
- [x] `[Jonathan]` Aggregate Exp 2 learning-curve plots and Exp 3 mean ± std summary tables into `results/` and `EXPERIMENTS.md`. *(Complete for LR, MLP, and XGBoost; ready for one-command refresh after TabPFN v2.)*
- [ ] `[All]` Interpret calibration vs. discrimination tradeoffs, subgroup EL errors, and TabPFN v2 vs. Finance LLM takeaways.
- [ ] `[All]` Draft and rehearse final presentation slides.
