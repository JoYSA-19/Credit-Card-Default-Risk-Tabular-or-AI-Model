# Experiment Log & Results

Central log of all benchmark runs defined in [`PLAN.md`](PLAN.md) and [`configs/experiments.yaml`](configs/experiments.yaml). Keep tables updated directly from `results/metrics/` outputs so presentation numbers always match verified runs.

---

## Naming Convention

- **Exp 1 (Primary, `n = 2,000`, seed 42):** `exp1_primary_n2000_s42`
- **Exp 2 (Training-Size Sensitivity, seed 42):** `exp2_size_n500_s42`, `exp2_size_n1000_s42`, `exp2_size_n2000_s42`, `exp2_size_n5000_s42`, `exp2_size_n10000_s42`, `exp2_size_n22000_s42`
- **Exp 3 (Multi-Seed Robustness, `n = 2,000`):** `exp3_robust_n2000_s42`, `exp3_robust_n2000_s101`, `exp3_robust_n2000_s202`, `exp3_robust_n2000_s303`, `exp3_robust_n2000_s404`

*(Note: `exp1_primary_n2000_s42`, `exp2_size_n2000_s42`, and `exp3_robust_n2000_s42` share the same `n = 2,000`, `seed = 42` train split.)*

---

## Exp 1: Primary Benchmark (`n_train = 2,000`, `n_val = 2,000`, `n_test = 6,000`, `seed = 42`)

### 1A. Overall Discrimination & Calibration (Test Set)

| Model | Variant | AUROC | PR-AUC | Brier Score | ECE (10-bin) | Cal. Slope | Cal. Intercept | E/O Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Raw | — | — | — | — | — | — | — |
| Logistic Regression | + Platt (val) | — | — | — | — | — | — | — |
| MLP (Yeh & Lien) | Raw | — | — | — | — | — | — | — |
| MLP (Yeh & Lien) | + Platt (val) | — | — | — | — | — | — | — |
| XGBoost | Raw | — | — | — | — | — | — | — |
| XGBoost | + Platt (val) | — | — | — | — | — | — | — |
| TabPFN v2 | Raw | — | — | — | — | — | — | — |
| TabPFN v2 | + Platt (val) | — | — | — | — | — | — | — |

### 1B. Delinquency Subgroup Analysis & Illustrative Expected Loss (`LGD = 0.80`, `EAD = max(BILL_AMT1, 0)`)

| Model | Variant | Subgroup | N | Obs. Default Rate | Mean Pred. PD | E/O Ratio | Brier Score | Pred. EL (NT$) | Realized Loss (NT$) | EL Error (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Raw | `PAY_0 >= 1` (Delinquent) | — | — | — | — | — | — | — | — |
| Logistic Regression | Raw | `PAY_0 <= 0` (Not Delinq.) | — | — | — | — | — | — | — | — |
| MLP (Yeh & Lien) | Raw | `PAY_0 >= 1` (Delinquent) | — | — | — | — | — | — | — | — |
| MLP (Yeh & Lien) | Raw | `PAY_0 <= 0` (Not Delinq.) | — | — | — | — | — | — | — | — |
| XGBoost | Raw | `PAY_0 >= 1` (Delinquent) | — | — | — | — | — | — | — | — |
| XGBoost | Raw | `PAY_0 <= 0` (Not Delinq.) | — | — | — | — | — | — | — | — |
| TabPFN v2 | Raw | `PAY_0 >= 1` (Delinquent) | — | — | — | — | — | — | — | — |
| TabPFN v2 | Raw | `PAY_0 <= 0` (Not Delinq.) | — | — | — | — | — | — | — | — |

*(Add Platt-recalibrated and 3-tier subgroup rows from `results/metrics/` once generated.)*

---

## Exp 2: Training-Size Sensitivity (`seed = 42`, Evaluated on Frozen `6,000` Test Set)

| `n_train` | LR AUROC / Brier | MLP AUROC / Brier | XGBoost AUROC / Brier | TabPFN v2 AUROC / Brier | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `500` | — / — | — / — | — / — | — / — | Low-data regime |
| `1,000` | — / — | — / — | — / — | — / — | |
| `2,000` | — / — | — / — | — / — | — / — | Primary experiment |
| `5,000` | — / — | — / — | — / — | — / — | |
| `10,000` | — / — | — / — | — / — | — / — | Max TabPFN v2 context |
| `22,000` | — / — | — / — | — / — | *N/A (10k cap)* | Full-pool supervised ceiling |

---

## Exp 3: Multi-Seed Robustness (`n_train = 2,000`, Seeds `42, 101, 202, 303, 404`)

| Model | Variant | AUROC (Mean ± Std) | PR-AUC (Mean ± Std) | Brier Score (Mean ± Std) | ECE (Mean ± Std) | E/O Ratio (Mean ± Std) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Raw | — | — | — | — | — |
| MLP (Yeh & Lien) | Raw | — | — | — | — | — |
| XGBoost | Raw | — | — | — | — | — |
| TabPFN v2 | Raw | — | — | — | — | — |

---

## Chronological Run Log

| Date | Exp ID | Owner | Status | Key Takeaways / Anomalies |
| :--- | :--- | :--- | :--- | :--- |
| 2026-11-26 | `repo-init` | All | Done | Initialized repo, `configs/experiments.yaml`, and project docs. |
| 2026-11-30 | `exp1_primary_n2000_s42` | Max | Partial | LR, MLP, and XGBoost validation/test prediction artifacts generated. MLP and XGBoost selected by validation AUROC; TabPFN v2 awaits Prior Labs license acceptance/checkpoint access. |
| 2026-11-30 | `exp2_size_*_s42` | Max | Partial | LR, MLP, and XGBoost artifacts generated for `n = 500, 1000, 2000, 5000, 10000, 22000`; TabPFN v2 awaits license/checkpoint access for `n <= 10000`. |
| 2026-11-30 | `exp3_robust_n2000_s*` | Max | Partial | LR, MLP, and XGBoost artifacts generated for seeds `42, 101, 202, 303, 404`; TabPFN v2 awaits license/checkpoint access. |
