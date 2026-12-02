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

Source: [`results/metrics/exp1_overall_metrics.csv`](results/metrics/exp1_overall_metrics.csv)

| Model | Variant | AUROC | PR-AUC | Brier Score | ECE (10-bin) | Cal. Slope | Cal. Intercept (CITL) | E/O Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Raw | 0.7136 | 0.4884 | 0.1476 | 0.0567 | 0.810 | +0.001 | 1.000 |
| Logistic Regression | + Platt (val) | 0.7136 | 0.4884 | 0.1512 | 0.0655 | 1.252 | -0.004 | 1.003 |
| Logistic Regression | + Isotonic (val) | 0.7126 | 0.4686 | 0.1441 | 0.0179 | 1.053 | -0.005 | 1.004 |
| MLP (Yeh & Lien) | Raw | 0.7371 | 0.4957 | 0.1463 | 0.0391 | 0.722 | -0.114 | 1.072 |
| MLP (Yeh & Lien) | + Platt (val) | 0.7371 | 0.4957 | 0.1458 | 0.0288 | 0.999 | +0.010 | 0.993 |
| MLP (Yeh & Lien) | + Isotonic (val) | 0.7340 | 0.4713 | 0.1444 | 0.0160 | 0.885 | -0.002 | 1.001 |
| XGBoost | Raw | 0.7449 | 0.5119 | 0.1425 | 0.0346 | 0.761 | +0.019 | 0.989 |
| XGBoost | + Platt (val) | 0.7449 | 0.5119 | 0.1417 | 0.0206 | 0.989 | +0.005 | 0.997 |
| XGBoost | + Isotonic (val) | 0.7409 | 0.4874 | 0.1423 | 0.0198 | 0.790 | -0.004 | 1.002 |
| TabPFN v2 | Raw | 0.7575 | 0.5247 | 0.1396 | 0.0276 | 0.800 | +0.058 | 0.967 |
| TabPFN v2 | + Platt (val) | 0.7575 | 0.5247 | 0.1393 | 0.0184 | 1.013 | +0.007 | 0.996 |

### 1B. Binary Delinquency Subgroup Analysis & Illustrative Expected Loss (`LGD = 0.80`, `EAD = max(BILL_AMT1, 0)`)

Source: [`results/metrics/exp1_subgroups_binary.csv`](results/metrics/exp1_subgroups_binary.csv)

| Model | Variant | Subgroup | N | Obs. Default Rate | Mean Pred. PD | E/O Ratio | Brier Score | Pred. EL (NT$) | Realized Loss (NT$) | EL Error (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Raw | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4267 | 0.847 | 0.2300 | 20,625,120 | 28,606,116 | -27.90% |
| Logistic Regression | Raw | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1608 | 1.163 | 0.1234 | 32,753,159 | 23,803,829 | +37.60% |
| Logistic Regression | + Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.3604 | 0.715 | 0.2486 | 17,383,223 | 28,606,116 | -39.23% |
| Logistic Regression | + Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1813 | 1.310 | 0.1227 | 37,109,336 | 23,803,829 | +55.90% |
| MLP (Yeh & Lien) | Raw | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4951 | 0.982 | 0.2294 | 24,050,916 | 28,606,116 | -15.92% |
| MLP (Yeh & Lien) | Raw | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1614 | 1.167 | 0.1219 | 22,902,417 | 23,803,829 | -3.79% |
| MLP (Yeh & Lien) | + Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4104 | 0.814 | 0.2361 | 19,934,087 | 28,606,116 | -30.32% |
| MLP (Yeh & Lien) | + Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1638 | 1.184 | 0.1193 | 25,818,686 | 23,803,829 | +8.46% |
| XGBoost | Raw | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4944 | 0.981 | 0.2194 | 26,398,745 | 28,606,116 | -7.72% |
| XGBoost | Raw | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1380 | 0.998 | 0.1200 | 24,912,422 | 23,803,829 | +4.66% |
| XGBoost | + Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4452 | 0.883 | 0.2204 | 23,487,976 | 28,606,116 | -17.89% |
| XGBoost | + Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1547 | 1.118 | 0.1186 | 28,961,193 | 23,803,829 | +21.67% |
| TabPFN v2 | Raw | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.5067 | 1.005 | 0.2157 | 26,929,642 | 28,606,116 | -5.86% |
| TabPFN v2 | Raw | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1280 | 0.925 | 0.1173 | 19,906,735 | 23,803,829 | -16.37% |

### 1C. 3-Tier Delinquency Subgroups & Portfolio Expected Loss (`LGD = 0.80`)

Sources: [`results/metrics/exp1_subgroups_three_tier.csv`](results/metrics/exp1_subgroups_three_tier.csv), [`results/metrics/exp1_portfolio_el.csv`](results/metrics/exp1_portfolio_el.csv)

**3-Tier Subgroups (`Raw` vs. `+ Platt`, primary `EAD = max(BILL_AMT1, 0)`):**

| Model | Variant | Subgroup | N | Obs. Default Rate | Mean Pred. PD | E/O Ratio | Brier Score | EL Error (%) (`BILL_AMT1`) | EL Error (%) (`LIMIT_BAL`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Raw | `never_delinquent` | 4,001 | 0.1202 | 0.1512 | 1.257 | 0.1120 | +42.44% | +11.85% |
| Logistic Regression | Raw | `past_only_delinquent` | 640 | 0.2516 | 0.2214 | 0.880 | 0.1947 | +13.39% | -13.43% |
| Logistic Regression | Raw | `currently_delinquent` | 1,359 | 0.5040 | 0.4267 | 0.847 | 0.2300 | -27.90% | -21.46% |
| MLP (Yeh & Lien) | Raw | `never_delinquent` | 4,001 | 0.1202 | 0.1485 | 1.236 | 0.1104 | -5.85% | +15.57% |
| MLP (Yeh & Lien) | Raw | `past_only_delinquent` | 640 | 0.2516 | 0.2421 | 0.963 | 0.1941 | +6.51% | -14.08% |
| MLP (Yeh & Lien) | Raw | `currently_delinquent` | 1,359 | 0.5040 | 0.4951 | 0.982 | 0.2294 | -15.92% | -8.88% |
| XGBoost | Raw | `never_delinquent` | 4,001 | 0.1202 | 0.1208 | 1.005 | 0.1082 | +1.12% | -1.70% |
| XGBoost | Raw | `past_only_delinquent` | 640 | 0.2516 | 0.2459 | 0.978 | 0.1934 | +22.32% | +0.57% |
| XGBoost | Raw | `currently_delinquent` | 1,359 | 0.5040 | 0.4944 | 0.981 | 0.2194 | -7.72% | -7.53% |
| XGBoost | + Platt (val) | `never_delinquent` | 4,001 | 0.1202 | 0.1401 | 1.165 | 0.1073 | +21.43% | +17.67% |
| XGBoost | + Platt (val) | `past_only_delinquent` | 640 | 0.2516 | 0.2456 | 0.976 | 0.1894 | +22.87% | +3.46% |
| XGBoost | + Platt (val) | `currently_delinquent` | 1,359 | 0.5040 | 0.4452 | 0.883 | 0.2204 | -17.89% | -14.95% |

**Portfolio Expected Loss Summary (Test Set `N = 6,000`, `LGD = 0.80`):**
- `BILL_AMT1` (clamped at 0): Total EAD = `NT$ 320,728,763`, Realized Loss = `NT$ 52,409,945`.
  - Raw EL Errors: LR `+1.85%` (`NT$ +968,334`), MLP `-10.41%` (`NT$ -5,456,613`), XGBoost `-2.10%` (`NT$ -1,098,778`).
  - + Platt EL Errors: LR `+3.97%`, MLP `-12.70%`, XGBoost `+0.07%` (`NT$ +39,224`).
- `LIMIT_BAL` (secondary check): Total EAD = `NT$ 998,246,000`, Realized Loss = `NT$ 137,792,000`.
  - Raw EL Errors: LR `-5.61%`, MLP `+1.65%`, XGBoost `-4.09%`.
  - + Platt EL Errors: LR `+3.78%`, MLP `-0.48%`, XGBoost `+1.63%`.

---

## Exp 2: Training-Size Sensitivity (`seed = 42`, Evaluated on Frozen `6,000` Test Set)

Source: [`results/metrics/exp2_size_sensitivity.csv`](results/metrics/exp2_size_sensitivity.csv) *(Raw AUROC / Raw Brier Score)*

| `n_train` | LR AUROC / Brier | MLP AUROC / Brier | XGBoost AUROC / Brier | TabPFN v2 AUROC / Brier | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `500` | 0.7026 / 0.1507 | 0.6487 / 0.1678 | 0.7215 / 0.1551 | 0.7397 / 0.1488 | Low-data regime |
| `1,000` | 0.7158 / 0.1483 | 0.6889 / 0.1548 | 0.7454 / 0.1441 | 0.7542 / 0.1410 |  |
| `2,000` | 0.7136 / 0.1476 | 0.7371 / 0.1463 | 0.7449 / 0.1425 | 0.7575 / 0.1396 | Primary experiment |
| `5,000` | 0.7219 / 0.1452 | 0.7533 / 0.1419 | 0.7660 / 0.1363 | 0.7675 / 0.1373 |  |
| `10,000` | 0.7237 / 0.1449 | 0.7533 / 0.1405 | 0.7717 / 0.1354 | 0.7718 / 0.1362 | Max TabPFN v2 context |
| `22,000` | 0.7251 / 0.1448 | 0.7750 / 0.1369 | 0.7748 / 0.1347 | *N/A (10k cap)* | Full-pool supervised ceiling |

---

## Exp 3: Multi-Seed Robustness (`n_train = 2,000`, Seeds `42, 101, 202, 303, 404`)

Source: [`results/metrics/exp3_robustness_summary.csv`](results/metrics/exp3_robustness_summary.csv)

| Model | Variant | AUROC (Mean ± Std) | PR-AUC (Mean ± Std) | Brier Score (Mean ± Std) | ECE (Mean ± Std) | E/O Ratio (Mean ± Std) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Raw | 0.7180 ± 0.0056 | 0.4863 ± 0.0081 | 0.1469 ± 0.0016 | 0.0480 ± 0.0058 | 0.999 ± 0.004 |
| Logistic Regression | + Platt (val) | 0.7180 ± 0.0056 | 0.4863 ± 0.0081 | 0.1496 ± 0.0016 | 0.0594 ± 0.0037 | 1.003 ± 0.004 |
| MLP (Yeh & Lien) | Raw | 0.7352 ± 0.0117 | 0.4940 ± 0.0130 | 0.1446 ± 0.0027 | 0.0329 ± 0.0087 | 1.003 ± 0.059 |
| MLP (Yeh & Lien) | + Platt (val) | 0.7352 ± 0.0117 | 0.4940 ± 0.0130 | 0.1445 ± 0.0025 | 0.0316 ± 0.0065 | 0.998 ± 0.004 |
| XGBoost | Raw | 0.7536 ± 0.0077 | 0.5213 ± 0.0132 | 0.1399 ± 0.0022 | 0.0257 ± 0.0054 | 0.982 ± 0.007 |
| XGBoost | + Platt (val) | 0.7536 ± 0.0077 | 0.5213 ± 0.0132 | 0.1396 ± 0.0019 | 0.0204 ± 0.0044 | 0.995 ± 0.006 |
| TabPFN v2 | Raw | 0.7627 ± 0.0040 | 0.5286 ± 0.0082 | 0.1380 ± 0.0012 | 0.0267 ± 0.0043 | 0.934 ± 0.022 |
| TabPFN v2 | + Platt (val) | 0.7627 ± 0.0040 | 0.5286 ± 0.0082 | 0.1375 ± 0.0013 | 0.0154 ± 0.0025 | 0.993 ± 0.005 |

---

## Chronological Run Log

| Date | Exp ID | Owner | Status | Key Takeaways / Anomalies |
| :--- | :--- | :--- | :--- | :--- |
| 2026-11-26 | `repo-init` | All | Done | Initialized repo, `configs/experiments.yaml`, and project docs. |
| 2026-11-30 | `exp1_primary_n2000_s42` | Max | Partial | LR, MLP, and XGBoost validation/test prediction artifacts generated. MLP and XGBoost selected by validation AUROC; TabPFN v2 awaits Prior Labs license acceptance/checkpoint access. |
| 2026-11-30 | `exp2_size_*_s42` | Max | Partial | LR, MLP, and XGBoost artifacts generated for `n = 500, 1000, 2000, 5000, 10000, 22000`; TabPFN v2 awaits license/checkpoint access for `n <= 10000`. |
| 2026-11-30 | `exp3_robust_n2000_s*` | Max | Partial | LR, MLP, and XGBoost artifacts generated for seeds `42, 101, 202, 303, 404`; TabPFN v2 awaits license/checkpoint access. |
| 2026-12-01 | `eval-and-viz-baselines` | Jonathan | Partial (LR/MLP/XGBoost Done) | Built `src/evaluation/` & `src/viz/plots.py`, generated all 8 metric CSVs + `evaluation_manifest.json` + 5 figures (`results/figures/*.png`) for LR, MLP, and XGBoost across Exp 1–3. Key findings: (1) XGBoost leads at `n=2,000` (AUROC `0.7449`, Brier `0.1425`) and Platt improves MLP/XGBoost global calibration (`ECE` `0.0391 -> 0.0288` for MLP; `0.0346 -> 0.0206` for XGBoost); (2) global Platt scaling masks opposing subgroup EL errors (`-17.89%` under-prediction on `PAY_0 >= 1` vs `+21.67%` over-prediction on `PAY_0 <= 0` for XGBoost+Platt despite `+0.07%` net portfolio EL error); (3) MLP catches up to XGBoost AUROC (`0.7750` vs `0.7748`) only at `n=22,000`. Ready for one-command refresh once `tabpfn_v2` predictions arrive. |
| 2026-12-01 | `exp1_primary_n2000_s42` | Max | Predictions complete | TabPFN v2 ran on the RTX 3060 using TabPFN 10.3.0 and the `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` checkpoint. Batched inference produced 2,000 validation and 6,000 test predictions with the same row IDs and labels as the baselines. |
| 2026-12-01 | `exp3_robust_n2000_s*` | Max | Predictions complete | TabPFN v2 completed all five seeds on CUDA. Raw test AUROC was `0.7627 ± 0.0040` and Brier score was `0.1380 ± 0.0012` (mean ± sample standard deviation). |
| 2026-12-01 | `exp2_size_*_s42` | Max | Predictions complete | TabPFN v2 completed all five planned training sizes on CUDA. At 10,000 training rows, raw test AUROC was `0.7718` and Brier score was `0.1362`. All 11 TabPFN v2 runs passed prediction format, row alignment, label, and probability checks. |
