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
| Logistic Regression | + Subgroup Platt (val) | 0.7208 | 0.4974 | 0.1442 | 0.0239 | 1.116 | -0.001 | 1.001 |
| MLP (Yeh & Lien) | Raw | 0.7371 | 0.4957 | 0.1463 | 0.0391 | 0.722 | -0.114 | 1.072 |
| MLP (Yeh & Lien) | + Platt (val) | 0.7371 | 0.4957 | 0.1458 | 0.0288 | 0.999 | +0.010 | 0.993 |
| MLP (Yeh & Lien) | + Isotonic (val) | 0.7340 | 0.4713 | 0.1444 | 0.0160 | 0.885 | -0.002 | 1.001 |
| MLP (Yeh & Lien) | + Subgroup Platt (val) | 0.7438 | 0.5077 | 0.1423 | 0.0144 | 1.032 | +0.006 | 0.996 |
| XGBoost | Raw | 0.7472 | 0.5151 | 0.1422 | 0.0339 | 0.768 | +0.020 | 0.989 |
| XGBoost | + Platt (val) | 0.7472 | 0.5151 | 0.1414 | 0.0169 | 0.992 | +0.003 | 0.998 |
| XGBoost | + Isotonic (val) | 0.7453 | 0.4896 | 0.1423 | 0.0211 | 0.810 | -0.008 | 1.005 |
| XGBoost | + Subgroup Platt (val) | 0.7522 | 0.5232 | 0.1393 | 0.0095 | 1.010 | +0.000 | 1.000 |
| TabPFN v2 | Raw | 0.7575 | 0.5247 | 0.1396 | 0.0276 | 0.800 | +0.058 | 0.967 |
| TabPFN v2 | + Platt (val) | 0.7575 | 0.5247 | 0.1393 | 0.0184 | 1.013 | +0.007 | 0.996 |
| TabPFN v2 | + Isotonic (val) | 0.7568 | 0.5038 | 0.1401 | 0.0278 | 0.763 | -0.002 | 1.001 |
| TabPFN v2 | + Subgroup Platt (val) | 0.7582 | 0.5263 | 0.1385 | 0.0097 | 1.022 | +0.004 | 0.997 |

### 1B. Binary Delinquency Subgroup Analysis & Illustrative Expected Loss (`LGD = 0.80`, `EAD = max(BILL_AMT1, 0)`)

Source: [`results/metrics/exp1_subgroups_binary.csv`](results/metrics/exp1_subgroups_binary.csv)

| Model | Variant | Subgroup | N | Obs. Default Rate | Mean Pred. PD | E/O Ratio | Brier Score | Pred. EL (NT$) | Realized Loss (NT$) | EL Error (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Raw | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4267 | 0.847 | 0.2300 | 20,625,120 | 28,606,116 | -27.90% |
| Logistic Regression | Raw | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1608 | 1.163 | 0.1234 | 32,753,159 | 23,803,829 | +37.60% |
| Logistic Regression | + Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.3604 | 0.715 | 0.2486 | 17,383,223 | 28,606,116 | -39.23% |
| Logistic Regression | + Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1813 | 1.310 | 0.1227 | 37,109,336 | 23,803,829 | +55.90% |
| Logistic Regression | + Subgroup Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4834 | 0.959 | 0.2306 | 23,089,902 | 28,606,116 | -19.28% |
| Logistic Regression | + Subgroup Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1446 | 1.045 | 0.1189 | 29,995,832 | 23,803,829 | +26.01% |
| MLP (Yeh & Lien) | Raw | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4951 | 0.982 | 0.2294 | 24,050,916 | 28,606,116 | -15.92% |
| MLP (Yeh & Lien) | Raw | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1614 | 1.167 | 0.1219 | 22,902,417 | 23,803,829 | -3.79% |
| MLP (Yeh & Lien) | + Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4104 | 0.814 | 0.2361 | 19,934,087 | 28,606,116 | -30.32% |
| MLP (Yeh & Lien) | + Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1638 | 1.184 | 0.1193 | 25,818,686 | 23,803,829 | +8.46% |
| MLP (Yeh & Lien) | + Subgroup Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4845 | 0.961 | 0.2283 | 23,310,956 | 28,606,116 | -18.51% |
| MLP (Yeh & Lien) | + Subgroup Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1429 | 1.033 | 0.1171 | 24,932,515 | 23,803,829 | +4.74% |
| XGBoost | Raw | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4922 | 0.977 | 0.2196 | 26,036,922 | 28,606,116 | -8.98% |
| XGBoost | Raw | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1386 | 1.002 | 0.1195 | 24,373,219 | 23,803,829 | +2.39% |
| XGBoost | + Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4452 | 0.883 | 0.2203 | 23,289,503 | 28,606,116 | -18.59% |
| XGBoost | + Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1550 | 1.120 | 0.1182 | 28,424,485 | 23,803,829 | +19.41% |
| XGBoost | + Subgroup Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4882 | 0.969 | 0.2167 | 25,316,768 | 28,606,116 | -11.50% |
| XGBoost | + Subgroup Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1429 | 1.033 | 0.1166 | 27,228,297 | 23,803,829 | +14.39% |
| TabPFN v2 | Raw | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.5067 | 1.005 | 0.2157 | 26,929,642 | 28,606,116 | -5.86% |
| TabPFN v2 | Raw | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1280 | 0.925 | 0.1173 | 19,906,735 | 23,803,829 | -16.37% |
| TabPFN v2 | + Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4657 | 0.924 | 0.2163 | 24,385,748 | 28,606,116 | -14.75% |
| TabPFN v2 | + Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1483 | 1.072 | 0.1167 | 24,937,495 | 23,803,829 | +4.76% |
| TabPFN v2 | + Subgroup Platt (val) | `PAY_0 >= 1` (Delinquent) | 1,359 | 0.5040 | 0.4860 | 0.964 | 0.2150 | 25,405,659 | 28,606,116 | -11.19% |
| TabPFN v2 | + Subgroup Platt (val) | `PAY_0 <= 0` (Not Delinq.) | 4,641 | 0.1383 | 0.1428 | 1.032 | 0.1161 | 25,094,187 | 23,803,829 | +5.42% |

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
| XGBoost | Raw | `never_delinquent` | 4,001 | 0.1202 | 0.1209 | 1.006 | 0.1077 | -1.74% | -2.46% |
| XGBoost | Raw | `past_only_delinquent` | 640 | 0.2516 | 0.2488 | 0.989 | 0.1929 | +23.04% | +1.99% |
| XGBoost | Raw | `currently_delinquent` | 1,359 | 0.5040 | 0.4922 | 0.977 | 0.2196 | -8.98% | -8.28% |
| XGBoost | + Platt (val) | `never_delinquent` | 4,001 | 0.1202 | 0.1401 | 1.165 | 0.1069 | +18.58% | +16.64% |
| XGBoost | + Platt (val) | `past_only_delinquent` | 640 | 0.2516 | 0.2483 | 0.987 | 0.1891 | +23.58% | +4.71% |
| XGBoost | + Platt (val) | `currently_delinquent` | 1,359 | 0.5040 | 0.4452 | 0.883 | 0.2203 | -18.59% | -15.27% |
| TabPFN v2 | Raw | `never_delinquent` | 4,001 | 0.1202 | 0.1116 | 0.928 | 0.1058 | -20.96% | -13.94% |
| TabPFN v2 | Raw | `past_only_delinquent` | 640 | 0.2516 | 0.2305 | 0.916 | 0.1893 | +6.57% | -8.39% |
| TabPFN v2 | Raw | `currently_delinquent` | 1,359 | 0.5040 | 0.5067 | 1.005 | 0.2157 | -5.86% | -5.25% |
| TabPFN v2 | + Platt (val) | `never_delinquent` | 4,001 | 0.1202 | 0.1338 | 1.113 | 0.1054 | +3.10% | +7.49% |
| TabPFN v2 | + Platt (val) | `past_only_delinquent` | 640 | 0.2516 | 0.2391 | 0.951 | 0.1870 | +13.05% | -1.45% |
| TabPFN v2 | + Platt (val) | `currently_delinquent` | 1,359 | 0.5040 | 0.4657 | 0.924 | 0.2163 | -14.75% | -11.19% |

**Portfolio Expected Loss Summary (Test Set `N = 6,000`, `LGD = 0.80`):**
- `BILL_AMT1` (clamped at 0): Total EAD = `NT$ 320,728,763`, Realized Loss = `NT$ 52,409,945`.
  - Raw EL Errors: LR `+1.85%` (`NT$ +968,334`), MLP `-10.41%` (`NT$ -5,456,613`), XGBoost `-3.82%` (`NT$ -1,999,804`), TabPFN v2 `-10.63%` (`NT$ -5,573,568`).
  - + Platt EL Errors: LR `+3.97%` (`NT$ +2,082,615`), MLP `-12.70%` (`NT$ -6,657,172`), XGBoost `-1.33%` (`NT$ -695,957`), TabPFN v2 `-5.89%` (`NT$ -3,086,702`).
  - + Subgroup Platt EL Errors: LR `+1.29%` (`NT$ +675,789`), MLP `-7.95%` (`NT$ -4,166,474`), XGBoost `+0.26%` (`NT$ +135,121`), TabPFN v2 `-3.64%` (`NT$ -1,910,099`).
- `LIMIT_BAL` (secondary check): Total EAD = `NT$ 998,246,000`, Realized Loss = `NT$ 137,792,000`.
  - Raw EL Errors: LR `-5.61%`, MLP `+1.65%`, XGBoost `-4.63%`, TabPFN v2 `-9.49%`.
  - + Platt EL Errors: LR `+3.78%`, MLP `-0.48%`, XGBoost `+1.14%`, TabPFN v2 `-1.78%`.
  - + Subgroup Platt EL Errors: LR `+11.24%`, MLP `+2.81%`, XGBoost `+2.95%`, TabPFN v2 `-0.24%`.

---

## Exp 2: Training-Size Sensitivity (`seed = 42`, Evaluated on Frozen `6,000` Test Set)

Source: [`results/metrics/exp2_size_sensitivity.csv`](results/metrics/exp2_size_sensitivity.csv) *(Raw AUROC / Raw Brier Score)*

| `n_train` | LR AUROC / Brier | MLP AUROC / Brier | XGBoost AUROC / Brier | TabPFN v2 AUROC / Brier | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `500` | 0.7026 / 0.1507 | 0.6487 / 0.1678 | 0.7209 / 0.1549 | 0.7397 / 0.1488 | Low-data regime |
| `1,000` | 0.7158 / 0.1483 | 0.6889 / 0.1548 | 0.7455 / 0.1440 | 0.7542 / 0.1410 | |
| `2,000` | 0.7136 / 0.1476 | 0.7371 / 0.1463 | 0.7472 / 0.1422 | 0.7575 / 0.1396 | Primary experiment |
| `5,000` | 0.7219 / 0.1452 | 0.7533 / 0.1419 | 0.7642 / 0.1367 | 0.7675 / 0.1373 | |
| `10,000` | 0.7237 / 0.1449 | 0.7533 / 0.1405 | 0.7725 / 0.1354 | 0.7718 / 0.1362 | Max TabPFN v2 context |
| `22,000` | 0.7251 / 0.1448 | 0.7750 / 0.1369 | 0.7740 / 0.1349 | *N/A (10k cap)* | Full-pool supervised ceiling |

---

## Exp 3: Multi-Seed Robustness (`n_train = 2,000`, Seeds `42, 101, 202, 303, 404`)

Source: [`results/metrics/exp3_robustness_summary.csv`](results/metrics/exp3_robustness_summary.csv)

| Model | Variant | AUROC (Mean ± Std) | PR-AUC (Mean ± Std) | Brier Score (Mean ± Std) | ECE (Mean ± Std) | E/O Ratio (Mean ± Std) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Raw | 0.7180 ± 0.0056 | 0.4863 ± 0.0081 | 0.1469 ± 0.0016 | 0.0480 ± 0.0058 | 0.999 ± 0.004 |
| Logistic Regression | + Platt (val) | 0.7180 ± 0.0056 | 0.4863 ± 0.0081 | 0.1496 ± 0.0016 | 0.0594 ± 0.0037 | 1.003 ± 0.004 |
| MLP (Yeh & Lien) | Raw | 0.7352 ± 0.0117 | 0.4940 ± 0.0130 | 0.1446 ± 0.0027 | 0.0329 ± 0.0087 | 1.003 ± 0.059 |
| MLP (Yeh & Lien) | + Platt (val) | 0.7352 ± 0.0117 | 0.4940 ± 0.0130 | 0.1445 ± 0.0025 | 0.0316 ± 0.0065 | 0.998 ± 0.004 |
| XGBoost | Raw | 0.7535 ± 0.0065 | 0.5226 ± 0.0120 | 0.1400 ± 0.0020 | 0.0268 ± 0.0046 | 0.985 ± 0.007 |
| XGBoost | + Platt (val) | 0.7535 ± 0.0065 | 0.5226 ± 0.0120 | 0.1397 ± 0.0017 | 0.0205 ± 0.0054 | 0.996 ± 0.006 |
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
| 2026-12-01 | `eval-and-viz-baselines` | Jonathan | Partial (LR/MLP/XGBoost Done) | Built `src/evaluation/` & `src/viz/plots.py`, generated initial 8 metric CSVs + 5 figures for LR, MLP, and XGBoost across Exp 1–3. |
| 2026-12-01 | `exp1_primary_n2000_s42` | Max | Predictions complete | TabPFN v2 ran on the RTX 3060 using TabPFN 10.3.0 and the `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` checkpoint. Batched inference produced 2,000 validation and 6,000 test predictions with the same row IDs and labels as the baselines. |
| 2026-12-01 | `exp3_robust_n2000_s*` | Max | Predictions complete | TabPFN v2 completed all five seeds on CUDA. Raw test AUROC was `0.7627 ± 0.0040` and Brier score was `0.1380 ± 0.0012` (mean ± sample standard deviation). |
| 2026-12-01 | `exp2_size_*_s42` | Max | Predictions complete | TabPFN v2 completed all five planned training sizes on CUDA (`500..10000`) and all baselines were refreshed alongside `results/metrics/` and `results/figures/`. |
| 2026-12-02 | `reconcile-4model-docs` | Jonathan | Done | Verified all 47 runs via `evaluation_manifest.json` and `pytest tests -q` (64 passed); reconciled `EXPERIMENTS.md` (updated refreshed XGBoost rows + added TabPFN v2 Isotonic, Platt binary, 3-tier, and portfolio EL figures), fixed `README.md` tracked-artifact descriptions, and logged `DEC-013` in `DECISIONS.md`. |
| 2026-12-07 | `subgroup-platt-and-cleanup` | Jonathan | Done | Integrated validation-only subgroup-conditional Platt scaling (`PAY_0 >= 1` vs. `PAY_0 <= 0`) into `src/evaluation/` and Exp 1 CSVs/manifest (`pytest tests -q`: 65 passed), finalized the ACL report (`docs/overleaf_report/main.tex`), and organized formal deliverables in `docs/`. |
