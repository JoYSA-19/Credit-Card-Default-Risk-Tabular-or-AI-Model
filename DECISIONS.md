# Methodological & Engineering Decisions

Append-only log of key project decisions, rationales, and rejected alternatives. Add new entries at the bottom (`DEC-011`, etc.) whenever a data, modeling, or evaluation choice is made.

---

### DEC-001: 4-Model Lineup (Promote MLP to Core Baseline)
- **Date:** 2026-11-26
- **Status:** Accepted
- **Decision:** Evaluate four core models: **Logistic Regression**, **MLP (Neural Network)**, **XGBoost**, and **TabPFN v2**.
- **Rationale:** Professor feedback noted that Logistic Regression alone is a weak benchmark and recommended stronger neural-network and tree-based baselines matching Yeh & Lien (2009), where an Artificial Neural Network (MLP) was the strongest model. Promoting MLP from optional to core directly satisfies that feedback while remaining fast to train on GPU/CPU.
- **Alternatives Rejected:** Keeping MLP optional (leaves evaluation vulnerable to weak-baseline critique); adding FinGPT as a predictive model (see `DEC-002`).

---

### DEC-002: Tabular Foundation Model (TabPFN v2) vs. Finance LLMs (FinGPT / FinBERT)
- **Date:** 2026-11-26
- **Status:** Accepted
- **Decision:** Keep the predictive benchmark strictly tabular using **TabPFN v2**, and include an explicit conceptual comparison against **FinGPT / FinBERT** in the final report and presentation rather than serializing numeric tables into LLM text prompts.
- **Rationale:** Professor feedback explicitly noted: *"a tabular dataset is not where LLMs shine, the advantage is generally being able to process general language. One could argue that TabPFN is a foundation model but not an LLM... you don't seem to make use of the course material, and you did not explain why not."* TabPFN v2 allows us to test course themes—**large-scale pretraining, transfer learning, and in-context learning vs. task-specific training**—on the appropriate structured data modality, while explicitly contrasting **domain adaptation** (Finance LLMs for unstructured text) with **data-modality alignment** (tabular foundation models for numeric/categorical tables).
- **Alternatives Rejected:** Converting numeric credit-card rows into serialized text for FinGPT/FinBERT inference (introduces prompt engineering confounds, token inefficiency, and poor numeric calibration without genuine textual information).

---

### DEC-003: UCI Dataset Cleaning & Undocumented Feature Codes
- **Date:** 2026-11-26
- **Status:** Accepted
- **Decision:**
  - Drop `ID` (non-predictive row identifier).
  - Collapse undocumented `EDUCATION` codes `{0, 5, 6} -> 4` ("others").
  - Collapse undocumented `MARRIAGE` code `{0} -> 3` ("others").
  - **Keep `PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6` codes (`-2, -1, 0, 1..9`) intact** as predictive features, and document the UCI column naming quirk (`PAY_0` corresponds to the most recent month, with `PAY_1` omitted).
- **Rationale:** The dataset originates from a 2005 Taiwanese bank operational database export (Yeh & Lien, 2009) with legacy undocumented CRM codes (`0, 5, 6` in `EDUCATION`, ~1.1% of rows; `0` in `MARRIAGE`, ~0.18% of rows). Collapsing tiny unknown codes prevents sparse dummy columns and unseen-category issues across splits. By contrast, `-2` (no consumption / inactive), `-1` (paid in full), and `0` (paid at least minimum due / revolving credit) carry strong, distinct risk signals from `1..9` (months delinquent) and make up >60% of observations, so merging them would destroy valuable signal.
- **Alternatives Rejected:** Dropping rows with undocumented codes (unnecessary data loss); treating `PAY_* = 0` as missing or delinquent.

---

### DEC-004: No SMOTE or Resampling
- **Date:** 2026-11-26
- **Status:** Accepted
- **Decision:** Train and evaluate all models on the natural stratified class distribution (~22.12% default rate) without SMOTE, random oversampling, or undersampling.
- **Rationale:** Resampling distorts prior probabilities and systematically inflates predicted default probabilities ($\hat{p}$), directly invalidating raw calibration metrics (Brier score, Reliability Diagrams, Calibration Intercept, and Expected vs. Actual Defaults).
- **Alternatives Rejected:** SMOTE / class-weighted synthetic resampling (incompatible with evaluating raw probability calibration).

---

### DEC-005: Frozen Stratified Validation/Test Sets & Shared 22,000-Row Training Pool
- **Date:** 2026-11-26
- **Status:** Accepted
- **Decision:** Freeze one stratified **validation set (`2,000` rows)** and one stratified **test set (`6,000` rows)** using `base_seed = 42`. Draw the primary training set (`2,000` rows), nested sensitivity subsets (`500 ⊂ 1000 ⊂ 2000 ⊂ 5000 ⊂ 10000 ⊂ 22000`), and 5-seed robustness training draws (`42, 101, 202, 303, 404`) exclusively from the remaining **`22,000`-row pool**.
- **Rationale:** Guarantees zero validation/test leakage across every experiment and ensures every model, training size, and seed is compared on the exact same 6,000 held-out test borrowers.
- **Alternatives Rejected:** Re-splitting all 30,000 rows per seed or experiment (makes test metrics non-comparable across `n_train` curves).

---

### DEC-006: Zero-Leakage, Model-Appropriate Preprocessing
- **Date:** 2026-11-26
- **Status:** Accepted
- **Decision:** Fit all feature transformers (one-hot encoding for nominal categories `SEX`, `EDUCATION`, `MARRIAGE` and `StandardScaler` for numeric features) strictly on `X_train` inside each run. Apply OHE + scaling for Logistic Regression and MLP; pass clean numeric/categorical features directly to XGBoost and TabPFN v2 from the identical underlying feature set.
- **Rationale:** Prevents train→val/test leakage and matches each model family's inductive bias (linear/neural models require scaling and one-hot encoding; tree models and TabPFN v2 handle raw scales and integer/categorical columns natively without artificial feature distortion).
- **Alternatives Rejected:** Global scaling before splitting (data leakage); forcing one-hot expansion onto XGBoost/TabPFN v2 when unnecessary, or omitting scaling for LR/MLP.

---

### DEC-007: Validation-Only Post-Hoc Probability Recalibration
- **Date:** 2026-11-26
- **Status:** Accepted
- **Decision:** Fit **Platt scaling** (primary) and **Isotonic regression** (secondary check) strictly on `val` predictions, apply them to `test` predictions, and always report **both raw and recalibrated** metrics side by side.
- **Rationale:** Separates the intrinsic calibration quality of TabPFN v2's in-context predictions and supervised baselines from post-hoc probability correction, while keeping the 6,000-row test set completely untouched.
- **Alternatives Rejected:** Fitting recalibrators via cross-validation on `train` only (for small `n` or in-context TabPFN) or on `test` (leakage); reporting only recalibrated scores.

---

### DEC-008: Delinquency Subgroup Definitions
- **Date:** 2026-11-26
- **Status:** Accepted
- **Decision:**
  - **Primary binary split:** `recent_delinquency` (`PAY_0 >= 1`) vs. `no_recent_delinquency` (`PAY_0 <= 0`).
  - **Secondary 3-tier split:** `never_delinquent` (`max(PAY_0..PAY_6) <= 0`), `past_only_delinquent` (`PAY_0 <= 0` and `max(PAY_2..PAY_6) >= 1`), and `currently_delinquent` (`PAY_0 >= 1`).
- **Rationale:** Strictly defines delinquency as `>= 1` month overdue so revolving borrowers (`PAY_* = 0`) are not misclassified as delinquent, while capturing both immediate repayment status (`PAY_0`) and 6-month trajectory.
- **Alternatives Rejected:** Defining delinquency as `>= 0` (incorrectly lumps revolving on-time payers with delinquent borrowers).

---

### DEC-009: Illustrative Portfolio Expected Loss (`EL = PD × LGD × EAD`)
- **Date:** 2026-11-26
- **Status:** Accepted
- **Decision:** Quantify financial calibration error via illustrative portfolio Expected Loss ($\widehat{EL} = \sum \widehat{PD}_i \times LGD \times EAD_i$ vs. realized $\sum y_i \times LGD \times EAD_i$) using fixed illustrative **`LGD = 0.80`**, primary **`EAD = max(BILL_AMT1, 0)`**, and secondary sensitivity check **`EAD = LIMIT_BAL`**.
- **Rationale:** Connects abstract calibration metrics (Brier score, E/O ratio, subgroup bias) directly to financial exposure, while clearly labeling `LGD = 0.80` and statement/limit `EAD` proxies as illustrative since the UCI dataset does not include realized recoveries or post-default drawdowns.
- **Alternatives Rejected:** Claiming exact bank-level dollar loss without LGD caveats; omitting EL quantification altogether.

---

### DEC-010: GPU Compute Strategy & TabPFN v2 Training-Size Cap
- **Date:** 2026-11-26
- **Status:** Accepted
- **Decision:** Run model training and TabPFN v2 inference on Max's GPU machine. Evaluate all 4 models across `n = 500, 1000, 2000, 5000, 10000` in Exp 2 and 5 seeds at `n = 2000` in Exp 3; evaluate the full `22,000`-row training pool ceiling for LR, MLP, and XGBoost (skipping `22,000` for TabPFN v2, whose official architecture ceiling is 10,000 in-context samples).
- **Rationale:** GPU acceleration makes 5-seed robustness and multi-size sensitivity fast and reproducible, while honoring TabPFN v2's documented 10k in-context regime and still showing the full-data supervised ceiling (`22k`).
- **Alternatives Rejected:** Restricting all experiments to `n = 2,000` single-seed only (leaves data-efficiency and full-data ceiling questions unanswered).

---

### DEC-011: Deterministic Stratification and Frozen Artifact Integrity
- **Date:** 2026-11-27
- **Status:** Accepted
- **Decision:** Generate partitions with seeded NumPy per-class permutations. Allocate validation/test positives using the full-data rate, rounded to the nearest integer (half up); allocate training positives using the pool rate. Reuse per-class prefixes to guarantee nested learning-curve membership. Primary training, the matching nested subset, and base-seed robustness training share identical rows. Store integer `row_id` lists and validate disjoint held-out partitions, pool-only training, complete coverage, class counts, and nesting.
- **Rationale:** Fixed split sizes cannot generally reproduce the exact global class ratio. Validation allows at most one borrower from the parent distribution's ideal positive count and reports actual rates. This preserves the natural distribution without changing row counts. Preparation reads the checksum-verified workbook inside the original raw ZIP, preserving separately edited Excel copies. Processed outputs are frozen; reruns verify identical bytes rather than replacing changed artifacts.
- **Alternatives Rejected:** Independent random samples for each learning-curve size (breaks nesting); forcing exact ratios through resampling; silently regenerating changed frozen artifacts.

---

### DEC-012: Evaluation Metric, Calibration Slope/Intercept, and Recalibration Numerical Conventions
- **Date:** 2026-12-01
- **Status:** Accepted
- **Decision:**
  - Clip probabilities to `[1e-6, 1 - 1e-6]` before computing `logit(p)` so boundary predictions (`0.0` or `1.0`) never produce `inf`/`NaN` in calibration diagnostics or Platt scaling.
  - Compute **ECE** using 10 equal-width probability bins across `[0.0, 1.0]` (final bin inclusive of `1.0`), weighted by bin sample counts.
  - Compute **Calibration Slope** via unpenalized logistic regression ($\text{logit}(P(Y=1)) = \beta_0 + \beta_1 \cdot \text{logit}(\hat{p})$) and **Calibration Intercept** as Van Calster et al. (2019) Calibration-in-the-Large ($\alpha$ solving $\text{logit}(P(Y=1)) = \alpha + \text{logit}(\hat{p})$ with slope constrained to `1`).
  - Fit **Platt scaling** via unpenalized logistic regression on clipped validation logits (`<model>_val.parquet`) and **Isotonic regression** (`y_min=0.0, y_max=1.0, out_of_bounds="clip"`) strictly on validation predictions before transforming test probabilities.
  - Design `src/evaluation/run_eval.py` and `src/viz/plots.py` to auto-discover available models under `results/predictions/` and log missing models (currently `tabpfn_v2`) in `results/metrics/evaluation_manifest.json` so tables and figures refresh with one command once TabPFN v2 predictions are added.
- **Rationale:** Matches Van Calster et al. (2019) clinical/risk calibration standards, avoids sklearn regularization shrinkage bias in Platt/calibration slope estimates, and decouples Jonathan's evaluation/visualization pipeline from the pending TabPFN v2 checkpoint access.
- **Alternatives Rejected:** Quantile-bin ECE (varies bin width across models); penalized logistic regression for Platt/slope (shrinks slope toward zero); hard-failing evaluation when `tabpfn_v2` predictions are absent.

---

### DEC-013: TabPFN v2 Checkpoint Pinning, Batched Inference, and Tracked Evaluation Inputs
- **Date:** 2026-12-02
- **Status:** Accepted
- **Decision:**
  - Pin `tabpfn==10.3.0` in `requirements.txt` and instantiate `TabPFNClassifier.create_default_for_version(ModelVersion.V2, ...)` (`tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`) with `memory_saving_mode=True` and deterministic `random_state=seed`.
  - Score validation and test frames in batches of `1,024` rows (`predict_class_one` in `src/models/train.py` and `src/models/predict.py`) to keep GPU/CPU inference memory bounded while preserving the full fitted in-context training set.
  - Track `data/processed/` (`cleaned.parquet`, `splits.json`, `split_report.json`), all 47 Contract 2 prediction runs under `results/predictions/`, and the CPU-repackaged `results/models/exp1_primary_n2000_s42/tabpfn_v2_model.joblib` (with `TabPFN-v2-LICENSE.txt`) in Git.
- **Rationale:** Newer `tabpfn` releases can default to v2.5 weights or hit CUDA/CPU memory limits on 6,000-row test batches; pinning `ModelVersion.V2` and batching guarantees reproducible TabPFN v2 behavior, while tracking frozen data and predictions allows anyone cloning the repo to reproduce all metrics, figures, and CPU inference without a GPU or Hugging Face token.
- **Alternatives Rejected:** Unpinned `tabpfn>=2.0` default checkpoint resolution; single-shot 6,000-row inference; keeping predictions gitignored (blocks offline CPU evaluation verification).
