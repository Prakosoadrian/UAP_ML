# PHASE 8 — Lightweight Advanced Model Optimization Final Report

- **Project**: EduPredict AI (`UAP_ML`)
- **Dataset**: `data/egypt_education_dataset.csv` (`50,000` rows, `16` raw columns)
- **Split Protocol**: Stratified 80% dev (`40,000` rows) / 20% untouched final test (`10,000` rows), `seed = 42`
- **Cross-Validation**: Identical Stratified 5-Fold CV inside the dev split (3 hyperparameter configs per tabular model; max 300 trees for RF, max 300 iterations + early stopping for CatBoost)
- **Missing Value Handling**: `Unknown` category for `Father Degree` & `Mother Degree`; median imputation for numeric features — fit strictly inside each training fold. `Student Name` excluded.
- **Integrity**: Original dataset, `academic_performance_artifacts/`, and Streamlit app were **NOT** modified.

---

## 1. Strictly Separated Scenario Results

### Scenario A — Demographic-Only (`5 Demo -> target_all`, matches saved BERT/LSTM task)

| Model | Best Config | CV Acc (Mean ± Std) | CV Macro F1 (Mean ± Std) | Test Acc | Test Macro F1 | Test Recall `[R, S, T]` |
|---|---|---:|---:|---:|---:|---|
| `Dummy_Stratified (Baseline)` | `Dummy_Stratified` | `0.3345 ± 0.0050` | `0.3344 ± 0.0050` | `0.3317` | `0.3317` | `[0.3281, 0.3360, 0.3309]` |
| `LogisticRegression` | `LR_C0.05` | `0.3326 ± 0.0051` | `0.3319 ± 0.0047` | `0.3347` | `0.3344` | `[0.3587, 0.3387, 0.3066]` |
| `RandomForest` | `RF_250_d12` | `0.3358 ± 0.0049` | **`0.3358 ± 0.0049`** | **`0.3348`** | **`0.3348`** | `[0.3239, 0.3381, 0.3423]` |
| `CatBoost` | `CB_200_d4_lr0.05` | `0.3389 ± 0.0035` | `0.2771 ± 0.0600` | `0.3333` | `0.1667` | `[0.0000, 0.0000, 1.0000]` |
| `BERT (Saved Artifact)` | `saved_bert_base_uncased` | `0.3293` | `0.2560` | `0.3293` | `0.2560` | *Not exported* |

> **CatBoost Collapse Note:** Under near-zero signal, early stopping selected a trivial constant-class model predicting only `Tinggi` (`recall = [0.0, 0.0, 1.0]`), collapsing Test Macro F1 to `0.1667`.

### Scenario B — Early Academic Prediction (`5 Demo + Subject_1–5 -> target_all`)

> **CRITICAL SCIENTIFIC WARNING:** Because `target_all` is defined from `mean(Subject_1..Subject_10)`, including `Subject_1–5` as inputs introduces **50% mathematical overlap** with the target formula. These numbers MUST NOT be compared with Scenario A or Scenario C.

| Model | Best Config | CV Acc (Mean ± Std) | CV Macro F1 (Mean ± Std) | Test Acc | Test Macro F1 | Test Recall `[R, S, T]` |
|---|---|---:|---:|---:|---:|---|
| `Dummy_Stratified (Baseline)` | `Dummy_Stratified` | `0.3345 ± 0.0050` | `0.3344 ± 0.0050` | `0.3317` | `0.3317` | `[0.3281, 0.3360, 0.3309]` |
| `LogisticRegression` | `LR_C2.0` | `0.5865 ± 0.0030` | `0.5824 ± 0.0034` | **`0.5873`** | **`0.5831`** | `[0.6830, 0.3987, 0.6802]` |
| `RandomForest` | `RF_250_d12` | `0.5756 ± 0.0014` | `0.5693 ± 0.0019` | `0.5742` | `0.5678` | `[0.6779, 0.3681, 0.6766]` |
| `CatBoost` | `CB_250_d5_lr0.08` | **`0.5881 ± 0.0043`** | **`0.5876 ± 0.0041`** | `0.5846` | **`0.5831`** | `[0.6602, 0.4221, 0.6715]` |

- **Feature Importance Check (CatBoost Scenario B):** `Subject_1–5` collectively account for **`97.57%`** of importance (`18.8%–20.0%` each); all 5 demographic features combined account for only **`2.43%`**.

### Scenario C — Future Subject Prediction (`5 Demo + Subject_1–5 -> target_6_10`, Non-Overlapping)

| Model | Best Config | CV Acc (Mean ± Std) | CV Macro F1 (Mean ± Std) | Test Acc | Test Macro F1 | Test Recall `[R, S, T]` |
|---|---|---:|---:|---:|---:|---|
| `Dummy_Stratified (Baseline)` | `Dummy_Stratified` | `0.3345 ± 0.0050` | `0.3344 ± 0.0050` | `0.3317` | `0.3317` | `[0.3281, 0.3360, 0.3309]` |
| `LogisticRegression` | `LR_C0.05` | **`0.3390 ± 0.0043`** | **`0.3381 ± 0.0039`** | `0.3327` | `0.3314` | `[0.2744, 0.3561, 0.3675]` |
| `RandomForest` | `RF_300_d6` | `0.3328 ± 0.0030` | `0.3315 ± 0.0036` | `0.3348` | `0.3342` | `[0.2942, 0.3618, 0.3483]` |
| `CatBoost` | `CB_250_d5_lr0.08` | `0.3377 ± 0.0040` | `0.3339 ± 0.0049` | **`0.3382`** | **`0.3346`** | `[0.2615, 0.4311, 0.3219]` |

---

## 2. BERT Artifact Audit (No Retraining)

- **Architecture**: `BertForSequenceClassification` (`bert-base-uncased`)
- **Tokenizer**: `BertTokenizer`, `do_lower_case = True`, `max_length = 128`
- **Text Serialization**: `column_name: value ; column_name: value in feature_columns order`
- **Training Args (`training_args.bin`)**: `learning_rate = 2e-05`, `train_batch_size = 16`, `eval_batch_size = 32`, `epochs = 3`, `weight_decay = 0.01`, `fp16 = True`, `seed = 42`
- **Verdict**: Retraining BERT on 5 demographic features is scientifically unjustified and computationally wasteful given the confirmed absence of signal.

---

## 3. Final Decisions

1. **Best model by Macro F1 (non-overlapping tasks)**:
   - Scenario A: `RandomForest (RF_250_d12)` — Test Macro F1 `0.3348`
   - Scenario C: `CatBoost (CB_250_d5_lr0.08)` — Test Macro F1 `0.3346` (CV winner: `LogisticRegression` `0.3381`)
2. **Best model on Scenario B (mathematical overlap only)**: `CatBoost` (`CV Macro F1 = 0.5876`) and `LogisticRegression` (`Test Acc = 0.5873`, `Test Macro F1 = 0.5831`).
3. **Did CatBoost beat BERT and baseline?**
   - On **Scenario A**, CatBoost collapsed to a single-class predictor (`Test Macro F1 = 0.1667`), performing **worse** than both `Dummy_Stratified` (`0.3317`) and `BERT` (`0.2560`).
   - On **Scenario C**, CatBoost (`Test Macro F1 = 0.3346`) sits within statistical noise of `Dummy_Stratified` (`0.3317`).
4. **Is Early Academic Prediction better than Demographic-only?**
   - Only mathematically on **Scenario B** (`~58.5%`) because `Subject_1–5` literally form 50% of `target_all`. On the strictly non-overlapping **Scenario C** (`target_6_10`), accuracy immediately returns to **`~33.3%–33.8%`**.
5. **Are improvements replicable?** No — on both non-overlapping tasks (A & C), no model reliably exceeds the random baseline.
6. **Recommendation for EduPredict AI:** Keep the existing saved **BERT** and **LSTM** artifacts untouched for the app, present the **Data Signal Audit + Phase 8 benchmark** transparently as a rigorous negative finding, and migrate to a **real-world educational dataset** if higher predictive accuracy is desired in future work.
