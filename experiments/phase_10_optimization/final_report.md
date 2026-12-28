# PHASE 10 — Final Report: Advanced LSTM & BERT Optimization

- **Project**: EduPredict AI — Student Academic Performance Intelligence
- **Dataset**: `data/egypt_education_dataset.csv` (`50,000` rows, `16` raw columns; untouched)
- **Hardware**: CPU-only (`torch 2.10.0+cpu`, `cuda: False`, 12 CPU cores)
- **Split & Thresholds**: Stratified `80%` dev (`40,000`) / `20%` untouched test (`10,000`), `seed = 42`. Quantile tertile thresholds (`q33`, `q67`) computed **strictly** on training folds / dev set (`train-derived thresholds`).
- **Preservation**: Original `academic_performance_artifacts/` and production Streamlit app were **NOT** modified.

---

## 1. Summary Tables (Separated by Scenario)

### Scenario A — Demographic-Only (`5 Demo -> target_all`, valid prediction)
| Model | Eval `n` | Accuracy | Macro F1 | Log Loss | Brier Score |
|---|---:|---:|---:|---:|---:|
| `Dummy_Stratified (Baseline)` | `10,000` | `0.3317` | `0.3317` | — | — |
| `Original_LSTM` (`metrics.json`) | `7,500` | `0.3374` | `0.2389` | — | — |
| `Optimized_LSTM` (`lstm_c1_u32_d02_lr1e3`) | `10,000` | `0.3334` | `0.1667` | `1.0986` | `0.6667` |
| `Original_BERT` (`metrics.json`) | `7,500` | `0.3293` | `0.2560` | — | — |
| `Optimized_BERT` (`bert_c2_lr1e5_bs16_ep2`, CPU) | `240` | `0.3375` | `0.2624` | `1.0986` | — |

### Scenario B — Early Academic (`5 Demo + Subject_1..5 -> target_6_10`, NO overlap)
| Model | Eval `n` | Accuracy | Macro F1 | Log Loss | Brier Score |
|---|---:|---:|---:|---:|---:|
| `Dummy_Stratified (Baseline)` | `10,000` | `0.3391` | `0.3391` | — | — |
| `Optimized_LSTM` (`lstm_c3_u32_d03_lr1e4`) | `10,000` | `0.3415` | `0.1697` | `1.0986` | `0.6666` |
| `Optimized_BERT` (`bert_c1_lr2e5_bs16_ep2`, CPU) | `240` | `0.3458` | `0.2694` | `1.0987` | — |

### Scenario C — Full Academic (`5 Demo + Subject_1..10 -> target_all`, `target-derived classification`)
> **Methodological Warning:** `target_all` is computed from `mean(Subject_1..10)`. This scenario is a **descriptive sanity/classification check with 100% mathematical overlap**, NOT an independent forecast.

| Model | Eval `n` | Accuracy | Macro F1 | Log Loss | Brier Score |
|---|---:|---:|---:|---:|---:|
| `Dummy_Stratified (Baseline)` | `10,000` | `0.3317` | `0.3317` | — | — |
| **`Optimized_LSTM`** (`lstm_c2_u64_d03_lr1e3_cw`) | `10,000` | **`0.9591`** | **`0.9590`** | **`0.0964`** | **`0.0596`** |
| `Optimized_BERT` (`bert_c1_lr2e5_bs16_ep2`, CPU) | `240` | `0.3333` | `0.1667` | `1.0982` | — |

---

## 2. Answers to the 9 Required Questions

1. **Apakah accuracy LSTM meningkat?**
   - On valid non-overlapping tasks (**A & B**): **No** (`0.3334` and `0.3415`, both `LogLoss = 1.0986`).
   - On **Scenario C** (`target-derived classification`): **Yes, dramatically (`0.9591`)**, proving the LSTM architecture learns accurately whenever real signal exists.
2. **Apakah accuracy BERT meningkat?**
   - On **A & B** (`n=240` CPU test subset): only negligible fluctuation (`0.3375`, `0.3458`) with `LogLoss ≈ 1.0986`.
3. **Apakah Macro F1 ikut meningkat?**
   - On **A & B**: **No** (LSTM collapsed to single class with Macro F1 `0.1667–0.1697`; BERT stayed at `0.2624–0.2694`). On **C**: LSTM reached **`0.9590`**.
4. **Skenario mana yang terbaik secara metodologis?**
   - **Scenario B (`Early Academic Prediction`)** is the cleanest valid academic forecasting setup (zero overlap between `Subject_1..5` and `target_6_10`), even though signal is weak on this dataset.
5. **Apakah fitur mata pelajaran memberi informasi prediktif tambahan?**
   - For **future subjects (B)**: **No** (`r = 0.00495`, `LogLoss = 1.0986`).
   - For **target-derived classification (C)**: **Yes, mathematically (`95.91%` LSTM)**.
6. **Apakah peningkatan konsisten di CV dan test set?**
   - Only for **LSTM Scenario C** (CV `0.8917`, full test `0.9591`). On A and B, scores stay pinned near `33.3%`.
7. **Model mana yang layak dipertahankan sebagai model produksi?**
   - **Retain the original Phase 9 saved `LSTM` and `BERT` artifacts** in `academic_performance_artifacts/` — do **NOT** replace them with Scenario A/B retrained models that showed single-class collapse (`Macro F1 ≈ 0.17`).
8. **Keterbatasan yang masih ditemukan:**
   - Weak/near-zero statistical signal in `egypt_education_dataset.csv`.
   - CPU-only BERT fine-tuning budget (`320` train / `120` val / `240` test rows) is insufficient for a 110M-parameter Transformer to learn floating-point averaging in Scenario C.
   - LSTM trained on zero-signal data tends to collapse to a majority/single class under early stopping.
9. **Rekomendasi fase berikutnya:**
   - Do **not** deploy a separate `Early Academic Prediction` mode on this dataset because Scenario B shows no meaningful gain over the baseline.
   - For a future real-world EduPredict AI release, transition to a verified real-world educational dataset (e.g., *UCI Student Performance* or *xAPI-Edu-Data*) where LSTM/BERT can be evaluated on genuine academic signals with GPU acceleration.

---

## 3. Saved Artifacts & Reports
All stored strictly inside `experiments/phase_10_optimization/`:
- `run_phase10.py`
- `scenario_A_demographic/{metrics.json, confusion_matrices.json, results.csv}`
- `scenario_B_early_academic/{metrics.json, confusion_matrices.json, results.csv}`
- `scenario_C_full_academic/{metrics.json, confusion_matrices.json, results.csv}`
- `optimized_models/lstm/` (`.keras`, `.joblib`, `_thresholds.json` for Scenarios A, B, C)
- `optimized_models/bert/` (saved Scenario B checkpoint)
- `comparison/{model_comparison.csv, scenario_comparison.csv, performance_analysis.md}`
- `final_report.md`
