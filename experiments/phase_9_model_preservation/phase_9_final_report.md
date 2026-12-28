# PHASE 9 — Final Model Preservation, Validation & Optimization Report

## 1. Status Model yang Dipertahankan
Kedua model utama **EduPredict AI** berhasil dipertahankan, dimuat, dan divalidasi **tanpa** modifikasi artifact asli (`academic_performance_artifacts/`), **tanpa** training ulang, dan **tanpa** menggantinya dengan model tabular lain:

| Model | Status Runtime | Source | Official Accuracy (`metrics.json`) | Official Macro F1 (`metrics.json`) |
|---|:---:|---|---:|---:|
| **LSTM** | **Ready** | `local (torch, exact_params_fallback)` | `0.3374` | `0.2389` |
| **BERT** | **Ready** | `local` | `0.3293` | `0.2560` |

## 2. Evaluasi Live (Read-Only)
- **LSTM (7.500 baris test split 15%, `seed = 42`)**:
  - `Accuracy = 0.3384` | `Macro F1 = 0.2374` (konsisten dengan `metrics.json` resmi `0.3374 / 0.2389`).
  - **Per-class recall**: `Rendah = 0.1732`, `Sedang = 0.8420`, `Tinggi = 0.0000`.
  - **Penyebab Macro F1 rendah**: model LSTM mengalami *class bias* kuat ke kelas `Sedang` dan tidak memprediksi kelas `Tinggi` akibat tidak adanya sinyal prediktif kuat pada 5 fitur demografi.
- **BERT (sanity check cepat 150 baris stratified test split)**:
  - `Accuracy = 0.3600` | `Macro F1 = 0.2853` | `mean_max_prob = 0.3346` *(bukan pengganti metrik resmi full test set di `metrics.json`)*.

## 3. Validasi Prediksi & Explainable AI
- **`prediction_validation.json` → `all_valid = True`**:
  - Seluruh 3 sampel uji (`typical_profile`, `boundary_young_igcse`, `boundary_senior_thanweya`) menghasilkan jumlah probabilitas `= 1.0`, bebas `NaN/Inf`, label ID valid (`0/1/2`), dan deterministik (`max_diff = 0.0`).
- **Explainable AI (`xai_validation_report.md`)**:
  - **Exact Feature Perturbation** aktif dan tervalidasi pada **kedua** model (**LSTM** dan **BERT**) untuk seluruh 5 fitur tanpa klaim kausalitas.

## 4. Masalah yang Ditemukan & Perbaikan yang Dilakukan
1. **`PermissionError` pada `C:\Users\prako\.keras\keras.json`** di environment terbatas — diperbaiki di `src/model_loader.py` dengan fallback `KERAS_HOME` otomatis ke direktori temp yang dapat ditulis.
2. **Ketidakcocokan versi `scikit-learn` (`1.6.1` → `1.9.0`)** — ditangani di `src/model_loader.py` dengan fallback deterministik `_ExactLSTMPreprocessor` berisi parameter eksak hasil ekstraksi dari `lstm_preprocessor.joblib`, sambil tetap mem-pin `scikit-learn==1.6.1` di `requirements.txt` untuk deployment.

## 5. Keterbatasan & Rekomendasi Selanjutnya
- Kedua model tetap berada di sekitar baseline 3 kelas (`33,33%`) karena keterbatasan sinyal dataset *Education in Egypt* yang telah dibuktikan pada Phase 7A, 7B, dan Phase 8.
- Seluruh 8 halaman Streamlit mempertahankan **LSTM** dan **BERT** sebagai pilihan prediksi utama, dengan halaman **Data Signal Audit** dan **Model Comparison** yang memisahkan eksperimen pembanding secara transparan.
- Untuk peningkatan akurasi yang valid di penelitian lanjutan, gunakan dataset pendidikan nyata dengan korelasi antarfitur yang terverifikasi.

## 6. Dokumen Pendamping Phase 9
- `model_integrity_report.md`
- `model_evaluation.json`
- `prediction_validation.json`
- `xai_validation_report.md`
- `compatibility_report.md`
- `phase_9_final_report.md`
