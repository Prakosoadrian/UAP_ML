# PHASE 11 — Final Report: Deep Audit, LSTM & BERT Learning Diagnostics

- **Project**: EduPredict AI — Student Academic Performance Intelligence
- **Artifacts & Dataset Modified?**: **NO** (strictly read-only audit)

---

## 1. Evidence-Based Answers to All 6 Questions

1. **Mengapa LSTM Scenario A dan B gagal belajar?**
   - Audit membuktikan keduanya mengalami **`single_class_collapse = True`**:
     - **Scenario A**: predicted counts **`[10000, 0, 0]`** (`Rendah` semua) → `Acc = 0.3334`, `Macro F1 = 0.1667`, `LogLoss = 1.0986 ≈ ln 3`, `Brier = 0.6667`.
     - **Scenario B**: predicted counts **`[0, 0, 10000]`** (`Tinggi` semua) → `Acc = 0.3415`, `Macro F1 = 0.1697`, `LogLoss = 1.0986 ≈ ln 3`, `Brier = 0.6666`.
   - Karena input fitur memiliki sinyal sangat lemah terhadap target tertile seimbang, optimasi *cross-entropy* memusatkan probabilitas ke `≈ 0.333` sehingga perbedaan kecil pada *intercept/bias* membuat `argmax` memilih satu kelas saja.

2. **Apakah masalah terdapat pada arsitektur, preprocessing, loss, atau data?**
   - **Data (bukan bug arsitektur/preprocessing/loss).**
   - Gradient probe 3 epoch membuktikan *optimizer*, *loss*, dan *backpropagation* berjalan normal pada ketiga skenario (`weights_updated = True`, `weight L2 delta = 0.626–1.142`).
   - BERT tokenization & gradient probe juga bersih (`0` truncation di `max_length = 128`, `gradients_flowing = True`, `classifier_grad_norm = 1.449–2.119`).

3. **Mengapa LSTM Scenario C dapat mencapai 95,91%?**
   - Distribusi prediksi seimbang (`[3488, 3298, 3214]`, `single_class_collapse = False`, `LogLoss = 0.0964`, `Brier = 0.0596`).
   - **Audit leakage** memastikan `Student Name` tidak dipakai, *threshold* dihitung dari *dev set* saja (`q33 = 72.7792`, `q67 = 76.7230`), *preprocessor* di-*fit* hanya pada *training set*, dan hanya `1` pasangan acak `(Subject_1, Subject_2)` yang sama antara dev dan test.
   - Jadi **`95,91%` murni berasal dari 100% mathematical target overlap** (`target_all` dihitung dari rata-rata `Subject_1..10`) dan tetap wajib diberi label **`target-derived classification`**.

4. **Apakah BERT membutuhkan GPU untuk fine-tuning yang lebih representatif?**
   - **Ya**, untuk eksperimen skala penuh (`10.000+` baris, `3` epoch) karena mesin lokal adalah CPU-only (`cuda: False`). Rekomendasi: jalankan di **Google Colab T4 GPU**.
   - **Namun**, secara ilmiah peningkatan besar pada Skenario A/B **tidak diharapkan** karena sinyal prediktif datanya memang sangat lemah.

5. **Apakah ada peningkatan Macro F1 yang benar-benar valid?**
   - Pada 3 konfigurasi tambahan LSTM (tanpa *early stopping*, `5` epoch, `n=12.000` *train*):
     - **Scenario A**: `single_class_collapse` berubah menjadi `False` (`Macro F1` naik dari `0.1667` → `0.1860–0.2252`), tetapi `Accuracy` tetap `0.3321–0.3343`, `LogLoss = 1.0987`, dan **`recall_rendah = 0.000`**.
     - **Scenario B**: `Macro F1` `0.2563–0.2638`, tetapi `Accuracy` tetap `0.3366–0.3387`, `LogLoss = 1.0985`, dan **`recall_rendah ≈ 0.000–0.003`**.
   - Kesimpulan: **tidak ada peningkatan valid melampaui baseline acak `33,33%`.**

6. **Model mana yang layak dipertahankan untuk produksi?**
   - **Pertahankan artefak asli `LSTM` dan `BERT`** di `academic_performance_artifacts/` (sesuai Phase 9). Jangan mengganti model produksi dengan model eksperimen Phase 10 atau Phase 11.

---

## 2. Saved Phase 11 Documentation Files
- `training_diagnostics.md`
- `scenario_A_analysis.json`
- `scenario_B_analysis.json`
- `scenario_C_leakage_audit.md`
- `bert_diagnostics.md`
- `lstm_diagnostics.md`
- `optimization_results.csv`
- `phase_11_final_report.md`
