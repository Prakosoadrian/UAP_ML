# EduPredict AI — Student Academic Performance Intelligence

**EduPredict AI** adalah aplikasi web berbasis **Python** dan **Streamlit** untuk mengklasifikasikan tingkat prestasi akademik siswa ke dalam tiga kategori (*tertile*): **Rendah**, **Sedang**, dan **Tinggi**. Aplikasi ini mengimplementasikan dan mempertahankan dua model *deep learning* yang tersimpan dalam artefak produksi — **LSTM (Long Short-Term Memory)** dan **BERT (Bidirectional Encoder Representations from Transformers)** — dilengkapi analisis *Explainable AI* (XAI), perbandingan eksperimen terpisah, serta halaman *Data Signal Audit* yang transparan.

---

## Gambaran Umum Proyek

Prestasi akademik siswa dipengaruhi oleh berbagai faktor demografis, latar belakang pendidikan keluarga, lingkungan belajar, dan capaian akademik sebelumnya. Proyek **EduPredict AI** dibangun untuk mengeksplorasi bagaimana dua pendekatan *deep learning* yang berbeda — jaringan rekuren (**LSTM**) dan model bahasa berbasis Transformer (**BERT**) — bekerja pada data pendidikan terstruktur (*tabular*) berskala besar.

**Tujuan pengembangan:**
- Menyediakan antarmuka prediksi prestasi akademik yang rapi, interaktif, dan mudah diinspeksi.
- Mempertahankan serta memvalidasi artefak model **LSTM** dan **BERT** yang telah dilatih sebelumnya tanpa memanipulasi hasil maupun melatih ulang tanpa dasar teknis.
- Menyajikan evaluasi yang jujur dan terpisah antara metrik artefak resmi, evaluasi *live* Phase 9, serta eksperimen optimasi tabular pembanding.
- Menyediakan analisis kualitas sinyal data (*Data Signal Audit*) untuk menjelaskan keterbatasan performa model secara ilmiah.

> **Batasan Penggunaan:** Hasil prediksi merupakan estimasi *machine learning* berbasis dataset dan **bukan** penilaian akademik definitif terhadap seorang siswa. Skor *softmax* mentah belum dikalibrasi secara statistik dan tidak boleh digunakan sebagai satu-satunya dasar pengambilan keputusan pendidikan.

---

## Mengapa LSTM dan BERT?

### 1. LSTM (Long Short-Term Memory)
- **LSTM** merupakan arsitektur *Recurrent Neural Network* (RNN) yang menggunakan mekanisme *memory cell* dan gerbang (*input*, *forget*, *output gate*) untuk mempelajari pola pada data berbentuk urutan.
- Dalam proyek ini, vektor hasil preprocessing 16 dimensi disusun menjadi urutan berbentuk `(batch, 16, 1)` untuk mengevaluasi bagaimana arsitektur *deep learning* sekuensial memproses representasi fitur siswa.
- **Keterbatasan objektif:** data utama proyek terdiri atas atribut demografis dan kategorikal statis — bukan data deret waktu (*time series*) atau riwayat perkembangan nilai antarsemester. Oleh karena itu, keunggulan alami LSTM dalam menangkap dependensi temporal belum tentu dapat dimanfaatkan secara optimal pada tugas ini.

### 2. BERT (Bidirectional Encoder Representations from Transformers)
- **BERT** merupakan arsitektur *Transformer encoder* yang mempelajari representasi kontekstual teks secara *bidirectional* (dua arah).
- Dalam proyek ini, data tabular siswa diubah menjadi representasi teks terstruktur (*tabular-to-text serialization*) menggunakan format `column_name: value ; column_name: value` sesuai urutan kolom fitur.
- Artefak model menggunakan checkpoint `bert-base-uncased` dengan panjang maksimum token `128` (`BertForSequenceClassification`, `tokenizer_class: BertTokenizer`, `do_lower_case: true`).
- **Keterbatasan objektif:** data asli bukan teks alami (*natural language*), sehingga transformasi ke kalimat kunci–nilai tidak selalu menyediakan konteks linguistik yang cukup bagi mekanisme *self-attention* BERT untuk mengekstrak sinyal prediktif yang kuat.

### 3. Alasan Mempertahankan Kedua Model
**LSTM** dan **BERT** dipertahankan bersama bukan karena keduanya sudah terbukti mencapai akurasi tinggi, melainkan untuk **membandingkan dua paradigma *deep learning* yang berbeda** (sekuensial vs. *contextual Transformer*) secara adil pada pipeline artefak yang sama. Model pembanding seperti Logistic Regression, Random Forest, dan CatBoost ditempatkan strictly sebagai eksperimen terpisah dan tidak menggantikan model utama aplikasi.

---

## Deskripsi Dataset

- **Nama Dataset:** *Education in Egypt*
- **Sumber:** https://www.kaggle.com/datasets/mohamedalabasy/education-in-egypt
- **Ukuran Aktual:** `50.000` baris dan `16` kolom mentah (`0` baris duplikat eksak).
- **Komposisi Kolom:**
  - `1` kolom identitas: `Student Name` (**tidak digunakan** sebagai fitur prediksi).
  - `5` fitur demografis (digunakan model artefak asli):
    1. `Student Age` (numerik)
    2. `Student year` (kategorikal: `Year 9`, `Year 10`, `Year 11`, `Year 12`)
    3. `Father Degree` (kategorikal: `High School`, `Bachelor`, `Master`, `PhD`)
    4. `Mother Degree` (kategorikal: `High School`, `Bachelor`, `Master`, `PhD`)
    5. `Education Type` (kategorikal: `IB`, `IGCSE`, `Thanweya`)
  - `10` kolom nilai mata pelajaran: `Subject_1` sampai `Subject_10` (digunakan **hanya** untuk membentuk label target pada model artefak asli).

- **Pembentukan Target (`academic_performance`):**
  Berdasarkan `metadata.json`, nilai rata-rata dari kolom `Subject_1` hingga `Subject_10` dikelompokkan menjadi tiga *tertile* seimbang (`pd.qcut` pada ranking rata-rata):
  - `0` — **Rendah** (`16.667` siswa, rata-rata `56.8238` – `72.7789`)
  - `1` — **Sedang** (`16.666` siswa, rata-rata `72.7792` – `76.7227`)
  - `2` — **Tinggi** (`16.667` siswa, rata-rata `76.7230` – `91.5483`)

- **Kondisi Missing Values:**
  - `Father Degree`: **`10.040`** nilai kosong (`20,08%`)
  - `Mother Degree`: **`10.090`** nilai kosong (`20,18%`)
  - Seluruh kolom lainnya: `0` nilai kosong (`0,00%`).
  - *Catatan penting:* Artefak produksi LSTM menggunakan `SimpleImputer(strategy="most_frequent")` dari `lstm_preprocessor.joblib`. Strategi kategori eksplisit `Unknown` digunakan **khusus** pada eksperimen analisis Phase 7A dan Phase 8 (terpisah dari pipeline artefak produksi).

---

## Preprocessing Data

Tahapan pemeriksaan dan preprocessing yang terdokumentasi pada repositori:
1. **Audit data:** pemeriksaan dimensi (`50.000 × 16`), duplikasi eksak (`0`), dan *missing values* (`Father Degree` dan `Mother Degree`).
2. **Preprocessing khusus LSTM (`lstm_preprocessor.joblib`):**
   - Numerik (`Student Age`): `SimpleImputer(strategy="median")` (`median = 16.0`) → `StandardScaler` (`mean = 16.0095`, `scale = 1.4145`).
   - Kategorikal (`Student year`, `Father Degree`, `Mother Degree`, `Education Type`): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`, menghasilkan vektor `16` fitur yang di-*reshape* ke `(batch, 16, 1)`.
   - Jika runtime lokal memakai `scikit-learn 1.9.0` yang tidak dapat mengeksekusi pickle `1.6.1`, `src/model_loader.py` menggunakan fallback deterministik `_ExactLSTMPreprocessor` dengan parameter eksak dari artefak asli.
3. **Serialisasi teks khusus BERT:**
   - Format: `"Student Age: <val> ; Student year: <val> ; Father Degree: <val> ; Mother Degree: <val> ; Education Type: <val>"`
   - Tokenisasi menggunakan `BertTokenizer` dengan `max_length = 128`, `truncation = True`, dan `padding = True`.
4. **Label Mapping:** `0 = Rendah`, `1 = Sedang`, `2 = Tinggi` (konsisten di `label_mapping.json`, `metadata.json`, dan `bert_model/config.json`).

Dataset asli (`data/egypt_education_dataset.csv`) dan seluruh file di `academic_performance_artifacts/` **tidak diubah** selama Phase 9.

---

## Arsitektur Model dan Alur Kerja

```mermaid
flowchart LR
    A["Dataset (50,000 Rows, 16 Cols)"] --> B["Validation & Preprocessing"]
    B --> C1["ColumnTransformer (16 Features)<br/>Reshape (1, 16, 1)"]
    B --> C2["Tabular-to-Text Serialization<br/>BertTokenizer (max_length=128)"]
    C1 --> D1["LSTM Model<br/>(Keras 3 / PyTorch Backend)"]
    C2 --> D2["BERT Model<br/>(bert-base-uncased)"]
    D1 --> E["Raw Softmax Probability Output"]
    D2 --> E
    E --> F["Classification<br/>Rendah / Sedang / Tinggi"]
    F --> G["Explainable AI<br/>(Exact Feature Perturbation)"]
    G --> H["Streamlit Dashboard<br/>(8 Pages)"]
```

Kedua model menggunakan jalur transformasi fitur masing-masing, lalu menghasilkan skor *softmax* terstandarisasi melalui `src/prediction.py` sebelum divisualisasikan dan dianalisis sensitivitas fiturnya di aplikasi Streamlit.

---

## Hasil Eksperimen dan Perbandingan Model

### 1. Metrik Resmi Artefak Produksi (`metrics.json`)

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 Score (Macro) |
|---|---:|---:|---:|---:|
| **LSTM** | `0.3374` | `0.2297` | `0.3374` | `0.2389` |
| **BERT** | `0.3293` | `0.2190` | `0.3293` | `0.2560` |

### 2. Hasil Evaluasi *Live* Phase 9 (`model_evaluation.json`)

| Model | Evaluation Sample | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1 |
|---|---:|---:|---:|---:|---:|
| **LSTM** | `7.500` | `0.3384` | `0.2278` | `0.3384` | `0.2374` |
| **BERT** | `150` | `0.3600` | `0.2442` | `0.3600` | `0.2853` |

> **Catatan Metodologis:**
> - Metrik resmi berasal dari artefak `metrics.json` dan **tidak** diganti oleh hasil *sanity check*.
> - Evaluasi *live* **LSTM** dijalankan pada *stratified test split* `15%` (`n = 7.500`, `seed = 42`).
> - Evaluasi *live* **BERT** hanya merupakan *sanity check* CPU ringan pada `150` sampel terstratifikasi sehingga **tidak boleh** dibandingkan langsung dengan evaluasi `7.500` sampel LSTM.

### 3. Eksperimen Optimasi Pembanding Phase 8 (`experiments/advanced_model_optimization/model_comparison.csv`)

Eksperimen dilakukan dengan pembagian *stratified* `80%` *dev* (`40.000` baris, *5-Fold CV*) dan `20%` *untouched test set* (`10.000` baris, `seed = 42`).

- **Scenario A — Demographic-Only:** 5 fitur demografis → `target_all` (tugas sama dengan artefak BERT/LSTM).
- **Scenario B — Early Academic Prediction:** 5 fitur demografis + `Subject_1–5` → `target_all`.
- **Scenario C — Future Subject Prediction:** 5 fitur demografis + `Subject_1–5` → `target_6_10` (bebas *overlap* target).

| Scenario | Model | Best Config | Test Accuracy | Test Macro F1 |
|---|---|---|---:|---:|
| A | `Dummy_Stratified` *(Baseline)* | `Dummy_Stratified` | `0.3317` | `0.3317` |
| A | `LogisticRegression` | `LR_C0.05` | `0.3347` | `0.3344` |
| A | `RandomForest` | `RF_250_d12` | `0.3348` | `0.3348` |
| A | `CatBoost` | `CB_200_d4_lr0.05` | `0.3333` | `0.1667` |
| A | `BERT (Saved Artifact)` | `saved_bert_base_uncased` | `0.3293` | `0.2560` |
| B | `Dummy_Stratified` *(Baseline)* | `Dummy_Stratified` | `0.3317` | `0.3317` |
| B | `LogisticRegression` | `LR_C2.0` | `0.5873` | `0.5831` |
| B | `RandomForest` | `RF_250_d12` | `0.5742` | `0.5678` |
| B | `CatBoost` | `CB_250_d5_lr0.08` | `0.5846` | `0.5831` |
| C | `Dummy_Stratified` *(Baseline)* | `Dummy_Stratified` | `0.3317` | `0.3317` |
| C | `LogisticRegression` | `LR_C0.05` | `0.3327` | `0.3314` |
| C | `RandomForest` | `RF_300_d6` | `0.3348` | `0.3342` |
| C | `CatBoost` | `CB_250_d5_lr0.08` | `0.3382` | `0.3346` |

> **Peringatan Penting:**
> - **Scenario B** memiliki ***mathematical target overlap*** karena `Subject_1–5` menyusun `50%` rumus rata-rata `target_all` (`Subject_1–5` menyumbang `97,57%` *feature importance* CatBoost). Hasil Scenario B **tidak boleh** disamakan dengan Scenario A maupun Scenario C.
> - Pada **Scenario A**, CatBoost *collapse* ke satu kelas tunggal (`Tinggi`, *recall* `[0.0, 0.0, 1.0]`, Macro F1 `0.1667`).
> - Logistic Regression, Random Forest, dan CatBoost hanya digunakan sebagai **pembanding eksperimen** — **LSTM** dan **BERT** tetap dipertahankan sebagai model utama aplikasi.

---

## Analisis Missing Values (Phase 7A)

Pengujian dilakukan pada seluruh `50.000` baris dengan *Stratified 5-Fold CV* identik (`SimpleImputer` di-*fit* di dalam setiap *training fold*).

| Strategi Imputasi | Model | Accuracy (Mean ± Std) | Macro F1 (Mean ± Std) |
|---|---|---:|---:|
| `most_frequent` *(in-pipeline)* | `Dummy_Stratified` | `0.3355 ± 0.0047` | `0.3355 ± 0.0047` |
| `most_frequent` *(in-pipeline)* | `LogisticRegression` | `0.3350 ± 0.0020` | `0.3344 ± 0.0019` |
| `most_frequent` *(in-pipeline)* | `HistGradientBoosting` | `0.3337 ± 0.0027` | `0.3321 ± 0.0031` |
| `Unknown` *(explicit category)* | `Dummy_Stratified` | `0.3355 ± 0.0047` | `0.3355 ± 0.0047` |
| `Unknown` *(explicit category)* | `LogisticRegression` | `0.3353 ± 0.0013` | `0.3349 ± 0.0014` |
| `Unknown` *(explicit category)* | `HistGradientBoosting` | `0.3338 ± 0.0059` | `0.3324 ± 0.0061` |

- Uji Chi-Square status *missingness* terhadap target tidak signifikan (`Father Degree`: $\chi^2 = 1.0069, p = 0.6044$; `Mother Degree`: $\chi^2 = 0.5187, p = 0.7716$).
- **Kesimpulan:** penggunaan kategori `Unknown` menjaga integritas data tanpa mencampur nilai kosong ke kategori mayoritas, namun tidak memberikan peningkatan performa yang berarti (`Δ Accuracy ≤ 0.0003`).

---

## Mengapa Performa Model Rendah?

Berdasarkan seluruh rangkaian audit statistik dan eksperimen Phase 7–9:

1. **Sinyal prediktif lemah (*weak predictive signal*):** lima fitur demografis tidak menunjukkan hubungan prediktif kuat terhadap kategori prestasi akademik siswa.
2. **Asosiasi fitur–target sangat rendah:** uji statistik pada `data_signal_audit.json` mencatat seluruh `p-value > 0.05` dengan *effect size* mendekati nol (`Cramér's V`: `0.00480`–`0.00841`; ANOVA $\eta^2$: `0.000017`–`0.000065`; korelasi `avg_1_5` vs `avg_6_10`: `r = 0.00495, p = 0.2687`).
3. **Distribusi target seimbang dan baseline ~33,33%:** pembagian *tertile* menghasilkan tiga kelas seimbang (`16.667 / 16.666 / 16.667`), sehingga tebakan acak terstratifikasi sudah berada di sekitar `33,33%`.
4. **Keterbatasan arsitektur LSTM:** fitur yang tersedia bukan urutan temporal, sehingga mekanisme *memory gate* LSTM tidak memperoleh keuntungan yang biasanya muncul pada data *time series*.
5. **Keterbatasan representasi BERT:** serialisasi tabel ke teks pendek tidak menyediakan konteks linguistik yang kaya seperti dokumen bahasa alami.
6. **Bias prediksi kelas pada LSTM (evaluasi *live* Phase 9, `n = 7.500`):**
   - `Recall Rendah`: **`0.1732`**
   - `Recall Sedang`: **`0.8420`**
   - `Recall Tinggi`: **`0.0000`**
   Model terlalu dominan memprediksi kelas `Sedang` dan gagal mengenali kelas `Tinggi`, yang menekan Macro F1 menjadi `0.2374`.
7. **Keterbatasan informasi fitur input:** atribut demografis saja hanya membentuk `1.500` kombinasi unik di antara `50.000` baris (`48.500` baris berbagi kombinasi fitur demografis yang sama).

**Kesimpulan ilmiah:** rendahnya performa model lebih kuat berkaitan dengan keterbatasan sinyal prediktif dari fitur dan representasi data daripada semata-mata kesalahan implementasi aplikasi atau kode model.

---

## Explainable AI (XAI)

EduPredict AI menerapkan **Exact Feature Perturbation (Counterfactual Sensitivity)** pada `src/explainability.py` (serta dukungan opsional `LIME TextExplainer` untuk BERT jika paket `lime` terinstal):
- Setiap fitur dari kelima fitur input diganti secara bergiliran dengan nilai kategori valid lainnya sementara empat fitur lain dipertahankan tetap.
- Perubahan skor dihitung langsung dari *forward pass* model asli sebagai selisih `P(kelas | asli) - P(kelas | perturbasi)` dalam *percentage points*.
- Telah divalidasi berjalan baik untuk **LSTM** dan **BERT** pada Phase 9 (`xai_validation_report.md`).
- **Catatan interpretasi:** angka XAI mencerminkan sensitivitas lokal model terhadap perubahan input, **bukan** bukti hubungan sebab-akibat terhadap prestasi siswa.

---

## Fitur Aplikasi (8 Halaman Streamlit)

1. **Overview (`pages/1_Overview.py`):** ringkasan dataset, status runtime model LSTM & BERT, KPI faktual, grafik perbandingan resmi, dan skema 5 fitur input.
2. **Student Prediction (`pages/2_Student_Prediction.py`):** formulir prediksi interaktif dengan pilihan model **LSTM** atau **BERT**, distribusi skor *softmax* mentah, serta pratinjau teks terserialisasi.
3. **Model Comparison (`pages/3_Model_Comparison.py`):** perbandingan artefak resmi (**LSTM & BERT**) yang dipisahkan secara tegas dari bagian **Optimization Experiments (Separate)**.
4. **Explainable AI (`pages/4_Explainable_AI.py`):** analisis sensitivitas lokal *Exact Feature Perturbation* per profil siswa.
5. **Dataset Explorer (`pages/5_Dataset_Explorer.py`):** eksplorasi dataset melalui upload CSV atau path lokal (mendeteksi otomatis `data/egypt_education_dataset.csv`), filter, pencarian, analisis *missing value*, grafik distribusi, dan ekspor CSV.
6. **Model Information (`pages/6_Model_Information.py`):** dokumentasi metadata, pembagian data (`70% / 15% / 15%`), arsitektur BERT & LSTM, dan keterbatasan model.
7. **About EduPredict (`pages/7_About_EduPredict.py`):** prinsip desain, catatan penggunaan bertanggung jawab, dan daftar teknologi.
8. **Data Signal Audit (`pages/8_Data_Signal_Audit.py`):** visualisasi lengkap audit statistik (`50.000 × 16`), *heatmap* korelasi Pearson, uji Chi-Square/ANOVA/Mutual Information, benchmark CV *error bar*, *confusion matrix*, dan *permutation test*.

---

## Teknologi yang Digunakan

Berdasarkan `requirements.txt` dan environment lokal terverifikasi:
- **Bahasa & UI:** Python (`3.12`), Streamlit
- **Machine Learning & Deep Learning:** PyTorch, Hugging Face Transformers (`BERT`), Keras 3 (`LSTM` dengan backend `PyTorch` atau TensorFlow), Scikit-learn (`1.6.1` di-pin di `requirements.txt`), Joblib
- **Data & Visualisasi:** Pandas, NumPy, Plotly, `h5py`, `safetensors`, `huggingface-hub`
- **Eksperimen Pembanding (opsional/terpisah):** CatBoost, SciPy

---

## Struktur Proyek

```text
UAP_ML/
├── app.py
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── config.toml
├── assets/
│   └── styles.css
├── data/
│   └── egypt_education_dataset.csv       # Lokal, tidak di-commit
├── academic_performance_artifacts/
│   └── academic_performance_artifacts/
│       ├── label_mapping.json
│       ├── lstm_model.keras
│       ├── lstm_preprocessor.joblib
│       ├── metadata.json
│       ├── metrics.json
│       ├── model_comparison.csv
│       └── bert_model/
│           ├── config.json
│           ├── model.safetensors         # 417.67 MB (diabaikan .gitignore)
│           ├── tokenizer.json
│           ├── tokenizer_config.json
│           └── training_args.bin
├── src/
│   ├── config.py
│   ├── model_loader.py
│   ├── preprocessing.py
│   ├── prediction.py
│   ├── evaluation.py
│   ├── explainability.py
│   ├── signal_audit.py
│   ├── data_loader.py
│   ├── visualization.py
│   └── ui.py
├── pages/
│   ├── 1_Overview.py
│   ├── 2_Student_Prediction.py
│   ├── 3_Model_Comparison.py
│   ├── 4_Explainable_AI.py
│   ├── 5_Dataset_Explorer.py
│   ├── 6_Model_Information.py
│   ├── 7_About_EduPredict.py
│   └── 8_Data_Signal_Audit.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_prediction.py
└── experiments/
    ├── model_optimization/
    ├── missing_value_analysis/
    ├── target_predictability/
    ├── advanced_model_optimization/
    └── phase_9_model_preservation/
```

---

## Instalasi dan Penggunaan (Windows PowerShell)

```powershell
git clone https://github.com/Prakosoadrian/UAP_ML.git
cd UAP_ML

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

python -m unittest discover -s tests -v
python -m compileall -q app.py src pages tests

streamlit run app.py
```

---

## Model Artifacts dan Deployment

- `src/config.py` menyelesaikan lokasi artefak secara otomatis (baik struktur datar `academic_performance_artifacts/` maupun bersarang `academic_performance_artifacts/academic_performance_artifacts/`).
- File `bert_model/model.safetensors` berukuran **417,67 MB** sehingga melampaui batas 100 MB GitHub dan sudah dikecualikan di `.gitignore`.
- Untuk deployment **Streamlit Community Cloud**:
  1. Unggah isi folder `bert_model/` ke repository **Hugging Face Hub** (misalnya `Prakosoadrian/edupredict-bert`).
  2. Hubungkan repository GitHub `Prakosoadrian/UAP_ML` (branch `main`, entrypoint `app.py`).
  3. Tambahkan secret berikut pada pengaturan **Streamlit Secrets**:
     ```toml
     EDUPREDICT_HF_BERT_REPO = "Prakosoadrian/edupredict-bert"
     ```
  4. `src/model_loader.py` akan membaca `EDUPREDICT_HF_BERT_REPO` melalui *environment variable* maupun `st.secrets`, lalu mengunduh serta meng-cache bobot BERT menggunakan `st.cache_resource`.

---

## Keterbatasan dan Pengembangan Selanjutnya

**Keterbatasan:**
- Sinyal prediktif fitur demografis sangat lemah sehingga akurasi berada di sekitar *baseline* `33,33%`.
- Karakteristik data tabular statis tidak sesuai dengan keunggulan temporal alami LSTM.
- Representasi *tabular-to-text* membatasi kinerja kontekstual BERT.
- Model LSTM menunjukkan bias prediksi kuat ke kelas `Sedang` (*recall* `Tinggi = 0.0000` pada evaluasi `n = 7.500`).
- Skor *softmax* mentah belum melalui kalibrasi probabilitas.

**Rekomendasi:**
- Menggunakan dataset pendidikan dunia nyata dengan fitur akademik historis dan perilaku belajar yang berkorelasi jelas.
- Menguji strategi penyeimbangan prediksi kelas dan kalibrasi probabilitas (*temperature scaling* / *Platt scaling*).
- Melakukan validasi eksternal lintas sekolah/periode sambil tetap mempertahankan **LSTM** dan **BERT** untuk pengembangan lanjutan.

---

## Status Proyek (Phase 2–9)

| Phase | Ringkasan | Status |
|---|---|:---:|
| **Phase 2–6** | Pembangunan aplikasi multipage EduPredict AI, integrasi BERT & XAI, dan halaman **Data Signal Audit** (`8` halaman Streamlit) | Selesai |
| **Phase 7A** | *Missing Value Preprocessing & Impact Analysis* (`50.000` baris, `most_frequent` vs `Unknown`, 5-Fold CV) | Selesai |
| **Phase 7B** | *Target Predictability & Dataset Structure Investigation* (verifikasi tertile, Pearson/Spearman, regresi & klasifikasi, KS & *permutation test*) | Selesai |
| **Phase 8** | *Lightweight Advanced Model Optimization* (Logistic Regression, Random Forest, CatBoost vs BERT pada Skenario A, B, C) | Selesai |
| **Phase 9** | *Model Preservation, Validation & Optimization*: **LSTM Ready**, **BERT Ready**, unit test **9/9 lulus**, `compileall` bersih, `AppTest` **8/8 halaman lulus**, XAI tervalidasi untuk kedua model, tanpa training ulang, serta artefak & dataset asli tidak diubah | Selesai |

---

## Penulis

**Vinito Adrian Prakoso**  
Informatika  
Fakultas Teknik  
Universitas Muhammadiyah Malang  

Repository: https://github.com/Prakosoadrian/UAP_ML
