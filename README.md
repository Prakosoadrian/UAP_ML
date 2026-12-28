# Klasifikasi Tingkat Prestasi Akademik Siswa menggunakan BERT dan LSTM

Aplikasi web berbasis Streamlit untuk mengklasifikasikan tingkat prestasi akademik siswa ke dalam tiga kelas (`Rendah`, `Sedang`, dan `Tinggi`) menggunakan arsitektur hibrida BERT (`bert-base-uncased`) dan Bidirectional LSTM (BiLSTM), dilengkapi pembanding (*baseline*) regresi logistik.

![Streamlit](https://img.shields.io/badge/Streamlit-App-14507A)
![Python](https://img.shields.io/badge/Python-3.x-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-BERT%20%2B%20BiLSTM-EE4C2C)
![Akurasi Uji](https://img.shields.io/badge/Akurasi%20Uji-67.35%25-14507A)

## Daftar Isi

1. [Ringkasan Proyek dan Konteks Akademik](#ringkasan-proyek-dan-konteks-akademik)
2. [Dataset](#dataset)
3. [Preprocessing dan Pembuatan Label](#preprocessing-dan-pembuatan-label)
4. [Arsitektur Model dan Konfigurasi Pelatihan](#arsitektur-model-dan-konfigurasi-pelatihan)
5. [Hasil Evaluasi](#hasil-evaluasi)
6. [Perbandingan dengan Baseline Regresi Logistik](#perbandingan-dengan-baseline-regresi-logistik)
7. [Analisis Kesalahan](#analisis-kesalahan)
8. [Keterbatasan](#keterbatasan)
9. [Fitur Aplikasi, Instalasi, dan Cara Menjalankan](#fitur-aplikasi-instalasi-dan-cara-menjalankan)
10. [Demo, Struktur Folder, Teknologi, dan Penyusun](#demo-struktur-folder-teknologi-dan-penyusun)

## Ringkasan Proyek dan Konteks Akademik

Proyek ini dikembangkan untuk memenuhi tugas pada mata kuliah [MATA_KULIAH] di [INSTITUSI]. Sistem memproses data profil siswa dan sebagian nilai mata pelajaran ke dalam representasi teks terstruktur, lalu memprediksi tingkat prestasi akademik siswa secara keseluruhan menjadi tiga kategori: `Rendah`, `Sedang`, dan `Tinggi`.

Alur kerja utama proyek terbagi menjadi tiga file kode:

- `core.py`: fungsi pembersihan data, konversi tabular ke teks, tokenisasi BERT, definisi kelas model `BertLSTM`, dan fungsi inferensi.
- `train.py`: skrip pelatihan, pembagian data, pelabelan berbasis kuantil data latih, evaluasi model utama dan baseline regresi logistik, serta penyimpanan `model.pt` dan `metrics.json`.
- `app.py`: antarmuka Streamlit untuk prediksi tunggal, prediksi massal melalui CSV, dan penayangan metrik kinerja model.

## Dataset

Data disimpan dalam file `egypt_education_dataset.csv` dengan sumber: [SUMBER_DATASET].

### Ukuran dan Struktur

- Jumlah baris awal: 50.000 baris.
- Jumlah kolom: 16 kolom.
- Jumlah baris duplikat: 0 baris.
- Jumlah baris setelah pembersihan (`clean()` pada `core.py`): 50.000 baris.

Daftar kolom pada dataset:

| Kelompok | Nama Kolom | Keterangan |
| :--- | :--- | :--- |
| Identitas (tidak dipakai model) | `Student Name` | Nama siswa |
| Profil (input model) | `Student Age`, `Student year`, `Father Degree`, `Mother Degree`, `Education Type` | Usia (14-18), tingkat kelas (`Year 9`-`Year 12`), pendidikan ayah dan ibu, jenis pendidikan (`IB`, `IGCSE`, `Thanweya`) |
| Nilai input (input model) | `Subject_1` sampai `Subject_7` | 7 nilai mata pelajaran pertama (rentang 20,00-100,00) |
| Nilai tambahan (hanya untuk label) | `Subject_8` sampai `Subject_10` | 3 nilai mata pelajaran terakhir (rentang 20,00-100,00) |

### Nilai Kosong

- Tidak terdapat string kosong (`""`) pada seluruh kolom.
- Ketika dibaca dengan `pandas.read_csv()` secara default, string literal `"None"` pada kolom pendidikan orang tua diinterpretasikan sebagai `NaN`:
  - `Father Degree`: 10.040 nilai kosong (`NaN` / `"None"`).
  - `Mother Degree`: 10.090 nilai kosong (`NaN` / `"None"`).
- Kolom lainnya tidak memiliki nilai kosong (0).
- Pada tahap pembersihan di `core.py`, nilai kosong pada `Father Degree` dan `Mother Degree` diisi dengan `"Unknown"`.

### Pembagian Data

Pembagian data dilakukan menggunakan `train_test_split` dari `scikit-learn` dengan `random_state=42`:

1. 70% data latih dan 30% data sementara.
2. Data sementara dibagi dua sama besar (masing-masing 15%) menjadi data validasi dan data uji.

| Subset | Jumlah Baris | Proporsi | `Rendah` | `Sedang` | `Tinggi` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Train | 35.000 | 70% | 11.667 | 11.666 | 11.667 |
| Validation | 7.500 | 15% | 2.489 | 2.519 | 2.492 |
| Test | 7.500 | 15% | 2.593 | 2.433 | 2.474 |

## Preprocessing dan Pembuatan Label

### Pembersihan Data (`core.py`)

Tahapan fungsi `clean(df)` meliputi:

1. Memastikan seluruh kolom profil (`PROFILE`) dan 7 fitur nilai (`FEATURES`) tersedia.
2. Mengisi nilai kosong pada `Father Degree` dan `Mother Degree` dengan `"Unknown"`.
3. Mengonversi `Subject_1` sampai `Subject_7` ke numerik (`errors="coerce"`).
4. Menghapus baris yang memiliki nilai kosong pada kolom profil atau `Subject_1` sampai `Subject_7`.
5. Menyaring baris agar seluruh nilai `Subject_1` sampai `Subject_7` berada pada rentang 0 sampai 100.

Pada `train.py`, pembersihan diawali dengan `drop_duplicates()`.

### Pembuatan Label dan Ambang Kelas

Label target dihitung dari rata-rata seluruh 10 mata pelajaran (`Subject_1` sampai `Subject_10`). Untuk menghindari kebocoran data (*data leakage*), batas kelas dihitung hanya dari data latih menggunakan kuantil 1/3 dan 2/3 (`train["avg"].quantile([1/3, 2/3])`).

Berdasarkan `metrics.json`:

- Ambang bawah (`low`): `72.8027` (tepatnya `72.80270359199784`).
- Ambang atas (`high`): `76.7313` (tepatnya `76.73126227838102`).

Aturan pelabelan pada `train.py`:

- `Rendah`: rata-rata 10 mata pelajaran <= `72.80`.
- `Sedang`: rata-rata 10 mata pelajaran > `72.80` dan <= `76.73`.
- `Tinggi`: rata-rata 10 mata pelajaran > `76.73`.

### Alasan Pembatasan Input menjadi 7 Nilai Pertama

Model hanya menerima profil siswa dan 7 nilai pertama (`Subject_1` sampai `Subject_7`), sedangkan label ditentukan oleh rata-rata 10 mata pelajaran (`Subject_1` sampai `Subject_10`). Pembatasan ini dilakukan untuk mencegah model sekadar menghitung ulang rata-rata aritmetika secara langsung dari seluruh komponen pembentuk label, sehingga tugas klasifikasi menguji kemampuan model memperkirakan tingkat prestasi akhir dari informasi nilai yang parsial.

### Format dan Contoh Kalimat Input untuk BERT

Fungsi `to_text()` pada `core.py` mengubah setiap baris tabular menjadi kalimat teks berbahasa Inggris dengan nilai mata pelajaran yang dibulatkan (`round()`), lalu ditokenisasi dengan `bert-base-uncased` pada `max_length=64` (`padding="max_length"`, `truncation=True`).

Contoh baris pertama dari `egypt_education_dataset.csv`:

- Profil: usia `18`, tingkat kelas `Year 9`, jenis pendidikan `IB`, pendidikan ayah `High School`, pendidikan ibu `High School`.
- Nilai `Subject_1` sampai `Subject_7`: `72.24`, `85.93`, `65.70`, `84.16`, `78.18`, `50.58`, `70.07`.
- Nilai `Subject_8` sampai `Subject_10` (tidak masuk ke input): `80.29`, `72.71`, `59.08`.
- Rata-rata 10 mata pelajaran: `71.89` (kelas aktual: `Rendah`).

Kalimat input yang dihasilkan oleh `to_text()`:

```text
age 18, Year 9, program IB, father High School, mother High School. scores 72 86 66 84 78 51 70
```

## Arsitektur Model dan Konfigurasi Pelatihan

### Diagram Arsitektur (`BertLSTM` pada `core.py`)

```text
Input Teks (max_length = 64)
        |
        v
Tokenizer: bert-base-uncased
  (input_ids, attention_mask)
        |
        v
BERT Encoder (bert-base-uncased)
  - 10 lapisan encoder awal dibekukan (requires_grad = False)
  - 2 lapisan encoder terakhir di-fine-tune (requires_grad = True)
  - Output: last_hidden_state [batch, 64, 768]
        |
        v
pack_padded_sequence (berdasarkan panjang attention_mask)
        |
        v
Bidirectional LSTM
  - input_size = 768, hidden_size = 128, bidirectional = True
  - Konkatenasi hidden state akhir dua arah: [h[0], h[1]] -> [batch, 256]
        |
        v
Dropout (p = 0.3)
        |
        v
Linear (256 -> 3)
        |
        v
Logits 3 Kelas: Rendah, Sedang, Tinggi
```

Model hanya menyimpan parameter yang dilatih (`trained_state()`) ke `model.pt`.

### Konfigurasi Pelatihan (`train.py`)

| Parameter | Nilai |
| :--- | :--- |
| Model pra-latih | `bert-base-uncased` |
| Panjang token maksimum (`MAX_LEN`) | 64 |
| Seed PyTorch | 42 |
| Batch size (latih & inferensi) | 64 |
| Jumlah epoch | 6 |
| Optimizer | `AdamW` |
| Learning rate BERT (2 lapisan akhir) | `2e-5` |
| Learning rate BiLSTM & classification head | `1e-3` |
| Loss function | `CrossEntropyLoss` |
| Gradient clipping | `max_norm = 1.0` |
| Kriteria checkpoint terbaik (`model.pt`) | `val_f1` (F1 makro validasi) tertinggi |
| Perangkat | `cuda` jika tersedia, selain itu `cpu` |

## Hasil Evaluasi

Evaluasi dilakukan pada data uji berjumlah 7.500 sampel menggunakan checkpoint terbaik dari epoch ke-3 (berdasarkan `val_f1` tertinggi pada data validasi).

### Ringkasan Metrik Utama

| Metrik | Nilai |
| :--- | :---: |
| Akurasi uji (`accuracy`) | 67,35% (`0.6735`) |
| F1 makro (`f1`) | 67,56% (`0.6756`) |
| Macro avg precision | `0.6815` |
| Macro avg recall | `0.6721` |
| Weighted avg F1 | `0.6774` |

### Laporan per Kelas

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Rendah` | 0.757 | 0.726 | 0.741 | 2.593 |
| `Sedang` | 0.515 | 0.578 | 0.545 | 2.433 |
| `Tinggi` | 0.773 | 0.712 | 0.741 | 2.474 |
| Macro Avg | 0.681 | 0.672 | 0.676 | 7.500 |
| Weighted Avg | 0.684 | 0.673 | 0.677 | 7.500 |

### Riwayat Pelatihan

| Epoch | Training Loss | Validation Macro F1 (`val_f1`) | Catatan |
| :---: | :---: | :---: | :--- |
| 1 | 0.7761 | 0.6621 | - |
| 2 | 0.7334 | 0.6547 | - |
| 3 | 0.7168 | 0.6736 | Disimpan ke `model.pt` |
| 4 | 0.7099 | 0.6571 | - |
| 5 | 0.7011 | 0.6608 | - |
| 6 | 0.6977 | 0.6726 | - |

![Grafik Riwayat Pelatihan](assets/training_history.png)

### Confusion Matrix (Data Uji, n = 7.500)

Baris menunjukkan kelas aktual dan kolom menunjukkan kelas prediksi:

| Aktual \ Prediksi | `Rendah` | `Sedang` | `Tinggi` | Total Aktual |
| :--- | :---: | :---: | :---: | :---: |
| `Rendah` | 1.882 | 657 | 54 | 2.593 |
| `Sedang` | 562 | 1.407 | 464 | 2.433 |
| `Tinggi` | 43 | 669 | 1.762 | 2.474 |
| Total Prediksi | 2.487 | 2.733 | 2.280 | 7.500 |

![Confusion Matrix Data Uji](assets/confusion_matrix.png)

## Perbandingan dengan Baseline Regresi Logistik

Sebagai pembanding, `train.py` melatih pipeline `StandardScaler` + `LogisticRegression(max_iter=1000)` hanya menggunakan fitur numerik `Subject_1` sampai `Subject_7` (tanpa kolom profil siswa).

| Model | Fitur Input | Akurasi Uji |
| :--- | :--- | :---: |
| Regresi Logistik (Baseline) | `Subject_1` sampai `Subject_7` | 67,65% (`0.6765`) |
| `BertLSTM` (Model Utama) | Profil siswa + `Subject_1` sampai `Subject_7` (teks) | 67,35% (`0.6735`) |

Baseline regresi logistik memperoleh akurasi lebih tinggi sebesar 0,31 poin persentase (`0.0031`) dibandingkan model `BertLSTM`. Hasil ini menunjukkan bahwa untuk data numerik tabular yang labelnya ditentukan dari rata-rata 10 mata pelajaran, model linier sederhana sudah lebih baik dibandingkan model bahasa berbasis transformer + BiLSTM dengan input teks nilai yang dibulatkan.

## Analisis Kesalahan

Dari 7.500 sampel data uji:

- Prediksi benar: 5.051 sampel (67,35%).
- Prediksi salah: 2.449 sampel (32,65%).

Rincian kesalahan berdasarkan confusion matrix:

| Pola Kesalahan (Aktual -> Prediksi) | Jumlah | Persentase dari Total Kesalahan |
| :--- | :---: | :---: |
| `Tinggi` -> `Sedang` | 669 | 27,32% |
| `Rendah` -> `Sedang` | 657 | 26,83% |
| `Sedang` -> `Rendah` | 562 | 22,95% |
| `Sedang` -> `Tinggi` | 464 | 18,95% |
| `Rendah` -> `Tinggi` | 54 | 2,20% |
| `Tinggi` -> `Rendah` | 43 | 1,76% |

Pola utama yang terlihat:

1. Sebagian besar kesalahan (2.352 dari 2.449 kesalahan, atau 96,04%) terjadi pada kelas yang bertetangga (`Rendah`-`Sedang` dan `Sedang`-`Tinggi`).
2. Kesalahan ekstrem (`Rendah` -> `Tinggi` dan `Tinggi` -> `Rendah`) berjumlah 97 sampel, atau 3,96% dari total kesalahan (1,29% dari seluruh data uji).
3. Kelas `Sedang` memiliki kinerja terendah (precision 0,515; recall 0,578; F1-score 0,545) karena rentang nilainya sempit, yaitu antara `72.80` dan `76.73` (lebar sekitar 3,93 poin). Tanpa mengetahui 3 nilai terakhir (`Subject_8` sampai `Subject_10`), sampel di sekitar ambang batas mudah berpindah kelas.
4. Model cenderung sedikit lebih sering memprediksi kelas `Sedang` (2.733 prediksi dibanding 2.433 aktual), terutama dari sampel `Rendah` (657) dan `Tinggi` (669) yang jatuh di dekat batas kelas.

## Keterbatasan

1. **Label dibentuk langsung dari nilai mata pelajaran.** Kelas `Rendah`, `Sedang`, dan `Tinggi` bukan berasal dari indikator prestasi eksternal, melainkan dari pembagian kuantil rata-rata `Subject_1` sampai `Subject_10`. Dengan demikian, tugas model pada dasarnya adalah menaksir apakah rata-rata 10 nilai berada di bawah atau di atas ambang tertentu berdasarkan 7 nilai pertama.
2. **Dataset terindikasi sintetis.** Pemeriksaan statistik pada `egypt_education_dataset.csv` menunjukkan:
   - Korelasi Pearson antar pasangan mata pelajaran berada pada rentang `-0.0123` hingga `0.0097` (rata-rata `0.0008`, rata-rata nilai absolut `0.0035`), sehingga nilai antar mata pelajaran hampir sepenuhnya independen satu sama lain.
   - Seluruh 10 mata pelajaran memiliki distribusi yang hampir identik: rata-rata berkisar `74.61` sampai `74.79`, simpangan baku `14.33` sampai `14.41`, nilai minimum tepat `20.0`, dan nilai maksimum tepat `100.0` (masing-masing mata pelajaran memiliki antara 2.323 hingga 2.422 baris yang tepat bernilai `100.0`).
   - Variabel profil tersebar hampir merata: usia 14-18 masing-masing sekitar 9.943-10.102 baris; `Student year` 12.346-12.669 baris per kategori; `Education Type` 16.478-16.977 baris per kategori; serta `Father Degree` dan `Mother Degree` (termasuk `"Unknown"`) sekitar 9.718-10.197 baris per kategori.
3. **Nilai parsial bukan urutan waktu.** Urutan `Subject_1` sampai `Subject_7` merepresentasikan daftar mata pelajaran parsial, bukan deret waktu (*time series*). Oleh karena itu, sifat sekuensial pada BiLSTM tidak memodelkan perkembangan akademik lintas semester, dan pembulatan nilai ke bilangan bulat saat diubah menjadi teks berpotensi menghilangkan sedikit ketelitian numerik di dekat batas kelas.
4. **Ketidakpastian akibat 3 mata pelajaran yang tidak diamati.** Karena korelasi antar mata pelajaran mendekati nol, nilai `Subject_8` sampai `Subject_10` tidak dapat diprediksi dari `Subject_1` sampai `Subject_7`, sehingga terdapat batas atas alami pada akurasi prediksi.

## Fitur Aplikasi, Instalasi, dan Cara Menjalankan

### Fitur Aplikasi (`app.py`)

Aplikasi Streamlit memiliki tiga tab:

1. **Prediksi siswa**: formulir input satu siswa (usia 14-18, tingkat kelas `Year 9`-`Year 12`, jenis pendidikan `IB`/`IGCSE`/`Thanweya`, pendidikan ayah dan ibu termasuk opsi `Tidak diketahui`, serta 7 nilai mata pelajaran 0-100). Output menampilkan kelas prediksi dan probabilitas untuk masing-masing kelas.
2. **Prediksi massal**: unggah file CSV dengan format kolom yang sama dengan dataset (maksimal 1.000 baris pertama yang diproses). Menampilkan jumlah baris valid, grafik batang distribusi prediksi, tabel hasil dengan kolom `Prediksi` dan `Keyakinan`, serta tombol unduh `hasil_prediksi.csv`.
3. **Kinerja model**: menampilkan akurasi uji, F1 makro, akurasi baseline regresi logistik, ambang kelas, tabel laporan per kelas, confusion matrix, dan grafik riwayat pelatihan dari `metrics.json`.

### Instalasi

Dependensi pada `requirements.txt`:

- `streamlit`
- `pandas`
- `torch`
- `transformers`
- `scikit-learn`

Langkah instalasi:

```bash
pip install -r requirements.txt
```

Untuk menjalankan ulang skrip pembuatan grafik (`make_assets.py`), diperlukan `matplotlib` dan `numpy`.

### Cara Menjalankan

1. (Opsional, jika `model.pt` atau `metrics.json` belum ada) Latih model terlebih dahulu:

   ```bash
   python train.py
   ```

2. (Opsional) Buat ulang grafik pada folder `assets/` dari `metrics.json`:

   ```bash
   python make_assets.py
   ```

3. Jalankan aplikasi Streamlit:

   ```bash
   streamlit run app.py
   ```

Catatan: `app.py` akan menampilkan pesan error dan berhenti jika `model.pt` atau `metrics.json` tidak ditemukan. Saat dijalankan pertama kali, tokenizer dan bobot dasar `bert-base-uncased` akan diunduh oleh `transformers` jika belum tersedia di cache lokal.

## Demo, Struktur Folder, Teknologi, dan Penyusun

### Demo

Tautan aplikasi Streamlit: [LINK_STREAMLIT]

### Struktur Folder

```text
proyek_prestasi_siswa/
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── confusion_matrix.png
│   └── training_history.png
├── app.py
├── core.py
├── egypt_education_dataset.csv
├── make_assets.py
├── metrics.json
├── model.pt
├── README.md
├── requirements.txt
└── train.py
```

### Teknologi

- Bahasa pemrograman: Python
- Pembelajaran mendalam & NLP: PyTorch, Hugging Face `transformers` (`bert-base-uncased`)
- Pengolahan data & baseline: `pandas`, `scikit-learn`
- Antarmuka web: Streamlit (konfigurasi tema pada `.streamlit/config.toml`)
- Visualisasi aset README: `matplotlib`, `numpy`

### Penyusun

| Keterangan | Informasi |
| :--- | :--- |
| Nama | [Vinito Adrian Prakoso] |
| NIM | [202310370311269] |

