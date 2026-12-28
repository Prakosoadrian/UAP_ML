import json
from pathlib import Path
import pandas as pd
import streamlit as st
import torch
from core import *

st.set_page_config(page_title="Analitik Prestasi Siswa", layout="wide")

@st.cache_resource(show_spinner="Memuat model...")
def load():
    model = BertLSTM()
    model.load_state_dict(torch.load("model.pt", map_location="cpu"), strict=False)
    return model.eval(), tokenizer()

st.title("Analitik Prestasi Akademik Siswa")
st.caption("Klasifikasi tingkat prestasi akademik siswa menggunakan BERT dan LSTM")
if not Path("model.pt").exists() or not Path("metrics.json").exists():
    st.error("model.pt atau metrics.json belum ada. Jalankan train.py terlebih dahulu.")
    st.stop()
metrics = json.loads(Path("metrics.json").read_text())
model, tok = load()
single, batch, perf = st.tabs(["Prediksi siswa", "Prediksi massal", "Kinerja model"])

with single, st.form("siswa"):
    degrees = ["High School", "Bachelor", "Master", "PhD", "Unknown"]
    show = lambda x: "Tidak diketahui" if x == "Unknown" else x
    a, b, c = st.columns(3)
    age = a.number_input("Usia", 14, 18, 16)
    year = b.selectbox("Tingkat kelas", ["Year 9", "Year 10", "Year 11", "Year 12"])
    program = c.selectbox("Jenis pendidikan", ["IB", "IGCSE", "Thanweya"])
    father = a.selectbox("Pendidikan ayah", degrees, format_func=show)
    mother = b.selectbox("Pendidikan ibu", degrees, format_func=show)
    st.subheader("Nilai mata pelajaran")
    cols = st.columns(4)
    scores = [cols[i % 4].number_input(f"Mata pelajaran {i+1}", 0.0, 100.0, 75.0) for i in range(7)]
    if st.form_submit_button("Klasifikasikan", type="primary"):
        row = dict(zip(PROFILE + FEATURES, [age, year, father, mother, program] + scores))
        prob = predict(model, tok, pd.DataFrame([row]))[0]
        st.metric("Perkiraan tingkat prestasi", LABELS[prob.argmax()])
        for name, p in zip(LABELS, prob):
            st.progress(float(p), text=f"{name}: {p:.1%}")

with batch:
    file = st.file_uploader("Unggah CSV (format kolom sama dengan dataset, maks. 1.000 baris)", type="csv")
    if file:
        try:
            raw = pd.read_csv(file)
            data = clean(raw.head(1000))
            if data.empty:
                raise ValueError("Tidak ada baris yang valid.")
            with st.spinner("Memproses..."):
                prob = predict(model, tok, data)
            data["Prediksi"] = [LABELS[i] for i in prob.argmax(1)]
            data["Keyakinan"] = prob.max(1).round(3)
            st.write(f"{len(data)} dari {len(raw)} baris diproses.")
            st.bar_chart(data["Prediksi"].value_counts())
            st.dataframe(data, hide_index=True)
            st.download_button("Unduh hasil", data.to_csv(index=False), "hasil_prediksi.csv")
        except ValueError as e:
            st.error(str(e))

with perf:
    a, b, c = st.columns(3)
    a.metric("Akurasi uji", f"{metrics['accuracy']:.1%}")
    b.metric("F1 makro", f"{metrics['f1']:.1%}")
    c.metric("Akurasi pembanding (regresi logistik)", f"{metrics['baseline_accuracy']:.1%}")
    low, high = metrics["thresholds"]
    st.write(f"Label dari rata-rata 10 mata pelajaran: Rendah ≤ {low:.2f}, Sedang ≤ {high:.2f}, "
             "Tinggi di atasnya. Model hanya menerima 7 nilai pertama dan profil siswa.")
    st.subheader("Laporan per kelas")
    st.dataframe(pd.DataFrame(metrics["report"]).T.loc[LABELS].round(3))
    st.subheader("Confusion matrix (baris: aktual, kolom: prediksi)")
    st.dataframe(pd.DataFrame(metrics["confusion"], index=LABELS, columns=LABELS))
    st.subheader("Riwayat pelatihan")
    st.line_chart(pd.DataFrame(metrics["history"]).set_index("epoch"))
