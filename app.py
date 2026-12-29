import json
from pathlib import Path
import pandas as pd
import streamlit as st
import torch
from core import *

st.set_page_config(page_title="Analitik Prestasi Siswa", layout="wide")

COLORS = {"Rendah": "#B4541F", "Sedang": "#1F5F99", "Tinggi": "#1E7A55"}
st.markdown("""
<style>
.block-container {max-width:1180px; padding-top:4rem;}
.masthead {background:#10314F; color:#fff; padding:28px 32px; border-radius:6px; margin-bottom:12px;}
.masthead h1 {color:#fff; font-size:2rem; margin:0; padding:0;}
.masthead p {color:#C9D7E5; margin:6px 0 0;}
.verdict {border-left:6px solid var(--c); background:#F5F7F9; padding:16px 20px; margin-bottom:18px;}
.verdict b {display:block; font-size:2.2rem; color:var(--c); line-height:1.2;}
.row {display:flex; justify-content:space-between; font-size:.92rem; margin-top:12px;}
.track {height:8px; background:#E4E9EE; border-radius:2px;}
.fill {height:8px; border-radius:2px;}
</style>
<div class="masthead"><h1>Analitik Prestasi Akademik Siswa</h1>
<p>Klasifikasi tingkat prestasi akademik siswa menggunakan BERT dan LSTM</p></div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Memuat model BERT dan LSTM...")
def load():
    model = BertLSTM()
    model.load_state_dict(torch.load("model.pt", map_location="cpu"), strict=False)
    return model.eval(), tokenizer()

if not Path("model.pt").exists() or not Path("metrics.json").exists():
    st.error("model.pt atau metrics.json belum ada. Jalankan train.py terlebih dahulu.")
    st.stop()
metrics = json.loads(Path("metrics.json").read_text())
model, tok = load()

single, batch, perf = st.tabs(["Prediksi siswa", "Prediksi massal", "Kinerja model"])

with single:
    left, right = st.columns([3, 2], gap="large")
    degrees = ["High School", "Bachelor", "Master", "PhD", "Unknown"]
    show = lambda x: "Tidak diketahui" if x == "Unknown" else x
    with left, st.form("siswa"):
        st.markdown("#### Profil siswa")
        a, b = st.columns(2)
        age = a.number_input("Usia", 14, 18, 16)
        year = b.selectbox("Tingkat kelas", ["Year 9", "Year 10", "Year 11", "Year 12"])
        program = a.selectbox("Jenis pendidikan", ["IB", "IGCSE", "Thanweya"])
        father = b.selectbox("Pendidikan ayah", degrees, format_func=show)
        mother = a.selectbox("Pendidikan ibu", degrees, format_func=show)
        st.markdown("#### Nilai mata pelajaran")
        cols = st.columns(4)
        scores = [cols[i % 4].number_input(f"Pelajaran {i+1}", 0, 100, 75) for i in range(7)]
        submit = st.form_submit_button("Klasifikasikan", type="primary", use_container_width=True)

    with right, st.container(border=True):
        st.markdown("#### Hasil klasifikasi")
        if not submit:
            st.write("Isi profil dan nilai siswa, lalu tekan Klasifikasikan.")
        else:
            row = dict(zip(PROFILE + FEATURES, [age, year, father, mother, program] + scores))
            frame = pd.DataFrame([row])
            with st.spinner("BERT membaca data, LSTM mengklasifikasikan..."):
                prob = predict(model, tok, frame)[0]
            name = LABELS[prob.argmax()]
            bars = "".join(
                f'<div class="row"><span>{n}</span><span>{p:.1%}</span></div>'
                f'<div class="track"><div class="fill" style="width:{p*100:.1f}%;background:{COLORS[n]}"></div></div>'
                for n, p in zip(LABELS, prob))
            st.markdown(f'<div class="verdict" style="--c:{COLORS[name]}">Tingkat prestasi<b>{name}</b></div>{bars}',
                        unsafe_allow_html=True)
            st.markdown("##### Cara model memproses")
            st.markdown("1. Data siswa diubah menjadi kalimat.\n"
                        "2. BERT mengubah setiap token menjadi vektor berukuran 768.\n"
                        "3. LSTM dua arah membaca urutan vektor tersebut.\n"
                        "4. Lapisan klasifikasi menghitung peluang tiga kelas.")
            st.caption("Kalimat yang dibaca BERT")
            st.code(to_text(frame)[0], language=None, wrap_lines=True)

with batch:
    file = st.file_uploader("Unggah CSV dengan kolom seperti dataset (maks. 1.000 baris diproses)", type="csv")
    if file:
        try:
            raw = pd.read_csv(file)
            data = clean(raw.head(1000))
            if data.empty:
                raise ValueError("Tidak ada baris yang valid.")
            with st.spinner("Memproses dengan BERT dan LSTM..."):
                prob = predict(model, tok, data)
            data["Prediksi"] = [LABELS[i] for i in prob.argmax(1)]
            data["Keyakinan"] = prob.max(1).round(3)
            counts = data["Prediksi"].value_counts()
            for col, n in zip(st.columns(3), LABELS):
                col.metric(n, int(counts.get(n, 0)))
            st.write(f"{len(data)} dari {len(raw)} baris diproses.")
            st.dataframe(data, hide_index=True)
            st.download_button("Unduh hasil", data.to_csv(index=False), "hasil_prediksi.csv")
        except ValueError as e:
            st.error(str(e))

with perf:
    a, b, c = st.columns(3)
    a.metric("Akurasi uji BERT + LSTM", f"{metrics['accuracy']:.1%}")
    b.metric("F1 makro", f"{metrics['f1']:.1%}")
    c.metric("Akurasi regresi logistik", f"{metrics['baseline_accuracy']:.1%}")
    low, high = metrics["thresholds"]
    st.write(f"Label dari rata-rata 10 mata pelajaran: Rendah ≤ {low:.2f}, Sedang ≤ {high:.2f}, "
             "Tinggi di atasnya. Model hanya menerima 7 nilai pertama dan profil siswa.")
    x, y = st.columns(2)
    x.markdown("#### Laporan per kelas")
    x.dataframe(pd.DataFrame(metrics["report"]).T.loc[LABELS].round(3))
    y.markdown("#### Confusion matrix")
    y.dataframe(pd.DataFrame(metrics["confusion"], index=LABELS, columns=LABELS))
    y.caption("Baris: aktual. Kolom: prediksi.")
    st.markdown("#### Riwayat pelatihan")
    st.line_chart(pd.DataFrame(metrics["history"]).set_index("epoch"))