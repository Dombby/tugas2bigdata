from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Engagement Pemain", page_icon="🎮")


@st.cache_resource
def muat_model():
    return joblib.load(Path(__file__).parent / "model_engagement.joblib")


paket = muat_model()
model, fitur = paket["model"], paket["fitur"]


RENTANG = {
    "Age": (15, 49), "PlayTimeHours": (0, 24), "SessionsPerWeek": (0, 19),
    "AvgSessionDurationMinutes": (10, 179), "PlayerLevel": (1, 99),
    "AchievementsUnlocked": (0, 49), "InGamePurchases": (0, 1),
}
KATEGORI = {
    "Gender": ["Male", "Female"],
    "Location": ["USA", "Europe", "Asia", "Other"],
    "GameGenre": ["Action", "RPG", "Simulation", "Sports", "Strategy"],
    "GameDifficulty": ["Easy", "Medium", "Hard"],
}


def validasi(data):
    """Tolak data yang di luar cakupan data latih, agar model tidak menebak diam-diam."""
    hilang = [k for k in [*RENTANG, *KATEGORI] if k not in data.columns]
    if hilang:
        raise ValueError(f"Kolom tidak ditemukan: {', '.join(hilang)}")
    if data.empty:
        raise ValueError("Tidak ada baris data.")
    data = data.copy()
    salah = []
    for kolom, (bawah, atas) in RENTANG.items():
        angka = pd.to_numeric(data[kolom], errors="coerce")
        valid = angka.between(bawah, atas)
        if kolom != "PlayTimeHours":
            valid &= angka % 1 == 0
        if not valid.all():
            salah.append(f"{kolom} ({(~valid).sum()} baris, harus {bawah}-{atas})")
        data[kolom] = angka
    for kolom, pilihan in KATEGORI.items():
        valid = data[kolom].isin(pilihan)
        if not valid.all():
            salah.append(f"{kolom} ({(~valid).sum()} baris, pilihan: {', '.join(pilihan)})")
    if salah:
        raise ValueError("Ada nilai kosong atau tidak valid pada " + "; ".join(salah))
    return data


def prediksi(data):
    data = validasi(data)
    data["WeeklyMinutes"] = data["SessionsPerWeek"] * data["AvgSessionDurationMinutes"]
    return model.predict(data[fitur]), model.predict_proba(data[fitur])


st.title("Seberapa terlibat pemain ini?")
st.write(
    f"Model {paket['nama']} dengan akurasi uji {paket['metrik']['accuracy']:.1%} "
    f"dan F1-macro {paket['metrik']['f1_macro']:.1%}."
)

satu, banyak = st.tabs(["Satu pemain", "Banyak pemain (CSV)"])

with satu:
    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Kebiasaan bermain")
        sesi = st.slider("Sesi per minggu", 0, 19, 9)
        durasi = st.slider("Rata-rata durasi sesi (menit)", 10, 179, 95)
        jam = st.slider("Jam bermain (PlayTimeHours)", 0.0, 24.0, 12.0)
        level = st.slider("Level pemain", 1, 99, 50)
        capaian = st.slider("Achievement terbuka", 0, 49, 25)
    with kanan:
        st.subheader("Profil")
        usia = st.slider("Usia", 15, 49, 30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        lokasi = st.selectbox("Lokasi", ["USA", "Europe", "Asia", "Other"])
        genre = st.selectbox("Genre", ["Action", "RPG", "Simulation", "Sports", "Strategy"])
        sulit = st.selectbox("Tingkat kesulitan", ["Easy", "Medium", "Hard"])
        beli = st.checkbox("Pernah membeli item di dalam game")

    if st.button("Prediksi engagement", type="primary"):
        data = pd.DataFrame([{
            "Age": usia, "PlayTimeHours": jam, "SessionsPerWeek": sesi,
            "AvgSessionDurationMinutes": durasi, "PlayerLevel": level,
            "AchievementsUnlocked": capaian, "Gender": gender, "Location": lokasi,
            "GameGenre": genre, "GameDifficulty": sulit, "InGamePurchases": int(beli),
        }])
        label, proba = prediksi(data)
        st.success(f"Tingkat engagement: {label[0]}")
        peluang = dict(zip(model.classes_, proba[0]))
        for kelas in ["Low", "Medium", "High"]:
            st.progress(float(peluang[kelas]), text=f"{kelas}: {peluang[kelas]:.1%}")

with banyak:
    berkas = st.file_uploader("Unggah CSV dengan kolom seperti dataset asli", type="csv")
    if berkas:
        try:
            data = pd.read_csv(berkas)
            data["Prediksi"] = prediksi(data)[0]
        except ValueError as e:
            st.error(f"File tidak bisa diproses. {e}")
        else:
            st.dataframe(data)
            st.download_button("Unduh hasil", data.to_csv(index=False), "hasil_prediksi.csv", "text/csv")
