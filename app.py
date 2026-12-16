"""Aplikasi Streamlit - Klasifikasi Jenis Latihan Gym (Kelompok 02).

Membandingkan Decision Tree dan Random Forest (hasil tuning) dari notebook
Modelling & Evaluasi. Jalankan lokal dengan:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Klasifikasi Jenis Latihan Gym", page_icon="🏋️", layout="wide")

LABEL_FITUR = {
    "age": "Usia (tahun)",
    "weight_kg": "Berat badan (kg)",
    "height_m": "Tinggi badan (m)",
    "max_bpm": "Denyut jantung maksimum (BPM)",
    "avg_bpm": "Denyut jantung rata-rata (BPM)",
    "resting_bpm": "Denyut jantung istirahat (BPM)",
    "session_duration_hours": "Durasi sesi (jam)",
    "calories_burned": "Kalori terbakar",
    "fat_percentage": "Persentase lemak tubuh (%)",
    "water_intake_liters": "Konsumsi air (liter)",
    "workout_frequency_days_per_week": "Frekuensi latihan (hari/minggu)",
    "experience_level": "Tingkat pengalaman (1-3)",
    "bmi": "BMI",
    "gender_Male": "Jenis kelamin",
}

# (min, max, default, step). Tipe int/float harus konsisten dalam satu baris.
# Sesuaikan dengan rentang data aslimu bila perlu.
RENTANG = {
    "age": (16, 70, 38, 1),
    "weight_kg": (35.0, 140.0, 70.0, 0.5),
    "height_m": (1.40, 2.10, 1.72, 0.01),
    "max_bpm": (140, 210, 180, 1),
    "avg_bpm": (100, 190, 145, 1),
    "resting_bpm": (40, 90, 62, 1),
    "session_duration_hours": (0.3, 3.0, 1.25, 0.05),
    "calories_burned": (100, 2200, 900, 10),
    "fat_percentage": (5.0, 45.0, 25.0, 0.5),
    "water_intake_liters": (0.5, 5.0, 2.6, 0.1),
    "workout_frequency_days_per_week": (1, 7, 3, 1),
    "experience_level": (1, 3, 2, 1),
}


# ------------------------------------------------------------------ Muat file
@st.cache_data
def muat_fitur():
    with open(BASE / "kolom_fitur (2).json", encoding="utf-8") as f:  # <-- diganti
        return json.load(f)


@st.cache_resource
def muat_model():
    return {
        "Decision Tree": joblib.load(BASE / "model_dt (2).pkl"),  # <-- diganti
        "Random Forest": joblib.load(BASE / "model_rf (2).pkl"),  # <-- diganti
    }


@st.cache_data
def muat_csv(nama_file):
    path = BASE / nama_file
    return pd.read_csv(path) if path.exists() else None


try:
    fitur = muat_fitur()
    models = muat_model()
except Exception as e:
    st.error(
        "Gagal memuat file model. Pastikan `model_dt (2).pkl`, `model_rf (2).pkl`, dan "
        "`kolom_fitur (2).json` ada di folder yang sama dengan app.py, dan versi scikit-learn "
        "di requirements.txt sama dengan versi saat model disimpan di notebook."
    )
    st.exception(e)
    st.stop()

perbandingan = muat_csv("hasil_perbandingan (2).csv")  # <-- diganti
hasil_cv = muat_csv("hasil_cv (2).csv")  # <-- diganti
if perbandingan is not None:
    perbandingan = perbandingan.set_index("Model")
if hasil_cv is not None:
    hasil_cv = hasil_cv.set_index("Model")


def ambil(tabel, baris, kolom):
    """Ambil satu nilai dari tabel, None jika tidak ada."""
    try:
        return float(tabel.loc[baris, kolom])
    except (KeyError, TypeError, AttributeError):
        return None


# Model final: F1-macro CV tertinggi di antara dua model tuned (aturan yang sama dengan notebook)
nama_final = None
if hasil_cv is not None and "F1-macro CV" in hasil_cv.columns:
    kandidat_final = [n for n in hasil_cv.index if n.startswith(("Decision Tree", "Random Forest"))
                      and "tuned" in n]
    if kandidat_final:
        nama_final = hasil_cv.loc[kandidat_final, "F1-macro CV"].idxmax()

# ------------------------------------------------------------------ Sidebar (input)
st.sidebar.header("Data sesi latihan")
st.sidebar.caption("Isi data sesi latihan, lalu lihat tebakan kedua model.")

nilai = {}
for kolom in fitur:
    label = LABEL_FITUR.get(kolom, kolom)
    if kolom == "gender_Male":
        pilihan = st.sidebar.selectbox(label, ["Laki-laki", "Perempuan"])
        nilai[kolom] = 1 if pilihan == "Laki-laki" else 0
    elif kolom == "bmi":
        continue  # dihitung otomatis dari berat dan tinggi badan
    else:
        lo, hi, default, step = RENTANG[kolom]
        nilai[kolom] = st.sidebar.number_input(label, min_value=lo, max_value=hi,
                                               value=default, step=step)

if "bmi" in fitur:
    nilai["bmi"] = round(nilai["weight_kg"] / nilai["height_m"] ** 2, 2)
    st.sidebar.info(f"BMI dihitung otomatis: **{nilai['bmi']:.2f}**")

# Urutan kolom HARUS sama dengan saat training (dari kolom_fitur.json)
baris_input = pd.DataFrame([[nilai[k] for k in fitur]], columns=fitur)

# ------------------------------------------------------------------ Halaman utama
st.title("🏋️ Klasifikasi Jenis Latihan Gym")
st.caption("Kelompok 02 · Perbandingan Decision Tree dan Random Forest")

acc_dt = ambil(perbandingan, "Decision Tree (tuned) - Test", "Accuracy") if perbandingan is not None else None
acc_rf = ambil(perbandingan, "Random Forest (tuned) - Test", "Accuracy") if perbandingan is not None else None
if acc_dt is not None and acc_rf is not None:
    st.warning(
        f"**Peringatan:** akurasi kedua model pada data uji hanya **{acc_dt:.1%}** (Decision Tree) "
        f"dan **{acc_rf:.1%}** (Random Forest). Tebakan acak untuk 4 kelas benar sekitar 25%. "
        "Hasil prediksi di aplikasi ini **tidak dapat diandalkan** dan hanya untuk demonstrasi "
        "alur machine learning."
    )
else:
    st.warning("Akurasi kedua model mendekati tebakan acak (±25%). Hasil prediksi hanya untuk demonstrasi.")

tab_prediksi, tab_banding, tab_tentang = st.tabs(["🔮 Prediksi", "📊 Perbandingan Model", "ℹ️ Tentang"])

# ------------------------------------------------------------------ Tab prediksi
with tab_prediksi:
    st.subheader("Hasil prediksi kedua model")
    hasil = {}
    for kol, (nama, model) in zip(st.columns(2), models.items()):
        proba = model.predict_proba(baris_input)[0]
        prediksi = model.classes_[int(np.argmax(proba))]
        hasil[nama] = prediksi
        with kol:
            judul = nama + (" (model final)" if nama_final and nama_final.startswith(nama) else "")
            st.markdown(f"### {judul}")
            st.metric("Prediksi jenis latihan", str(prediksi))
            st.caption(f"Peluang kelas tertinggi: {proba.max():.1%}"
                       + (" (di bawah 50%, model tidak yakin)" if proba.max() < 0.5 else ""))
            st.bar_chart(pd.DataFrame({"Peluang": proba}, index=model.classes_))

    if hasil["Decision Tree"] == hasil["Random Forest"]:
        st.success(f"Kedua model memprediksi hal yang sama: **{hasil['Decision Tree']}**.")
    else:
        st.info(f"Kedua model berbeda: Decision Tree menebak **{hasil['Decision Tree']}**, "
                f"Random Forest menebak **{hasil['Random Forest']}**.")

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(baris_input)

# ------------------------------------------------------------------ Tab perbandingan
with tab_banding:
    st.subheader("Metrik train vs test")
    if perbandingan is not None:
        st.dataframe(perbandingan.round(3), use_container_width=True)
        data_test = perbandingan[perbandingan.index.str.endswith("- Test")][["Accuracy", "F1"]]
        data_test.index = data_test.index.str.replace(" - Test", "", regex=False)
        st.markdown("**Accuracy dan F1 pada data test**")
        st.bar_chart(data_test)
        st.caption("Skor train jauh lebih tinggi daripada test: tanda overfitting. "
                   "Tebakan acak untuk 4 kelas seimbang ≈ 0,25.")
    else:
        st.info("File hasil_perbandingan (2).csv tidak ditemukan.")

    st.subheader("Cross-validation 5-fold (data train)")
    if hasil_cv is not None:
        st.dataframe(hasil_cv.round(3), use_container_width=True)
        st.caption("Selisih antar model lebih kecil dari simpangan baku (Std), "
                   "jadi tidak ada model yang jelas lebih baik.")
    else:
        st.info("File hasil_cv (2).csv tidak ditemukan.")

# ------------------------------------------------------------------ Tab tentang
with tab_tentang:
    st.subheader("Tentang proyek")
    st.markdown(
        f"""
- **Tujuan:** mengenali jenis latihan (Cardio, Hiit, Strength, Yoga) dari karakteristik fisik dan indikator sesi latihan.
- **Fitur ({len(fitur)}):** {", ".join(LABEL_FITUR.get(k, k) for k in fitur)}.
- **Model:** Decision Tree dan Random Forest, hyperparameter dipilih dengan GridSearchCV (5-fold, skor F1-macro) hanya pada data train.
- **Model final menurut aturan pemilihan:** {nama_final or "lihat notebook"} (F1-macro cross-validation tertinggi). Selisihnya dengan model lain sangat kecil.
        """
    )
    st.subheader("Parameter model")
    for nama, model in models.items():
        with st.expander(nama):
            st.json({k: str(v) for k, v in model.get_params().items()})
    st.subheader("Batasan")
    st.markdown(
        """
- Hasil uji permutasi di notebook menunjukkan model **tidak terbukti lebih baik dari tebakan acak**.
- Kemungkinan penyebabnya ada di data (fitur tidak berbeda antar jenis latihan, dataset kemungkinan sintetis), bukan di algoritma.
- Aplikasi ini adalah demonstrasi alur end-to-end, bukan alat prediksi yang bisa diandalkan.
        """
    )
