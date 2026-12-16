"""Aplikasi Streamlit - Klasifikasi Jenis Latihan Gym (Kelompok 02).

Membandingkan Decision Tree dan Random Forest (hasil tuning) dari notebook
Modelling & Evaluasi. Jalankan lokal dengan:  streamlit run app.py
"""
import json
from pathlib import Path

import altair as alt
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

#hooh
# --------------------------------------------------------------------- Muat file
@st.cache_data
def muat_fitur():
    with open(BASE / "kolom_fitur (2).json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def muat_model():
    return {
        "Decision Tree": joblib.load(BASE / "model_dt (2).pkl"),
        "Random Forest": joblib.load(BASE / "model_rf (2).pkl"),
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

perbandingan = muat_csv("hasil_perbandingan (2).csv")
hasil_cv = muat_csv("hasil_cv (2).csv")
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


def kategori_bmi(bmi):
    if bmi < 18.5:
        return "Kurus"
    if bmi < 25:
        return "Normal"
    if bmi < 30:
        return "Kelebihan berat badan"
    return "Obesitas"


def importance_fitur(model):
    """Ambil feature_importances_ dari model atau langkah terakhir pipeline."""
    est = model
    if hasattr(model, "steps"):
        est = model.steps[-1][1]
    imp = getattr(est, "feature_importances_", None)
    if imp is None or len(imp) != len(fitur):
        return None
    return pd.DataFrame({"Fitur": [LABEL_FITUR.get(k, k) for k in fitur], "Pengaruh": imp}) \
        .sort_values("Pengaruh", ascending=False)


def diagram_bulat(kelas, proba):
    """Diagram donat untuk persentase peluang tiap kelas."""
    df = pd.DataFrame({"Kelas": [str(k) for k in kelas], "Peluang": proba})
    df["Label"] = df.apply(lambda r: f"{r['Kelas']} ({r['Peluang']:.1%})", axis=1)
    return (
        alt.Chart(df)
        .mark_arc(innerRadius=60)
        .encode(
            theta=alt.Theta("Peluang:Q"),
            color=alt.Color("Label:N", title="Kelas (peluang)"),
            tooltip=["Kelas", alt.Tooltip("Peluang:Q", format=".1%")],
        )
        .properties(height=300)
    )


# ------------------------------------------------------------------ Sidebar (input)
st.sidebar.header("Data sesi latihan")

nilai = {}
for kolom in fitur:
    label = LABEL_FITUR.get(kolom, kolom)
    if kolom == "gender_Male":
        pilihan = st.sidebar.selectbox(label, ["Laki-laki", "Perempuan"])
        nilai[kolom] = 1 if pilihan == "Laki-laki" else 0
    elif kolom == "bmi":
        continue  # dihitung saat tombol Prediksi diklik
    else:
        lo, hi, default, step = RENTANG[kolom]
        nilai[kolom] = st.sidebar.number_input(label, min_value=lo, max_value=hi,
                                               value=default, step=step)

klik_prediksi = st.sidebar.button("🔮 Prediksi", type="primary", use_container_width=True)

# Saat tombol diklik: hitung BMI, susun data, simpan hasilnya ke session_state
if klik_prediksi:
    if "bmi" in fitur:
        nilai["bmi"] = round(nilai["weight_kg"] / nilai["height_m"] ** 2, 2)
    # Urutan kolom HARUS sama dengan saat training (dari kolom_fitur.json)
    baris_input = pd.DataFrame([[nilai[k] for k in fitur]], columns=fitur)
    st.session_state["hasil_prediksi"] = {
        "baris": baris_input,
        "bmi": nilai.get("bmi"),
        "proba": {n: m.predict_proba(baris_input)[0] for n, m in models.items()},
    }

# ------------------------------------------------------------------ Halaman utama
st.title("🏋️ Klasifikasi Jenis Latihan Gym")

tab_prediksi, tab_banding = st.tabs(["🔮 Prediksi", "📊 Perbandingan Model"])

# ------------------------------------------------------------------ Tab prediksi
with tab_prediksi:
    sesi = st.session_state.get("hasil_prediksi")
    if sesi is None:
        st.info("Isi data sesi latihan di sidebar, lalu klik tombol **Prediksi**.")
    else:
        if sesi["bmi"] is not None:
            c1, c2 = st.columns(2)
            c1.metric("BMI", f"{sesi['bmi']:.2f}")
            c2.metric("Kategori BMI", kategori_bmi(sesi["bmi"]))

        st.subheader("Hasil prediksi kedua model")
        hasil = {}
        for kol, (nama, model) in zip(st.columns(2), models.items()):
            proba = sesi["proba"][nama]
            urut = np.argsort(proba)[::-1]
            prediksi = model.classes_[int(urut[0])]
            hasil[nama] = prediksi
            with kol:
                st.markdown(f"### {nama}")
                st.metric("Prediksi jenis latihan", str(prediksi))
                kedua = model.classes_[int(urut[1])]
                st.caption(
                    f"Kecenderungan: **{prediksi}** ({proba[urut[0]]:.1%}), "
                    f"disusul **{kedua}** ({proba[urut[1]]:.1%})."
                )
                st.altair_chart(diagram_bulat(model.classes_, proba), use_container_width=True)

        if hasil["Decision Tree"] == hasil["Random Forest"]:
            st.success(f"Kedua model memprediksi hal yang sama: **{hasil['Decision Tree']}**.")
        else:
            st.info(f"Kedua model berbeda: Decision Tree menebak **{hasil['Decision Tree']}**, "
                    f"Random Forest menebak **{hasil['Random Forest']}**.")

        # Penjelasan arah klasifikasi Decision Tree: fitur mana yang paling menentukan
        imp = importance_fitur(models["Decision Tree"])
        if imp is not None:
            with st.expander("Fitur yang paling menentukan klasifikasi Decision Tree", expanded=True):
                top = imp.head(5)
                st.bar_chart(top.set_index("Fitur"))
                st.caption(
                    "Semakin tinggi nilainya, semakin sering fitur tersebut dipakai pohon untuk "
                    "memisahkan jenis latihan."
                )

        with st.expander("Lihat data yang dikirim ke model"):
            st.dataframe(sesi["baris"])

# ------------------------------------------------------------------ Tab perbandingan
with tab_banding:
    st.subheader("Metrik train vs test")
    if perbandingan is not None:
        st.dataframe(perbandingan.round(3), use_container_width=True)
        data_test = perbandingan[perbandingan.index.str.endswith("- Test")][["Accuracy", "F1"]]
        data_test.index = data_test.index.str.replace(" - Test", "", regex=False)
        st.markdown("**Accuracy dan F1 pada data test**")
        st.bar_chart(data_test)

        # ---- Kesimpulan: akurasi tertinggi berdasarkan data test (data paling fix / belum pernah dilihat model)
        acc_dt = ambil(perbandingan, "Decision Tree (tuned) - Test", "Accuracy")
        acc_rf = ambil(perbandingan, "Random Forest (tuned) - Test", "Accuracy")
        f1_dt = ambil(perbandingan, "Decision Tree (tuned) - Test", "F1")
        f1_rf = ambil(perbandingan, "Random Forest (tuned) - Test", "F1")
        st.subheader("Kesimpulan")
        if acc_dt is not None and acc_rf is not None:
            if acc_dt > acc_rf:
                unggul, kalah, a_u, a_k = "Decision Tree", "Random Forest", acc_dt, acc_rf
            elif acc_rf > acc_dt:
                unggul, kalah, a_u, a_k = "Random Forest", "Decision Tree", acc_rf, acc_dt
            else:
                unggul = None
            if unggul:
                st.success(
                    f"Berdasarkan **data test** (data paling akhir yang belum pernah dilihat model "
                    f"saat training), **{unggul}** memiliki akurasi tertinggi, yaitu **{a_u:.1%}**, "
                    f"dibandingkan {kalah} sebesar **{a_k:.1%}** (selisih {abs(a_u - a_k):.1%})."
                )
            else:
                st.success(f"Kedua model memiliki akurasi yang sama pada data test, yaitu **{acc_dt:.1%}**.")
            if f1_dt is not None and f1_rf is not None:
                st.markdown(f"- F1 data test: Decision Tree **{f1_dt:.3f}**, Random Forest **{f1_rf:.3f}**.")
            if nama_final := (
                hasil_cv.loc[[n for n in hasil_cv.index
                              if n.startswith(("Decision Tree", "Random Forest")) and "tuned" in n],
                             "F1-macro CV"].idxmax()
                if hasil_cv is not None and "F1-macro CV" in hasil_cv.columns else None
            ):
                st.markdown(f"- Model final menurut F1-macro cross-validation: **{nama_final}**.")
        else:
            st.info("Kesimpulan belum bisa dibuat karena baris hasil test tidak ditemukan pada file perbandingan.")
    else:
        st.info("File hasil_perbandingan (2).csv tidak ditemukan.")

    st.subheader("Cross-validation 5-fold (data train)")
    if hasil_cv is not None:
        st.dataframe(hasil_cv.round(3), use_container_width=True)
    else:
        st.info("File hasil_cv (2).csv tidak ditemukan.")
