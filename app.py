"""Aplikasi Streamlit - Klasifikasi Jenis Latihan Gym (Kelompok 02).

Membandingkan Decision Tree dan Random Forest hasil tuning dari notebook Evaluation.
Jalankan dengan:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"
DATA_DIR = BASE / "data"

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
NAMA_MODEL = ["Decision Tree", "Random Forest"]


@st.cache_data
def muat_meta():
    with open(MODEL_DIR / "model_meta.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def muat_model():
    """Muat model tersimpan. Jika tidak cocok dengan versi scikit-learn, latih ulang dari data."""
    meta = muat_meta()
    versi_sama = meta.get("scikit_learn", "").split(".")[:2] == sklearn.__version__.split(".")[:2]
    if versi_sama:
        try:
            return {
                "Decision Tree": joblib.load(MODEL_DIR / "decision_tree.joblib"),
                "Random Forest": joblib.load(MODEL_DIR / "random_forest.joblib"),
            }, None
        except Exception:
            pass
    X = pd.read_csv(DATA_DIR / "X_train.csv")[meta["fitur"]]
    y = pd.read_csv(DATA_DIR / "y_train.csv")["workout_type"]
    rs = meta.get("random_state", 42)
    dt = DecisionTreeClassifier(random_state=rs, **meta["parameter"]["Decision Tree"]).fit(X, y)
    rf = RandomForestClassifier(random_state=rs, **meta["parameter"]["Random Forest"]).fit(X, y)
    return {"Decision Tree": dt, "Random Forest": rf}, (
        "Versi scikit-learn di komputer ini berbeda dari versi saat model disimpan, "
        "sehingga kedua model dilatih ulang otomatis dari data train dengan parameter yang sama."
    )


meta = muat_meta()
models, info_latih_ulang = muat_model()
fitur = meta["fitur"]
metrik = pd.DataFrame(meta["metrik"]).T

acc_dt = metrik.loc["Decision Tree (tuning)", "Test Accuracy"]
acc_rf = metrik.loc["Random Forest (tuning)", "Test Accuracy"]
acc_base = meta["akurasi_baseline_test"]

# ---------------------------------------------------------------- Sidebar (input)
st.sidebar.header("Data sesi latihan")
st.sidebar.caption("Isi karakteristik fisik dan aktivitas latihan, lalu lihat tebakan kedua model.")

nilai = {}
for kolom in fitur:
    info = meta["fitur_info"][kolom]
    label = LABEL_FITUR.get(kolom, kolom)
    if kolom == "gender_Male":
        pilihan = st.sidebar.selectbox(label, ["Laki-laki", "Perempuan"])
        nilai[kolom] = 1 if pilihan == "Laki-laki" else 0
    elif kolom == "bmi" and {"weight_kg", "height_m"} <= set(fitur):
        continue  # dihitung otomatis dari berat dan tinggi badan
    elif info["bilangan_bulat"]:
        nilai[kolom] = st.sidebar.slider(label, int(info["min"]), int(info["max"]), int(round(info["median"])), step=1)
    else:
        rentang = info["max"] - info["min"]
        langkah = 0.01 if rentang <= 5 else (0.1 if rentang <= 100 else 1.0)
        nilai[kolom] = st.sidebar.slider(label, float(info["min"]), float(info["max"]),
                                         float(round(info["median"], 2)), step=langkah)

if "bmi" in fitur and "bmi" not in nilai:
    nilai["bmi"] = round(nilai["weight_kg"] / nilai["height_m"] ** 2, 2)
    st.sidebar.info(f"BMI dihitung otomatis: **{nilai['bmi']:.2f}**")

baris_input = pd.DataFrame([[nilai[k] for k in fitur]], columns=fitur)

# ---------------------------------------------------------------- Halaman utama
st.title("🏋️ Klasifikasi Jenis Latihan Gym")
st.caption("Kelompok 02 · Analisis Data · Perbandingan Decision Tree dan Random Forest")

st.warning(
    f"**Peringatan:** akurasi kedua model pada data uji hanya **{acc_dt:.1%}** (Decision Tree) dan "
    f"**{acc_rf:.1%}** (Random Forest). Tebakan acak untuk 4 kelas benar sekitar 25%, dan menebak selalu "
    f"kelas terbanyak benar {acc_base:.1%}. Karena itu hasil prediksi di aplikasi ini **tidak dapat diandalkan** "
    "dan hanya untuk demonstrasi perbandingan model."
)
# Penanda bahwa KEDUA model dimuat dan dipakai
dt_model, rf_model = models["Decision Tree"], models["Random Forest"]
status_dt = f"✅ **Decision Tree** aktif (kedalaman {dt_model.get_depth()}, {dt_model.get_n_leaves()} daun)"
status_rf = f"✅ **Random Forest** aktif ({len(rf_model.estimators_)} pohon)"
st.success(f"{status_dt}   |   {status_rf}   |   Setiap prediksi dijalankan pada kedua model.")
if info_latih_ulang:
    st.info(info_latih_ulang)

tab_prediksi, tab_banding, tab_tentang = st.tabs(["🔮 Prediksi", "📊 Perbandingan Model", "ℹ️ Tentang"])

# ---------------------------------------------------------------- Tab prediksi
with tab_prediksi:
    st.subheader("Hasil prediksi kedua model")
    hasil = {}
    kolom_ui = st.columns(2)
    for kol, nama in zip(kolom_ui, NAMA_MODEL):
        model = models[nama]
        proba = model.predict_proba(baris_input)[0]
        prediksi = model.classes_[int(np.argmax(proba))]
        hasil[nama] = prediksi
        with kol:
            judul = nama + (" (model final)" if meta["model_final"].startswith(nama) else "")
            st.markdown(f"### {judul}")
            st.metric("Prediksi jenis latihan", prediksi)
            st.caption(f"Peluang kelas tertinggi: {proba.max():.1%}"
                       + (" (di bawah 50%, model tidak yakin)" if proba.max() < 0.5 else ""))
            st.bar_chart(pd.DataFrame({"Peluang": proba}, index=model.classes_))

    if hasil["Decision Tree"] == hasil["Random Forest"]:
        st.success(f"Kedua model memprediksi hal yang sama: **{hasil['Decision Tree']}**.")
    else:
        st.info(f"Kedua model berbeda pendapat: Decision Tree menebak **{hasil['Decision Tree']}**, "
                f"Random Forest menebak **{hasil['Random Forest']}**.")

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(baris_input)

# ---------------------------------------------------------------- Tab perbandingan
with tab_banding:
    st.subheader("Perbandingan metrik")
    st.write("Semua model dilatih pada data train (776 baris) dan diuji pada data test (194 baris). "
             "**CV** adalah rata-rata cross-validation 5-fold pada data train.")
    kolom_tampil = ["CV Accuracy", "CV Macro F1", "Test Accuracy", "Test Macro F1", "Test ROC-AUC"]
    st.dataframe(metrik[kolom_tampil].round(3))
    st.caption("ROC-AUC 0,5 berarti sama dengan tebakan acak. Baseline selalu menebak kelas terbanyak.")

    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown("**Accuracy pada data test**")
        data_acc = pd.Series({
            "Baseline": acc_base,
            "Decision Tree": acc_dt,
            "Random Forest": acc_rf,
        })
        fig, ax = plt.subplots(figsize=(5, 3.5))
        batang = ax.bar(data_acc.index, data_acc.values, color=["#999999", "#66c2a5", "#8da0cb"])
        ax.axhline(meta["akurasi_acak"], color="red", linestyle="--", label="Tebakan acak (25%)")
        for b, v in zip(batang, data_acc.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center")
        ax.set_ylim(0, 0.6)
        ax.set_ylabel("Accuracy")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    with kanan:
        st.markdown("**Macro F1 cross-validation (± Std)**")
        nama_cv = ["Baseline", "Decision Tree (tuning)", "Random Forest (tuning)"]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(["Baseline", "Decision Tree", "Random Forest"], metrik.loc[nama_cv, "CV Macro F1"],
               yerr=metrik.loc[nama_cv, "CV Macro F1 Std"], capsize=4, color=["#999999", "#66c2a5", "#8da0cb"])
        ax.axhline(0.25, color="red", linestyle="--")
        ax.set_ylim(0, 0.6)
        ax.set_ylabel("Macro F1")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Apakah lebih baik dari kebetulan?")
    uji = meta["uji_kebermaknaan"]
    tabel_uji = pd.DataFrame({
        "p-value uji binomial vs tebakan acak": uji["binomial_p_vs_acak"],
        "p-value uji binomial vs baseline": uji["binomial_p_vs_baseline"],
        "p-value uji permutasi": uji["permutasi_p"],
    })
    st.dataframe(tabel_uji.round(3))
    if (tabel_uji.min().min() if len(tabel_uji) else 1) >= 0.05:
        st.caption("Semua p-value di atas 0,05, jadi tidak ada bukti bahwa kedua model lebih baik dari kebetulan.")
    else:
        st.caption("Ada p-value di bawah 0,05, lihat notebook Evaluation untuk penjelasannya.")

    st.subheader("Confusion matrix (data test)")
    kolom_cm = st.columns(2)
    for kol, nama in zip(kolom_cm, NAMA_MODEL):
        cm = np.array(meta["confusion_matrix"][nama])
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(meta["kelas"])), meta["kelas"], rotation=30)
        ax.set_yticks(range(len(meta["kelas"])), meta["kelas"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Sebenarnya")
        ax.set_title(nama)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        with kol:
            st.pyplot(fig)
        plt.close(fig)
    st.caption("Jika model mengenali pola, angka besar akan berkumpul di diagonal. Di sini tebakan tersebar merata.")

    st.subheader("Feature importance")
    imp = pd.DataFrame(meta["feature_importance"]).rename(index=LABEL_FITUR).sort_values("Random Forest")
    st.bar_chart(imp, horizontal=True)
    st.caption("Nilai importance hampir merata, artinya tidak ada fitur yang menonjol untuk membedakan jenis latihan.")

# ---------------------------------------------------------------- Tab tentang
with tab_tentang:
    st.subheader("Tentang proyek")
    st.markdown(
        f"""
- **Tujuan:** mengenali jenis latihan (Cardio, Hiit, Strength, Yoga) dari karakteristik fisik dan indikator aktivitas pada catatan sesi.
- **Data:** Gym Members Exercise Dataset (Kaggle). Setelah pembersihan terdapat 970 baris, dibagi {meta['n_train']} data train dan {meta['n_test']} data test (80:20, stratifikasi).
- **Fitur ({len(fitur)}):** {", ".join(LABEL_FITUR.get(k, k) for k in fitur)}.
- **Model:** Decision Tree dan Random Forest, parameter dipilih lewat GridSearchCV (cross-validation 5-fold, skor Macro F1).
- **Model final menurut aturan pemilihan:** {meta['model_final']} (Macro F1 cross-validation tertinggi). Selisihnya dengan model lain tidak signifikan.
        """
    )
    st.subheader("Parameter terbaik")
    st.json(meta["parameter"])
    st.subheader("Batasan")
    st.markdown(
        """
- Aplikasi **mengenali jenis latihan dari catatan sesi yang sudah memiliki informasi aktivitas** (misalnya denyut jantung dan durasi). Ini bukan sistem rekomendasi latihan sebelum seseorang berolahraga.
- Hasil EDA menunjukkan tidak ada fitur yang berbeda signifikan antar jenis latihan, dan hasil modelling konsisten dengan itu: akurasi model mendekati tebakan acak.
- Setiap baris data tidak boleh ditafsirkan sebagai satu individu unik karena dataset tidak memiliki kolom ID anggota.
        """
    )
