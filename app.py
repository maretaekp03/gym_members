import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Jenis Latihan Gym", page_icon="🏋️", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model_gym.pkl")


model = load_model()

st.title("🏋️ Prediksi Jenis Latihan Gym")
st.write(
    "Masukkan data anggota gym, lalu model akan memprediksi **jenis latihan** "
    "(Cardio, HIIT, Strength, atau Yoga)."
)

st.subheader("Data Anggota")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Usia (tahun)", 18, 59, 35)
    gender = st.selectbox("Jenis kelamin", ["Male", "Female"])
    weight_kg = st.number_input("Berat badan (kg)", 40.0, 130.0, 74.0, step=0.1)
    height_m = st.number_input("Tinggi badan (m)", 1.50, 2.00, 1.72, step=0.01)
    fat_percentage = st.number_input("Persentase lemak tubuh (%)", 10.0, 35.0, 25.0, step=0.1)
    water_intake_liters = st.number_input("Asupan air (liter/hari)", 1.5, 3.7, 2.6, step=0.1)

with col2:
    max_bpm = st.number_input("Max BPM", 160, 199, 180)
    avg_bpm = st.number_input("Rata-rata BPM", 120, 169, 144)
    resting_bpm = st.number_input("Resting BPM", 50, 74, 62)
    session_duration_hours = st.number_input("Durasi sesi (jam)", 0.5, 2.0, 1.25, step=0.05)
    workout_frequency_days_per_week = st.slider("Frekuensi latihan (hari/minggu)", 2, 5, 3)
    experience_level = st.selectbox(
        "Level pengalaman", [1, 2, 3],
        format_func=lambda x: {1: "1 - Pemula", 2: "2 - Menengah", 3: "3 - Mahir"}[x],
    )

if st.button("Prediksi", type="primary"):
    # Nama kolom HARUS sama persis dengan data training
    input_df = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "weight_kg": weight_kg,
        "height_m": height_m,
        "max_bpm": max_bpm,
        "avg_bpm": avg_bpm,
        "resting_bpm": resting_bpm,
        "session_duration_hours": session_duration_hours,
        "fat_percentage": fat_percentage,
        "water_intake_liters": water_intake_liters,
        "workout_frequency_days_per_week": workout_frequency_days_per_week,
        "experience_level": experience_level,
    }])

    pred = model.predict(input_df)[0]
    st.success(f"Prediksi jenis latihan: **{pred}**")

    if hasattr(model, "predict_proba"):
        proba = pd.Series(model.predict_proba(input_df)[0], index=model.classes_)
        st.subheader("Probabilitas tiap kelas")
        st.bar_chart(proba)

st.divider()
st.caption(
    "Catatan: model dilatih pada dataset gym members (970 baris). "
    "Hasil prediksi bersifat indikatif dan bukan rekomendasi profesional."
)
