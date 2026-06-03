import streamlit as st
import numpy as np
import joblib
   
st.set_page_config(
    page_title="Watering Recommendation | Soil Moisture",
    page_icon="💧",
    layout="wide"
)

# ======================================================
# CSS
# ======================================================
st.markdown("""
<style>

/* GLOBAL BACKGROUND */
body, .stApp { 
    background-attachment: fixed;
}

/* SIDEBAR BACKGROUND */
[data-testid="stSidebar"] { 
    background: linear-gradient(to bottom, #a8e6a3, #81c784) !important;
}

/* SIDEBAR TEXT */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] div {
    color: black !important;
    font-weight: 600;
}

/* NUMBER INPUT BOX */
[data-testid="stSidebar"] .stNumberInput input {
    background-color: white !important;
    color: black !important;
    border-radius: 6px;
}

/* TOMBOL + DAN - */
[data-testid="stSidebar"] .stNumberInput button {
    background-color: white !important;
    color: black !important;
    border-radius: 4px;
}

/* HOVER + - */
[data-testid="stSidebar"] .stNumberInput button:hover {
    background-color: #e8f5e9 !important;
}

/* BUTTON HITUNG */
.stButton>button {
    background-color: #2e7d32;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: 600;
}

.stButton>button:hover {
    background-color: #1b5e20;
}

/* RESULT CARD */
.card { 
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 15px;
    transition: transform 0.2s, box-shadow 0.2s;
    color: white;
    background-color: #66bb6a;
}

.card:hover { 
    transform: translateY(-5px);
    box-shadow: 0 8px 16px rgba(0,0,0,0.3);
}

/* SECTION HEADER */
.section-header { 
    font-size: 28px;
    font-weight: 600;
    margin-top: 30px;
    margin-bottom: 15px;
}

/* DIVIDER */
.divider { 
    height: 2px;
    background-color: #00796b;
    margin: 25px 0;
    border-radius: 1px;
}

/* DARK MODE FIX */
@media (prefers-color-scheme: dark) {

[data-testid="stSidebar"] .stNumberInput input {
    background-color: white !important;
    color: black !important;
}

[data-testid="stSidebar"] .stNumberInput button {
    background-color: white !important;
    color: black !important;
}

}

</style>
""", unsafe_allow_html=True)


# ======================================================
# 1. LOAD ASSETS (MODEL & SCALER)
# ======================================================
@st.cache_resource
def load_assets():
    model = joblib.load("models/window21/random_forest_model.pkl")
    scaler_X = joblib.load("models/window21/scaler_X.pkl")
    scaler_y = joblib.load("models/window21/scaler_y.pkl")
    return model, scaler_X, scaler_y

model, scaler_X, scaler_y = load_assets()
window_size = 21

# ======================================================
# 2. HEADER
# ======================================================
st.title("🌱 Sistem Rekomendasi Penyiraman Tanaman Sawi")

st.markdown("""
Sistem ini memprediksi kelembapan tanah menggunakan model **Random Forest berbasis window size 21 hari** 
yang dilatih menggunakan data **BMKG Trunojoyo** dan standar **NASA POWER**, untuk memberikan rekomendasi 
penyiraman presisi pada tanaman sawi secara efisien tanpa memerlukan sensor fisik.
""")

# ======================================================
# 3. SIDEBAR - INPUT DATA CUACA (BMKG)
# ======================================================
st.sidebar.header("Input Data Cuaca")

tavg = st.sidebar.number_input("Suhu Rata-rata (°C)", value=28.0, step=0.1)
rh = st.sidebar.number_input("Kelembapan Udara (%)", value=80.0, step=0.1)
rr = st.sidebar.number_input("Curah Hujan (mm)", value=0.0, step=0.1)
ss = st.sidebar.number_input("Penyinaran Matahari (jam)", value=6.0, step=0.1)

# ======================================================
# 4. PROSES PREDIKSI
# ======================================================
if st.sidebar.button("Hitung Rekomendasi"):

    input_raw = np.array([[tavg, rh, rr, ss]] * window_size)
    X_scaled = scaler_X.transform(input_raw)
    X_input = X_scaled.reshape(1, -1)

    pred_scaled = model.predict(X_input)
    soil_moisture = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()[0]

    # ======================================================
    # KONVERSI NASA → PERSEN KELEMBAPAN SAWI
    # ======================================================
    sm_min, sm_max = 0.713, 0.887
    lit_min, lit_max = 50.0, 70.0

    persen_sawi = lit_min + (soil_moisture - sm_min) / (sm_max - sm_min) * (lit_max - lit_min)

    persen_tampil = np.clip(persen_sawi, 35, 95)

    # ======================================================
    # HASIL
    # ======================================================
    st.subheader("Hasil Prediksi dan Rekomendasi Penyiraman")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown(f"""
        <div class="card">
        <b>Indeks Kelembapan Tanah (NASA POWER)</b><br>
        {soil_moisture:.4f}
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card">
        <b>Prediksi Kelembapan Tanah untuk Sawi</b><br>
        {persen_tampil:.1f} %
        </div>
        """, unsafe_allow_html=True)

    st.write("---")

    # ======================================================
    # LOGIKA KEPUTUSAN
    # ======================================================
    if persen_sawi < 50:

        st.error("### 🔴 STATUS: ON (Tanah Kering)")
        st.write(f"**Analisis:** Kelembapan ({persen_tampil:.1f}%) di bawah ambang kritis 50%. Penyiraman diperlukan.")

    elif 50 <= persen_sawi <= 70:

        st.warning("### 🟡 STATUS: STANDBY (Kondisi Optimal)")
        st.write(f"**Analisis:** Tanah berada dalam rentang optimal sawi (50-70%). Tidak perlu penyiraman.")

    else:

        st.success("### 🟢 STATUS: OFF (Tanah Basah)")
        st.write(f"**Analisis:** Kelembapan sangat tinggi (>70%). Tidak perlu penyiraman untuk mencegah busuk akar.")

    # ======================================================
    # METODOLOGI
    # ======================================================
    with st.expander("ℹ️ Metodologi & Dasar Keputusan"):

        st.info(f"""
        **Dasar Pengambilan Keputusan:**

        1. **Model:** Random Forest dengan window size 21 hari, memberikan kinerja terbaik (MAE 0,0396; RMSE 0,0534; R² 0,8585).

        2. **Mapping Strategis:**
        - Nilai prediksi pada kuartil 25% (NASA POWER **{sm_min}**) disetarakan dengan **50%** (Titik Kritis Sawi).
        - Nilai prediksi pada kuartil 50% atau median (NASA POWER **{sm_max}**) disetarakan dengan **70%** (Kapasitas Lapang).

        3. **Justifikasi:** Penyesuaian menggunakan nilai kuartil dilakukan untuk membuat sistem lebih responsif terhadap penurunan kelembapan tanah. Hal ini bertujuan mencegah tanaman sawi mencapai titik layu permanen.

        4. **Interpretasi:** Nilai dikonversi dari satuan satelit ke persentase kelembapan tanah optimal untuk menyesuaikan dengan literatur penelitian sebelumnya pada sistem irigasi cerdas tanaman sawi.
        """)

else:

    st.info("Silakan masukkan data cuaca di sidebar dan tekan tombol Hitung Rekomendasi.")