import streamlit as st

st.set_page_config(
    page_title="Soil Moisture Prediction",
    page_icon="🌱",
    layout="wide"
)

# =================================================
# CSS
# =================================================
st.markdown("""
<style>
/* BODY & MAIN BACKGROUND */
body, .stApp {
    background-attachment: fixed;
}

/* SIDEBAR STREAMLIT */
[data-testid="stSidebar"] {
    background: linear-gradient(to bottom, #a8e6a3, #81c784) !important;
}

/* Sidebar black */
[data-testid="stSidebar"] * {
    color: black !important;
    font-weight: 600;
}

.login-card{
    max-width:400px;
    margin:auto;
    padding:30px;
    border-radius:15px;
    background: linear-gradient(135deg,#26a69a,#66bb6a);
    box-shadow:0 10px 20px rgba(0,0,0,0.2);
    color:white;
}

.login-title{
    text-align:center;
    font-size:28px;
    font-weight:700;
    margin-bottom:20px;
}

.stTextInput input{
    border-radius:8px;
}

.stButton>button{
    width:100%;
    border-radius:8px;
    background:#00796b;
    color:white;
    font-weight:600;
}

/* CARD BASE STYLE */
.card {
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 15px;
    transition: transform 0.2s, box-shadow 0.2s;
    color: white;
}

/* CARD HOVER */
.card:hover {
    transform: translateY(-5px);
    box-shadow: 0 8px 16px rgba(0,0,0,0.3);
}

/* CARD COLORS */
.card-prediction { background-color: #26a69a; }      
.card-performance { background-color: #ffb74d; color: black; }  
.card-irrigation { background-color: #42a5f5; }      
.card-weather { background-color: #66bb6a; }         
.card-soil { background-color: #ab47bc; }            
.card-input { background-color: #ffa726; color: black; }  
.card-target { background-color: #29b6f6; }          
.card-decision { background-color: #ef5350; }        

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
</style>
""", unsafe_allow_html=True)


# =========================================
# TITLE
# =========================================
st.markdown('<div class="card card-prediction"><h1>🌱 Soil Moisture Prediction Models</h1>'
            '<p>Selamat datang di <b>Dashboard Prediksi Kelembapan Tanah</b>.<br>'
            'Sistem ini menggunakan <b>Metode Machine Learning dan Deep Learning</b> '
            'untuk memprediksi kelembaban tanah pada zona akar dan memberikan <b>rekomendasi penyiraman</b> tanaman sawi.</p></div>', unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# =========================================
# DASHBOARD FEATURES
# =========================================
st.markdown('<div class="section-header">📊 Dashboard Features</div>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="card card-prediction">🤖 <b>Soil Moisture Prediction</b><br>'
                'Memprediksi kelembapan tanah menggunakan:<br>'
                '- Random Forest<br>'
                '- GRU<br>'
                '- Transformer</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card card-performance">📈 <b>Model Performance Comparison</b><br>'
                'Bandingkan kinerja model menggunakan:<br>'
                '- MAE<br>'
                '- RMSE<br>'
                '- R² Score</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="card card-irrigation">💧 <b>Watering Recommendation</b><br>'
                'Hasilkan rekomendasi penyiraman:<br>'
                '- ON<br>'
                '- STANDBY<br>'
                '- OFF</div>', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# =========================================
# DATA SOURCE
# =========================================
st.markdown('<div class="section-header">🌦 Data Sources</div>', unsafe_allow_html=True)
st.markdown('<div class="card card-weather">'
            '<b>Weather Data</b><br>'
            'Data cuaca diperoleh dari <b>BMKG (Badan Meteorologi, Klimatologi, dan Geofisika)</b> '
            'melalui <b>Stasiun Meteorologi Trunojoyo</b>.<br><br>'
            'Variabel-variabel tersebut meliputi:<br>'
            '- 🌡 <b>TAVG</b> — Average air temperature (°C)<br>'
            '- 💧 <b>RH_AVG</b> — Average relative humidity (%)<br>'
            '- 🌧 <b>RR</b> — Rainfall (mm)<br>'
            '- ☀ <b>SS</b> — Sunshine duration (hours/day)'
            '</div>', unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# =========================================
# SOIL MOISTURE DATA
# =========================================
st.markdown('<div class="section-header">🌍 Soil Moisture Data</div>', unsafe_allow_html=True)
st.markdown('<div class="card card-soil">'
            'Data kelembaban tanah diperoleh dari <b>NASA POWER</b> menggunakan <b>data MERRA-2 reanalysis</b> '
            'pada koordinat yang sama dengan lokasi stasiun BMKG.<br><br>'
            'Variabel yang digunakan:<br>'
            '- 🌱 <b>GWETROOT</b> — Root zone soil wetness<br>'
            'Rentang nilai: 0–100 cm<br>'
            'Nilai ini mewakili <b>rasio kelembapan tanah aktual terhadap kondisi tanah jenuh</b>.'
            '</div>', unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# =========================================
# MODEL INPUT & OUTPUT
# =========================================
st.markdown('<div class="section-header">⚙️ Model Variables</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="card card-input"><b>Input Variables (X)</b><br>'
                '- 🌡 TAVG<br>'
                '- 💧 RH_AVG<br>'
                '- 🌧 RR<br>'
                '- ☀ SS</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card card-target"><b>Target Variable (Y)</b><br>'
                '- 🌱 GWETROOT<br>'
                '(Root Zone Soil Moisture)</div>', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# =========================================
# IRRIGATION DECISION
# =========================================
st.markdown('<div class="section-header">💧 Watering Recommendation</div>', unsafe_allow_html=True)
st.markdown('<div class="card card-decision">'
            'Sistem rekomendasi penyiraman didasarkan pada <b>aturan pengambilan keputusan berbasis ambang batas</b>.<br><br>'
            'Nilai kelembapan tanah yang diprediksi dibandingkan dengan <b>kisaran kelembaban tanah optimal</b> '
            'untuk tanaman sawi yang disebutkan dalam penelitian sebelumnya pada sistem irigasi cerdas tanaman sawi:<br>'
            'Pranidana, A. M., Qamal, M., & Risawandi. (2025). Smart valve irrigation system using fuzzy logic for mustard. Journal of Applied Informatics and Computing, 9(5), 2212–2219.<br><br>'
            '- 🔵 <b>ON</b> → Kelembapan tanah relatif kering → penyiraman direkomendasikan<br>'
            '- 🟡 <b>STANDBY</b> → Kelembapan tanah optimal → penyiraman belum direkomendasikan<br>'
            '- 🟢 <b>OFF</b> → Kelembapan tanah cukup basah → penyiraman tidak direkomendasikan'
            '</div>', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# =========================================
# DATASET ACCESS
# =========================================
st.markdown('<div class="section-header">📂 Research Dataset</div>', unsafe_allow_html=True)

st.markdown(
"""
<div class="card card-weather">
<b>Public Dataset Repository</b><br><br>

Dataset yang digunakan dalam penelitian ini tersedia untuk umum dan dapat diakses melalui 
<b>Mendeley Data Repository</b>.

🔗 <b>Dataset Link:</b><br>
<a href="https://data.mendeley.com/datasets/4c7tj3nx32/2" target="_blank">
https://data.mendeley.com/datasets/4c7tj3nx32/2
</a><br>

Repositori ini berisi variabel meteorologi dan data kelembaban tanah zona perakaran 
digunakan untuk melatih dan mengevaluasi model machine learning and deep learning dalam penelitian ini.
</div>
""",
unsafe_allow_html=True
)

st.info("⬅️ Gunakan menu sidebar untuk menjelajahi **Data Exploration, Prediction Model, Model Comparison, and Mustard Watering Recomendation**.")