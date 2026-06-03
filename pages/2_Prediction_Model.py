import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model # type: ignore
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
  
st.set_page_config(
    page_title="Prediction Model | Soil Moisture",
    page_icon="🤖",
    layout="wide"
)

# =========================================
# CSS
# =========================================
st.markdown("""
<style>
body, .stApp { background-attachment: fixed; }
[data-testid="stSidebar"] { background: linear-gradient(to bottom, #a8e6a3, #81c784) !important; }
[data-testid="stSidebar"] * { color: black !important; font-weight: 600; }
.card { padding: 20px; border-radius: 12px; margin-bottom: 15px; transition: transform 0.2s, box-shadow 0.2s; color: white; }
.card:hover { transform: translateY(-5px); box-shadow: 0 8px 16px rgba(0,0,0,0.3); }
.card-metric { background-color: #66bb6a; color: black; }
.card-decision { background-color: #ef5350; }
.section-header { font-size: 28px; font-weight: 600; margin-top: 30px; margin-bottom: 15px; }
.divider { height: 2px; background-color: #00796b; margin: 25px 0; border-radius: 1px; }
[data-testid="stSidebar"] .stSelectbox>div>div { background-color: #000000 !important; color: white !important; }
@media (prefers-color-scheme: dark) {
    [data-testid="stSidebar"] .stSelectbox>div>div { background-color: #ffffff !important; color: black !important; }
}
</style>
""", unsafe_allow_html=True)


# =========================================
# SIDEBAR
# =========================================
st.sidebar.header("Model Settings")
model_option = st.sidebar.selectbox("Select Model", ["Random Forest", "GRU", "Transformer"])
window_size = st.sidebar.selectbox("Window Size", [7, 14, 21], index=2)

# =========================================
# LOAD MODELS
# =========================================
@st.cache_resource
def load_models(window):
    path = f"models/window{window}/"
    rf_model = joblib.load(path + "random_forest_model.pkl")
    scaler_X = joblib.load(path + "scaler_X.pkl")
    scaler_y = joblib.load(path + "scaler_y.pkl")
    gru_model = load_model(path + "gru_final.keras")
    transformer_model = load_model(path + "transformer_model.keras")
    return rf_model, scaler_X, scaler_y, gru_model, transformer_model

rf_model, scaler_X, scaler_y, gru_model, transformer_model = load_models(window_size)

# =========================================
# LOAD DATASET
# =========================================
st.markdown('<div class="section-header">Upload Dataset</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Upload Dataset CSV", type=["csv"])

if uploaded_file is None:
    st.info("Silakan upload dataset terlebih dahulu untuk menjalankan simulasi.")
    st.stop()

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df["TANGGAL"] = pd.to_datetime(df["TANGGAL"])
    df.set_index("TANGGAL", inplace=True)
    df.sort_index(inplace=True)
    return df

df = load_data(uploaded_file)

# =========================================
# SPLIT & SCALE DATA
# =========================================
train_size = int(len(df) * 0.8)
train = df.iloc[:train_size]
test = df.iloc[train_size:]
X_test = test.drop(columns=["GWETROOT"])
y_test = test[["GWETROOT"]]
X_test_scaled = scaler_X.transform(X_test)
y_test_scaled = scaler_y.transform(y_test)

# =========================================
# WINDOWING FUNCTION
# =========================================
def create_sequences(X, y, window):
    X_seq, y_seq = [], []
    for i in range(len(X)-window):
        X_seq.append(X[i:i+window])
        y_seq.append(y[i+window])
    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = create_sequences(X_test_scaled, y_test_scaled, window_size)
dates = test.index[window_size:]

# =========================================
# WINDOWING SHAPE INFORMATION
# =========================================
st.markdown('<div class="section-header">Windowing Dataset Shape (Testing Data)</div>', unsafe_allow_html=True)
n_features = X_test.shape[1]
# GRU and Transformer shape
gru_shape = X_seq.shape
# Random Forest shape (flatten)
rf_shape = (X_seq.shape[0], X_seq.shape[1] * X_seq.shape[2])
col1, col2 = st.columns(2)
with col1:
    st.write("### GRU and Transformer Input Shape")
    st.write("Sequence Shape :", gru_shape)
with col2:
    st.write("### Random Forest Input Shape")
    st.write("Flatten Shape :", rf_shape)

# =========================================
# MODEL PREDICTION
# =========================================
if model_option == "Random Forest":
    X_model = X_seq.reshape(X_seq.shape[0], -1)
    pred_scaled = rf_model.predict(X_model)
elif model_option == "GRU":
    pred_scaled = gru_model.predict(X_seq)
else:
    pred_scaled = transformer_model.predict(X_seq)

# =========================================
# DENORMALIZE
# =========================================
y_pred = scaler_y.inverse_transform(pred_scaled.reshape(-1,1)).flatten()
y_true = scaler_y.inverse_transform(y_seq.reshape(-1,1)).flatten()

# =========================================
# EVALUATION
# =========================================
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)

st.markdown('<div class="section-header">Model Evaluation</div>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
col1.markdown(f'<div class="card card-metric">MAE<br>{mae:.4f}</div>', unsafe_allow_html=True)
col2.markdown(f'<div class="card card-metric">RMSE<br>{rmse:.4f}</div>', unsafe_allow_html=True)
col3.markdown(f'<div class="card card-metric">R²<br>{r2:.4f}</div>', unsafe_allow_html=True)

# =========================================
# IRRIGATION DECISION
# =========================================
sm_min, sm_max = 0.713, 0.887
lit_min, lit_max = 50.0, 70.0
def get_irrigation_details(soil_moisture):
    # Linear conversion NASA -> Literature
    persen = lit_min + (soil_moisture - sm_min) / (sm_max - sm_min) * (lit_max - lit_min)
    persen = np.clip(persen, 35, 95)
    # Decision logic
    if persen < 50:
        decision = "ON"
    elif 50 <= persen <= 70:
        decision = "STANDBY"
    else:
        decision = "OFF"

    return persen, decision

converted = [get_irrigation_details(x) for x in y_pred.flatten()]
persen_list, decisions = zip(*converted)
weather_features = test.iloc[window_size:][["TAVG","RH_AVG","RR","SS"]]

result_df = pd.DataFrame({
    "Date": dates,
    "TAVG": weather_features["TAVG"].values,
    "RH_AVG": weather_features["RH_AVG"].values,
    "RR": weather_features["RR"].values,
    "SS": weather_features["SS"].values,
    "Actual_GWET": y_true.flatten(),
    "Predicted_GWET": y_pred.flatten(),
    "Moisture_Percentage": persen_list,
    "Decision": decisions
})

st.markdown('<div class="section-header">Prediction Results</div>', unsafe_allow_html=True)
st.dataframe(result_df.round(3))

# =========================================
# VISUALIZATION
# =========================================
st.markdown('<div class="section-header">Prediction Visualization</div>', unsafe_allow_html=True)
fig, ax = plt.subplots(figsize=(12,5))
ax.plot(dates, y_true, label="Actual")
ax.plot(dates, y_pred, label="Predicted")
ax.set_title(f"{model_option} - Actual vs Predicted GWETROOT")
ax.set_xlabel("Date")
ax.set_ylabel("Root Zone Soil Moisture")
ax.legend()
ax.grid(True)
fig.autofmt_xdate()
st.pyplot(fig)

# =========================================
# SCATTER PLOT VISUALIZATION
# =========================================
st.markdown('<div class="section-header">Scatter Plot Visualization</div>', unsafe_allow_html=True)
fig_scatter, ax_scatter = plt.subplots(figsize=(6, 4))

ax_scatter.scatter(y_true, y_pred, alpha=0.5, color='blue', label='Data Poin')

max_val = max(max(y_true), max(y_pred))
min_val = min(min(y_true), min(y_pred))
ax_scatter.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', lw=2, label='Garis Ideal')

ax_scatter.set_title(f'Scatter Plot: Actual vs Predicted ({model_option})', fontsize=14)
ax_scatter.set_xlabel('Actual GWETROOT (NASA POWER)', fontsize=12)
ax_scatter.set_ylabel(f'Predicted {model_option}', fontsize=12)
ax_scatter.text(min_val + 0.02, max_val - 0.05, f'$R^2 = {r2:.4f}$', fontsize=13,
         bbox=dict(facecolor='white', alpha=0.7))
ax_scatter.legend()
ax_scatter.grid(True, linestyle='--', alpha=0.6)

st.pyplot(fig_scatter)

# =========================================
# WATERING RECOMMENDATION DISTRIBUTION
# =========================================
st.markdown('<div class="section-header">Watering Recommendation Distribution</div>', unsafe_allow_html=True)
decision_counts = result_df["Decision"].value_counts()
st.bar_chart(decision_counts)

# =========================================
# WATERING RECOMMENDATION VISUALIZATION
# =========================================
st.markdown('<div class="section-header">Watering Recommendation Visualization</div>', unsafe_allow_html=True)
fig2, ax2 = plt.subplots(figsize=(14,6))

ax2.plot(result_df["Date"],
         result_df["Moisture_Percentage"],
         label="Predicted Soil Moisture (%)",
         linewidth=2)

# Threshold
ax2.axhline(y=50, linestyle='--', label="Lower Threshold (50% - ON)", color='red')
ax2.axhline(y=70, linestyle='--', label="Upper Threshold (70% - OFF)", color='green')

# Zone shading
ax2.fill_between(result_df["Date"], 0, 50, alpha=0.1, label='Zone: ON', color='red')
ax2.fill_between(result_df["Date"], 50, 70, alpha=0.1, label='Zone: STANDBY', color='orange')
ax2.fill_between(result_df["Date"], 70, 100, alpha=0.1, label='Zone: OFF', color='green')

ax2.set_xlabel("Date")
ax2.set_ylabel("Soil Moisture (%)")
ax2.set_title(f"Watering Recommendations Based on {model_option} Prediction (Mustard Leaf Literature Scale)")
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_ylim(30,100)

fig2.autofmt_xdate()

st.pyplot(fig2)

# =========================================
# WATERING RECOMMENDATION STATISTICS
# =========================================
st.markdown('<div class="section-header">Watering Recommendation Statistics</div>', unsafe_allow_html=True)
total_data = len(result_df)
st.write(f"Total Data: **{total_data}**")
decision_counts = result_df["Decision"].value_counts()
decision_percentage = (decision_counts / total_data) * 100
stats_df = pd.DataFrame({
    "Count": decision_counts,
    "Percentage (%)": decision_percentage.round(2)
})
st.dataframe(stats_df)