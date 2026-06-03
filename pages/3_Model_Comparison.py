import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from tensorflow.keras.models import load_model # type: ignore
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Model Comparison | Soil Moisture",
    page_icon="🔍",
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
.card-metric { background-color: #ffb74d; color: black; }
.card-decision { background-color: #66bb6a; }
.section-header { font-size: 28px; font-weight: 600; margin-top: 30px; margin-bottom: 15px; }
.divider { height: 2px; background-color: #00796b; margin: 25px 0; border-radius: 1px; }
</style>
""", unsafe_allow_html=True)


# =========================================
# MODEL COMPARISON DATA
# =========================================
st.markdown('<div class="section-header">Upload Dataset</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Upload Dataset CSV", type=["csv"])

if uploaded_file is None:
    st.info("👆 Silakan upload dataset CSV terlebih dahulu untuk melihat perbandingan model.")
    st.stop()

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df["TANGGAL"] = pd.to_datetime(df["TANGGAL"])
    df.set_index("TANGGAL", inplace=True)
    df.sort_index(inplace=True)
    return df

df = load_data(uploaded_file)

@st.cache_resource
def load_all_models_and_scalers(window):
    path = f"models/window{window}/"
    rf_model = joblib.load(path + "random_forest_model.pkl")
    scaler_X = joblib.load(path + "scaler_X.pkl")
    scaler_y = joblib.load(path + "scaler_y.pkl")
    gru_model = load_model(path + "gru_final.keras")
    transformer_model = load_model(path + "transformer_model.keras")
    return rf_model, scaler_X, scaler_y, gru_model, transformer_model

def create_sequences(X, y, window):
    X_seq, y_seq = [], []
    for i in range(len(X)-window):
        X_seq.append(X[i:i+window])
        y_seq.append(y[i+window])
    return np.array(X_seq), np.array(y_seq)

train_size = int(len(df) * 0.8)
train = df.iloc[:train_size]
test = df.iloc[train_size:]
X_test = test.drop(columns=["GWETROOT"])
y_test = test[["GWETROOT"]]

@st.cache_data(show_spinner=False)
def compute_metrics(_df):
    results = []
    windows = [7, 14, 21]
    
    for w in windows:
        rf, s_X, s_y, gru, trans = load_all_models_and_scalers(w)
        
        X_test_scaled = s_X.transform(X_test)
        y_test_scaled = s_y.transform(y_test)
        
        X_seq, y_seq = create_sequences(X_test_scaled, y_test_scaled, w)
        
        # RF
        X_model = X_seq.reshape(X_seq.shape[0], -1)
        pred_rf_scaled = rf.predict(X_model)
        y_pred_rf = s_y.inverse_transform(pred_rf_scaled.reshape(-1,1)).flatten()
        
        # GRU
        pred_gru_scaled = gru.predict(X_seq, verbose=0)
        y_pred_gru = s_y.inverse_transform(pred_gru_scaled.reshape(-1,1)).flatten()
        
        # Transformer
        pred_trans_scaled = trans.predict(X_seq, verbose=0)
        y_pred_trans = s_y.inverse_transform(pred_trans_scaled.reshape(-1,1)).flatten()
        
        y_true = s_y.inverse_transform(y_seq.reshape(-1,1)).flatten()
        
        # calculate metrics
        models_pred = [("Random Forest", y_pred_rf), ("Transformer", y_pred_trans), ("GRU", y_pred_gru)]
        for m_name, m_pred in models_pred:
            mae = mean_absolute_error(y_true, m_pred)
            rmse = np.sqrt(mean_squared_error(y_true, m_pred))
            r2 = r2_score(y_true, m_pred)
            
            results.append({
                "Window": w,
                "Model": m_name,
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "R2": round(r2, 4)
            })
            
    return pd.DataFrame(results)

with st.spinner("Evaluating models... This may take a moment."):
    comparison_data = compute_metrics(df)

st.markdown('<div class="section-header">Model Performance Comparison</div>', unsafe_allow_html=True)

st.subheader("Evaluation Table")
st.dataframe(comparison_data)

# =========================================
# BAR CHART VISUALIZATION
# =========================================
st.subheader("Evaluation Comparison Visualization")
windows = [7,14,21]

rf_r2 = comparison_data[comparison_data['Model'] == 'Random Forest']['R2'].tolist()
tr_r2 = comparison_data[comparison_data['Model'] == 'Transformer']['R2'].tolist()
gru_r2 = comparison_data[comparison_data['Model'] == 'GRU']['R2'].tolist()

rf_mae = comparison_data[comparison_data['Model'] == 'Random Forest']['MAE'].tolist()
tr_mae = comparison_data[comparison_data['Model'] == 'Transformer']['MAE'].tolist()
gru_mae = comparison_data[comparison_data['Model'] == 'GRU']['MAE'].tolist()

rf_rmse = comparison_data[comparison_data['Model'] == 'Random Forest']['RMSE'].tolist()
tr_rmse = comparison_data[comparison_data['Model'] == 'Transformer']['RMSE'].tolist()
gru_rmse = comparison_data[comparison_data['Model'] == 'GRU']['RMSE'].tolist()

x = np.arange(len(windows))
width = 0.25

fig, axes = plt.subplots(1,3, figsize=(18,5))

# R2
axes[0].bar(x-width, rf_r2, width, label="Random Forest", color="#ffa726")
axes[0].bar(x, tr_r2, width, label="Transformer", color="#66bb6a")
axes[0].bar(x+width, gru_r2, width, label="GRU", color="#42a5f5")
axes[0].set_title("R2 Comparison")
axes[0].set_xticks(x)
axes[0].set_xticklabels(windows)
axes[0].set_xlabel("Window Size")
axes[0].legend()
axes[0].grid(True)

# MAE
axes[1].bar(x-width, rf_mae, width, color="#ffa726")
axes[1].bar(x, tr_mae, width, color="#66bb6a")
axes[1].bar(x+width, gru_mae, width, color="#42a5f5")
axes[1].set_title("MAE Comparison")
axes[1].set_xticks(x)
axes[1].set_xticklabels(windows)
axes[1].set_xlabel("Window Size")
axes[1].grid(True)

# RMSE
axes[2].bar(x-width, rf_rmse, width, color="#ffa726")
axes[2].bar(x, tr_rmse, width, color="#66bb6a")
axes[2].bar(x+width, gru_rmse, width, color="#42a5f5")
axes[2].set_title("RMSE Comparison")
axes[2].set_xticks(x)
axes[2].set_xticklabels(windows)
axes[2].set_xlabel("Window Size")
axes[2].grid(True)

st.pyplot(fig)

# =========================================
# BEST MODEL
# =========================================
best_model_row = comparison_data.loc[comparison_data['R2'].idxmax()]
st.markdown('<div class="section-header">Best Model</div>', unsafe_allow_html=True)
st.markdown(f"""
<div class="card card-decision">
<b>{best_model_row['Model']} (Window Size = {best_model_row['Window']})</b><br>
Performance:<br>
- MAE : {best_model_row['MAE']:.4f}<br>
- RMSE : {best_model_row['RMSE']:.4f}<br>
- R² : {best_model_row['R2']:.4f}
</div>
""", unsafe_allow_html=True)