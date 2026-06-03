import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns # type: ignore
import numpy as np
    
st.set_page_config(
    page_title="Data Exploration | Soil Moisture",
    page_icon="📊",
    layout="wide"
)

# =========================================
# CSS
# =========================================
st.markdown("""
<style>
body, .stApp {background-attachment: fixed; }
[data-testid="stSidebar"] {background: linear-gradient(to bottom, #a8e6a3, #81c784) !important; }
[data-testid="stSidebar"] * {color: black !important; font-weight: 600; }
.card {padding: 20px; border-radius: 12px; margin-bottom: 15px; transition: transform 0.2s, box-shadow 0.2s; color: white; }
.card:hover {transform: translateY(-5px); box-shadow: 0 8px 16px rgba(0,0,0,0.3); }
.section-header {font-size: 28px; font-weight: 600; margin-top: 30px; margin-bottom: 15px; }
.divider {height: 2px; background-color: #00796b; margin: 25px 0; border-radius: 1px; }
</style>
""", unsafe_allow_html=True)


# =========================================
# CONTENT PAGE
# =========================================
st.title("🌱 Dataset Exploration")

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df["TANGGAL"] = pd.to_datetime(df["TANGGAL"])
    df.set_index("TANGGAL", inplace=True)
    return df

uploaded_file = st.file_uploader("Upload Dataset CSV", type=["csv"])

if uploaded_file is None:
    st.info("👆 Silakan upload dataset CSV terlebih dahulu untuk melihat eksplorasi data.")
    st.stop()

df = load_data(uploaded_file)

st.markdown('<div class="section-header">Dataset Information</div>', unsafe_allow_html=True)
total_data = len(df)
st.dataframe(df.head(20))

train_size = int(total_data * 0.8)
train = df.iloc[:train_size]
test = df.iloc[train_size:]

col1, col2, col3 = st.columns(3)

col1.metric("Total Dataset", total_data)
col2.metric("Training Data 80%", len(train))
col3.metric("Testing Data 20%", len(test))

st.write("### Data Period")

st.write(f"Train Period : {train.index.min()} to {train.index.max()}")
st.write(f"Test Period  : {test.index.min()} to {test.index.max()}")

st.markdown('<div class="section-header">Feature and Target Variables</div>', unsafe_allow_html=True)

target_variable = "GWETROOT"
input_features = [col for col in df.columns if col != target_variable]

col1, col2 = st.columns(2)

with col1:
    st.write("### Input Features (X)")
    st.write(input_features)

with col2:
    st.write("### Target Variable (Y)")
    st.write(target_variable)

st.markdown('<div class="section-header">Dataset Statistics</div>', unsafe_allow_html=True)
st.dataframe(df.describe())

st.markdown('<div class="section-header">Missing Values</div>', unsafe_allow_html=True)
st.write(df.isnull().sum())

st.markdown('<div class="section-header">Outlier Detection (Boxplot)</div>', unsafe_allow_html=True)
fig, ax = plt.subplots(figsize=(12,5))
sns.boxplot(data=df, ax=ax)
ax.set_title("Boxplot After Cleaning")
ax.set_xlabel("Variables")
ax.set_ylabel("Value")
st.pyplot(fig)

st.markdown('<div class="section-header">Correlation Heatmap</div>', unsafe_allow_html=True)
corr = df.corr()
fig, ax = plt.subplots(figsize=(6,4))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, cbar_kws={'shrink':0.8}, ax=ax)
ax.set_title("Correlation Matrix")
st.pyplot(fig)

st.markdown('<div class="section-header">Variable Distribution (Histogram)</div>', unsafe_allow_html=True)
cols = df.columns
fig, axes = plt.subplots(3, 2, figsize=(8,6))
axes = axes.flatten()
for i, col in enumerate(cols):
    sns.histplot(df[col], bins=30, kde=True, ax=axes[i])
    axes[i].set_title(col)
plt.tight_layout()
st.pyplot(fig)

st.markdown('<div class="section-header">Soil Moisture Time Series</div>', unsafe_allow_html=True)
fig, ax = plt.subplots(figsize=(12,5))
ax.plot(df.index, df["GWETROOT"], color="#26a69a", linewidth=2)
ax.set_title("Soil Moisture Time Series")
ax.set_xlabel("Date")
ax.set_ylabel("Soil Moisture")
ax.grid(True)
fig.autofmt_xdate()
st.pyplot(fig)

st.markdown('<div class="section-header">Time Series Trend (All Variables)</div>', unsafe_allow_html=True)
fig, axes = plt.subplots(5, 1, figsize=(10,8), sharex=True)
variables = df.columns
for i, var in enumerate(variables):
    axes[i].plot(df.index, df[var])
    axes[i].set_title(var)
    axes[i].grid(True)
axes[-1].set_xlabel("TANGGAL")
plt.tight_layout()
st.pyplot(fig)