
"""
Streamlit app tailored for NASA C-MAPSS FD001 files.
Features:
- Parse C-MAPSS text files (train/test/RUL)
- Landing page with dataset overview & health
- Sensor trends per unit with interactive Plotly charts
- RUL gauges showing true RUL (when available) or model predictions (if model is provided)
- Anomaly heatmap using z-score
- SHAP explainability if a model is provided
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import shap
from pathlib import Path

st.set_page_config(layout="wide", page_title="C-MAPSS Predictive Maintenance Dashboard")

# C-MAPSS column names for FD datasets (commonly used format: unit, cycle, 3 settings, 21 sensors)
CMAPSS_COLS = ['unit','cycle'] + [f'op_setting_{i}' for i in range(1,4)] + [f'sensor_{i}' for i in range(1,22)]

@st.cache_data(show_spinner=False)
def load_cmapss(path):
    # read space-separated, variable whitespace, no header
    df = pd.read_csv(path, sep='\s+', header=None, names=CMAPSS_COLS, engine='python')
    return df

@st.cache_data()
def load_rul(path):
    # RUL file for test sets: one RUL per row
    s = pd.read_csv(path, header=None).iloc[:,0]
    return s

def compute_rul_train(df):
    # For train: RUL = max_cycle_per_unit - cycle
    max_cycle = df.groupby('unit')['cycle'].transform('max')
    return max_cycle - df['cycle']

def merge_test_rul(test_df, rul_series):
    # Append RUL per unit at last cycle
    df = test_df.copy()
    # compute remaining cycles to failure for test units using provided rul_series (aligned by unit index)
    # rul_series index corresponds to unit 1..N in order
    rul_map = {unit: int(rul) for unit, rul in zip(sorted(df['unit'].unique()), rul_series.tolist())}
    # compute true max_cycle per unit in test + provided rul to derive failure cycle
    max_cycle = df.groupby('unit')['cycle'].transform('max')
    # predicted failure cycle = max_cycle + provided_rul_for_unit
    df['true_failure_cycle'] = df['unit'].map(rul_map) + max_cycle[df.index] - (max_cycle[df.index] - df['cycle']).values
    # compute true RUL per row: (failure_cycle - cycle)
    df['true_rul'] = df.apply(lambda r: rul_map[r['unit']] + (max_cycle.loc[r.name] - r['cycle']) if False else np.nan, axis=1)
    # Simpler: set true_rul only for the last cycle row per unit (useful for gauge)
    last_rows = df.groupby('unit').tail(1).copy()
    last_rows['true_rul'] = rul_series.values
    return df, last_rows.set_index('unit')['true_rul']

st.sidebar.title("C-MAPSS Dashboard Controls")
st.sidebar.markdown("Provide file paths or keep defaults if files are in the working directory.")

default_train = "/mnt/data/train_FD001.txt"
default_test = "/mnt/data/test_FD001.txt"
default_rul = "/mnt/data/RUL_FD001.txt"

train_path = st.sidebar.text_input("Train file path", default_train)
test_path = st.sidebar.text_input("Test file path", default_test)
rul_path = st.sidebar.text_input("Test RUL file path (optional)", default_rul)

model_path = st.sidebar.text_input("RUL model path (joblib, optional)", "path/to/rul_model.joblib")

# Load data
st.sidebar.info("Loading data (cached)")
try:
    train_df = load_cmapss(train_path)
    test_df = load_cmapss(test_path)
    st.sidebar.success("Loaded train & test files")
except Exception as e:
    st.sidebar.error(f"Failed to load C-MAPSS files: {e}")
    st.stop()

# Compute RUL for train
train_df = train_df.copy()
train_df['RUL'] = compute_rul_train(train_df)

# Try to load RUL for test (optional)
test_rul_series = None
if Path(rul_path).exists():
    try:
        test_rul_series = load_rul(rul_path)
        st.sidebar.success("Loaded test RUL file")
    except Exception as e:
        st.sidebar.warning(f"Could not load test RUL: {e}")

# Asset overview
st.title("C-MAPSS Predictive Maintenance Dashboard (FD001)")
st.header("Landing — Dataset overview & health")
col1, col2, col3 = st.columns(3)
col1.metric("Train rows", f"{len(train_df):,}")
col2.metric("Test rows", f"{len(test_df):,}")
col3.metric("Num units (train)", train_df['unit'].nunique())

with st.expander("Train summary statistics (sensors)"):
    st.dataframe(train_df.select_dtypes(include=[np.number]).describe().T)

# Unit selector
st.sidebar.header("Unit / Time selection")
unit_list = sorted(train_df['unit'].unique())
unit = st.sidebar.selectbox("Select unit (from train)", unit_list, index=0)
unit_df = train_df[train_df['unit']==unit].copy()

# Sensor Trends
st.header("Sensor Trends (unit-level)")
sensor_cols = [c for c in train_df.columns if c.startswith('sensor_')]
sensor = st.selectbox("Sensor to plot", sensor_cols, index=0)
fig = px.line(unit_df, x='cycle', y=sensor, title=f"Unit {unit} — {sensor} over cycles")
fig.update_layout(hovermode='x unified')
st.plotly_chart(fig, use_container_width=True)

# RUL display for selected unit (true if train, or last cycles if test)
st.header("RUL Predictions / Status")
st.subheader(f"Unit {unit}")
# show true RUL at last cycle for train
last_train_row = unit_df.tail(1).iloc[0]
true_rul_train = int(last_train_row['RUL'])
st.metric("True RUL (train last cycle)", f"{true_rul_train} cycles")

# If model is provided, use it to predict on numeric features
model = None
try:
    if model_path and Path(model_path).exists():
        model = joblib.load(model_path)
        st.sidebar.success("Loaded model")
    else:
        st.sidebar.info("No model loaded; provide a joblib model path to enable predictions")
except Exception as e:
    st.sidebar.warning(f"Failed to load model: {e}")

if model is not None:
    # Prepare numeric features from the last row of the selected unit
    feat_cols = [c for c in train_df.columns if train_df[c].dtype.kind in 'fi' and c not in ['unit','cycle']]
    last_row = unit_df[feat_cols].iloc[-1].fillna(0).values.reshape(1, -1)
    try:
        pred = model.predict(last_row)[0]
    except Exception as e:
        pred = None
        st.warning(f"Model prediction failed: {e}")
    if pred is not None:
        # Gauge chart
        g = go.Figure(go.Indicator(mode="gauge+number", value=float(pred),
                                   title={'text': "Predicted cycles to failure (model)"},
                                   gauge={'axis': {'range':[0, max(1000, float(pred)*1.5)]}}))
        st.plotly_chart(g, use_container_width=True)

# Anomaly heatmap for selected unit (recent cycles)
st.header("Anomaly Detection (z-score heatmap)")
window = st.slider("Show last N cycles for heatmap", min_value=20, max_value=min(500, len(unit_df)), value=min(100, len(unit_df)))
recent = unit_df.tail(window)
numeric = recent[sensor_cols].fillna(0)
z = (numeric - numeric.mean())/numeric.std().replace(0,1)
sev = np.abs(z).T
fig_h = px.imshow(sev, aspect='auto', labels=dict(x="cycle (index)", y="sensor", color="abs(z-score)"),
                  x=recent['cycle'].tolist(), y=numeric.columns.tolist())
st.plotly_chart(fig_h, use_container_width=True)

# Explainability (SHAP) — on model if available
st.header("Explainability (SHAP)")
if model is not None:
    try:
        # Build sample numeric dataframe for SHAP explainer
        numeric_all = train_df[feat_cols].fillna(0)
        sample = numeric_all.sample(min(200, len(numeric_all)), random_state=42)
        explainer = shap.Explainer(model.predict, sample)
        shap_vals = explainer(sample)
        mean_abs = np.abs(shap_vals.values).mean(axis=0)
        feat_imp = pd.DataFrame({'feature': sample.columns, 'mean_abs_shap': mean_abs})
        feat_imp = feat_imp.sort_values('mean_abs_shap', ascending=False).head(30)
        fig_bar = px.bar(feat_imp, x='mean_abs_shap', y='feature', orientation='h', title="Mean |SHAP| per feature")
        st.plotly_chart(fig_bar, use_container_width=True)
    except Exception as e:
        st.info(f"SHAP explainability failed: {e}")
else:
    st.info("Upload a joblib model in the sidebar to enable SHAP explainability.")

st.markdown("""
**Notes:** 
- This app assumes FD001 format (unit, cycle, 3 op settings, 21 sensors). 
- If your dataset columns differ, adapt CMAPSS_COLS accordingly.
- For test RUL merging, you can provide RUL_FD001.txt in the sidebar.
""")
