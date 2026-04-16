import streamlit as st
import pandas as pd

st.set_page_config(page_title="Retail Forecasting System", layout="wide")

st.title("📊 Retail Sales Forecasting & Inventory Optimization")

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("outputs/predictions.csv")
    inv = pd.read_csv("outputs/inventory_results.csv")
    return df, inv

df, inv = load_data()

# -----------------------------
# Show Raw Data
# -----------------------------
st.subheader("📄 Predictions Data")
st.dataframe(df.head())

# -----------------------------
# Sales Trend
# -----------------------------
st.subheader("📈 Actual vs Predicted Sales")

chart_data = df[['sales', 'predicted_sales']].head(200)
st.line_chart(chart_data)

# -----------------------------
# Inventory Results
# -----------------------------
st.subheader("📦 Inventory Optimization")

st.dataframe(inv)

# -----------------------------
# Key Metrics
# -----------------------------
st.subheader("📊 Key Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Mean Demand", round(inv['Mean_Demand'][0], 2))
col2.metric("Reorder Point", round(inv['Reorder_Point'][0], 2))
col3.metric("Order Quantity", round(inv['Order_Quantity'][0], 2))

st.success("✅ System Running Successfully!")