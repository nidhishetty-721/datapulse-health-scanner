import streamlit as st
import pandas as pd
import numpy as np

# Page configuration
st.set_page_config(page_title="DataPulse", layout="wide")

st.title("🩺 DataPulse: Dataset Health & Integrity Scanner")
st.write("Automated dataset quality profiler and imputation engine for ML pipelines.")

# File Uploader
uploaded_file = st.file_uploader("Upload raw CSV dataset", type=["csv"])

if uploaded_file is not None:
    # Load Dataset
    df = pd.read_csv(uploaded_file)
    
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head(5))
    
    # Calculate Data Health Index
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = df.isnull().sum().sum()
    duplicate_rows = df.duplicated().sum()
    
    corrupted_cells = missing_cells + (duplicate_rows * df.shape[1])
    health_score = round(100 - (corrupted_cells / total_cells * 100), 1)
    
    # Display Health Metrics
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric(label="Overall Data Health Score", value=f"{health_score}%")
    col2.metric(label="Total Missing Values", value=f"{missing_cells}")
    col3.metric(label="Duplicate Rows Found", value=f"{duplicate_rows}")
    
    # Column Quality Breakdown
    st.subheader("🔍 Column-wise Quality Report")
    issue_data = []
    
    for col in df.columns:
        null_count = df[col].isnull().sum()
        dtype = str(df[col].dtype)
        null_pct = round((null_count / len(df)) * 100, 1)
        issue_data.append({
            "Column Name": col, 
            "Data Type": dtype, 
            "Missing Values": null_count, 
            "Missing %": f"{null_pct}%"
        })
    
    st.table(pd.DataFrame(issue_data))
    
    # Automated Imputation & Cleaning Engine
    st.subheader("⚡ Automated Cleaning Engine")
    if st.button("Auto-Clean Dataset"):
        cleaned_df = df.copy()
        
        # Deduplication
        cleaned_df = cleaned_df.drop_duplicates()
        
        # Smart Imputation Strategy
        for col in cleaned_df.columns:
            if cleaned_df[col].dtype in ['int64', 'float64']:
                cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
            else:
                cleaned_df[col] = cleaned_df[col].fillna("Unknown")
                
        st.success("Dataset successfully cleaned and imputed!")
        
        # Export Production-Ready CSV
        csv_data = cleaned_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Cleaned CSV File",
            data=csv_data,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )