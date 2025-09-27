import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# --- Load saved model, scaler, and feature columns ---
model = pickle.load(open("ids_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
feature_cols = pickle.load(open("feature_cols.pkl", "rb"))

st.title("🚨 AI-Powered Intrusion Detection System")

# --- File uploader ---
uploaded_file = st.file_uploader("📂 Upload Network Traffic CSV", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("### 📊 Uploaded Data (First 5 Rows):")
    st.write(data.head())

    # --- Preprocess categorical features ---
    cat_cols = data.select_dtypes(include=['object']).columns
    for col in cat_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))

    # --- Prepare features ---
    if 'label' in data.columns:
        X = data.drop('label', axis=1)
    else:
        X = data.copy()  # no label column in uploaded CSV

    # --- Check for missing columns ---
    missing_cols = [c for c in feature_cols if c not in X.columns]
    if missing_cols:
        st.error(f"Uploaded CSV is missing columns: {missing_cols}")
    else:
        # Select only training features in correct order
        X = X[feature_cols]

        # --- Scale features ---
        X_scaled = scaler.transform(X)

        # --- Make predictions ---
        predictions = model.predict(X_scaled)

        # --- Map predictions to human-readable labels ---
        # Adjust according to your training labels
        label_map = {0: "Normal", 1: "Attack"}  
        predictions_readable = [label_map[p] for p in predictions]

        # --- Display predictions ---
        st.write("### ✅ Predictions (First 20 Rows):")
        st.write(predictions_readable[:20])

        # --- Summary counts ---
        summary = pd.Series(predictions_readable).value_counts()
        st.write("### 📈 Summary:")
        st.write(summary)

        # --- Pie chart visualization ---
        fig, ax = plt.subplots()
        ax.pie(summary, labels=summary.index, autopct="%1.1f%%", colors=["#4CAF50", "#F44336"])
        ax.set_title("Prediction Distribution")
        st.pyplot(fig)
