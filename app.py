import streamlit as st
import numpy as np
import joblib
import pandas as pd

# =========================
# Load Model
# =========================
@st.cache_resource
def load_model():
    return joblib.load("random_forest_tumor_model.joblib")

model = load_model()

# Feature names in the exact same order as training
feature_columns = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave points_mean"
]

# =========================
# App Title & Styling
# =========================
st.set_page_config(page_title="Tumor Prediction App", page_icon="🩺", layout="centered")

st.markdown(
    """
    <style>
        .main {background-color: #f9f9f9;}
        h1, h2, h3 {color: #333;}
        .stButton>button {
            background-color: #0099ff;
            color: white;
            border-radius: 12px;
            height: 3em;
            width: 100%;
            font-size: 16px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🩺 Tumor Prediction App")
st.write("Enter tumor characteristics to predict **Benign** or **Malignant** using our trained Random Forest model.")

# =========================
# User Input Form
# =========================
st.subheader("🔍 Enter Tumor Characteristics")

with st.form(key="tumor_form"):
    cols = st.columns(2)
    inputs = []

    for idx, feature in enumerate(feature_columns):
        with cols[idx % 2]:
            val = st.number_input(feature.replace("_", " ").title(), min_value=0.0, step=0.01)
            inputs.append(val)

    submit_button = st.form_submit_button("Predict")

# =========================
# Prediction
# =========================
if submit_button:
    features = np.array([inputs])
    prediction = model.predict(features)[0]
    prediction_proba = model.predict_proba(features)[0]

    if prediction == 1:
        st.error(f"⚠️ Prediction: Malignant Tumor ({prediction_proba[1]*100:.2f}%)")
    else:
        st.success(f"✅ Prediction: Benign Tumor ({prediction_proba[0]*100:.2f}%)")

    # Probability chart
    prob_df = pd.DataFrame({
        "Class": ["Benign", "Malignant"],
        "Probability": prediction_proba
    })
    st.bar_chart(prob_df.set_index("Class"))

# =========================
# Footer
# =========================
st.markdown("---")
st.caption("Developed with ❤️ using Streamlit & Random Forest")
