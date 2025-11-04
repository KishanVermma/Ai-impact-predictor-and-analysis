# 08_dashboard_demo.ipynb

# ✅ Imports
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# -----------------------------
# 1. Load processed features and models
# -----------------------------
df = pd.read_csv("data/processed/features.csv")

feature_cols = [
    "ai_exposure_score",
    "skill_index",
    "avg_education_years",
    "technical_skill_level",
    "avg_wage"
]

X = df[feature_cols]
job_titles = df["job_title"]

clf = joblib.load("models/classifier.pkl")
scaler = joblib.load("models/scaler.pkl")

X_scaled = scaler.transform(X)

# SHAP explainer
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_scaled)

# -----------------------------
# 2. Streamlit UI
# -----------------------------
st.title("AI Job Impact Predictor Dashboard")
st.markdown("""
Select a job from the dropdown to see its predicted AI impact and feature contributions.
""")

# Job selection
selected_job = st.selectbox("Select Job", job_titles)

# Fetch job index
job_idx = df[df["job_title"] == selected_job].index[0]

# Prediction
predicted_impact = clf.predict([X_scaled[job_idx]])[0]
st.subheader(f"Predicted AI Impact: {predicted_impact}")

# Show feature values
st.subheader("Job Features")
st.dataframe(df.loc[job_idx, feature_cols])

# SHAP explanation
st.subheader("SHAP Feature Contribution")

# Get predicted class index
pred_class_idx = list(clf.classes_).index(predicted_impact)

# SHAP values for selected job & class
shap_vals = shap_values[pred_class_idx][job_idx, :]

# Create a bar plot
fig, ax = plt.subplots(figsize=(10,6))
shap.plots.bar(
    shap.Explanation(values=shap_vals,
                     base_values=explainer.expected_value[pred_class_idx],
                     data=X.iloc[job_idx, :],
                     feature_names=feature_cols),
    max_display=10,
    show=False
)
plt.title(f"SHAP Feature Contributions for {selected_job} ({predicted_impact})")
plt.tight_layout()
st.pyplot(fig)
