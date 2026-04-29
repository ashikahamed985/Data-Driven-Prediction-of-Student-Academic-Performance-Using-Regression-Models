# ============================================================
#  STUDENT PERFORMANCE ANALYSIS — Streamlit App
#  Fixed version: no SHAP/torch dependency
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

@st.cache_resource
def load_models():
    models = {}
    for name, fname in [
        ("Random Forest", "model_random_forest.pkl"),
        ("XGBoost",       "model_xgboost.pkl"),
        ("LightGBM",      "model_lightgbm.pkl"),
        ("MLP (sklearn)", "model_mlp_tuned.pkl"),
    ]:
        try:    models[name] = joblib.load(fname)
        except: pass
    try:    models["mlp_scaler"] = joblib.load("mlp_scaler.pkl")
    except: models["mlp_scaler"] = None
    return models

models      = load_models()
BEST_NAME   = next((m for m in ["XGBoost","LightGBM","Random Forest"] if m in models), list(models.keys())[0])
best_model  = models[BEST_NAME]
FEATURES    = ['Hours_Studied', 'Attendance', 'Parental_Involvement', 'Access_to_Resources', 'Extracurricular_Activities', 'Sleep_Hours', 'Previous_Scores', 'Motivation_Level', 'Internet_Access', 'Tutoring_Sessions', 'Family_Income', 'Teacher_Quality', 'Peer_Influence', 'Physical_Activity', 'Learning_Disabilities', 'Parental_Education_Level', 'Distance_from_Home', 'School_Type_Public', 'Gender_Male']

st.title("🎓 Student Performance Predictor")
st.markdown("**Predict a student exam score using Machine Learning.**")
st.markdown("---")

st.sidebar.header("📋 Student Information")
st.sidebar.subheader("📚 Academic")
hours   = st.sidebar.slider("Hours Studied / Week",      1,  44, 20)
attend  = st.sidebar.slider("Attendance (%)",            60, 100, 80)
prev    = st.sidebar.slider("Previous Scores",           50, 100, 75)
tutor   = st.sidebar.slider("Tutoring Sessions/month",   0,   8,  1)
st.sidebar.subheader("🧠 Personal")
sleep   = st.sidebar.slider("Sleep Hours / Night",       4,  10,  7)
phys    = st.sidebar.slider("Physical Activity hrs/wk",  0,   6,  3)
motiv   = st.sidebar.selectbox("Motivation Level",       ["Low","Medium","High"], index=1)
extra   = st.sidebar.selectbox("Extracurricular",        ["Yes","No"])
dis     = st.sidebar.selectbox("Learning Disabilities",  ["Yes","No"], index=1)
st.sidebar.subheader("🏠 Background")
par_inv = st.sidebar.selectbox("Parental Involvement",   ["Low","Medium","High"], index=1)
income  = st.sidebar.selectbox("Family Income",          ["Low","Medium","High"], index=1)
access  = st.sidebar.selectbox("Access to Resources",    ["Low","Medium","High"], index=1)
net     = st.sidebar.selectbox("Internet Access",        ["Yes","No"])
school  = st.sidebar.selectbox("School Type",            ["Public","Private"])
teacher = st.sidebar.selectbox("Teacher Quality",        ["Low","Medium","High"], index=1)
peer    = st.sidebar.selectbox("Peer Influence",         ["Negative","Neutral","Positive"], index=1)
edu     = st.sidebar.selectbox("Parental Education",     ["High School","College","Postgraduate"], index=1)
dist    = st.sidebar.selectbox("Distance from Home",     ["Near","Moderate","Far"])
gender  = st.sidebar.selectbox("Gender",                 ["Male","Female"])

lmh  = {"Low":0,"Medium":1,"High":2}
peer_m = {"Negative":0,"Neutral":1,"Positive":2}
edu_m  = {"High School":0,"College":1,"Postgraduate":2}
dist_m = {"Near":0,"Moderate":1,"Far":2}

inp = {
    "Hours_Studied":hours, "Attendance":attend, "Parental_Involvement":lmh[par_inv],
    "Access_to_Resources":lmh[access], "Extracurricular_Activities":1 if extra=="Yes" else 0,
    "Sleep_Hours":sleep, "Previous_Scores":prev, "Motivation_Level":lmh[motiv],
    "Internet_Access":1 if net=="Yes" else 0, "Tutoring_Sessions":tutor,
    "Family_Income":lmh[income], "Teacher_Quality":lmh[teacher],
    "School_Type_Public":1 if school=="Public" else 0, "Peer_Influence":peer_m[peer],
    "Physical_Activity":phys, "Learning_Disabilities":1 if dis=="Yes" else 0,
    "Parental_Education_Level":edu_m[edu], "Distance_from_Home":dist_m[dist],
    "Gender_Male":1 if gender=="Male" else 0,
}
input_df = pd.DataFrame([inp])[FEATURES]

score = float(best_model.predict(input_df)[0])
score = round(min(max(score, 0), 100), 2)

if score >= 70:   risk, color, emoji, desc = "Low Risk",    "green",  "✅", "Student likely to perform well."
elif score >= 60: risk, color, emoji, desc = "Medium Risk", "orange", "⚠️", "Student may need some support."
else:             risk, color, emoji, desc = "High Risk",   "red",    "🚨", "Student needs immediate intervention."

c1, c2, c3 = st.columns(3)
with c1: st.metric(f"Predicted Score ({BEST_NAME})", f"{score} / 100")
with c2:
    st.markdown(f"### {emoji} {risk}")
    st.markdown(f"<span style='color:{color}'>{desc}</span>", unsafe_allow_html=True)
with c3:
    st.markdown("**Score gauge:**")
    st.progress(int(score))
    st.caption(f"{score}% of maximum")

st.markdown("---")
st.subheader("🔍 Feature Importance (Random Forest)")
st.markdown("Which factors matter most for predicting student performance:")

try:
    rf   = models["Random Forest"]
    imps = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
    cols = ["#e67e22" if i >= len(imps)-5 else "#3498db" for i in range(len(imps))]
    fig, ax = plt.subplots(figsize=(8,6))
    imps.plot(kind="barh", ax=ax, color=cols, edgecolor="white")
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importance — Random Forest\n(orange = top 5)")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.subheader("🎯 Top 3 Factors")
    for rank, (feat, val) in enumerate(imps.sort_values(ascending=False).head(3).items(), 1):
        friendly = feat.replace("_"," ").replace(" Public","").replace(" Male","")
        st.markdown(f"**{rank}. {friendly}** — importance: **{val:.4f}**")
except Exception as e:
    st.warning(f"Could not load feature importance: {e}")

st.markdown("---")
st.subheader("📊 All Models — Predictions for This Student")
rows = []
for name, model in models.items():
    if name == "mlp_scaler": continue
    try:
        X = models["mlp_scaler"].transform(input_df) if name=="MLP (sklearn)" and models.get("mlp_scaler") else input_df
        p = round(min(max(float(model.predict(X)[0]),0),100),2)
        rows.append({"Model":name,"Predicted Score":p})
    except: pass

if rows:
    pdf = pd.DataFrame(rows).sort_values("Predicted Score", ascending=False)
    st.dataframe(pdf, use_container_width=True, hide_index=True)
    fig2, ax2 = plt.subplots(figsize=(7,3))
    ax2.barh(pdf["Model"], pdf["Predicted Score"], color="steelblue", edgecolor="white")
    ax2.set_xlabel("Predicted Score"); ax2.set_xlim(0,100)
    ax2.set_title("All Models — This Student")
    for i,v in enumerate(pdf["Predicted Score"]): ax2.text(v+0.5,i,f"{v}",va="center",fontsize=10)
    plt.tight_layout(); st.pyplot(fig2); plt.close()

st.markdown("---")
with st.expander("📄 Full input summary"):
    st.dataframe(pd.DataFrame({"Feature":list(inp.keys()),"Value":list(inp.values())}),
                 use_container_width=True, hide_index=True)

st.markdown("---")
st.caption(f"🎓 Student Performance Analysis | Model: {BEST_NAME} | Built with Streamlit")
