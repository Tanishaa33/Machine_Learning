import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

from src.feature_engineering import (
    apply_feature_engineering,
    transform_features
)

# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="MediPredict AI | Insurance Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "medical_insurance_model.pkl"

# 3. TRENDING GLASSMORPHISM & BENTO CSS

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* Global Reset & Typography */
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background-color: #090D16;
    background-image: 
        radial-gradient(at 15% 10%, rgba(16, 185, 129, 0.12) 0px, transparent 45%),
        radial-gradient(at 85% 85%, rgba(6, 182, 212, 0.10) 0px, transparent 45%);
    color: #F8FAFC;
}

.block-container {
    max-width: 1200px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

/* Hide default Streamlit chrome */
#MainMenu {visibility: hidden;}
header {visibility: hidden;}
footer {visibility: hidden;}

/* Top Navbar Pill */
.top-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.3);
    color: #34D399;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    margin-bottom: 0.75rem;
}

.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.15;
    background: linear-gradient(135deg, #FFFFFF 0%, #94A3B8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.4rem;
}

.hero-subtitle {
    color: #94A3B8;
    font-size: 1.05rem;
    font-weight: 400;
    margin-bottom: 1.8rem;
}

/* Glassmorphism Form Container */
[data-testid="stForm"] {
    background: rgba(15, 23, 42, 0.65);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    padding: 28px;
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.35);
}

/* Input Labels & Fields */
label, .stSelectbox label, .stNumberInput label {
    color: #CBD5E1 !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: rgba(30, 41, 59, 0.75) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 12px !important;
    color: #F8FAFC !important;
    transition: all 0.2s ease;
}

div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: #10B981 !important;
    box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.2) !important;
}

/* Primary Gradient CTA Button */
div.stButton > button,
[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #10B981 0%, #059669 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.01em;
    min-height: 52px;
    box-shadow: 0 8px 20px rgba(16, 185, 129, 0.28);
    transition: all 0.25s ease;
}

div.stButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 26px rgba(16, 185, 129, 0.42);
    background: linear-gradient(135deg, #34D399 0%, #10B981 100%) !important;
}

/* Right Column Result Bento Card */
.bento-card {
    background: rgba(15, 23, 42, 0.65);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    padding: 28px;
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.35);
    height: 100%;
}

.result-highlight {
    background: linear-gradient(145deg, rgba(16, 185, 129, 0.15) 0%, rgba(6, 182, 212, 0.08) 100%);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    margin-bottom: 20px;
}

.price-label {
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6EE7B7;
    font-weight: 700;
    margin-bottom: 6px;
}

.price-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.5rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    margin: 0;
}

.monthly-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
    color: #94A3B8;
    margin-top: 8px;
}

/* Risk / Factor Pills */
.pill-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 16px;
    background: rgba(30, 41, 59, 0.5);
    border-radius: 12px;
    margin-bottom: 10px;
    border: 1px solid rgba(255, 255, 255, 0.05);
}

.pill-key {
    color: #94A3B8;
    font-size: 0.88rem;
}

.pill-val {
    font-weight: 600;
    color: #F1F5F9;
    font-size: 0.9rem;
}

.status-tag {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
}

.tag-green { background: rgba(16, 185, 129, 0.18); color: #34D399; }
.tag-amber { background: rgba(245, 158, 11, 0.18); color: #FBBF24; }
.tag-red   { background: rgba(239, 68, 68, 0.18); color: #F87171; }

.disclaimer-box {
    font-size: 0.78rem;
    color: #64748B;
    line-height: 1.5;
    margin-top: 16px;
    padding-top: 14px;
    border-top: 1px solid rgba(255, 255, 255, 0.06);
}

.footer-modern {
    text-align: center;
    color: #64748B;
    font-size: 0.82rem;
    margin-top: 3rem;
}
</style>
""", unsafe_allow_html=True)

# 4. LOAD TRAINED MODEL
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    bundle = joblib.load(MODEL_PATH)
    required_keys = ["model", "encoder", "scaler", "feature_names"]
    missing_keys = [key for key in required_keys if key not in bundle]

    if missing_keys:
        raise KeyError(f"Missing model components: {missing_keys}")

    return bundle

try:
    bundle = load_model()
except Exception as error:
    st.error("Unable to load the trained model.")
    st.exception(error)
    st.stop()

model = bundle["model"]
encoder = bundle["encoder"]
scaler = bundle["scaler"]
feature_names = bundle["feature_names"]

# 5. HELPER & PREDICTION FUNCTIONS

def get_bmi_category(bmi_val: float):
    if bmi_val < 18.5:
        return "Underweight", "tag-amber"
    elif bmi_val < 25.0:
        return "Healthy Weight", "tag-green"
    elif bmi_val < 30.0:
        return "Overweight", "tag-amber"
    else:
        return "Obese Range", "tag-red"

def predict_insurance_charges(age, sex, bmi, children, smoker, region):
    input_data = pd.DataFrame({
        "age": [age],
        "sex": [sex],
        "bmi": [bmi],
        "children": [children],
        "smoker": [smoker],
        "region": [region]
    })

    engineered_data = apply_feature_engineering(input_data.copy())
    processed_data = transform_features(engineered_data, encoder, scaler)
    processed_data = processed_data.reindex(columns=feature_names, fill_value=0)

    prediction = model.predict(processed_data)[0]
    return float(prediction)

# 6. HERO HEADER

st.markdown("""
<div>
    <div class="top-badge">✦ AI-POWERED ACTUARIAL ENGINE</div>
    <div class="hero-title">MediPredict Intelligence</div>
    <div class="hero-subtitle">Instant, machine-learning medical insurance cost estimation tailored to your health profile.</div>
</div>
""", unsafe_allow_html=True)

# 7. SPLIT BENTO WORKSPACE (LEFT: FORM | RIGHT: LIVE OUTPUT)

left_col, right_col = st.columns([1.35, 1], gap="large")

with left_col:
    with st.form("insurance_prediction_form"):
        st.markdown("#### 📋 Applicant Profile")
        st.caption("Adjust the parameters below to compute your estimated annual premium.")

        c1, c2 = st.columns(2, gap="medium")

        with c1:
            age = st.number_input("Age (Years)", min_value=1, max_value=120, value=30, step=1)
            sex = st.selectbox("Biological Sex", ["female", "male"], format_func=lambda x: x.title())
            children = st.number_input("Dependents / Children", min_value=0, max_value=20, value=0, step=1)

        with c2:
            bmi = st.number_input("Body Mass Index (BMI)", min_value=10.0, max_value=80.0, value=24.5, step=0.1)
            smoker = st.selectbox(
                "Tobacco / Smoking Status",
                ["no", "yes"],
                format_func=lambda x: "Non-Smoker" if x == "no" else "Smoker"
            )
            region = st.selectbox(
                "Residential Region",
                ["northeast", "northwest", "southeast", "southwest"],
                format_func=lambda x: x.title()
            )

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("⚡ Generate Cost Estimate", use_container_width=True)

with right_col:
    # Run initial baseline prediction on first load so the dashboard looks alive immediately
    try:
        prediction = predict_insurance_charges(
            age=age,
            sex=sex,
            bmi=bmi,
            children=children,
            smoker=smoker,
            region=region
        )
        monthly_est = prediction / 12.0
        bmi_label, bmi_tag = get_bmi_category(bmi)
        smoker_tag = "tag-red" if smoker == "yes" else "tag-green"
        smoker_text = "High Impact (Smoker)" if smoker == "yes" else "Standard (Non-Smoker)"

        st.markdown(f"""
        <div class="bento-card">
            <div class="result-highlight">
                <div class="price-label">Estimated Annual Premium</div>
                <div class="price-value">₹ {prediction:,.2f}</div>
                <div class="monthly-sub">≈ ₹ {monthly_est:,.2f} / month</div>
            </div>
            <div style="font-weight: 700; font-size: 0.95rem; margin-bottom: 12px; color: #E2E8F0;">
                Risk & Profile Breakdown
            </div>
            <div class="pill-row">
                <span class="pill-key">BMI Classification ({bmi:.1f})</span>
                <span class="status-tag {bmi_tag}">{bmi_label}</span>
            </div>
            <div class="pill-row">
                <span class="pill-key">Smoking Risk Factor</span>
                <span class="status-tag {smoker_tag}">{smoker_text}</span>
            </div>
            <div class="pill-row">
                <span class="pill-key">Covered Household</span>
                <span class="pill-val">{age} yrs • {children} {"Child" if children == 1 else "Children"}</span>
            </div>
            <div class="pill-row">
                <span class="pill-key">Region & Sex</span>
                <span class="pill-val">{region.title()} • {sex.title()}</span>
            </div>
            <div class="disclaimer-box">
                ⓘ <strong>Model Note:</strong> Generated via Gradient Boosting Regressor. Figures represent statistical estimates for planning purposes and do not constitute a binding insurance quote.
            </div>
        </div>
        """, unsafe_allow_html=True)

    except Exception as error:
        st.error("Prediction could not be generated.")
        st.exception(error)

# 8. FOOTER

st.markdown("""
<div class="footer-modern">
    MediPredict AI &nbsp;•&nbsp; Powered by Gradient Boosting Regressor &nbsp;•&nbsp; Real-Time Actuarial Inference
</div>
""", unsafe_allow_html=True)