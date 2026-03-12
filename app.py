import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px

# 1. Page Configuration
st.set_page_config(page_title="Mumbai PropIntelligence", page_icon="🏢", layout="wide")

# 2. Graphite & Cream Professional Theme (Custom CSS)
st.markdown("""
    <style>
    .main { background-color: #FDFCFB; }
    [data-testid="stSidebar"] { background-color: #1A1A1A; color: white; }
    [data-testid="stSidebar"] * { color: #E0E0E0 !important; }
    
    .stButton>button {
        background-color: #007AFF;
        color: white;
        border-radius: 4px;
        border: none;
        padding: 12px 24px;
        width: 100%;
        font-weight: 500;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #005BBF;
        box-shadow: 0 4px 12px rgba(0,122,255,0.3);
    }

    .card {
        background-color: #ffffff;
        padding: 24px;
        border-radius: 8px;
        border: 1px solid #EAEAEA;
        box-shadow: 0 2px 8px rgba(0,0,0,0.02);
        margin-bottom: 20px;
    }

    .result-card {
        background: #FFFFFF;
        padding: 20px;
        border-radius: 4px;
        border-top: 4px solid #007AFF;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        text-align: center;
    }
    .result-label { color: #666666; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; }
    .result-value { color: #1A1A1A; font-size: 1.7rem; font-weight: 700; margin-top: 8px; }

    h1, h2, h3 { color: #1A1A1A; font-family: 'Helvetica Neue', sans-serif; font-weight: 700; }
    .quote { font-style: italic; color: #666666; border-left: 3px solid #007AFF; padding-left: 15px; margin: 20px 0; }
    </style>
    """, unsafe_allow_html=True)

# 3. Load Model and Columns
try:
    model = joblib.load("mumbai_price_model.pkl")
    model_columns = joblib.load("model_columns.pkl")
except:
    st.error("Model components missing. Ensure .pkl files are in the directory.")
    st.stop()

# 4. Sidebar: Technical Profile
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/619/619153.png", width=80) 
    st.title("PropIntelligence")
    st.markdown("---")
    st.subheader("Technical Specs")
    st.metric("Model Reliability (R²)", "0.80")
    st.write("**Algorithm:** Random Forest Regressor")
    st.write("**Database:** 76k+ Mumbai Records")
    st.write("---")
    st.subheader("Developer")
    st.write("**Pranali Dalvi**")
    st.write("AI & Data Science | SPPU")
    st.markdown("---")
    st.caption("Predictions are data-driven estimates for informational use.")

# 5. Main Header
st.title("Mumbai PropIntelligence")
st.markdown("<div class='quote'>'Every home begins as a dream — we help you find its true worth'</div>", unsafe_allow_html=True)

# 6. Inputs Section
col_l, col_r = st.columns(2, gap="large")

with col_l:
    st.markdown("<div class='card'><h3>Property Space</h3>", unsafe_allow_html=True)
    area = st.number_input("Total Area (sq ft)", min_value=100, value=800, step=50)
    bhk = st.radio("BHK Selection", [1, 2, 3, 4, 5], index=1, horizontal=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_r:
    st.markdown("<div class='card'><h3>Market Dynamics</h3>", unsafe_allow_html=True)
    roi = st.slider("Target Yield / ROI (%)", 5.0, 15.0, 9.2)
    liquidity = st.select_slider("Exit Liquidity Index", options=list(range(1, 11)), value=7)
    st.markdown("</div>", unsafe_allow_html=True)

# 7. Prediction & Intelligence Reporting
if st.button("Generate Intelligence Report"):
    input_data = pd.DataFrame(np.zeros((1, len(model_columns))), columns=model_columns)
    input_data["area"] = area
    input_data["bhk"] = bhk
    input_data["expected_roi(%)"] = roi
    input_data["property_liquidity_index"] = liquidity
    input_data["demand_indicator"] = 7.0
    input_data["market_volatitlity_score"] = 4.0

    prediction = model.predict(input_data)[0]
    
    st.divider()
    
    
    r1, r2, r3 = st.columns(3)
    
    with r1:
        st.markdown(f"""<div class='result-card'>
            <div class='result-label'>Market Value</div>
            <div class='result-value'>₹ {prediction:.2f} L</div>
        </div>""", unsafe_allow_html=True)
        
    with r2:
        price_sqft = (prediction * 100000) / area
        st.markdown(f"""<div class='result-card'>
            <div class='result-label'>Price per Sq.Ft</div>
            <div class='result-value'>₹ {price_sqft:.0f}</div>
        </div>""", unsafe_allow_html=True)
        
    with r3:
        st.markdown(f"""<div class='result-card'>
            <div class='result-label'>Confidence</div>
            <div class='result-value'>80.4% R²</div>
        </div>""", unsafe_allow_html=True)

    # 8. Visual Sensitivity Analysis
    st.markdown("---")
    st.markdown("### Price Sensitivity Analysis")
    
    areas_range = np.linspace(area * 0.7, area * 1.3, 12)
    prices_range = []
    
    for a in areas_range:
        temp_input = pd.DataFrame(np.zeros((1, len(model_columns))), columns=model_columns)
        temp_input["area"] = a
        temp_input["bhk"] = bhk
        temp_input["expected_roi(%)"] = roi
        temp_input["property_liquidity_index"] = liquidity
        temp_input["demand_indicator"] = 7.0
        temp_input["market_volatitlity_score"] = 4.0
        prices_range.append(model.predict(temp_input)[0])
    
    chart_df = pd.DataFrame({"Area": areas_range, "Price": prices_range})
    fig = px.line(chart_df, x="Area", y="Price", markers=True, color_discrete_sequence=['#007AFF'])
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)', 
        paper_bgcolor='rgba(0,0,0,0)', 
        xaxis_title="Area (sq. ft.)", 
        yaxis_title="Estimated Price (₹ L)"
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown("<div class='quote'>'A dream written down with a date becomes a goal.'</div>", unsafe_allow_html=True)
st.caption("Developed by Pranali Dalvi | AI & DS Branch | SPPU 2028 Batch")