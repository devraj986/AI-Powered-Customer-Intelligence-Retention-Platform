
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Intelligence Hub",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Client Data Set for Student Project Workbook.xlsx"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.pkl"
STATIC_DIR = BASE_DIR / "static"

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
    .stApp {
        background-color: #F5F8FC;
    }

    [data-testid="stHeader"] {
        background-color: #F5F8FC;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    h1, h2, h3 {
        color: #142D4E !important;
        font-family: 'Arial', sans-serif;
    }

    p, label {
        color: #526477;
    }

    [data-testid="stMetric"] {
        background: white;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #E2EAF2;
        box-shadow: 0 3px 12px rgba(20,45,78,0.04);
    }

    [data-testid="stMetricLabel"] {
        color: #65788B !important;
        font-size: 14px;
    }

    [data-testid="stMetricValue"] {
        color: #142D4E !important;
        font-weight: 700;
    }

    .hero {
        background: linear-gradient(110deg, #142D4E, #176B75);
        padding: 30px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white !important;
        margin-bottom: 8px;
    }

    .hero p {
        color: #DCEAF0 !important;
        margin-bottom: 0;
    }

    .section-label {
        color: #16838A;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 5px;
    }

    .info-card {
        background: white;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #E2EAF2;
        margin-bottom: 15px;
    }

    .info-card h4 {
        color: #142D4E;
        margin-bottom: 8px;
    }

    .info-card p {
        color: #65788B;
        margin-bottom: 0;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #176B75;
        color: white;
        border: none;
        border-radius: 9px;
        padding: 10px 22px;
        font-weight: 600;
        min-height: 42px;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #12535C;
        color: white;
        border: none;
    }

    div[data-testid="stForm"] {
        background: white;
        padding: 24px;
        border-radius: 15px;
        border: 1px solid #E2EAF2;
    }

    div[data-testid="stTabs"] button {
        color: #526477;
    }

    hr {
        border-color: #E2EAF2;
    }

    .footer {
        text-align: center;
        color: #8292A2;
        font-size: 12px;
        padding-top: 25px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_excel(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()
model = load_model()

FEATURE_COLUMNS = [
    "Age_Group",
    "Region",
    "Customer_Segment",
    "Tenure_Months",
    "Monthly_Spend_INR",
    "Transactions_90D",
    "Support_Tickets_90D",
    "Avg_Response_Hours",
    "Satisfaction_Score",
    "App_Logins_30D",
    "Days_Since_Last_Purchase",
    "Discount_Usage_Pct",
    "Payment_Failures_90D"
]

# ==========================================
# TOP HEADER
# ==========================================

header_col1, header_col2 = st.columns([3, 1])

with header_col1:
    st.markdown("""
    <div style="display:flex; align-items:center; gap:12px;">
        <div style="background:#176B75; padding:12px;
                    border-radius:12px; color:white; font-size:24px;">
            ◈
        </div>
        <div>
            <h2 style="margin:0; color:#142D4E;">
                Customer Intelligence Hub
            </h2>
            <p style="margin:0; color:#8292A2; font-size:13px;">
                AI-Powered Customer Retention Platform
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

with header_col2:
    st.markdown("""
    <div style="text-align:right; padding-top:12px;">
        <span style="background:#E0F3ED; color:#167A5B;
                     padding:8px 13px; border-radius:20px;
                     font-size:12px; font-weight:600;">
            ● SYSTEM ACTIVE
        </span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==========================================
# NAVIGATION
# ==========================================

page = st.radio(
    "Navigate",
    [
        "Overview",
        "Prediction",
        "Analytics",
        "Performance",
        "Insights"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown("---")

# ==========================================
# DASHBOARD / OVERVIEW
# ==========================================

if page == "Overview":

    total = len(df)
    churned = (df["Churned"] == "Yes").sum()
    retained = (df["Churned"] == "No").sum()
    churn_rate = round((churned / total) * 100, 2)

    st.markdown("""
    <div class="hero">
        <div style="font-size:12px; letter-spacing:2px;
                    color:#B8DDE0; font-weight:700;">
            CUSTOMER ANALYTICS OVERVIEW
        </div>
        <h1>Understand. Predict. Retain.</h1>
        <p>
            Monitor customer behaviour and identify churn patterns
            using machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">KEY BUSINESS METRICS</div>',
                unsafe_allow_html=True)
    st.subheader("Customer Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Retained Customers", f"{retained:,}")
    c4.metric("Churn Rate", f"{churn_rate}%")

    st.markdown("---")

    st.subheader("Customer Churn Distribution")

    left, right = st.columns(2)

    with left:
        chart_path = STATIC_DIR / "churn_distribution.png"
        if chart_path.exists():
            st.image(
                str(chart_path),
                caption="Overall Customer Churn Distribution",
                use_container_width=True
            )
        else:
            st.info("Churn distribution chart is not available.")

    with right:
        chart_path = STATIC_DIR / "churn_by_region.png"
        if chart_path.exists():
            st.image(
                str(chart_path),
                caption="Customer Churn by Region",
                use_container_width=True
            )
        else:
            st.info("Regional churn chart is not available.")

    st.markdown("""
    <div class="info-card">
        <h4>Platform Overview</h4>
        <p>
            This platform provides customer churn prediction,
            customer behaviour analysis, model evaluation and
            individual customer insights.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# CUSTOMER PREDICTION
# ==========================================

elif page == "Prediction":

    st.markdown('<div class="section-label">MACHINE LEARNING</div>',
                unsafe_allow_html=True)
    st.title("Customer Churn Prediction")

    st.write(
        "Enter the customer information below to estimate "
        "the likelihood of customer churn."
    )

    with st.form("prediction_form"):

        st.subheader("01. Customer Profile")

        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.selectbox(
                "Age Group",
                sorted(df["Age_Group"].dropna().unique())
            )
            region = st.selectbox(
                "Region",
                sorted(df["Region"].dropna().unique())
            )
            segment = st.selectbox(
                "Customer Segment",
                sorted(df["Customer_Segment"].dropna().unique())
            )
            tenure = st.number_input(
                "Tenure (Months)", min_value=0.0, value=12.0
            )
            spend = st.number_input(
                "Monthly Spend (INR)", min_value=0.0, value=2000.0
            )

        with c2:
            transactions = st.number_input(
                "Transactions in 90 Days", min_value=0, value=5
            )
            tickets = st.number_input(
                "Support Tickets in 90 Days", min_value=0, value=1
            )
            response = st.number_input(
                "Average Response Hours", min_value=0.0, value=2.0
            )
            satisfaction = st.slider(
                "Satisfaction Score", 1, 5, 3
            )

        with c3:
            logins = st.number_input(
                "App Logins in 30 Days", min_value=0, value=10
            )
            last_purchase = st.number_input(
                "Days Since Last Purchase", min_value=0, value=15
            )
            discount = st.slider(
                "Discount Usage (%)", 0, 100, 20
            )
            failures = st.number_input(
                "Payment Failures in 90 Days", min_value=0, value=0
            )

        submitted = st.form_submit_button(
            "Generate Prediction →",
            use_container_width=True
        )

    if submitted:

        customer_data = {
            "Age_Group": age,
            "Region": region,
            "Customer_Segment": segment,
            "Tenure_Months": tenure,
            "Monthly_Spend_INR": spend,
            "Transactions_90D": transactions,
            "Support_Tickets_90D": tickets,
            "Avg_Response_Hours": response,
            "Satisfaction_Score": satisfaction,
            "App_Logins_30D": logins,
            "Days_Since_Last_Purchase": last_purchase,
            "Discount_Usage_Pct": discount,
            "Payment_Failures_90D": failures
        }

        input_df = pd.DataFrame(
            [customer_data],
            columns=FEATURE_COLUMNS
        )

        result = model.predict(input_df)[0]
        probability = round(
            model.predict_proba(input_df)[0][1] * 100, 2
        )

        st.markdown("---")
        st.subheader("Prediction Report")

        result_col, probability_col = st.columns(2)

        with result_col:
            if result == 1:
                st.error("HIGHER CHURN RISK\n\nCustomer is predicted to churn.")
            else:
                st.success("LOWER CHURN RISK\n\nCustomer is predicted not to churn.")

        with probability_col:
            st.metric(
                "Predicted Churn Probability",
                f"{probability}%"
            )
            st.progress(int(probability))

        st.caption(
            "This is a model-based estimate, not a guaranteed "
            "customer outcome."
        )

# ==========================================
# CUSTOMER ANALYTICS
# ==========================================

elif page == "Analytics":

    st.markdown('<div class="section-label">CUSTOMER BEHAVIOUR</div>',
                unsafe_allow_html=True)
    st.title("Customer Analytics")

    st.write(
        "Explore customer churn patterns across regions, "
        "segments and satisfaction levels."
    )

    region_data = (
        df.groupby("Region")["Churned"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
        .sort_values(ascending=False)
    )

    segment_data = (
        df.groupby("Customer_Segment")["Churned"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .round(2)
        .sort_values(ascending=False)
    )

    tab1, tab2, tab3 = st.tabs([
        "Regional Analysis",
        "Segment Analysis",
        "Satisfaction Analysis"
    ])

    with tab1:
        st.subheader("Churn Rate by Region")
        st.bar_chart(region_data, horizontal=True)
        st.dataframe(
            region_data.rename("Churn Rate (%)").to_frame(),
            use_container_width=True
        )

    with tab2:
        st.subheader("Churn Rate by Customer Segment")
        st.bar_chart(segment_data, horizontal=True)
        st.dataframe(
            segment_data.rename("Churn Rate (%)").to_frame(),
            use_container_width=True
        )

    with tab3:
        st.subheader("Customer Satisfaction by Churn Status")
        chart_path = STATIC_DIR / "satisfaction_by_churn.png"

        if chart_path.exists():
            st.image(
                str(chart_path),
                use_container_width=True
            )
        else:
            st.info("Satisfaction chart is not available.")

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Performance":

    st.markdown('<div class="section-label">MODEL EVALUATION</div>',
                unsafe_allow_html=True)
    st.title("Model Performance")

    st.write(
        "Comparison and evaluation of the machine learning "
        "models developed for churn prediction."
    )

    comparison = pd.DataFrame({
        "Model": ["Decision Tree", "KNN", "SVM"],
        "Accuracy": [0.6045, 0.6659, 0.5614],
        "Precision": [0.3358, 0.3269, 0.3202],
        "Recall": [0.3566, 0.1318, 0.4419],
        "F1-Score": [0.3459, 0.1878, 0.3713],
        "ROC-AUC": [0.5752, 0.5114, 0.5427]
    })

    st.subheader("Model Comparison")

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "ROC-AUC": "{:.4f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.markdown("---")

    m1, m2, m3 = st.columns(3)
    m1.metric("Selected Model", "SVM")
    m2.metric("Accuracy", "56.14%")
    m3.metric("ROC-AUC", "0.5427")

    st.info(
        "SVM was selected because it achieved the highest recall "
        "and F1-score among the three evaluated models. "
        "Its predictive performance is modest and has limitations."
    )

    st.subheader("SVM Evaluation")

    left, right = st.columns(2)

    with left:
        st.write("Confusion Matrix")
        chart_path = STATIC_DIR / "svm_confusion_matrix.png"

        if chart_path.exists():
            st.image(str(chart_path), use_container_width=True)
        else:
            st.info("Confusion matrix image not available.")

    with right:
        st.write("ROC Curve")
        chart_path = STATIC_DIR / "svm_roc_curve.png"

        if chart_path.exists():
            st.image(str(chart_path), use_container_width=True)
        else:
            st.info("ROC curve image not available.")

# ==========================================
# CUSTOMER INSIGHTS
# ==========================================

elif page == "Insights":

    st.markdown('<div class="section-label">INDIVIDUAL CUSTOMER PROFILE</div>',
                unsafe_allow_html=True)
    st.title("Customer Insights")

    st.write(
        "Search for a customer using their Customer ID "
        "to view their profile and predicted churn status."
    )

    search_col, button_col = st.columns([4, 1])

    with search_col:
        customer_id = st.text_input(
            "Customer ID",
            placeholder="Enter customer ID here..."
        )

    with button_col:
        st.write("")
        st.write("")
        search_clicked = st.button(
            "Search Customer",
            use_container_width=True
        )

    if search_clicked:

        if not customer_id.strip():
            st.warning("Please enter a Customer ID.")

        else:
            matching_customer = df[
                df["Customer_ID"].astype(str).str.strip()
                == customer_id.strip()
            ]

            if matching_customer.empty:
                st.error("Customer ID not found.")

            else:
                customer = matching_customer.iloc[0]

                input_df = pd.DataFrame(
                    [customer[FEATURE_COLUMNS].to_dict()],
                    columns=FEATURE_COLUMNS
                )

                result = model.predict(input_df)[0]

                probability = round(
                    model.predict_proba(input_df)[0][1] * 100, 2
                )

                st.markdown("---")
                st.subheader("Customer Profile")

                p1, p2, p3 = st.columns(3)

                p1.metric("Customer ID", str(customer["Customer_ID"]))
                p2.metric("Monthly Spend", f"₹{customer['Monthly_Spend_INR']}")
                p3.metric("Tenure", f"{customer['Tenure_Months']} months")

                st.subheader("Customer Information")

                details = customer.drop(
                    labels=["Customer_ID", "Churned"]
                )

                st.dataframe(
                    details.rename("Value").to_frame(),
                    use_container_width=True
                )

                st.subheader("Churn Prediction")

                r1, r2 = st.columns(2)

                with r1:
                    if result == 1:
                        st.error("Predicted Status: Churn")
                    else:
                        st.success("Predicted Status: Not Churn")

                with r2:
                    st.metric(
                        "Predicted Churn Probability",
                        f"{probability}%"
                    )
                    st.progress(int(probability))

                st.write(
                    f"**Actual Churn Status:** {customer['Churned']}"
                )

                st.caption(
                    "Predicted churn is an estimate from the trained "
                    "machine learning model."
                )

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div class="footer">
    AI-POWERED CUSTOMER INTELLIGENCE AND RETENTION PLATFORM
    <br>
    Academic Major Project | Machine Learning & Data Analytics
</div>
""", unsafe_allow_html=True)
