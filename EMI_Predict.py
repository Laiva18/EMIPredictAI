# =====================================
# EMI Prediction Platform - Streamlit
# =====================================
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Load Pipelines
# -----------------------------
xgb_clf = joblib.load("xgb_pipeline.pkl")
xgb_reg = joblib.load("xgb_regression_pipeline.pkl")
rf_clf = joblib.load("rf_classification_pipeline.pkl")
rf_reg = joblib.load("rf_regression_pipeline.pkl")

# -----------------------------
# Utility Functions
# -----------------------------
def set_main_background():
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(to bottom, #E3F2FD, #BBDEFB); color: #0B3D91; }
        h1, h2, h3, h4, h5, h6 { font-family: 'Arial Black', sans-serif; }
        </style>
        """,
        unsafe_allow_html=True
    )

def center_content():
    st.markdown(
        """
        <style>
        .reportview-container .main .block-container{
            max-width: 900px; margin-left:auto; margin-right:auto;
            padding-top: 2rem; padding-bottom: 2rem;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

def prepare_input_df(user_data):
    df = pd.DataFrame([user_data])
    df['total_monthly_expenses'] = (
        df['travel_expenses'] + df['groceries_utilities'] + df['other_monthly_expenses'] +
        df['monthly_rent'] + df['school_fees'] + df['college_fees'] + df['current_emi_amount']
    )
    df['savings_ratio'] = (df['bank_balance'] + df['emergency_fund']) / df['monthly_salary']
    df['debt_to_income_ratio'] = df['current_emi_amount'] / df['monthly_salary']

    salary_bins = [0, 30000, 60000, 100000, 150000, np.inf]
    salary_labels = ['very_low', 'low', 'medium', 'high', 'very_high']
    df['salary_bracket'] = pd.cut(df['monthly_salary'], bins=salary_bins, labels=salary_labels)
    return df

def display_result_card(title, value, emoji, color):
    st.markdown(
        f"""
        <div style='background-color:{color};padding:25px;margin:10px;border-radius:15px;text-align:center;
                    box-shadow: 3px 3px 10px rgba(0,0,0,0.2)'>
            <h3 style='color:white;font-weight:bold'>{emoji} {title}</h3>
            <h2 style='color:white;font-weight:bold'>{value}</h2>
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------
# Session state for reset
# -----------------------------
if "reset_counter" not in st.session_state:
    st.session_state.reset_counter = 0

def reset_inputs():
    st.session_state.reset_counter += 1  # Increment counter to reset form

# -----------------------------
# Layout & Sidebar
# -----------------------------
set_main_background()
center_content()
st.sidebar.title("💳 EMI Prediction Portal")
pages = ["Home 🏠", "XGBoost Models ⚡", "Random Forest Models 🌳", "Model Comparison 🔍"]
page = st.sidebar.radio("Navigate", pages)

# -----------------------------
# Home Page
# -----------------------------
if page == "Home 🏠":
    st.markdown(
        """
        <h1 style='text-align:center;color:#0B3D91;font-family:Arial Black'>Welcome to EMI Prediction Platform</h1>
        <p style='text-align:center;color:#0B3D91;font-size:20px'>
            Predict your EMI eligibility and maximum EMI using advanced Machine Learning models.<br>
            Optimized for banks and financial institutions.
        </p>
        """,
        unsafe_allow_html=True
    )

# -----------------------------
# User Input Form
# -----------------------------
def user_input_form():
    with st.form(key=f"user_form_{st.session_state.reset_counter}"):
        st.subheader("Personal & Financial Information 🧑‍💼💰")
        age = st.number_input("Age", 18, 70, 30, key=f"age_{st.session_state.reset_counter}")
        gender = st.selectbox("Gender", ["Male", "Female", "Other"], key=f"gender_{st.session_state.reset_counter}")
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"], key=f"marital_{st.session_state.reset_counter}")
        family_size = st.number_input("Family Size", 1, 10, 3, key=f"family_{st.session_state.reset_counter}")
        dependents = st.number_input("Number of Dependents", 0, 10, 0, key=f"dep_{st.session_state.reset_counter}")
        education = st.selectbox("Education", ["High School", "Graduate", "Postgraduate", "Professional"], key=f"edu_{st.session_state.reset_counter}")
        years_of_employment = st.number_input("Years of Employment", 0, 50, 5, key=f"yoe_{st.session_state.reset_counter}")
        employment_type = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Other"], key=f"emp_{st.session_state.reset_counter}")
        monthly_salary = st.number_input("Monthly Salary", 5000, key=f"salary_{st.session_state.reset_counter}")
        bank_balance = st.number_input("Bank Balance", 0, key=f"bank_{st.session_state.reset_counter}")
        emergency_fund = st.number_input("Emergency Fund", 0, key=f"emfund_{st.session_state.reset_counter}")
        credit_score = st.number_input("Credit Score", 300, 850, 600, key=f"cs_{st.session_state.reset_counter}")
        monthly_rent = st.number_input("Monthly Rent", 0, key=f"rent_{st.session_state.reset_counter}")
        school_fees = st.number_input("School Fees", 0, key=f"sfees_{st.session_state.reset_counter}")
        college_fees = st.number_input("College Fees", 0, key=f"cfees_{st.session_state.reset_counter}")
        travel_expenses = st.number_input("Travel Expenses", 0, key=f"travel_{st.session_state.reset_counter}")
        groceries_utilities = st.number_input("Groceries & Utilities", 0, key=f"grocery_{st.session_state.reset_counter}")
        other_monthly_expenses = st.number_input("Other Monthly Expenses", 0, key=f"other_{st.session_state.reset_counter}")
        current_emi_amount = st.number_input("Current EMI Amount", 0, key=f"cur_emi_{st.session_state.reset_counter}")
        requested_amount = st.number_input("Requested Loan Amount", 0, key=f"req_amt_{st.session_state.reset_counter}")
        requested_tenure = st.number_input("Requested Tenure (Months)", 1, 360, 12, key=f"req_ten_{st.session_state.reset_counter}")
        emi_scenario = st.selectbox("EMI Scenario", ["Scenario 1","Scenario 2","Scenario 3","Scenario 4","Scenario 5"], key=f"emi_sce_{st.session_state.reset_counter}")
        house_type = st.selectbox("House Type", ["Owned","Rented","Other"], key=f"house_{st.session_state.reset_counter}")

        submit_btn = st.form_submit_button("Submit")
        reset_btn = st.form_submit_button("Start New Prediction 🔄", on_click=reset_inputs)

        if submit_btn:
            return {
                "age": age, "gender": gender, "marital_status": marital_status,
                "family_size": family_size, "dependents": dependents, "education": education,
                "years_of_employment": years_of_employment, "employment_type": employment_type,
                "monthly_salary": monthly_salary, "bank_balance": bank_balance, "emergency_fund": emergency_fund,
                "credit_score": credit_score, "monthly_rent": monthly_rent, "school_fees": school_fees,
                "college_fees": college_fees, "travel_expenses": travel_expenses,
                "groceries_utilities": groceries_utilities, "other_monthly_expenses": other_monthly_expenses,
                "current_emi_amount": current_emi_amount, "requested_amount": requested_amount,
                "requested_tenure": requested_tenure, "emi_scenario": emi_scenario, "house_type": house_type
            }
    return None

# -----------------------------
# Mapping
# -----------------------------
eligibility_map = {0:"Not Eligible ❌", 1:"Eligible ✅", 2:"High Risk ⚠️"}

# -----------------------------
# Page Logic
# -----------------------------
def run_model_page(classifier, regressor, clf_color, reg_color, clf_name, reg_name):
    st.header(f"{clf_name} Model Predictions")
    user_data = user_input_form()
    if user_data:
        input_df = prepare_input_df(user_data)
        elig_pred = classifier.predict(input_df)[0]
        display_result_card("EMI Eligibility", eligibility_map.get(elig_pred), "💳", clf_color)
        # Only predict EMI if Eligible
        if elig_pred == 1:
            max_emi_pred = regressor.predict(input_df)[0]
            display_result_card("Maximum EMI Amount", f"₹{max_emi_pred:,.2f}", "💰", reg_color)

# -----------------------------
# Routing
# -----------------------------
if page == "XGBoost Models ⚡":
    run_model_page(xgb_clf, xgb_reg, "#1E90FF", "#007ACC", "XGBoost Classifier", "XGBoost Regressor")

elif page == "Random Forest Models 🌳":
    run_model_page(rf_clf, rf_reg, "#28A745", "#218838", "Random Forest Classifier", "Random Forest Regressor")

elif page == "Model Comparison 🔍":
    st.header("🔍 Compare All Models Visually")
    user_data = user_input_form()
    if user_data:
        input_df = prepare_input_df(user_data)
        # Class predictions
        xgb_elig = xgb_clf.predict(input_df)[0]
        rf_elig = rf_clf.predict(input_df)[0]

        # Regression only if eligible
        xgb_emi = xgb_reg.predict(input_df)[0] if xgb_elig == 1 else 0
        rf_emi = rf_reg.predict(input_df)[0] if rf_elig == 1 else 0

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Classification Comparison")
            display_result_card("XGBoost Classifier", eligibility_map.get(xgb_elig), "⚡", "#1E90FF")
            display_result_card("Random Forest Classifier", eligibility_map.get(rf_elig), "🌳", "#28A745")
        with col2:
            st.subheader("Regression Comparison")
            display_result_card("XGBoost Regressor", f"₹{xgb_emi:,.2f}", "⚡", "#1E90FF")
            display_result_card("Random Forest Regressor", f"₹{rf_emi:,.2f}", "🌳", "#28A745")

        # Bar chart
        st.markdown("---")
        st.subheader("📊 EMI Predictions - Bar Chart")
        emi_df = pd.DataFrame({
            "Model":["XGBoost Regressor","Random Forest Regressor"],
            "EMI Amount":[xgb_emi, rf_emi]
        })
        st.bar_chart(emi_df.set_index("Model"))

        st.subheader("⚡ Classification Predictions")
        class_df = pd.DataFrame({
            "Model":["XGBoost Classifier","Random Forest Classifier"],
            "Eligibility":[xgb_elig, rf_elig]
        })
        class_df["Eligibility_Label"] = class_df["Eligibility"].map(eligibility_map)
        st.table(class_df[["Model","Eligibility_Label"]])

