import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ─────────────────────────────────────
# Load model and scaler
# ─────────────────────────────────────
model  = joblib.load('dropout_final_model.pkl')
scaler = joblib.load('scaler.pkl')

# ─────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────
st.set_page_config(
    page_title = "Student Dropout Predictor",
    page_icon  = "🎓",
    layout     = "wide"
)

st.title("🎓 Student Dropout Risk Predictor")
st.markdown("Fill in the student details below to predict dropout risk.")
st.divider()

# ─────────────────────────────────────
# Section 1 — Academic Information
# ─────────────────────────────────────
st.subheader("📚 Academic Information")
col1, col2, col3 = st.columns(3)

with col1:
    admission_grade = st.number_input(
                        "Admission Grade",
                        min_value = 0.0,
                        max_value = 200.0,
                        value     = 126.1)

    prev_qualification_grade = st.number_input(
                        "Previous Qualification Grade",
                        min_value = 0.0,
                        max_value = 200.0,
                        value     = 133.1)

with col2:
    units_1st_enrolled = st.number_input(
                        "1st Sem Units Enrolled",
                        min_value = 0,
                        max_value = 30,
                        value     = 6)
    units_1st_approved = st.number_input(
                        "1st Sem Units Approved",
                        min_value = 0,
                        max_value = 30,
                        value     = 5)
    units_1st_grade = st.number_input(
                        "1st Sem Grade",
                        min_value = 0.0,
                        max_value = 20.0,
                        value     = 12.3)

with col3:
    units_2nd_enrolled = st.number_input(
                        "2nd Sem Units Enrolled",
                        min_value = 0,
                        max_value = 30,
                        value     = 6)
    units_2nd_approved = st.number_input(
                        "2nd Sem Units Approved",
                        min_value = 0,
                        max_value = 30,
                        value     = 5)
    units_2nd_grade = st.number_input(
                        "2nd Sem Grade",
                        min_value = 0.0,
                        max_value = 20.0,
                        value     = 12.2)

st.divider()

# ─────────────────────────────────────
# Section 2 — Personal Information
# ─────────────────────────────────────
st.subheader("👤 Personal Information")
col4, col5, col6 = st.columns(3)

with col4:
    age = st.number_input(
            "Age at Enrollment",
            min_value = 15,
            max_value = 70,
            value     = 20)
    gender = st.selectbox(
            "Gender",
            options     = [0, 1],
            format_func = lambda x: "Female" if x == 0 else "Male")

with col5:
    scholarship = st.selectbox(
            "Scholarship Holder",
            options     = [0, 1],
            format_func = lambda x: "No" if x == 0 else "Yes")
    debtor = st.selectbox(
            "Debtor",
            options     = [0, 1],
            format_func = lambda x: "No" if x == 0 else "Yes")

with col6:
    tuition_paid = st.selectbox(
            "Tuition Fees Up to Date",
            options     = [0, 1],
            format_func = lambda x: "Not Paid" if x == 0 else "Paid")
    displaced = st.selectbox(
            "Displaced Student",
            options     = [0, 1],
            format_func = lambda x: "No" if x == 0 else "Yes")

st.divider()

# ─────────────────────────────────────
# Section 3 — Economic Information
# ─────────────────────────────────────
st.subheader("💰 Economic Information")
col7, col8, col9 = st.columns(3)

with col7:
    unemployment_rate = st.number_input(
                        "Unemployment Rate (%)",
                        min_value = 0.0,
                        max_value = 25.0,
                        value     = 11.1)
with col8:
    inflation_rate = st.number_input(
                        "Inflation Rate (%)",
                        min_value = -5.0,
                        max_value = 15.0,
                        value     = 1.4)
with col9:
    gdp = st.number_input(
            "GDP Growth Rate (%)",
            min_value = -10.0,
            max_value = 10.0,
            value     = 0.32)

st.divider()

# ─────────────────────────────────────
# Predict Button
# ─────────────────────────────────────
if st.button("🔍 Predict Dropout Risk", use_container_width=True):

    # ── Engineered features ──
    score_trend        = float(units_2nd_grade - units_1st_grade)
    total_approved     = int(units_1st_approved + units_2nd_approved)
    total_enrolled     = int(units_1st_enrolled + units_2nd_enrolled)
    approval_rate      = total_approved / (total_enrolled + 1)
    financial_risk     = int(debtor + (1 - tuition_paid))
    is_mature_student  = int(age >= 25)
    avg_grade          = float((units_1st_grade + units_2nd_grade) / 2)
    is_supported       = int(scholarship == 1 and tuition_paid == 1)

    # ── Build input DataFrame with ALL exact column names ──
    # Less important features use median/default values
    input_data = pd.DataFrame([{
        'Marital status'                                : 1,
        'Application mode'                              : 17,
        'Application order'                             : 1,
        'Course'                                        : 9238,
        'Daytime/evening attendance\t'                  : 1,
        'Previous qualification'                        : 1,
        'Previous qualification (grade)'                : prev_qualification_grade,
        'Nacionality'                                   : 1,
        "Mother's qualification"                        : 19,
        "Father's qualification"                        : 19,
        "Mother's occupation"                           : 5,
        "Father's occupation"                           : 7,
        'Admission grade'                               : admission_grade,
        'Displaced'                                     : displaced,
        'Educational special needs'                     : 0,
        'Debtor'                                        : debtor,
        'Tuition fees up to date'                       : tuition_paid,
        'Gender'                                        : gender,
        'Scholarship holder'                            : scholarship,
        'Age at enrollment'                             : age,
        'International'                                 : 0,
        'Curricular units 1st sem (credited)'           : 0,
        'Curricular units 1st sem (enrolled)'           : units_1st_enrolled,
        'Curricular units 1st sem (evaluations)'        : 8,
        'Curricular units 1st sem (approved)'           : units_1st_approved,
        'Curricular units 1st sem (grade)'              : units_1st_grade,
        'Curricular units 1st sem (without evaluations)': 0,
        'Curricular units 2nd sem (credited)'           : 0,
        'Curricular units 2nd sem (enrolled)'           : units_2nd_enrolled,
        'Curricular units 2nd sem (evaluations)'        : 8,
        'Curricular units 2nd sem (approved)'           : units_2nd_approved,
        'Curricular units 2nd sem (grade)'              : units_2nd_grade,
        'Curricular units 2nd sem (without evaluations)': 0,
        'Unemployment rate'                             : unemployment_rate,
        'Inflation rate'                                : inflation_rate,
        'GDP'                                           : gdp,
        'score_trend'                                   : score_trend,
        'total_approved'                                : total_approved,
        'total_enrolled'                                : total_enrolled,
        'approval_rate'                                 : approval_rate,
        'financial_risk'                                : financial_risk,
        'is_mature_student'                             : is_mature_student,
        'avg_grade'                                     : avg_grade,
        'is_supported'                                  : is_supported
    }])

    # ── Scale using saved scaler ──
    input_scaled = scaler.transform(input_data)

    # ── Predict ──
    prediction  = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1] * 100

    st.divider()

    # ── Show Result ──
    col_result1, col_result2 = st.columns(2)

    with col_result1:
        if prediction == 1:
            st.error("### ⚠️ HIGH DROPOUT RISK")
            st.error(f"This student has **{probability:.1f}%** probability of dropping out.")
        else:
            st.success("### ✅ LOW DROPOUT RISK")
            st.success(f"This student has only **{probability:.1f}%** probability of dropping out.")

    with col_result2:
        st.markdown("### 📊 Risk Level")
        if probability >= 70:
            st.error(f"🔴 CRITICAL RISK — {probability:.1f}%")
        elif probability >= 50:
            st.warning(f"🟡 MODERATE RISK — {probability:.1f}%")
        else:
            st.success(f"🟢 LOW RISK — {probability:.1f}%")

    # ── Recommendations ──
    st.divider()
    st.subheader("💡 Recommended Actions")

    if prediction == 1:
        if tuition_paid == 0:
            st.warning("💰 Tuition unpaid — Offer EMI or financial aid immediately")
        if debtor == 1:
            st.warning("💳 Student is debtor — Connect with financial counsellor")
        if units_2nd_approved < 3:
            st.warning("📉 Very few units approved — Assign academic mentor")
        if units_2nd_grade < units_1st_grade:
            st.warning("📉 Grades declining — Schedule counselling session")
        if age >= 25:
            st.warning("👤 Mature student — Consider flexible scheduling")
    else:
        st.info("✅ Student appears stable — Continue regular monitoring")
