import streamlit as st
import pandas as pd
import joblib, json, os
import numpy as np

st.set_page_config(page_title='🩺 Thyroid Prediction App', layout='centered')

# Simple custom styling
st.markdown(
    """
    <style>
    .main {
        background-color: #f5f7fb;
    }
    .stButton>button {
        background-color: #4c6fff;
        color: white;
        border-radius: 10px;
        padding: 0.5rem 1.2rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #3949ab;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: white;
        border-radius: 8px;
        padding: 8px 16px;
        border: 1px solid #ddd;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown("<h1 style='text-align:center; color:#283593;'>🩺 Thyroid Condition Prediction</h1>", unsafe_allow_html=True)
st.write("Fill in the patient details below to predict thyroid condition.")

MODEL_FILE = 'thyroid_model.pkl'
FEATURE_FILE = 'feature_columns.json'

# Load model
model, feature_cols = None, None
if os.path.exists(MODEL_FILE):
    model = joblib.load(MODEL_FILE)
    st.success('✅ Model loaded successfully')
else:
    st.error('❌ Model file not found')

# Load feature list
if os.path.exists(FEATURE_FILE):
    with open(FEATURE_FILE, 'r') as f:
        feature_cols = json.load(f)
else:
    st.error('❌ Feature list not found')

if feature_cols is not None and model is not None:

    # Identify dummy groups from feature names
    def get_dummy_categories(prefix):
        cols = [c for c in feature_cols if c.startswith(prefix)]
        cats = [c.replace(prefix, "") for c in cols]
        return cols, cats

    # Gender dummies (e.g., Gender_Male, Gender_Female)
    gender_cols, gender_cats = get_dummy_categories("Gender_")

    # Country dummies (e.g., Country_USA, Country_India, etc.)
    country_cols, country_cats = get_dummy_categories("Country_")

    # Ethnicity dummies
    eth_cols, eth_cats = get_dummy_categories("Ethnicity_")

    # Yes/No groups using get_dummies (Family_History_Yes/No etc.)
    yesno_vars = [
        "Family_History",
        "Radiation_Exposure",
        "Iodine_Deficiency",
        "Smoking",
        "Obesity",
        "Diabetes"
    ]
    yesno_info = {}
    for base in yesno_vars:
        cols, cats = get_dummy_categories(base + "_")
        if cols:
            yesno_info[base] = {
                "cols": cols,
                "cats": cats
            }

    # Tabs: Demographics, History, Lab
    tab1, tab2, tab3 = st.tabs(['👤 Demographics', '🩺 History & Lifestyle', '🧪 Lab & Clinical Details'])

    raw_inputs = {}

    # ---------- TAB 1: Demographics ----------
    with tab1:
        st.subheader('Demographic Details')
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input('Age', min_value=0, max_value=120, value=35, step=1, format="%d")
            raw_inputs['Age'] = age

            if gender_cats:
                default_gender = gender_cats[0]
                gender = st.radio('Gender', gender_cats, horizontal=True, index=gender_cats.index(default_gender))
            else:
                gender = st.radio('Gender', ['Male', 'Female'], horizontal=True)
            raw_inputs['Gender'] = gender

        with col2:
            if country_cats:
                country = st.radio('Country', country_cats, horizontal=True, index=0)
            else:
                country = st.text_input('Country (free text)', value="Country_1")
            raw_inputs['Country'] = country

            if eth_cats:
                ethnicity = st.radio('Ethnicity', eth_cats, horizontal=True, index=0)
            else:
                ethnicity = st.text_input('Ethnicity (free text)', value="Ethnicity_1")
            raw_inputs['Ethnicity'] = ethnicity

    # ---------- TAB 2: History & Lifestyle ----------
    with tab2:
        st.subheader('Family History & Lifestyle Factors')
        col3, col4 = st.columns(2)

        yn_options = ['No', 'Yes']

        with col3:
            fam_hist = st.radio('Family History of Thyroid Disease', yn_options, horizontal=True)
            raw_inputs['Family_History'] = fam_hist

            radiation = st.radio('Radiation Exposure', yn_options, horizontal=True)
            raw_inputs['Radiation_Exposure'] = radiation

            iodine_def = st.radio('Iodine Deficiency', yn_options, horizontal=True)
            raw_inputs['Iodine_Deficiency'] = iodine_def

        with col4:
            smoking = st.radio('Smoking', yn_options, horizontal=True)
            raw_inputs['Smoking'] = smoking

            obesity = st.radio('Obesity', yn_options, horizontal=True)
            raw_inputs['Obesity'] = obesity

            diabetes = st.radio('Diabetes', yn_options, horizontal=True)
            raw_inputs['Diabetes'] = diabetes

    # ---------- TAB 3: Lab & Clinical ----------
    with tab3:
        st.subheader('Thyroid Function Tests & Nodule')

        col5, col6 = st.columns(2)

        with col5:
            tsh = st.number_input('TSH_Level', value=2.50, step=0.10, format="%.2f")
            t3 = st.number_input('T3_Level', value=1.20, step=0.10, format="%.2f")

        with col6:
            t4 = st.number_input('T4_Level', value=7.50, step=0.10, format="%.2f")
            nodule = st.number_input('Nodule_Size (cm)', value=0.50, step=0.10, format="%.2f")

        raw_inputs['TSH_Level'] = tsh
        raw_inputs['T3_Level'] = t3
        raw_inputs['T4_Level'] = t4
        raw_inputs['Nodule_Size'] = nodule

    st.markdown('---')
    st.subheader('Review Encoded Inputs')

    # ---- map raw inputs -> encoded feature row ----
    row = {col: 0.0 for col in feature_cols}  # default 0 for all features

    # Age (numeric)
    if 'Age' in feature_cols:
        row['Age'] = float(raw_inputs['Age'])

    # Gender one-hot
    if gender_cols:
        for c in gender_cols:
            row[c] = 0.0
        chosen = raw_inputs['Gender']
        for c in gender_cols:
            cat = c.replace("Gender_", "")
            if cat == chosen:
                row[c] = 1.0

    # Country one-hot
    if country_cols and raw_inputs['Country'] in country_cats:
        for c in country_cols:
            row[c] = 0.0
        chosen = raw_inputs['Country']
        for c in country_cols:
            cat = c.replace("Country_", "")
            if cat == chosen:
                row[c] = 1.0

    # Ethnicity one-hot
    if eth_cols and raw_inputs['Ethnicity'] in eth_cats:
        for c in eth_cols:
            row[c] = 0.0
        chosen = raw_inputs['Ethnicity']
        for c in eth_cols:
            cat = c.replace("Ethnicity_", "")
            if cat == chosen:
                row[c] = 1.0

    # Yes/No variables (get_dummies)
    for base, info in yesno_info.items():
        cols = info['cols']
        cats = info['cats']
        if not cols:
            continue
        for c in cols:
            row[c] = 0.0
        chosen_yn = raw_inputs.get(base, 'No')
        # we expect categories like 'Yes','No'
        for c in cols:
            cat = c.replace(base + "_", "")
            if cat.lower() == chosen_yn.lower():
                row[c] = 1.0

    # Lab variables (numeric)
    for var in ['TSH_Level', 'T3_Level', 'T4_Level', 'Nodule_Size']:
        if var in feature_cols:
            row[var] = float(raw_inputs[var])

    # NOTE: Thyroid_Cancer_Risk is intentionally ignored as requested.
    # Any encoded columns for that variable will remain 0.0.

    input_df = pd.DataFrame([row], columns=feature_cols)
    st.dataframe(input_df.T.style.format("{:.3f}"))

    if st.button('🔍 Predict Thyroid Class'):
        with st.spinner('Running prediction...'):
            X_pred = input_df.astype(float)
            pred = model.predict(X_pred)[0]
        st.success(f'🧬 Predicted thyroid class: **{pred}**')
        st.caption('Make sure the encoding here matches how the model was trained for best accuracy.')

else:
    st.info('Please ensure thyroid_model.pkl and feature_columns.json are present.')
