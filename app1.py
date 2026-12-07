import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# -------------------- Configuration --------------------
st.set_page_config(
    page_title="AI-Based Ovarian Cancer Risk Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "random_forest (2).pkl"

FEATURE_ORDER = [
    "Age", "Age_At_Menopause", "Oral_Contraceptive_History",
    "Oral_Contraceptive_Duration_Years", "Endometriosis_History",
    "Hormone_Therapy_History", "Tubal_Ligation_History",
    "Abdominal_Bloating", "Pelvic_Pain", "Early_Satiety",
    "Urinary_Urgency", "Unexplained_Weight_Loss", "Hemoglobin",
    "Platelet_Count", "White_Blood_Cell_Count", "Albumin",
    "C_Reactive_Protein", "Menopausal_Status_Premenopausal",
    "Family_History_Yes"
]

# These are application input limits, not clinical reference ranges.
# Check that they match the values and units in your training dataset.
LIMITS = {
    "Age": (1, 100),
    "Age at Menopause": (1, 100),
    "Oral Contraceptive Duration": (0, 50),
    "Hemoglobin": (0, 30),
    "Platelet Count": (0, 1_000_000),
    "White Blood Cell Count": (0, 100_000),
    "Albumin": (0, 20),
    "C-Reactive Protein": (0, 1000),
}


@st.cache_resource
def load_model(path):
    return joblib.load(path)


# If the expected name is absent but the folder holds exactly one .pkl file, use it.
if not MODEL_PATH.exists():
    found = list((BASE_DIR / "model").glob("*.pkl"))
    if len(found) == 1:
        MODEL_PATH = found[0]

model = None
model_error = None
if not MODEL_PATH.exists():
    model_error = (
        f"Model file not found. Expected location: {MODEL_PATH}"
    )
else:
    try:
        model = load_model(str(MODEL_PATH))
    except Exception as exc:
        model_error = f"Could not load the model: {exc}"


# -------------------- Aesthetic styling --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --navy: #35305A;
    --accent: #5F4B8B;
    --accent-dark: #4C3A74;
    --ink: #2F2D41;
    --muted: #55536B;
    --line: #E4DEF0;
    --page: #FBFAFE;
}
.stApp { background: var(--page); color: var(--ink); font-family: 'Inter', sans-serif; }
.block-container { max-width: 1180px; padding-top: 1.75rem; padding-bottom: 3rem; }
h1, h2, h3, h4 {
    font-family: 'Inter', sans-serif !important;
    color: var(--navy) !important;
    font-weight: 700 !important;
    letter-spacing: -.01em;
}
h1 { font-size: 1.85rem !important; }
h2 { font-size: 1.4rem !important; }
h3 { font-size: 1.1rem !important; }
p, li, label, [data-testid="stWidgetLabel"] p { color: var(--ink) !important; }
[data-testid="stWidgetLabel"] p { font-weight: 500 !important; font-size: .9rem; }
[data-testid="stCaptionContainer"] p { color: var(--muted) !important; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #EAE4F6; border-right: 1px solid #D8CFEC; }
section[data-testid="stSidebar"] hr { border-color: #CFC4E6; }
.brand { text-align: center; }
.brand-icon { font-size: 2.8rem; line-height: 1.2; }
.brand-title { color: var(--navy) !important; font-size: 1.12rem; font-weight: 700; line-height: 1.45; margin-top: .4rem; }

/* Inputs and dropdowns */
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div {
    background: #FFFFFF !important; border-radius: 8px !important;
}
div[data-baseweb="input"], div[data-baseweb="select"] > div { border: 1px solid #CFC7E0 !important; }
div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent) !important;
}
div[data-baseweb="input"] input {
    background: #FFFFFF !important; color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important;
}
div[data-baseweb="select"] * { color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important; }
ul[role="listbox"], li[role="option"] { background: #FFFFFF !important; color: var(--ink) !important; }
li[role="option"]:hover { background: #EEE9F8 !important; }
div[data-baseweb="input"] input:disabled {
    background: #F1F5F9 !important; color: #55607A !important; -webkit-text-fill-color: #55607A !important;
}

/* Buttons */
.stButton button[kind="secondary"] { background: #FFFFFF !important; color: var(--navy) !important; border: 1px solid #CFC7E0 !important; }
.stButton button[kind="secondary"] * { color: var(--navy) !important; }
.stButton button { border-radius: 8px !important; min-height: 2.75rem; font-weight: 600 !important; }
.stButton button[kind="primary"] { color: #FFFFFF !important; background: var(--accent) !important; border: 1px solid var(--accent) !important; }
.stButton button[kind="primary"] * { color: #FFFFFF !important; }
.stButton button[kind="primary"]:hover { background: var(--accent-dark) !important; border-color: var(--accent-dark) !important; }

section[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover { background: #F4F1FB !important; border-color: var(--accent) !important; }

/* Page header */
.hero {
    background: #F1EDFA; border: 1px solid var(--line); border-top: 4px solid #9C89C9;
    border-radius: 12px; padding: 2.2rem 2.4rem; margin-bottom: 1.5rem;
}
.hero .eyebrow, .section-kicker {
    display: block; color: var(--accent) !important; font-size: .75rem; font-weight: 700;
    letter-spacing: 1.4px; text-transform: uppercase;
}
.hero h1 { font-size: 2.1rem !important; line-height: 1.25; margin: .4rem 0 .6rem 0; }
.hero p { color: var(--muted) !important; max-width: 780px; line-height: 1.7; margin: 0; }
.section-heading, .explore-section { margin: 1rem 0 .9rem 0; }
.section-heading p, .explore-section p, .section-intro { color: var(--muted) !important; }

/* Cards */
.info-card {
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px;
    padding: 1.25rem 1.35rem; min-height: 175px;
}
.info-card h3 { margin: .5rem 0 .3rem 0; }
.info-card p { color: var(--muted) !important; line-height: 1.65; margin: 0; }
.icon-circle {
    display: inline-flex; width: 36px; height: 36px; align-items: center; justify-content: center;
    border-radius: 8px; background: #EEE9F8; color: var(--accent); font-weight: 700; font-size: .85rem;
}
.result-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; }
.result-item {
    display: flex; gap: 1rem; align-items: center; background: #FFFFFF;
    border: 1px solid var(--line); border-radius: 12px; padding: 1rem 1.25rem;
}
.result-item h3, .result-item p { margin: 0; padding: 0; }
.result-symbol {
    flex: 0 0 40px; height: 40px; border-radius: 50%; display: flex;
    align-items: center; justify-content: center; font-weight: 700;
}
.low-symbol { background: #DDF3E6; color: #166534; }
.high-symbol { background: #FBE3E6; color: #991B1B; }
.soft-note {
    background: #E5F2F4; border: 1px solid #CBE3E8; border-left: 4px solid #4F8A96;
    border-radius: 8px; padding: 1rem 1.25rem; line-height: 1.65; color: var(--ink);
}
.soft-note p { margin: .3rem 0 0 0; }
.note-heading { font-size: .75rem; font-weight: 700; letter-spacing: 1.2px; color: var(--navy); }

/* Prediction result */
.result-card {
    background: #FFFFFF; border: 1px solid var(--line); border-left: 6px solid;
    border-radius: 10px; padding: 1.4rem 1.6rem; margin: .8rem 0;
}
.result-card .result-title { font-size: 1.5rem; font-weight: 700; margin: 0; }
.result-card .result-desc { color: var(--muted) !important; margin: .4rem 0 0 0; }
.low-result { background: #E6F6EC; border-left-color: #15803D; }
.low-result .result-title { color: #166534 !important; }
.high-result { background: #FCE9EB; border-left-color: #B91C1C; }
.high-result .result-title { color: #991B1B !important; }
hr { border-color: var(--line); }

/* Clean up Streamlit chrome (header kept so the sidebar can be reopened) */
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbarActions"] { visibility: hidden; }

/* Keep messages and inputs readable, even if Streamlit is in dark mode */
:root, .stApp { color-scheme: light; }
[data-testid="stAlert"], [data-testid="stNotification"] {
    background: #FFF4D6 !important; border: 1px solid #E3C06A !important; border-radius: 8px !important;
}
[data-testid="stAlert"] div { background: transparent !important; }
[data-testid="stAlert"] *, [data-testid="stNotification"] * {
    color: #4A3500 !important; -webkit-text-fill-color: #4A3500 !important;
}
[data-testid="stTextInputRootElement"], [data-testid="stTextInput"] div[data-baseweb] {
    background: #FFFFFF !important;
}
[data-testid="stTextInput"] input {
    background: #FFFFFF !important; color: #2F2D41 !important; -webkit-text-fill-color: #2F2D41 !important;
}
[data-testid="stTextInput"] input:disabled {
    background: #EEEBF5 !important; color: #4F4D63 !important; -webkit-text-fill-color: #4F4D63 !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div { background: #FFFFFF !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li {
    background: #FFFFFF !important; color: #2F2D41 !important;
}
</style>
""", unsafe_allow_html=True)


# -------------------- Navigation --------------------
if "page" not in st.session_state:
    st.session_state.page = "Home"


def go_to(page):
    st.session_state.page = page


def reset_form():
    # Removing the saved values makes every input return to its default.
    for key in [
        "age_input", "family_history", "oral_history", "oral_duration",
        "endometriosis", "hormone_therapy", "tubal_ligation",
        "menopause_status", "menopause_age_input", "bloating", "pelvic_pain",
        "early_satiety", "urinary_urgency", "weight_loss", "hemoglobin",
        "platelets", "wbc", "albumin", "crp",
    ]:
        st.session_state.pop(key, None)


with st.sidebar:
    st.markdown("""
    <div class="brand">
        <div class="brand-icon"><img alt="Teal awareness ribbon" width="48" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA0OCA2NCI+PHBhdGggZD0iTTEzIDU5IEMyNCA0MyAzNyAyNyAzNyAxNiBDMzcgOCAzMSA0IDI0IDQgQzE3IDQgMTEgOCAxMSAxNiBDMTEgMjcgMjQgNDMgMzUgNTkiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzFGOEE4QSIgc3Ryb2tlLXdpZHRoPSI5Ii8+PC9zdmc+"></div>
        <div class="brand-title">AI-Based Ovarian Cancer<br>Risk Prediction System</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    for page in ["Home", "Awareness", "Prediction"]:
        st.button(
            page,
            key=f"nav_{page}",
            use_container_width=True,
            type="primary" if st.session_state.page == page else "secondary",
            on_click=go_to,
            args=(page,),
        )


# ============================================================
# HOME
# ============================================================
if st.session_state.page == "Home":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">ACADEMIC MACHINE LEARNING PROJECT</div>
        <h1>Ovarian Cancer<br>Risk Prediction</h1>
        <p>
            This application uses a saved Random Forest model to predict a Low or High
            ovarian cancer risk category from the information entered.
            It is for educational use and does not diagnose cancer.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.button("Start Prediction", type="primary", on_click=go_to, args=("Prediction",))

    st.subheader("How it works")
    steps = [
        ("01", "Enter information", "Complete the four sections on the Prediction page."),
        ("02", "Model analysis", "The application converts the entries into model features and passes them to the saved model."),
        ("03", "View result", "The application displays Low Cancer Risk or High Cancer Risk."),
    ]
    for column, (number, heading, detail) in zip(st.columns(3), steps):
        with column:
            st.markdown(f"""
            <div class="info-card">
                <div class="icon-circle">{number}</div>
                <h3>{heading}</h3>
                <p>{detail}</p>
            </div>
            """, unsafe_allow_html=True)

    st.subheader("Information entered")
    left, right = st.columns(2)
    with left:
        st.markdown("""
        **1. Demographic details**
        - Age

        **2. Medical history**
        - Family history of ovarian cancer
        - Oral contraceptive history and duration
        - Endometriosis, hormone therapy and tubal ligation history
        - Menopausal status and age at menopause (if postmenopausal)
        """)
    with right:
        st.markdown("""
        **3. Symptoms**
        - Abdominal bloating, pelvic pain and early satiety
        - Urinary urgency and unexplained weight loss

        **4. Blood-test parameters**
        - Hemoglobin, platelet count and white blood cell count
        - Albumin and C-reactive protein
        """)

    st.markdown("""
    <div class="soft-note">
        <div class="note-heading">IMPORTANT INFORMATION</div>
        <p>
            A result from this application is not a medical diagnosis, and a Low
            result does not rule out cancer. If you have health concerns, consult
            a qualified healthcare professional.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# AWARENESS
# ============================================================
elif st.session_state.page == "Awareness":
    st.title("Ovarian Cancer Awareness")
    st.write(
        "General information about the factors entered in this application. "
        "It does not explain how the model weighs them."
    )

    with st.container(border=True):
        st.subheader("1. Demographic Details")
        st.markdown("""
        - **Age:** Risk rises with age. Ovarian cancer is rare in women younger than 40.
        """)

    with st.container(border=True):
        st.subheader("2. Medical History")
        st.markdown("""
        - **Family history:** Risk is higher if your mother or sister has had ovarian cancer.
        - **Oral contraceptives:** Use is linked to lower risk, with longer use linked to a greater reduction. They also raise the risk of blood clots.
        - **Endometriosis:** Linked to higher risk.
        - **Hormone therapy:** Use after menopause is linked to a slightly higher risk.
        - **Tubal ligation:** Linked to lower risk.
        - **Menopause:** Ovarian cancer is most common after menopause. Menopause after age 52 is linked to higher risk.
        """)

    with st.container(border=True):
        st.subheader("3. Symptoms")
        st.markdown("""
        - Abdominal bloating
        - Pelvic pain
        - Early satiety (feeling full quickly)
        - Urinary urgency
        - Unexplained weight loss

        These symptoms can have other causes. See a doctor if you are concerned,
        especially if a symptom is not normal for you, persists, worsens or happens often.
        Do not wait for the application to give a result.
        """)

    with st.container(border=True):
        st.subheader("4. Blood-Test Parameters")
        st.markdown("""
        - **Hemoglobin, platelet count, white blood cell count and C-reactive protein:** In one small study of 98 women, average hemoglobin was lower, while platelet and white blood cell counts and typical C-reactive protein levels were higher, with malignant ovarian tumors than with benign ones.
        - **Albumin:** In a study of people with ovarian cancer, lower albumin before surgery was linked to shorter survival. It was not an independent predictor after other factors were considered.

        These findings do not show that these blood tests can diagnose ovarian cancer.
        """)

    st.caption(
        "Sources: [American Cancer Society: Risk factors]"
        "(https://www.cancer.org/cancer/types/ovarian-cancer/causes-risks-prevention/risk-factors.html) | "
        "[National Cancer Institute: Prevention](https://www.cancer.gov/node/2164/syndication) | "
        "[CDC: Symptoms](https://www.cdc.gov/ovarian-cancer/symptoms/) | "
        "[NHS: Symptoms](https://www.nhs.uk/conditions/ovarian-cancer/symptoms/) | "
        "[Study: Routine blood tests](https://pmc.ncbi.nlm.nih.gov/articles/PMC8305365) | "
        "[Study: Albumin](https://pmc.ncbi.nlm.nih.gov/articles/PMC5399817)"
    )


# ============================================================
# PREDICTION
# ============================================================
elif st.session_state.page == "Prediction":
    st.title("Ovarian Cancer Risk Prediction")
    st.markdown(
        '<p class="section-intro">Complete all four sections, then select Predict Risk. '
        'The fields start with default sample values; replace them before predicting.</p>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("1. Demographic Details")
        age_text = st.text_input("Age (years)", value="45", key="age_input")

    with st.container(border=True):
        st.subheader("2. Medical History")
        col1, col2 = st.columns(2)
        with col1:
            family_history = st.selectbox(
                "Family History of Ovarian Cancer", ["No", "Yes"], key="family_history"
            )
            oral_history = st.selectbox(
                "Oral Contraceptive History", ["No", "Yes"], key="oral_history"
            )
            if oral_history == "Yes":
                oral_duration_text = st.text_input(
                    "Oral Contraceptive Duration (years)", value="5", key="oral_duration"
                )
            else:
                oral_duration_text = "0"
                st.text_input(
                    "Oral Contraceptive Duration (years)",
                    value="0",
                    disabled=True,
                    key="oral_duration_disabled",
                )
        with col2:
            endometriosis = st.selectbox(
                "Endometriosis History", ["No", "Yes"], key="endometriosis"
            )
            hormone_therapy = st.selectbox(
                "Hormone Therapy History", ["No", "Yes"], key="hormone_therapy"
            )
            tubal_ligation = st.selectbox(
                "Tubal Ligation History", ["No", "Yes"], key="tubal_ligation"
            )
            menopausal_status = st.selectbox(
                "Menopausal Status",
                ["Premenopausal", "Postmenopausal"],
                key="menopause_status",
            )
            if menopausal_status == "Postmenopausal":
                menopause_age_text = st.text_input(
                    "Age at Menopause (years)", value="45", key="menopause_age_input"
                )
            else:
                menopause_age_text = ""
                st.text_input(
                    "Age at Menopause (years)",
                    value="Not applicable",
                    disabled=True,
                    key="menopause_age_disabled",
                )

    with st.container(border=True):
        st.subheader("3. Symptoms")
        st.caption("Select Yes if the symptom is present; otherwise select No.")
        col1, col2 = st.columns(2)
        with col1:
            bloating = st.selectbox("Abdominal Bloating", ["No", "Yes"], key="bloating")
            pelvic_pain = st.selectbox("Pelvic Pain", ["No", "Yes"], key="pelvic_pain")
            early_satiety = st.selectbox("Early Satiety", ["No", "Yes"], key="early_satiety")
        with col2:
            urinary_urgency = st.selectbox(
                "Urinary Urgency", ["No", "Yes"], key="urinary_urgency"
            )
            weight_loss = st.selectbox(
                "Unexplained Weight Loss", ["No", "Yes"], key="weight_loss"
            )

    with st.container(border=True):
        st.subheader("4. Blood-Test Parameters")
        st.caption(
            "Enter each value in the unit shown beside the field name."
        )
        col1, col2 = st.columns(2)
        with col1:
            hemoglobin_text = st.text_input(
                "Hemoglobin (g/dL)", value="13", key="hemoglobin"
            )
            platelet_text = st.text_input(
                "Platelet Count (10³/µL)", value="250", key="platelets"
            )
            wbc_text = st.text_input(
                "White Blood Cell Count (10³/µL)", value="7", key="wbc"
            )
        with col2:
            albumin_text = st.text_input(
                "Albumin (g/dL)", value="4", key="albumin"
            )
            crp_text = st.text_input(
                "C-Reactive Protein (mg/L)", value="3", key="crp"
            )

    predict_column, reset_column = st.columns([3, 1])
    with predict_column:
        predict_clicked = st.button("Predict Risk", type="primary", use_container_width=True)
    with reset_column:
        st.button("Reset Form", on_click=reset_form, use_container_width=True)

    if predict_clicked:
        errors = []
        values = {}

        raw_fields = {
            "Age": age_text,
            "Hemoglobin": hemoglobin_text,
            "Platelet Count": platelet_text,
            "White Blood Cell Count": wbc_text,
            "Albumin": albumin_text,
            "C-Reactive Protein": crp_text,
        }
        if menopausal_status == "Postmenopausal":
            raw_fields["Age at Menopause"] = menopause_age_text
        if oral_history == "Yes":
            raw_fields["Oral Contraceptive Duration"] = oral_duration_text

        for field, raw_value in raw_fields.items():
            try:
                number = float(raw_value.strip())
                if not math.isfinite(number):
                    raise ValueError
                values[field] = number
            except (ValueError, AttributeError):
                errors.append(
                    f"{field}: enter a valid numeric value. Letters and special characters are not accepted."
                )

        for field, (minimum, maximum) in LIMITS.items():
            if field in values and not minimum <= values[field] <= maximum:
                errors.append(
                    f"{field}: enter a value between {minimum:g} and {maximum:g}."
                )

        if "Age at Menopause" in values and "Age" in values:
            if values["Age at Menopause"] > values["Age"]:
                errors.append("Age at Menopause cannot be greater than current Age.")

        if errors:
            st.error("Please correct the following input values:")
            for error in errors:
                st.write(f"- {error}")
        elif model is None:
            st.error(model_error)
        else:
            input_data = {
                "Age": values["Age"],
                # Confirm -1 is the premenopausal value in the training dataset.
                "Age_At_Menopause": (
                    values["Age at Menopause"]
                    if menopausal_status == "Postmenopausal" else -1
                ),
                "Oral_Contraceptive_History": int(oral_history == "Yes"),
                "Oral_Contraceptive_Duration_Years": values.get("Oral Contraceptive Duration", 0),
                "Endometriosis_History": int(endometriosis == "Yes"),
                "Hormone_Therapy_History": int(hormone_therapy == "Yes"),
                "Tubal_Ligation_History": int(tubal_ligation == "Yes"),
                "Abdominal_Bloating": int(bloating == "Yes"),
                "Pelvic_Pain": int(pelvic_pain == "Yes"),
                "Early_Satiety": int(early_satiety == "Yes"),
                "Urinary_Urgency": int(urinary_urgency == "Yes"),
                "Unexplained_Weight_Loss": int(weight_loss == "Yes"),
                "Hemoglobin": values["Hemoglobin"],
                "Platelet_Count": values["Platelet Count"],
                "White_Blood_Cell_Count": values["White Blood Cell Count"],
                "Albumin": values["Albumin"],
                "C_Reactive_Protein": values["C-Reactive Protein"],
                "Menopausal_Status_Premenopausal": int(menopausal_status == "Premenopausal"),
                "Family_History_Yes": int(family_history == "Yes"),
            }
            input_df = pd.DataFrame([input_data])

            if hasattr(model, "feature_names_in_"):
                expected_features = list(model.feature_names_in_)
                missing = [feature for feature in expected_features if feature not in input_df.columns]
                if missing:
                    st.error("Features required by the model are missing: " + ", ".join(missing))
                    st.stop()
                input_df = input_df[expected_features]
            else:
                if hasattr(model, "n_features_in_") and model.n_features_in_ != len(FEATURE_ORDER):
                    st.error("The number of input fields does not match the features expected by the model.")
                    st.stop()
                input_df = input_df[FEATURE_ORDER]

            try:
                # IMPORTANT:
                # This mapping must match the target encoding used while training.
                # Verify it from your training code / target column before relying on labels.
                CLASS_LABELS = {
                    0: "Low Cancer Risk",
                    1: "High Cancer Risk",
                }

                prediction = model.predict(input_df)[0]
                st.subheader("Prediction Result")

                predicted_label = CLASS_LABELS.get(prediction, f"Unmapped model class: {prediction}")

                if prediction not in CLASS_LABELS:
                    st.warning(
                        f"The model returned class {prediction}, which is not defined in CLASS_LABELS. "
                        "Check the target-label encoding used during model training."
                    )
                elif prediction == 0:
                    st.markdown("""
                    <div class="result-card low-result">
                        <p class="result-title">Low Cancer Risk</p>
                        <p class="result-desc">The model classified the submitted information in the low-risk category.</p>
                    </div>
                    """, unsafe_allow_html=True)
                elif prediction == 1:
                    st.markdown("""
                    <div class="result-card high-result">
                        <p class="result-title">High Cancer Risk</p>
                        <p class="result-desc">The model classified the submitted information in the high-risk category. This is not a diagnosis; discuss health concerns with a qualified healthcare professional.</p>
                    </div>
                    """, unsafe_allow_html=True)

                st.caption(
                    "This result is an estimate from a machine-learning model, "
                    "not a medical diagnosis."
                )
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")
