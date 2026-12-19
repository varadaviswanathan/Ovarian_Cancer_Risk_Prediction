import re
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

# RESTRICTION 1: ALLOWED LIMITS (values outside these are BLOCKED).
# These are application input limits chosen to catch entry errors, not clinical cut-offs.
# The minimum and maximum values themselves are accepted.
LIMITS = {
    "Age": (1, 100),
    "Age at Menopause": (1, 100),
    "Oral Contraceptive Duration": (0, 50),
    "Hemoglobin": (2, 25),                # g/dL
    "Platelet Count": (1, 3000),          # 10^3/uL
    "White Blood Cell Count": (0.1, 500), # 10^3/uL
    "Albumin": (0.5, 7),                  # g/dL
    "C-Reactive Protein": (0, 1000),      # mg/L
}

# RESTRICTION 2: TYPICAL ADULT FEMALE / GENERAL ADULT RANGES (WARNING only).
# A value outside these but inside LIMITS is accepted. Ranges differ between labs.
TYPICAL_RANGES = {
    "Hemoglobin": (12, 16),
    "Platelet Count": (150, 400),
    "White Blood Cell Count": (4.5, 11),
    "Albumin": (3.4, 5.4),
    "C-Reactive Protein": (0, 9),         # normal is below 9 mg/L
}

# These fields accept whole numbers only.
WHOLE_NUMBER_FIELDS = {"Age", "Age at Menopause"}


# UNIT OPTIONS: entered value x factor = value in the unit sent to the model.
# The FIRST unit of each test is the model unit (confirm it matches the training data).
UNITS = {
    "Hemoglobin": {"g/dL": 1, "g/L": 0.1},
    "Platelet Count": {
        "×10³/µL": 1, "×10⁹/L": 1, "lakhs/cumm": 100, "cells/cumm (/µL)": 0.001,
    },
    "White Blood Cell Count": {"×10³/µL": 1, "×10⁹/L": 1, "cells/cumm (/µL)": 0.001},
    "Albumin": {"g/dL": 1, "g/L": 0.1},
    "C-Reactive Protein": {"mg/L": 1, "mg/dL": 10},
}

# Default sample values, written in the model unit.
SAMPLE_VALUES = {
    "Hemoglobin": 13, "Platelet Count": 250, "White Blood Cell Count": 7,
    "Albumin": 4, "C-Reactive Protein": 3,
}


def wk(name):
    """Widget key that changes when the form is reset, so every input returns to its default."""
    return f"{name}_v{st.session_state.get('form_version', 0)}"


def lab_input(label, field, key):
    """Value box and unit selector for one blood test."""
    value_column, unit_column = st.columns([3, 2])
    with unit_column:
        unit = st.selectbox(f"{label} unit", list(UNITS[field]), key=wk(f"{key}_unit"))
    factor = UNITS[field][unit]
    minimum, maximum = (limit / factor for limit in LIMITS[field])
    with value_column:
        # A separate key per unit keeps a number from being reused under another unit.
        text = st.text_input(
            label,
            value=f"{round(SAMPLE_VALUES[field] / factor, 6):g}",
            key=wk(f"{key}_{list(UNITS[field]).index(unit)}"),
            max_chars=8,
            help=f"Allowed: {minimum:g} to {maximum:g} {unit}. Numbers only.",
        )
    return text, unit


def range_help(field):
    minimum, maximum = LIMITS[field]
    return f"Allowed: {minimum:g} to {maximum:g}. Numbers only."


def show_table(df, **kwargs):
    """Render a DataFrame as a light HTML table (st.dataframe follows the dark theme)."""
    import html
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    maximum = float(df["Importance"].max()) if "Importance" in df.columns else 0
    rows = ""
    for _, row in df.iterrows():
        cells = ""
        for column in df.columns:
            value = row[column]
            if column == "Importance":
                width = 100 * float(value) / maximum if maximum else 0
                cells += (
                    '<td><div style="display:flex;align-items:center;gap:.6rem">'
                    '<div style="flex:1;background:#EEE9F8;border-radius:4px;height:10px">'
                    f'<div style="width:{width:.1f}%;background:#5F4B8B;height:10px;border-radius:4px"></div></div>'
                    f'<span style="min-width:3rem;text-align:right">{float(value):.3f}</span></div></td>'
                )
            else:
                cells += f"<td>{html.escape(str(value))}</td>"
        rows += f"<tr>{cells}</tr>"
    st.markdown(
        f'<table class="mini-table"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>',
        unsafe_allow_html=True,
    )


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

/* Awareness page helpers */
.alert-note {
    background: #FDEDEE; border: 1px solid #F3C4C8; border-left: 4px solid #B91C1C;
    border-radius: 8px; padding: 1rem 1.25rem; line-height: 1.65; color: var(--ink);
}
.alert-note p { margin: .3rem 0 0 0; }
.alert-note .note-heading { color: #991B1B; }
.symptom-card {
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px;
    padding: 1rem 1.2rem; height: 100%;
}
.symptom-card h4 { margin: 0 0 .25rem 0; font-size: 1rem !important; }
.symptom-card p { margin: 0; color: var(--muted) !important; line-height: 1.6; font-size: .92rem; }
.mini-table { width: 100%; border-collapse: collapse; background: #FFFFFF; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.mini-table th { background: #F1EDFA; color: var(--navy); text-align: left; padding: .6rem .8rem; font-size: .85rem; }
.mini-table td { padding: .55rem .8rem; border-top: 1px solid var(--line); color: var(--ink); font-size: .9rem; }

/* Tabs */
button[data-baseweb="tab"] { color: var(--muted) !important; font-weight: 600 !important; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--accent) !important; }
div[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; }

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

/* Light dropdowns, even in dark mode.
   NOTE: "fill" is NOT set on the wildcard (*) rule. Doing so painted the invisible
   bounding box inside the dropdown arrow icon, which showed up as a black square. */
[data-testid="stSelectbox"] > div, [data-testid="stSelectbox"] > div * {
    background-color: #FFFFFF !important; color: #2F2D41 !important;
    -webkit-text-fill-color: #2F2D41 !important;
}
[data-testid="stSelectbox"] > div > div { border: 1px solid #CFC7E0; border-radius: 8px; }
/* Dropdown arrow: colour only the arrow shape, keep any "fill: none" helper path empty. */
[data-testid="stSelectbox"] svg { fill: #5F4B8B !important; background-color: transparent !important; }
[data-testid="stSelectbox"] svg path[fill="none"] { fill: none !important; }
[role="listbox"], [role="listbox"] *, [data-testid="stSelectboxVirtualDropdown"] * {
    background-color: #FFFFFF !important; color: #2F2D41 !important;
}
[role="option"]:hover, [role="option"]:hover * { background-color: #EEE9F8 !important; }
</style>
""", unsafe_allow_html=True)


# -------------------- Navigation --------------------
if "page" not in st.session_state:
    st.session_state.page = "Home"


def go_to(page):
    st.session_state.page = page


def reset_form():
    # A new form version gives every input a new key, so all inputs return to their defaults.
    st.session_state.form_version = st.session_state.get("form_version", 0) + 1


with st.sidebar:
    st.markdown("""
    <div class="brand">
        <div class="brand-icon"><img alt="Teal awareness ribbon" width="48" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA0OCA2NCI+PHBhdGggZD0iTTEzIDU5IEMyNCA0MyAzNyAyNyAzNyAxNiBDMzcgOCAzMSA0IDI0IDQgQzE3IDQgMTEgOCAxMSAxNiBDMTEgMjcgMjQgNDMgMzUgNTkiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzFGOEE4QSIgc3Ryb2tlLXdpZHRoPSI5Ii8+PC9zdmc+"></div>
        <div class="brand-title">AI-Based Ovarian Cancer<br>Risk Prediction System</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    for page in ["Home", "Clinical Reference", "Model Information", "Prediction"]:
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
        <h1>Ovarian Cancer Risk Prediction</h1>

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
# CLINICAL REFERENCE (only the factors entered on the Prediction page)
# ============================================================
elif st.session_state.page == "Clinical Reference":
    st.title("Clinical Reference")
    st.markdown(
        '<p class="section-intro">How each input on the Prediction page relates to ovarian cancer, '
        'and how the inputs relate to one another. Only the factors the model uses are covered.</p>',
        unsafe_allow_html=True,
    )

    tab_map, tab_history, tab_symptoms, tab_blood, tab_links = st.tabs([
        "Inputs at a glance", "Demographic and history", "Symptoms",
        "Blood tests", "How the inputs relate",
    ])

    # ---------- Inputs at a glance ----------
    with tab_map:
        st.subheader("The four input sections")
        overview = pd.DataFrame(
            [
                ("1. Demographic", "Age", "Age"),
                ("2. Medical history", "Family history of ovarian cancer", "Family_History_Yes"),
                ("2. Medical history", "Oral contraceptive history and duration", "Oral_Contraceptive_History, Oral_Contraceptive_Duration_Years"),
                ("2. Medical history", "Endometriosis history", "Endometriosis_History"),
                ("2. Medical history", "Hormone therapy history", "Hormone_Therapy_History"),
                ("2. Medical history", "Tubal ligation history", "Tubal_Ligation_History"),
                ("2. Medical history", "Menopausal status and age at menopause", "Menopausal_Status_Premenopausal, Age_At_Menopause"),
                ("3. Symptoms", "Abdominal bloating", "Abdominal_Bloating"),
                ("3. Symptoms", "Pelvic pain", "Pelvic_Pain"),
                ("3. Symptoms", "Early satiety", "Early_Satiety"),
                ("3. Symptoms", "Urinary urgency", "Urinary_Urgency"),
                ("3. Symptoms", "Unexplained weight loss", "Unexplained_Weight_Loss"),
                ("4. Blood tests", "Hemoglobin", "Hemoglobin"),
                ("4. Blood tests", "Platelet count", "Platelet_Count"),
                ("4. Blood tests", "White blood cell count", "White_Blood_Cell_Count"),
                ("4. Blood tests", "Albumin", "Albumin"),
                ("4. Blood tests", "C-reactive protein", "C_Reactive_Protein"),
            ],
            columns=["Section", "Input on Prediction page", "Model feature"],
        )
        show_table(overview, hide_index=True, use_container_width=True)
        st.caption(
            "19 model features are built from these 17 inputs: oral contraceptive history and "
            "duration, and menopausal status and age at menopause, each produce two features."
        )

    # ---------- Demographic and history ----------
    with tab_history:
        st.subheader("Demographic and medical history")
        history = pd.DataFrame(
            [
                ("Age", "Higher", "Risk rises with age. Most cases occur after menopause; it is uncommon before 40."),
                ("Family history of ovarian cancer", "Higher", "A mother or sister with ovarian cancer raises risk. Inherited gene changes (such as BRCA1/BRCA2) explain part of this."),
                ("Oral contraceptive use", "Lower", "Use is linked to lower risk, and longer use to a greater reduction."),
                ("Endometriosis", "Higher", "Linked to a higher risk, particularly of endometrioid and clear cell types."),
                ("Hormone therapy", "Slightly higher", "Use after menopause is linked to a slightly higher risk."),
                ("Tubal ligation", "Lower", "Linked to lower risk."),
                ("Menopausal status", "Higher after menopause", "Ovarian cancer is most common after menopause."),
                ("Age at menopause", "Higher if late", "Menopause after about age 52 is linked to higher risk."),
            ],
            columns=["Input", "Association with risk", "Explanation"],
        )
        show_table(history, hide_index=True, use_container_width=True)
        st.caption(
            "These are associations from population studies. Having a factor does not mean a patient "
            "has or will develop cancer, and many patients have no known factor."
        )

    # ---------- Symptoms ----------
    with tab_symptoms:
        st.subheader("Symptoms entered in the application")
        symptom_table = pd.DataFrame(
            [
                ("Abdominal bloating", "Persistent swelling or a feeling of tightness; can reflect a pelvic mass or fluid in the abdomen (ascites)."),
                ("Pelvic pain", "Ongoing pain or pressure in the lower abdomen or pelvis."),
                ("Early satiety", "Feeling full after eating very little; may reflect pressure on the stomach or bowel."),
                ("Urinary urgency", "Needing to pass urine more often or more urgently; may reflect pressure on the bladder."),
                ("Unexplained weight loss", "Weight loss without trying; more often seen in later-stage disease."),
            ],
            columns=["Symptom", "Clinical meaning"],
        )
        show_table(symptom_table, hide_index=True, use_container_width=True)
        st.markdown("""
        - These symptoms are **non-specific** and overlap with common digestive and urinary conditions.
        - What raises concern is a symptom that is **new, persistent, frequent, or occurring together** with others.
        - Early-stage disease may cause no symptoms, so a patient with none of these ticked is not excluded.
        """)

    # ---------- Blood tests ----------
    with tab_blood:
        st.subheader("Blood-test parameters")
        blood = pd.DataFrame(
            [
                ("Hemoglobin", "12 to 16 g/dL", "Lower", "Anaemia can accompany chronic disease or bleeding."),
                ("Platelet count", "150 to 400 ×10³/µL", "Higher", "Raised platelets (thrombocytosis) are reported more often with ovarian malignancy."),
                ("White blood cell count", "4.5 to 11 ×10³/µL", "Higher", "Rises with inflammation and infection."),
                ("Albumin", "3.4 to 5.4 g/dL", "Lower", "Falls with inflammation and poor nutrition; low levels are linked to poorer outcomes in ovarian cancer."),
                ("C-reactive protein", "Below about 9 mg/L", "Higher", "Rises with systemic inflammation."),
            ],
            columns=["Parameter", "Typical range used here", "Direction reported with malignancy", "Why"],
        )
        show_table(blood, hide_index=True, use_container_width=True)
        st.markdown("""
        These findings come from small studies comparing malignant and benign ovarian tumours.
        None of these tests can diagnose ovarian cancer, and each is changed by many other conditions.
        Reference ranges differ between laboratories.
        """)

    # ---------- Relationships ----------
    with tab_links:
        st.subheader("How the inputs relate to each other")
        st.markdown("**Hormonal and reproductive group**")
        st.markdown("""
        Several history inputs describe how much the ovaries and hormones were active over a lifetime.
        - **Oral contraceptive history and duration:** the two work together. Duration only applies if the
          history is Yes, and longer use is linked to lower risk.
        - **Menopausal status and age at menopause:** age at menopause only applies if the patient is
          postmenopausal. A later menopause means more years of ovarian activity and is linked to higher risk.
        - **Age and menopause:** the two move together, since menopause usually occurs in the late forties
          to early fifties. This is why the application will not accept an age at menopause above current age.
        - **Hormone therapy and endometriosis:** both are hormone-related and are each linked to higher risk.
        - **Tubal ligation:** an independent factor linked to lower risk.
        """)
        st.markdown("**Symptom group**")
        st.markdown("""
        - **Bloating, early satiety, pelvic pain and urinary urgency** share a likely cause: a pelvic mass or
          abdominal fluid pressing on nearby organs. They tend to occur together, and several together are
          more concerning than one alone.
        - **Unexplained weight loss** is a more general sign and is often seen with more advanced disease.
        """)
        st.markdown("**Blood-test group**")
        st.markdown("""
        - **Platelets, white blood cells and CRP** all tend to rise together when there is inflammation.
        - **Hemoglobin and albumin** tend to fall together with chronic illness and inflammation.
        - **Albumin and weight loss:** both can reflect poor nutrition or advanced illness.
        """)
        st.markdown("**Across groups**")
        links = pd.DataFrame(
            [
                ("Age", "Menopausal status, age at menopause", "Older age usually means postmenopausal; age at menopause cannot exceed age."),
                ("Age", "Oral contraceptive duration", "Duration of use cannot exceed current age."),
                ("Family history", "Age", "A family history matters more when combined with symptoms or older age."),
                ("Symptoms", "Blood tests", "Symptoms together with raised inflammatory markers or low albumin point towards more significant illness, but not specifically cancer."),
            ],
            columns=["Input", "Related to", "Relationship"],
        )
        show_table(links, hide_index=True, use_container_width=True)
        st.caption(
            "The model learns patterns from its training data. These relationships explain clinical meaning; "
            "they are not a description of how the model weighs the inputs (see Model Information)."
        )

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
# MODEL INFORMATION
# ============================================================
elif st.session_state.page == "Model Information":
    st.title("Model Information")
    st.markdown(
        '<p class="section-intro">Technical details of the saved model and the way the application '
        'prepares each input. This helps clinicians understand what the result is based on.</p>',
        unsafe_allow_html=True,
    )

    tab_model, tab_inputs, tab_limits, tab_use = st.tabs([
        "Model", "Inputs and encoding", "Input checks", "Interpreting the output",
    ])

    # ---------- Model ----------
    with tab_model:
        st.subheader("Loaded model")
        if model is None:
            st.error(model_error)
        else:
            details = [("Algorithm", type(model).__name__)]
            if hasattr(model, "n_estimators"):
                details.append(("Number of trees", str(model.n_estimators)))
            if hasattr(model, "max_depth"):
                details.append(("Maximum depth", str(model.max_depth)))
            if hasattr(model, "n_features_in_"):
                details.append(("Number of input features", str(model.n_features_in_)))
            if hasattr(model, "classes_"):
                details.append(("Output classes", ", ".join(str(c) for c in model.classes_)))
            show_table(
                pd.DataFrame(details, columns=["Property", "Value"]),
                hide_index=True, use_container_width=True,
            )

            if hasattr(model, "feature_importances_"):
                names = (
                    list(model.feature_names_in_)
                    if hasattr(model, "feature_names_in_") else FEATURE_ORDER
                )
                if len(names) == len(model.feature_importances_):
                    st.subheader("Feature importance")
                    importance = (
                        pd.DataFrame({
                            "Feature": [name.replace("_", " ") for name in names],
                            "Importance": model.feature_importances_,
                        })
                        .sort_values("Importance", ascending=False)
                        .reset_index(drop=True)
                    )
                    show_table(
                        importance,
                        hide_index=True,
                        use_container_width=True,
                        column_config={
                            "Importance": st.column_config.ProgressColumn(
                                "Importance", format="%.3f",
                                min_value=0.0,
                                max_value=float(importance["Importance"].max()),
                            )
                        },
                    )
                    st.caption(
                        "Importance shows how much each feature contributed to the Random Forest's splits "
                        "during training. It is not a measure of causal or clinical effect."
                    )

    # ---------- Inputs and encoding ----------
    with tab_inputs:
        st.subheader("How entries become model features")
        encoding = pd.DataFrame(
            [
                ("Age", "Years", "Entered value"),
                ("Age_At_Menopause", "Years", "Entered value if postmenopausal; -1 if premenopausal"),
                ("Oral_Contraceptive_History", "Yes / No", "1 for Yes, 0 for No"),
                ("Oral_Contraceptive_Duration_Years", "Years", "Entered value; 0 if no history"),
                ("Endometriosis_History", "Yes / No", "1 for Yes, 0 for No"),
                ("Hormone_Therapy_History", "Yes / No", "1 for Yes, 0 for No"),
                ("Tubal_Ligation_History", "Yes / No", "1 for Yes, 0 for No"),
                ("Abdominal_Bloating", "Yes / No", "1 for Yes, 0 for No"),
                ("Pelvic_Pain", "Yes / No", "1 for Yes, 0 for No"),
                ("Early_Satiety", "Yes / No", "1 for Yes, 0 for No"),
                ("Urinary_Urgency", "Yes / No", "1 for Yes, 0 for No"),
                ("Unexplained_Weight_Loss", "Yes / No", "1 for Yes, 0 for No"),
                ("Hemoglobin", "g/dL", "Converted to g/dL"),
                ("Platelet_Count", "×10³/µL", "Converted to ×10³/µL"),
                ("White_Blood_Cell_Count", "×10³/µL", "Converted to ×10³/µL"),
                ("Albumin", "g/dL", "Converted to g/dL"),
                ("C_Reactive_Protein", "mg/L", "Converted to mg/L"),
                ("Menopausal_Status_Premenopausal", "Selection", "1 if premenopausal, 0 if postmenopausal"),
                ("Family_History_Yes", "Yes / No", "1 for Yes, 0 for No"),
            ],
            columns=["Model feature", "Unit / type", "Encoding"],
        )
        show_table(encoding, hide_index=True, use_container_width=True)
        st.markdown("""
        **Accepted lab units** (converted automatically before prediction)
        - Hemoglobin: g/dL, g/L
        - Platelet count: ×10³/µL, ×10⁹/L, lakhs/cumm, cells/cumm
        - White blood cell count: ×10³/µL, ×10⁹/L, cells/cumm
        - Albumin: g/dL, g/L
        - C-reactive protein: mg/L, mg/dL
        """)

    # ---------- Input checks ----------
    with tab_limits:
        st.subheader("Allowed limits and typical ranges")
        st.write(
            "Values outside the **allowed limits** are blocked as likely entry errors. "
            "Values outside the **typical range** are accepted with a warning."
        )
        rows = []
        for field, (low, high) in LIMITS.items():
            typical = TYPICAL_RANGES.get(field)
            rows.append((
                field,
                f"{low:g} to {high:g}",
                f"{typical[0]:g} to {typical[1]:g}" if typical else "Not applicable",
            ))
        show_table(
            pd.DataFrame(rows, columns=["Input", "Allowed limits (model unit)", "Typical range (warning)"]),
            hide_index=True, use_container_width=True,
        )
        st.markdown("""
        **Other checks**
        - Entries must be positive numbers only (digits with an optional decimal part)
        - Age and age at menopause must be whole numbers
        - Age at menopause and contraceptive duration cannot exceed current age
        """)

    # ---------- Interpreting output ----------
    with tab_use:
        st.subheader("Interpreting the result")
        st.markdown("""
        - **High Cancer Risk:** the model places the patient in the higher-risk group. Proceed with
          further clinical assessment as appropriate.
        - **Low Cancer Risk:** does **not** exclude malignancy. Persistent symptoms still warrant assessment.
        """)
        st.markdown("""
        <div class="soft-note">
            <div class="note-heading">LIMITATIONS</div>
            <p>
                The model is an academic project. It has not been clinically validated or approved for
                diagnostic use. It uses only the inputs listed on the Prediction page. Performance depends on
                the training dataset, which may differ from your patient population. Results should always
                be read together with the full clinical picture.
            </p>
        </div>
        """, unsafe_allow_html=True)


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
        age_text = st.text_input("Age (years)", value="45", key=wk("age_input"), max_chars=8, help=range_help("Age"))

    with st.container(border=True):
        st.subheader("2. Medical History")
        col1, col2 = st.columns(2)
        with col1:
            family_history = st.selectbox(
                "Family History of Ovarian Cancer", ["No", "Yes"], key=wk("family_history")
            )
            oral_history = st.selectbox(
                "Oral Contraceptive History", ["No", "Yes"], key=wk("oral_history")
            )
            if oral_history == "Yes":
                oral_duration_text = st.text_input(
                    "Oral Contraceptive Duration (years)", value="5", key=wk("oral_duration"), max_chars=8, help=range_help("Oral Contraceptive Duration")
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
                "Endometriosis History", ["No", "Yes"], key=wk("endometriosis")
            )
            hormone_therapy = st.selectbox(
                "Hormone Therapy History", ["No", "Yes"], key=wk("hormone_therapy")
            )
            tubal_ligation = st.selectbox(
                "Tubal Ligation History", ["No", "Yes"], key=wk("tubal_ligation")
            )
            menopausal_status = st.selectbox(
                "Menopausal Status",
                ["Premenopausal", "Postmenopausal"],
                key=wk("menopause_status"),
            )
            if menopausal_status == "Postmenopausal":
                menopause_age_text = st.text_input(
                    "Age at Menopause (years)", value="45", key=wk("menopause_age_input"), max_chars=8, help=range_help("Age at Menopause")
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
            bloating = st.selectbox("Abdominal Bloating", ["No", "Yes"], key=wk("bloating"))
            pelvic_pain = st.selectbox("Pelvic Pain", ["No", "Yes"], key=wk("pelvic_pain"))
            early_satiety = st.selectbox("Early Satiety", ["No", "Yes"], key=wk("early_satiety"))
        with col2:
            urinary_urgency = st.selectbox(
                "Urinary Urgency", ["No", "Yes"], key=wk("urinary_urgency")
            )
            weight_loss = st.selectbox(
                "Unexplained Weight Loss", ["No", "Yes"], key=wk("weight_loss")
            )

    with st.container(border=True):
        st.subheader("4. Blood-Test Parameters")
        st.caption(
            "First select the unit printed on your lab report, then type the value "
            "shown there. Hover over the ? icon to see the allowed range."
        )
        col1, col2 = st.columns(2, gap="large")
        with col1:
            hemoglobin_text, hemoglobin_unit = lab_input("Hemoglobin", "Hemoglobin", "hemoglobin")
            platelet_text, platelet_unit = lab_input("Platelet Count", "Platelet Count", "platelets")
            wbc_text, wbc_unit = lab_input(
                "WBC Count (TLC)", "White Blood Cell Count", "wbc"
            )
        with col2:
            albumin_text, albumin_unit = lab_input("Albumin", "Albumin", "albumin")
            crp_text, crp_unit = lab_input("C-Reactive Protein", "C-Reactive Protein", "crp")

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

        # RESTRICTION 3: block blank and improper entries.
        # Only digits with an optional decimal part are accepted (e.g. 13 or 13.5).
        for field, raw_value in raw_fields.items():
            text = raw_value.strip()
            if not text:
                errors.append(f"{field}: this field cannot be empty.")
            elif not re.fullmatch(r"[0-9]+(\.[0-9]+)?", text):
                errors.append(
                    f"{field}: enter a positive number only. Letters, spaces, commas, "
                    "signs and special characters are not accepted."
                )
            elif field in WHOLE_NUMBER_FIELDS and "." in text:
                errors.append(f"{field}: enter a whole number.")
            else:
                values[field] = float(text)

        # Convert blood values from the selected unit to the model unit.
        selected_units = {
            "Hemoglobin": hemoglobin_unit,
            "Platelet Count": platelet_unit,
            "White Blood Cell Count": wbc_unit,
            "Albumin": albumin_unit,
            "C-Reactive Protein": crp_unit,
        }
        factors = {field: UNITS[field][unit] for field, unit in selected_units.items()}
        for field, factor in factors.items():
            if field in values:
                values[field] = round(values[field] * factor, 6)

        for field, (minimum, maximum) in LIMITS.items():
            if field in values and not minimum <= values[field] <= maximum:
                factor = factors.get(field, 1)
                unit = selected_units.get(field, "")
                errors.append(
                    f"{field}: enter a value between {minimum / factor:g} and "
                    f"{maximum / factor:g} {unit}".rstrip() + "."
                )

        if "Age at Menopause" in values and "Age" in values:
            if values["Age at Menopause"] > values["Age"]:
                errors.append("Age at Menopause cannot be greater than current Age.")

        if "Oral Contraceptive Duration" in values and "Age" in values:
            if values["Oral Contraceptive Duration"] > values["Age"]:
                errors.append("Oral Contraceptive Duration cannot be greater than current Age.")

        if errors:
            st.error("Please correct the following input values:")
            for error in errors:
                st.write(f"- {error}")
        elif model is None:
            st.error(model_error)
        else:
            unusual = [
                f"{field}: {values[field] / factors[field]:g} {selected_units[field]} "
                f"(typical: {low / factors[field]:g} to {high / factors[field]:g})"
                for field, (low, high) in TYPICAL_RANGES.items()
                if not low <= values[field] <= high
            ]
            if unusual:
                st.warning(
                    "Accepted, but outside the typical range. Check the value and unit "
                    "against the lab report: " + "; ".join(unusual)
                )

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
                        <p class="result-desc">The model classified the submitted information in the high-risk category. This is not a diagnosis.</p>
                    </div>
                    """, unsafe_allow_html=True)

                st.caption(
                    "This result is an estimate from a machine-learning model, "
                    "not a medical diagnosis."
                )
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")