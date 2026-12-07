from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn import __version__ as sklearn_version

EXPECTED_SKLEARN_VERSION = "1.6.1"

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# Water Prediction Dashboard
# One-file Streamlit app. Run from any working directory:
#   streamlit run <project-root>/app/app.py
# ============================================================

st.set_page_config(
    page_title="Water Prediction",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------- PATHS ---------------------------
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "water_potability.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "best_water_potability_model.pkl"

# ---------------------------- THEME ---------------------------
BLUE = "#092D8C"
PINK = "#FB8FCA"
WHITE = "#FFFFFF"
BG = "#F6F8FD"
PALE_BLUE = "#EEF3FF"
PALE_PINK = "#FFF0F8"
TEXT = "#172554"
MUTED = "#64748B"
BORDER = "#E5EAF4"
GREEN = "#16A34A"
AMBER = "#D97706"
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]
TARGET = "Potability"

# Informasi tambahan untuk form prediksi (kelompok parameter + satuan umum dataset).
FEATURE_GROUPS = {
    "🧪 Parameter kimia": ["ph", "Hardness", "Chloramines", "Sulfate"],
    "💧 Parameter fisik": ["Solids", "Conductivity", "Turbidity"],
    "🌿 Parameter organik": ["Organic_carbon", "Trihalomethanes"],
}
FEATURE_UNITS = {
    "ph": "pH", "Hardness": "mg/L", "Solids": "ppm", "Chloramines": "ppm",
    "Sulfate": "mg/L", "Conductivity": "μS/cm", "Organic_carbon": "ppm",
    "Trihalomethanes": "μg/L", "Turbidity": "NTU",
}

# Values below are transcribed from the supplied notebook outputs.
MODEL_METRICS = pd.DataFrame(
    [
        ["Random Forest", 0.6555, 0.5658, 0.5039, 0.5331, 0.6790, 0.6070],
        ["SVM",           0.6143, 0.5054, 0.5469, 0.5253, 0.6541, 0.5667],
        ["CatBoost",      0.6479, 0.5506, 0.5312, 0.5408, 0.6799, 0.6204],
    ],
    columns=["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"],
).set_index("Model")

# Rows = true class [0, 1], columns = predicted class [0, 1].
# Values are read from the confusion-matrix figure in notebook cell 21.
CONFUSION_MATRICES = {
    "Random Forest": np.array([[301, 99], [127, 129]]),
    "SVM": np.array([[263, 137], [116, 140]]),
    "CatBoost": np.array([[289, 111], [120, 136]]),
}

MODEL_COLORS = {"Random Forest": BLUE, "SVM": "#9AA9C7", "CatBoost": PINK}

FEATURE_IMPORTANCE = pd.DataFrame(
    [
        ["Sulfate", 0.081333, 0.013108],
        ["ph", 0.075074, 0.018292],
        ["Solids", 0.060732, 0.009823],
        ["Chloramines", 0.036285, 0.014175],
        ["Organic_carbon", 0.026181, 0.013776],
        ["Hardness", 0.018245, 0.011015],
        ["Trihalomethanes", -0.000790, 0.007136],
        ["Turbidity", -0.014670, 0.013297],
        ["Conductivity", -0.016494, 0.017602],
    ],
    columns=["Feature", "Importance_Mean", "Importance_Std"],
)

# ----------------------------- CSS ----------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; color: {TEXT}; }}
    .stApp {{ background: {BG}; }}
    [data-testid="stHeader"] {{ background: rgba(246,248,253,.92); }}
    [data-testid="stSidebar"] {{ background: {BLUE}; border-right: 0; }}
    [data-testid="stSidebar"] * {{ color: white !important; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        padding: 10px 12px; border-radius: 10px; margin-bottom: 4px;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
        background: rgba(255,255,255,.12);
    }}
    [data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.22); }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ color: rgba(255,255,255,.72); }}
    .brand-mark {{
        width: 48px; height: 48px; border-radius: 15px; background: {PINK};
        color: {BLUE}; display:flex; align-items:center; justify-content:center;
        font-size:25px; font-weight:800; margin-bottom:12px;
    }}
    .sidebar-caption {{ color:rgba(255,255,255,.72); font-size:11px; letter-spacing:1.5px; text-transform:uppercase; }}
    .hero {{
        background:linear-gradient(115deg, {BLUE} 0%, #1746B8 72%, #315ED0 100%);
        border-radius:22px; padding:30px 34px; color:white; position:relative;
        overflow:hidden; margin-bottom:22px; box-shadow:0 14px 35px rgba(9,45,140,.14);
    }}
    .hero:after {{
        content:""; position:absolute; width:230px; height:230px; border-radius:50%;
        right:-55px; top:-100px; border:35px solid rgba(251,143,202,.28);
    }}
    .hero-kicker {{ color:#FFD7EC; font-size:11px; font-weight:700; letter-spacing:2px; text-transform:uppercase; }}
    .hero h1 {{ color:white; font-family:'Manrope',sans-serif; font-size:clamp(27px,3vw,39px); line-height:1.15; margin:10px 0 9px; font-weight:800; }}
    .hero p {{ color:rgba(255,255,255,.84); max-width:760px; margin:0; font-size:14px; }}
    .section-heading {{ font-family:'Manrope',sans-serif; font-weight:800; font-size:21px; color:{BLUE}; margin:14px 0 4px; }}
    .section-sub {{ color:{MUTED}; font-size:13px; margin-bottom:15px; }}
    .metric-card {{
        background:white; border:1px solid {BORDER}; border-radius:17px;
        padding:17px 18px; min-height:112px; box-shadow:0 5px 18px rgba(25,48,100,.035);
    }}
    .metric-label {{ color:{MUTED}; font-size:11px; font-weight:700; letter-spacing:.7px; text-transform:uppercase; }}
    .metric-value {{ color:{BLUE}; font-family:'Manrope',sans-serif; font-size:28px; font-weight:800; margin-top:8px; }}
    .metric-note {{ color:{MUTED}; font-size:11px; margin-top:2px; }}
    .content-card {{ background:white; border:1px solid {BORDER}; border-radius:17px; padding:19px; box-shadow:0 5px 18px rgba(25,48,100,.035); }}
    .pill {{ display:inline-block; background:{PALE_PINK}; color:{BLUE}; border:1px solid #F8C5E1; border-radius:100px; padding:5px 11px; font-size:11px; font-weight:700; }}
    .insight {{ background:{PALE_BLUE}; border-left:4px solid {PINK}; border-radius:10px; padding:13px 15px; margin:9px 0; color:{TEXT}; font-size:13px; }}
    .small-muted {{ color:{MUTED}; font-size:12px; }}
    div[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:12px; overflow:hidden; }}
    .stButton > button, .stFormSubmitButton > button {{
        background:{BLUE}; color:white; border:0; border-radius:10px; padding:9px 18px; font-weight:700;
    }}
    .stButton > button:hover, .stFormSubmitButton > button:hover {{ background:#1746B8; color:white; }}
    div[data-testid="stMetric"] {{ background:white; border:1px solid {BORDER}; padding:14px; border-radius:14px; }}
    footer {{ visibility:hidden; }}

    /* ---- Tambahan untuk Model Performance & Water Prediction ---- */
    .stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid {BORDER}; }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent; border-radius: 10px 10px 0 0; padding: 10px 18px;
        font-weight: 700; color: {MUTED};
    }}
    .stTabs [aria-selected="true"] {{ color: {BLUE}; background: {PALE_BLUE}; }}
    .best-badge {{
        display:inline-block; background:{PINK}; color:{BLUE}; border-radius:100px;
        padding:3px 10px; font-size:10px; font-weight:800; letter-spacing:.8px; margin-left:8px;
        vertical-align:middle;
    }}
    .result-card {{
        border-radius:20px; padding:24px 26px; border:1px solid {BORDER}; background:white;
        box-shadow:0 8px 24px rgba(25,48,100,.06); margin-bottom:14px;
    }}
    .result-card.good {{ border-left:8px solid {GREEN}; background:linear-gradient(135deg,#F0FDF4,#FFFFFF); }}
    .result-card.bad {{ border-left:8px solid {AMBER}; background:linear-gradient(135deg,#FFFBEB,#FFFFFF); }}
    .result-title {{ font-family:'Manrope',sans-serif; font-size:28px; font-weight:800; color:{BLUE}; margin:8px 0 4px; }}
    .result-sub {{ color:{MUTED}; font-size:13px; margin:0; }}
    .placeholder-card {{
        border:2px dashed #C9D5EE; border-radius:20px; padding:44px 26px; text-align:center;
        color:{MUTED}; background:rgba(255,255,255,.6);
    }}
    .placeholder-card .big {{ font-size:42px; }}
    .group-title {{ font-family:'Manrope',sans-serif; font-weight:800; color:{BLUE}; font-size:15px; margin:6px 0 2px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- LOADERS ----------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path_string: str, modified_time: float) -> pd.DataFrame:
    # modified_time is part of the cache key so file updates are picked up.
    return pd.read_csv(path_string)

@st.cache_resource(show_spinner="Memuat model prediksi...")
def load_model(path_string: str, modified_time: float):
    return joblib.load(path_string)

def get_dataset():
    if not DATASET_PATH.is_file():
        return None, f"Dataset tidak ditemukan: {DATASET_PATH}"
    try:
        return load_dataset(str(DATASET_PATH), DATASET_PATH.stat().st_mtime), None
    except Exception as exc:
        return None, f"Dataset gagal dibaca: {exc}"

def get_model():
    if sklearn_version != EXPECTED_SKLEARN_VERSION:
        return None, (f"Versi scikit-learn saat ini {sklearn_version}; model membutuhkan "
                      f"{EXPECTED_SKLEARN_VERSION}. Jalankan instalasi requirements.txt "
                      "menggunakan Python virtual environment proyek.")
    if not MODEL_PATH.is_file():
        return None, f"Model tidak ditemukan: {MODEL_PATH}"
    try:
        loaded = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        return loaded, None
    except Exception as exc:
        return None, (
            f"Model gagal dimuat: {exc}. Periksa kembali versi scikit-learn dan "
            "imbalanced-learn pada requirements.txt."
        )

df, dataset_error = get_dataset()

# ------------------------- SHARED HELPERS ---------------------
def page_header(kicker: str, title: str, description: str):
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">{kicker}</div>'
        f'<h1>{title}</h1><p>{description}</p></div>',
        unsafe_allow_html=True,
    )

def metric_card(label: str, value: str, note: str = ""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

def section(title: str, subtitle: str = ""):
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)

def style_chart(fig, height=340):
    fig.update_layout(
        height=height, margin=dict(l=12, r=12, t=96, b=12),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="DM Sans", color=TEXT, size=12),
        title=dict(font=dict(size=15, color=BLUE), x=0.02, y=0.97, yanchor="top"),
        legend=dict(
            title_text="", orientation="h",
            yanchor="bottom", y=1.0, xanchor="left", x=0,
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="#EDF1F7", zeroline=False)
    return fig

def show_dataset_error():
    st.error(dataset_error or "Dataset belum tersedia.")
    st.code(
        "Water-Prediction/\n"
        "├── app/app.py\n"
        "├── dataset/water_potability.csv\n"
        "└── model/best_water_potability_model.pkl",
        language="text",
    )

def target_labels(series: pd.Series) -> pd.Series:
    return series.map({0: "Tidak layak (0)", 1: "Layak (1)"}).fillna(series.astype(str))

def get_feature_defaults(data: pd.DataFrame) -> dict:
    # Use observed medians as convenient starting values; no training/preprocessing is repeated.
    return {feature: float(data[feature].median()) for feature in FEATURES}

# ---- Helper khusus Model Performance ----
def confusion_figure(cm: np.ndarray, title: str, normalized: bool, height: int = 340):
    shown = cm / cm.sum(axis=1, keepdims=True) if normalized else cm
    fig = px.imshow(
        shown,
        x=["Prediksi: Tidak layak", "Prediksi: Layak"],
        y=["Aktual: Tidak layak", "Aktual: Layak"],
        text_auto=".1%" if normalized else True,
        aspect="auto",
        color_continuous_scale=[[0, WHITE], [1, BLUE]],
        title=title,
    )
    fig.update_coloraxes(showscale=False)
    fig.update_traces(textfont=dict(size=18))
    return style_chart(fig, height)

def cm_stats(cm: np.ndarray) -> dict:
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Specificity": tn / (tn + fp), "NPV": tn / (tn + fn),
        "Total": tn + fp + fn + tp,
    }

# ---- Helper khusus Water Prediction ----
def apply_preset(data: pd.DataFrame):
    choice = st.session_state.get("preset_choice", "Median dataset")
    if choice == "Median dataset":
        values = data[FEATURES].median()
    elif choice == "Rata-rata sampel layak":
        values = data.loc[data[TARGET] == 1, FEATURES].mean()
    else:
        values = data.loc[data[TARGET] == 0, FEATURES].mean()
    for name in FEATURES:
        st.session_state[f"in_{name}"] = float(values[name])
        st.session_state[f"measured_{name}"] = True

# ---------------------------- SIDEBAR -------------------------
with st.sidebar:
    st.markdown('<div class="brand-mark">💧</div>', unsafe_allow_html=True)
    st.markdown("## Water Prediction")
    st.markdown('<div class="sidebar-caption">Water Prediction Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Data Overview",
            "Exploratory Data Analysis",
            "Model Performance",
            "Water Prediction",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**PROJECT DATA**")
    st.caption("water_potability.csv" if df is not None else "Dataset tidak tersedia")
    st.caption("Random Forest · 300 trees")
    st.markdown("---")
    st.markdown('<div class="sidebar-caption">WATER PREDICTION · CAPSTONE PROJECT</div>', unsafe_allow_html=True)

# --------------------------- HOME -----------------------------
if page == "Home":
    page_header(
        "CAPSTONE PROJECT · DATA SCIENCE & GENERATIVE AI",
        "Water Prediction",
        "Dashboard untuk analisis kualitas air dan prediksi potabilitas menggunakan machine learning.",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Total Samples", f"{len(df):,}" if df is not None else "N/A", "Jumlah observasi")
    with c2:
        metric_card("Input Features", str(len(FEATURES)), "Parameter kualitas air")
    with c3:
        metric_card("Best Model", "Random Forest", "Model terpilih")

    section("About Project", "Latar belakang, tujuan, teknologi, dan pendekatan pemodelan proyek.")
    section("Project background")
    st.markdown(
        '<div class="content-card">Project Water Prediction berfokus pada klasifikasi potabilitas air '
        'berdasarkan sembilan parameter kualitas air. Target <b>Potability</b> memiliki dua kelas: '
        '<b>0 = tidak layak</b> dan <b>1 = layak</b>. Dashboard ini menjadi antarmuka untuk meninjau data, '
        'hasil evaluasi eksperimen, dan menjalankan prediksi menggunakan model terpilih.</div>',
        unsafe_allow_html=True,
    )
    section("Project objectives")
    st.markdown(
        "- Menyajikan gambaran dataset kualitas air.\n"
        "- Menampilkan visualisasi EDA yang relevan dengan notebook.\n"
        "- Membandingkan performa Random Forest, SVM, dan CatBoost.\n"
        "- Menyediakan prediksi potabilitas air menggunakan model Random Forest tersimpan."
    )
    section("Technology stack")
    tech = pd.DataFrame(
        [
            ["Python", "Bahasa pemrograman"],
            ["Streamlit", "Dashboard dan interaksi pengguna"],
            ["Pandas & NumPy", "Pengolahan dan analisis data"],
            ["Plotly", "Visualisasi data interaktif"],
            ["Scikit-learn", "Imputasi dan Random Forest"],
            ["imbalanced-learn", "Pipeline dan SMOTE"],
            ["Joblib", "Memuat model tersimpan"],
            ["CatBoost", "Salah satu model pembanding pada notebook"],
        ],
        columns=["Technology", "Role"],
    )
    st.dataframe(tech, use_container_width=True, hide_index=True)
    section("Selected model")
    st.markdown(
        '<div class="content-card"><h3 style="color:#092D8C;margin-top:0;">Random Forest Classifier</h3>'
        '<p>Pipeline tersimpan: SimpleImputer (median) → SMOTE → RandomForestClassifier.</p>'
        '<p><b>Estimators:</b> 300 &nbsp; · &nbsp; <b>Random state:</b> 42</p>'
        '<p><b>Selection criterion:</b> rata-rata Accuracy dan Precision.</p></div>',
        unsafe_allow_html=True,
    )
    st.caption("Dashboard menyajikan hasil eksperimen yang sudah tersedia; tidak melakukan training ulang.")

# ------------------------- DATA OVERVIEW -----------------------
elif page == "Data Overview":
    page_header(
        "DATA EXPLORER", "Get to know your dataset.",
        "Struktur dataset, tipe data, statistik deskriptif, missing values, dan duplikasi.",
    )
    if df is None:
        show_dataset_error()
    else:
        rows, cols = df.shape
        numeric = df.select_dtypes(include=np.number).columns.tolist()
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Observations", f"{rows:,}", "Total baris")
        with c2: metric_card("Columns", f"{cols}", "Total kolom")
        with c3: metric_card("Missing Values", f"{int(df.isna().sum().sum()):,}", "Total nilai kosong")
        with c4: metric_card("Duplicate Rows", f"{int(df.duplicated().sum()):,}", "Baris duplikat")

        tab1, tab2, tab3, tab4 = st.tabs(["Data Preview", "Data Types", "Statistics", "Data Quality"])
        with tab1:
            st.markdown("**Dataset preview**")
            st.dataframe(df, use_container_width=True, height=430)
            st.download_button(
                "Download dataset CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="water_potability.csv",
                mime="text/csv",
            )
        with tab2:
            type_df = pd.DataFrame({
                "Column": df.columns,
                "Data Type": [str(df[c].dtype) for c in df.columns],
                "Non-null": [int(df[c].notna().sum()) for c in df.columns],
                "Missing": [int(df[c].isna().sum()) for c in df.columns],
                "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
            })
            st.dataframe(type_df, use_container_width=True, hide_index=True)
        with tab3:
            st.markdown("**Descriptive statistics — numeric columns**")
            st.dataframe(df[numeric].describe().T, use_container_width=True)
        with tab4:
            quality = pd.DataFrame({
                "Column": df.columns,
                "Missing Values": [int(df[c].isna().sum()) for c in df.columns],
                "Missing (%)": [round(float(df[c].isna().mean() * 100), 2) for c in df.columns],
                "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }).sort_values("Missing (%)", ascending=False)
            st.dataframe(quality, use_container_width=True, hide_index=True)
            missing_df = quality[quality["Missing Values"] > 0]
            if not missing_df.empty:
                fig = px.bar(
                    missing_df, x="Column", y="Missing (%)",
                    color_discrete_sequence=[PINK], text="Missing (%)",
                    title="Missing values by feature",
                )
                fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                st.plotly_chart(style_chart(fig, 320), use_container_width=True)
            else:
                st.success("Tidak terdapat missing values.")

# ------------------------------- EDA --------------------------
elif page == "Exploratory Data Analysis":
    page_header(
        "EXPLORE THE PATTERNS", "Explore the data behind the prediction.",
        "Visualisasi interaktif untuk distribusi fitur, perbandingan kelas, korelasi, dan hubungan antarvariabel.",
    )
    if df is None:
        show_dataset_error()
    else:
        feature = st.selectbox("Pilih fitur numerik", FEATURES, index=0)
        left, right = st.columns([1.35, 1])
        with left:
            fig = px.histogram(
                df, x=feature, marginal="box", nbins=30,
                color_discrete_sequence=[BLUE], title=f"Distribution of {feature}",
            )
            fig.update_traces(marker_line_width=0)
            st.plotly_chart(style_chart(fig, 360), use_container_width=True)
        with right:
            series = df[feature].dropna()
            stats = [
                ("Mean", series.mean()), ("Median", series.median()),
                ("Std. deviation", series.std()), ("Minimum", series.min()),
                ("Maximum", series.max()),
            ]
            st.markdown('<div class="content-card">**Statistical summary**', unsafe_allow_html=True)
            for label, value in stats:
                st.write(f"**{label}:** {value:,.3f}")
            st.markdown("</div>", unsafe_allow_html=True)

        section("Feature distribution by potability", "Boxplot untuk membandingkan sebaran fitur pada kedua kelas.")
        box_feature = st.selectbox("Fitur untuk boxplot", FEATURES, index=1, key="eda_box")
        box_df = df.copy()
        box_df["Potability label"] = target_labels(box_df[TARGET])
        fig = px.box(
            box_df, x="Potability label", y=box_feature, color="Potability label",
            color_discrete_map={"Tidak layak (0)": BLUE, "Layak (1)": PINK},
            title=f"{box_feature} by Potability",
        )
        st.plotly_chart(style_chart(fig, 350), use_container_width=True)

        section("Correlation analysis", "Korelasi Pearson antarfitur numerik dan target; sesuai pendekatan EDA notebook.")
        corr = df[FEATURES + [TARGET]].corr(numeric_only=True)
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            color_continuous_scale=[[0, PINK], [0.5, WHITE], [1, BLUE]],
            zmin=-1, zmax=1, title="Feature correlation heatmap",
        )
        st.plotly_chart(style_chart(fig, 480), use_container_width=True)

        section("Relationship explorer", "Scatter plot interaktif untuk mengamati hubungan dua fitur.")
        x1, x2 = st.columns(2)
        with x1: x_feature = st.selectbox("X-axis", FEATURES, index=0, key="eda_x")
        with x2: y_feature = st.selectbox("Y-axis", FEATURES, index=1, key="eda_y")
        scatter_df = df.copy()
        scatter_df["Potability label"] = target_labels(scatter_df[TARGET])
        fig = px.scatter(
            scatter_df, x=x_feature, y=y_feature, color="Potability label",
            opacity=.65, color_discrete_map={"Tidak layak (0)": BLUE, "Layak (1)": PINK},
            title=f"{y_feature} vs {x_feature}",
        )
        st.plotly_chart(style_chart(fig, 390), use_container_width=True)

        section("Permutation feature importance", "Hasil yang tercatat pada notebook untuk Random Forest; bukan dihitung ulang saat dashboard berjalan.")
        importance_sorted = FEATURE_IMPORTANCE.sort_values("Importance_Mean", ascending=True)
        fig = px.bar(
            importance_sorted, x="Importance_Mean", y="Feature", orientation="h",
            error_x="Importance_Std", color_discrete_sequence=[BLUE],
            title="Permutation importance (scoring = F1)",
        )
        st.plotly_chart(style_chart(fig, 390), use_container_width=True)
        st.caption("Nilai importance negatif berarti performa F1 pada evaluasi permutation dapat sedikit meningkat saat fitur tersebut diacak; ini bukan bukti bahwa fitur tidak berguna.")

# ------------------------- MODEL PERFORMANCE ------------------
elif page == "Model Performance":
    page_header(
        "MODEL EVALUATION", "Compare the models, transparently.",
        "Perbandingan metrik evaluasi, confusion matrix, dan dasar pemilihan model terbaik berdasarkan hasil notebook.",
    )

    # Skor seleksi sesuai notebook: (Accuracy + Precision) / 2
    selection = ((MODEL_METRICS["Accuracy"] + MODEL_METRICS["Precision"]) / 2).rename("Selection score")
    best_name = selection.idxmax()
    best = MODEL_METRICS.loc[best_name]

    st.markdown(
        f'<div class="section-heading">Model terpilih: {best_name}'
        f'<span class="best-badge">BEST MODEL</span></div>'
        f'<div class="section-sub">Ringkasan performa model yang dipakai pada halaman Water Prediction (data uji).</div>',
        unsafe_allow_html=True,
    )
    kpi_cols = st.columns(5)
    kpi_notes = {
        "Accuracy": "Prediksi benar / total",
        "Precision": "Ketepatan prediksi layak",
        "Recall": "Sampel layak yang terdeteksi",
        "F1-score": "Harmonic mean P & R",
        "ROC-AUC": "Kemampuan membedakan kelas",
    }
    for col, metric in zip(kpi_cols, kpi_notes):
        with col:
            metric_card(metric, f"{best[metric]:.4f}", kpi_notes[metric])

    st.write("")
    tab_compare, tab_cm, tab_select = st.tabs(
        ["📊 Perbandingan Metrik", "🧩 Confusion Matrix", "🏆 Pemilihan Model"]
    )

    # ---- Tab 1: perbandingan metrik ----
    with tab_compare:
        chosen = st.multiselect(
            "Metrik yang ditampilkan",
            list(MODEL_METRICS.columns),
            default=list(MODEL_METRICS.columns),
        )
        if not chosen:
            st.info("Pilih minimal satu metrik untuk menampilkan grafik.")
        else:
            long_df = MODEL_METRICS[chosen].reset_index().melt(
                id_vars="Model", var_name="Metric", value_name="Score"
            )
            c_left, c_right = st.columns([1.35, 1])
            with c_left:
                fig = px.bar(
                    long_df, x="Metric", y="Score", color="Model", barmode="group",
                    text="Score", color_discrete_map=MODEL_COLORS,
                    title="Perbandingan seluruh metrik",
                )
                fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", textfont_size=10)
                fig.update_yaxes(range=[0, 1])
                st.plotly_chart(style_chart(fig, 420), use_container_width=True)
            with c_right:
                if len(chosen) >= 3:
                    radar = go.Figure()
                    for model_name in MODEL_METRICS.index:
                        vals = MODEL_METRICS.loc[model_name, chosen].tolist()
                        radar.add_trace(go.Scatterpolar(
                            r=vals + vals[:1], theta=chosen + chosen[:1],
                            name=model_name, fill="toself", opacity=0.55,
                            line=dict(color=MODEL_COLORS[model_name], width=2),
                        ))
                    radar.update_layout(
                        polar=dict(radialaxis=dict(range=[0.4, 0.75], gridcolor="#EDF1F7", tickfont_size=9)),
                        title="Profil performa (radar)",
                    )
                    radar = style_chart(radar, 420)
                    radar.update_layout(margin=dict(l=55, r=55, t=96, b=20))
                    st.plotly_chart(radar, use_container_width=True)
                else:
                    st.info("Pilih minimal 3 metrik untuk menampilkan radar chart.")

        section("Tabel metrik lengkap", "Angka diambil dari output results_df pada notebook.")
        table_df = MODEL_METRICS.reset_index()
        st.dataframe(
            table_df, use_container_width=True, hide_index=True,
            column_config={
                m: st.column_config.ProgressColumn(m, min_value=0.0, max_value=1.0, format="%.4f")
                for m in MODEL_METRICS.columns
            },
        )

        top_per_metric = MODEL_METRICS.idxmax()
        winners = ", ".join(f"<b>{m}</b>: {top_per_metric[m]}" for m in MODEL_METRICS.columns)
        st.markdown(
            f'<div class="insight">🥇 <b>Terbaik per metrik</b> — {winners}.</div>',
            unsafe_allow_html=True,
        )

    # ---- Tab 2: confusion matrix ----
    with tab_cm:
        ctl1, ctl2 = st.columns([1.2, 1])
        with ctl1:
            view_mode = st.radio(
                "Mode tampilan", ["Satu model", "Bandingkan semua model"], horizontal=True,
            )
        with ctl2:
            normalized = st.toggle("Tampilkan dalam persentase per baris", value=False)

        if view_mode == "Satu model":
            selected_model = st.selectbox("Pilih model", list(CONFUSION_MATRICES.keys()), index=0)
            cm = CONFUSION_MATRICES[selected_model]
            stats_cm = cm_stats(cm)
            left, right = st.columns([1.2, 1])
            with left:
                st.plotly_chart(
                    confusion_figure(cm, f"Confusion matrix — {selected_model}", normalized, 400),
                    use_container_width=True,
                )
            with right:
                r1, r2 = st.columns(2)
                with r1: metric_card("True Negative", f"{stats_cm['TN']}", "Tidak layak, terdeteksi benar")
                with r2: metric_card("False Positive", f"{stats_cm['FP']}", "Tidak layak, diprediksi layak")
                st.write("")
                r3, r4 = st.columns(2)
                with r3: metric_card("False Negative", f"{stats_cm['FN']}", "Layak, diprediksi tidak layak")
                with r4: metric_card("True Positive", f"{stats_cm['TP']}", "Layak, terdeteksi benar")
            st.markdown(
                f'<div class="insight"><b>Cara membaca:</b> dari {stats_cm["Total"]} sampel uji, '
                f'{stats_cm["TP"]} sampel layak terdeteksi benar dan {stats_cm["FN"]} terlewat '
                f'(recall {MODEL_METRICS.loc[selected_model, "Recall"]:.2%}). '
                f'Specificity {stats_cm["Specificity"]:.2%} berarti sebagian besar sampel tidak layak '
                f'dikenali dengan benar, tetapi {stats_cm["FP"]} sampel tidak layak masih lolos sebagai '
                f'"layak" (false positive) — kesalahan yang paling berisiko untuk kasus air minum.</div>',
                unsafe_allow_html=True,
            )
        else:
            cols = st.columns(3)
            for col, (name, cm) in zip(cols, CONFUSION_MATRICES.items()):
                with col:
                    st.plotly_chart(confusion_figure(cm, name, normalized, 320), use_container_width=True)
            summary = pd.DataFrame(
                [
                    {
                        "Model": name,
                        **{k: v for k, v in cm_stats(cm).items() if k in ("TN", "FP", "FN", "TP")},
                        "Specificity": cm_stats(cm)["Specificity"],
                    }
                    for name, cm in CONFUSION_MATRICES.items()
                ]
            )
            st.dataframe(
                summary, use_container_width=True, hide_index=True,
                column_config={
                    "Specificity": st.column_config.ProgressColumn(
                        "Specificity", min_value=0.0, max_value=1.0, format="%.4f"
                    )
                },
            )
        st.caption("Baris = label aktual, kolom = label prediksi. Nilai dibaca dari figur confusion matrix pada notebook.")

    # ---- Tab 3: pemilihan model ----
    with tab_select:
        section("Dasar pemilihan model", "Notebook memilih model dengan rata-rata Accuracy dan Precision tertinggi.")
        rank_df = pd.concat([MODEL_METRICS[["Accuracy", "Precision"]], selection], axis=1)
        rank_df["Rank"] = rank_df["Selection score"].rank(ascending=False).astype(int)
        rank_df = rank_df.sort_values("Rank").reset_index()

        s_left, s_right = st.columns([1, 1.1])
        with s_left:
            st.dataframe(
                rank_df, use_container_width=True, hide_index=True,
                column_config={
                    "Accuracy": st.column_config.NumberColumn(format="%.4f"),
                    "Precision": st.column_config.NumberColumn(format="%.4f"),
                    "Selection score": st.column_config.ProgressColumn(
                        "Selection score", min_value=0.0, max_value=1.0, format="%.4f"
                    ),
                },
            )
        with s_right:
            fig = px.bar(
                rank_df.sort_values("Selection score"), x="Selection score", y="Model",
                orientation="h", color="Model", color_discrete_map=MODEL_COLORS,
                text="Selection score", title="(Accuracy + Precision) / 2",
            )
            fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig.update_xaxes(range=[0, 0.8])
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_chart(fig, 280), use_container_width=True)

        st.markdown(
            f'<div class="insight"><b>Kesimpulan:</b> {best_name} memperoleh skor seleksi '
            f'{selection[best_name]:.4f}, tertinggi di antara ketiga model, sehingga dipakai pada '
            f'halaman prediksi.</div>',
            unsafe_allow_html=True,
        )

        section("Catatan dan keterbatasan")
        n_neg, n_pos = CONFUSION_MATRICES[best_name].sum(axis=1)
        st.markdown(
            f"- **Performa masih moderat.** Akurasi sekitar {best['Accuracy']:.0%} dan recall sekitar "
            f"{best['Recall']:.0%}, jadi model belum cukup andal sebagai penentu tunggal kelayakan air.\n"
            f"- **Kelas tidak seimbang.** Data uji berisi {n_neg} sampel tidak layak dan {n_pos} sampel layak, "
            f"sehingga akurasi saja kurang informatif; perhatikan juga precision, recall, dan PR-AUC.\n"
            f"- **Metrik lain bisa menghasilkan urutan berbeda.** CatBoost unggul pada F1-score, ROC-AUC, "
            f"dan PR-AUC, sedangkan SVM memiliki recall tertinggi. Pemilihan Random Forest mengikuti "
            f"kriteria Accuracy–Precision yang ditetapkan di notebook."
        )

# --------------------------- PREDICTION -----------------------
elif page == "Water Prediction":
    page_header(
        "INTERACTIVE PREDICTION", "Check a water sample.",
        "Masukkan sembilan parameter kualitas air untuk memperoleh prediksi dari pipeline Random Forest yang disimpan di folder model.",
    )
    model, model_error = get_model()
    if model is None:
        st.error(model_error)
        st.info("Pastikan file model tersedia dan versi dependensi sesuai requirements.txt.")
    elif df is None:
        show_dataset_error()
    else:
        model_features = list(getattr(model, "feature_names_in_", []))
        if len(model_features) != len(FEATURES) or set(model_features) != set(FEATURES):
            st.error(
                "Urutan/nama fitur model tidak sesuai dengan fitur yang diharapkan. "
                f"Fitur model: {model_features}"
            )
        else:
            defaults = get_feature_defaults(df)
            feat_stats = df[FEATURES].agg(["min", "max", "mean", "std"])

            # Nilai awal input (hanya sekali per sesi).
            for name in FEATURES:
                st.session_state.setdefault(f"in_{name}", defaults[name])
                st.session_state.setdefault(f"measured_{name}", True)
            st.session_state.setdefault("pred_history", [])

            form_col, result_col = st.columns([1.25, 1], gap="large")

            # ------------------ KOLOM KIRI: INPUT ------------------
            with form_col:
                section("Input sampel", "Isi manual, atau mulai dari nilai contoh lalu ubah sesuai hasil pengukuran.")
                p1, p2 = st.columns([2, 1])
                with p1:
                    st.selectbox(
                        "Nilai contoh",
                        ["Median dataset", "Rata-rata sampel layak", "Rata-rata sampel tidak layak"],
                        key="preset_choice",
                    )
                with p2:
                    st.write("")
                    st.write("")
                    st.button("Terapkan", on_click=apply_preset, args=(df,), use_container_width=True)

                with st.form("water_prediction_form"):
                    input_values = {}
                    for group_title, group_features in FEATURE_GROUPS.items():
                        st.markdown(f'<div class="group-title">{group_title}</div>', unsafe_allow_html=True)
                        cols = st.columns(len(group_features) if len(group_features) <= 3 else 2)
                        for idx, name in enumerate(group_features):
                            with cols[idx % len(cols)]:
                                entered = st.number_input(
                                    f"{name} ({FEATURE_UNITS[name]})",
                                    key=f"in_{name}",
                                    step=100.0 if name == "Solids" else 0.1,
                                    format="%.4f",
                                    help=(
                                        f"Rentang pada dataset: {feat_stats.loc['min', name]:.2f} – "
                                        f"{feat_stats.loc['max', name]:.2f} · Median: {defaults[name]:.4f}"
                                    ),
                                )
                                measured = st.checkbox("Terukur", key=f"measured_{name}")
                                input_values[name] = entered if measured else np.nan
                        st.write("")
                    submitted = st.form_submit_button("🔍 Prediksi potabilitas air", use_container_width=True)
                st.caption(
                    "Hapus centang **Terukur** untuk parameter yang belum diukur; nilainya akan diisi "
                    "median oleh SimpleImputer di dalam pipeline model."
                )

            # ------------------ PROSES PREDIKSI ------------------
            if submitted:
                input_frame = pd.DataFrame(
                    [[input_values[name] for name in model_features]], columns=model_features,
                )
                values = input_frame.to_numpy(dtype=float)
                if np.isinf(values).any() or np.isnan(values).all():
                    st.session_state.pop("last_result", None)
                    with result_col:
                        st.error("Masukkan minimal satu parameter terukur dan hindari nilai tak hingga.")
                else:
                    try:
                        prediction = int(model.predict(input_frame)[0])
                        if prediction not in (0, 1):
                            raise ValueError(f"Label prediksi tidak dikenal: {prediction}")
                        probability = None
                        if hasattr(model, "predict_proba"):
                            classes = list(model.classes_)
                            if 1 in classes:
                                probability = float(model.predict_proba(input_frame)[0][classes.index(1)])
                        st.session_state["last_result"] = {
                            "prediction": prediction,
                            "probability": probability,
                            "input": input_frame,
                        }
                        st.session_state["pred_history"].append(
                            {
                                "No": len(st.session_state["pred_history"]) + 1,
                                "Hasil": "Layak" if prediction == 1 else "Tidak layak",
                                "Prob. layak": probability,
                                **{n: input_frame.iloc[0][n] for n in FEATURES},
                            }
                        )
                    except Exception as exc:
                        st.session_state.pop("last_result", None)
                        with result_col:
                            st.error(f"Prediksi gagal dijalankan: {exc}")
                            st.caption(
                                f"Versi scikit-learn saat ini: {sklearn_version}. "
                                "Jika error berkaitan dengan atribut pipeline/imputer, instal versi yang dipin pada requirements.txt."
                            )

            # ------------------ KOLOM KANAN: HASIL ------------------
            with result_col:
                section("Hasil prediksi")
                result = st.session_state.get("last_result")
                if result is None:
                    st.markdown(
                        '<div class="placeholder-card"><div class="big">💧</div>'
                        '<p style="margin:10px 0 0;"><b>Belum ada prediksi</b><br>'
                        'Isi parameter di sebelah kiri lalu tekan tombol prediksi.</p></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    pred = result["prediction"]
                    prob = result["probability"]
                    inp = result["input"]
                    if pred == 1:
                        st.markdown(
                            '<div class="result-card good"><span class="pill">PREDICTED CLASS 1</span>'
                            '<div class="result-title">✅ Layak minum</div>'
                            '<p class="result-sub">Model mengklasifikasikan sampel ini ke kelas potabilitas 1.</p></div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            '<div class="result-card bad"><span class="pill">PREDICTED CLASS 0</span>'
                            '<div class="result-title">⚠️ Tidak layak minum</div>'
                            '<p class="result-sub">Model mengklasifikasikan sampel ini ke kelas potabilitas 0.</p></div>',
                            unsafe_allow_html=True,
                        )

                    if prob is not None:
                        gauge = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=prob * 100,
                            number=dict(suffix="%", font=dict(color=BLUE, size=38)),
                            title=dict(text="Probabilitas kelas 1 (Layak)", font=dict(size=14, color=MUTED)),
                            gauge=dict(
                                axis=dict(range=[0, 100], tickwidth=1),
                                bar=dict(color=BLUE, thickness=0.28),
                                bgcolor="white",
                                steps=[
                                    dict(range=[0, 50], color=PALE_PINK),
                                    dict(range=[50, 100], color=PALE_BLUE),
                                ],
                                threshold=dict(line=dict(color=PINK, width=4), thickness=0.8, value=50),
                            ),
                        ))
                        gauge.update_layout(
                            height=250, margin=dict(l=20, r=20, t=50, b=10),
                            paper_bgcolor="white", font=dict(family="DM Sans"),
                        )
                        st.plotly_chart(gauge, use_container_width=True)

                    n_missing = int(inp.isna().sum(axis=1).iloc[0])
                    if n_missing:
                        st.info(f"{n_missing} parameter tidak terukur dan diisi median oleh pipeline.")

                    out_of_range = [
                        n for n in FEATURES
                        if pd.notna(inp.iloc[0][n])
                        and not (feat_stats.loc["min", n] <= inp.iloc[0][n] <= feat_stats.loc["max", n])
                    ]
                    if out_of_range:
                        st.warning(
                            "Di luar rentang data latih/dataset: " + ", ".join(out_of_range)
                            + ". Prediksi pada nilai ekstrem kurang dapat diandalkan."
                        )

            # ------------------ DETAIL DI BAWAH ------------------
            result = st.session_state.get("last_result")
            if result is not None:
                inp = result["input"]
                section("Posisi input terhadap dataset", "Z-score = jarak nilai input dari rata-rata dataset dalam satuan simpangan baku.")
                z_rows = []
                for n in FEATURES:
                    v = inp.iloc[0][n]
                    if pd.notna(v):
                        z_rows.append({"Feature": n, "Z-score": (v - feat_stats.loc["mean", n]) / feat_stats.loc["std", n]})
                if z_rows:
                    z_df = pd.DataFrame(z_rows)
                    z_df["Arah"] = np.where(z_df["Z-score"] >= 0, "Di atas rata-rata", "Di bawah rata-rata")
                    fig = px.bar(
                        z_df, x="Z-score", y="Feature", orientation="h", color="Arah",
                        color_discrete_map={"Di atas rata-rata": BLUE, "Di bawah rata-rata": PINK},
                        title="Z-score parameter input",
                    )
                    st.plotly_chart(style_chart(fig, 360), use_container_width=True)

                with st.expander("Lihat kembali input yang digunakan"):
                    st.dataframe(inp, use_container_width=True, hide_index=True)

            history = st.session_state["pred_history"]
            if history:
                with st.expander(f"Riwayat prediksi sesi ini ({len(history)})"):
                    st.dataframe(
                        pd.DataFrame(history), use_container_width=True, hide_index=True,
                        column_config={
                            "Prob. layak": st.column_config.ProgressColumn(
                                "Prob. layak", min_value=0.0, max_value=1.0, format="%.2f"
                            )
                        },
                    )
                    if st.button("Hapus riwayat"):
                        st.session_state["pred_history"] = []
                        st.session_state.pop("last_result", None)
                        st.rerun()

            st.caption(
                "Hasil ini merupakan prediksi model machine learning, bukan sertifikasi keamanan air. "
                "Kelayakan konsumsi perlu dikonfirmasi melalui pengujian laboratorium sesuai standar yang berlaku."
            )

# ----------------------------- FOOTER -------------------------
st.markdown(
    f'<div style="text-align:center;padding:28px 0 12px;color:{MUTED};font-size:11px;">'
    f'WATER PREDICTION DASHBOARD<br>'
    f'<span style="color:{BLUE};font-weight:700;">CAPSTONE PROJECT · DATA SCIENCE & GENERATIVE AI</span>'
    f'</div>',
    unsafe_allow_html=True,
)