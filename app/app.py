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
# AquaInsight | Water Prediction Dashboard
# One-file Streamlit app. Run from any working directory:
#   streamlit run <project-root>/app/app.py
# ============================================================

st.set_page_config(
    page_title="AquaInsight | Water Prediction",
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
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]
TARGET = "Potability"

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
        height=height, margin=dict(l=12, r=12, t=48, b=12),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="DM Sans", color=TEXT, size=12),
        title=dict(font=dict(size=15, color=BLUE), x=0.02),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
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

# ---------------------------- SIDEBAR -------------------------
with st.sidebar:
    st.markdown('<div class="brand-mark">💧</div>', unsafe_allow_html=True)
    st.markdown("## AquaInsight")
    st.markdown('<div class="sidebar-caption">Water Prediction Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        [
            "Home / Overview",
            "Data Overview",
            "Exploratory Data Analysis",
            "Model Performance",
            "Water Prediction",
            "About Project",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**PROJECT DATA**")
    st.caption("water_potability.csv" if df is not None else "Dataset tidak tersedia")
    st.caption("Random Forest · 300 trees")
    st.markdown("---")
    st.markdown('<div class="sidebar-caption">AQUAINSIGHT · CAPSTONE PROJECT</div>', unsafe_allow_html=True)

# --------------------------- HOME -----------------------------
if page == "Home / Overview":
    page_header(
        "WATER QUALITY · DATA INTELLIGENCE",
        "Understand water quality, at a glance.",
        "Dashboard untuk melihat karakteristik dataset, memahami evaluasi machine learning, dan memprediksi potabilitas air menggunakan model Random Forest hasil eksperimen notebook.",
    )
    if df is None:
        show_dataset_error()
    else:
        missing = int(df.isna().sum().sum())
        rows, cols = df.shape
        target_counts = df[TARGET].value_counts().sort_index()
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Total Samples", f"{rows:,}", "Jumlah observasi")
        with c2: metric_card("Input Features", f"{len(FEATURES)}", "Fitur model")
        with c3: metric_card("Missing Values", f"{missing:,}", "Nilai kosong sebelum imputasi")
        with c4: metric_card("Best Model", "Random Forest", "Accuracy + Precision tertinggi")

        section("Project snapshot", "Ringkasan dataset yang menjadi dasar pengembangan model.")
        left, right = st.columns([1.45, 1])
        with left:
            st.dataframe(df.head(8), use_container_width=True, hide_index=True)
        with right:
            st.markdown(
                '<div class="content-card"><span class="pill">MODEL TERPILIH</span>'
                '<h3 style="color:#092D8C;margin:12px 0 4px;">Random Forest</h3>'
                '<p style="color:#64748B;font-size:13px;">Pipeline median imputation → SMOTE → Random Forest (300 estimators).</p>'
                '<hr style="border:0;border-top:1px solid #E5EAF4;">'
                '<b>Accuracy</b><h2 style="color:#092D8C;margin:2px 0 10px;">65.55%</h2>'
                '<b>Precision</b><h2 style="color:#092D8C;margin:2px 0 0;">56.58%</h2></div>',
                unsafe_allow_html=True,
            )
        section("Potability distribution", "Distribusi kelas target pada dataset.")
        dist = target_counts.rename(index={0: "Tidak layak (0)", 1: "Layak (1)"}).rename_axis("Class").reset_index(name="Samples")
        fig = px.pie(
            dist, names="Class", values="Samples", hole=.62,
            color="Class", color_discrete_map={"Tidak layak (0)": BLUE, "Layak (1)": PINK},
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_chart(fig, 320), use_container_width=True)
        st.markdown(
            '<div class="insight">Catatan: Missing values pada fitur ditangani oleh SimpleImputer median di dalam pipeline model. Dashboard tidak menjalankan ulang preprocessing, EDA, maupun training.</div>',
            unsafe_allow_html=True,
        )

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
    metric_choice = st.selectbox(
        "Pilih metrik untuk visualisasi perbandingan",
        ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"],
        index=0,
    )
    plot_df = MODEL_METRICS.reset_index().melt(
        id_vars="Model", var_name="Metric", value_name="Score"
    )
    plot_df = plot_df[plot_df["Metric"] == metric_choice]
    fig = px.bar(
        plot_df, x="Model", y="Score", color="Model", text="Score",
        color_discrete_map={"Random Forest": BLUE, "SVM": "#9AA9C7", "CatBoost": PINK},
        title=f"{metric_choice} comparison",
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(style_chart(fig, 350), use_container_width=True)

    section("Complete evaluation metrics", "Angka berikut diambil dari output results_df pada notebook.")
    display_metrics = MODEL_METRICS.copy().apply(lambda column: column.map(lambda value: f"{value:.4f}"))
    st.dataframe(display_metrics, use_container_width=True)

    section("Confusion matrix", "Baris menunjukkan label aktual; kolom menunjukkan label prediksi.")
    selected_model = st.selectbox("Pilih model", list(CONFUSION_MATRICES.keys()), index=0)
    cm = CONFUSION_MATRICES[selected_model]
    cm_df = pd.DataFrame(
        cm,
        index=["Aktual: Tidak layak (0)", "Aktual: Layak (1)"],
        columns=["Prediksi: Tidak layak (0)", "Prediksi: Layak (1)"],
    )
    fig = px.imshow(
        cm_df, text_auto=True, aspect="auto",
        color_continuous_scale=[[0, WHITE], [1, BLUE]],
        title=f"Confusion matrix — {selected_model}",
    )
    fig.update_coloraxes(showscale=False)
    st.plotly_chart(style_chart(fig, 350), use_container_width=True)
    st.dataframe(cm_df, use_container_width=True)

    section("Why Random Forest was selected")
    rf = MODEL_METRICS.loc["Random Forest"]
    st.markdown(
        f'<div class="insight"><b>Selection method from notebook:</b> '
        f'(Accuracy + Precision) / 2. Random Forest obtains Accuracy '
        f'{rf["Accuracy"]:.4f} and Precision {rf["Precision"]:.4f}, producing '
        f'a selection score of {(rf["Accuracy"] + rf["Precision"]) / 2:.4f}. '
        f'It is therefore the selected model used by the prediction page.</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "CatBoost memiliki F1-score, ROC-AUC, dan PR-AUC lebih tinggi pada hasil ini. "
        "Namun pemilihan model di notebook secara eksplisit menggunakan rata-rata Accuracy dan Precision."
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
            st.markdown(
                '<div class="insight">Nilai awal setiap input menggunakan median kolom pada dataset. '
                'Anda dapat menggantinya sesuai hasil pengukuran sampel. Hapus centang parameter yang belum diukur '
                'karena pipeline model memiliki SimpleImputer median.</div>',
                unsafe_allow_html=True,
            )
            with st.form("water_prediction_form"):
                st.markdown("**Water quality parameters**")
                input_values = {}
                columns = st.columns(3)
                for index, feature_name in enumerate(FEATURES):
                    with columns[index % 3]:
                        measured = st.checkbox(f"{feature_name} tersedia", value=True, key=f"measured_{feature_name}")
                        entered_value = st.number_input(
                            feature_name,
                            value=defaults[feature_name],
                            step=0.1 if feature_name != "Solids" else 100.0,
                            format="%.4f",
                            help=f"Median dataset: {defaults[feature_name]:.4f}",
                        )
                        input_values[feature_name] = entered_value if measured else np.nan
                submitted = st.form_submit_button("Predict water potability", use_container_width=True)

            if submitted:
                input_frame = pd.DataFrame(
                    [[input_values[name] for name in model_features]],
                    columns=model_features,
                )
                values = input_frame.to_numpy(dtype=float)
                if np.isinf(values).any() or np.isnan(values).all():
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

                        st.markdown("---")
                        if prediction == 1:
                            st.success("Prediksi model: AIR LAYAK MINUM (Potability = 1)")
                            st.markdown(
                                '<div class="content-card"><span class="pill">PREDICTED CLASS 1</span>'
                                '<h2 style="color:#092D8C;margin:10px 0 4px;">Layak minum</h2>'
                                '<p style="color:#64748B;margin:0;">Model mengklasifikasikan sampel ini ke kelas potabilitas 1.</p></div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.warning("Prediksi model: AIR TIDAK LAYAK MINUM (Potability = 0)")
                            st.markdown(
                                '<div class="content-card"><span class="pill">PREDICTED CLASS 0</span>'
                                '<h2 style="color:#092D8C;margin:10px 0 4px;">Tidak layak minum</h2>'
                                '<p style="color:#64748B;margin:0;">Model mengklasifikasikan sampel ini ke kelas potabilitas 0.</p></div>',
                                unsafe_allow_html=True,
                            )
                        if probability is not None:
                            st.metric("Probability for class 1 (Layak)", f"{probability:.2%}")
                            st.progress(min(max(probability, 0.0), 1.0))
                        st.caption(
                            "Hasil ini merupakan prediksi model machine learning, bukan sertifikasi keamanan air. "
                            "Kelayakan konsumsi perlu dikonfirmasi melalui pengujian laboratorium sesuai standar yang berlaku."
                        )
                        with st.expander("Lihat kembali input yang digunakan"):
                            st.dataframe(input_frame, use_container_width=True, hide_index=True)
                    except Exception as exc:
                        st.error(f"Prediksi gagal dijalankan: {exc}")
                        st.caption(
                            f"Versi scikit-learn saat ini: {sklearn_version}. "
                            "Jika error berkaitan dengan atribut pipeline/imputer, instal versi yang dipin pada requirements.txt."
                        )

# --------------------------- ABOUT ----------------------------
elif page == "About Project":
    page_header(
        "ABOUT THE PROJECT", "Water Prediction · Capstone Project",
        "Ringkasan tujuan, pendekatan pemodelan, dan teknologi yang digunakan dalam project.",
    )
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

# ----------------------------- FOOTER -------------------------
st.markdown(
    f'<div style="text-align:center;padding:28px 0 12px;color:{MUTED};font-size:11px;">'
    f'AQUAINSIGHT · WATER PREDICTION DASHBOARD<br>'
    f'<span style="color:{BLUE};font-weight:700;">CAPSTONE PROJECT · DATA SCIENCE & GENERATIVE AI</span>'
    f'</div>',
    unsafe_allow_html=True,
)
