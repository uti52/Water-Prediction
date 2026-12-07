# ============================================================
# WATER PREDICTION DASHBOARD — ANGGOTA 1
# Single-file Streamlit application: Home, Data Overview, EDA
# Palette: Deep Blue #092D8C | White #FFFFFF | Pink #FB8FCA
# Run: streamlit run app.py
# ============================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# --------------------------- CONFIG ---------------------------
st.set_page_config(
    page_title="AquaInsight | Water Prediction",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

BLUE = "#092D8C"
PINK = "#FB8FCA"
WHITE = "#FFFFFF"
PALE_BLUE = "#EEF3FF"
PALE_PINK = "#FFF0F8"
TEXT = "#172554"
MUTED = "#64748B"
BORDER = "#E5EAF4"

# ---------------------------- STYLE ---------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {{
        --blue: {BLUE};
        --pink: {PINK};
        --white: {WHITE};
    }}
    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
        color: {TEXT};
    }}
    .stApp {{ background: #F7F9FE; }}
    [data-testid="stHeader"] {{ background: rgba(247,249,254,0.88); }}
    [data-testid="stSidebar"] {{
        background: {BLUE};
        border-right: 0;
    }}
    [data-testid="stSidebar"] * {{ color: white !important; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        padding: 10px 12px;
        border-radius: 10px;
        margin-bottom: 4px;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
        background: rgba(255,255,255,0.12);
    }}
    [data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.22); }}
    .brand-mark {{
        width: 48px; height: 48px; border-radius: 15px;
        background: {PINK}; color: {BLUE};
        display: flex; align-items: center; justify-content: center;
        font-size: 25px; font-weight: 800; margin-bottom: 12px;
    }}
    .sidebar-caption {{
        color: rgba(255,255,255,.72) !important;
        font-size: 12px; letter-spacing: 1.6px; text-transform: uppercase;
    }}
    .hero {{
        background: linear-gradient(115deg, {BLUE} 0%, #1746B8 72%, #315ED0 100%);
        border-radius: 22px; padding: 30px 34px; color: white;
        position: relative; overflow: hidden; margin-bottom: 22px;
        box-shadow: 0 14px 35px rgba(9,45,140,.16);
    }}
    .hero:after {{
        content: ""; position: absolute; width: 230px; height: 230px;
        border-radius: 50%; right: -55px; top: -100px;
        border: 35px solid rgba(251,143,202,.28);
    }}
    .hero-kicker {{
        color: #FFD7EC; font-size: 12px; font-weight: 700;
        letter-spacing: 2px; text-transform: uppercase;
    }}
    .hero h1 {{
        color: white; font-family: 'Manrope', sans-serif;
        font-size: clamp(27px, 3vw, 40px); line-height: 1.15;
        margin: 10px 0 9px; font-weight: 800;
    }}
    .hero p {{ color: rgba(255,255,255,.84); max-width: 690px; margin: 0; }}
    .section-heading {{
        font-family: 'Manrope', sans-serif; font-weight: 800;
        font-size: 22px; color: {BLUE}; margin: 10px 0 4px;
    }}
    .section-sub {{ color: {MUTED}; font-size: 13px; margin-bottom: 16px; }}
    .metric-card {{
        background: white; border: 1px solid {BORDER}; border-radius: 17px;
        padding: 18px 19px; min-height: 118px;
        box-shadow: 0 5px 18px rgba(25,48,100,.035);
    }}
    .metric-label {{
        color: {MUTED}; font-size: 12px; font-weight: 700;
        letter-spacing: .7px; text-transform: uppercase;
    }}
    .metric-value {{
        color: {BLUE}; font-family: 'Manrope', sans-serif;
        font-size: 29px; font-weight: 800; margin-top: 8px;
    }}
    .metric-note {{ color: {MUTED}; font-size: 11px; margin-top: 2px; }}
    .content-card {{
        background: white; border: 1px solid {BORDER};
        border-radius: 17px; padding: 20px;
        box-shadow: 0 5px 18px rgba(25,48,100,.035);
    }}
    .pill {{
        display: inline-block; background: {PALE_PINK}; color: {BLUE};
        border: 1px solid #F8C5E1; border-radius: 100px;
        padding: 5px 11px; font-size: 11px; font-weight: 700;
    }}
    .insight {{
        background: {PALE_BLUE}; border-left: 4px solid {PINK};
        border-radius: 10px; padding: 13px 15px; margin: 8px 0;
        color: {TEXT}; font-size: 13px;
    }}
    .small-muted {{ color: {MUTED}; font-size: 12px; }}
    div[data-testid="stDataFrame"] {{
        border: 1px solid {BORDER}; border-radius: 12px; overflow: hidden;
    }}
    .stButton > button {{
        background: {BLUE}; color: white; border: 0; border-radius: 10px;
        padding: 9px 18px; font-weight: 700;
    }}
    .stButton > button:hover {{ background: #1746B8; color: white; }}
    footer {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- DATA LOADING -----------------------
@st.cache_data(show_spinner=False)
def read_csv_file(file_bytes=None, file_name=None):
    if file_bytes is not None:
        from io import BytesIO
        return pd.read_csv(BytesIO(file_bytes))
    return None

def locate_dataset():
    """Try common CSV locations relative to app.py."""
    root = Path(__file__).resolve().parent
    candidates = [
        root / "dataset",
        root / "data",
        root,
    ]
    files = []
    for folder in candidates:
        if folder.exists():
            files.extend(folder.glob("*.csv"))
    # Remove duplicates while preserving order.
    unique = list(dict.fromkeys(files))
    return unique

def load_default_dataset():
    files = locate_dataset()
    if not files:
        return None, None
    # Prefer a cleaned/processed dataset if present; otherwise first CSV.
    preferred = [
        f for f in files
        if any(k in f.name.lower() for k in ["clean", "processed", "preprocess"])
    ]
    chosen = preferred[0] if preferred else files[0]
    try:
        return pd.read_csv(chosen), chosen.name
    except Exception as exc:
        st.error(f"Dataset tidak dapat dibaca: {exc}")
        return None, None

def detect_target(df):
    candidates = [
        "potability", "target", "label", "water_quality",
        "water quality", "quality", "class", "status"
    ]
    normalized = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    # A binary column is a reasonable fallback target candidate.
    for col in df.columns:
        vals = df[col].dropna().unique()
        if len(vals) == 2:
            return col
    return None

def numeric_columns(df):
    return df.select_dtypes(include=np.number).columns.tolist()

# Load from repository; if not found, allow upload.
data, data_source = load_default_dataset()
with st.sidebar:
    st.markdown('<div class="brand-mark">💧</div>', unsafe_allow_html=True)
    st.markdown("## AquaInsight")
    st.markdown('<div class="sidebar-caption">Water Prediction Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Home / Overview", "Data Overview", "Exploratory Data Analysis"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**DATA SOURCE**")
    if data is not None:
        st.caption(f"Loaded: {data_source}")
    else:
        st.caption("Belum ada dataset CSV yang ditemukan.")
    uploaded = st.file_uploader("Upload dataset CSV", type=["csv"], label_visibility="collapsed")

if uploaded is not None:
    try:
        data = read_csv_file(uploaded.getvalue(), uploaded.name)
        data_source = uploaded.name
    except Exception as exc:
        st.error(f"Gagal membaca file: {exc}")
        data = None

# ------------------------- SHARED HELPERS ---------------------
def page_header(kicker, title, description):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">{kicker}</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def chart_layout(fig, height=330):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=48, b=12),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="DM Sans", color=TEXT, size=12),
        title=dict(font=dict(size=15, color=BLUE), x=0.02),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="#EDF1F7", zeroline=False)
    return fig

def show_no_data():
    st.info("Dataset belum tersedia. Letakkan file CSV di folder `dataset/` atau upload melalui sidebar.")
    st.code("Water-Prediction/\\n├── app.py\\n└── dataset/\\n    └── nama_dataset.csv", language="text")

# ----------------------------- HOME ---------------------------
if page == "Home / Overview":
    page_header(
        "WATER QUALITY • DATA INTELLIGENCE",
        "Understand water quality, at a glance.",
        "Dashboard untuk mengeksplorasi karakteristik dataset kualitas air dan melihat ringkasan data sebelum proses prediksi.",
    )

    if data is None:
        show_no_data()
    else:
        df = data.copy()
        target = detect_target(df)
        nums = numeric_columns(df)
        rows, cols = df.shape
        missing = int(df.isna().sum().sum())
        duplicates = int(df.duplicated().sum())

        m1, m2, m3, m4 = st.columns(4)
        with m1: metric_card("Total Samples", f"{rows:,}", "Jumlah baris data")
        with m2: metric_card("Total Features", f"{cols:,}", "Jumlah seluruh kolom")
        with m3: metric_card("Missing Values", f"{missing:,}", "Nilai kosong pada dataset")
        with m4: metric_card("Duplicate Rows", f"{duplicates:,}", "Baris duplikat")

        st.markdown('<div class="section-heading">Dataset snapshot</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Cuplikan data yang digunakan dalam proyek Water Prediction.</div>', unsafe_allow_html=True)
        left, right = st.columns([1.55, 1])
        with left:
            st.dataframe(df.head(8), use_container_width=True, height=300)
        with right:
            st.markdown('<div class="content-card">', unsafe_allow_html=True)
            st.markdown("**Dataset information**")
            st.markdown(f'<span class="pill">{data_source or "Uploaded CSV"}</span>', unsafe_allow_html=True)
            st.write(f"**Rows:** {rows:,}")
            st.write(f"**Columns:** {cols:,}")
            st.write(f"**Numeric features:** {len(nums)}")
            st.write(f"**Target detected:** {target if target else 'Not detected'}")
            st.write(f"**Memory usage:** {df.memory_usage(deep=True).sum()/1024:.1f} KB")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-heading">Target distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Distribusi kelas target apabila kolom target berhasil dikenali.</div>', unsafe_allow_html=True)
        if target:
            counts = df[target].astype(str).value_counts(dropna=False).reset_index()
            counts.columns = ["Class", "Count"]
            fig = px.pie(
                counts, names="Class", values="Count", hole=.62,
                color_discrete_sequence=[BLUE, PINK, "#8EA8F0", "#F7C6E2"],
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(chart_layout(fig, 310), use_container_width=True)
        else:
            st.info("Kolom target belum terdeteksi otomatis. Distribusi target dapat dilihat pada halaman EDA dengan memilih kolom yang sesuai.")

        st.markdown('<div class="insight">💡 <b>Catatan:</b> Halaman ini menampilkan ringkasan dataset. Proses preprocessing, EDA mendalam, dan pemilihan model tetap mengacu pada hasil notebook proyek.</div>', unsafe_allow_html=True)

# ------------------------- DATA OVERVIEW -----------------------
elif page == "Data Overview":
    page_header(
        "DATA EXPLORER",
        "Get to know your dataset.",
        "Lihat struktur, tipe data, statistik deskriptif, missing values, duplikasi, dan sampel data dalam satu tempat.",
    )
    if data is None:
        show_no_data()
    else:
        df = data.copy()
        rows, cols = df.shape
        numeric = numeric_columns(df)
        categorical = df.select_dtypes(exclude=np.number).columns.tolist()

        a, b, c = st.columns(3)
        with a: metric_card("Observations", f"{rows:,}", "Total record")
        with b: metric_card("Numeric Columns", f"{len(numeric)}", "Kolom numerik")
        with c: metric_card("Categorical Columns", f"{len(categorical)}", "Kolom non-numerik")

        tab1, tab2, tab3, tab4 = st.tabs(["Data Preview", "Data Types", "Descriptive Statistics", "Data Quality"])
        with tab1:
            st.markdown("**Dataset preview**")
            st.dataframe(df, use_container_width=True, height=420)
            st.download_button(
                "Download dataset CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="water_dataset_preview.csv",
                mime="text/csv",
            )
        with tab2:
            type_df = pd.DataFrame({
                "Column": df.columns,
                "Data Type": [str(x) for x in df.dtypes],
                "Non-null Count": [int(df[c].notna().sum()) for c in df.columns],
                "Missing": [int(df[c].isna().sum()) for c in df.columns],
                "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            })
            st.dataframe(type_df, use_container_width=True, hide_index=True)
        with tab3:
            if numeric:
                st.dataframe(df[numeric].describe().T, use_container_width=True)
            else:
                st.info("Tidak ditemukan kolom numerik.")
            if categorical:
                st.markdown("**Categorical summary**")
                st.dataframe(df[categorical].describe().T, use_container_width=True)
        with tab4:
            quality = pd.DataFrame({
                "Column": df.columns,
                "Missing Values": [int(df[c].isna().sum()) for c in df.columns],
                "Missing (%)": [round(df[c].isna().mean()*100, 2) for c in df.columns],
                "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }).sort_values("Missing (%)", ascending=False)
            q1, q2 = st.columns(2)
            with q1:
                metric_card("Missing Values", f"{int(df.isna().sum().sum()):,}", "Total nilai kosong")
            with q2:
                metric_card("Duplicate Rows", f"{int(df.duplicated().sum()):,}", "Total baris duplikat")
            st.dataframe(quality, use_container_width=True, hide_index=True)
            missing_df = quality[quality["Missing Values"] > 0]
            if not missing_df.empty:
                fig = px.bar(
                    missing_df, x="Column", y="Missing (%)",
                    color_discrete_sequence=[PINK], text="Missing (%)",
                )
                fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                st.plotly_chart(chart_layout(fig, 300), use_container_width=True)
            else:
                st.success("Tidak terdapat missing values pada dataset yang sedang ditampilkan.")

# ------------------------------- EDA --------------------------
elif page == "Exploratory Data Analysis":
    page_header(
        "EXPLORE THE PATTERNS",
        "Explore the data behind the prediction.",
        "Visualisasi interaktif untuk memahami distribusi fitur, hubungan antarvariabel, korelasi, dan distribusi target.",
    )
    if data is None:
        show_no_data()
    else:
        df = data.copy()
        nums = numeric_columns(df)
        target_guess = detect_target(df)

        if not nums:
            st.warning("EDA numerik membutuhkan minimal satu kolom numerik.")
        else:
            target_options = ["(No target)"] + df.columns.tolist()
            default_target_index = target_options.index(target_guess) if target_guess in target_options else 0
            target = st.selectbox("Pilih kolom target (opsional)", target_options, index=default_target_index)
            target_col = None if target == "(No target)" else target

            st.markdown('<div class="section-heading">Feature distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Pilih fitur numerik untuk melihat pola distribusinya.</div>', unsafe_allow_html=True)
            selected_feature = st.selectbox("Pilih fitur", nums, key="distribution_feature")
            clean_series = df[selected_feature].dropna()
            c1, c2 = st.columns([1.35, 1])
            with c1:
                fig = px.histogram(
                    df, x=selected_feature, marginal="box", nbins=30,
                    color_discrete_sequence=[BLUE],
                    title=f"Distribution of {selected_feature}",
                )
                fig.update_traces(marker_line_width=0)
                st.plotly_chart(chart_layout(fig, 360), use_container_width=True)
            with c2:
                st.markdown('<div class="content-card">', unsafe_allow_html=True)
                st.markdown("**Statistical summary**")
                if len(clean_series):
                    stat_values = [
                        ("Mean", clean_series.mean()),
                        ("Median", clean_series.median()),
                        ("Std. deviation", clean_series.std()),
                        ("Minimum", clean_series.min()),
                        ("Maximum", clean_series.max()),
                    ]
                    for label, value in stat_values:
                        st.write(f"**{label}:** {value:,.3f}" if pd.notna(value) else f"**{label}:** —")
                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="section-heading">Feature comparison</div>', unsafe_allow_html=True)
            box_feature = st.selectbox("Pilih fitur untuk boxplot", nums, key="box_feature")
            if target_col and df[target_col].nunique(dropna=True) <= 12:
                fig = px.box(
                    df, x=target_col, y=box_feature, color=target_col,
                    color_discrete_sequence=[BLUE, PINK, "#8EA8F0", "#F2B7D8"],
                    title=f"{box_feature} by {target_col}",
                )
            else:
                fig = px.box(df, y=box_feature, color_discrete_sequence=[PINK], title=f"Boxplot of {box_feature}")
            st.plotly_chart(chart_layout(fig, 340), use_container_width=True)

            st.markdown('<div class="section-heading">Correlation analysis</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Korelasi Pearson antarfitur numerik. Nilai mendekati 1 atau -1 menunjukkan hubungan linear yang lebih kuat.</div>', unsafe_allow_html=True)
            corr = df[nums].corr(numeric_only=True)
            fig = px.imshow(
                corr, text_auto=".2f", aspect="auto",
                color_continuous_scale=[[0, PINK], [0.5, WHITE], [1, BLUE]],
                zmin=-1, zmax=1, title="Feature correlation heatmap",
            )
            st.plotly_chart(chart_layout(fig, max(380, 32*len(nums))), use_container_width=True)

            if len(nums) >= 2:
                st.markdown('<div class="section-heading">Relationship explorer</div>', unsafe_allow_html=True)
                r1, r2 = st.columns(2)
                with r1:
                    x_feature = st.selectbox("X-axis", nums, index=0, key="scatter_x")
                with r2:
                    y_feature = st.selectbox("Y-axis", nums, index=1 if len(nums) > 1 else 0, key="scatter_y")
                color_by = target_col if target_col and df[target_col].nunique(dropna=True) <= 12 else None
                fig = px.scatter(
                    df, x=x_feature, y=y_feature, color=color_by,
                    opacity=.68, color_discrete_sequence=[BLUE, PINK, "#8EA8F0"],
                    title=f"{y_feature} vs {x_feature}",
                )
                st.plotly_chart(chart_layout(fig, 390), use_container_width=True)

            st.markdown('<div class="insight">📌 <b>Interpretasi:</b> Gunakan grafik ini untuk mengamati pola dan kemungkinan hubungan antarfitur. Kesimpulan analisis final tetap mengikuti interpretasi yang sudah dicatat pada notebook proyek.</div>', unsafe_allow_html=True)

# ---------------------------- FOOTER --------------------------
st.markdown(
    f"""
    <div style="text-align:center; padding:28px 0 12px; color:{MUTED}; font-size:11px;">
        AQUAINSIGHT · WATER PREDICTION DASHBOARD<br>
        <span style="color:{BLUE}; font-weight:700;">Data Overview & Exploratory Analysis</span>
    </div>
    """,
    unsafe_allow_html=True,
)
