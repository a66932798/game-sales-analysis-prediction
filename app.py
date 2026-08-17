"""
app.py
=======
【設計思路】
本檔案是整個專題的「入口」與「使用者介面層」，使用 Streamlit 建立互動式網頁應用，
把 data_loader / preprocessing / eda / feature_engineering / model / visualization
這幾個模組的分析結果整合成一個可操作、可導覽的網頁介面。

app.py 本身「不包含」任何分析邏輯（例如怎麼算 IQR、怎麼訓練模型），
所有邏輯都委派給對應模組，app.py 只負責：
1. 呼叫模組函式取得結果（DataFrame / Figure / dict）
2. 用 Streamlit 元件（st.dataframe、st.pyplot、st.metric…）把結果排版呈現
3. 提供導覽選單，切換以下九個頁面（比題目要求的 8 個頁面多一個
   「地區銷量預測」，用來完整呈現迴歸任務的分析過程與結論）：
   首頁 / 資料集介紹 / 資料清理結果 / EDA 分析 / 遊戲分群 /
   遊戲暢銷預測 / 地區銷量預測（迴歸分析）/ 模型評估 / 專題結論

【資料集更換說明】本檔案原本分析 online_gaming_behavior_insights.csv（玩家行為
資料），已改為分析 vgsales.csv（電玩銷售資料）。版面、頁面數量、CSS、快取邏輯
完全不變，僅將原本「玩家」相關的文字敘述與表單欄位，改為「遊戲銷售」對應的
真實欄位（詳見 utils.py 的欄位常數對應說明）。

為了避免使用者每次切換頁面、開關圖表時都要重新讀檔、重新訓練模型
（Streamlit 預設每次互動都會重新執行整支程式），本檔案大量使用：
- @st.cache_data：快取「資料/表格類」結果（如讀檔、清理報告）
- @st.cache_resource：快取「模型物件類」結果（訓練好的分類/分群/迴歸模型）
只要輸入參數不變，快取會直接回傳先前結果，大幅加快頁面切換速度。

【UI 版面說明】
本檔案的視覺層改採 Power BI 風格的 Executive Dashboard 排版（固定頂部 Header、
KPI 卡片、卡片式版面、深色導覽列），純粹是 Streamlit 元件排版與 CSS 樣式調整，
不影響、也未新增任何資料處理、特徵工程或模型邏輯——所有圖表與數據皆直接沿用
下方各模組回傳的原始結果。
"""

import json
import os
from datetime import datetime

import joblib
import streamlit as st
import pandas as pd

from data_loader import load_data, get_column_description, get_raw_missing_report
import preprocessing as prep
import eda
import visualization as viz
from utils import (
    setup_matplotlib_chinese, NUMERIC_COLS, NOMINAL_CATEGORICAL_COLS,
    CLASSIFICATION_TARGET, REGRESSION_TARGET_PRIMARY, REGRESSION_TARGET_ALTERNATIVE,
    ORDINAL_COL, ORDINAL_ORDER, DATA_PATH, MODELS_DIR,
)
from feature_engineering import build_single_row_features

st.set_page_config(page_title="電玩遊戲銷售分析與預測", page_icon="🎮", layout="wide")
setup_matplotlib_chinese()

# 模型訓練與評估已離線於 train_model.py 完成，本檔案只負責讀取事先序列化好的
# 結果檔案並顯示，不在 Streamlit 執行期間重新 fit / predict / evaluate /
# cross validation。若尚未執行過離線腳本，提示使用者先執行再啟動 Dashboard。
if not os.path.isdir(MODELS_DIR):
    st.error(
        "⚠️ 尚未找到離線訓練結果（找不到 models/ 資料夾）。\n\n"
        "請先在專案目錄下執行 `python train_model.py` 完成模型訓練與評估，"
        "產生結果檔案後再重新整理本頁面。"
    )
    st.stop()


# ====================================================================
# UI 樣式層：集中管理的自訂 CSS（Power BI Executive Dashboard 風格）
# 僅影響外觀（背景色、卡片陰影/圓角、字體、間距、Hover 效果…），
# 不包含任何資料或分析邏輯。
# ====================================================================
def inject_custom_css():
    st.markdown(
        """
        <style>
        :root {
            --bg: #F4F6F8;
            --card-bg: #FFFFFF;
            --header-bg-1: #66757F;
            --header-bg-2: #45525A;
            --text-primary: #2E2E2E;
            --text-secondary: #666666;
            --accent: #5B7C99;
            --accent-dark: #3F5A73;
            --border: #E3E7EB;
        }

        html, body, [class*="css"], .stApp, .stMarkdown, p, span, div {
            font-family: "Segoe UI", "Inter", "Roboto", "Noto Sans", sans-serif;
        }

        .stApp { background-color: var(--bg); }

        /* ---------------- 隱藏 Streamlit 預設工具列 / 選單 / Footer ---------------- */
        /* 官方設定另於 .streamlit/config.toml 以 toolbarMode = "minimal" 隱藏
           Deploy 按鈕與主選單；此處 CSS 為雙重保險。一併收起預設頂部 Header 列
           保留的空白區域，避免首頁上方出現大片留白（不影響 Sidebar 收合按鈕，
           該按鈕為獨立元件，不受此處樣式影響）。 */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        [data-testid="stToolbar"] { display: none; }
        [data-testid="stDecoration"] { display: none; }
        [data-testid="stStatusWidget"] { display: none; }
        header[data-testid="stHeader"] { display: none; }

        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 3rem;
            padding-left: 1rem;
            padding-right: 1rem;
            max-width: 1600px;
        }

        h1, h2, h3, h4 { color: var(--text-primary); }
        p, li, label, .stMarkdown { color: var(--text-primary); }
        .stCaption, [data-testid="stCaptionContainer"] { color: var(--text-secondary) !important; }

        /* ---------------- Header ---------------- */
        /* 讓 Header 背景延伸至內容區（.block-container）左右邊界：以負 margin
           抵銷 .block-container 的左右 padding，並改用自身 padding 保留內距，
           使 Header 更貼齊左右、呈現 BI Dashboard 常見的滿版首頁樣式。
           僅影響此 Header 容器，不影響 Sidebar 與其餘 Dashboard 版面排列。 */
        div[class*="st-key-bi_header"] {
            background: linear-gradient(135deg, var(--header-bg-1) 0%, var(--header-bg-2) 100%);
            border-radius: 0;
            padding: 18px 30px;
            margin: 0 -1rem 26px -1rem;
            box-shadow: 0 4px 14px rgba(0,0,0,0.14);
        }
        div[class*="st-key-bi_header"] p,
        div[class*="st-key-bi_header"] span,
        div[class*="st-key-bi_header"] label,
        div[class*="st-key-bi_header"] .stMarkdown,
        div[class*="st-key-bi_header"] [data-testid="stCaptionContainer"] {
            color: #FFFFFF !important;
        }
        .bi-project-name { font-size: 1.08rem; font-weight: 700; letter-spacing: .2px; }
        .bi-project-sub { font-size: .76rem; opacity: .82; margin-top: 2px; }
        .bi-dash-title {
            text-align: center; font-size: 1.55rem; font-weight: 700;
            letter-spacing: 2.5px; text-transform: uppercase; margin-top: 4px;
        }
        .bi-dash-sub { text-align: center; font-size: .78rem; opacity: .82; letter-spacing: .5px; }
        .bi-status-line { text-align: right; font-size: .74rem; opacity: .92; line-height: 1.7; }
        div[class*="st-key-bi_header"] div[data-baseweb="select"] > div {
            background-color: rgba(255,255,255,0.14);
            border-color: rgba(255,255,255,0.3);
            border-radius: 8px;
        }
        div[class*="st-key-bi_header"] div[data-baseweb="select"] * { color: #FFFFFF !important; }

        /* ---------------- KPI metric cards ---------------- */
        div[data-testid="stMetric"] {
            background-color: var(--card-bg);
            border: 1px solid var(--border);
            border-left: 4px solid var(--accent);
            border-radius: 12px;
            padding: 16px 18px 14px 18px;
            box-shadow: 0 1px 5px rgba(0,0,0,0.06);
            transition: box-shadow .18s ease, transform .18s ease, border-color .18s ease;
        }
        div[data-testid="stMetric"]:hover {
            box-shadow: 0 8px 18px rgba(0,0,0,0.11);
            transform: translateY(-2px);
            border-left-color: var(--accent-dark);
        }
        div[data-testid="stMetricLabel"] p {
            color: var(--text-secondary) !important;
            font-size: .78rem !important;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: .4px;
        }
        div[data-testid="stMetricValue"] { color: var(--text-primary) !important; font-weight: 700; }

        /* ---------------- Card containers ---------------- */
        div[class*="st-key-card_"] {
            background-color: var(--card-bg) !important;
            border-radius: 14px !important;
            padding: 22px 26px !important;
            margin-bottom: 20px;
            box-shadow: 0 1px 6px rgba(0,0,0,0.06);
            border: 1px solid var(--border) !important;
        }
        .bi-card-title {
            font-size: 1.02rem; font-weight: 700; color: var(--text-primary);
            padding-bottom: 10px; margin-bottom: 12px; border-bottom: 1px solid var(--border);
        }
        .bi-card-title .bi-icon { margin-right: 6px; }
        .bi-section-title {
            font-size: 1.4rem; font-weight: 700; color: var(--text-primary);
            margin: 4px 0 18px 0;
        }

        /* ---------------- Tabs ---------------- */
        button[data-baseweb="tab"] { font-weight: 600; color: var(--text-secondary); }
        button[data-baseweb="tab"][aria-selected="true"] { color: var(--accent-dark); }
        div[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; }
        div[data-baseweb="tab-border"] { background-color: var(--border) !important; }

        /* ---------------- Sidebar (BI navigation rail) ---------------- */
        section[data-testid="stSidebar"] { background-color: #3F4A52; }
        section[data-testid="stSidebar"] * { color: #ECEFF1 !important; }
        .bi-sidebar-brand {
            font-size: 1.02rem; font-weight: 700; padding: 4px 0 14px 0;
            border-bottom: 1px solid rgba(255,255,255,.15); margin-bottom: 12px;
        }
        .bi-sidebar-brand .sub { display: block; font-weight: 400; font-size: .74rem; color: #B7C0C6 !important; margin-top: 2px; }
        .bi-sidebar-group {
            font-size: .68rem; font-weight: 700; letter-spacing: 1.2px;
            color: #9AA6AC !important; margin: 14px 0 4px 2px; text-transform: uppercase;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            border-radius: 8px; padding: 6px 8px; margin-bottom: 2px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: rgba(255,255,255,0.08);
        }
        .bi-sidebar-footer {
            font-size: .70rem; color: #B7C0C6 !important; margin-top: 22px;
            padding-top: 12px; border-top: 1px solid rgba(255,255,255,.15); line-height: 1.8;
        }

        /* ---------------- Misc ---------------- */
        div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
        details { border-radius: 10px !important; border: 1px solid var(--border) !important; }
        .bi-status-badge {
            display: inline-block; padding: 3px 10px; border-radius: 20px;
            font-size: .72rem; font-weight: 600;
        }
        .bi-status-ok { background: #E5F0E8; color: #2F6B45; }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_custom_css()


def card(key: str):
    """統一的卡片容器（僅套用 CSS 樣式，不影響內容邏輯）。"""
    return st.container(border=True, key=key)


def card_title(icon: str, text: str):
    st.markdown(f'<div class="bi-card-title"><span class="bi-icon">{icon}</span>{text}</div>',
                unsafe_allow_html=True)


# ====================================================================
# 快取層：資料與模型
# ====================================================================
@st.cache_data(show_spinner="讀取資料中...")
def get_df():
    return load_data()


@st.cache_data(show_spinner="執行資料清理檢查中...")
def get_cleaning_report(_df):
    return prep.run_full_cleaning_report(_df)


@st.cache_resource(show_spinner="載入分類模型結果中...")
def get_classification_result(_df):
    return joblib.load(os.path.join(MODELS_DIR, "classification_result.joblib"))


@st.cache_resource(show_spinner="載入分群模型結果中...")
def _load_clustering_bundle():
    return joblib.load(os.path.join(MODELS_DIR, "clustering_results.joblib"))


def get_clustering_result(_df, k):
    return _load_clustering_bundle()[k]


@st.cache_resource(show_spinner="載入迴歸模型結果中...")
def get_regression_result(_df, target):
    filename = (
        "regression_result_primary.joblib"
        if target == REGRESSION_TARGET_PRIMARY
        else "regression_result_alternative.joblib"
    )
    return joblib.load(os.path.join(MODELS_DIR, filename))


@st.cache_data(show_spinner="讀取統計量中...")
def get_extra_stats():
    with open(os.path.join(MODELS_DIR, "extra_stats.json"), "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner="讀取原始缺失值統計中...")
def get_raw_missing():
    return get_raw_missing_report()


df = get_df()


# ====================================================================
# 導覽選單（Power BI 風格導覽列，樣式化的 Sidebar Navigation Rail）
# 九個頁面完全沿用原有頁面與內容，僅新增圖示與英文 Dashboard 標題對照。
# ====================================================================
PAGE_OPTIONS = [
    "首頁",
    "資料集介紹",
    "資料清理結果",
    "EDA 分析",
    "遊戲分群",
    "遊戲暢銷預測",
    "地區銷量預測（迴歸分析）",
    "模型評估",
    "專題結論",
]

PAGE_META = {
    "首頁": {"icon": "🏠", "title": "首頁", "group": "OVERVIEW"},
    "資料集介紹": {"icon": "📋", "title": "DATASET OVERVIEW", "group": "DATA"},
    "資料清理結果": {"icon": "🧹", "title": "DATA QUALITY", "group": "DATA"},
    "EDA 分析": {"icon": "🔍", "title": "EXPLORATORY ANALYSIS", "group": "EDA"},
    "遊戲分群": {"icon": "👥", "title": "GAME SEGMENTATION", "group": "MACHINE LEARNING"},
    "遊戲暢銷預測": {"icon": "💰", "title": "HIT PREDICTION", "group": "MACHINE LEARNING"},
    "地區銷量預測（迴歸分析）": {"icon": "⏱️", "title": "SALES REGRESSION", "group": "MACHINE LEARNING"},
    "模型評估": {"icon": "📊", "title": "MODEL PERFORMANCE", "group": "MACHINE LEARNING"},
    "專題結論": {"icon": "📝", "title": "INSIGHTS & CONCLUSION", "group": "INSIGHTS"},
}

st.sidebar.markdown(
    '<div class="bi-sidebar-brand">🎮 Game Sales'
    '<span class="sub">Analysis Dashboard</span></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown('<div class="bi-sidebar-group">導覽選單 Navigation</div>', unsafe_allow_html=True)
page = st.sidebar.radio(
    "導覽選單",
    PAGE_OPTIONS,
    format_func=lambda p: f"{PAGE_META[p]['icon']}  {p}",
    label_visibility="collapsed",
)

_data_updated = datetime.fromtimestamp(os.path.getmtime(DATA_PATH)).strftime("%Y-%m-%d")
st.sidebar.markdown(
    f"""
    <div class="bi-sidebar-footer" style="color: #000000 !important;">
        <span style="color: #000000 !important;">🟢 模型狀態：就緒</span><br>
        資料筆數：{df.shape[0]:,} 筆<br>
        資料更新日期：{_data_updated}
    </div>
    """,
    unsafe_allow_html=True,
)


# ====================================================================
# 固定頂部 Header：左（專案名稱）／中（Dashboard 標題）／右（全域篩選器或狀態）
# ====================================================================
with card("bi_header"):
    h_left, h_center, h_right = st.columns([1.4, 1.6, 1.4])

    with h_left:
        st.markdown(
            '<div class="bi-project-name">🎮 Game Sales Analysis</div>'
            '<div class="bi-project-sub">電玩遊戲銷售分析與預測 · Video Game Sales Analysis & Prediction</div>',
            unsafe_allow_html=True,
        )

    with h_center:
        meta = PAGE_META[page]
        st.markdown(f'<div class="bi-dash-title">{meta["title"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="bi-dash-sub">{meta["group"]} · {page}</div>', unsafe_allow_html=True)

    with h_right:
        if page == "首頁":
            f1, f2, f3 = st.columns(3)
            sel_genre = f1.selectbox("Genre", ["All"] + sorted(df["Genre"].unique().tolist()))
            sel_engagement = f2.selectbox("SalesTier", ["All"] + ORDINAL_ORDER)
            sel_location = f3.selectbox("Dominant_Region", ["All"] + sorted(df["Dominant_Region"].unique().tolist()))
        else:
            sel_genre, sel_engagement, sel_location = "All", "All", "All"
            st.markdown(
                f'<div class="bi-status-line">📅 資料更新：{_data_updated}'
                f'<br>📦 資料筆數：{df.shape[0]:,}</div>',
                unsafe_allow_html=True,
            )


# ====================================================================
# 頁面一：首頁（Executive Overview）
# ====================================================================
if page == "首頁":
    df_view = df.copy()
    if sel_genre != "All":
        df_view = df_view[df_view["Genre"] == sel_genre]
    if sel_engagement != "All":
        df_view = df_view[df_view["SalesTier"] == sel_engagement]
    if sel_location != "All":
        df_view = df_view[df_view["Dominant_Region"] == sel_location]
    if len(df_view) == 0:
        df_view = df.copy()

    st.markdown('<div class="bi-section-title">📊 核心關鍵指標 Key Performance Indicators</div>',
                unsafe_allow_html=True)

    kpi_left, kpi_right = st.columns(2)

    with kpi_left:
        st.caption("資料概況（依右上角全域篩選器即時更新）")
        l1, l2 = st.columns(2)
        l1.metric("Total Games", f"{df_view.shape[0]:,}")
        l2.metric("Avg Global Sales (M)", f"{df_view['Global_Sales'].mean():.2f}")
        l3, l4 = st.columns(2)
        l3.metric("Avg NA Sales (M)", f"{df_view['NA_Sales'].mean():.2f}")
        l4.metric("Avg EU Sales (M)", f"{df_view['EU_Sales'].mean():.2f}")
        st.metric("Hit Game Rate", f"{df_view[CLASSIFICATION_TARGET].mean() * 100:.1f}%")

    with kpi_right:
        st.caption("模型績效（採用完整資料集訓練結果，不受篩選器影響）")
        with st.spinner("載入模型績效指標中..."):
            clf_result = get_classification_result(df)
            cluster_result = get_clustering_result(df, None)
            reg_alt = get_regression_result(df, REGRESSION_TARGET_ALTERNATIVE)

        r1, r2 = st.columns(2)
        r1.metric("Hit Prediction Accuracy", f"{clf_result['best_model']['Accuracy'] * 100:.1f}%")
        r2.metric("Hit Prediction F1-score", f"{clf_result['best_model']['F1-score']:.3f}")
        r3, r4 = st.columns(2)
        r3.metric("Clustering Silhouette Score", f"{cluster_result['silhouette_score']:.3f}")
        r4.metric(f"Regression R² ({REGRESSION_TARGET_ALTERNATIVE})", f"{reg_alt['best_model']['R2']:.3f}")
        st.metric("High-Tier Game Share", f"{(df['SalesTier'] == 'High').mean() * 100:.1f}%")

    with card("card_home_intro"):
        card_title("📖", "專題簡介 Project Introduction")
        st.markdown(
            """
            本專題以電玩遊戲銷售資料集為基礎，完整走過一次資料科學專案的標準流程：

            1. **資料清理**：檢查缺失值、偽缺失值、重複值、資料型態、資料品質與異常值
            2. **探索式資料分析（EDA）**：單變量、雙變量、多變量分析，找出資料中的規律與限制
            3. **特徵工程**：類別編碼（One-Hot / Ordinal Encoding）、數值標準化
            4. **建模與評估**：
               - 分類（Classification）：預測遊戲是否暢銷（Is_Hit）
               - 分群（Clustering）：以 MiniBatchKMeans 依地區銷售表現將遊戲分群
               - 預測（Regression）：嘗試以 Year 建立迴歸模型，並在證實不適合後
                 提出資料實際支持的替代方案

            本專題特別強調「誠實面對資料本身的限制」——並非每個目標欄位都適合被預測，
            透過相關係數分析等統計工具，先驗證資料是否支持某項分析，
            再決定採用什麼樣的建模策略，而不是盲目套用演算法。
            """
        )

    with card("card_home_overview"):
        card_title("🗂️", "資料集概覽 Dataset Overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("總筆數", f"{df.shape[0]:,}")
        c2.metric("欄位數", df.shape[1])
        c3.metric("暢銷遊戲比例", f"{df[CLASSIFICATION_TARGET].mean()*100:.1f}%")
        c4.metric("涵蓋遊戲類型數", df["Genre"].nunique())
    with card("card_home_stack"):
        card_title("🧰", "使用套件與用途 Tech Stack")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.markdown("**Python**<br><span style='font-size: 0.85em; color: gray;'>核心程式語言</span>", unsafe_allow_html=True)
        c2.markdown("**Pandas / NumPy**<br><span style='font-size: 0.85em; color: gray;'>資料清洗、特徵工程與矩陣運算</span>", unsafe_allow_html=True)
        c3.markdown("**Matplotlib / Seaborn**<br><span style='font-size: 0.85em; color: gray;'>繪製 EDA 圖表與相關係數熱力圖</span>", unsafe_allow_html=True)
        c4.markdown("**Scikit-learn**<br><span style='font-size: 0.85em; color: gray;'>建構機器學習模型</span>", unsafe_allow_html=True)
        c5.markdown("**Streamlit**<br><span style='font-size: 0.85em; color: gray;'>打造互動式網頁前端儀表板</span>", unsafe_allow_html=True)



# ====================================================================
# 頁面二：資料集介紹
# ====================================================================
elif page == "資料集介紹":
    with card("card_ds_columns"):
        card_title("📄", "欄位說明 Column Description")
        st.dataframe(get_column_description(), width="stretch", hide_index=True)

    with card("card_ds_preview"):
        card_title("👁️", "資料預覽 Data Preview")
        st.dataframe(df.head(10), width="stretch")

    with card("card_ds_describe"):
        card_title("📐", "敘述統計（數值欄位）Descriptive Statistics")
        st.dataframe(df[NUMERIC_COLS + [CLASSIFICATION_TARGET]].describe().round(2),
                     width="stretch")

    with card("card_ds_categorical"):
        card_title("🏷️", "類別欄位分佈 Categorical Distribution")
        cat_cols = NOMINAL_CATEGORICAL_COLS + [ORDINAL_COL]
        cols = st.columns(len(cat_cols))
        for c, col_name in zip(cols, cat_cols):
            with c:
                st.write(f"**{col_name}**")
                st.dataframe(df[col_name].value_counts())


# ====================================================================
# 頁面三：資料清理結果
# ====================================================================
elif page == "資料清理結果":
    report = get_cleaning_report(df)

    with card("card_clean_overview"):
        card_title("1️⃣", "資料概況 Data Overview")
        overview = report["overview"]
        c1, c2, c3 = st.columns(3)
        c1.metric("資料筆數", overview["shape"][0])
        c2.metric("欄位數", overview["shape"][1])
        c3.metric("記憶體用量", f"{overview['memory_usage_mb']:.2f} MB")
        st.dataframe(overview["dtypes_df"], width="stretch", hide_index=True)

    with card("card_clean_dtypes"):
        card_title("2️⃣", "資料型態確認 Data Type Check")
        st.dataframe(report["dtypes"], width="stretch", hide_index=True)
        st.caption("確認每個欄位的實際儲存型態是否符合業務邏輯上的預期意義。")

    with card("card_clean_missing"):
        card_title("3️⃣", "缺失值檢查 Missing Value Check")
        raw_missing = get_raw_missing()
        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**原始資料缺失值（NaN，處理前）**")
            st.dataframe(raw_missing, width="stretch")
        with col_b:
            st.write("**偽缺失值（如 'NA'、'?'、空字串等，已處理後的資料）**")
            st.dataframe(report["fake_null"], width="stretch", hide_index=True)
        n_year_missing = int(raw_missing.loc["Year", "缺失值數量"])
        n_pub_missing = int(raw_missing.loc["Publisher", "缺失值數量"])
        st.warning(
            f"vgsales.csv 是真實市場資料，"
            f"確實存在缺失值：Year 缺 {n_year_missing} 筆、Publisher 缺 {n_pub_missing} 筆。"
            f"處理方式：Year 為建模所需的關鍵數值欄位（同時也是迴歸主目標），缺值無法合理估算，"
            f"予以刪除該筆資料；Publisher 未用於任何建模欄位，僅作資料集瀏覽用途，缺值以 'Unknown' "
            f"填補即可。此處理已於 data_loader.load_data() 完成，下方「資料型態確認」「資料品質檢查」"
            f"「IQR 異常值分析」等後續檢查皆基於處理後的資料進行。"
        )

    with card("card_clean_before_after"):
        card_title("🔄", "清理前後對照 Before / After Cleaning")
        fig = prep.plot_missing_before_after(raw_missing, report["missing"])
        st.pyplot(fig)
        st.caption(
            f"Year、Publisher 清理前分別有 {n_year_missing} 筆、{n_pub_missing} 筆缺失，"
            "經處理後（Year 已刪除缺值列、Publisher 已以 'Unknown' 補值）皆已歸零。"
            "整體資料集缺失比例本來就低於 2%，此圖僅用於誠實呈現清理動作確實發生，"
            "並非資料集存在嚴重缺失問題。"
        )

    with card("card_clean_duplicates"):
        card_title("4️⃣", "重複值檢查 Duplicate Check")
        dup = report["duplicates"]
        c1, c2 = st.columns(2)
        c1.metric("整列完全重複筆數", dup["full_duplicated"])
        c2.metric("Rank 重複筆數", dup["id_duplicated"])
        if dup["is_clean"]:
            st.success("無任何缺失及重複資料需修改。")
        else:
            st.warning("警告！有缺失值或重複資料待修改。")

    with card("card_clean_quality"):
        card_title("5️⃣", "資料品質檢查 Data Quality Check")
        st.dataframe(report["quality"], width="stretch", hide_index=True)
        st.caption("檢查數值欄位是否落在合理範圍、類別欄位是否僅包含預期類別，"
                   "是比缺失值/重複值更進一步的資料品質把關。")

    with card("card_clean_outliers"):
        card_title("6️⃣", "IQR 異常值分析 Outlier Analysis")
        st.dataframe(report["outliers"], width="stretch", hide_index=True)
        st.markdown("**異常值視覺化（盒鬚圖）**")
        fig = prep.plot_outliers_boxplot(df)
        st.pyplot(fig)
        st.info(
            "與五個銷量欄位（NA/EU/JP/Other/Global_Sales）的 IQR 異常值"
            "比例明顯偏高——這是真實銷售資料常見的現象：絕大多數遊戲銷量集中在低區間，"
            "只有少數暢銷作品（如熱門系列）銷量特別突出，形成統計上的「異常值」。"
            "但這些高銷量數字都是真實、合理的市場紀錄，並非測量錯誤或髒資料，"
            "因此不做刪除或截尾（Winsorize）處理，而是保留這些真實的極端值，"
            "讓後續建模（尤其是分類任務 Is_Hit）能完整反映市場真實樣貌。"
        )


# ====================================================================
# 頁面四：EDA 分析
# ====================================================================
elif page == "EDA 分析":
    tab1, tab2, tab3 = st.tabs(["📊 單變量分析", "🔗 雙變量分析", "🧩 多變量分析"])

    with tab1:
        with card("card_eda_uni_numeric"):
            card_title("📈", "數值欄位分布")
            fig, conclusion = eda.plot_numeric_distributions(df)
            st.pyplot(fig)
            st.markdown(f"**分析結論：** {conclusion}")

        with card("card_eda_uni_categorical"):
            card_title("🏷️", "類別欄位分布")
            fig, conclusion = eda.plot_categorical_distributions(df)
            st.pyplot(fig)
            st.markdown(f"**分析結論：** {conclusion}")

    with tab2:
        with card("card_eda_bi_heatmap"):
            card_title("🔥", "數值欄位相關係數熱力圖")
            fig, conclusion = eda.plot_correlation_heatmap(df)
            st.pyplot(fig)
            st.markdown(f"**分析結論：** {conclusion}")

        with card("card_eda_bi_purchase_rate"):
            card_title("💰", "類別欄位 vs 暢銷比例")
            fig, conclusion = eda.plot_purchase_rate_by_category(df)
            st.pyplot(fig)
            st.markdown(f"**分析結論：** {conclusion}")

        with card("card_eda_bi_numeric_purchase"):
            card_title("📦", "數值欄位 vs 是否暢銷")
            fig, conclusion = eda.plot_numeric_by_purchase(df)
            st.pyplot(fig)
            st.markdown(f"**分析結論：** {conclusion}")

        with card("card_eda_bi_engagement"):
            card_title("⭐", "SalesTier vs 地區銷量欄位（關鍵發現）")
            fig, conclusion = eda.plot_engagement_vs_behavior(df)
            st.pyplot(fig)
            st.markdown(f"**分析結論：** {conclusion}")
            st.dataframe(eda.get_engagement_behavior_summary_table(df), width="stretch")

    with tab3:
        with card("card_eda_multi_pairplot"):
            card_title("🧬", "銷量欄位 Pairplot（依 SalesTier 上色）")
            with st.spinner("繪製 Pairplot 中，資料量較大請稍候..."):
                fig, conclusion = eda.plot_pairwise_relationships(df)
            st.pyplot(fig)
            st.markdown(f"**分析結論：** {conclusion}")

        with card("card_eda_multi_heatmap"):
            card_title("🗺️", "Genre × SalesTier 暢銷比例熱力圖")
            fig, conclusion = eda.plot_genre_engagement_purchase_heatmap(df)
            st.pyplot(fig)
            st.markdown(f"**分析結論：** {conclusion}")


# ====================================================================
# 頁面五：遊戲分群
# ====================================================================
elif page == "遊戲分群":
    with card("card_cluster_intro"):
        card_title("👥", "遊戲分群（MiniBatchKMeans Clustering）")
        st.markdown(
            "分群採用數值型欄位（Year、NA_Sales、EU_Sales、JP_Sales、Other_Sales、"
            "Global_Sales），並以 MinMaxScaler 標準化後執行 MiniBatchKMeans。"
            "（未納入類別欄位的 One-Hot 虛擬變數，原因見 model.py 中 "
            "`prepare_clustering_data()` 的說明：類別欄位基數高、與銷量欄位關聯薄弱，"
            "納入只會稀釋真正有意義的分群特徵。各群集名稱由 model.py 中 "
            "`generate_cluster_names()` 依各群集在原始尺度下的銷量特徵平均值"
            "自動判斷產生，並非手動寫死。）"
        )
        # 滑桿預設值直接取離線快取中 chosen_k（Silhouette Score 最高的 K，
        # 目前為 2），而非寫死數字，避免日後資料或模型更新導致最佳 K 改變時，
        # 預設值與 chosen_k 不同步。讓使用者一進頁面就先看到系統判斷的最佳
        # 分群結果，之後仍可用滑桿自由切換 K=2~7 探索其他分群數的效果。
        default_k = get_clustering_result(df, None)["chosen_k"]
        k = st.slider("選擇分群數 K", min_value=2, max_value=7, value=default_k)

    result = get_clustering_result(df, k)

    with card("card_cluster_elbow"):
        card_title("📐", "最佳 K 值評估")
        fig = viz.plot_elbow_and_silhouette(result["k_values"], result["inertias"], result["silhouettes"])
        st.pyplot(fig)
        st.caption(
            "肘部法則觀察 Inertia 下降幅度趨緩的轉折點；側影係數（Silhouette Score）"
            "則直接量化分群品質（越接近 1 越好）。兩者可交叉參考決定合適的 K 值。"
        )
        c1, c2 = st.columns(2)
        c1.metric("目前選擇的 K", k)
        c2.metric("Silhouette Score", f"{result['silhouette_score']:.3f}")

    col_left, col_right = st.columns(2)
    with col_left:
        with card("card_cluster_pca"):
            card_title("🌀", "分群視覺化（PCA 降維）")
            fig = viz.plot_cluster_scatter_pca(
                result["X_scaled"], result["labels"], cluster_names=result["cluster_names"]
            )
            st.pyplot(fig)
    with col_right:
        with card("card_cluster_profile"):
            card_title("🧾", "各群集特徵輪廓")
            st.dataframe(result["profile_raw_named"], width="stretch")
            # 熱力圖僅取銷量欄位（排除 Year）：Year 為年份數字（約 1990~2020），
            # 若與 0~數十（百萬套）量級的銷量欄位共用同一組色階，會讓色階被 Year
            # 拉開、銷量欄位彼此的顏色差異反而看不出來，因此僅呈現真正需要比較
            # 「銷量規模差距」的地區/全球銷量欄位，維持色階具有比較意義。
            fig = viz.plot_cluster_profile_heatmap(
                result["profile_raw_named"].drop(columns="Year")
            )
            st.pyplot(fig)

    with card("card_cluster_validation"):
        card_title("✅", "外部驗證：分群結果 vs SalesTier")
        st.caption("分群過程完全沒有使用 SalesTier 標籤，此處僅用來事後檢驗分群是否合理。")
        st.dataframe(result["engagement_validation"], width="stretch")

    with card("card_cluster_predict"):
        card_title("🧪", "互動測試：為新遊戲指派群集")
        with st.form("cluster_predict_form"):
            c1, c2, c3 = st.columns(3)
            year = c1.slider("Year", 1980, 2020, 2010)
            na_sales = c1.slider("NA_Sales", 0.0, 40.0, 1.0)
            eu_sales = c2.slider("EU_Sales", 0.0, 30.0, 0.5)
            jp_sales = c2.slider("JP_Sales", 0.0, 10.0, 0.2)
            other_sales = c3.slider("Other_Sales", 0.0, 10.0, 0.2)
            global_sales = c3.slider("Global_Sales", 0.0, 80.0, 2.0)
            submitted = st.form_submit_button("指派群集")

        if submitted:
            new_row = pd.DataFrame([{
                "Year": year, "NA_Sales": na_sales, "EU_Sales": eu_sales,
                "JP_Sales": jp_sales, "Other_Sales": other_sales,
                "Global_Sales": global_sales,
            }])[NUMERIC_COLS]
            new_row_scaled = new_row.copy()
            new_row_scaled[NUMERIC_COLS] = result["scaler"].transform(new_row[NUMERIC_COLS])
            cluster_id = result["kmeans_model"].predict(new_row_scaled)[0]
            cluster_name = result["cluster_names"][cluster_id]
            st.success(f"這款遊戲會被歸類到 **{cluster_name}**")
            st.dataframe(result["profile_named"].loc[[cluster_name]], width="stretch")


# ====================================================================
# 頁面六：遊戲暢銷預測（分類）
# ====================================================================
elif page == "遊戲暢銷預測":
    result = get_classification_result(df)

    with card("card_clf_compare"):
        card_title("📊", "模型效能比較")
        st.dataframe(result["results_df"], width="stretch", hide_index=True)
        fig = viz.plot_classification_model_comparison(result["results_df"])
        st.pyplot(fig)

        best = result["best_model"]
        st.success(
            f"**最佳模型：{best['模型']}**（以 F1-score 為選拔依據：{best['F1-score']:.3f}）"
        )
        st.warning(
            "⚠️ 重要提醒：本頁刻意排除所有「銷售額」欄位作為特徵，只用遊戲『發行當下就已知、尚未看到實際銷量』的"
            "Year、Genre、Dominant_Region 來預測 Is_Hit——因為 Is_Hit 本身就是由"
            "Global_Sales 門檻切出的標籤，若把銷售額也當特徵，模型等於直接看到答案，"
            "會產生沒有意義的近乎 100% 正確率。"
            "在排除這些欄位後，模型 Accuracy 會貼近「全部猜多數類別（非暢銷）」的基準值"
            f"（約 {(1 - df[CLASSIFICATION_TARGET].mean())*100:.1f}%），"
            "且對少數類別（暢銷作品）的 Recall 偏低，代表發行前已知的資訊"
            "本身難以準確預測一款遊戲是否會暢銷，"
            "這是誠實反映市場預測固有難度的結論，而非模型或調參的問題。"
            "加上 class_weight='balanced' 的模型雖然能提升 Recall，但 Precision 也隨之下降，"
            "整體 F1-score 未必更好，這是類別不平衡資料常見的取捨。"
        )

    col_left, col_right = st.columns(2)
    with col_left:
        with card("card_clf_cm"):
            card_title("🧮", "混淆矩陣與詳細指標")
            model_name = st.selectbox("選擇模型查看混淆矩陣", result["results_df"]["模型"].tolist())
            cm = result["predictions"][model_name]["cm"]
            fig = viz.plot_confusion_matrix(cm, ["非暢銷(0)", "暢銷(1)"], title=f"{model_name} 混淆矩陣")
            st.pyplot(fig)

    with col_right:
        fitted_model = result["fitted_models"][model_name]
        if hasattr(fitted_model, "feature_importances_"):
            with card("card_clf_importance"):
                card_title("🌟", f"{model_name} 特徵重要性")
                fig = viz.plot_feature_importance(
                    fitted_model.feature_importances_, result["feature_columns"],
                    title=f"{model_name} 特徵重要性"
                )
                st.pyplot(fig)
                st.caption("即使是重要性排名最高的特徵，其數值通常也偏低且分布平均，"
                           "再次呼應「發行前已知資訊對是否暢銷解釋力薄弱」的結論。")

    with card("card_clf_predict"):
        card_title("🧪", "互動測試：預測新遊戲是否會暢銷")
        with st.form("purchase_predict_form"):
            c1, c2, c3 = st.columns(3)
            year = c1.number_input("Year", 1980, 2020, 2015)
            genre = c2.selectbox("Genre", sorted(df["Genre"].unique().tolist()))
            region = c3.selectbox("Dominant_Region", sorted(df["Dominant_Region"].unique().tolist()))
            submitted = st.form_submit_button("預測")

        if submitted:
            input_dict = {"Year": year, "Genre": genre, "Dominant_Region": region}
            features = build_single_row_features(
                input_dict, result["feature_columns"], result["scaler"]
            )
            best_fitted = result["fitted_models"][best["模型"]]
            pred = best_fitted.predict(features)[0]
            proba = best_fitted.predict_proba(features)[0][1] if hasattr(best_fitted, "predict_proba") else None

            if pred == 1:
                st.success(f"預測結果：**會暢銷**" + (f"（暢銷機率約 {proba*100:.1f}%）" if proba is not None else ""))
            else:
                st.info(f"預測結果：**不會暢銷**" + (f"（暢銷機率約 {proba*100:.1f}%）" if proba is not None else ""))
            st.caption(f"（使用最佳模型：{best['模型']} 進行預測）")


# ====================================================================
# 頁面七：地區銷量預測（迴歸分析）
# ====================================================================
elif page == "地區銷量預測（迴歸分析）":
    extra_stats = get_extra_stats()

    with card("card_reg_step1"):
        card_title("1️⃣", "檢驗 Year 是否適合作為迴歸目標")
        corr = pd.Series(extra_stats["target_correlations_primary"]).sort_values(key=abs, ascending=False)
        st.dataframe(corr.rename("相關係數").to_frame(), width="stretch")
        st.warning(
            f"Year（發行年份）與其他所有數值欄位的相關係數絕對值最高僅 {corr.abs().max():.4f}，"
            "遠低於統計上認定「具有意義關聯」的門檻（一般約 0.3），代表這些欄位"
            "幾乎無法用來預測一款遊戲的發行年份。"
        )

    with card("card_reg_step2"):
        card_title("2️⃣", "實際建立 Year 迴歸模型（實證驗證）")
        result_primary = get_regression_result(df, REGRESSION_TARGET_PRIMARY)
        st.dataframe(result_primary["results_df"], width="stretch", hide_index=True)
        fig = viz.plot_regression_model_comparison(result_primary["results_df"])
        st.pyplot(fig)

        best_primary = result_primary["best_model"]
        st.error(
            f"即使是表現最好的模型（{best_primary['模型']}），R² 也僅有 {best_primary['R2']:.4f}，"
            "代表模型僅能解釋發行年份少部分的變異量（Linear Regression 等線性模型的 R² 更低，"
            "接近 0.15），遠不及下方替代目標的表現。這與 EDA 相關係數熱力圖的發現一致："
            "Year 與任一銷量欄位的線性相關係數都低於 0.2，只有靠 Random Forest 這類能"
            "捕捉非線性組合訊號的模型，才勉強從『不同世代的銷量規模略有差異』"
            "這種粗略趨勢中榨出有限的解釋力。**結論：本資料集不適合以 Year 作為迴歸預測目標**，"
            "根本原因是發行年份本身與各地區銷量並無穩定、可靠的關聯——"
            "一款遊戲發行的早晚，並不能說明它賣得好不好。"
        )
        fig = viz.plot_regression_actual_vs_pred(
            result_primary["y_test"], result_primary["predictions"][best_primary["模型"]],
            title=f"{best_primary['模型']}：Year 實際值 vs 預測值"
        )
        st.pyplot(fig)
        st.caption("散佈圖呈現大致隨機雲霧狀，僅有微弱趨勢貼合紅色 y=x 參考線，"
                   "直觀印證模型預測能力薄弱。")

    with card("card_reg_step3"):
        card_title("3️⃣", "替代方案 —— 以 NA_Sales 為迴歸目標")
        eta_sq = extra_stats["eta_squared_engagement_sessions"]
        st.info(
            f"在 EDA 階段發現，SalesTier（銷量等級）對 NA_Sales（北美銷量）的"
            f"解釋力（Eta 平方）達 {eta_sq*100:.1f}%，明顯高於 Year 與任何欄位的相關程度"
            "（相關係數平方換算後不到 3%）。這只是 SalesTier 與 NA_Sales 關聯的其中一環——"
            "更關鍵的是 NA_Sales 本身可由 EU_Sales、JP_Sales、Other_Sales、Global_Sales"
            "等其他真實銷量欄位直接算出，"
            "彼此存在真實且強烈的數量關係。因此改以 **NA_Sales** 作為迴歸目標，"
            "並將其他地區銷量與 SalesTier納入特徵，"
            "建立迴歸模型。"
        )

        result_alt = get_regression_result(df, REGRESSION_TARGET_ALTERNATIVE)
        st.dataframe(result_alt["results_df"], width="stretch", hide_index=True)
        fig = viz.plot_regression_model_comparison(result_alt["results_df"])
        st.pyplot(fig)

        best_alt = result_alt["best_model"]
        st.success(
            f"**最佳模型：{best_alt['模型']}**，R² 達 {best_alt['R2']:.4f}，"
            f"MAE 為 {best_alt['MAE']:.3f}、RMSE 為 {best_alt['RMSE']:.3f}，"
            "遠優於 Year 迴歸的結果，證實只要選對『真正與其他欄位有統計關聯』"
            "的目標，迴歸模型是可以有效學習規律的（此處 R² 甚高也如實反映"
            "各地區銷量與全球銷量之間本來就存在的加總關係，並非誇大或美化的結果）。"
        )
        fig = viz.plot_regression_actual_vs_pred(
            result_alt["y_test"], result_alt["predictions"][best_alt["模型"]],
            title=f"{best_alt['模型']}：NA_Sales 實際值 vs 預測值"
        )
        st.pyplot(fig)
        st.caption("相較於 Year 的預測散佈圖，此處的散佈點明顯更貼近 y=x 參考線，"
                   "尤其在各 SalesTier 分組區間內有清楚的分層趨勢。")


# ====================================================================
# 頁面八：模型評估（總表）
# ====================================================================
elif page == "模型評估":
    with card("card_eval_clf"):
        card_title("1️⃣", "分類模型（預測 Is_Hit）")
        st.caption("評估指標：Accuracy、Precision、Recall、F1-score、Confusion Matrix")
        clf_result = get_classification_result(df)
        st.dataframe(clf_result["results_df"], width="stretch", hide_index=True)
        st.markdown(f"**最佳模型：{clf_result['best_model']['模型']}**"
                    f"（F1-score = {clf_result['best_model']['F1-score']:.3f}）")

    with card("card_eval_cluster"):
        card_title("2️⃣", "分群模型（MiniBatchKMeans）")
        st.caption("評估指標：Silhouette Score（側影係數）")
        cluster_result = get_clustering_result(df, None)
        st.dataframe(
            pd.DataFrame({"K": cluster_result["k_values"], "Silhouette Score": cluster_result["silhouettes"]}),
            width="stretch", hide_index=True,
        )
        st.markdown(f"**採用 K = {cluster_result['chosen_k']}**"
                    f"（Silhouette Score = {cluster_result['silhouette_score']:.3f}）")

    with card("card_eval_reg"):
        card_title("3️⃣", "迴歸模型")
        st.caption("評估指標：MAE、RMSE、R²")

        st.write(f"**(a) 主要目標：{REGRESSION_TARGET_PRIMARY}（實證後證實不適合）**")
        reg_primary = get_regression_result(df, REGRESSION_TARGET_PRIMARY)
        st.dataframe(reg_primary["results_df"], width="stretch", hide_index=True)

        st.write(f"**(b) 替代目標：{REGRESSION_TARGET_ALTERNATIVE}（資料實際支持的迴歸任務）**")
        reg_alt = get_regression_result(df, REGRESSION_TARGET_ALTERNATIVE)
        st.dataframe(reg_alt["results_df"], width="stretch", hide_index=True)
        st.markdown(f"**最佳模型：{reg_alt['best_model']['模型']}**"
                    f"（R² = {reg_alt['best_model']['R2']:.3f}）")

    with card("card_eval_summary"):
        card_title("📌", "綜合比較與模型選擇說明")
        st.markdown(
            """
            | 任務 | 最佳模型選擇依據 | 原因 |
            |---|---|---|
            | 分類（Is_Hit） | F1-score | 目標類別失衡（約 4:1），Accuracy 易失真，F1 同時兼顧 Precision 與 Recall |
            | 分群（MiniBatchKMeans） | Silhouette Score | 無監督任務沒有標準答案，側影係數是最常用的內部評估指標 |
            | 迴歸（NA_Sales） | R² | 迴歸任務中 R² 直接反映模型解釋目標變數變異量的能力 |

            整體而言，樹狀集成模型（Random Forest）在分類與迴歸任務中通常表現最穩健，
            因為它能自動捕捉特徵間的非線性交互作用，且對特徵尺度不敏感；
            但在本資料集「特徵訊號薄弱」的分類任務中，各模型間的差距其實不大，
            這點在報告中特別誠實地呈現，而非誇大模型效能。
            """
        )


# ====================================================================
# 頁面九：專題結論
# ====================================================================
elif page == "專題結論":
    clf_result = get_classification_result(df)
    cluster_result = get_clustering_result(df, None)
    reg_primary = get_regression_result(df, REGRESSION_TARGET_PRIMARY)
    reg_alt = get_regression_result(df, REGRESSION_TARGET_ALTERNATIVE)

    with card("card_conclusion_1"):
        card_title("1️⃣", "資料集本質的關鍵發現")
        st.markdown(
            """
            本專題最重要的發現並非來自某個模型，而是來自 EDA 階段的相關係數分析：
            **本資料集中，NA_Sales、EU_Sales、JP_Sales、Other_Sales、Global_Sales
            這五個地區銷量欄位彼此之間有中高度相關**（相關係數約 0.29~0.94），這是合理的
            真實現象——Global_Sales 本身即為四個地區銷量之加總，全球熱賣的作品自然在
            各地區都有一定銷量，證實這是一份直接來自真實市場銷售紀錄的資料集，
            而非人工合成的教學用資料。

            唯一與眾不同的數值欄位是 **Year（發行年份），它與所有銷量欄位的相關係數
            都低於 0.2**，顯示發行年份本身無法預測一款遊戲賣得好不好；這個對比
            正是本專題選擇迴歸任務主要目標與替代目標的關鍵依據。
            """
        )

    with card("card_conclusion_2"):
        card_title("2️⃣", "分類任務結論（是否暢銷）")
        st.markdown(
            f"""
            最佳模型為 **{clf_result['best_model']['模型']}**（F1-score = {clf_result['best_model']['F1-score']:.3f}），
            本任務刻意排除所有銷售額欄位作為特徵（避免資料外洩），僅用 Year、Genre、
            Dominant_Region 等「發行前就已知」的資訊預測 Is_Hit，因此所有模型的表現都
            非常接近「多數類別基準」，代表**發行前的資訊本身不足以準確預測一款遊戲是否暢銷**。
            這符合真實市場的直覺：能否暢銷取決於行銷、口碑、競品等發行後才會顯現的因素。
            若要提升暢銷預測的準確度，實務上應蒐集更直接相關的特徵，例如：預購量、
            媒體評分、行銷預算、系列前作銷量、社群討論熱度等「與市場反應更直接相關」的資料。
            """
        )

    with card("card_conclusion_3"):
        card_title("3️⃣", "分群任務結論（遊戲分群）")
        st.markdown(
            f"""
            以 K = {cluster_result['chosen_k']} 執行 MiniBatchKMeans 分群，Silhouette Score 為
            {cluster_result['silhouette_score']:.3f}，分群主要沿著各地區銷量欄位展開，
            且分群結果與 SalesTier 標籤有相當程度的對應關係（可於「遊戲分群」頁面的
            外部驗證交叉表中觀察到，這是意料中的結果，因為兩者皆源自銷量數字本身）。
            這代表分群任務成功地依銷售規模與地區分布，將遊戲劃分為具業務意義的族群
            （如「全球現象級暢銷作」「區域小眾作品」等），驗證了分群方法的有效性。
            """
        )

    with card("card_conclusion_4"):
        card_title("4️⃣", "預測任務結論（迴歸分析）")
        st.markdown(
            f"""
            - 主要目標 **Year**：實證後最佳 R² 僅 {reg_primary['best_model']['R2']:.4f}
              （線性模型更僅約 0.15），證實**不適合**作為迴歸預測目標，原因是發行年份
              與各地區銷量的線性相關係數皆低於 0.2，僅有非線性模型能從中榨出有限訊號。
            - 替代目標 **NA_Sales**：最佳模型為 {reg_alt['best_model']['模型']}，
              R² 達 {reg_alt['best_model']['R2']:.4f}，是資料實際支持、具有意義的迴歸任務，
              關鍵在於納入了與其高度相關的其他地區銷量與 SalesTier 特徵——這也如實反映
              Global_Sales 本為各地區銷量加總的真實資料結構，而非人為誇大的結果。

            這組對照清楚說明了「選對目標欄位」在迴歸分析中的重要性 ——
            再精良的演算法，也難以從關聯薄弱的欄位中學出穩定規律；
            反之，只要目標與特徵之間存在真實的統計關聯，即使是簡單的模型也能有不錯的表現。
            """
        )

    with card("card_conclusion_5"):
        card_title("5️⃣", "專題限制與未來建議")
        st.markdown(
            """
            1. **可補充的特徵**：加入預購量、媒體評分（Metacritic）、行銷預算、
               系列前作銷量等「發行前後市場反應」相關資料，有機會提升 Is_Hit 的可預測性，
               也能讓迴歸任務納入更多元的解釋變數。
            2. **分群任務可再深化**：可嘗試不同的分群演算法（如階層式分群）與更多特徵組合，
               比較是否能得出比 MiniBatchKMeans 更細緻的遊戲輪廓。
            3. **本專題僅使用 Scikit-learn 提供之經典模型**，未來若情境允許，
               可考慮更進階的整合式學習方法以比較效能差異。
            """
        )
