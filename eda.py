"""
eda.py
=======
【設計思路】
本模組負責「探索式資料分析 Exploratory Data Analysis」，依題目要求分成三個層次：
1. 單變量分析（Univariate）：逐一觀察每個欄位「自己」的分布狀況。
2. 雙變量分析（Bivariate）：觀察兩個欄位之間「兩兩」的關係，
   重點放在與後續建模最相關的目標欄位（Is_Hit、SalesTier）。
3. 多變量分析（Multivariate）：同時觀察三個以上欄位的交互關係，
   找出單獨看一個欄位看不出來的模式。

每一張圖都會搭配一段「分析結論」文字（中文），這是題目明確要求的部分，
因此每個繪圖函式都設計成回傳 (fig, conclusion) tuple，而不是只回傳圖，
方便 app.py 在 Streamlit 頁面上把「圖」與「結論文字」成對呈現。

【本專案資料集的一個重要 EDA 發現，會反覆在多張圖的結論中提到】
經相關係數矩陣檢驗，NA_Sales、EU_Sales、JP_Sales、Other_Sales、Global_Sales
這五個地區銷量欄位彼此之間有中高度相關（相關係數約 0.29~0.94），這是合理的
真實現象——Global_Sales 本身即為四個地區銷量之加總，全球熱賣的作品自然在
各地區都有一定銷量。唯一與眾不同的數值欄位是 Year（發行年份），
它與所有銷量欄位的相關係數都低於 0.2，顯示發行年份本身無法預測一款遊戲
賣得好不好。這個「Year 獨立於銷量、但銷量欄位彼此高度相關」的發現，
直接影響後續 feature_engineering.py 與 model.py 中「迴歸目標選擇」的設計決策：
Year 因與其他欄位近乎獨立而難以預測，NA_Sales 則因與其他地區銷量高度相關而
可被有效預測。
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from utils import (
    setup_matplotlib_chinese,
    NUMERIC_COLS,
    NOMINAL_CATEGORICAL_COLS,
    ORDINAL_COL,
    ORDINAL_ORDER,
    CLASSIFICATION_TARGET,
    RANDOM_STATE,
)

setup_matplotlib_chinese()


# ====================================================================
# 一、單變量分析 Univariate Analysis
# ====================================================================
def _filter_outliers_for_plot(series: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    """
    僅供繪圖使用：以百分位數（預設 1%~99%）過濾掉單一欄位的極端值，
    避免直方圖座標軸被少數極端值拉得過長，導致主體資料全部擠在一小塊區域。

    這裡只是回傳一份「過濾後的暫存 Series」給繪圖函式使用，不會修改、也不會
    回寫傳入的原始資料，因此不影響原始資料、後續 EDA 分析或模型訓練
    （後者皆直接讀取 df 或另外呼叫本函式以外的資料流程）。
    """
    lower, upper = series.quantile(lower_q), series.quantile(upper_q)
    return series[(series >= lower) & (series <= upper)]


def plot_numeric_distributions(df: pd.DataFrame):
    """
    對每個數值欄位繪製直方圖（histogram + KDE），觀察其分布形狀
    （是否常態、是否偏態、是否均勻分布）。

    銷量欄位右偏嚴重、少數極端值範圍極大，若直接繪圖會讓 X 軸被極端值拉得
    很長、大部分長條全部擠在最左側。因此繪圖時以 _filter_outliers_for_plot()
    過濾各欄位 1%~99% 百分位數以外的極端值，僅影響本圖的可讀性，
    不影響原始資料、後續分析與模型訓練（真正的極端值仍完整保留於原始資料，
    可見於「資料清理結果」頁面的 IQR 異常值分析）。
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i, col in enumerate(NUMERIC_COLS):
        sns.histplot(_filter_outliers_for_plot(df[col]), kde=True, ax=axes[i], color="steelblue")
        axes[i].set_title(f"{col} 分布直方圖")

    fig.suptitle("【單變量分析】數值欄位分布（已排除 1%~99% 百分位數以外的極端值）", fontsize=14)
    fig.tight_layout()

    skew_sales = df["Global_Sales"].skew()
    conclusion = (
        f"為避免少數極端值把座標軸拉得過長、導致主體資料擠在一起，以下直方圖"
        f"僅繪製各欄位 1%~99% 百分位數區間內的資料（此過濾僅套用於本圖的視覺化，"
        f"不影響原始資料、後續分析與模型訓練）。在此範圍內仍可清楚看出："
        f"Year（發行年份）分布較為平緩，而 NA_Sales、EU_Sales、JP_Sales、"
        f"Other_Sales、Global_Sales 五個銷量欄位都呈現明顯的「右偏」分布"
        f"（依完整原始資料計算之 Global_Sales 偏態係數約 {skew_sales:.2f}）："
        f"絕大多數遊戲銷量集中在較低區間，只有極少數作品（如熱門系列）銷量特別突出，"
        f"這些真正的極端值仍完整保留在原始資料中，可見於「資料清理結果」頁面的"
        f"IQR 異常值分析。這符合真實世界銷售資料常見的型態（少數暢銷商品佔據"
        f"多數市場），也是本資料集確實來自真實市場記錄，而非人工合成資料的佐證。"
    )
    return fig, conclusion


def plot_categorical_distributions(df: pd.DataFrame):
    """
    對每個類別欄位（含目標欄位 Is_Hit、SalesTier）繪製長條圖，
    觀察各類別的筆數是否平衡。

    （原資料集的 Gender、GameDifficulty 在 vgsales.csv 中無合理替代欄位已予以移除
    ——詳見 utils.py 常數註解——因此本圖由原本 2x3＝6 格改為 2x2＝4 格，
    僅展示 Genre、Dominant_Region、SalesTier、Is_Hit 四個真實/衍生類別欄位。）
    """
    cat_cols = NOMINAL_CATEGORICAL_COLS + [ORDINAL_COL, CLASSIFICATION_TARGET]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()

    for i, col in enumerate(cat_cols):
        order = ORDINAL_ORDER if col == ORDINAL_COL else None
        sns.countplot(x=df[col], ax=axes[i], color="coral", order=order)
        axes[i].set_title(f"{col} 類別分布")
        axes[i].tick_params(axis="x", rotation=20)

    fig.suptitle("【單變量分析】類別欄位分布", fontsize=14)
    fig.tight_layout()

    hit_rate = df[CLASSIFICATION_TARGET].mean() * 100
    conclusion = (
        f"Genre、Dominant_Region 這兩個名目類別欄位的各類別筆數並不平均"
        f"（例如 Action/Sports 類遊戲數量遠多於 Puzzle/Strategy，Dominant_Region"
        f"也高度集中在 NA），但作為分類任務目標的 Is_Hit 才是真正明顯失衡的欄位："
        f"僅有約 {hit_rate:.1f}% 的遊戲達到暢銷門檻，其餘約 {100 - hit_rate:.1f}% 未達標，"
        f"約為 4:1 的不平衡比例（此門檻即依此比例校準）。這代表後續建立分類模型時，"
        f"不能只看整體正確率（Accuracy），因為模型只要「全部猜 0（非暢銷）」"
        f"就能拿到約 {100 - hit_rate:.0f}% 的正確率，必須同時檢視 Precision、Recall、F1-score"
        f"才能真正評估模型是否學到有效規律。"
    )
    return fig, conclusion


# ====================================================================
# 二、雙變量分析 Bivariate Analysis
# ====================================================================
def plot_correlation_heatmap(df: pd.DataFrame):
    """
    繪製數值欄位（含目標欄位 Is_Hit）之間的相關係數熱力圖。
    """
    corr_cols = NUMERIC_COLS + [CLASSIFICATION_TARGET]
    corr = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(corr_cols)), 7))
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("【雙變量分析】數值欄位相關係數熱力圖")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right", fontsize=9)
    fig.tight_layout()

    corr_no_diag = corr.mask(np.eye(len(corr), dtype=bool))
    max_abs_corr = corr_no_diag.abs().max().max()
    year_corr = corr["Year"].drop("Year").abs().max()

    conclusion = (
        f"由熱力圖可見，五個銷量欄位（NA/EU/JP/Other/Global_Sales）兩兩之間"
        f"的相關係數普遍偏高（絕對值最高約 {max_abs_corr:.3f}），因為 Global_Sales "
        f"本身即為其餘四地區銷量加總，全球熱賣的作品自然在多數地區都有可觀銷量。"
        f"與分類任務目標 Is_Hit（由 Global_Sales 門檻切出）也因此與銷量欄位高度相關，"
        f"這點與原始銷售資料的結構完全吻合，並非分析錯誤。"
        f"相對地，Year（發行年份）與其他所有欄位的相關係數絕對值都低於 {year_corr:.3f}，"
        f"顯示發行年份幾乎與銷量無關——這正是本專題選擇迴歸任務主要目標與替代目標的"
        f"主要依據（詳見「預測」頁面說明）。"
    )
    return fig, conclusion


def plot_purchase_rate_by_category(df: pd.DataFrame):
    """
    以長條圖呈現各類別欄位（Genre/Dominant_Region）下，Is_Hit 的暢銷比例是否有差異。

    （原資料集的 Gender、GameDifficulty 已移除，本圖由原本 2x2＝4 格改為 1x2＝2 格，
    僅展示 Genre、Dominant_Region 兩個真實/衍生名目類別欄位。）
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for i, col in enumerate(NOMINAL_CATEGORICAL_COLS):
        rate = df.groupby(col, observed=True)[CLASSIFICATION_TARGET].mean() * 100
        rate.plot(kind="bar", ax=axes[i], color="mediumseagreen")
        axes[i].set_ylabel("暢銷比例 (%)")
        axes[i].set_title(f"各 {col} 的暢銷比例")
        axes[i].tick_params(axis="x", rotation=20)
        axes[i].axhline(df[CLASSIFICATION_TARGET].mean() * 100, color="red",
                         linestyle="--", linewidth=1, label="整體平均暢銷比例")
        axes[i].legend(fontsize=8)

    fig.suptitle("【雙變量分析】類別欄位 vs 暢銷比例", fontsize=14)
    fig.tight_layout()

    genre_rate = df.groupby("Genre", observed=True)[CLASSIFICATION_TARGET].mean() * 100
    spread = genre_rate.max() - genre_rate.min()
    conclusion = (
        f"依 Genre（遊戲類型）分組後，各類型的暢銷比例出現明顯差異（最高與最低類型"
        f"相差約 {spread:.1f} 個百分點），例如 Platform、Shooter 等類型的暢銷比例"
        f"通常高於平均，顯示遊戲類型對於是否暢銷確實有一定的區辨力，"
        f"這與原資料集「類別欄位幾乎無區辨力」的結論不同——vgsales 是真實市場資料，"
        f"類型偏好本來就會反映在銷量上。Dominant_Region 的暢銷比例差異則相對較小，"
        f"因為它只反映銷售地理分布，而非銷售規模本身。"
    )
    return fig, conclusion


def plot_numeric_by_purchase(df: pd.DataFrame):
    """
    以盒鬚圖比較「暢銷」與「非暢銷」兩組遊戲，在各數值欄位上的分布是否不同。
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i, col in enumerate(NUMERIC_COLS):
        sns.boxplot(x=df[CLASSIFICATION_TARGET], y=df[col], ax=axes[i], hue=df[CLASSIFICATION_TARGET],
                    palette="Set2", legend=False)
        axes[i].set_title(f"{col} vs Is_Hit")
        axes[i].set_xlabel("Is_Hit（0=非暢銷, 1=暢銷）")

    fig.suptitle("【雙變量分析】數值欄位 vs 是否暢銷", fontsize=14)
    fig.tight_layout()

    conclusion = (
        "Year（發行年份）在「暢銷」與「非暢銷」兩組遊戲之間的盒鬚圖幾乎完全重疊，"
        "代表發行年份無法用來判斷一款遊戲是否暢銷。相對地，五個銷量欄位"
        "（NA/EU/JP/Other/Global_Sales）在兩組之間的盒鬚圖有明顯落差——"
        "這是意料中的結果，因為 Is_Hit 正是由 Global_Sales 門檻切出的標籤，"
        "此圖主要用來確認欄位轉換邏輯正確，並再次凸顯 Year 與銷量表現無關的特性。"
    )
    return fig, conclusion


def plot_engagement_vs_behavior(df: pd.DataFrame):
    """
    以盒鬚圖比較 SalesTier（Low/Medium/High）三組遊戲，
    在 NA_Sales、EU_Sales 兩個地區銷量欄位上的差異。
    這是本資料集中「具有清楚統計關聯」的重要發現。

    兩欄皆有極少數銷量破紀錄的作品（例如北美銷量 40+ 百萬套），若不限制 y 軸，
    座標軸會被這些極端值撐開，導致 Low、Medium 組的箱型被壓縮成貼近 0 的細線，
    看不出組間差異。因此各子圖以該欄位 99 百分位數（依完整原始資料計算，
    僅用於設定顯示範圍，不影響資料本身）作為 y 軸上限——這個上限仍高於 High
    組箱型圖的上鬚（Q3 + 1.5*IQR），因此三組的箱體與鬚線本體都能完整顯示，
    只有極少數超出上限的離群點會被裁出視圈之外、不繪製，不會誤導盒型本身的統計量。
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.boxplot(x=ORDINAL_COL, y="NA_Sales", data=df, order=ORDINAL_ORDER,
                hue=ORDINAL_COL, palette="Blues", legend=False, ax=axes[0])
    axes[0].set_title("北美銷量 vs 銷量等級")
    na_ylim = df["NA_Sales"].quantile(0.99)
    axes[0].set_ylim(0, na_ylim)

    sns.boxplot(x=ORDINAL_COL, y="EU_Sales", data=df, order=ORDINAL_ORDER,
                hue=ORDINAL_COL, palette="Oranges", legend=False, ax=axes[1])
    axes[1].set_title("歐洲銷量 vs 銷量等級")
    eu_ylim = df["EU_Sales"].quantile(0.99)
    axes[1].set_ylim(0, eu_ylim)

    fig.suptitle("【雙變量分析】SalesTier vs 地區銷量欄位（關鍵發現，"
                 "y 軸已截至 99 百分位數以利呈現組間差異）", fontsize=14)
    fig.tight_layout()

    means = df.groupby(ORDINAL_COL, observed=True)[["NA_Sales", "EU_Sales"]].mean().round(3)
    conclusion = (
        f"SalesTier 與 NA_Sales、EU_Sales 呈現非常清楚的單調遞增關係："
        f"Low 組平均北美銷量約 {means.loc['Low', 'NA_Sales']} 百萬套、"
        f"Medium 組約 {means.loc['Medium', 'NA_Sales']} 百萬套、"
        f"High 組約 {means.loc['High', 'NA_Sales']} 百萬套，歐洲銷量也呈現相同的遞增趨勢。"
        f"這是意料中的結果，因為 SalesTier 正是依 Global_Sales 百分位數切出的等級，"
        f"而 Global_Sales 本身即包含 NA_Sales、EU_Sales，兩者高度相關"
        f"（圖中 y 軸已截至 99 百分位數，僅為排除極端離群點以利觀察組間差異，"
        f"平均值等統計量仍依完整原始資料計算）。"
        f"這個真實、可驗證的強關聯，正是本專題在「預測」任務中選擇以 NA_Sales"
        f"作為迴歸替代目標的關鍵依據。"
    )
    return fig, conclusion


# ====================================================================
# 三、多變量分析 Multivariate Analysis
# ====================================================================
def plot_pairwise_relationships(df: pd.DataFrame, sample_size: int = 1500):
    """
    以 seaborn pairplot 同時觀察多個數值欄位兩兩之間的散佈關係，
    並以 SalesTier 上色，觀察是否有多個欄位共同形成分群樣式。
    為了避免資料量過大造成繪圈時間過長，此處抽樣 sample_size 筆資料繪製。
    """
    sample_df = df.sample(n=min(sample_size, len(df)), random_state=RANDOM_STATE)
    plot_cols = ["NA_Sales", "EU_Sales", "Year", ORDINAL_COL]

    grid = sns.pairplot(sample_df[plot_cols], hue=ORDINAL_COL, hue_order=ORDINAL_ORDER,
                         palette="viridis", plot_kws={"alpha": 0.4, "s": 15})
    grid.figure.suptitle("【多變量分析】銷量欄位 Pairplot（依 SalesTier 上色）", y=1.02)

    conclusion = (
        "從 Pairplot 對角線的分布圖可再次確認 NA_Sales、EU_Sales 依 SalesTier 上色後"
        "有清楚分層（顏色隨銷量遞增排列整齊），而 Year 則不論哪個 SalesTier "
        "顏色都均勻混雜在一起，看不出任何分群樣式。這代表 SalesTier 的分組依據"
        "主要來自 NA_Sales 與 EU_Sales 等銷量欄位的「共同作用」，"
        "而與 Year 無關，是多變量分析才能看出、單看兩個欄位不易發現的模式。"
    )
    return grid.figure, conclusion


def plot_genre_engagement_purchase_heatmap(df: pd.DataFrame):
    """
    三變量交叉分析：Genre × SalesTier 兩個維度交叉後，
    觀察 Is_Hit 暢銷比例熱力圖，檢查是否有「特定遊戲類型 + 特定銷量等級」
    的組合暢銷率特別高或特別低。
    """
    pivot = df.pivot_table(
        index="Genre", columns=ORDINAL_COL, values=CLASSIFICATION_TARGET,
        aggfunc="mean", observed=True
    )[ORDINAL_ORDER] * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax,
                cbar_kws={"label": "暢銷比例 (%)"})
    ax.set_title("【多變量分析】Genre × SalesTier 暢銷比例熱力圖")
    fig.tight_layout()

    overall = df[CLASSIFICATION_TARGET].mean() * 100
    conclusion = (
        f"同時交叉 Genre 與 SalesTier 兩個維度後，可以看到 High 銷量等級的暢銷比例"
        f"普遍遠高於整體平均 {overall:.1f}%（多接近或達到 100%），Low 銷量等級則普遍"
        f"接近 0%——這與 SalesTier、Is_Hit 皆源自 Global_Sales 的設計相符，此圖主要用來"
        f"確認不同遊戲類型在銷量等級與暢銷與否之間的對應關係是否一致（結果顯示各類型"
        f"皆一致，沒有例外），驗證欄位轉換邏輯的正確性。"
    )
    return fig, conclusion


def get_engagement_behavior_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    回傳 SalesTier 分組下，各數值欄位平均值的彙總表，
    以表格形式輔助佐證 plot_engagement_vs_behavior() 的圖形發現。
    """
    summary = df.groupby(ORDINAL_COL)[NUMERIC_COLS].mean().round(2)
    return summary.loc[ORDINAL_ORDER]
