"""
preprocessing.py
=================
【設計思路】
本模組延續原本 player_behavior.py 已完成的資料清理邏輯（資料概況、缺失值檢查、
偽缺失值檢查、重複值檢查、IQR 異常值分析），並將它們「函式化」，讓 CLI 版本
與 Streamlit 版本可以共用同一套清理邏輯，而不是把清理程式碼複製兩份。

在原本的基礎上，本模組額外補齊題目要求但原程式尚未完成的三項：
1. 資料型態確認（check_dtypes）：確認每個欄位的實際 dtype 是否符合預期，
   例如 InGamePurchases 應為整數 0/1、EngagementLevel 應為文字類別，
   避免因型態錯誤（例如數字被讀成字串）而影響後續分析與建模。
2. 資料品質檢查（check_data_quality）：檢查數值欄位是否落在合理範圍
   （例如年齡不應為負數、InGamePurchases 是否只有 0/1 兩種值、
   類別欄位是否出現預期以外的新類別），這是比「缺失值/重複值」更進一步的
   資料品質把關。
3. 異常值視覺化（plot_outliers_boxplot）：把原本文字輸出的 IQR 檢查結果，
   改用盒鬚圖（boxplot）呈現，讓使用者能直觀看到每個數值欄位的分布與異常值位置。

所有函式都「回傳資料」而非直接 print，方便 Streamlit 介面可以自行決定要用
st.write / st.dataframe / st.pyplot 等元件呈現，CLI 版本則可以自行印出。
"""

import pandas as pd

from utils import NUMERIC_COLS, ID_COL, CLASSIFICATION_TARGET, ORDINAL_ORDER


# ------------------------------------------------------------------
# 1. 資料概況檢查
# ------------------------------------------------------------------
def get_data_overview(df: pd.DataFrame) -> dict:
    """
    回傳資料集的基本概況：筆數、欄位數、各欄位型態、記憶體用量、前五筆資料。
    """
    # df.dtypes 內容是 numpy dtype 物件而非字串，轉成 str 才能被 Streamlit/Arrow 正確序列化顯示
    dtypes_df = df.dtypes.astype(str).reset_index()
    dtypes_df.columns = ["欄位名稱", "資料型態"]

    return {
        "shape": df.shape,
        "dtypes_df": dtypes_df,
        "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 ** 2),
        "head": df.head(),
    }


# ------------------------------------------------------------------
# 2. 缺失值檢查（含偽缺失值）
# ------------------------------------------------------------------
def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    方法一：標準缺失值檢查（NaN）。
    回傳每個欄位的缺失值數量與缺失比例。
    """
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)
    result = pd.DataFrame(
        {"缺失值數量": missing_count, "缺失比例(%)": missing_pct}
    )
    return result


def check_fake_null_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    方法二：檢查「偽缺失值」——有些資料集會用字串代表缺失，
    例如 "NA", "N/A", "null", "" 等。這裡只針對類別（文字）欄位檢查，
    因為數值欄位不會有這種「用文字偽裝缺失」的問題。
    """
    fake_null_values = ["NA", "Null", "N/A", "None", "", " ", "?"]
    categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

    records = []
    for col in categorical_cols:
        fake_null_count = df[col].isin(fake_null_values).sum()
        records.append({"欄位名稱": col, "偽缺失值筆數": fake_null_count})

    return pd.DataFrame(records)


# ------------------------------------------------------------------
# 3. 重複值檢查
# ------------------------------------------------------------------
def check_duplicates(df: pd.DataFrame) -> dict:
    """
    檢查一：整列完全重複的資料筆數。
    檢查二：PlayerID（理論上的唯一識別碼）是否有重複。
    """
    full_duplicated = int(df.duplicated().sum())
    id_duplicated = int(df.duplicated(subset=[ID_COL]).sum())

    is_clean = full_duplicated == 0 and id_duplicated == 0

    return {
        "full_duplicated": full_duplicated,
        "id_duplicated": id_duplicated,
        "is_clean": is_clean,
    }


# ------------------------------------------------------------------
# 4. 資料型態確認（新增）
# ------------------------------------------------------------------
def check_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    確認每個欄位的實際型態是否符合「業務邏輯上預期」的型態。
    例如：Is_Hit 雖然是 0/1，但邏輯上代表類別（是否暢銷），
    只是儲存時用整數表示；SalesTier 應為文字類別等。

    回傳一個檢查表，列出：欄位名稱、實際 dtype、預期型態說明、是否符合預期。
    """
    expected = {
        "Rank": ("int64", "識別碼（整數）"),
        "Name": ("object/string", "類別文字"),
        "Platform": ("object/string", "類別文字"),
        "Year": ("int64", "數值（年份）"),
        "Genre": ("object/string", "類別文字"),
        "Publisher": ("object/string", "類別文字"),
        "NA_Sales": ("float64", "數值（浮點數）"),
        "EU_Sales": ("float64", "數值（浮點數）"),
        "JP_Sales": ("float64", "數值（浮點數）"),
        "Other_Sales": ("float64", "數值（浮點數）"),
        "Global_Sales": ("float64", "數值（浮點數）"),
        "Dominant_Region": ("object/string", "類別文字"),
        "SalesTier": ("object/string", "有序類別文字"),
        "Is_Hit": ("int64", "二元類別（以 0/1 儲存）"),
    }

    records = []
    for col, (expected_dtype, note) in expected.items():
        actual_dtype = str(df[col].dtype)
        # object 與新版 pandas 的 string dtype 都視為「文字類別」，故用 in 判斷
        is_ok = actual_dtype in expected_dtype or actual_dtype == expected_dtype
        records.append(
            {
                "欄位名稱": col,
                "實際型態": actual_dtype,
                "預期意義": note,
                "型態是否正常": "正常" if is_ok else "需留意",
            }
        )
    return pd.DataFrame(records)


# ------------------------------------------------------------------
# 5. 資料品質檢查（新增）
# ------------------------------------------------------------------
def check_data_quality(df: pd.DataFrame) -> pd.DataFrame:
    """
    針對「數值是否落在合理範圍」「類別是否為預期選項」做進一步的資料品質把關，
    這是比缺失值/重複值更細緻的檢查，確保資料在邏輯上也是合理的。
    """
    checks = []

    # 發行年份應落在合理範圍（本資料集實際涵蓋 1980~2020）
    invalid_year = int(((df["Year"] < 1970) | (df["Year"] > 2025)).sum())
    checks.append({"檢查項目": "Year 是否介於 1970~2025 之間", "違反筆數": invalid_year})

    # 各地區銷量與全球銷量皆不應為負數
    for col in ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]:
        invalid = int((df[col] < 0).sum())
        checks.append({"檢查項目": f"{col} 是否為非負數", "違反筆數": invalid})

    # Is_Hit 應只有 0 或 1
    invalid_hit = int((~df[CLASSIFICATION_TARGET].isin([0, 1])).sum())
    checks.append({"檢查項目": "Is_Hit 是否僅為 0 或 1", "違反筆數": invalid_hit})

    # SalesTier 應只落在 Low/Medium/High 三種類別
    invalid_tier = int((~df["SalesTier"].isin(ORDINAL_ORDER)).sum())
    checks.append({"檢查項目": "SalesTier 是否僅為 Low/Medium/High", "違反筆數": invalid_tier})

    result = pd.DataFrame(checks)
    result["是否通過"] = result["違反筆數"].apply(lambda x: "通過" if x == 0 else "未通過")
    return result


# ------------------------------------------------------------------
# 6. IQR 異常值分析（沿用原邏輯，函式化並回傳結構化結果）
# ------------------------------------------------------------------
def iqr_outlier_analysis(df: pd.DataFrame, numeric_cols=None) -> pd.DataFrame:
    """
    對每個數值欄位計算 Q1、Q3、IQR、合理範圍上下界，並統計超出範圍的異常值筆數與比例。
    排除 InGamePurchases（0/1 二元類別，不適用 IQR 判斷異常值）。
    """
    cols = numeric_cols if numeric_cols is not None else NUMERIC_COLS
    records = []

    for col in cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        outlier_count = int(outlier_mask.sum())
        outlier_pct = outlier_count / len(df) * 100

        records.append(
            {
                "欄位名稱": col,
                "Q1": round(Q1, 2),
                "Q3": round(Q3, 2),
                "IQR": round(IQR, 2),
                "合理下界": round(lower_bound, 2),
                "合理上界": round(upper_bound, 2),
                "異常值筆數": outlier_count,
                "異常值比例(%)": round(outlier_pct, 2),
            }
        )

    return pd.DataFrame(records)


def plot_outliers_boxplot(df: pd.DataFrame, numeric_cols=None):
    """
    以盒鬚圖（boxplot）視覺化每個數值欄位的分布與異常值，
    對應 iqr_outlier_analysis() 的文字結果，讓使用者能直觀看到異常值的位置。
    回傳 matplotlib 的 Figure 物件，供 CLI（plt.show）或 Streamlit（st.pyplot）使用。
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from utils import setup_matplotlib_chinese

    setup_matplotlib_chinese()
    cols = numeric_cols if numeric_cols is not None else NUMERIC_COLS

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        sns.boxplot(y=df[col], ax=axes[i], color="skyblue")
        axes[i].set_title(f"{col} 盒鬚圖（異常值視覺化）")
        axes[i].set_ylabel(col)

    fig.suptitle("數值欄位 IQR 異常值視覺化檢查", fontsize=14)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# 7. 清理前後缺失值對照圖（新增）
# ------------------------------------------------------------------
def plot_missing_before_after(raw_missing_df: pd.DataFrame, clean_missing_df: pd.DataFrame):
    """
    以並排長條圖呈現「資料清理前 vs 清理後」的缺失值數量對照，補齊題目要求的
    「視覺化呈現資料處理前後差異」項目。

    對應 data_loader.py 的處理方式：Year 缺值直接刪除該筆資料（dropna 後歸零），
    Publisher 缺值以 "Unknown" 補值（同樣歸零），其餘欄位在原始資料中本來就沒有
    缺失值。因此這裡只挑出 raw_missing_df 裡「缺失值數量 > 0」的欄位（也就是
    Year、Publisher）作圖，避免其餘一定是 0 的欄位塞滿版面、稀釋掉真正有意義的對比。
    即使本資料集整體缺失比例本來就低於 2%，這張圖仍能誠實呈現「清理動作確實
    發生」這件事：清理前兩欄位皆有缺值，清理後則皆已歸零，而不是誇大處理前後的
    落差程度。

    參數
    ----
    raw_missing_df : pd.DataFrame
        data_loader.get_raw_missing_report() 的回傳值，index 為欄位名稱，
        需包含「缺失值數量」欄位。
    clean_missing_df : pd.DataFrame
        check_missing_values() 對清理後 df 的回傳值，格式與 raw_missing_df 相同。

    回傳
    ----
    matplotlib.figure.Figure
        清理前 vs 清理後的並排長條圖，供 CLI（plt.show）或 Streamlit（st.pyplot）使用。
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from utils import setup_matplotlib_chinese

    setup_matplotlib_chinese()

    cols_with_missing = raw_missing_df[raw_missing_df["缺失值數量"] > 0].index.tolist()
    before_counts = raw_missing_df.loc[cols_with_missing, "缺失值數量"]
    after_counts = clean_missing_df.loc[cols_with_missing, "缺失值數量"]

    x = np.arange(len(cols_with_missing))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars_before = ax.bar(x - width / 2, before_counts, width, label="清理前", color="mediumseagreen")
    bars_after = ax.bar(x + width / 2, after_counts, width, label="清理後", color="lightcoral")

    label_offset = max(before_counts.max(), 1) * 0.02
    for bars in (bars_before, bars_after):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + label_offset,
                    f"{int(height)}", ha="center", va="bottom", fontsize=10)

    ax.set_ylim(0, max(before_counts.max(), after_counts.max(), 1) * 1.2)

    ax.set_xticks(x)
    ax.set_xticklabels(cols_with_missing)
    ax.set_xlabel("欄位名稱")
    ax.set_ylabel("缺失值筆數")
    ax.set_title("資料清理前後缺失值數量對比")
    ax.legend()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# 8. 整合報告：一次執行所有清理檢查
# ------------------------------------------------------------------
def run_full_cleaning_report(df: pd.DataFrame) -> dict:
    """
    整合以上所有檢查，回傳一份完整的資料清理報告（dict），
    供 app.py「資料清理結果」頁面一次取用，也可供 CLI 一次印出所有結果。
    """
    return {
        "overview": get_data_overview(df),
        "missing": check_missing_values(df),
        "fake_null": check_fake_null_values(df),
        "duplicates": check_duplicates(df),
        "dtypes": check_dtypes(df),
        "quality": check_data_quality(df),
        "outliers": iqr_outlier_analysis(df),
    }


if __name__ == "__main__":
    # 讓本模組也能單獨以 CLI 執行，重現原本 player_behavior.py 的文字輸出效果
    from data_loader import load_data
    from utils import print_section

    df = load_data()

    print_section("資料概況")
    overview = get_data_overview(df)
    print(f"資料筆數/欄位數：{overview['shape']}")
    print(overview["dtypes_df"])

    print_section("缺失值檢查")
    print(check_missing_values(df))

    print_section("偽缺失值檢查")
    print(check_fake_null_values(df))

    print_section("重複值檢查")
    print(check_duplicates(df))

    print_section("資料型態確認")
    print(check_dtypes(df))

    print_section("資料品質檢查")
    print(check_data_quality(df))

    print_section("IQR 異常值分析")
    print(iqr_outlier_analysis(df))
