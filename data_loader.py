"""
data_loader.py
===============
【設計思路】
專案中唯一負責「讀取原始資料」的模組。集中管理讀檔邏輯有兩個好處：
1. 未來若資料來源改變（例如換成資料庫、換一份新的 CSV），只需要修改這支檔案，
   其他模組（preprocessing.py、eda.py…）完全不用更動。
2. 搭配 Streamlit 使用時，可以在這裡加上 @st.cache_data（在 app.py 中包一層），
   避免每次使用者切換頁面就重新讀取一次 CSV，拖慢介面反應速度。

本模組只做「讀取」與「基本型態轉換」，不做任何清理或分析，
清理與分析邏輯放在 preprocessing.py、eda.py，維持單一職責。

【資料集更換說明】改用 vgsales.csv（電玩銷售資料，每列＝一款遊戲）後，
與舊資料集不同，這份資料「真的」存在缺失值（Year 缺 271 筆、Publisher 缺 58 筆），
且沒有現成的 Dominant_Region / SalesTier / Is_Hit 欄位（詳見 utils.py 常數註解）。
為了讓 preprocessing.py、eda.py、model.py 等下游模組維持「拿到的 df 已可直接分析」
的原有假設（不需要逐一修改下游程式碼），這裡在 load_data() 內把「必要的缺失值
處理」與「三個由真實數值衍生的欄位」一併做掉，其餘模組不用感知這個變化。
（真正的缺失值檢查報告改為讀取未經處理的原始檔案，見 get_raw_missing_report()，
讓「資料清理結果」頁面仍能誠實呈現原始資料真正的缺失值狀況。）
"""

import pandas as pd

from utils import DATA_PATH


def _add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    依真實銷售數字衍生三個新欄位，扮演舊資料集對應欄位的角色（詳見 utils.py）：
    - Dominant_Region：四個地區銷量中最高者（扮演 Location 的角色）
    - SalesTier：Global_Sales 依百分位數（Quantile）切出的 Low/Medium/High
      （扮演 EngagementLevel 的角色）。銷量欄位右偏嚴重（多數遊戲銷量集中在
      極低區間，僅少數作品銷量特別突出），若採均等三分位（各 33%），Low、
      Medium 兩組會被壓縮在極窄的低銷量區間，盒鬚圖幾乎沒有變異可比較；
      改採不均等切點（後 50% = Low、中間 30% = Medium、前 20% = High），
      讓三組在銷量規模上都涵蓋足夠寬度的樣本，比較才有意義。
    - Is_Hit：Global_Sales 是否達到 0.6（60 萬套）以上的暢銷門檻（扮演 InGamePurchases 的角色）
    """
    df = df.copy()

    region_cols = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]
    region_names = {"NA_Sales": "NA", "EU_Sales": "EU", "JP_Sales": "JP", "Other_Sales": "Other"}
    df["Dominant_Region"] = df[region_cols].idxmax(axis=1).map(region_names)

    df["SalesTier"] = pd.qcut(
        df["Global_Sales"], q=[0, 0.5, 0.8, 1.0], labels=["Low", "Medium", "High"]
    ).astype(str)

    df["Is_Hit"] = (df["Global_Sales"] >= 0.6).astype(int)

    return df


def load_data(path: str = None) -> pd.DataFrame:
    """
    讀取電玩銷售資料集，並完成「必要」的缺失值處理與欄位衍生
    （詳見本檔案頂部【資料集更換說明】），回傳可直接供後續分析/建模使用的資料表。

    參數
    ----
    path : str, optional
        CSV 檔案路徑，預設為 None，此時使用 utils.DATA_PATH（也就是與本專案
        資料夾放在一起的 vgsales.csv）。

    回傳
    ----
    pd.DataFrame
        清理後的資料表（已處理缺失值、已加入衍生欄位）。
    """
    csv_path = path if path is not None else DATA_PATH
    df = pd.read_csv(csv_path)

    # Year 為建模所需的數值欄位（同時也是迴歸主目標），缺值無法合理填補，予以刪除
    df = df.dropna(subset=["Year"]).reset_index(drop=True)
    df["Year"] = df["Year"].astype(int)
    # Publisher 未用於本專案的建模欄位，僅作資料集瀏覽用途，缺值填 Unknown 即可
    df["Publisher"] = df["Publisher"].fillna("Unknown")

    df = _add_derived_columns(df)
    return df


def get_raw_missing_report() -> pd.DataFrame:
    """
    重新讀取「未經任何清理」的原始 CSV，回傳各欄位缺失值統計，
    供 Streamlit「資料清理結果」頁面誠實呈現原始資料的真實缺失值狀況
    （load_data() 回傳的資料已經過清理，缺失值統計會全部歸零，無法反映真實情況）。
    """
    raw = pd.read_csv(DATA_PATH)
    missing_count = raw.isnull().sum()
    missing_pct = (missing_count / len(raw) * 100).round(2)
    return pd.DataFrame({"缺失值數量": missing_count, "缺失比例(%)": missing_pct})


def get_column_description() -> pd.DataFrame:
    """
    回傳資料集「欄位說明表」，用於 Streamlit「資料集介紹」頁面，
    讓使用者一眼看懂每個欄位代表的意義，不需要另外查資料集文件。
    """
    description = {
        "Rank": "依全球銷量排序的名次（僅作識別用途，不具分析意義）",
        "Name": "遊戲名稱",
        "Platform": "遊戲發行平台（如 Wii、NES、PS3 等）",
        "Year": "遊戲發行年份",
        "Genre": "遊戲類型（Sports / Platform / Racing / Role-Playing 等 12 類）",
        "Publisher": "發行商",
        "NA_Sales": "北美地區銷量（百萬套）",
        "EU_Sales": "歐洲地區銷量（百萬套）",
        "JP_Sales": "日本地區銷量（百萬套）",
        "Other_Sales": "其他地區銷量（百萬套）",
        "Global_Sales": "全球總銷量（百萬套）",
        "Dominant_Region": "【衍生欄位】四個地區中銷量最高者（NA / EU / JP / Other）",
        "SalesTier": "【衍生欄位】依 Global_Sales 百分位數切出的銷量等級"
                     "（後 50% = Low / 中間 30% = Medium / 前 20% = High）",
        "Is_Hit": "【衍生欄位】是否為暢銷作品（Global_Sales ≥ 0.6 百萬套，0=否、1=是）",
    }
    return pd.DataFrame(
        {"欄位名稱": list(description.keys()), "說明": list(description.values())}
    )
