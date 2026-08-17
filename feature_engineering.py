"""
feature_engineering.py
========================
【設計思路】
本模組負責把「乾淨但仍是原始型態」的資料，轉換成機器學習模型看得懂的數值矩陣，
主要包含兩大類工作：

1. 類別變數編碼（Encoding）
   - Genre、Dominant_Region：無大小順序關係的名目類別 →
     使用 One-Hot Encoding（pd.get_dummies），避免模型誤判類別之間有大小關係
     （例如把 Action=0, RPG=1, Sports=2 這種編碼方式會讓模型誤以為 Sports > Action）。
     （原資料集中的 Gender、GameDifficulty 在 vgsales.csv 中找不到合理的替代欄位，
     已依專案決策移除，詳見 utils.py 常數註解。）
   - SalesTier：Low < Medium < High，具有明確大小順序關係 →
     使用 Ordinal / Label Encoding（0/1/2），保留其順序資訊，這對於後續把
     SalesTier 當作「迴歸任務替代方案」的預測特徵尤其重要
     （詳見 model.py 對 NA_Sales 迴歸的說明）。

2. 數值特徵縮放（Scaling）
   【資料集更換說明】改用 vgsales.csv 後，六個數值欄位（Year、NA_Sales、EU_Sales、
   JP_Sales、Other_Sales、Global_Sales）當中，五個銷量欄位的偏態係數其實偏高
   （右偏、有真實的高銷量極端值，詳見 eda.py 單變量分析），與原資料集「均勻分布、
   無離群值」的情況不同。但這些數值範圍差異（Year 落在 1980~2020，銷量欄位多在
   0~80 之間）仍然使 MinMaxScaler 對 KNN、KMeans 這類「依賴距離計算」的演算法
   有其必要性（避免數值範圍大的欄位主宰距離計算），因此維持原本的 MinMaxScaler
   設計不變，僅在 eda.py 的討論中誠實呈現新資料集的偏態特性。
   本模組預設使用 MinMaxScaler，但保留 method 參數，讓需要 StandardScaler
   的模型（例如 Logistic Regression 對常態假設較敏感時）也能彈性切換。

   ⚠️ 重要原則：Scaler 必須「只用訓練集 fit，然後同時 transform 訓練集與測試集」，
   絕對不能用全部資料 fit，否則會有 Data Leakage（測試集的統計資訊滲入訓練過程）。
   因此本模組的 scale_numeric_features() 設計成分別傳入 train/test 兩份資料。
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from utils import NOMINAL_CATEGORICAL_COLS, ORDINAL_COL, ORDINAL_ORDER, NUMERIC_COLS, ID_COL, NON_FEATURE_COLS


# ------------------------------------------------------------------
# 1. 類別變數編碼
# ------------------------------------------------------------------
def ordinal_encode_engagement(df: pd.DataFrame) -> pd.DataFrame:
    """
    對有序類別欄位 SalesTier 做 Ordinal Encoding，
    依 Low < Medium < High 的順序編碼為 0/1/2，保留大小關係資訊。
    """
    df = df.copy()
    mapping = {level: idx for idx, level in enumerate(ORDINAL_ORDER)}
    df[ORDINAL_COL] = df[ORDINAL_COL].map(mapping)
    return df


def onehot_encode_nominal(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """
    對無序類別欄位（Location、GameGenre、GameDifficulty）做 One-Hot Encoding。
    使用 drop_first=True 避免虛擬變數陷阱（Dummy Variable Trap，
    即 One-Hot 後的欄位彼此線性相依，對線性模型如 Logistic Regression 影響較大）。
    """
    cols = cols if cols is not None else NOMINAL_CATEGORICAL_COLS
    df = pd.get_dummies(df, columns=cols, drop_first=True)
    return df


def build_feature_matrix(df: pd.DataFrame, drop_cols=None) -> pd.DataFrame:
    """
    整合以上所有編碼步驟，把原始資料轉換成「純數值」的特徵矩陣：
    1. 排除識別碼欄位（Rank）與呼叫端指定要排除的欄位（例如當次任務的目標欄位）
    2. SalesTier → Ordinal Encoding
    3. Genre / Dominant_Region → One-Hot Encoding

    回傳的 DataFrame 所有欄位皆為數值型態，可直接餵入 Scikit-learn 模型
    （欲進行 Scaling 的欄位仍需另外呼叫 scale_numeric_features()）。
    """
    drop_cols = drop_cols if drop_cols is not None else []
    working = df.drop(columns=[ID_COL] + NON_FEATURE_COLS + drop_cols, errors="ignore")

    if ORDINAL_COL in working.columns:
        working = ordinal_encode_engagement(working)
    working = onehot_encode_nominal(working)

    return working


# ------------------------------------------------------------------
# 2. 數值特徵縮放
# ------------------------------------------------------------------
def get_scaler(method: str = "minmax"):
    """
    依指定方法回傳對應的 Scaler 物件。
    預設使用 MinMaxScaler，理由詳見本檔案頂部說明
    （資料偏態係數趨近 0、皆有明確上下界、無極端離群值，適合縮放到 [0,1]）。
    """
    if method == "minmax":
        return MinMaxScaler()
    elif method == "standard":
        return StandardScaler()
    else:
        raise ValueError("method 僅支援 'minmax' 或 'standard'")


def scale_numeric_features(X_train: pd.DataFrame, X_test: pd.DataFrame = None,
                            numeric_cols=None, method: str = "minmax"):
    """
    對數值欄位做縮放，僅使用訓練集 fit，避免測試集資訊外洩（Data Leakage）。

    參數
    ----
    X_train : 訓練集特徵矩陣（會被回傳一份縮放後的複本，原始資料不受影響）
    X_test  : 測試集特徵矩陣，可為 None（例如分群任務沒有 train/test 切分時）
    numeric_cols : 要縮放的數值欄位清單，預設為 utils.NUMERIC_COLS 中仍存在於
                   X_train 欄位裡的欄位（因為部分任務中，目標欄位可能就是其中之一，
                   已被排除在特徵矩陣之外）
    method : 'minmax'（預設）或 'standard'

    回傳
    ----
    (X_train_scaled, X_test_scaled, scaler)
    若 X_test 為 None，則 X_test_scaled 也回傳 None。
    """
    cols = numeric_cols if numeric_cols is not None else \
        [c for c in NUMERIC_COLS if c in X_train.columns]

    scaler = get_scaler(method)

    X_train_scaled = X_train.copy()
    X_train_scaled[cols] = scaler.fit_transform(X_train[cols])

    X_test_scaled = None
    if X_test is not None:
        X_test_scaled = X_test.copy()
        X_test_scaled[cols] = scaler.transform(X_test[cols])

    return X_train_scaled, X_test_scaled, scaler


def build_single_row_features(input_dict: dict, reference_columns, scaler,
                               numeric_cols=None) -> pd.DataFrame:
    """
    給 Streamlit 互動表單使用：把使用者手動輸入的單筆玩家資料（dict），
    轉換成與訓練時「完全相同欄位、相同順序、相同縮放方式」的特徵矩陣，
    才能正確餵給已訓練好的模型做預測。

    步驟：
    1. 用同一套 build_feature_matrix() 編碼邏輯處理這一筆資料
       （Label/Ordinal/One-Hot Encoding）。
    2. 由於單一筆資料做 One-Hot 後，只會產生「該筆資料所屬類別」的欄位，
       缺少的類別欄位一律補 0，並用 reference_columns（訓練時的欄位清單）
       重新對齊欄位順序，確保與訓練時的特徵矩陣結構完全一致。
    3. 用「訓練時 fit 好的 scaler」（而非重新 fit 一個新的）做數值欄位縮放，
       避免用單一筆資料 fit 出無意義的縮放結果。
    """
    row_df = pd.DataFrame([input_dict])
    features = build_feature_matrix(row_df)
    features = features.reindex(columns=reference_columns, fill_value=0)

    cols = numeric_cols if numeric_cols is not None else \
        [c for c in NUMERIC_COLS if c in features.columns]
    features[cols] = scaler.transform(features[cols])

    return features
