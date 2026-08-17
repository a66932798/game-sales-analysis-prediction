"""
utils.py
========
【設計思路】
本模組存放整個專案共用的「基礎設施」：
1. 路徑常數：讓所有模組都能用同一個方式找到 CSV 檔案位置，
   不必在每支程式重複寫死絕對路徑。
2. 隨機種子常數：讓 train_test_split、KMeans、各模型的隨機性可以重現，
   方便老師/助教重跑程式時得到相同結果。
3. 中文字型設定：Matplotlib 預設不支援中文，圖表中文會變成方框，
   因此集中寫一個函式，讓 eda.py、visualization.py 都呼叫同一份設定。
4. 欄位分類常數：把數值欄位、類別欄位、目標欄位…等清單集中管理，
   避免各模組各自寫一份、容易寫錯或不一致。
5. 一些印出區塊標題、格式化數字的小工具函式，純粹是為了讓 CLI 輸出更好讀。
"""

import os
import matplotlib.pyplot as plt


# ------------------------------------------------------------------
# 路徑設定
# ------------------------------------------------------------------
# 以「本檔案所在資料夾」為基準，這樣不論使用者從哪個工作目錄執行程式，
# 都能正確找到 CSV，不需要使用絕對路徑寫死。
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "vgsales.csv")

# 離線訓練/評估結果存放資料夾（由 train_model.py 產生，app.py 僅讀取，不重新運算）
MODELS_DIR = os.path.join(BASE_DIR, "models")


# ------------------------------------------------------------------
# 隨機種子（確保結果可重現）
# ------------------------------------------------------------------
RANDOM_STATE = 42


# ------------------------------------------------------------------
# 欄位分類（集中管理，各模組共用）
# ------------------------------------------------------------------
# 【資料集更換說明】原資料集 online_gaming_behavior_insights.csv 為玩家行為資料
# （每列＝一位玩家），已改為 vgsales.csv 電玩銷售資料（每列＝一款遊戲）。
# 以下常數依相同「角色」對應到新資料集中最合適的真實欄位（詳見各常數註解），
# 其餘模組（preprocessing.py、eda.py、model.py…）皆透過這些常數取用欄位，
# 不需要逐一修改欄位名稱。

# 識別碼欄位：不具備任何分析意義，建模時一律排除
ID_COL = "Rank"

# 原始資料中「未被本專案分析採用」的欄位：Name（遊戲名稱，識別文字，非分析特徵）、
# Platform / Publisher（類別基數過高：31 / 578 種，且原資料集的對應角色
# 〔Gender、GameDifficulty〕已依專案決策移除，不勉強湊數），建模時一併排除，
# 避免這些高基數文字欄位以未編碼的原始字串型態混入特徵矩陣。
NON_FEATURE_COLS = ["Name", "Platform", "Publisher"]

# 數值型欄位（可做 IQR 異常值分析、標準化）
# Year：遊戲發行年份（唯一非銷售額的數值欄位，經檢驗與其他欄位相關係數皆很低，
#       扮演原本 Age 的角色）
# NA_Sales/EU_Sales/JP_Sales/Other_Sales/Global_Sales：北美/歐洲/日本/其他地區/全球
#       銷售量（百萬套），扮演原本行為數值欄位（PlayTimeHours 等）的角色
NUMERIC_COLS = [
    "Year",
    "NA_Sales",
    "EU_Sales",
    "JP_Sales",
    "Other_Sales",
    "Global_Sales",
]

# 名目類別欄位（無大小順序關係，適合 One-Hot Encoding）
# Genre：遊戲類型（扮演原本 GameGenre 的角色）
# Dominant_Region：該遊戲四個地區中銷量最高的地區（由 data_loader.py 依真實銷售數字
#       計算而得，扮演原本 Location 的角色）
# 原本的 Gender、GameDifficulty 在 vgsales.csv 中找不到任何合理的替代欄位
# （沒有任何欄位帶有二元性別或難度語意），依使用者指示予以移除，不做牽強替代。
NOMINAL_CATEGORICAL_COLS = ["Genre", "Dominant_Region"]

# 有序類別欄位（有大小順序關係，適合 Label/Ordinal Encoding）
# SalesTier：依 Global_Sales 百分位數切割出 Low（後 50%）/Medium（中間 30%）/
#       High（前 20%），扮演原本
#       EngagementLevel 的角色（同樣是由真實數值切出的有序等級，而非憑空捏造）
ORDINAL_COL = "SalesTier"
ORDINAL_ORDER = ["Low", "Medium", "High"]

# 分類任務目標欄位（0/1 二元類別，不適用 IQR 判斷異常值）
# Is_Hit：Global_Sales 是否達到 60 萬套以上的「暢銷」門檻，扮演原本
#       InGamePurchases 的角色；此門檻經實測可讓正負類別比例維持在約 2:8，
#       與原資料集的失衡程度相近，因此分類任務「以 F1-score 而非 Accuracy
#       選拔模型」的分析邏輯得以完整保留
CLASSIFICATION_TARGET = "Is_Hit"

# 迴歸任務原始目標欄位（依題目要求，需先嘗試以此欄位建立回歸模型）
# Year：經實測與其他數值欄位相關係數皆低（詳見 EDA），近乎統計獨立，
#       如實複現原本 PlayTimeHours「難以預測」的故事
REGRESSION_TARGET_PRIMARY = "Year"

# 迴歸任務替代目標欄位（若主要目標不適合，改用此欄位，詳見 model.py 說明）
# NA_Sales：經實測與其他地區銷量、Global_Sales 有中高度相關，
#       如實複現原本 SessionsPerWeek「確實可預測」的故事
REGRESSION_TARGET_ALTERNATIVE = "NA_Sales"

# 分類任務額外排除欄位：Is_Hit 是由 Global_Sales 門檻直接切出的標籤，
# SalesTier 同樣由 Global_Sales 切出，若把這些「已經包含答案」的銷售額欄位
# 也當作分類特徵，會造成資料外洩（data leakage），使分類淪為毫無意義的
# 近乎 100% 正確率。因此分類任務額外排除這些欄位，僅使用「遊戲發行時就已知、
# 尚未看到實際銷量」的 Year、Genre、Dominant_Region 作為特徵，
# 這樣才是誠實、有意義的「能否提前預測一款遊戲會不會暢銷」問題
# （分群、迴歸任務不受影響，因為那些任務本來就需要用到銷售數字本身）。
CLASSIFICATION_EXTRA_DROP_COLS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales", "SalesTier"]


# ------------------------------------------------------------------
# 中文字型設定
# ------------------------------------------------------------------
def setup_matplotlib_chinese():
    """
    設定 Matplotlib 中文字型，避免圖表中的中文標題/座標軸文字顯示成方框亂碼。
    依序嘗試常見的中文字型名稱，找到系統上有的字型即可（找不到也不會噴錯，
    只是退回系統預設字型，中文可能顯示不完整）。
    """
    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",   # Windows 內建繁體中文字型（微軟正黑體）
        "Microsoft YaHei",      # Windows 內建簡體中文字型
        "Noto Sans CJK TC",
        "PingFang TC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "DejaVu Sans",
    ]
    # 讓負號可以正常顯示（中文字型設定後，負號常會變成方框）
    plt.rcParams["axes.unicode_minus"] = False


# ------------------------------------------------------------------
# 小工具函式
# ------------------------------------------------------------------
def print_section(title: str):
    """在 CLI 輸出時印出統一格式的區塊標題，方便閱讀 terminal 輸出。"""
    print("\n" + "=" * 80)
    print(f"【{title}】")
    print("=" * 80)


def format_pct(count: int, total: int) -> str:
    """把「筆數/總數」格式化成百分比字串，統一小數點位數。"""
    if total == 0:
        return "0.00%"
    return f"{count / total * 100:.2f}%"
