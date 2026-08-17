"""
model.py
=========
【設計思路】
本模組是整個專題的核心建模邏輯，依題目要求建立三種分析任務：

1. 分類（Classification）：預測 Is_Hit（遊戲是否為暢銷作品）
2. 分群（Clustering）：以 MiniBatchKMeans 對遊戲的地區銷售表現進行分群
3. 預測（Regression）：以 Year（發行年份）為目標建立回歸模型

在實際嘗試以 Year 建立回歸模型之前，我們先在 eda.py 的相關係數
熱力圖分析中發現一個關鍵事實：**Year 與資料集中其他數值欄位的
相關係數絕對值都低於 0.2**，代表它與各地區銷量在統計上幾乎互相獨立
（遊戲愈晚發行，並不代表賣得愈多或愈少）。這意味著不論用什麼演算法，
都很難從其他欄位「學到」Year 的規律。

因此本模組對「預測」任務採取以下處理方式（對應題目「若不適合，需說明原因並
提出合理替代方案」的要求）：
    (a) 仍然完整建立 Year 的回歸模型（多種演算法），並老實呈現其
        R² 明顯偏低（線性模型約 0.15，即使是能捕捉非線性訊號的 Random Forest
        也僅約 0.4，遠不及替代目標）的結果，用「實證」而非「僅憑猜測」
        的方式證明這個目標難以可靠預測，這本身就是一個誠實且有價值的資料分析結論。
    (b) 提出替代方案：在 EDA 階段我們額外發現全球銷量（Global_Sales）與
        各地區銷量（NA_Sales、EU_Sales、JP_Sales、Other_Sales）之間存在
        清楚的高度相關（因為 Global_Sales 本身即為各地區銷量加總），
        遠高於 Year 與任何欄位的關係。因此我們改以「NA_Sales」（北美銷量）
        作為替代的迴歸目標，納入其他地區銷量與 SalesTier 等特徵，
        建立起真正「有訊號可學」的回歸模型，藉此對比出兩者的天壤之別，
        也讓學生完整體會「資料是否支持某項分析」這件事必須先經過驗證，
        而不能想當然爾地直接套用演算法。

三個任務都採用相同的比較邏輯：訓練多個常見演算法 → 以適合的指標評估 →
挑出表現最好的模型並說明原因。
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score, silhouette_score,
)

from utils import (
    RANDOM_STATE, NUMERIC_COLS, CLASSIFICATION_TARGET,
    REGRESSION_TARGET_PRIMARY, REGRESSION_TARGET_ALTERNATIVE, ORDINAL_COL,
    CLASSIFICATION_EXTRA_DROP_COLS,
)
from feature_engineering import build_feature_matrix, scale_numeric_features


# ====================================================================
# 一、分類任務：預測 Is_Hit
# ====================================================================
def prepare_classification_data(df: pd.DataFrame, test_size: float = 0.2,
                                 scale_method: str = "minmax"):
    """
    準備分類任務的訓練/測試資料。
    採用 stratify=y 分層抽樣，確保訓練集與測試集維持相同的暢銷/非暢銷比例
    （原始資料約 4:1 失衡，若不分層可能導致某一組樣本比例失真）。

    【資料外洩防範】Is_Hit 是由 Global_Sales 門檻直接切出的標籤，SalesTier 同樣
    由 Global_Sales 切出，因此額外排除 CLASSIFICATION_EXTRA_DROP_COLS（所有銷售額
    欄位與 SalesTier），只用 Year、Genre、Dominant_Region 作為特徵，避免模型
    「直接看到答案」而失去分類任務的意義。
    """
    y = df[CLASSIFICATION_TARGET]
    X = build_feature_matrix(df, drop_cols=[CLASSIFICATION_TARGET] + CLASSIFICATION_EXTRA_DROP_COLS)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    X_train_scaled, X_test_scaled, scaler = scale_numeric_features(
        X_train, X_test, method=scale_method
    )
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def get_classification_models() -> dict:
    """
    定義四種常見分類演算法，作為基礎比較組：
    - Logistic Regression：線性模型，可解釋性高，適合作為基準（baseline）
    - Decision Tree：可處理非線性關係，容易過度配適，故限制樹深度
    - Random Forest：多棵決策樹的集成模型，通常較單一決策樹穩健
    - KNN：依樣本距離分類，對特徵縮放（Scaling）較敏感，故本模組已預先做 MinMax 縮放
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(n_neighbors=15),
    }


def get_balanced_classification_models() -> dict:
    """
    額外提供 class_weight='balanced' 的版本，讓模型在訓練時對「少數類別（暢銷=1）」
    給予更高權重，用於示範「類別不平衡」的常見處理手法，並與未加權版本比較
    Recall 是否有所提升（雖然預期整體訊號仍然薄弱，但這是正確的分析思路示範）。
    """
    return {
        "Logistic Regression (balanced)": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE,
            class_weight="balanced"
        ),
    }


def train_and_evaluate_classification(X_train, X_test, y_train, y_test, include_balanced=True):
    """
    訓練所有分類模型並計算 Accuracy、Precision、Recall、F1-score、混淆矩陣。
    因目標變數失衡（約 80% / 20%），Precision/Recall/F1 皆以「暢銷=1（少數類別）」
    為正類別計算，比單看 Accuracy 更能反映模型是否真的學到有效規律。
    """
    models = get_classification_models()
    if include_balanced:
        models.update(get_balanced_classification_models())

    results = []
    fitted_models = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        results.append({
            "模型": name, "Accuracy": round(acc, 4), "Precision": round(prec, 4),
            "Recall": round(rec, 4), "F1-score": round(f1, 4),
        })
        fitted_models[name] = model
        predictions[name] = {"y_pred": y_pred, "cm": cm}

    results_df = pd.DataFrame(results)
    return results_df, fitted_models, predictions


def select_best_classification_model(results_df: pd.DataFrame) -> dict:
    """
    以 F1-score 作為選拔最佳模型的依據（而非 Accuracy），
    因為在類別失衡的情境下，Accuracy 容易被多數類別「灌水」，
    F1-score 同時考量 Precision 與 Recall，較能反映模型對少數類別（暢銷作品）
    的辨識能力。回傳最佳模型名稱與其各項指標。
    """
    best_row = results_df.sort_values("F1-score", ascending=False).iloc[0]
    return best_row.to_dict()


# ====================================================================
# 二、分群任務：MiniBatchKMeans 遊戲分群
# ====================================================================
def prepare_clustering_data(df: pd.DataFrame, scale_method: str = "minmax"):
    """
    準備分群任務的特徵矩陣。

    設計決策：僅採用「數值型欄位」（NUMERIC_COLS：Year、NA_Sales、EU_Sales、
    JP_Sales、Other_Sales、Global_Sales）進行分群，不納入 Genre/Dominant_Region
    的 One-Hot 虛擬變數。

    理由：與原資料集相同的設計考量——類別欄位基數高、彼此關聯薄弱，
    若強行納入分群特徵，會讓 MiniBatchKMeans 依賴的歐式距離被大量「趨近雜訊」的
    虛擬變數稀釋，反而模糊了各地區銷量欄位真正具有分群意義的資訊。
    """
    X = df[NUMERIC_COLS].copy()
    X_scaled, _, scaler = scale_numeric_features(X, None, numeric_cols=NUMERIC_COLS,
                                                  method=scale_method)
    return X_scaled, scaler


def find_optimal_k(X_scaled: pd.DataFrame, k_range=range(2, 8)):
    """
    以「肘部法則」（Inertia）與「側影係數」（Silhouette Score）兩種指標，
    輔助評估不同 K 值的分群品質，供使用者/介面決定最終要採用的 K 值。
    """
    inertias = []
    silhouettes = []

    for k in k_range:
        km = MiniBatchKMeans(
            n_clusters=k, random_state=RANDOM_STATE, n_init=10,
            batch_size=1024, max_iter=300,
        )
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    return list(k_range), inertias, silhouettes


def run_kmeans(X_scaled: pd.DataFrame, k: int):
    """
    以指定的 K 值執行 MiniBatchKMeans 分群，回傳模型、分群標籤與側影係數。

    改用 MiniBatchKMeans（而非傳統 KMeans）以提升大型資料集的運算效率：
    每次迭代僅隨機抽取一個 mini-batch 更新群集中心，而非使用全部樣本，
    大幅降低記憶體與計算成本，同時仍保留 random_state 以確保結果可重現。
    batch_size / n_init / max_iter 依 scikit-learn 官方文件建議設定，
    在效率與分群品質（inertia、側影係數）之間取得平衡。
    """
    km = MiniBatchKMeans(
        n_clusters=k, random_state=RANDOM_STATE, n_init=10,
        batch_size=1024, max_iter=300,
    )
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    return km, labels, sil


def get_cluster_profile(X_scaled: pd.DataFrame, labels) -> pd.DataFrame:
    """
    計算各群集在各特徵（縮放後）的平均值，作為群集輪廓（Profile），
    用於解讀「這個群集大概是什麼樣的遊戲」。
    """
    profile = X_scaled.copy()
    profile["群集 Cluster"] = labels
    return profile.groupby("群集 Cluster").mean().round(3)


def get_cluster_profile_raw(df: pd.DataFrame, labels) -> pd.DataFrame:
    """
    計算各群集在「標準化前」原始尺度的特徵平均值。
    比起縮放後（0~1 區間）的 profile，原始尺度的數值更符合直覺
    （例如「平均每週 14 場」而非 0.62），因此作為自動判斷群集名稱
    （generate_cluster_names）的依據。
    """
    profile = df[NUMERIC_COLS].copy()
    profile["群集 Cluster"] = labels
    return profile.groupby("群集 Cluster").mean().round(2)


def _zscore_across_clusters(profile_raw: pd.DataFrame, col: str) -> pd.Series:
    """
    計算單一特徵在「各群集平均值之間」的 z-score，用於衡量某群集在該特徵上
    相對其他群集是偏高還是偏低（比較單位是群集平均值，而非個別遊戲）。
    """
    values = profile_raw[col]
    std = values.std(ddof=0)
    if std == 0:
        return pd.Series(0.0, index=values.index)
    return (values - values.mean()) / std


def generate_cluster_names(profile_raw: pd.DataFrame) -> dict:
    """
    依各群集在標準化「前」的銷售特徵平均值，自動產生具業務意義的中文群集名稱，
    不手動寫死「群集編號 → 名稱」的對照表，K 值改變時名稱也會重新判斷。

    判斷邏輯：
    1. 「海外市場熱度」＝JP_Sales、Other_Sales 兩欄相對其他群集的 z-score 平均，
       代表該群遊戲在日本與其他地區（歐美以外）市場的銷售表現。
    2. 「主流市場規模」＝NA_Sales、EU_Sales、Global_Sales 三欄相對其他群集的
       z-score 平均，代表該群遊戲在北美/歐洲兩大主流市場與全球總銷量的規模。
    3. 「海外市場熱度」與「主流市場規模」各自依 z-score 落在高（>0.4）/中/低
       （<-0.4）三個區間，組合成 3x3 共 9 種輪廓，對應到具意義的中文名稱
       （若同一次分群中出現同名的群集，會自動加上編號區分，避免名稱重複）。

    （本模組的分群特徵僅包含銷售數值欄位，不含平台或發行商等類別欄位，
    因此群集名稱以「海外市場熱度」與「主流市場規模」兩個維度命名。）
    """
    overseas = pd.concat([
        _zscore_across_clusters(profile_raw, "JP_Sales"),
        _zscore_across_clusters(profile_raw, "Other_Sales"),
    ], axis=1).mean(axis=1)

    mainstream = pd.concat([
        _zscore_across_clusters(profile_raw, "NA_Sales"),
        _zscore_across_clusters(profile_raw, "EU_Sales"),
        _zscore_across_clusters(profile_raw, "Global_Sales"),
    ], axis=1).mean(axis=1)

    def level(z):
        if z > 0.4:
            return "high"
        if z < -0.4:
            return "low"
        return "mid"

    name_table = {
        ("high", "high"): "全球現象級暢銷作",
        ("high", "mid"): "海外市場黑馬作品",
        ("high", "low"): "海外市場黑馬作品",
        ("mid", "high"): "歐美主流大作",
        ("mid", "mid"): "一般均衡表現作品",
        ("mid", "low"): "區域小眾作品",
        ("low", "high"): "歐美獨賣型大作",
        ("low", "mid"): "銷量平平作品",
        ("low", "low"): "銷量平平作品",
    }

    names = {}
    used = {}
    for cluster_id in profile_raw.index:
        key = (level(overseas[cluster_id]), level(mainstream[cluster_id]))
        base_name = name_table[key]
        used[base_name] = used.get(base_name, 0) + 1
        names[cluster_id] = base_name if used[base_name] == 1 else f"{base_name}{used[base_name]}"

    return names


def validate_clusters_against_engagement(df: pd.DataFrame, labels) -> pd.DataFrame:
    """
    外部驗證：雖然分群時完全沒有使用 SalesTier 這個標籤，
    但我們可以事後拿 SalesTier 來檢驗分群結果是否合理 ——
    若分群主要依據各地區銷量等特徵，理論上應該能與 SalesTier 的
    Low/Medium/High 分組有相當程度的對應關係。
    """
    from utils import ORDINAL_ORDER, ORDINAL_COL
    ct = pd.crosstab(labels, df[ORDINAL_COL], normalize="index") * 100
    ct = ct.reindex(columns=ORDINAL_ORDER)
    ct.index.name = "群集 Cluster"
    return ct.round(1)


# ====================================================================
# 三、預測任務：Year 迴歸（含替代方案 NA_Sales）
# ====================================================================
def compute_target_correlations(df: pd.DataFrame, target: str) -> pd.Series:
    """
    計算目標欄位與其他數值欄位的相關係數，作為「此目標是否適合迴歸建模」的量化依據。
    """
    corr_cols = [c for c in NUMERIC_COLS if c != target] + [target]
    corr = df[corr_cols].corr()[target].drop(target).sort_values(key=abs, ascending=False)
    return corr


def compute_eta_squared(df: pd.DataFrame, group_col: str, value_col: str) -> float:
    """
    計算類別欄位（group_col）對數值欄位（value_col）的 Eta 平方（η²），
    概念上等同於「以類別分組平均值來預測數值欄位」時可以解釋的變異量比例，
    數值介於 0~1，越接近 1 代表分組對此數值欄位的解釋力越強。
    用於量化佐證「SalesTier 對 NA_Sales 有實質解釋力」這個發現，
    是選擇迴歸替代目標的依據。
    """
    grand_mean = df[value_col].mean()
    ss_total = ((df[value_col] - grand_mean) ** 2).sum()
    ss_between = df.groupby(group_col)[value_col].apply(
        lambda g: len(g) * (g.mean() - grand_mean) ** 2
    ).sum()
    return float(ss_between / ss_total)


def prepare_regression_data(df: pd.DataFrame, target: str, test_size: float = 0.2,
                             scale_method: str = "minmax"):
    """
    準備迴歸任務的訓練/測試資料。target 以外的所有欄位（排除 Rank）皆作為特徵，
    讓模型有機會用上「所有」可能有幫助的資訊，即使最終證實幫助不大（如 Year）。
    """
    y = df[target]
    X = build_feature_matrix(df, drop_cols=[target])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )
    X_train_scaled, X_test_scaled, scaler = scale_numeric_features(
        X_train, X_test, method=scale_method
    )
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def get_regression_models() -> dict:
    """
    定義四種常見迴歸演算法，與分類任務對應的演算法家族一致，方便比較：
    - Linear Regression：假設線性關係的基準模型
    - Decision Tree / Random Forest：可捕捉非線性關係
    - KNN：依樣本距離做加權平均預測
    """
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsRegressor(n_neighbors=15),
    }


def train_and_evaluate_regression(X_train, X_test, y_train, y_test):
    """訓練所有迴歸模型並計算 MAE、RMSE、R²。"""
    models = get_regression_models()
    results = []
    fitted_models = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = r2_score(y_test, y_pred)

        results.append({
            "模型": name, "MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4),
        })
        fitted_models[name] = model
        predictions[name] = y_pred

    results_df = pd.DataFrame(results)
    return results_df, fitted_models, predictions


def select_best_regression_model(results_df: pd.DataFrame) -> dict:
    """以 R² 作為選拔最佳迴歸模型的依據（R² 越接近 1 代表解釋力越強）。"""
    best_row = results_df.sort_values("R2", ascending=False).iloc[0]
    return best_row.to_dict()


# ====================================================================
# 頂層流程封裝（供 app.py 一次呼叫）
# ====================================================================
def run_classification_pipeline(df: pd.DataFrame) -> dict:
    """一次執行完整分類流程，回傳 Streamlit 頁面所需的所有結果。"""
    X_train, X_test, y_train, y_test, scaler = prepare_classification_data(df)
    results_df, fitted_models, predictions = train_and_evaluate_classification(
        X_train, X_test, y_train, y_test
    )
    best_model = select_best_classification_model(results_df)
    return {
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "scaler": scaler, "feature_columns": list(X_train.columns),
        "results_df": results_df, "fitted_models": fitted_models,
        "predictions": predictions, "best_model": best_model,
    }


def run_clustering_pipeline(df: pd.DataFrame, k: int = None) -> dict:
    """一次執行完整分群流程。若未指定 k，則自動以側影係數最高的 K 值為準。"""
    X_scaled, scaler = prepare_clustering_data(df)
    k_values, inertias, silhouettes = find_optimal_k(X_scaled)

    if k is None:
        k = k_values[int(np.argmax(silhouettes))]

    km, labels, sil = run_kmeans(X_scaled, k)
    profile = get_cluster_profile(X_scaled, labels)
    profile_raw = get_cluster_profile_raw(df, labels)
    cluster_names = generate_cluster_names(profile_raw)

    profile_named = profile.rename(index=cluster_names)
    profile_named.index.name = "遊戲族群 Game Segment"
    profile_raw_named = profile_raw.rename(index=cluster_names)
    profile_raw_named.index.name = "遊戲族群 Game Segment"

    engagement_validation = validate_clusters_against_engagement(df, labels)
    engagement_validation = engagement_validation.rename(index=cluster_names)
    engagement_validation.index.name = "遊戲族群 Game Segment"

    return {
        "X_scaled": X_scaled, "scaler": scaler, "feature_columns": list(X_scaled.columns),
        "k_values": k_values, "inertias": inertias,
        "silhouettes": silhouettes, "chosen_k": k, "kmeans_model": km,
        "labels": labels, "silhouette_score": sil, "profile": profile,
        "profile_raw": profile_raw, "cluster_names": cluster_names,
        "profile_named": profile_named, "profile_raw_named": profile_raw_named,
        "engagement_validation": engagement_validation,
    }


def run_regression_pipeline(df: pd.DataFrame, target: str) -> dict:
    """一次執行完整迴歸流程（可用於 Year 或 NA_Sales）。"""
    X_train, X_test, y_train, y_test, scaler = prepare_regression_data(df, target)
    results_df, fitted_models, predictions = train_and_evaluate_regression(
        X_train, X_test, y_train, y_test
    )
    best_model = select_best_regression_model(results_df)
    return {
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "scaler": scaler, "feature_columns": list(X_train.columns),
        "results_df": results_df, "fitted_models": fitted_models,
        "predictions": predictions, "best_model": best_model, "target": target,
    }
