"""
train_model.py
================
【設計思路】
離線訓練與評估腳本。

過去 Streamlit（app.py）每次開啟或切換頁面，都會即時呼叫 model.py 的
run_classification_pipeline / run_clustering_pipeline / run_regression_pipeline，
在網頁請求當下重新 fit 模型、重新 predict、重新計算 Accuracy / F1 / R² /
Silhouette 等評估指標，導致 Dashboard 載入慢、切頁卡頓、CPU 使用率偏高。

本腳本把「訓練 + 評估」這兩個運算量大的步驟一次性移到離線階段完成：
1. 讀取資料
2. 呼叫 model.py 既有的分類 / 分群 / 迴歸 pipeline（商業邏輯完全不變）
3. 將訓練好的模型物件與完整評估結果序列化存檔到 models/ 資料夾
   - *.joblib：完整結果物件（含已訓練模型、scaler、DataFrame 等），
     供 app.py 直接讀取顯示，以及供「互動測試」表單做單筆預測
   - *.json / *.csv：抽出的評估指標（Accuracy/Precision/Recall/F1/R2/
     Confusion Matrix/Feature Importance...），格式清楚、方便另外查閱

app.py 之後只會讀取本腳本產生的檔案，不會再呼叫任何 model.fit() /
model.predict()（評估用）/ cross_val 之類的運算。

執行方式：
    python train_model.py
（資料集或模型邏輯變更後，重新執行一次本腳本即可更新 Dashboard 顯示的結果。）
"""

import json
import os

import joblib
import pandas as pd

import model
from data_loader import load_data
from utils import (
    MODELS_DIR, ORDINAL_COL,
    REGRESSION_TARGET_PRIMARY, REGRESSION_TARGET_ALTERNATIVE,
)


def _save_joblib(obj, filename):
    joblib.dump(obj, os.path.join(MODELS_DIR, filename))


def _save_json(obj, filename):
    with open(os.path.join(MODELS_DIR, filename), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("讀取資料...")
    df = load_data()

    # ---------------- 一、分類（Is_Hit）----------------
    print("訓練並評估分類模型...")
    clf_result = model.run_classification_pipeline(df)
    _save_joblib(clf_result, "classification_result.joblib")

    clf_result["results_df"].to_csv(
        os.path.join(MODELS_DIR, "classification_metrics.csv"), index=False
    )
    _save_json(
        {
            "results": clf_result["results_df"].to_dict(orient="records"),
            "best_model": clf_result["best_model"],
            "feature_columns": clf_result["feature_columns"],
        },
        "classification_metrics.json",
    )

    confusion_matrices = {
        name: pred["cm"].tolist() for name, pred in clf_result["predictions"].items()
    }
    _save_json(confusion_matrices, "confusion_matrix.json")

    feature_importance_rows = []
    feature_importance_by_model = {}
    for name, fitted in clf_result["fitted_models"].items():
        if hasattr(fitted, "feature_importances_"):
            importances = dict(zip(clf_result["feature_columns"], fitted.feature_importances_.tolist()))
            feature_importance_by_model[name] = importances
            for feat, val in importances.items():
                feature_importance_rows.append({"模型": name, "特徵": feat, "重要性": val})
    pd.DataFrame(feature_importance_rows).to_csv(
        os.path.join(MODELS_DIR, "feature_importance.csv"), index=False
    )
    _save_json(feature_importance_by_model, "classification_feature_importance.json")

    # ---------------- 二、分群（MiniBatchKMeans，K = 2~7 全部預先算好）----------------
    # 「玩家分群」頁面提供 K 值滑桿（2~7）供使用者互動選擇，為了不在 Streamlit
    # 執行期間重新 fit_predict，這裡把每個可能的 K 值都離線算好存起來，
    # 頁面只需依滑桿數值讀取對應的預先計算結果。
    print("執行分群（MiniBatchKMeans，K = 2 ~ 7）...")
    clustering_by_k = {}
    for k in range(2, 8):
        print(f"  - K = {k}")
        clustering_by_k[k] = model.run_clustering_pipeline(df, k=k)
    print("  - 自動選擇最佳 K（Silhouette Score 最高）")
    clustering_by_k[None] = model.run_clustering_pipeline(df, k=None)
    _save_joblib(clustering_by_k, "clustering_results.joblib")

    auto_cluster_result = clustering_by_k[None]
    _save_json(
        {
            "k_values": auto_cluster_result["k_values"],
            "inertias": auto_cluster_result["inertias"],
            "silhouettes": auto_cluster_result["silhouettes"],
            "chosen_k": auto_cluster_result["chosen_k"],
            "silhouette_score": auto_cluster_result["silhouette_score"],
            "cluster_names": {str(k): v for k, v in auto_cluster_result["cluster_names"].items()},
        },
        "clustering_metrics.json",
    )

    # ---------------- 三、迴歸（Year 主要目標 + NA_Sales 替代目標）----------------
    print(f"訓練並評估迴歸模型（主要目標：{REGRESSION_TARGET_PRIMARY}）...")
    reg_primary = model.run_regression_pipeline(df, REGRESSION_TARGET_PRIMARY)
    _save_joblib(reg_primary, "regression_result_primary.joblib")
    reg_primary["results_df"].to_csv(
        os.path.join(MODELS_DIR, "regression_metrics_primary.csv"), index=False
    )

    print(f"訓練並評估迴歸模型（替代目標：{REGRESSION_TARGET_ALTERNATIVE}）...")
    reg_alt = model.run_regression_pipeline(df, REGRESSION_TARGET_ALTERNATIVE)
    _save_joblib(reg_alt, "regression_result_alternative.joblib")
    reg_alt["results_df"].to_csv(
        os.path.join(MODELS_DIR, "regression_metrics_alternative.csv"), index=False
    )

    # ---------------- 四、其他原本在頁面渲染時即時計算的統計量 ----------------
    # 「遊玩時數預測」頁面用來佐證「該目標是否適合迴歸」的相關係數 / Eta 平方，
    # 同樣一併移到離線階段計算。
    corr_primary = model.compute_target_correlations(df, REGRESSION_TARGET_PRIMARY)
    eta_sq = model.compute_eta_squared(df, ORDINAL_COL, REGRESSION_TARGET_ALTERNATIVE)
    _save_json(
        {
            "target_correlations_primary": corr_primary.to_dict(),
            "eta_squared_engagement_sessions": eta_sq,
        },
        "extra_stats.json",
    )

    # ---------------- 五、總覽摘要 ----------------
    _save_json(
        {
            "classification": {
                "best_model": clf_result["best_model"]["模型"],
                "accuracy": clf_result["best_model"]["Accuracy"],
                "precision": clf_result["best_model"]["Precision"],
                "recall": clf_result["best_model"]["Recall"],
                "f1_score": clf_result["best_model"]["F1-score"],
            },
            "clustering": {
                "chosen_k": auto_cluster_result["chosen_k"],
                "silhouette_score": auto_cluster_result["silhouette_score"],
            },
            "regression_primary": {
                "target": REGRESSION_TARGET_PRIMARY,
                "best_model": reg_primary["best_model"]["模型"],
                "r2": reg_primary["best_model"]["R2"],
                "mae": reg_primary["best_model"]["MAE"],
                "rmse": reg_primary["best_model"]["RMSE"],
            },
            "regression_alternative": {
                "target": REGRESSION_TARGET_ALTERNATIVE,
                "best_model": reg_alt["best_model"]["模型"],
                "r2": reg_alt["best_model"]["R2"],
                "mae": reg_alt["best_model"]["MAE"],
                "rmse": reg_alt["best_model"]["RMSE"],
            },
        },
        "model_summary.json",
    )

    print(f"\n完成！所有模型與評估結果已存至：{MODELS_DIR}")


if __name__ == "__main__":
    main()
