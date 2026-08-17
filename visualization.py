"""
visualization.py
==================
【設計思路】
本模組存放「與特定分析內容無關、可重複使用」的通用繪圖函式，
主要提供給 model.py（分類/分群/迴歸的結果視覺化）使用，
與 eda.py（探索原始資料分布）在職責上做區隔：
    - eda.py：畫「資料本身」長什麼樣子
    - visualization.py：畫「模型結果」長什麼樣子（混淆矩陣、分群散佈圖、
      模型比較長條圖、迴歸預測 vs 實際值散佈圖…）

每個函式都回傳 matplotlib 的 Figure 物件，統一由呼叫端決定要 plt.show()
（CLI 模式）還是 st.pyplot(fig)（Streamlit 模式），本模組不直接呼叫 plt.show()。
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from utils import setup_matplotlib_chinese, RANDOM_STATE

setup_matplotlib_chinese()


# ------------------------------------------------------------------
# 分類模型視覺化
# ------------------------------------------------------------------
def plot_confusion_matrix(cm, class_labels, title="混淆矩陣 Confusion Matrix"):
    """繪製混淆矩陣熱力圖。"""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=class_labels, yticklabels=class_labels)
    ax.set_xlabel("預測類別 Predicted")
    ax.set_ylabel("實際類別 Actual")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_classification_model_comparison(results_df: pd.DataFrame):
    """
    以分組長條圖比較多個分類模型在 Accuracy / Precision / Recall / F1-score 上的表現。
    results_df 需包含欄位：模型、Accuracy、Precision、Recall、F1-score
    """
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    plot_df = results_df.set_index("模型")[metrics]

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df.plot(kind="bar", ax=ax, colormap="tab10")
    ax.set_title("分類模型效能比較")
    ax.set_ylabel("分數")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return fig


def plot_feature_importance(importances, feature_names, title="特徵重要性", top_n=15):
    """繪製樹狀模型（Decision Tree / Random Forest）的特徵重要性長條圖。"""
    imp_series = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    imp_series[::-1].plot(kind="barh", ax=ax, color="teal")
    ax.set_title(title)
    ax.set_xlabel("重要性")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# 分群（Clustering）視覺化
# ------------------------------------------------------------------
def plot_elbow_and_silhouette(k_values, inertias, silhouette_scores):
    """並排繪製「肘部法則」(Elbow Method) 與「側影係數」(Silhouette Score) 折線圖，
    用於輔助決定最佳 K 值。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(list(k_values), inertias, marker="o", color="steelblue")
    axes[0].set_title("肘部法則 Elbow Method")
    axes[0].set_xlabel("分群數 K")
    axes[0].set_ylabel("群內平方和 Inertia")

    axes[1].plot(list(k_values), silhouette_scores, marker="o", color="darkorange")
    axes[1].set_title("側影係數 Silhouette Score")
    axes[1].set_xlabel("分群數 K")
    axes[1].set_ylabel("Silhouette Score")

    fig.tight_layout()
    return fig


def plot_cluster_scatter_pca(X_scaled, labels, cluster_names=None,
                              title="遊戲分群結果（PCA 降維視覺化）"):
    """
    將高維度特徵以 PCA 降到 2 維後，繪製分群散佈圖。
    由於原始特徵超過 2 維無法直接畫散佈圖，PCA 是常見的降維視覺化手法，
    取前兩個主成分作為 x、y 軸，僅用於「視覺化」，分群運算本身仍在原始特徵空間完成。

    cluster_names：可選的 {群集編號: 中文名稱} 對照表，若提供則圖例改顯示
    具業務意義的群集名稱（例如「歐美主流大作」）而非群集編號。

    圖例必須恰好對應 labels 的實際唯一值（不可多、不可少）：因此改為逐一
    走訪每個唯一群集編號，各自用固定顏色呼叫一次 scatter(label=...)，
    再直接用這些 scatter 物件本身組成圖例——而不是用 scatter(c=labels, cmap=...)
    讓顏色隨數值連續變化，也不用 legend_elements() 自動推斷圖例數量
    （後者在 K 值與圖例分類不一致時，容易產生錯誤數量的圖例項目）。
    """
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_.sum() * 100

    labels_arr = np.asarray(labels)
    unique_labels = sorted(pd.unique(labels_arr))
    cmap = plt.get_cmap("viridis", len(unique_labels))

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, lbl in enumerate(unique_labels):
        mask = labels_arr == lbl
        legend_label = str(cluster_names.get(lbl, lbl)) if cluster_names else str(lbl)
        ax.scatter(components[mask, 0], components[mask, 1], color=cmap(i),
                   alpha=0.5, s=12, label=legend_label)

    ax.set_xlabel("主成分一 PC1")
    ax.set_ylabel("主成分二 PC2")
    ax.set_title(f"{title}\n(前兩主成分共解釋 {explained:.1f}% 變異量)")

    legend = ax.legend(title="遊戲族群", loc="best")
    ax.add_artist(legend)
    fig.tight_layout()
    return fig


def plot_cluster_profile_heatmap(cluster_profile: pd.DataFrame):
    """
    以熱力圖呈現各群集在各特徵上的平均值，方便快速比較群集特性。

    傳入的 cluster_profile 須為「原始尺度」（未經 MinMaxScaler/StandardScaler
    等縮放）的各群集平均值（例如 model.py 的 profile_raw_named），
    如此使用者才能直接看出各群集實際的銷量規模差距（例如某族群平均銷量
    是另一族群的幾倍），而不是無法直接解讀的 0~1 縮放後數值。
    """
    n_cols = len(cluster_profile.columns)
    fig, ax = plt.subplots(figsize=(max(9, 1.8 * n_cols), 4 + 0.3 * len(cluster_profile)))
    sns.heatmap(cluster_profile, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_title("各群集特徵輪廓（原始銷量平均值）")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha="center", fontsize=9)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# 迴歸模型視覺化
# ------------------------------------------------------------------
def plot_regression_actual_vs_pred(y_true, y_pred, title="實際值 vs 預測值"):
    """繪製迴歸模型「實際值 vs 預測值」散佈圖，並疊加 y=x 參考線。
    點越貼近對角線，代表模型預測越準確；若點呈隨機散佈雲霧狀，
    代表模型幾乎沒有預測能力（僅在猜測平均值附近）。"""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.3, s=12, color="royalblue")

    lims = [min(min(y_true), min(y_pred)), max(max(y_true), max(y_pred))]
    ax.plot(lims, lims, color="red", linestyle="--", linewidth=1.5, label="完美預測 y=x")

    ax.set_xlabel("實際值 Actual")
    ax.set_ylabel("預測值 Predicted")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_regression_model_comparison(results_df: pd.DataFrame):
    """
    以分組長條圖比較多個迴歸模型的 MAE、RMSE、R² 表現。
    results_df 需包含欄位：模型、MAE、RMSE、R2
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics = ["MAE", "RMSE", "R2"]
    colors = ["indianred", "goldenrod", "seagreen"]

    for ax, metric, color in zip(axes, metrics, colors):
        ax.bar(results_df["模型"], results_df[metric], color=color)
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("迴歸模型效能比較")
    fig.tight_layout()
    return fig
