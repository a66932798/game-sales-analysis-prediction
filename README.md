# 🎮 電玩遊戲銷售分析與預測

以 Python 建立的端到端資料科學專案，驗證「發行前」可取得的欄位（平台、類型、發行商、地區銷量結構）能否有效預測一款遊戲的銷售表現，並以 Streamlit 部署成 9 頁互動式 Dashboard。

> 這個專案最重要的產出，不是模型分數本身，而是**誠實判斷資料的極限**：當訊號薄弱時，如實呈現模型的可信範圍，而不是用調參或選用有結構性關係的替代目標來製造好看但誤導的高分。

---

## 📊 專案背景

**商業問題**：一款遊戲在發行前，是否能單靠「平台、類型、發行商、發行年份」這些欄位，預測它未來會不會暢銷？

**資料集**：[Video Game Sales](https://www.kaggle.com/datasets/gregorut/videogamesales)（Kaggle 公開資料集），16,327 筆遊戲銷售紀錄、14 個欄位，涵蓋全球各平台自 1980 年代至今的銷售資料。

---

## 🔍 核心發現

| 任務 | 結果 | 判斷 |
|---|---|---|
| **分類**（是否暢銷） | 最佳模型 Random Forest (balanced)，F1-score = 0.4088 | 暢銷／非暢銷比例約 2:8 失衡，各模型準確率皆逼近「全猜多數類別」的基準值（79.6%），確認發行前欄位訊號薄弱，屬資料限制而非模型調校問題 |
| **迴歸**（發行年份 Year） | R² = 0.3955 | 各欄位與 Year 相關係數最高僅 0.169，確認不適合預測 |
| **迴歸**（替代目標 NA_Sales） | R² = 1.0 | 雖然分數滿分，但這是**地區銷量加總的結構性關係**，不是模型學習成果——刻意保留這個「假高分」案例，說明如何辨識並避免誤導性陳述 |
| **分群**（K=2） | Silhouette Score = 0.545 | 分群結果在未使用標籤的情況下，事後驗證與銷量等級高度一致，區分出「歐美主流大作」與「區域小眾作品」兩種型態 |

---
 ![分群 PCA 散佈圖](cluster_pca_scatter.png) ![分群特徵熱圖](cluster_profile_heatmap.png) ![使用行為探索式分析](eda_engagement_behavior.png)

## 🛠 技術流程

```
資料清理（6 道品質檢查）
    ↓
探索性資料分析 EDA
    ↓
特徵工程（Ordinal / One-Hot Encoding、MinMaxScaler，僅以訓練集 fit 避免資料外洩）
    ↓
建模與評估
  ├─ 分類：Logistic Regression / Decision Tree / Random Forest / KNN（含 class-balanced 版本）
  ├─ 分群：MiniBatchKMeans（Silhouette Score 選擇最佳 K）
  └─ 迴歸：Linear Regression / Random Forest
    ↓
Streamlit 互動式 Dashboard（離線訓練、線上讀取架構）
```

## 專案結構

```
├── app.py                  # Streamlit Dashboard 入口，9 個頁面導覽
├── data_loader.py          # 資料讀取
├── preprocessing.py        # 資料清理
├── eda.py                  # 探索性資料分析
├── feature_engineering.py  # 特徵工程（編碼、標準化）
├── model.py                # 分類 / 分群 / 迴歸模型建置與評估
├── visualization.py        # 圖表繪製
├── train_model.py          # 離線訓練腳本，產出模型檔至 models/（未納入版控，需自行執行產生）
├── utils.py                # 共用設定與欄位常數
├── requirements.txt
└── vgsales.csv             # 原始資料集
```

## 執行方式

```bash
# 1. 安裝套件
pip install -r requirements.txt

# 2. 離線訓練模型（產出 models/ 資料夾）
python train_model.py

# 3. 啟動 Dashboard
streamlit run app.py
```

## Dashboard 頁面

首頁 / 資料集介紹 / 資料清理結果 / EDA 分析 / 遊戲分群 / 遊戲暢銷預測 / 地區銷量預測（迴歸分析）/ 模型評估 / 專題結論

---

## 使用技術

`Python` `Pandas` `NumPy` `scikit-learn` `Streamlit` `Matplotlib` `Seaborn` `joblib`

---

## 資料來源與授權

資料集取自 Kaggle 公開資料集 [Video Game Sales](https://www.kaggle.com/datasets/gregorut/videogamesales)，僅作個人學習與作品集展示用途。
