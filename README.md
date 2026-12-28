# GROUP52_CENG313 — Rohlik Sales Forecasting

Assignment 1: [![Open Assignment 1 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ceng313-2026/GROUP52_CENG313/blob/main/assignment1_eda_baseline.ipynb)
Assignment 2: [![Open Assignment 2 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ceng313-2026/GROUP52_CENG313/blob/main/assignment2_solution.ipynb)

**Current best Kaggle score (late submission):** private **21.111**, public **21.337**: ensemble of two LightGBM models (Assignment 2).

CENG313 Data Science term project, based on the Kaggle competition
[**Rohlik Sales Forecasting Challenge v2**](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2).

## Team

| Name | Student ID | GitHub |
|---|---|---|
| Ali Osman Bulut | 23118080037 | [@AliOsmanBltt](https://github.com/AliOsmanBltt) |

Group 52 · 1 member

## Competition

[Rohlik Group](https://www.rohlik.cz/) is a European online grocery retailer. The goal is to
forecast the **daily sales of each item in each warehouse for the 14 days** after the
training period (2024-06-03 → 2024-06-16).

- **Target:** `sales`, the units sold of an item (`unique_id`) on a given day
- **Metric:** Weighted Mean Absolute Error (WMAE). Each item has a weight from `test_weights.csv`.
- **Submission format:** `id` (`{unique_id}_{YYYY-MM-DD}`), `sales_hat`

## Dataset

| File | Content |
|---|---|
| `sales_train.csv` | daily history 2020-08-01 → 2024-06-02: `sales`, `total_orders`, `sell_price_main`, `availability`, `type_0..6_discount` |
| `sales_test.csv` | the 14 test days (no `sales` or `availability`) |
| `inventory.csv` | product name and the L1–L4 category hierarchy of every `unique_id` |
| `calendar.csv` | per-warehouse holidays, shop closures and school holidays |
| `test_weights.csv` | evaluation weight of each `unique_id` |

The data is not stored in the repository. The notebooks download it with the Kaggle API.

## Repository structure

```
GROUP52_CENG313/
├── README.md
├── requirements.txt
├── assignment1_eda_baseline.ipynb   # Assignment 1: EDA and baselines
├── assignment2_solution.ipynb       # Assignment 2: proposed solution
├── src/
│   ├── __init__.py
│   ├── data.py      # download, loading, cleaning, merging, date features, time split,
│   │                #   history / interaction / relative price features (A2)
│   ├── models.py    # baselines, LightGBM forecaster and ensemble (common fit/predict interface)
│   └── utils.py     # WMAE metric, evaluation loop, plotting, submission writer, error analysis
├── figures/         # plots saved by the notebooks
└── submissions/     # Kaggle score screenshots (generated CSV files are git-ignored)
```

## How to run

### Google Colab (recommended)
1. Click the *Open in Colab* badge above (or *File → Open notebook → GitHub* and paste this repository's URL).
2. Accept the competition rules on Kaggle and download your API token
   (*Kaggle → Settings → API → Create New Token* gives you `kaggle.json`).
3. Run the first cell. It clones the repo, asks for `kaggle.json` and downloads the data into `data/`.
4. Run all cells.

The Assignment 2 notebook trains several LightGBM models (including the ablation and the final
model on all data) and takes about **1 hour** on a free Colab runtime.

### Local
```bash
git clone https://github.com/ceng313-2026/GROUP52_CENG313.git
cd GROUP52_CENG313
pip install -r requirements.txt
# put kaggle.json in ~/.kaggle/, then:
jupyter notebook assignment1_eda_baseline.ipynb   # or assignment2_solution.ipynb
```

## Approach

### Assignment 1: EDA and baselines
The EDA covers data quality, the target distribution, trends, weekly and yearly seasonality,
holidays, discounts, availability, categories, evaluation weights and the train/test comparison.

**Validation:** the last 14 days of train are held out, which mirrors the test horizon.

| Baseline | Description |
|---|---|
| Naive (last value) | last observed sales of the item |
| Seasonal naive | last observed value on the same weekday |
| Moving average 7d / 28d | mean sales over the last 7 / 28 days |
| Weekday mean (8w) | per-item, per-weekday mean over the last 8 weeks |
| Ridge regression | reduced, non-redundant feature set (see `RIDGE_EXCLUDE`), log1p target |
| Random forest | all calendar, price, discount, category and item-level features, log1p target |

### Assignment 2: proposed solution
The solution is based on three findings from Assignment 1: the random forest was close to a fixed
weekday average, the weekly pattern differs by category and warehouse, and high-selling items were
underestimated.

**New features** (`src/data.py`). All history features use only sales from **14 or more days
earlier**, because the test horizon is 14 days. A leakage check (validation sales hidden →
features unchanged, largest difference 0.0) confirms this.

| Group | Features |
|---|---|
| History | `lag_14/21/28/35`, `roll_mean_7/28` (ending 14 days back), `dow_mean_4w` (same weekday, last 4 weeks), `roll_ratio_7_28` |
| Interactions | `cat_x_dow` (category × weekday), `wh_x_dow` (warehouse × weekday) |
| Relative price | `price_ratio`, `disc_price_ratio` (vs. the item's median price), `n_discount_types` |

**Model** (`src/models.py`).
- `LightGBMForecaster`: gradient boosting on the Assignment 1 features plus the new ones, trained on
  `log1p(sales)` with the evaluation weights, last 2 years, 800 trees. The Assignment 1 item statistics
  (`item_mean`, `item_dow_mean`, …) were removed because they were computed on the training rows
  themselves (target leakage); the history features replace them.
- **Relative target:** the error analysis showed that the largest errors came from one very large item
  (≈17,000 units/day) that the trees could not extrapolate to. A second LightGBM learns
  `log1p(sales) − log1p(level)` (level = the item's recent weekday mean) and multiplies back, which
  halved the RMSE.
- **Final model:** `EnsembleForecaster`, the average of the two LightGBM models, trained on all data.

(Türkçe özet: Ödev 1'in bulgularından yola çıkarak yalnızca en az 14 gün önceki satışları kullanan
geçmiş özellikleri, kategori/depo × gün etkileşimleri ve ürünün normal fiyatına göre fiyat özellikleri
ekledik; sızıntı kontrolü farkı 0.0 gösterdi. Ağırlıklarla eğitilen LightGBM'i, büyük ürünlerdeki
hatayı düzelten göreli hedefli ikinci bir LightGBM ile birleştirip ortalamalarını son model olarak
kullandık.)

## Results

### Assignment 2: our models vs. the baselines

Same validation window as Assignment 1 (last 14 days of train, 2024-05-20 → 2024-06-02):

| Model | Validation WMAE | MAE | RMSE | vs. random forest | Kaggle public | Kaggle private |
|---|---|---|---|---|---|---|
| **Ensemble of both LightGBM (final)** | **19.58** | 24.78 | 106.5 | **−23.7%** | **21.337** | **21.111** |
| LightGBM | 19.76 | 26.98 | 163.1 | −23.0% | | |
| LightGBM, relative target | 19.90 | 23.99 | 79.1 | −22.5% | | |
| Random forest (best A1 baseline) | 25.66 | 31.04 | 80.8 | — | 26.561 | 27.076 |

On the hidden Kaggle test data the final model improves the private score by **22.0%** over the best
Assignment 1 baseline, almost the same improvement as on validation, so it does not overfit the
validation window.

**Ablation** (LightGBM trained without one feature group): without the history features WMAE rises
from 19.76 to **30.76 (+55.7%)**, without the relative price features to 19.97 (+1.1%), and without the
interaction features to 19.80 (+0.2%). The recent sales history is the key idea.

(Türkçe özet: Son modelimiz validasyonda 19.58, Kaggle private'ta 21.11 skor alıyor; Ödev 1'in en iyi
baseline'ına göre yaklaşık %22–24 iyileşme. Ablation, iyileşmenin asıl kaynağının yakın satış geçmişi
olduğunu gösteriyor.)

### Assignment 1: baselines

Validation on the last 14 days of train (2024-05-20 → 2024-06-02):

| Model | Validation WMAE | Kaggle public | Kaggle private |
|---|---|---|---|
| Random forest | **25.66** | **26.561** | **27.076** |
| Weekday mean (8w) | 29.09 | 30.971 | 30.320 |
| Ridge regression | 30.47 | 31.816 | 32.182 |
| Moving average (28d) | 30.79 | | |
| Moving average (7d) | 32.86 | | |
| Seasonal naive | 36.08 | | |
| Naive (last value) | 42.52 | | |

The random forest is the best baseline on validation and on both Kaggle leaderboards, and the
ranking of the three submitted models is the same on validation and on Kaggle. Ridge has a slightly
higher WMAE than in the first run (28.64) because its feature set was reduced to remove an
ill-conditioned matrix; in exchange it trains without numerical warnings and its RMSE dropped
from 168.9 to 150.9.

### Additional EDA and error analysis / Ek EDA ve hata analizi

- **Weekly pattern by category:** all categories peak on Friday, but Meat and fish changes the most (1.18 on Friday → 0.87 on Sunday), while Bakery stays near its average on Saturday (0.99). (**Kategoriye göre haftalık örüntü:** tüm kategoriler Cuma zirve yapıyor; en çok değişen Meat and fish (Cuma 1.18 → Pazar 0.87), Bakery ise Cumartesi ortalamasına yakın kalıyor (0.99).)
- **Error analysis of the random forest:** Fruit and vegetable is the hardest category (WMAE ≈ 37) and gives about 68% of the total weighted error. (**Random forest hata analizi:** en zor kategori Fruit and vegetable (WMAE ≈ 37) ve toplam ağırlıklı hatanın yaklaşık %68'i buradan geliyor.)

## Kaggle submission history

| Date | File | Model | Validation WMAE | Public | Private |
|---|---|---|---|---|---|
| 2026-11-04 | `a1_random_forest.csv` | Random forest | 25.66 | 26.561 | 27.076 |
| 2026-11-04 | `a1_weekday_mean_8w.csv` | Weekday mean (8w) | 29.09 | 30.971 | 30.320 |
| 2026-11-04 | `a1_ridge_regression.csv` | Ridge regression | 30.47 | 31.816 | 32.182 |
| 2026-12-27 | `a2_lightgbm_ensemble.csv` | Ensemble of two LightGBM models (A2) | 19.58 | **21.337** | **21.111** |

All submissions are late submissions (the competition has ended).
Screenshots / Ekran görüntüleri: [`submissions/a1_kaggle_scores.png`](submissions/a1_kaggle_scores.png) (Assignment 1), [`submissions/a2_kaggle_scores.png`](submissions/a2_kaggle_scores.png) (Assignment 2)
Submission files are generated by section 16 of the Assignment 1 notebook and section 7 of the Assignment 2 notebook (the CSV files are git-ignored).

## AI usage / Yapay zeka kullanımı

Claude was used to help with the initial repository setup and code scaffolding (see the 2026-10-21 commits). / Claude, reponun ilk kurulumunda ve kod iskeletinin hazırlanmasında yardımcı olarak kullanıldı (2026-10-21 commit'leri).

In Assignment 2, Claude was used as an assistant for code suggestions, debugging, explanations and drafting text. All notebooks were run on Google Colab and the results were checked by me. / Ödev 2'de Claude; kod önerileri, hata ayıklama, açıklamalar ve metin taslakları için yardımcı olarak kullanıldı. Tüm notebook'lar Google Colab'da çalıştırıldı ve sonuçlar tarafımdan kontrol edildi.

## Progress log

| Date | Work done |
|---|---|
| 2026-10-21 | Repository created. Data pipeline (`src/data.py`), baseline models (`src/models.py`), metric and helpers (`src/utils.py`) and the Assignment 1 notebook added. |
| 2026-10-21 | Notebook run on the real data. Ridge stabilised by log-transforming skewed features. EDA summary and baseline results added. |
| 2026-11-04 | Ridge baseline reworked: redundant and near-constant columns removed (ill-conditioned matrix warning). Pandas 3 compatibility fix in the naive baselines. Submission cells for the top 3 baselines added. |
| 2026-11-04 | Notebook re-run on Google Colab. Top 3 baselines (random forest, weekday mean, Ridge) submitted to Kaggle as late submissions and scores recorded. |
| 2026-11-06 | AI usage note added to the README. |
| 2026-11-07 | Weekday profile per product category added to the EDA. / EDA'ya kategori bazında haftalık satış profili eklendi. |
| 2026-11-09 | Error analysis of the random forest by product category added. / Random forest için kategori bazında hata analizi eklendi. |
| 2026-11-10 | README updated with the new EDA and error analysis findings. / README yeni EDA ve hata analizi bulgularıyla güncellendi. |
| 2026-11-13 | Written interpretation added under every plot, a Preprocessing section added, prediction plot fixed, Kaggle score screenshot added, repository moved to the ceng313-2026 organization. / Her grafiğin altına yorum, Preprocessing bölümü ve Kaggle ekran görüntüsü eklendi; tahmin grafiği düzeltildi; repo ceng313-2026 organizasyonuna taşındı. |
| 2026-11-13 | Repository renamed to GROUP52_CENG313 (correct group ID) and moved to the ceng313-2026 organization; section map added to the notebook. / Repo doğru grup numarasıyla GROUP52_CENG313 olarak adlandırıldı ve ceng313-2026 organizasyonuna taşındı; notebook'a bölüm eşleştirme tablosu eklendi. |
| 2026-12-16 | Assignment 2 notebook created; the two best Assignment 1 baselines re-run as reference (identical scores). / Ödev 2 notebook'u oluşturuldu; Ödev 1'in en iyi iki baseline'ı referans olarak yeniden çalıştırıldı. |
| 2026-12-18 | Lag, rolling-mean and category/warehouse × weekday features added to `src/data.py`; leakage check (difference 0.0). / Lag, rolling ve etkileşim özellikleri eklendi; sızıntı kontrolü yapıldı. |
| 2026-12-22 | Relative price features and the LightGBM model added; first result: validation WMAE 19.75 (−23% vs. random forest). / Fiyat özellikleri ve LightGBM eklendi; ilk sonuç 19.75. |
| 2026-12-25 | Error analysis (feature importance, errors per category/warehouse, largest errors, bias by sales level); relative target fixes the large-item errors; ensemble of the two LightGBM models (19.58). / Hata analizi, göreli hedef ve ensemble eklendi. |
| 2026-12-27 | Comparison with all baselines, feature-group ablation, final model trained on all data and submitted to Kaggle (private 21.111, public 21.337), conclusion written. / Baseline karşılaştırması, ablation, Kaggle gönderimi ve sonuç bölümü eklendi. |
| 2026-12-28 | README updated for Assignment 2 (approach, results, submission history, AI usage). / README Ödev 2'ye göre güncellendi. |
