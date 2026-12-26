# DSN AI Bootcamp Qualification Hackathon 2026 — ML Track

**Project:** DSN Mart Product-Store Sales Prediction   
**Competition:** [DSN Bootcamp Qualification Hackathon 2026 (ML Track) — Kaggle](https://www.kaggle.com/competitions/dsn-bootcamp-qualification-hackathon-2026-ml-track/overview)  

---

## Project Overview

DSN Mart operates a chain of retail stores across Nigeria ranging from corner shops to flagship hypermarkets. This project builds a regression pipeline to predict `total_sales` for a given product at a given store using historical product and outlet attributes. The goal is to support smarter inventory planning, pricing, and store investment decisions while demonstrating a disciplined end-to-end ML workflow:

---

## Dataset Summary

| File | Rows | Columns | Description |
| :--- | ---: | ---: | :--- |
| `train.csv` | 6,818 | 13 | Historical product-store sales records including target `total_sales` |
| `test.csv` | 1,705 | 12 | Evaluation set without the target column |
| `sample_submission.csv` | 1,705 | 2 | Required submission format (`id`, `total_sales`) |

### Missing Values Identified
* **`product_weight_kg`:** 1,225 missing in train (306 in test)
* **`store_size`:** 1,919 missing in train (491 in test)
* **`shelf_visibility`:** Contained `0.0` entries representing unrecorded visibility values

---

## Methodology

### 1. Data Cleaning & Imputation
* **Category Standardization:** Lowercased and stripped whitespace in `product_category` to merge duplicate case variants (e.g., `FROZEN FOODS`, `frozen foods`, `Frozen Foods`).
* **`product_weight_kg`:** Imputed missing values using the mean weight for each `product_code`, falling back to the global median.
* **`store_size`:** Imputed using the statistical mode of `store_size` within each `store_format`.
* **`shelf_visibility`:** Treated `0.0` values as `NaN` and imputed with the mean visibility per `product_code`, falling back to the global median.

### 2. Feature Engineering
To capture pricing power, relative shelf exposure, and store-level dynamics, the following features were engineered:
* **Price Ratios & Deviations:** `price_per_weight`, `price_store_ratio`, `price_cat_ratio`, `price_diff_store_mean`, `price_diff_cat_mean`
* **Price Volatility:** `store_price_std`, `cat_price_std`
* **Relative Visibility:** `item_vis_ratio_store`, `item_vis_ratio_cat`
* **Interactions & Codes:** `store_cat_combo` (`store_format` + `store_location_tier`), `product_prefix`
* **Frequency Encoding:** Occurrence counts for `product_code`, `product_category`, `store_code`, `store_format`, and `store_cat_combo`

### 3. Validation & Modeling Strategy
* **Cross-Validation:** 5-Fold K-Fold CV (`shuffle=True`, `random_state=42`) to ensure local RMSE reliably reflects leaderboard generalization.
* **Ensemble Architecture:** A weighted blend of three gradient boosting models with early stopping:
  * **LightGBM** (`40%`)
  * **XGBoost** (`30%`)
  * **CatBoost** (`30%`)
* **Post-Processing:** Clipped predictions at `0` to prevent negative sales forecasts.

---

## Iteration & Progress

| Version | Description | Validation Approach |
| :--- | :--- | :--- |
| **v1 (`final_submission.csv`)** | Baseline cleaning, domain imputation, price/visibility ratios, and 5-Fold LGB + XGB + CatBoost ensemble | 5-Fold CV (RMSE) |
| **v2 (`submission_v2.csv`)** | Added price deviation features, store/category price std, `store_cat_combo` interactions, frequency encoding, and subsampling/colsample regularization | 5-Fold CV (RMSE) |


---

## Repository Structure

```text
├── notebook.ipynb          # Complete end-to-end Google Colab/Jupyter notebook
├── final_submission.csv    # Baseline ensemble submission
├── submission_v2.csv       # Enhanced feature-engineered ensemble submission
├── README.md               # Project documentation
└── data/                   # (Not tracked) train.csv, test.csv, sample_submission.csv
