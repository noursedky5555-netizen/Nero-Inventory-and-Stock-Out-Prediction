# NERO 8–10 Minute Demonstration

## 1. Introduction — 1 minute

Open the dashboard and introduce NERO as an inventory intelligence project using a real five-million-row retail dataset. Explain that it uses Apache Spark for processing, Spark MLlib for baselines, Parquet for output storage, and Streamlit for interaction.

## 2. Dataset — 1 minute

Open **Dataset & Architecture** and state:

- 4.5 million training rows
- 350,000 evaluation rows
- 4.85 million unioned records
- 898 stores
- 865 products
- 18 cities
- Date range from 2024-03-28 to 2024-07-02

Explain that the original raw files remain unchanged.

## 3. Spark Processing — 2 minutes

Open **Big Data Analytics**. Explain the pipeline:

1. Read Parquet with PySpark.
2. Union train and evaluation files.
3. Deduplicate store/product/date records.
4. Validate sales and missing values.
5. Derive temporal and stock-out features.
6. Use Spark SQL and window functions.
7. Write cleaned, transformed, final, and aggregated Parquet.

Demonstrate the verified 4.85 million cleaned/transformed/final counts and 50,000 aggregated product/store records.

## 4. Executive Overview — 1 minute

Open **Executive Overview**. Explain the store, product, stock-out, and sales KPIs. Point out that charts use the saved aggregated Parquet data rather than synthetic records.

## 5. Demand and Stock-Out Analysis — 2 minutes

Open **Demand Analytics** and select a store. Explain that the bar chart shows historical product/store average demand.

Open **Stock-Out Risk** and move the threshold. Explain that this page uses the historical stock-out rate. It does not present historical rates as guaranteed future probabilities.

## 6. Restocking — 1 minute

Open **Restocking**. Explain that reorder quantity is:

`average demand × lead time + standard deviation × safety factor - average stock count`, clipped at zero.

State clearly that lead time 7 days and safety factor 1.5 are project assumptions. Explain why 48,910 of 50,000 pairs are High: 48,910 have a historical stock-out rate above 20%.

## 7. Models — 1–2 minutes

Open **Model Evaluation**.

First identify the original models as same-period random-split baselines, not future forecasts:

Demand:

- RMSE 0.6178
- MAE 0.3702
- R² 0.8236

Stock-out:

- ROC-AUC 0.5576
- Accuracy 56.83%
- F1 0.4939
- Precision 57.26%
- Recall 89.93%

Explain that the stock-out model is a weak baseline and that the random same-period split is not future-safe. Point out the confusion matrix rather than hiding limitations.

Then show the separate future-oriented models:

- Demand: next-seven-day sales sum; chronological test RMSE 2.7378, MAE 1.6480, R² 0.9518 after nonnegative clipping.
- Stock-out: any stock-out in the next seven dates; ROC-AUC 0.7745.
- Test origins: June 19–25; outcomes run through July 2.
- The stock-out positive rate is 98.11%; the F2-selected threshold 0.05 predicts every test row positive. Recall is 100%, specificity is 0%, and accuracy matches the always-positive baseline.

Explain that end-of-origin measurements are used to predict only subsequent days, and that prediction scores are not calibrated probabilities. Mention that the test window has only seven origins.

## 8. Conclusion — 30 seconds

Summarize that NERO verifies the full Spark pipeline, provides historical analysis, preserved baselines, and separate future-oriented models with chronological validation. Conclude that more rolling-origin evaluation dates and a threshold balancing recall against false alarms are needed.
