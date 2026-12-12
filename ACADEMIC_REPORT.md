# NERO: Inventory Intelligence & Stock-Out Prediction

## Project Team

| Member | Student ID |
|---|---:|
| Mahmoud Mohamed | 692400639 |
| Nour Eldin Yasser | 692400778 |
| Jasmine Mounir | 692400602 |
| Rahma Hussien | 692400653 |
| Nancy Hesham | 692400616 |

## 1. Introduction

NERO is an academic inventory analytics system for examining retail demand and stock availability. It uses Apache Spark for large-scale processing and Spark MLlib for baseline machine-learning results. Streamlit provides a professional interface for interacting with processed outputs.

## 2. Problem Statement

Retail inventory decisions require analysis across many stores and products. The project processes large data in place, creates historical demand and availability summaries, and compares current inventory assumptions against observed stock-out patterns.

## 3. Objectives

The objectives are to:

- process millions of real retail records;
- demonstrate Spark DataFrames and Spark SQL;
- clean and transform data into Parquet;
- analyze demand, categories, stores, and stock-outs;
- train baseline MLlib forecasting and classification models;
- calculate reorder recommendations;
- present verified results in an interactive dashboard.

## 4. Dataset

The project uses [FreshRetailNet-50K](https://huggingface.co/datasets/ghfjkhukki/FreshRetailNet-50K).

Verified files:

- Training: 4,500,000 records
- Evaluation: 350,000 records
- Unioned source dataset: 4,850,000 records
- Date range: 2024-03-28 to 2024-07-02
- 898 stores
- 865 products
- 18 cities

The raw files remain unchanged. The project does not add fake records or duplicate rows to reach 4.85 million.

## 5. Big Data Challenges

Processing nearly five million records requires partitioned storage, distributed DataFrame operations, and memory-aware local execution. Spark avoids loading the complete raw dataset into Python/Pandas for the pipeline. Aggregated and prediction outputs are smaller and suitable for dashboard interaction.

## 6. System Architecture

```text
RAW PARQUET
  -> PySpark read
  -> Union of train and evaluation files
  -> Validation and deduplication
  -> Spark transformations
  -> Spark SQL EDA
  -> Parquet outputs
  -> Spark MLlib models
  -> Inventory recommendations
  -> Streamlit dashboard
```

## 7. Data Preprocessing

PySpark:

- reads and unions both source files;
- converts the string date to a date type;
- removes exact store/product/date duplicates;
- removes null or negative sales;
- fills missing discount and activity/holiday defaults;
- calculates temporal features;
- derives `stockout`, `low_stock`, and `zero_sales`;
- aggregates hourly sales and stock-status arrays;
- creates lag and rolling-demand features;
- writes cleaned, transformed, final, and aggregated Parquet datasets.

Existing verification found no missing scalar values in the required columns and zero negative sales. The cleaned and transformed datasets contain 4,850,000 records each.

## 8. Apache Spark Implementation

The project uses Spark DataFrames and Spark SQL. The EDA registers the transformed DataFrame as `nero_inventory` and executes SQL queries for monthly demand, category demand, store performance, and stock-out summaries. Spark window functions create one-day and seven-day lag features and a seven-day historical rolling average.

## 9. Exploratory Data Analysis

Spark SQL analysis produced:

- 5 monthly demand rows;
- 32 category demand rows;
- 898 store performance rows;
- 2,135,444 observations with stock-out label 0;
- 2,714,556 observations with stock-out label 1;
- Overall observed stock-out rate: 55.9702268%.

## 10. Demand Forecasting

The saved demand model is Spark MLlib linear regression. Its features include lag demand, rolling demand, stock count, promotion, calendar, weather, and holiday/activity values.

Verified test metrics:

| Metric | Result |
|---|---:|
| RMSE | 0.6178369519 |
| MAE | 0.3701875936 |
| R² | 0.8235980566 |
| Test rows | 969,678 |

Important limitation: the model uses a random 80/20 split and the target is `sale_amount` for the same row. It is a same-period baseline, not a future-day forecast. Current and lag features do not provide sufficient evidence of future safety. The date column and train/test relationship should be separated chronologically before production forecasting.

## 11. Stock-Out Prediction

The stock-out label is derived as:

```text
stockout = 1 when stock_hour6_22_cnt == 0
stockout = 0 otherwise
```

The Spark MLlib logistic-regression baseline achieved:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.5576041075 |
| Accuracy | 56.83494933% |
| F1 | 0.4938759322 |
| Precision | 57.25644606% |
| Recall | 89.93413250% |
| Test rows | 969,678 |

Verified confusion matrix:

|  | Predicted No Stock-Out | Predicted Stock-Out |
|---|---:|---:|
| Actual No Stock-Out | 63,539 | 363,990 |
| Actual Stock-Out | 54,572 | 487,577 |

The model predicts many actual stock-out cases but also generates many false positives. AUC near 0.558 indicates weak discrimination. The model uses same-period `sale_amount` and random splitting. It should not be presented as genuinely future stock-out prediction. The weak result is reported honestly rather than artificially improved.

## 12. Inventory Recommendations

The existing reorder quantity formula is:

```text
reorder = max(
    0,
    average_demand * 7
    + demand_standard_deviation * 1.5
    - average_stock_count
)
```

The 7-day lead time and 1.5 safety factor are project assumptions, not dataset values. Priority is based on historical stock-out rate:

- High: > 20%
- Medium: > 5% and <= 20%
- Low: <= 5%

Actual output:

- 48,910 High
- 912 Medium
- 178 Low
- Total: 50,000
- High share: 97.82%

The high result is consistent with the underlying aggregate: 48,910 of 50,000 product/store pairs have a historical stock-out rate above 20%. It is not artificially adjusted. These rates describe observed historical records and are not calibrated future probabilities.

## 13. Dashboard

The seven dashboard pages are:

1. Executive Overview
2. Big Data Analytics
3. Demand Analytics
4. Stock-Out Risk
5. Restocking
6. Model Evaluation
7. Dataset & Architecture

The dashboard loads processed Parquet summaries and prediction outputs. CSV downloads export the displayed tables.

## 14. Results and Discussion

The project demonstrates actual large-data Spark processing and persistent Parquet outputs. The demand baseline explains substantial variance for the random same-period test split, but its R² does not prove future forecast quality. The stock-out baseline has limited ROC-AUC despite high recall. Recommendation quantities are internally consistent and priorities match the verified thresholds.

## 15. Limitations

- Local Spark execution is constrained by laptop memory and CPU.
- The preserved baseline models use random splits and same-period targets; they should not be treated as future forecasts.
- The new chronological test covers only seven origin dates, and adjacent seven-day target windows overlap, so test observations are correlated.
- Future demand uses realized sales and may be censored by stock-outs.
- The future stock-out class is highly imbalanced and the recall-first threshold predicts all test cases positive.
- The stock-out label depends on the publisher's stock-hour field semantics.
- The historical stock-out rate is not a future probability.
- Lead time and safety-factor assumptions are not supplied by the dataset.
- More rolling-origin evaluation periods and stronger models are needed before operational use.

## 16. Future Improvements

A safer next iteration would:

- retain the chronological future setup and expand rolling-origin evaluation over more dates;
- test a probability threshold with an explicit false-alarm/recall cost trade-off;
- calibrate stock-out scores and report precision-recall curves;
- validate whether origin-day values are available at the intended decision time;
- compare gradient boosted trees or time-series models;
- obtain real lead times and safety-stock policies;
- validate stock-out label semantics with domain experts;
- deploy in a cluster for Spark executors and larger scale.

## 17. Conclusion

NERO provides a complete, inspectable academic Big Data implementation based on real data. It accurately distinguishes verified processing results, baseline model evaluation, and project assumptions. Remaining limitations are documented rather than hidden.

## 18. Future-Oriented Model Upgrade

The source contains 90 daily training dates from March 28 through June 25, followed by seven daily evaluation dates from June 26 through July 2. Each date contains 50,000 rows. PySpark verified that each store/product pair has all 97 daily observations. The new models reuse the existing cleaned Parquet data; they do not rerun or overwrite the preprocessing pipeline or old baseline artifacts.

### Prediction origin and horizon

The forecast is issued at the end of an origin date after that date's sales and stock observation are known. The target covers the following seven calendar days, from origin + 1 through origin + 7.

- Demand target: sum of `sale_amount` across the following seven dates.
- Stock-out target: 1 if any future daily stock-out occurs in those seven dates.
- Test origins: June 19–25, 2024.
- Test outcomes: June 20–July 2 for the respective origins; the last test horizon ends July 2.

### Features and leakage control

Features use observed values no later than the origin date: origin-day demand and stock count, demand lag 1, demand lag 7, a seven-observation historical demand mean through the origin date, a seven-observation stock-out rate through the origin date, weekday, and month. Future weather, future sales, future stock levels, and the future target labels are excluded from model features.

The demand target is realized sales quantity, not directly observed unconstrained customer demand. Sales can be limited by unavailable inventory, so the model may learn censored demand.

Demand and stock-out features share these historical inputs. Same-day measurements are allowed because the forecast is defined at end of day. The test target begins on the next calendar date. Feature tests verify that target columns are not accepted as model inputs.

### Chronological split

- Initial stock-out model fit: origins through May 21.
- Validation: May 29–June 11.
- Final model fit: origins through June 11.
- Final test: origins June 19–25.

The May 22–28 gap ensures initial training labels end by May 28 before validation origins start. The June 12–18 gap ensures final training labels end by June 18 before test origins start. Thus training labels do not extend into the final test target period. Validation labels are used to choose the stock-out decision threshold; the test set is not used for threshold tuning.

### Future demand results

The Linear Regression model trained on 3,450,000 origin observations and was evaluated on 350,000 chronological test observations.

| Metric | Raw linear output | Nonnegative served forecast |
|---|---:|---:|
| RMSE | 2.7379461912 | 2.7378407075 |
| MAE | 1.6484454643 | 1.6480154617 |
| R² | 0.9518208672 | 0.9518245795 |

The raw linear model produced 353 negative predictions out of 350,000. Demand cannot be negative, so the dashboard's operational series clips those values at zero. The test metrics above are genuine measurements from saved predictions. These seven-day total errors are not directly comparable with the earlier same-day baseline errors.

### Future stock-out results

The Logistic Regression model predicts any stock-out in the next seven dates. It used 3,450,000 final training observations and 350,000 chronological test observations. Threshold candidates from 0.05 to 0.95 were evaluated on the earlier validation period using F2, which weights recall more heavily. Threshold 0.05 maximized F2 on validation.

| Metric | Test result |
|---|---:|
| ROC-AUC | 0.7744880362 |
| Accuracy | 98.11342857% |
| Precision | 98.11342857% |
| Recall | 100% |
| F1 | 0.9904773167 |
| Test positives | 343,397 / 350,000 (98.11%) |

At the selected threshold, all 350,000 test rows are predicted positive:

- True positives: 343,397
- False positives: 6,603
- True negatives: 0
- False negatives: 0
- Specificity: 0%

Accuracy equals the always-positive majority-class baseline. Recall is 100%, but no negative cases are identified. The AUC indicates ranking separation, but the selected operating threshold is not a useful alert policy without further threshold work. The model score is not calibrated as a real-world probability. The high positive rate is expected for an “any event in seven days” label when the source's daily stock-out rate is high.

### Baseline comparison and limitations

The prior same-period models and their metric files remain preserved. The baseline demand target is the same row's sales; the baseline stock-out target is the same row's stockout label. Both used random row splits. New models instead use future seven-day targets and chronological boundaries. Since targets, horizons, positive rates, and split methods differ, baseline-versus-future metrics are contextual rather than a controlled apples-to-apples model comparison.

The future test spans only seven origin dates, so outcomes from adjacent origins overlap. The seven-day split embargo prevents train/test target-period overlap, but test rows are still temporally correlated. Further work should use rolling-origin backtests over more dates, class-imbalance-aware threshold selection with a clearly chosen recall/false-alarm trade-off, calibrated scores, and more evaluation periods.
