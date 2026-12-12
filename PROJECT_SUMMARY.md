# NERO Project Summary

## Project Team

| Member | Student ID |
|---|---:|
| Mahmoud Mohamed | 692400639 |
| Nour Eldin Yasser | 692400778 |
| Jasmine Mounir | 692400602 |
| Rahma Hussien | 692400653 |
| Nancy Hesham | 692400616 |

## Problem

NERO analyzes large retail inventory records to understand demand, stock availability, stock-out patterns, and restocking quantities.

## Dataset

- `FreshRetailNet-50K`
- 4,500,000 training records
- 350,000 evaluation records
- 4,850,000 unioned records
- 898 stores
- 865 products
- 18 cities

Source: https://huggingface.co/datasets/ghfjkhukki/FreshRetailNet-50K

## Technologies

- Apache Spark and PySpark
- Spark SQL
- Spark MLlib
- PyArrow and Parquet
- Pandas and NumPy
- Streamlit
- Plotly

## Architecture

Raw Parquet -> PySpark cleaning -> Spark transformations -> Parquet -> Spark SQL EDA -> MLlib models -> Streamlit dashboard

## Dashboard Pages

1. Executive Overview
2. Big Data Analytics
3. Demand Analytics
4. Stock-Out Risk
5. Restocking
6. Model Evaluation
7. Dataset & Architecture

## Big Data Results

- Cleaned records: 4,850,000
- Transformed records: 4,850,000
- Final records: 4,850,000
- Product/store aggregates: 50,000
- Stock-out observations: 2,714,556
- Observed stock-out rate: 55.9702268%

## Machine Learning Results

Demand linear regression:

- RMSE: 0.6178369519
- MAE: 0.3701875936
- R²: 0.8235980566

Stock-out logistic regression:

- ROC-AUC: 0.5576041075
- Accuracy: 56.83494933%
- F1: 0.4938759322
- Precision: 57.25644606%
- Recall: 89.93413250%

## Main Findings

- 48,910 of 50,000 recommendations are High priority.
- The high-priority share is 97.82% because most product/store pairs have historical stock-out rates above 20%.
- The stock-out model has weak discrimination and is not future-safe evidence.
- The reorder lead-time and safety-factor values are project assumptions.

## Limitations

- The preserved baseline models still use random splits and same-period targets; only the new future models use chronological splits.
- The future models' seven-day test contains only seven origin dates and overlapping target windows.
- The 7-day lead time and 1.5 safety factor are assumptions.
- Historical stock-out rates are not guaranteed future probabilities.
- Future demand uses realized sales as its target, which can be censored by stock-outs.

## Future-Oriented Upgrade

The project now includes separate PySpark future models built from existing cleaned Parquet data:

- Demand target: sales sum during the seven dates after the origin date.
- Stock-out target: any stock-out during those same seven future dates.
- Historical features only through the origin date.
- Chronological training, validation, and test periods, with a seven-day embargo between target windows.
- Test origins: June 19–25, 2024; target outcomes end July 2.

Future demand (nonnegative served output):

- RMSE: 2.7378407075
- MAE: 1.6480154617
- R²: 0.9518245795

Future stock-out:

- ROC-AUC: 0.7744880362
- Precision: 98.11342857%
- Recall: 100%
- Specificity: 0%
- F1: 0.9904773167
- Accuracy: 98.11342857%

The future stock-out class is 98.11% positive. The validation-selected F2 threshold of 0.05 predicts every test row positive, so recall is perfect but specificity is zero and accuracy matches an always-positive baseline. The score is not calibrated. The test period contains only seven origin dates and overlapping future horizons. Sales are a proxy for demand and may be censored when inventory is unavailable.
