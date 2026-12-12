# NERO Viva Questions

## 1. What problem does NERO solve?
NERO helps analyze retail demand, stock availability, historical stock-out risk, and reorder quantities across stores and products.

## 2. Why is this a Big Data project?
It processes 4.85 million real records using PySpark and saves multiple large Parquet outputs.

## 3. What is Apache Spark?
Apache Spark is a distributed data-processing engine designed for large datasets.

## 4. What is PySpark?
PySpark is the Python API for Apache Spark.

## 5. Why use Parquet?
Parquet is a compressed columnar format that is efficient for Spark analytics.

## 6. What is a Spark DataFrame?
A Spark DataFrame is a distributed table with named columns and a schema.

## 7. What is Spark SQL?
Spark SQL executes SQL queries over Spark DataFrames.

## 8. What was deduplicated?
NERO removes exact duplicate store, product, and date combinations.

## 9. How many source records are used?
4.5 million training records plus 350,000 evaluation records, totaling 4.85 million.

## 10. Why are no synthetic rows used?
The dataset was downloaded and counted directly from real Hugging Face Parquet files.

## 11. What is EDA?
Exploratory Data Analysis investigates data through counts, distributions, summaries, and visual patterns.

## 12. What EDA was performed?
Monthly and category demand, store performance, and stock-out summaries.

## 13. What does `stockout` mean in this project?
It means `stock_hour6_22_cnt == 0` in the source record.

## 14. Is that definition guaranteed by the dataset publisher?
The project uses the field as implemented but recommends confirmation with the dataset owner.

## 15. What is MLlib?
Spark MLlib is Spark's distributed machine-learning library.

## 16. Which demand model was used?
A Spark MLlib Linear Regression baseline.

## 17. What is RMSE?
RMSE measures the typical prediction error in the target's original units, with larger errors weighted more heavily.

## 18. What is MAE?
MAE is the average absolute difference between actual and predicted demand.

## 19. What is R²?
R² indicates how much variance the model explains relative to a mean-only baseline.

## 20. What are the demand results?
RMSE 0.6178, MAE 0.3702, R² 0.8236.

## 21. Why was future forecasting not claimed in the original baseline?
The original demand model used a random split and same-period target. The upgraded model now predicts the sum over the next seven dates using chronological splits.

## 22. What stock-out model was used?
Spark MLlib Logistic Regression.

## 23. What is ROC-AUC?
ROC-AUC measures ranking discrimination across probability thresholds.

## 24. What is precision?
Of all predicted stock-outs, precision is the proportion that were genuinely stock-outs.

## 25. What is recall?
Of all actual stock-outs, recall is the proportion detected by the model.

## 26. What is F1?
F1 is the harmonic mean of precision and recall.

## 27. What are the stock-out results?
ROC-AUC 0.5576, accuracy 56.83%, F1 0.4939, precision 57.26%, recall 89.93%.

## 28. Why is the original stock-out baseline weak?
Its AUC is near random and it uses same-period features with random splitting. A separate future-horizon model is also available.

## 29. What is data leakage?
Leakage occurs when the model uses information unavailable at real prediction time.

## 30. Was leakage found?
The audit found same-period target design and random-split limitations in the old baselines. The upgraded model targets the next seven dates and only uses features available through the origin date.

## 31. What is a lag feature?
A lag feature uses a previous value for the same store and product.

## 32. What is a rolling feature?
A rolling feature summarizes previous observations over a time window.

## 33. Why use window functions?
Spark window functions calculate lag and rolling values in DataFrame partition order.

## 34. What is the reorder formula?
Average demand × lead time + demand standard deviation × safety factor - average stock count, clipped at zero.

## 35. Are lead time and safety factor supplied by the dataset?
No. They are clearly labeled project assumptions of 7 days and 1.5.

## 36. Why are 97.82% of recommendations High?
48,910 of 50,000 product/store pairs have an observed historical stock-out rate above 20%.

## 37. Is that guaranteed future risk?
No. It is a historical aggregate, not a calibrated future probability.

## 38. What is safety stock?
Extra inventory intended to protect against demand or supply uncertainty.

## 39. What is lead time?
The time between placing a replenishment order and receiving inventory.

## 40. What are the priority thresholds?
High above 20%, Medium above 5% and up to 20%, and Low at 5% or below.

## 41. Why is Pandas not used for the complete pipeline?
PySpark performs the large ingestion, cleaning, transformations, EDA, aggregations, and ML. Pandas is mainly used to place dashboard-sized results in tables and charts.

## 42. What are the seven dashboard pages?
Executive Overview, Big Data Analytics, Demand Analytics, Stock-Out Risk, Restocking, Model Evaluation, and Dataset & Architecture.

## 43. How are CSV exports implemented?
The dashboard converts displayed Pandas DataFrames to CSV and provides a Streamlit download button.

## 44. How are dashboard results kept fresh?
The app reads saved Parquet outputs and JSON metrics instead of rerunning Spark at startup.

## 45. What should be done before production use?
Expand chronological rolling-origin validation, improve threshold trade-offs, confirm stock-out semantics, and obtain real operational lead times and safety policies.

## 46. What does the future demand model predict?
It predicts total sales over the seven calendar days after each forecast origin date.

## 47. How are future labels kept out of features?
Model features contain only observations available through the origin date. Future sales, stock-outs, and the future target columns are excluded.

## 48. How was the time split organized?
The stock-out threshold validation uses May 29–June 11 after initial training through May 21. Final fitting ends June 11, and testing uses origins June 19–25. The gaps prevent train labels from extending into later evaluation periods.

## 49. Why is future stock-out accuracy 98.11%?
The seven-day “any stock-out” target is positive for 98.11% of test rows. The recall-first threshold predicts every row positive, matching the always-positive baseline accuracy.

## 50. Is the future stock-out model a useful alert system now?
Not at the selected operating threshold: it has 100% recall but zero specificity, so it flags every test row. Its AUC is 0.7745, but threshold selection and class imbalance need further work.

## 51. Why does the demand model clip predictions at zero?
Linear regression can output negative values even though demand cannot be negative. The dashboard clips those outputs for operational display and reports the resulting metrics separately.

## 52. Are the baseline and future metrics directly comparable?
No. They predict different targets over different horizons and use different splitting methods.

## 53. What is F2 and why use it?
F2 is an F-score that gives recall more weight than precision. It was selected because missing a future stock-out can be costly, but this resulted in an all-positive classifier at the chosen threshold.

## 54. Does the future demand target equal true customer demand?
Not necessarily. It is observed sales over the next seven dates; if stock is unavailable, sales may be lower than unconstrained customer demand.

## 55. Why are test results based on only seven origin dates?
The dataset has only seven dates after the 90-day training span. Those seven dates allow outcomes through July 2 for a seven-day horizon, but more history is needed for a robust rolling-origin evaluation.
