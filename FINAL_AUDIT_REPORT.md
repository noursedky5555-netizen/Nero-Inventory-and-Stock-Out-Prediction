# NERO Final Academic and Technical Audit

## 1. Scope Inspected

Inspected:

- `app.py`
- `run_pipeline.py`
- `src/` modules
- `tests/`
- `models/` metric and model directories
- `data/` raw and processed Parquet outputs
- `README.md`
- `ACADEMIC_REPORT.md`
- `requirements.txt`

No full pipeline was rerun and no raw or processed data was overwritten.

## 2. Final Status Summary

| Area | Status | Evidence |
|---|---|---|
| Dataset record counts | PASS | 4.5 million train and 350,000 evaluation rows |
| Unioned source count | PASS | 4.85 million |
| Cleaned/transformed/final Parquet | PASS | 4.85 million each |
| Aggregated Parquet | PASS | 50,000 product/store rows |
| Recommendation formula | PASS | Formula mismatch and negative quantities both verified as zero |
| Recommendation priorities | PASS | 48,910 High, 912 Medium, 178 Low |
| Dashboard pages | PASS | 7/7 render under Streamlit AppTest |
| Live dashboard health | PASS | HTTP 200 and `ok` |
| Saved demand metrics | WARNING | Valid baseline metrics, but same-period random-split design is not future forecasting |
| Saved stock-out metrics | WARNING | Valid baseline metrics, but weak AUC and same-period random-split design |
| Confusion matrix | PASS | Reproduced exactly from saved prediction output |
| Future-oriented target leakage | PASS | New targets use next seven dates; model features are available through origin date |
| Chronological evaluation | PASS | Seven-day label embargo separates initial train/validation and final train/test |
| Future stock-out operating threshold | WARNING | F2 threshold gives 100% recall but predicts every test case positive |
| Documentation | PASS | README, academic report, demo, viva, and summary completed |
| Cluster-scale deployment | NOT VERIFIED | Local laptop execution only |

## 3. Problems Discovered

1. The dashboard displayed a category selector in Demand Analytics even though the saved aggregate did not contain category information. This was misleading and is fixed.
2. The Stock-Out Risk page could call `.max()` or `.mean()` on an empty filtered table at extreme thresholds. This is fixed with an empty-result check.
3. The previous documentation could be read as evidence of a future demand or stock-out forecast. The audit now clearly labels the saved results as same-period baseline results.
4. Confusion-matrix, precision, recall, and the positive stock-out probability were not previously presented in the model page. These are now included.
5. Lead time and safety factor were assumptions but were not always labeled as assumptions. They are now clearly labeled.

## 4. Problems Fixed

- Removed the unconnected category filter.
- Added a category-demand chart from the saved Spark SQL EDA output.
- Added empty-filter handling to Stock-Out Risk.
- Added store and priority filters to Restocking.
- Added stock-out test-prediction samples to Stock-Out Risk.
- Added confusion matrix, precision, and recall to Model Evaluation.
- Added clear same-period/random-split limitations.
- Added actual positive stock-out probability extraction from the saved vector representation.
- Completed README and academic report structure.
- Added demonstration, viva, and project-summary files.
- Added tests for recommendation formula, thresholds, and confusion matrix.

## 5. Dataset and Parquet Verification

Direct Parquet inspection verified:

- Train: 4,500,000
- Evaluation: 350,000
- Cleaned: 4,850,000
- Transformed: 4,850,000
- Final: 4,850,000
- Aggregated: 50,000
- Inventory recommendations: 50,000
- Demand test predictions: 969,678
- Stock-out test predictions: 969,678

No raw or processed file was regenerated during this audit.

## 6. Machine-Learning Verification

### Demand

PASS as a baseline metric reproduction:

- RMSE: 0.6178369519
- MAE: 0.3701875936
- R²: 0.8235980566
- Test rows: 969,678

WARNING for forecasting meaning:

- Random split
- Same-period target
- No demonstrated chronological future holdout

### Future Demand

PASS as a genuinely future-oriented seven-day target:

- Training rows: 3,450,000
- Test rows: 350,000
- Test origins: 2024-06-19 through 2024-06-25
- Outcomes through 2024-07-02
- Nonnegative served-output RMSE: 2.7378407075
- Nonnegative served-output MAE: 1.6480154617
- Nonnegative served-output R²: 0.9518245795
- Raw negative outputs clipped for dashboard: 353

The target is realized sales over the next seven dates, not unconstrained customer demand.

### Stock-Out

PASS as saved baseline metric reproduction:

- ROC-AUC: 0.5576041075
- Accuracy: 56.83494933%
- F1: 0.4938759322
- Precision: 57.25644606%
- Recall: 89.93413250%

Confusion matrix:

- True negatives: 63,539
- False positives: 363,990
- False negatives: 54,572
- True positives: 487,577

### Future Stock-Out

PASS as a future label and chronological holdout:

- Target: any stock-out from origin + 1 through origin + 7
- ROC-AUC: 0.7744880362
- Precision: 98.11342857%
- Recall: 100%
- F1: 0.9904773167
- Accuracy: 98.11342857%
- Test positive rate: 98.11%
- Confusion matrix: TN 0, FP 6,603, FN 0, TP 343,397
- Threshold: 0.05, selected by F2 on the earlier validation period

WARNING: every test case is predicted positive, so specificity is 0% and accuracy matches an always-positive classifier.

## 7. Leakage Assessment

PASS for the new model feature/target chronology:

- New future targets start after the origin date.
- New model features use data available through the origin date.
- A seven-day gap prevents training target periods from overlapping validation/test origin dates.

WARNING for the preserved same-period baselines, which remain unchanged and should not be used as future-safe forecasts.

## 8. Recommendation Verification

PASS:

- Formula: `max(0, average_demand * 7 + demand_stddev * 1.5 - average_stock_count)`
- Negative quantities: 0
- Formula mismatch count: 0
- High: 48,910
- Medium: 912
- Low: 178
- High share: 97.82%

The high share is mathematically explained by 48,910 pairs exceeding a historical stock-out rate of 20%. It is not fabricated.

## 9. Testing

Executed:

```powershell
python -m pytest -q
```

Result: 14 passed.

Tests cover:

- project layout
- real source files
- source record counts
- processed output counts
- processed Parquet directories
- all seven dashboard page names
- dashboard predictions and recommendations integration
- recommendation formula and priority counts
- confusion-matrix reconstruction
- chronological target and feature leakage guards
- future output dates, ranges, and metric reproduction
- Streamlit AppTest rendering

## 10. Remaining Limitations

- Local Spark mode is hardware-dependent.
- Preserved baseline models remain same-period/random-split models.
- Future test spans only seven origin dates; rolling-origin validation needs more periods.
- Future stock-out model predicts all cases positive at the recall-prioritized selected threshold.
- Future demand uses realized sales and may be censored by stock-outs.
- The stock-out model score is not calibrated as a real-world probability.
- Stock-out semantics should be confirmed with the dataset publisher.
- 7-day lead time and 1.5 safety factor are assumptions.
- Historical stock-out rates are not calibrated future probabilities.

## 11. Files Modified or Created

Modified:

- `app.py`
- `README.md`
- `ACADEMIC_REPORT.md`
- `models/stockout_metrics.json`
- `models/future_model_metrics.json`
- `tests/test_project.py`

Created:

- `DEMO_GUIDE.md`
- `VIVA_QUESTIONS.md`
- `PROJECT_SUMMARY.md`
- `FINAL_AUDIT_REPORT.md`
- `src/future_prediction.py`
- `tests/test_future_prediction.py`

## 12. Launch Commands

```powershell
cd D:\Projects\Nero
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

Open `http://localhost:8501`.
