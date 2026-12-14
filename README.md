# NERO — Inventory Intelligence & Stock-Out Prediction

NERO is a local university Big Data project that uses Apache Spark and PySpark to process retail inventory records, perform Spark SQL analysis, train Spark MLlib baseline models, calculate inventory recommendations, and present results through Streamlit.

## Project Team

| Member | Student ID |
|---|---:|
| Mahmoud Mohamed | 692400639 |
| Nour Eldin Yasser | 692400778 |
| Jasmine Mounir | 692400602 |
| Rahma Hussien | 692400653 |
| Nancy Hesham | 692400616 |

## Features

- Processes 4.85 million real retail records
- Uses Spark DataFrames, Spark SQL, window functions, and Parquet
- Performs demand and stock-out exploratory analysis
- Provides MLlib demand and stock-out baseline predictions
- Provides separate 7-day future-oriented demand and stock-out predictions
- Displays seven interactive dashboard pages
- Generates lead-time and safety-stock reorder quantities
- Provides CSV downloads and actual model evaluation metrics

## Technology

- Apache Spark / PySpark 3.5
- Spark SQL and Spark MLlib
- PyArrow and Parquet
- Pandas and NumPy
- Streamlit and Plotly
- Python 3

## Dataset

The project uses the real `FreshRetailNet-50K` dataset:

https://huggingface.co/datasets/ghfjkhukki/FreshRetailNet-50K

Verified source files:

| File | Records |
|---|---:|
| `data/raw/data/train.parquet` | 4,500,000 |
| `data/raw/data/eval.parquet` | 350,000 |
| Unioned processed dataset | 4,850,000 |

The original files are not modified or replaced.

## Architecture

```text
raw Hugging Face Parquet
  -> PySpark ingestion
  -> union and deduplication
  -> cleaning and validation
  -> Spark DataFrame / Spark SQL transformations
  -> lag, rolling, temporal features
  -> Parquet cleaned/transformed/final/aggregated outputs
  -> Spark MLlib demand and stock-out baselines
  -> Streamlit dashboard
```

## Project Structure

```text
app.py                         Streamlit application
run_pipeline.py                Complete pipeline entry point
assets/                        NERO logo and favicon artwork
src/
  data_loader.py               Dataset download/report
  spark_processor.py           Spark cleaning and transformations
  feature_engineering.py       Feature verification
  eda.py                       Spark SQL EDA
  demand_prediction.py         MLlib demand baseline
  stockout_prediction.py       MLlib stock-out baseline
  inventory_recommendations.py Recommendation generation
  future_prediction.py        7-day future features and temporal ML models
data/
  raw/                         Original downloaded data
  cleaned/                     Cleaned Parquet
  transformed/                 Engineered Parquet
  aggregated/                  Product/store aggregates
  final/                       ML feature Parquet
  inventory_recommendations/   Recommendation Parquet
  *_predictions/               Test prediction outputs
  future_model_features/       Historical features with separate future targets
  future_*_predictions/        Chronological future test outputs
models/                        Saved Spark MLlib pipelines and metrics
tests/                         Project and dashboard tests
```

## Installation

Java 8 or 11+ and Python 3.11 are recommended.

```powershell
cd D:\Projects\Nero
python -m pip install -r requirements-pipeline.txt
```

## Dataset Download

The raw dataset and large intermediate Parquet outputs are intentionally excluded from
Git. Compact, real Parquet outputs used by the dashboard and the saved MLlib models are
included so the deployed Streamlit app can show actual results without downloading the
raw data or running Spark. To reproduce the complete pipeline from a fresh clone,
download the original dataset first:

```powershell
python -m src.data_loader
```

Then run the full preprocessing and baseline-model pipeline to recreate the local
intermediate data and model artifacts:

```powershell
python run_pipeline.py
```

Train the additional future-oriented models after the cleaned Parquet data exists:

```powershell
python -m src.future_prediction
```

## Run the Pipeline

The complete pipeline and model training are in [run_pipeline.py](./run_pipeline.py).

```powershell
python run_pipeline.py
```

Individual modules:

```powershell
python -m src.spark_processor
python -m src.feature_engineering
python -m src.eda
python -m src.inventory_recommendations
python -m src.demand_prediction
python -m src.stockout_prediction
```

Do not rerun the complete pipeline unless the processed outputs or models need to be rebuilt.

Train the new future-oriented models separately from the existing pipeline:

```powershell
python -m src.future_prediction
```

This reads the existing `data/cleaned/` Parquet output, verifies daily store/product history,
and writes only new `future_*` datasets and model directories. It refuses to overwrite existing
future-model artifacts. It does not rerun or overwrite the 4.85-million-row preprocessing pipeline.

## Run the Dashboard

The dashboard uses a lightweight dependency set and the checked-in dashboard outputs:

```powershell
python -m pip install -r requirements.txt
```

Streamlit Community Cloud uses `requirements.txt` by default, so it does not install
PySpark or the pipeline-only dependencies.

Run locally with:

```powershell
cd D:\Projects\Nero
python -m streamlit run app.py
```

Open `http://localhost:8501`.

## AI Assistant

The Model Evaluation page can explain the displayed model results, and the separate
AI Assistant page supports questions about project findings and inventory
recommendations. These features call Gemini using `gemini-3.5-flash-lite`, with one
retry and a `gemini-3.8-flash` fallback if the service returns HTTP 503.
Configure `GOOGLE_API_KEY` in Streamlit secrets or as an environment variable; do not
add API keys to source files or commit them. For local Streamlit secrets, add this to
`.streamlit/secrets.toml` (the file is git-ignored):

```toml
GOOGLE_API_KEY = "your-api-key"
```

For Streamlit Community Cloud, add `GOOGLE_API_KEY` in the app's Secrets settings.
Local environment variables are also supported. If the key is not configured, AI
requests show a setup message and the rest of the dashboard remains available.

## Academic Deliverables

- [Academic project report (PDF)](./NERO_Academic_Report.pdf), generated from [ACADEMIC_REPORT.md](./ACADEMIC_REPORT.md)
- [Project presentation (PPTX)](./NERO_Project_Presentation.pptx)

## Run Tests

```powershell
python -m pytest -q
```

Tests verify source record counts, Parquet output existence, dashboard page rendering, recommendation formulas and priorities, and the stock-out confusion matrix.

## Dashboard Pages

1. Executive Overview
2. Big Data Analytics
3. Demand Analytics
4. Stock-Out Risk
5. Restocking
6. Model Evaluation
7. Dataset & Architecture

## Existing Same-Period Baseline Results

| Metric | Result |
|---|---:|
| Cleaned/transformed/final records | 4,850,000 |
| Product/store aggregates | 50,000 |
| Demand RMSE | 0.6178369519 |
| Demand MAE | 0.3701875936 |
| Demand R² | 0.8235980566 |
| Stock-out ROC-AUC | 0.5576041075 |
| Stock-out accuracy | 56.83494933% |
| Stock-out F1 | 0.4938759322 |
| Stock-out precision | 57.25644606% |
| Stock-out recall | 89.93413250% |

### Future-Oriented 7-Day Models

The source has 90 consecutive training days (March 28–June 25) and seven later evaluation
days (June 26–July 2), with 50,000 rows per date and no date overlap. The future model uses
origins June 19–25 for testing and labels the next seven dates, ending July 2.

| Future target | Metric | Result |
|---|---|---:|
| Next-seven-day demand sum | RMSE (nonnegative served forecast) | 2.7378407075 |
| Next-seven-day demand sum | MAE (nonnegative served forecast) | 1.6480154617 |
| Next-seven-day demand sum | R² (nonnegative served forecast) | 0.9518245795 |
| Any stock-out in next seven days | ROC-AUC | 0.7744880362 |
| Any stock-out in next seven days | Recall | 100% |
| Any stock-out in next seven days | Precision | 98.11342857% |
| Any stock-out in next seven days | F1 | 0.9904773167 |
| Any stock-out in next seven days | Accuracy | 98.11342857% |

The test stock-out target is highly imbalanced: 343,397/350,000 (98.11%) are positive.
The F2 threshold selected on earlier validation data is 0.05; at that threshold every test
row is predicted positive, yielding 100% recall but 0% specificity. Its accuracy equals the
always-positive baseline, so thresholded predictions are not a useful alert policy despite
the ranking AUC. The score is not calibrated as a real-world probability.

The future demand target is the sum of daily sales over origin+1 through origin+7.
Forecast features are available through the origin date; no future target, future sales,
or future stock label is an input. Demand forecasts used by the dashboard are clipped at zero;
353 raw linear-regression outputs were negative, with the clipped metrics above.
Sales are only a proxy for demand and may be censored when inventory is unavailable.

## Recommendation Assumptions

The reorder formula uses a 7-day lead time and 1.5 safety-stock factor. These are project assumptions, not values supplied by the dataset.

Priority thresholds:

- High: historical stock-out rate > 20%
- Medium: historical stock-out rate > 5% and <= 20%
- Low: historical stock-out rate <= 5%

The saved result has 48,910 High, 912 Medium, and 178 Low recommendations.

## Limitations

- Local Spark mode depends on laptop memory and CPU.
- The preserved baseline demand model is same-period; use the separate 7-day model for future-oriented estimates.
- The preserved baseline stock-out model uses same-period information and a random split (AUC 0.5576); it is not a future-safe evaluation.
- The new 7-day test uses only seven origin dates; its seven-day target windows overlap with one another, although train/test label periods do not overlap.
- The new stock-out horizon has a very high positive class rate, and the recall-first threshold classifies every test row as positive.
- The historical stock-out rate is not a calibrated future probability.
- The stock-out label means `stock_hour6_22_cnt == 0`; interpretation should be confirmed with the dataset publisher.
- The future demand target is realized sales rather than latent customer demand and can be affected by stock-outs.
