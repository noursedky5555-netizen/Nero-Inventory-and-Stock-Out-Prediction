import json
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import roc_auc_score
import pytest

from src.future_prediction import classification_metrics

ROOT = Path(__file__).resolve().parents[1]


def test_project_layout():
    assert (ROOT / "app.py").exists()
    assert (ROOT / "run_pipeline.py").exists()
    assert (ROOT / "src" / "spark_processor.py").exists()


def test_real_dataset_available():
    train = ROOT / "data" / "raw" / "data" / "train.parquet"
    eval = ROOT / "data" / "raw" / "data" / "eval.parquet"
    assert train.exists()
    assert eval.exists()


def test_processing_stats_are_real():
    path = ROOT / "data" / "processing_stats.json"
    if not path.exists():
        return
    stats = json.loads(path.read_text(encoding="utf-8"))
    assert stats["train_rows"] == 4_500_000
    assert stats["eval_rows"] == 350_000
    assert stats["raw_rows"] == 4_850_000
    assert stats["parquet_verification"]["final"] == stats["clean_rows"]


def test_parquet_source_counts_match_dataset_report():
    train = pq.ParquetFile(ROOT / "data" / "raw" / "data" / "train.parquet")
    eval = pq.ParquetFile(ROOT / "data" / "raw" / "data" / "eval.parquet")
    assert train.metadata.num_rows == 4_500_000
    assert eval.metadata.num_rows == 350_000


def test_processed_outputs_exist():
    for directory in (
        "cleaned", "transformed", "aggregated", "final",
        "eda", "inventory_recommendations", "demand_predictions",
        "stockout_predictions",
    ):
        assert (ROOT / "data" / directory).exists()


def test_dashboard_defines_all_seven_pages():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for page_name in (
        "Executive Overview",
        "Big Data Analytics",
        "Demand Analytics",
        "Stock-Out Risk",
        "Restocking",
        "Model Evaluation",
        "Dataset & Architecture",
    ):
        assert page_name in app
    assert '"data/demand_predictions", store_id=' in app
    assert '"data/stockout_predictions", store_id=' in app
    assert 'read_parquet("data/inventory_recommendations")' in app
    assert '"data/future_demand_predictions", store_id=' in app
    assert '"data/future_stockout_predictions", store_id=' in app


def test_dashboard_requirements_do_not_install_spark():
    dashboard_requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    pipeline_requirements = (ROOT / "requirements-pipeline.txt").read_text(
        encoding="utf-8"
    )
    assert "pyspark" not in dashboard_requirements.lower()
    assert "pyspark" in pipeline_requirements.lower()


def test_recommendation_formula_and_priority_are_consistent():
    recommendations = ds.dataset(
        ROOT / "data" / "inventory_recommendations", format="parquet"
    ).to_table().to_pandas()
    expected = (
        recommendations["avg_demand"].fillna(0) * 7
        + recommendations["demand_stddev"].fillna(0) * 1.5
        - recommendations["avg_stock_count"].fillna(0)
    ).clip(lower=0)
    assert (expected - recommendations["recommended_reorder"]).abs().max() < 1e-6
    assert (recommendations["recommended_reorder"] < 0).sum() == 0

    expected_priority = pd.cut(
        recommendations["stockout_rate"],
        bins=[-0.01, 0.05, 0.20, 1.01],
        labels=["Low", "Medium", "High"],
    )
    assert expected_priority.astype(str).tolist() == recommendations["priority"].tolist()
    assert recommendations["priority"].value_counts().to_dict() == {
        "High": 48910,
        "Medium": 912,
        "Low": 178,
    }


def test_saved_stockout_predictions_reproduce_confusion_matrix():
    predictions = ds.dataset(
        ROOT / "data" / "stockout_predictions", format="parquet"
    ).to_table().to_pandas()
    tn = int(((predictions["label"] == 0) & (predictions["prediction"] == 0)).sum())
    fp = int(((predictions["label"] == 0) & (predictions["prediction"] == 1)).sum())
    fn = int(((predictions["label"] == 1) & (predictions["prediction"] == 0)).sum())
    tp = int(((predictions["label"] == 1) & (predictions["prediction"] == 1)).sum())
    assert (tn, fp, fn, tp) == (63539, 363990, 54572, 487577)
    metrics = json.loads((ROOT / "models" / "stockout_metrics.json").read_text())
    assert metrics["confusion_matrix"] == {
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def test_future_prediction_outputs_and_metrics_are_valid():
    demand = ds.dataset(
        ROOT / "data" / "future_demand_predictions", format="parquet"
    ).to_table().to_pandas()
    stockout = ds.dataset(
        ROOT / "data" / "future_stockout_predictions", format="parquet"
    ).to_table().to_pandas()
    metrics = json.loads(
        (ROOT / "models" / "future_model_metrics.json").read_text(encoding="utf-8")
    )
    assert (ROOT / "models" / "future_demand_model").exists()
    assert (ROOT / "models" / "future_stockout_model").exists()

    assert len(demand) == 350_000
    assert len(stockout) == 350_000
    demand["origin_date"] = pd.to_datetime(demand["origin_date"])
    demand["future_end_date"] = pd.to_datetime(demand["future_end_date"])
    assert demand["origin_date"].min() == pd.Timestamp("2024-06-19")
    assert demand["origin_date"].max() == pd.Timestamp("2024-06-25")
    assert ((demand["future_end_date"] - demand["origin_date"]).dt.days == 7).all()
    assert np.isfinite(demand["prediction"]).all()
    assert np.isfinite(demand["future_demand_7d"]).all()
    assert (demand["future_demand_7d"] >= 0).all()

    raw_metrics = {
        "rmse": mean_squared_error(
            demand["future_demand_7d"], demand["prediction"]
        ) ** 0.5,
        "mae": mean_absolute_error(
            demand["future_demand_7d"], demand["prediction"]
        ),
        "r2": r2_score(demand["future_demand_7d"], demand["prediction"]),
    }
    for metric, value in raw_metrics.items():
        assert value == pytest.approx(metrics["demand"][metric], abs=1e-8)
    clipped = np.maximum(demand["prediction"].to_numpy(), 0)
    clipped_metrics = {
        "rmse": mean_squared_error(demand["future_demand_7d"], clipped) ** 0.5,
        "mae": mean_absolute_error(demand["future_demand_7d"], clipped),
        "r2": r2_score(demand["future_demand_7d"], clipped),
    }
    for metric, value in clipped_metrics.items():
        assert value == pytest.approx(
            metrics["demand"]["nonnegative_forecast_metrics"][metric], abs=1e-8
        )
    assert int((demand["prediction"] < 0).sum()) == metrics["demand"]["negative_raw_predictions"]
    assert (np.maximum(demand["prediction"].to_numpy(), 0) >= 0).all()

    assert stockout["probability_positive"].between(0, 1).all()
    assert set(stockout["label"].unique()) <= {0, 1}
    assert set(stockout["predicted_stockout"].unique()) <= {0, 1}
    assert stockout["label"].value_counts().to_dict() == {
        1: metrics["stockout"]["test_class_counts"]["1"],
        0: metrics["stockout"]["test_class_counts"]["0"],
    }

    confusion = metrics["stockout"]
    actual_tp = int(((stockout.label == 1) & (stockout.predicted_stockout == 1)).sum())
    actual_fp = int(((stockout.label == 0) & (stockout.predicted_stockout == 1)).sum())
    actual_tn = int(((stockout.label == 0) & (stockout.predicted_stockout == 0)).sum())
    actual_fn = int(((stockout.label == 1) & (stockout.predicted_stockout == 0)).sum())
    assert (actual_tp, actual_fp, actual_tn, actual_fn) == (
        confusion["true_positive"],
        confusion["false_positive"],
        confusion["true_negative"],
        confusion["false_negative"],
    )
    classification = classification_metrics(
        actual_tp, actual_fp, actual_tn, actual_fn
    )
    for metric in ("accuracy", "precision", "recall", "f1", "specificity"):
        assert classification[metric] == pytest.approx(confusion[metric], abs=1e-12)
    assert roc_auc_score(
        stockout["label"], stockout["probability_positive"]
    ) == pytest.approx(confusion["roc_auc"], abs=1e-4)
    assert classification["specificity"] == 0
    assert confusion["always_positive_baseline_accuracy"] == pytest.approx(
        confusion["accuracy"]
    )
