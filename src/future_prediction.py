from datetime import date
import json
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.window import Window

from src.spark_processor import get_spark

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = PROJECT_ROOT / "data" / "future_model_features"
DEMAND_PREDICTIONS_DIR = PROJECT_ROOT / "data" / "future_demand_predictions"
STOCKOUT_PREDICTIONS_DIR = PROJECT_ROOT / "data" / "future_stockout_predictions"
DEMAND_MODEL_DIR = PROJECT_ROOT / "models" / "future_demand_model"
STOCKOUT_MODEL_DIR = PROJECT_ROOT / "models" / "future_stockout_model"
METRICS_PATH = PROJECT_ROOT / "models" / "future_model_metrics.json"

HORIZON_DAYS = 7
INITIAL_TRAIN_END = date(2024, 5, 21)
VALIDATION_START = date(2024, 5, 29)
VALIDATION_END = date(2024, 6, 11)
FINAL_TRAIN_END = date(2024, 6, 11)
TEST_START = date(2024, 6, 19)
TEST_END = date(2024, 6, 25)

DEMAND_FEATURES = [
    "demand_at_origin",
    "demand_lag_1",
    "demand_lag_7",
    "demand_mean_previous_7",
    "stock_count_at_origin",
    "stockout_rate_previous_7",
    "day_of_week",
    "month",
]

STOCKOUT_FEATURES = [
    "demand_at_origin",
    "demand_lag_1",
    "demand_lag_7",
    "demand_mean_previous_7",
    "stock_count_at_origin",
    "stockout_rate_previous_7",
    "day_of_week",
    "month",
]

FORBIDDEN_FEATURES = {
    "sale_amount",
    "stockout",
    "future_demand_7d",
    "future_stockout_7d",
    "future_end_date",
}


def validate_feature_names(features: list[str]) -> None:
    leaked = sorted(set(features) & FORBIDDEN_FEATURES)
    if leaked:
        raise ValueError(f"Target or future columns cannot be model features: {leaked}")


def date_role(day: date) -> str:
    if day <= INITIAL_TRAIN_END:
        return "initial_train"
    if VALIDATION_START <= day <= VALIDATION_END:
        return "validation"
    if day <= FINAL_TRAIN_END:
        return "final_train"
    if TEST_START <= day <= TEST_END:
        return "test"
    return "excluded"


def classification_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": f1,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "rows": total,
    }


def f_beta(precision: float, recall: float, beta: float = 2.0) -> float:
    beta_squared = beta * beta
    denominator = beta_squared * precision + recall
    if denominator == 0:
        return 0.0
    return (1 + beta_squared) * precision * recall / denominator


def choose_recall_threshold(candidates: list[dict]) -> dict:
    if not candidates:
        raise ValueError("Threshold selection requires validation candidates")
    evaluated = []
    for candidate in candidates:
        metrics = classification_metrics(
            candidate["true_positive"],
            candidate["false_positive"],
            candidate["true_negative"],
            candidate["false_negative"],
        )
        evaluated.append({
            **candidate,
            **metrics,
            "f2": f_beta(metrics["precision"], metrics["recall"]),
        })
    return max(evaluated, key=lambda row: (row["f2"], row["recall"], row["threshold"]))


def build_future_features(df: DataFrame) -> DataFrame:
    validate_feature_names(DEMAND_FEATURES)
    validate_feature_names(STOCKOUT_FEATURES)
    if "stockout" not in df.columns:
        df = df.withColumn(
            "stockout", (F.col("stock_hour6_22_cnt") == 0).cast("int")
        )
    entity_window = Window.partitionBy("store_id", "product_id").orderBy("dt")
    future_window = entity_window.rowsBetween(1, HORIZON_DAYS)
    history_window = entity_window.rowsBetween(-6, 0)

    return (
        df.withColumn("origin_date", F.col("dt"))
        .withColumn("future_end_date", F.lead("dt", HORIZON_DAYS).over(entity_window))
        .withColumn("future_demand_7d", F.sum("sale_amount").over(future_window))
        .withColumn("future_stockout_7d", F.max("stockout").over(future_window).cast("int"))
        .withColumn("demand_at_origin", F.col("sale_amount"))
        .withColumn("demand_lag_1", F.lag("sale_amount", 1).over(entity_window))
        .withColumn("demand_lag_7", F.lag("sale_amount", HORIZON_DAYS).over(entity_window))
        .withColumn("demand_mean_previous_7", F.avg("sale_amount").over(history_window))
        .withColumn("stock_count_at_origin", F.col("stock_hour6_22_cnt"))
        .withColumn("stockout_rate_previous_7", F.avg("stockout").over(history_window))
        .withColumn("day_of_week", F.dayofweek("origin_date"))
        .withColumn("month", F.month("origin_date"))
        .where(
            F.datediff("future_end_date", "origin_date") == HORIZON_DAYS
        )
        .na.drop(subset=DEMAND_FEATURES + STOCKOUT_FEATURES + [
            "future_demand_7d", "future_stockout_7d",
        ])
    )


def _threshold_candidates(validation_predictions: DataFrame) -> list[dict]:
    scored = validation_predictions.withColumn(
        "probability_positive", vector_to_array("probability")[1]
    )
    thresholds = [round(value / 100, 2) for value in range(5, 100, 5)]
    expressions = []
    for threshold in thresholds:
        predicted_positive = F.col("probability_positive") >= F.lit(threshold)
        expressions.extend([
            F.sum(F.when((F.col("label") == 1) & predicted_positive, 1).otherwise(0))
            .alias(f"tp_{int(threshold * 100)}"),
            F.sum(F.when((F.col("label") == 0) & predicted_positive, 1).otherwise(0))
            .alias(f"fp_{int(threshold * 100)}"),
            F.sum(F.when((F.col("label") == 0) & (~predicted_positive), 1).otherwise(0))
            .alias(f"tn_{int(threshold * 100)}"),
            F.sum(F.when((F.col("label") == 1) & (~predicted_positive), 1).otherwise(0))
            .alias(f"fn_{int(threshold * 100)}"),
        ])
    counts = scored.agg(*expressions).first().asDict()
    return [
        {
            "threshold": threshold,
            "true_positive": int(counts[f"tp_{int(threshold * 100)}"] or 0),
            "false_positive": int(counts[f"fp_{int(threshold * 100)}"] or 0),
            "true_negative": int(counts[f"tn_{int(threshold * 100)}"] or 0),
            "false_negative": int(counts[f"fn_{int(threshold * 100)}"] or 0),
        }
        for threshold in thresholds
    ]


def _classification_counts(predictions: DataFrame) -> dict:
    counts = predictions.agg(
        F.sum(F.when((F.col("label") == 1) & (F.col("predicted_stockout") == 1), 1).otherwise(0)).alias("tp"),
        F.sum(F.when((F.col("label") == 0) & (F.col("predicted_stockout") == 1), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("label") == 0) & (F.col("predicted_stockout") == 0), 1).otherwise(0)).alias("tn"),
        F.sum(F.when((F.col("label") == 1) & (F.col("predicted_stockout") == 0), 1).otherwise(0)).alias("fn"),
    ).first()
    return classification_metrics(
        int(counts["tp"] or 0),
        int(counts["fp"] or 0),
        int(counts["tn"] or 0),
        int(counts["fn"] or 0),
    )


def train_future_models(spark: SparkSession) -> dict:
    for output in (
        STOCKOUT_PREDICTIONS_DIR, STOCKOUT_MODEL_DIR, METRICS_PATH,
    ):
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing future-model output: {output}"
            )

    base = spark.read.parquet(str(PROJECT_ROOT / "data" / "cleaned"))
    if FEATURES_DIR.exists():
        if not (DEMAND_PREDICTIONS_DIR.exists() and DEMAND_MODEL_DIR.exists()):
            raise FileExistsError(
                "Found partial future feature artifacts without both saved demand outputs; "
                "inspect them before continuing."
            )
        features = spark.read.parquet(str(FEATURES_DIR))
    else:
        if DEMAND_PREDICTIONS_DIR.exists() or DEMAND_MODEL_DIR.exists():
            raise FileExistsError(
                "Found demand artifacts without the matching future feature dataset."
            )
        features = build_future_features(base)

    completeness = (
        base.groupBy("store_id", "product_id")
        .agg(
            F.count("*").alias("row_count"),
            F.countDistinct("dt").alias("date_count"),
        )
        .agg(
            F.min("row_count").alias("min_rows_per_pair"),
            F.max("row_count").alias("max_rows_per_pair"),
            F.sum(
                F.when(
                    (F.col("row_count") != 97) | (F.col("date_count") != 97),
                    1,
                ).otherwise(0)
            ).alias("incomplete_pairs"),
        )
        .first()
        .asDict()
    )
    if completeness["incomplete_pairs"] != 0:
        raise ValueError(
            "Expected complete daily store/product histories (97 dates); "
            f"observed summary: {completeness}"
        )

    if not FEATURES_DIR.exists():
        features.write.mode("errorifexists").parquet(str(FEATURES_DIR))

    train_end = F.lit(FINAL_TRAIN_END.isoformat()).cast("date")
    test_start = F.lit(TEST_START.isoformat()).cast("date")
    test_end = F.lit(TEST_END.isoformat()).cast("date")
    training = features.where(F.col("origin_date") <= train_end)
    test = features.where(F.col("origin_date").between(test_start, test_end))
    initial_train = features.where(
        F.col("origin_date") <= F.lit(INITIAL_TRAIN_END.isoformat()).cast("date")
    )
    validation = features.where(
        F.col("origin_date").between(
            F.lit(VALIDATION_START.isoformat()).cast("date"),
            F.lit(VALIDATION_END.isoformat()).cast("date"),
        )
    )

    demand_assembler = VectorAssembler(
        inputCols=DEMAND_FEATURES, outputCol="features", handleInvalid="error"
    )
    demand_pipeline = Pipeline(stages=[
        demand_assembler,
        LinearRegression(
            featuresCol="features",
            labelCol="future_demand_7d",
            maxIter=30,
        ),
    ])
    if DEMAND_MODEL_DIR.exists() and DEMAND_PREDICTIONS_DIR.exists():
        demand_model = None
        demand_predictions = spark.read.parquet(str(DEMAND_PREDICTIONS_DIR))
    else:
        demand_model = demand_pipeline.fit(training)
        demand_predictions = demand_model.transform(test)
        raw_prediction_column = (
            "prediction_raw"
            if "prediction_raw" in demand_predictions.columns
            else "prediction"
        )
        raw_demand_metrics = {
        metric: RegressionEvaluator(
            labelCol="future_demand_7d",
                predictionCol=raw_prediction_column,
            metricName=metric,
        ).evaluate(demand_predictions)
        for metric in ("rmse", "mae", "r2")
    }
        if "prediction_raw" not in demand_predictions.columns:
            demand_predictions = demand_predictions.withColumnRenamed(
                "prediction", "prediction_raw"
            )
        demand_predictions = demand_predictions.withColumn(
            "prediction_nonnegative",
            F.greatest(F.lit(0.0), F.col("prediction_raw")),
        )
        nonnegative_demand_metrics = {
            metric: RegressionEvaluator(
                labelCol="future_demand_7d",
                predictionCol="prediction_nonnegative",
                metricName=metric,
            ).evaluate(demand_predictions)
            for metric in ("rmse", "mae", "r2")
        }
        negative_prediction_count = demand_predictions.where(
            F.col("prediction_raw") < 0
        ).count()
    if demand_model is not None:
        demand_model.write().save(str(DEMAND_MODEL_DIR))
        demand_predictions.select(
            "store_id", "product_id", "origin_date", "future_end_date",
                "future_demand_7d", "prediction_raw", "prediction_nonnegative",
        ).write.mode("errorifexists").parquet(str(DEMAND_PREDICTIONS_DIR))
        demand_metrics = {
            **raw_demand_metrics,
            "nonnegative_forecast_metrics": nonnegative_demand_metrics,
            "negative_raw_predictions": negative_prediction_count,
            "prediction_rows": demand_predictions.count(),
        }

    stockout_assembler = VectorAssembler(
        inputCols=STOCKOUT_FEATURES, outputCol="features", handleInvalid="error"
    )
    stockout_pipeline = Pipeline(stages=[
        stockout_assembler,
        LogisticRegression(
            featuresCol="features",
            labelCol="label",
            maxIter=30,
        ),
    ])
    validation_training = initial_train.withColumnRenamed(
        "future_stockout_7d", "label"
    )
    validation_set = validation.withColumnRenamed("future_stockout_7d", "label")
    validation_model = stockout_pipeline.fit(validation_training)
    validation_predictions = validation_model.transform(validation_set)
    chosen_threshold = choose_recall_threshold(
        _threshold_candidates(validation_predictions)
    )

    final_training = training.withColumnRenamed("future_stockout_7d", "label")
    test_set = test.withColumnRenamed("future_stockout_7d", "label")
    stockout_model = stockout_pipeline.fit(final_training)
    raw_stockout_predictions = stockout_model.transform(test_set).withColumn(
        "probability_positive", vector_to_array("probability")[1]
    )
    threshold = chosen_threshold["threshold"]
    stockout_predictions = raw_stockout_predictions.withColumn(
        "predicted_stockout",
        (F.col("probability_positive") >= F.lit(threshold)).cast("int"),
    )
    stockout_metrics = _classification_counts(stockout_predictions)
    stockout_metrics["roc_auc"] = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    ).evaluate(raw_stockout_predictions)
    stockout_metrics["predicted_positive_rows"] = stockout_predictions.where(
        F.col("predicted_stockout") == 1
    ).count()
    stockout_model.write().save(str(STOCKOUT_MODEL_DIR))
    stockout_predictions.select(
        "store_id", "product_id", "origin_date", "future_end_date",
        "label", "predicted_stockout", "probability_positive",
    ).write.mode("errorifexists").parquet(str(STOCKOUT_PREDICTIONS_DIR))

    demand_counts = {
        "training_rows": training.count(),
        "test_rows": test.count(),
    }
    validation_counts = {
        "training_rows": initial_train.count(),
        "validation_rows": validation.count(),
    }
    test_class_counts = {
        str(row["future_stockout_7d"]): row["count"]
        for row in test.groupBy("future_stockout_7d").count().collect()
    }
    validation_class_counts = {
        str(row["label"]): row["count"]
        for row in validation_set.groupBy("label").count().collect()
    }
    metrics = {
        "horizon_days": HORIZON_DAYS,
        "granularity": "daily",
        "target_definition": {
            "demand": "sum of sale_amount over origin_date + 1 through origin_date + 7",
            "stockout": "1 if any stockout occurs from origin_date + 1 through origin_date + 7",
        },
        "date_ranges": {
            "initial_stockout_training_origin_end": INITIAL_TRAIN_END.isoformat(),
            "validation_origin_start": VALIDATION_START.isoformat(),
            "validation_origin_end": VALIDATION_END.isoformat(),
            "final_training_origin_end": FINAL_TRAIN_END.isoformat(),
            "test_origin_start": TEST_START.isoformat(),
            "test_origin_end": TEST_END.isoformat(),
            "test_target_end": "2024-07-02",
        },
        "data_validation": {
            "expected_dates_per_store_product": 97,
            "min_dates_per_store_product": completeness["min_rows_per_pair"],
            "max_dates_per_store_product": completeness["max_rows_per_pair"],
            "incomplete_store_product_pairs": completeness["incomplete_pairs"],
        },
        "demand_features": DEMAND_FEATURES,
        "stockout_features": STOCKOUT_FEATURES,
        "feature_availability": (
            "All features are measured at or before origin_date. Future weather, "
            "future sales, and future stock labels are excluded."
        ),
        "demand": {
            **demand_metrics,
            **demand_counts,
            "target": "future_demand_7d",
            "features": DEMAND_FEATURES,
        },
        "stockout": {
            **stockout_metrics,
            "training_rows": training.count(),
            "test_rows": test.count(),
            "validation": chosen_threshold,
            "validation_class_counts": validation_class_counts,
            "test_class_counts": test_class_counts,
            "threshold_selection": "F2-maximizing threshold on the earlier chronological validation period",
            "threshold_candidates": [round(value / 100, 2) for value in range(5, 100, 5)],
            "positive_test_rate": test.agg(F.avg("future_stockout_7d")).first()[0],
            "always_positive_baseline_accuracy": test.agg(
                F.avg("future_stockout_7d")
            ).first()[0],
            "features": STOCKOUT_FEATURES,
        },
        "baseline_comparison": {
            "demand": json.loads((PROJECT_ROOT / "models" / "demand_metrics.json").read_text(encoding="utf-8")),
            "stockout": json.loads((PROJECT_ROOT / "models" / "stockout_metrics.json").read_text(encoding="utf-8")),
        },
        "methodology": {
            "split": "Chronological by origin date with non-overlapping label periods between train, validation, and test",
            "initial_train_end": INITIAL_TRAIN_END.isoformat(),
            "validation_start": VALIDATION_START.isoformat(),
            "validation_end": VALIDATION_END.isoformat(),
            "final_train_end": FINAL_TRAIN_END.isoformat(),
            "test_start": TEST_START.isoformat(),
            "test_end": TEST_END.isoformat(),
            "same_period_target_features": False,
            "future_target_features_in_model": False,
        },
    }
    with open(METRICS_PATH, "x", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    spark = get_spark("NeroFuturePrediction")
    try:
        print(json.dumps(train_future_models(spark), indent=2))
    finally:
        spark.stop()
