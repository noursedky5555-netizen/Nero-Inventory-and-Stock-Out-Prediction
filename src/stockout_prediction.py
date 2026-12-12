from pathlib import Path
import json
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from src.spark_processor import get_spark

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "stockout_model"

FEATURES = [
    "lag_1_demand", "lag_7_demand", "rolling_7_demand",
    "sale_amount", "discount", "holiday_flag", "activity_flag",
    "precpt", "avg_temperature", "avg_humidity", "avg_wind_level",
    "day_of_week", "month",
]


def train(spark) -> dict:
    df = spark.read.parquet(str(PROJECT_ROOT / "data" / "final")).withColumnRenamed("stockout", "label")
    df = df.na.drop(subset=FEATURES + ["label"])
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
    classifier = LogisticRegression(featuresCol="features", labelCol="label", maxIter=30)
    pipeline = Pipeline(stages=[assembler, classifier])
    model = pipeline.fit(train_df)
    predictions = model.transform(test_df)

    auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC").evaluate(predictions)
    acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy").evaluate(predictions)
    f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1").evaluate(predictions)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.write().overwrite().save(str(MODEL_DIR))
    report = {"area_under_roc": auc, "accuracy": acc, "f1": f1, "features": FEATURES, "train_rows": train_df.count(), "test_rows": test_df.count()}
    with open(PROJECT_ROOT / "models" / "stockout_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    predictions.select("store_id", "product_id", "dt", "label", "prediction", "probability").write.mode("overwrite").parquet(str(PROJECT_ROOT / "data" / "stockout_predictions"))
    return report


if __name__ == "__main__":
    spark = get_spark("NeroStockout")
    try:
        print(json.dumps(train(spark), indent=2))
    finally:
        spark.stop()
