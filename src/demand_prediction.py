from pathlib import Path
import json
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from src.spark_processor import get_spark

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "demand_model"

FEATURES = [
    "lag_1_demand", "lag_7_demand", "rolling_7_demand",
    "stock_hour6_22_cnt", "discount", "holiday_flag", "activity_flag",
    "precpt", "avg_temperature", "avg_humidity", "avg_wind_level",
    "day_of_week", "month",
]


def train(spark) -> dict:
    df = spark.read.parquet(str(PROJECT_ROOT / "data" / "final"))
    df = df.where(df.sale_amount.isNotNull()).na.drop(subset=FEATURES + ["sale_amount"])
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
    regressor = LinearRegression(featuresCol="features", labelCol="sale_amount", maxIter=30)
    pipeline = Pipeline(stages=[assembler, regressor])
    model = pipeline.fit(train_df)
    predictions = model.transform(test_df)

    rmse = RegressionEvaluator(labelCol="sale_amount", predictionCol="prediction", metricName="rmse").evaluate(predictions)
    mae = RegressionEvaluator(labelCol="sale_amount", predictionCol="prediction", metricName="mae").evaluate(predictions)
    r2 = RegressionEvaluator(labelCol="sale_amount", predictionCol="prediction", metricName="r2").evaluate(predictions)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.write().overwrite().save(str(MODEL_DIR))
    report = {"rmse": rmse, "mae": mae, "r2": r2, "features": FEATURES, "train_rows": train_df.count(), "test_rows": test_df.count()}
    with open(PROJECT_ROOT / "models" / "demand_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    predictions.select("store_id", "product_id", "dt", "sale_amount", "prediction").write.mode("overwrite").parquet(str(PROJECT_ROOT / "data" / "demand_predictions"))
    return report


if __name__ == "__main__":
    spark = get_spark("NeroDemand")
    try:
        print(json.dumps(train(spark), indent=2))
    finally:
        spark.stop()
