from pathlib import Path
import json
from pyspark.sql import functions as F
from src.spark_processor import get_spark

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def generate_recommendations(spark, lead_time_days=7, safety_factor=1.5) -> dict:
    agg = spark.read.parquet(str(PROJECT_ROOT / "data" / "aggregated"))
    recommendations = (
        agg.withColumn("stddev_safe", F.coalesce("demand_stddev", F.lit(0.0)))
        .withColumn(
            "recommended_reorder",
            F.greatest(
                F.lit(0.0),
                F.coalesce("avg_demand", F.lit(0.0)) * F.lit(lead_time_days)
                + F.col("stddev_safe") * F.lit(safety_factor)
                - F.coalesce("avg_stock_count", F.lit(0.0)),
            ).cast("double"),
        )
        .withColumn(
            "priority",
            F.when(F.col("stockout_rate") > 0.20, F.lit("High"))
            .when(F.col("stockout_rate") > 0.05, F.lit("Medium"))
            .otherwise(F.lit("Low")),
        )
        .select(
            "store_id", "product_id", "avg_demand", "demand_stddev",
            "avg_stock_count", "stockout_rate", "recommended_reorder", "priority",
        )
    )
    output = PROJECT_ROOT / "data" / "inventory_recommendations"
    recommendations.write.mode("overwrite").parquet(str(output))
    report = {
        "rows": recommendations.count(),
        "lead_time_days": lead_time_days,
        "safety_factor": safety_factor,
        "high_priority": recommendations.where(F.col("priority") == "High").count(),
        "medium_priority": recommendations.where(F.col("priority") == "Medium").count(),
        "low_priority": recommendations.where(F.col("priority") == "Low").count(),
    }
    with open(PROJECT_ROOT / "data" / "recommendation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    spark = get_spark("NeroRecommendations")
    try:
        print(json.dumps(generate_recommendations(spark), indent=2))
    finally:
        spark.stop()
