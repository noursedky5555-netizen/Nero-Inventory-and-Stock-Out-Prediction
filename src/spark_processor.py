from pathlib import Path
import json
import os
from pyspark.sql import SparkSession, DataFrame, functions as F
from pyspark.sql.window import Window

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_spark(app_name="NeroInventory") -> SparkSession:
    hadoop_home = PROJECT_ROOT / "hadoop"
    os.environ["HADOOP_HOME"] = str(hadoop_home)
    os.environ["hadoop.home.dir"] = str(hadoop_home)
    os.environ["PATH"] = str(hadoop_home / "bin") + os.pathsep + os.environ.get("PATH", "")
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .getOrCreate()
    )


def process_data(spark: SparkSession) -> dict:
    raw_dir = PROJECT_ROOT / "data" / "raw" / "data"
    cleaned_dir = PROJECT_ROOT / "data" / "cleaned"
    transformed_dir = PROJECT_ROOT / "data" / "transformed"
    aggregate_dir = PROJECT_ROOT / "data" / "aggregated"
    final_dir = PROJECT_ROOT / "data" / "final"

    train = spark.read.parquet(str(raw_dir / "train.parquet"))
    eval_df = spark.read.parquet(str(raw_dir / "eval.parquet"))
    train_count = train.count()
    eval_count = eval_df.count()
    full = train.unionByName(eval_df)
    full = full.withColumn("dt", F.to_date("dt"))

    required = [
        "city_id", "store_id", "management_group_id", "first_category_id",
        "second_category_id", "third_category_id", "product_id", "dt",
        "sale_amount", "hours_sale", "stock_hour6_22_cnt",
        "hours_stock_status", "discount", "holiday_flag", "activity_flag",
        "precpt", "avg_temperature", "avg_humidity", "avg_wind_level",
    ]
    missing_columns = [c for c in required if c not in full.columns]
    if missing_columns:
        raise ValueError(f"Unexpected dataset schema; missing columns: {missing_columns}")

    raw_count = full.count()
    clean = (
        full.dropDuplicates(["store_id", "product_id", "dt"])
        .where(F.col("sale_amount").isNotNull() & (F.col("sale_amount") >= 0))
        .fillna({"discount": 1.0, "holiday_flag": 0, "activity_flag": 0})
    )
    clean_count = clean.count()
    missing_counts = {
        column: full.where(F.col(column).isNull()).count()
        for column in required
        if column not in ("hours_sale", "hours_stock_status")
    }

    clean.write.mode("overwrite").parquet(str(cleaned_dir))
    transformed = (
        clean
        .withColumn("year", F.year("dt"))
        .withColumn("month", F.month("dt"))
        .withColumn("day", F.dayofmonth("dt"))
        .withColumn("day_of_week", F.dayofweek("dt"))
        .withColumn("stockout", (F.col("stock_hour6_22_cnt") == 0).cast("int"))
        .withColumn("low_stock", (F.col("stock_hour6_22_cnt") <= 3).cast("int"))
        .withColumn("zero_sales", (F.col("sale_amount") == 0).cast("int"))
        .withColumn("hourly_sales_sum", F.aggregate("hours_sale", F.lit(0.0), lambda acc, x: acc + x))
        .withColumn("stock_status_sum", F.aggregate("hours_stock_status", F.lit(0).cast("bigint"), lambda acc, x: acc + x))
    )
    product_store = (
        transformed.groupBy("store_id", "product_id")
        .agg(
            F.avg("sale_amount").alias("avg_demand"),
            F.stddev_samp("sale_amount").alias("demand_stddev"),
            F.sum("sale_amount").alias("total_sales"),
            F.avg("stock_hour6_22_cnt").alias("avg_stock_count"),
            F.avg("stockout").alias("stockout_rate"),
            F.count("*").alias("observations"),
        )
    )
    transformed.write.mode("overwrite").parquet(str(transformed_dir))
    product_store.write.mode("overwrite").parquet(str(aggregate_dir))

    window = Window.partitionBy("store_id", "product_id").orderBy("dt")
    final = (
        transformed
        .withColumn("lag_1_demand", F.lag("sale_amount", 1).over(window))
        .withColumn("lag_7_demand", F.lag("sale_amount", 7).over(window))
        .withColumn("rolling_7_demand", F.avg("sale_amount").over(window.rowsBetween(-6, -1)))
        .na.fill({"lag_1_demand": 0.0, "lag_7_demand": 0.0, "rolling_7_demand": 0.0})
    )
    final.write.mode("overwrite").parquet(str(final_dir))

    cleaned_verification_count = spark.read.parquet(str(cleaned_dir)).count()
    transformed_verification_count = spark.read.parquet(str(transformed_dir)).count()
    final_verification_count = spark.read.parquet(str(final_dir)).count()
    aggregate_verification_count = spark.read.parquet(str(aggregate_dir)).count()

    stats = {
        "train_rows": train_count,
        "eval_rows": eval_count,
        "raw_rows": raw_count,
        "clean_rows": clean_count,
        "dropped_rows": raw_count - clean_count,
        "missing_counts": missing_counts,
        "parquet_verification": {
            "cleaned": cleaned_verification_count,
            "transformed": transformed_verification_count,
            "aggregated": aggregate_verification_count,
            "final": final_verification_count,
        },
        "date_min": str(full.agg(F.min("dt")).first()[0]),
        "date_max": str(full.agg(F.max("dt")).first()[0]),
        "cities": full.select("city_id").distinct().count(),
        "stores": full.select("store_id").distinct().count(),
        "products": full.select("product_id").distinct().count(),
        "stockout_rows": transformed.agg(F.sum("stockout")).first()[0],
        "stockout_rate": transformed.agg(F.avg("stockout")).first()[0],
    }
    with open(PROJECT_ROOT / "data" / "processing_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


if __name__ == "__main__":
    spark = get_spark()
    try:
        print(json.dumps(process_data(spark), indent=2))
    finally:
        spark.stop()
