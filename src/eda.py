from pathlib import Path
import json
from pyspark.sql import functions as F
from src.spark_processor import get_spark

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_eda(spark) -> dict:
    df = spark.read.parquet(str(PROJECT_ROOT / "data" / "transformed"))
    df.createOrReplaceTempView("nero_inventory")

    demand_by_month = spark.sql("""
        SELECT year, month, ROUND(SUM(sale_amount), 2) AS total_demand,
               ROUND(AVG(sale_amount), 4) AS avg_demand,
               COUNT(*) AS observations
        FROM nero_inventory GROUP BY year, month ORDER BY year, month
    """)
    demand_by_category = spark.sql("""
        SELECT first_category_id, ROUND(SUM(sale_amount), 2) AS total_demand,
               ROUND(AVG(sale_amount), 4) AS avg_demand,
               ROUND(AVG(stockout), 4) AS stockout_rate
        FROM nero_inventory GROUP BY first_category_id ORDER BY total_demand DESC
    """)
    store_performance = spark.sql("""
        SELECT store_id, ROUND(SUM(sale_amount), 2) AS total_demand,
               ROUND(AVG(sale_amount), 4) AS avg_demand,
               ROUND(AVG(stockout), 4) AS stockout_rate,
               COUNT(DISTINCT product_id) AS product_count
        FROM nero_inventory GROUP BY store_id ORDER BY total_demand DESC
    """)
    stockout_summary = spark.sql("""
        SELECT stockout, COUNT(*) AS rows,
               ROUND(AVG(sale_amount), 4) AS avg_demand,
               ROUND(AVG(stock_hour6_22_cnt), 4) AS avg_stock_count
        FROM nero_inventory GROUP BY stockout ORDER BY stockout
    """)
    missing_counts = {
        field.name: df.where(F.col(field.name).isNull()).count()
        for field in df.schema.fields
        if field.name not in ("hours_sale", "hours_stock_status")
    }

    output = PROJECT_ROOT / "data" / "eda"
    demand_by_month.write.mode("overwrite").parquet(str(output / "demand_by_month"))
    demand_by_category.write.mode("overwrite").parquet(str(output / "demand_by_category"))
    store_performance.write.mode("overwrite").parquet(str(output / "store_performance"))
    stockout_summary.write.mode("overwrite").parquet(str(output / "stockout_summary"))

    report = {
        "rows_analyzed": df.count(),
        "missing_counts": missing_counts,
        "demand_by_month_rows": demand_by_month.count(),
        "demand_by_category_rows": demand_by_category.count(),
        "store_performance_rows": store_performance.count(),
        "stockout_summary": stockout_summary.collect(),
    }
    report["stockout_summary"] = [row.asDict() for row in report["stockout_summary"]]
    with open(PROJECT_ROOT / "data" / "eda_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    spark = get_spark("NeroEDA")
    try:
        print(json.dumps(run_eda(spark), indent=2))
    finally:
        spark.stop()
