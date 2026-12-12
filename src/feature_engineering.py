from pathlib import Path
import json
from src.spark_processor import get_spark

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def verify_features(spark) -> dict:
    path = PROJECT_ROOT / "data" / "final"
    df = spark.read.parquet(str(path))
    report = {
        "rows": df.count(),
        "columns": df.columns,
        "schema": [(field.name, str(field.dataType)) for field in df.schema.fields],
    }
    with open(PROJECT_ROOT / "data" / "feature_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    spark = get_spark("NeroFeatures")
    try:
        print(json.dumps(verify_features(spark), indent=2))
    finally:
        spark.stop()
