import json
from src.data_loader import download_dataset
from src.spark_processor import get_spark, process_data
from src.feature_engineering import verify_features
from src.demand_prediction import train as train_demand
from src.stockout_prediction import train as train_stockout
from src.eda import run_eda
from src.inventory_recommendations import generate_recommendations


def main():
    dataset_report = download_dataset()
    spark = get_spark("NeroPipeline")
    try:
        processing = process_data(spark)
        features = verify_features(spark)
        eda = run_eda(spark)
        recommendations = generate_recommendations(spark)
        demand = train_demand(spark)
        stockout = train_stockout(spark)
    finally:
        spark.stop()
    print(json.dumps({
        "dataset": dataset_report,
        "processing": processing,
        "features": {"rows": features["rows"], "count": len(features["columns"])},
        "eda": {"rows_analyzed": eda["rows_analyzed"]},
        "recommendations": recommendations,
        "demand": demand,
        "stockout": stockout,
    }, indent=2))


if __name__ == "__main__":
    main()
