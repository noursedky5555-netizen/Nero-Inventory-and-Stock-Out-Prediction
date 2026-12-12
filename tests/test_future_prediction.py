from datetime import date, timedelta

import pytest

from src.future_prediction import (
    DEMAND_FEATURES,
    FORBIDDEN_FEATURES,
    HORIZON_DAYS,
    INITIAL_TRAIN_END,
    STOCKOUT_FEATURES,
    TEST_START,
    VALIDATION_START,
    build_future_features,
    choose_recall_threshold,
    classification_metrics,
    date_role,
    validate_feature_names,
)


def test_chronological_date_roles_have_non_overlapping_gaps():
    assert date_role(date(2024, 5, 21)) == "initial_train"
    assert date_role(date(2024, 5, 22)) == "final_train"
    assert date_role(date(2024, 5, 29)) == "validation"
    assert date_role(date(2024, 6, 12)) == "excluded"
    assert date_role(date(2024, 6, 19)) == "test"
    assert date_role(date(2024, 6, 26)) == "excluded"
    assert INITIAL_TRAIN_END + timedelta(days=HORIZON_DAYS) < VALIDATION_START
    assert date(2024, 6, 11) + timedelta(days=HORIZON_DAYS) < TEST_START


def test_model_features_exclude_same_period_targets_and_future_labels():
    validate_feature_names(DEMAND_FEATURES)
    validate_feature_names(STOCKOUT_FEATURES)
    assert not set(DEMAND_FEATURES) & FORBIDDEN_FEATURES
    assert not set(STOCKOUT_FEATURES) & FORBIDDEN_FEATURES
    with pytest.raises(ValueError):
        validate_feature_names(["demand_at_origin", "future_stockout_7d"])


def test_classification_metrics_and_f2_threshold_selection():
    metrics = classification_metrics(tp=80, fp=20, tn=70, fn=30)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(0.8)
    assert metrics["recall"] == pytest.approx(80 / 110)
    assert metrics["specificity"] == pytest.approx(70 / 90)
    assert metrics["balanced_accuracy"] == pytest.approx((80 / 110 + 70 / 90) / 2)
    candidates = [
        {
            "threshold": 0.5,
            "true_positive": 80,
            "false_positive": 20,
            "true_negative": 70,
            "false_negative": 30,
        },
        {
            "threshold": 0.3,
            "true_positive": 95,
            "false_positive": 45,
            "true_negative": 45,
            "false_negative": 15,
        },
    ]
    assert choose_recall_threshold(candidates)["threshold"] == 0.3


def test_future_target_uses_following_seven_dates_only():
    from src.spark_processor import get_spark

    spark = get_spark("NeroFutureFeatureTest")
    try:
        start = date(2024, 1, 1)
        rows = [
            (1, 10, start + timedelta(days=index), float(index), int(index == 9), 5)
            for index in range(15)
        ]
        frame = spark.createDataFrame(
            rows,
            [
                "store_id", "product_id", "dt", "sale_amount",
                "stockout", "stock_hour6_22_cnt",
            ],
        )
        result = build_future_features(frame).collect()
        assert len(result) == 1
        row = result[0]
        assert row["origin_date"] == start + timedelta(days=7)
        assert row["future_end_date"] == start + timedelta(days=14)
        assert row["future_demand_7d"] == pytest.approx(sum(range(8, 15)))
        assert row["future_stockout_7d"] == 1
        assert row["demand_at_origin"] == 7.0
        assert row["demand_lag_1"] == 6.0
        assert row["demand_lag_7"] == 0.0
        assert "future_stockout_7d" not in DEMAND_FEATURES
        assert "sale_amount" not in STOCKOUT_FEATURES
    finally:
        spark.stop()
