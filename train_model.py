from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from afternoon_sales_features import (
    BASE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    HOURLY_FEATURES,
    TARGET_COLUMN,
    aggregate_daily_data,
    category_feature_columns,
    create_features,
    read_transactions,
    training_category_names,
)


MODEL_FILENAME = "afternoon_sales_model.joblib"
TARGET_MODE = "remaining_sales"
MODEL_NAME = "Gradient Boosting"
MODEL_PARAMETERS = {
    "n_estimators": 200,
    "learning_rate": 0.1,
    "max_depth": 2,
    "min_samples_leaf": 5,
    "random_state": 42,
}


def create_model(category_names: list[str]) -> Pipeline:
    """14시 이전 특성을 전처리하고 잔여 매출을 학습하는 파이프라인을 만듭니다."""
    category_features = category_feature_columns(category_names)
    numeric_features = [
        *BASE_NUMERIC_FEATURES,
        *HOURLY_FEATURES,
        *category_features,
    ]
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", StandardScaler(), numeric_features),
        ]
    )
    regressor = GradientBoostingRegressor(**MODEL_PARAMETERS)
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regressor", regressor),
        ]
    )


def predict_daily_total(
    model: Pipeline,
    features: pd.DataFrame,
    observed_pre14_sales: pd.Series,
) -> np.ndarray:
    """예측한 잔여 매출에 실제 14시 이전 누적 매출을 더합니다."""
    remaining_sales = model.predict(features)
    return observed_pre14_sales.to_numpy() + np.maximum(remaining_sales, 0)


def calculate_metrics(
    actual: pd.Series,
    predicted: np.ndarray,
) -> dict[str, float]:
    """전체 일일 매출 예측의 평가 지표를 계산합니다."""
    return {
        "R²": float(r2_score(actual, predicted)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": float(mean_absolute_percentage_error(actual, predicted) * 100),
    }


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    workbook_path = project_dir / "data" / "Coffee Shop Sales.xlsx"
    model_path = project_dir / "models" / MODEL_FILENAME
    transactions = read_transactions(workbook_path)
    unique_dates = pd.Index(
        transactions["transaction_date"].drop_duplicates().sort_values()
    )

    # 같은 날짜의 모든 매장을 하나의 시간 구간에 두고 70/15/15로 나눕니다.
    test_date_count = int(np.ceil(len(unique_dates) * 0.15))
    validation_date_count = int(np.ceil(len(unique_dates) * 0.15))
    train_date_count = len(unique_dates) - test_date_count - validation_date_count
    if train_date_count < 1:
        raise ValueError("시간순 학습·검증·테스트 분할에 필요한 날짜가 부족합니다.")
    train_dates = unique_dates[:train_date_count]
    validation_dates = unique_dates[
        train_date_count : train_date_count + validation_date_count
    ]
    test_dates = unique_dates[train_date_count + validation_date_count :]

    category_names = training_category_names(transactions, train_dates)
    daily_data = aggregate_daily_data(transactions, category_names)
    start_date = pd.Timestamp(unique_dates.min())
    all_features = create_features(daily_data, start_date, category_names)
    valid_feature_rows = all_features.notna().all(axis=1)
    train_mask = daily_data["date"].isin(train_dates) & valid_feature_rows
    validation_mask = daily_data["date"].isin(validation_dates) & valid_feature_rows
    test_mask = daily_data["date"].isin(test_dates) & valid_feature_rows
    train_validation_mask = (
        daily_data["date"].isin(train_dates.union(validation_dates))
        & valid_feature_rows
    )

    X_train = all_features.loc[train_mask].reset_index(drop=True)
    X_validation = all_features.loc[validation_mask].reset_index(drop=True)
    X_train_validation = all_features.loc[train_validation_mask].reset_index(drop=True)
    X_test = all_features.loc[test_mask].reset_index(drop=True)
    y_daily = daily_data[TARGET_COLUMN]
    pre14_sales = daily_data["pre14_sales"]
    y_train_remaining = (
        y_daily.loc[train_mask].reset_index(drop=True)
        - pre14_sales.loc[train_mask].reset_index(drop=True)
    )
    y_validation_daily = y_daily.loc[validation_mask].reset_index(drop=True)
    y_validation_remaining = (
        y_validation_daily
        - pre14_sales.loc[validation_mask].reset_index(drop=True)
    )
    y_train_validation_remaining = (
        y_daily.loc[train_validation_mask].reset_index(drop=True)
        - pre14_sales.loc[train_validation_mask].reset_index(drop=True)
    )
    y_test_daily = y_daily.loc[test_mask].reset_index(drop=True)
    pre14_validation = pre14_sales.loc[validation_mask].reset_index(drop=True)
    pre14_test = pre14_sales.loc[test_mask].reset_index(drop=True)

    if X_train.empty or X_validation.empty or X_test.empty:
        raise ValueError("특성 생성 후 학습·검증·테스트 데이터가 부족합니다.")
    if (y_train_remaining < 0).any() or (y_validation_remaining < 0).any():
        raise ValueError("14시 이전 매출이 일일 전체 매출보다 큰 행이 있습니다.")

    model = create_model(category_names)
    model.fit(X_train, y_train_remaining)
    validation_predictions = predict_daily_total(
        model,
        X_validation,
        pre14_validation,
    )
    validation_metrics = calculate_metrics(
        y_validation_daily,
        validation_predictions,
    )

    # 검증으로 선택한 모델을 학습+검증 데이터로 다시 학습하고 테스트는 마지막에 평가합니다.
    final_model = create_model(category_names)
    final_model.fit(X_train_validation, y_train_validation_remaining)
    test_predictions = predict_daily_total(
        final_model,
        X_test,
        pre14_test,
    )
    test_metrics = calculate_metrics(y_test_daily, test_predictions)

    feature_columns = list(all_features.columns)
    artifact = {
        "artifact_version": 1,
        "model": final_model,
        "model_name": MODEL_NAME,
        "model_parameters": MODEL_PARAMETERS,
        "target_mode": TARGET_MODE,
        "feature_columns": feature_columns,
        "category_names": category_names,
        "cutoff_hour": 14,
        "start_date": start_date,
        "history_end_date": pd.Timestamp(daily_data["date"].max()),
        "training_date_range": (
            pd.Timestamp(train_dates.min()),
            pd.Timestamp(train_dates.max()),
        ),
        "validation_date_range": (
            pd.Timestamp(validation_dates.min()),
            pd.Timestamp(validation_dates.max()),
        ),
        "test_date_range": (
            pd.Timestamp(test_dates.min()),
            pd.Timestamp(test_dates.max()),
        ),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    print(f"원본 거래: {len(transactions)}행, 매장: {daily_data['store_id'].nunique()}개")
    print(
        f"학습 날짜: {train_dates.min().date()} ~ {train_dates.max().date()} "
        f"({len(train_dates)}일)"
    )
    print(
        f"검증 날짜: {validation_dates.min().date()} ~ "
        f"{validation_dates.max().date()} ({len(validation_dates)}일)"
    )
    print(
        f"테스트 날짜: {test_dates.min().date()} ~ {test_dates.max().date()} "
        f"({len(test_dates)}일)"
    )
    print(f"모델: {MODEL_NAME}, 하이퍼파라미터: {MODEL_PARAMETERS}")
    print(f"검증 전체 매출 지표: {validation_metrics}")
    print(f"테스트 전체 매출 지표: {test_metrics}")
    print(f"최종 모델은 테스트 데이터를 학습에 사용하지 않았습니다: {model_path}")


if __name__ == "__main__":
    main()
