from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "daily_sales"
CATEGORICAL_FEATURES = ["day_of_week", "store_id", "store_weekday"]
NUMERIC_FEATURES = [
    "day_index",
    "day_index_squared",
    "month",
    "month_sin",
    "month_cos",
    "is_weekend",
    "pre_noon_sales",
    "pre_noon_transaction_count",
    "pre_noon_quantity",
    "pre_noon_average_ticket",
    "pre_noon_average_quantity",
    "prior_daily_sales_1",
    "prior_daily_sales_7",
    "prior_daily_sales_14",
    "prior_daily_mean_7",
    "prior_daily_mean_14",
    "prior_pre_noon_share_7",
    "prior_pre_noon_share_14",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_midday_data(workbook_path: Path) -> pd.DataFrame:
    """원본 거래를 읽어 정오 이전 입력 특성과 당일 전체 매출을 만듭니다."""
    transactions = pd.read_excel(workbook_path)
    required_columns = {
        "transaction_date",
        "transaction_time",
        "transaction_qty",
        "store_id",
        "unit_price",
    }
    missing_columns = required_columns - set(transactions.columns)
    if missing_columns:
        raise ValueError(
            f"엑셀에 필요한 열이 없습니다: {', '.join(sorted(missing_columns))}"
        )

    transactions["transaction_date"] = pd.to_datetime(
        transactions["transaction_date"], errors="coerce"
    ).dt.normalize()
    parsed_times = pd.to_datetime(
        transactions["transaction_time"].astype(str),
        format="%H:%M:%S",
        errors="coerce",
    )
    transactions["transaction_qty"] = pd.to_numeric(
        transactions["transaction_qty"], errors="coerce"
    )
    transactions["unit_price"] = pd.to_numeric(
        transactions["unit_price"], errors="coerce"
    )
    if (
        transactions["transaction_date"].isna().any()
        or parsed_times.isna().any()
        or transactions[["transaction_qty", "store_id", "unit_price"]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("날짜, 시간, 매장, 판매 수량 또는 단가에 잘못된 값이 있습니다.")

    transactions["_transaction_amount"] = (
        transactions["transaction_qty"] * transactions["unit_price"]
    )
    # 정오(12:00)는 포함하지 않고, 그보다 이른 거래만 입력 특성에 사용합니다.
    before_noon = parsed_times.dt.hour < 12
    morning_transactions = transactions.loc[before_noon].copy()

    # 목표값은 하루 전체 거래로 계산하지만 이 집계값은 입력 특성에 넣지 않습니다.
    daily_target = (
        transactions.groupby(["transaction_date", "store_id"], as_index=False)
        .agg(daily_sales=("_transaction_amount", "sum"))
        .rename(columns={"transaction_date": "date"})
    )
    morning_features = (
        morning_transactions.groupby(
            ["transaction_date", "store_id"], as_index=False
        )
        .agg(
            pre_noon_sales=("_transaction_amount", "sum"),
            pre_noon_transaction_count=("_transaction_amount", "size"),
            pre_noon_quantity=("transaction_qty", "sum"),
        )
        .rename(columns={"transaction_date": "date"})
    )
    daily_data = daily_target.merge(
        morning_features,
        on=["date", "store_id"],
        how="left",
        validate="one_to_one",
    )

    # 해당 매장의 정오 이전 거래가 없으면 그 시점까지의 합계는 0입니다.
    morning_columns = [
        "pre_noon_sales",
        "pre_noon_transaction_count",
        "pre_noon_quantity",
    ]
    daily_data[morning_columns] = daily_data[morning_columns].fillna(0)
    if daily_data[TARGET_COLUMN].le(0).any():
        raise ValueError("일일 매출액이 0 이하인 날짜가 있어 MAPE를 계산할 수 없습니다.")
    daily_data["pre_noon_average_ticket"] = np.divide(
        daily_data["pre_noon_sales"],
        daily_data["pre_noon_transaction_count"],
        out=np.zeros(len(daily_data), dtype=float),
        where=daily_data["pre_noon_transaction_count"].to_numpy() > 0,
    )
    daily_data["pre_noon_average_quantity"] = np.divide(
        daily_data["pre_noon_quantity"],
        daily_data["pre_noon_transaction_count"],
        out=np.zeros(len(daily_data), dtype=float),
        where=daily_data["pre_noon_transaction_count"].to_numpy() > 0,
    )
    return daily_data.sort_values(["date", "store_id"]).reset_index(drop=True)


def create_features(data: pd.DataFrame, start_date: pd.Timestamp) -> pd.DataFrame:
    """달력·매장·정오 이전 거래 정보만을 모델 입력으로 구성합니다."""
    dates = data["date"]
    store_sales = data.groupby("store_id", sort=False)[TARGET_COLUMN]
    historical_noon_share = data["pre_noon_sales"] / data[TARGET_COLUMN]
    store_noon_share = historical_noon_share.groupby(data["store_id"], sort=False)
    features = pd.DataFrame(
        {
            "day_of_week": dates.dt.day_of_week.astype(str),
            "store_id": data["store_id"].astype(str),
            "day_index": (dates - start_date).dt.days,
            "day_index_squared": np.square((dates - start_date).dt.days),
            "month": dates.dt.month,
            "month_sin": np.sin(2 * np.pi * dates.dt.month / 12),
            "month_cos": np.cos(2 * np.pi * dates.dt.month / 12),
            "is_weekend": dates.dt.day_of_week.isin([5, 6]).astype(int),
            "pre_noon_sales": data["pre_noon_sales"],
            "pre_noon_transaction_count": data["pre_noon_transaction_count"],
            "pre_noon_quantity": data["pre_noon_quantity"],
            "pre_noon_average_ticket": data["pre_noon_average_ticket"],
            "pre_noon_average_quantity": data["pre_noon_average_quantity"],
            "prior_daily_sales_1": store_sales.shift(1),
            "prior_daily_sales_7": store_sales.shift(7),
            "prior_daily_sales_14": store_sales.shift(14),
            "prior_daily_mean_7": store_sales.transform(
                lambda sales: sales.shift(1).rolling(window=7, min_periods=7).mean()
            ),
            "prior_daily_mean_14": store_sales.transform(
                lambda sales: sales.shift(1).rolling(window=14, min_periods=14).mean()
            ),
            "prior_pre_noon_share_7": store_noon_share.transform(
                lambda shares: shares.shift(1).rolling(window=7, min_periods=7).mean()
            ),
            "prior_pre_noon_share_14": store_noon_share.transform(
                lambda shares: shares.shift(1).rolling(window=14, min_periods=14).mean()
            ),
        },
        index=data.index,
    )
    features["store_weekday"] = (
        features["store_id"] + "_" + features["day_of_week"]
    )
    return features[FEATURE_COLUMNS]


def create_pipeline(regressor: Any) -> Pipeline:
    """요일·매장 범주를 인코딩하고 숫자 특성을 표준화합니다."""
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regressor", regressor),
        ]
    )


def calculate_metrics(
    actual: pd.Series, predicted: np.ndarray
) -> dict[str, float]:
    """실제 매출과 예측 매출로 평가 지표를 계산합니다."""
    return {
        "R²": float(r2_score(actual, predicted)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": float(mean_absolute_percentage_error(actual, predicted) * 100),
    }


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    workbook_path = project_dir / "data" / "Coffee Shop Sales.xlsx"
    daily_data = load_midday_data(workbook_path)

    # 날짜 단위로 70% 학습, 15% 검증, 15% 테스트 구간을 순서대로 나눕니다.
    unique_dates = pd.Index(daily_data["date"].drop_duplicates().sort_values())
    test_date_count = int(np.ceil(len(unique_dates) * 0.15))
    validation_date_count = int(np.ceil(len(unique_dates) * 0.15))
    train_date_count = len(unique_dates) - test_date_count - validation_date_count
    if train_date_count < 1:
        raise ValueError("시간 순서 학습·검증·테스트 분할에 필요한 날짜가 부족합니다.")

    train_dates = unique_dates[:train_date_count]
    validation_dates = unique_dates[
        train_date_count : train_date_count + validation_date_count
    ]
    test_dates = unique_dates[train_date_count + validation_date_count :]
    train_mask = daily_data["date"].isin(train_dates)
    validation_mask = daily_data["date"].isin(validation_dates)
    test_mask = daily_data["date"].isin(test_dates)
    all_features = create_features(daily_data, unique_dates.min())
    valid_feature_rows = all_features.notna().all(axis=1)
    train_model_mask = train_mask & valid_feature_rows
    validation_model_mask = validation_mask & valid_feature_rows
    test_model_mask = test_mask & valid_feature_rows

    X_train = all_features.loc[train_model_mask].reset_index(drop=True)
    y_train = daily_data.loc[train_model_mask, TARGET_COLUMN].reset_index(drop=True)
    X_validation = all_features.loc[validation_model_mask].reset_index(drop=True)
    y_validation = daily_data.loc[
        validation_model_mask, TARGET_COLUMN
    ].reset_index(drop=True)

    model_options = {
        "Linear Regression": (
            LinearRegression(),
            {"regressor__fit_intercept": [True, False]},
        ),
        "Ridge": (
            Ridge(),
            {"regressor__alpha": [0.1, 1.0, 10.0, 100.0]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=42),
            {
                "regressor__n_estimators": [100, 300],
                "regressor__max_depth": [None, 5, 10],
                "regressor__min_samples_leaf": [2, 5, 10],
                "regressor__max_features": [0.7, 1.0],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=42),
            {
                "regressor__n_estimators": [100, 200],
                "regressor__learning_rate": [0.03, 0.1],
                "regressor__max_depth": [1, 2],
                "regressor__min_samples_leaf": [2, 5],
            },
        ),
    }

    print(f"원본 거래를 날짜·매장별 {len(daily_data)}행으로 집계했습니다.")
    print(
        f"학습 날짜: {train_dates[0].date()} ~ {train_dates[-1].date()} "
        f"({len(train_dates)}일)"
    )
    print(
        f"검증 날짜: {validation_dates[0].date()} ~ "
        f"{validation_dates[-1].date()} ({len(validation_dates)}일)"
    )
    print(
        f"테스트 날짜: {test_dates[0].date()} ~ {test_dates[-1].date()} "
        f"({len(test_dates)}일)"
    )
    print("모델 선택 및 하이퍼파라미터 조정에는 검증 데이터만 사용합니다.")
    print("입력에는 12:00 이전 거래 정보만 사용하고, 12:00 이후 거래는 제외합니다.")

    validation_results: dict[str, dict[str, Any]] = {}
    for model_name, (regressor, parameter_grid) in model_options.items():
        best_score = float("-inf")
        best_parameters: dict[str, Any] = {}
        for parameters in ParameterGrid(parameter_grid):
            candidate = create_pipeline(regressor)
            candidate.set_params(**parameters)
            candidate.fit(X_train, y_train)
            validation_predictions = candidate.predict(X_validation)
            score = float(r2_score(y_validation, validation_predictions))
            if score > best_score:
                best_score = score
                best_parameters = parameters

        validation_results[model_name] = {
            "r2": best_score,
            "parameters": best_parameters,
        }
        print(
            f"\n{model_name}: 검증 R²={best_score:.4f}, "
            f"최적 하이퍼파라미터={best_parameters}"
        )

    # 테스트 점수는 모델 선택에 사용하지 않고 최종 선택 후 한 번만 계산합니다.
    selected_name = max(
        validation_results,
        key=lambda name: validation_results[name]["r2"],
    )
    selected_regressor, _ = model_options[selected_name]
    selected_model = create_pipeline(selected_regressor)
    selected_model.set_params(**validation_results[selected_name]["parameters"])

    train_validation_mask = (train_mask | validation_mask) & valid_feature_rows
    X_train_validation = all_features.loc[train_validation_mask].reset_index(drop=True)
    y_train_validation = daily_data.loc[
        train_validation_mask, TARGET_COLUMN
    ].reset_index(drop=True)
    X_test = all_features.loc[test_model_mask].reset_index(drop=True)
    y_test = daily_data.loc[test_model_mask, TARGET_COLUMN].reset_index(drop=True)
    selected_model.fit(X_train_validation, y_train_validation)
    test_predictions = selected_model.predict(X_test)
    test_metrics = calculate_metrics(y_test, test_predictions)

    print(f"\n검증 데이터 기준 선택 모델: {selected_name}")
    print(f"검증 R²: {validation_results[selected_name]['r2']:.4f}")
    print(f"테스트 성능: {test_metrics}")
    if test_metrics["R²"] < 0.8:
        print("테스트 R²가 목표 0.8에 도달하지 못했습니다. 실제 결과를 그대로 보고합니다.")


if __name__ == "__main__":
    main()
