from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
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
TIME_CUTOFF_HOUR = 14
OTHER_CATEGORY = "__other__"
CATEGORICAL_FEATURES = ["day_of_week", "store_id", "store_weekday"]
BASE_NUMERIC_FEATURES = [
    "day_index",
    "day_index_squared",
    "month",
    "month_sin",
    "month_cos",
    "is_weekend",
    "pre14_sales",
    "pre14_transaction_count",
    "pre14_quantity",
    "pre14_average_ticket",
    "pre14_average_quantity",
    "prior_daily_sales_1",
    "prior_daily_sales_7",
    "prior_daily_sales_14",
    "prior_daily_mean_7",
    "prior_daily_mean_14",
    "prior_pre14_share_7",
    "prior_pre14_share_14",
]
HOURLY_FEATURES = [f"pre14_hour_{hour:02d}_sales" for hour in range(14)]


def load_transactions(workbook_path: Path) -> pd.DataFrame:
    """Excel 거래를 읽고 날짜·시간·매출액 입력값을 검증합니다."""
    transactions = pd.read_excel(workbook_path)
    required_columns = {
        "transaction_date",
        "transaction_time",
        "transaction_qty",
        "store_id",
        "unit_price",
        "product_category",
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
    transactions["product_category"] = transactions["product_category"].astype(
        "string"
    )
    required_values = transactions[
        ["transaction_date", "transaction_qty", "store_id", "unit_price", "product_category"]
    ]
    if required_values.isna().any().any() or parsed_times.isna().any():
        raise ValueError("날짜, 시간, 매장, 판매 수량, 단가 또는 상품 분류에 잘못된 값이 있습니다.")
    if not np.isfinite(
        transactions[["transaction_qty", "unit_price"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("판매 수량이나 단가에 유한하지 않은 값이 있습니다.")

    transactions["transaction_hour"] = parsed_times.dt.hour
    transactions["_transaction_amount"] = (
        transactions["transaction_qty"] * transactions["unit_price"]
    )
    return transactions


def aggregate_daily_data(
    transactions: pd.DataFrame,
    training_dates: pd.Index,
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """매장·날짜별 목표와 14시 이전 거래 특성을 만듭니다."""
    # 분류 특성의 열 목록은 학습 구간의 14시 이전 거래만으로 결정합니다.
    training_mask = (
        transactions["transaction_date"].isin(training_dates)
        & transactions["transaction_hour"].lt(TIME_CUTOFF_HOUR)
    )
    training_categories = sorted(
        transactions.loc[training_mask, "product_category"].dropna().unique().tolist()
    )
    if not training_categories:
        raise ValueError("학습 구간의 14시 이전 상품 분류 데이터가 없습니다.")

    category_feature_map = {
        category: f"pre14_category_{index:02d}_sales"
        for index, category in enumerate(training_categories)
    }
    other_category_feature = "pre14_category_other_sales"
    category_features = [
        *category_feature_map.values(),
        other_category_feature,
    ]
    keys = ["transaction_date", "store_id"]
    before_cutoff = transactions.loc[
        transactions["transaction_hour"].lt(TIME_CUTOFF_HOUR)
    ].copy()
    before_cutoff["_category_feature"] = (
        before_cutoff["product_category"]
        .map(category_feature_map)
        .fillna(other_category_feature)
    )

    daily_target = (
        transactions.groupby(keys, as_index=False)
        .agg(daily_sales=("_transaction_amount", "sum"))
        .rename(columns={"transaction_date": "date"})
    )
    early_summary = (
        before_cutoff.groupby(keys, as_index=False)
        .agg(
            pre14_sales=("_transaction_amount", "sum"),
            pre14_transaction_count=("_transaction_amount", "size"),
            pre14_quantity=("transaction_qty", "sum"),
        )
        .rename(columns={"transaction_date": "date"})
    )

    hourly_sales = (
        before_cutoff.groupby(keys + ["transaction_hour"])["_transaction_amount"]
        .sum()
        .unstack("transaction_hour", fill_value=0)
        .reindex(columns=range(TIME_CUTOFF_HOUR), fill_value=0)
    )
    hourly_sales.columns = HOURLY_FEATURES
    hourly_sales = hourly_sales.rename_axis(index=["date", "store_id"]).reset_index()

    category_sales = (
        before_cutoff.groupby(keys + ["_category_feature"])["_transaction_amount"]
        .sum()
        .unstack("_category_feature", fill_value=0)
        .reindex(columns=category_features, fill_value=0)
    )
    category_sales = category_sales.rename_axis(
        index=["date", "store_id"]
    ).reset_index()

    daily_data = daily_target.merge(
        early_summary,
        on=["date", "store_id"],
        how="left",
        validate="one_to_one",
    )
    for features in (hourly_sales, category_sales):
        daily_data = daily_data.merge(
            features,
            on=["date", "store_id"],
            how="left",
            validate="one_to_one",
        )

    before_cutoff_features = [
        "pre14_sales",
        "pre14_transaction_count",
        "pre14_quantity",
        *HOURLY_FEATURES,
        *category_features,
    ]
    daily_data[before_cutoff_features] = daily_data[before_cutoff_features].fillna(0)
    if daily_data[TARGET_COLUMN].le(0).any():
        raise ValueError("일일 매출액이 0 이하인 날짜가 있어 MAPE를 계산할 수 없습니다.")

    daily_data["pre14_average_ticket"] = np.divide(
        daily_data["pre14_sales"],
        daily_data["pre14_transaction_count"],
        out=np.zeros(len(daily_data), dtype=float),
        where=daily_data["pre14_transaction_count"].to_numpy() > 0,
    )
    daily_data["pre14_average_quantity"] = np.divide(
        daily_data["pre14_quantity"],
        daily_data["pre14_transaction_count"],
        out=np.zeros(len(daily_data), dtype=float),
        where=daily_data["pre14_transaction_count"].to_numpy() > 0,
    )
    store_ids = daily_data["store_id"].nunique()
    if not daily_data.groupby("date")["store_id"].nunique().eq(store_ids).all():
        raise ValueError("일부 날짜에 매장별 거래 데이터가 누락되어 있습니다.")

    return (
        daily_data.sort_values(["store_id", "date"]).reset_index(drop=True),
        category_features,
        category_feature_map,
    )


def create_features(
    data: pd.DataFrame,
    start_date: pd.Timestamp,
    category_features: list[str],
) -> pd.DataFrame:
    """달력 정보와 당일 14시 이전 및 이전 날짜 정보만 입력으로 구성합니다."""
    dates = data["date"]
    store_sales = data.groupby("store_id", sort=False)[TARGET_COLUMN]
    prior_pre14_share = data["pre14_sales"] / data[TARGET_COLUMN]
    store_pre14_share = prior_pre14_share.groupby(data["store_id"], sort=False)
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
            "pre14_sales": data["pre14_sales"],
            "pre14_transaction_count": data["pre14_transaction_count"],
            "pre14_quantity": data["pre14_quantity"],
            "pre14_average_ticket": data["pre14_average_ticket"],
            "pre14_average_quantity": data["pre14_average_quantity"],
            "prior_daily_sales_1": store_sales.shift(1),
            "prior_daily_sales_7": store_sales.shift(7),
            "prior_daily_sales_14": store_sales.shift(14),
            "prior_daily_mean_7": store_sales.transform(
                lambda sales: sales.shift(1).rolling(window=7, min_periods=7).mean()
            ),
            "prior_daily_mean_14": store_sales.transform(
                lambda sales: sales.shift(1).rolling(window=14, min_periods=14).mean()
            ),
            "prior_pre14_share_7": store_pre14_share.transform(
                lambda shares: shares.shift(1).rolling(window=7, min_periods=7).mean()
            ),
            "prior_pre14_share_14": store_pre14_share.transform(
                lambda shares: shares.shift(1).rolling(window=14, min_periods=14).mean()
            ),
        },
        index=data.index,
    )
    for column in [*HOURLY_FEATURES, *category_features]:
        features[column] = data[column]
    features["store_weekday"] = (
        features["store_id"] + "_" + features["day_of_week"]
    )
    numeric_features = [
        *BASE_NUMERIC_FEATURES,
        *HOURLY_FEATURES,
        *category_features,
    ]
    return features[CATEGORICAL_FEATURES + numeric_features]


def create_pipeline(
    regressor: Any,
    category_features: list[str],
) -> Pipeline:
    """범주형 변수는 원-핫 인코딩하고 숫자 특성은 표준화합니다."""
    numeric_features = [
        *BASE_NUMERIC_FEATURES,
        *HOURLY_FEATURES,
    ]
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                StandardScaler(),
                numeric_features,
            ),
            (
                "category_sales",
                StandardScaler(),
                category_features,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regressor", regressor),
        ]
    )


def calculate_metrics(
    actual: pd.Series,
    predicted: np.ndarray,
) -> dict[str, float]:
    """전체 매출 기준 평가 지표를 계산합니다."""
    return {
        "R²": float(r2_score(actual, predicted)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": float(mean_absolute_percentage_error(actual, predicted) * 100),
    }


def predict_daily_total(
    model: Pipeline,
    features: pd.DataFrame,
    pre14_sales: pd.Series,
    strategy: str,
) -> np.ndarray:
    """두 목표 방식의 출력을 전체 일일 매출로 변환합니다."""
    prediction = model.predict(features)
    if strategy == "남은 매출":
        prediction = prediction + pre14_sales.to_numpy()
    # 14시까지 관측한 매출보다 하루 전체 매출이 작아지지 않도록 제한합니다.
    return np.maximum(prediction, pre14_sales.to_numpy())


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    workbook_path = project_dir / "data" / "Coffee Shop Sales.xlsx"
    transactions = load_transactions(workbook_path)
    unique_dates = pd.Index(
        transactions["transaction_date"].drop_duplicates().sort_values()
    )

    # 같은 날짜의 모든 매장은 반드시 같은 시간 구간에 속하게 나눕니다.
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

    daily_data, category_features, category_feature_map = aggregate_daily_data(
        transactions, train_dates
    )
    all_features = create_features(
        daily_data,
        unique_dates.min(),
        category_features,
    )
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
    y_train_daily = y_daily.loc[train_mask].reset_index(drop=True)
    y_validation_daily = y_daily.loc[validation_mask].reset_index(drop=True)
    y_train_validation_daily = y_daily.loc[train_validation_mask].reset_index(drop=True)
    y_test_daily = y_daily.loc[test_mask].reset_index(drop=True)
    pre14_train = daily_data.loc[train_mask, "pre14_sales"].reset_index(drop=True)
    pre14_validation = daily_data.loc[
        validation_mask, "pre14_sales"
    ].reset_index(drop=True)
    pre14_train_validation = daily_data.loc[
        train_validation_mask, "pre14_sales"
    ].reset_index(drop=True)
    pre14_test = daily_data.loc[test_mask, "pre14_sales"].reset_index(drop=True)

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
                "regressor__n_estimators": [150, 300],
                "regressor__max_depth": [5, None],
                "regressor__min_samples_leaf": [2, 5],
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
    strategies = ["당일 전체 매출", "남은 매출"]
    category_feature_columns = list(category_features)

    print(f"원본 거래: {len(transactions)}행")
    print(
        f"날짜: {unique_dates[0].date()} ~ {unique_dates[-1].date()} "
        f"({len(unique_dates)}일), 매장: {daily_data['store_id'].nunique()}개"
    )
    print(
        f"학습: {train_dates[0].date()} ~ {train_dates[-1].date()} "
        f"({len(train_dates)}일)"
    )
    print(
        f"검증: {validation_dates[0].date()} ~ {validation_dates[-1].date()} "
        f"({len(validation_dates)}일)"
    )
    print(
        f"테스트: {test_dates[0].date()} ~ {test_dates[-1].date()} "
        f"({len(test_dates)}일)"
    )
    print(f"학습 구간 14시 이전 상품 분류 특성: {len(category_feature_map)}개")
    print("당일 시간대·상품 분류 특성은 14:00 이전 거래만 집계합니다.")
    print("과거 매출 특성은 예측일보다 앞선 완결된 날짜만 사용합니다.")
    print("모델·하이퍼파라미터 선택은 검증 구간 점수만으로 수행합니다.")

    validation_results: dict[str, dict[str, dict[str, Any]]] = {
        strategy: {} for strategy in strategies
    }
    strategy_targets = {
        "당일 전체 매출": y_train_daily,
        "남은 매출": y_train_daily - pre14_train,
    }
    for strategy in strategies:
        for model_name, (regressor, parameter_grid) in model_options.items():
            best_score = float("-inf")
            best_parameters: dict[str, Any] = {}
            for parameters in ParameterGrid(parameter_grid):
                candidate = create_pipeline(
                    clone(regressor),
                    category_feature_columns,
                )
                candidate.set_params(**parameters)
                candidate.fit(X_train, strategy_targets[strategy])
                predictions = predict_daily_total(
                    candidate,
                    X_validation,
                    pre14_validation,
                    strategy,
                )
                score = float(r2_score(y_validation_daily, predictions))
                if score > best_score:
                    best_score = score
                    best_parameters = parameters

            validation_results[strategy][model_name] = {
                "r2": best_score,
                "parameters": best_parameters,
            }
            print(
                f"\n[{strategy}] {model_name}: 검증 R²={best_score:.4f}, "
                f"최적 하이퍼파라미터={best_parameters}"
            )

    best_by_strategy: dict[str, tuple[str, dict[str, Any]]] = {}
    for strategy in strategies:
        model_name = max(
            validation_results[strategy],
            key=lambda name: validation_results[strategy][name]["r2"],
        )
        best_by_strategy[strategy] = (
            model_name,
            validation_results[strategy][model_name],
        )

    selected_strategy = max(
        strategies,
        key=lambda strategy: validation_results[strategy][
            best_by_strategy[strategy][0]
        ]["r2"],
    )
    selected_model_name = best_by_strategy[selected_strategy][0]
    print("\n검증 기준 전략 비교:")
    for strategy in strategies:
        model_name, result = best_by_strategy[strategy]
        print(
            f"- {strategy}: {model_name}, 검증 R²={result['r2']:.4f}"
        )
    print(
        f"검증 기준 최종 선택: {selected_strategy} / {selected_model_name}"
    )

    # 각 전략의 최적 모델을 학습+검증 구간으로 다시 학습하고 테스트는 최종 평가에만 씁니다.
    test_results: dict[str, dict[str, float]] = {}
    for strategy in strategies:
        model_name, result = best_by_strategy[strategy]
        regressor = clone(model_options[model_name][0])
        model = create_pipeline(regressor, category_feature_columns)
        model.set_params(**result["parameters"])
        if strategy == "당일 전체 매출":
            train_validation_target = y_train_validation_daily
        else:
            train_validation_target = (
                y_train_validation_daily - pre14_train_validation
            )
        model.fit(X_train_validation, train_validation_target)
        test_predictions = predict_daily_total(
            model,
            X_test,
            pre14_test,
            strategy,
        )
        test_results[strategy] = calculate_metrics(
            y_test_daily,
            test_predictions,
        )

    print("\n최종 테스트 결과 (전략·모델 선택에는 검증 데이터만 사용):")
    for strategy in strategies:
        model_name, _ = best_by_strategy[strategy]
        print(f"- {strategy} ({model_name}): {test_results[strategy]}")
        if test_results[strategy]["R²"] < 0.8:
            print("  테스트 R²가 목표 0.8에 도달하지 못했습니다.")


if __name__ == "__main__":
    main()
