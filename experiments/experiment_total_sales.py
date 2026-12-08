from datetime import date, timedelta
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
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "daily_total_sales"
FEATURE_COLUMNS = [
    "day_of_week",
    "month",
    "month_sin",
    "month_cos",
    "is_weekend",
    "day_index",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_rolling_mean_7",
    "sales_rolling_mean_14",
]
CATEGORICAL_FEATURES = ["day_of_week"]
NUMERIC_FEATURES = [
    column for column in FEATURE_COLUMNS if column not in CATEGORICAL_FEATURES
]


def load_daily_totals(csv_path: Path) -> pd.DataFrame:
    """매장별 매출을 날짜 단위 합계로 만들고 날짜 연속성을 확인합니다."""
    data = pd.read_csv(csv_path)
    required_columns = {"date", "store_id", "daily_sales"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"CSV에 필요한 열이 없습니다: {', '.join(sorted(missing_columns))}")

    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    data["daily_sales"] = pd.to_numeric(data["daily_sales"], errors="coerce")
    if data[["date", "store_id", "daily_sales"]].isna().any().any():
        raise ValueError("날짜, 매장 또는 매출액에 결측값이나 잘못된 값이 있습니다.")
    if data.duplicated(["date", "store_id"]).any():
        raise ValueError("날짜와 매장 조합이 중복되어 합계를 계산할 수 없습니다.")

    store_ids = data["store_id"].unique()
    if len(store_ids) != 3:
        raise ValueError(f"세 매장 데이터가 필요하지만 {len(store_ids)}개 매장을 찾았습니다.")

    daily_totals = (
        data.groupby("date", as_index=False)
        .agg(
            daily_total_sales=("daily_sales", "sum"),
            store_count=("store_id", "nunique"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    if not daily_totals["store_count"].eq(3).all():
        raise ValueError("일부 날짜에 세 매장의 매출이 모두 포함되어 있지 않습니다.")

    expected_dates = pd.date_range(
        daily_totals["date"].min(), daily_totals["date"].max(), freq="D"
    )
    missing_dates = expected_dates.difference(daily_totals["date"])
    if not missing_dates.empty:
        raise ValueError(
            f"일일 과거 매출을 만들 수 없는 날짜가 있습니다: "
            f"{missing_dates[0].date()}"
        )
    return daily_totals


def create_feature_row(
    target_date: date,
    sales_history: dict[date, float],
    start_date: date,
) -> dict[str, Any] | None:
    """목표 날짜 이전에 관측된 매출만으로 한 날짜의 입력 특성을 만듭니다."""
    required_dates = {
        target_date - timedelta(days=lag)
        for lag in (1, 7, 14)
    }
    required_dates.update(
        target_date - timedelta(days=lag) for lag in range(1, 15)
    )
    if not required_dates.issubset(sales_history):
        return None

    weekday = target_date.weekday()
    return {
        "day_of_week": str(weekday),
        "month": target_date.month,
        "month_sin": np.sin(2 * np.pi * target_date.month / 12),
        "month_cos": np.cos(2 * np.pi * target_date.month / 12),
        "is_weekend": int(weekday >= 5),
        "day_index": (target_date - start_date).days,
        "sales_lag_1": sales_history[target_date - timedelta(days=1)],
        "sales_lag_7": sales_history[target_date - timedelta(days=7)],
        "sales_lag_14": sales_history[target_date - timedelta(days=14)],
        "sales_rolling_mean_7": float(
            np.mean(
                [
                    sales_history[target_date - timedelta(days=lag)]
                    for lag in range(1, 8)
                ]
            )
        ),
        "sales_rolling_mean_14": float(
            np.mean(
                [
                    sales_history[target_date - timedelta(days=lag)]
                    for lag in range(1, 15)
                ]
            )
        ),
    }


def create_training_data(
    dates: list[date],
    actual_sales: dict[date, float],
    start_date: date,
) -> tuple[pd.DataFrame, np.ndarray]:
    """학습 구간을 시간순으로 돌며 과거 매출 특성을 생성합니다."""
    sales_history: dict[date, float] = {}
    feature_rows: list[dict[str, Any]] = []
    target_values: list[float] = []

    for current_date in dates:
        features = create_feature_row(current_date, sales_history, start_date)
        if features is not None:
            feature_rows.append(features)
            target_values.append(actual_sales[current_date])
        sales_history[current_date] = actual_sales[current_date]

    return pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS), np.asarray(target_values)


def predict_recursively(
    model: Pipeline,
    dates: list[date],
    known_sales: dict[date, float],
    start_date: date,
) -> np.ndarray:
    """여러 날짜를 예측할 때 테스트 구간의 실제 매출 대신 이전 예측값을 사용합니다."""
    sales_history = known_sales.copy()
    predictions: list[float] = []

    for current_date in dates:
        features = create_feature_row(current_date, sales_history, start_date)
        if features is None:
            raise ValueError(
                f"{current_date} 예측에 필요한 이전 매출 특성을 만들 수 없습니다."
            )
        feature_frame = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        prediction = float(model.predict(feature_frame)[0])
        predictions.append(prediction)
        sales_history[current_date] = prediction

    return np.asarray(predictions)


def create_pipeline(regressor: Any) -> Pipeline:
    """요일을 인코딩하고 숫자 특성을 표준화한 뒤 회귀 모델을 실행합니다."""
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "weekday",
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
    actual: np.ndarray, predicted: np.ndarray
) -> dict[str, float]:
    """테스트 실제값과 예측값으로 네 가지 성능 지표를 계산합니다."""
    return {
        "R²": float(r2_score(actual, predicted)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": float(mean_absolute_percentage_error(actual, predicted) * 100),
    }


def evaluate_candidate(
    estimator: Any,
    parameters: dict[str, Any],
    train_dates: list[date],
    actual_sales: dict[date, float],
    start_date: date,
    cv_indices: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    """하이퍼파라미터를 학습 구간의 순차 예측 교차 검증으로 평가합니다."""
    fold_scores: list[float] = []

    for fit_indices, validation_indices in cv_indices:
        fit_dates = [train_dates[index] for index in fit_indices]
        validation_dates = [train_dates[index] for index in validation_indices]
        train_features, train_targets = create_training_data(
            fit_dates, actual_sales, start_date
        )
        if train_features.empty:
            raise ValueError("교차 검증 학습 구간에 유효한 과거 매출 특성이 없습니다.")

        model = create_pipeline(clone(estimator))
        model.set_params(**parameters)
        model.fit(train_features, train_targets)

        # 검증 구간에는 그 이전의 실제 학습 데이터와 검증 중 생성된 예측값만 둡니다.
        known_sales = {day: actual_sales[day] for day in fit_dates}
        predictions = predict_recursively(
            model, validation_dates, known_sales, start_date
        )
        actual = np.asarray([actual_sales[day] for day in validation_dates])
        fold_scores.append(float(r2_score(actual, predictions)))

    return float(np.mean(fold_scores))


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    csv_path = project_dir / "data" / "daily_sales.csv"
    daily_totals = load_daily_totals(csv_path)

    # 날짜 기준으로 마지막 20%를 테스트에 두고, 그 이전 날짜만 학습에 사용합니다.
    all_dates = [timestamp.date() for timestamp in daily_totals["date"]]
    test_date_count = max(1, int(np.ceil(len(all_dates) * 0.2)))
    train_dates = all_dates[:-test_date_count]
    test_dates = all_dates[-test_date_count:]
    start_date = all_dates[0]
    actual_sales = dict(
        zip(
            all_dates,
            daily_totals[TARGET_COLUMN].astype(float),
            strict=True,
        )
    )

    validation_days = 14
    validation_splits = 4
    if len(train_dates) <= validation_days * validation_splits:
        raise ValueError("14일 시계열 교차 검증에 필요한 학습 날짜가 부족합니다.")
    splitter = TimeSeriesSplit(
        n_splits=validation_splits,
        test_size=validation_days,
    )
    cv_indices = list(splitter.split(np.arange(len(train_dates))))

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

    print(
        f"세 매장 일일 합계: {len(daily_totals)}일, "
        f"{daily_totals['date'].min().date()} ~ {daily_totals['date'].max().date()}"
    )
    print(
        f"학습 날짜: {train_dates[0]} ~ {train_dates[-1]} "
        f"({len(train_dates)}일)"
    )
    print(
        f"테스트 날짜: {test_dates[0]} ~ {test_dates[-1]} "
        f"({len(test_dates)}일)"
    )
    print(
        f"교차 검증: 학습 구간 내 {validation_splits}회, "
        f"각 {validation_days}일의 순차 예측"
    )
    print("테스트 특성: 테스트 구간의 실제 매출 대신 이전 날짜의 예측 매출 사용")

    results: dict[str, dict[str, Any]] = {}
    for model_name, (estimator, parameter_grid) in model_options.items():
        best_score = float("-inf")
        best_parameters: dict[str, Any] = {}
        for parameters in ParameterGrid(parameter_grid):
            score = evaluate_candidate(
                estimator,
                parameters,
                train_dates,
                actual_sales,
                start_date,
                cv_indices,
            )
            if score > best_score:
                best_score = score
                best_parameters = parameters

        train_features, train_targets = create_training_data(
            train_dates, actual_sales, start_date
        )
        best_model = create_pipeline(clone(estimator))
        best_model.set_params(**best_parameters)
        best_model.fit(train_features, train_targets)

        # 테스트를 여러 날짜 앞서 예측할 때도 테스트 실제값을 특성에 넣지 않습니다.
        test_predictions = predict_recursively(
            best_model,
            test_dates,
            {day: actual_sales[day] for day in train_dates},
            start_date,
        )
        test_actual = np.asarray([actual_sales[day] for day in test_dates])
        metrics = calculate_metrics(test_actual, test_predictions)
        results[model_name] = {
            "cv_r2": best_score,
            "parameters": best_parameters,
            "metrics": metrics,
        }

        print(f"\n{model_name}")
        print(f"  최적 교차 검증 평균 R²: {best_score:.4f}")
        print(f"  선택된 하이퍼파라미터: {best_parameters}")
        print(
            "  테스트 성능: "
            + ", ".join(
                f"{metric}={value:.4f}"
                for metric, value in metrics.items()
            )
        )

    selected_name = max(results, key=lambda name: results[name]["cv_r2"])
    selected_metrics = results[selected_name]["metrics"]
    print(f"\n교차 검증 기준 최종 후보: {selected_name}")
    print(f"최종 테스트 성능: {selected_metrics}")
    if selected_metrics["R²"] < 0.8:
        print("테스트 R²가 목표 0.8에 도달하지 못했습니다. 위의 계산 결과를 그대로 보고합니다.")


if __name__ == "__main__":
    main()
