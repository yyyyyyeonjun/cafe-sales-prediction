from pathlib import Path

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
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "daily_sales"
CATEGORICAL_FEATURES = ["day_of_week", "store_id", "store_weekday"]
NUMERIC_FEATURES = [
    "day_index",
    "month",
    "month_sin",
    "month_cos",
    "is_weekend",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_rolling_mean_7",
    "sales_rolling_mean_14",
    "day_index_squared",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_store_sales(csv_path: Path) -> pd.DataFrame:
    """매장별 일일 매출을 읽고 날짜 연속성과 데이터 품질을 확인합니다."""
    data = pd.read_csv(csv_path)
    required_columns = {"date", "store_id", TARGET_COLUMN}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"CSV에 필요한 열이 없습니다: {', '.join(sorted(missing_columns))}")

    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    if data[["date", "store_id", TARGET_COLUMN]].isna().any().any():
        raise ValueError("날짜, 매장 또는 매출액에 결측값이나 잘못된 값이 있습니다.")
    if data.duplicated(["date", "store_id"]).any():
        raise ValueError("날짜와 매장 조합이 중복된 데이터가 있습니다.")

    data = data.sort_values(["date", "store_id"]).reset_index(drop=True)
    stores = data["store_id"].unique()
    expected_dates = pd.date_range(data["date"].min(), data["date"].max(), freq="D")
    for store_id in stores:
        store_dates = pd.DatetimeIndex(data.loc[data["store_id"] == store_id, "date"])
        missing_dates = expected_dates.difference(store_dates)
        if not missing_dates.empty:
            raise ValueError(
                f"매장 {store_id}의 {missing_dates[0].date()} 매출이 없어 "
                "과거 매출 특성을 만들 수 없습니다."
            )
    return data


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """요일·월·매장과 이전 매출만으로 예측 특성을 생성합니다."""
    dates = data["date"]
    start_date = dates.min()
    store_sales = data.groupby("store_id", sort=False)[TARGET_COLUMN]

    features = pd.DataFrame(
        {
            "day_index": (dates - start_date).dt.days,
            "day_index_squared": np.square((dates - start_date).dt.days),
            "day_of_week": dates.dt.day_of_week.astype(str),
            "month": dates.dt.month,
            "month_sin": np.sin(2 * np.pi * dates.dt.month / 12),
            "month_cos": np.cos(2 * np.pi * dates.dt.month / 12),
            "is_weekend": dates.dt.day_of_week.isin([5, 6]).astype(int),
            "store_id": data["store_id"].astype(str),
            "sales_lag_1": store_sales.shift(1),
            "sales_lag_7": store_sales.shift(7),
            "sales_lag_14": store_sales.shift(14),
            "sales_rolling_mean_7": store_sales.transform(
                lambda sales: sales.shift(1).rolling(window=7, min_periods=7).mean()
            ),
            "sales_rolling_mean_14": store_sales.transform(
                lambda sales: sales.shift(1).rolling(window=14, min_periods=14).mean()
            ),
        },
        index=data.index,
    )
    features["store_weekday"] = (
        features["store_id"] + "_" + features["day_of_week"]
    )
    return features[FEATURE_COLUMNS]


def create_pipeline(regressor: object) -> Pipeline:
    """범주형 특성을 인코딩하고 숫자 특성을 표준화하는 모델 파이프라인입니다."""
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
    """테스트 실제값과 예측값으로 성능 지표를 계산합니다."""
    return {
        "R²": float(r2_score(actual, predicted)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": float(mean_absolute_percentage_error(actual, predicted) * 100),
    }


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    data_path = project_dir / "data" / "daily_sales.csv"
    data = load_store_sales(data_path)
    features = create_features(data)

    # 날짜 기준으로 마지막 20%를 테스트에 두고, 모든 매장의 같은 날짜를 함께 분리합니다.
    unique_dates = pd.Index(data["date"].drop_duplicates().sort_values())
    test_date_count = max(1, int(np.ceil(len(unique_dates) * 0.2)))
    test_start_date = unique_dates[-test_date_count]
    train_mask = data["date"] < test_start_date
    test_mask = ~train_mask
    valid_features = features.notna().all(axis=1)

    train_data = data.loc[train_mask & valid_features].reset_index(drop=True)
    test_data = data.loc[test_mask & valid_features].reset_index(drop=True)
    X_train = features.loc[train_mask & valid_features].reset_index(drop=True)
    X_test = features.loc[test_mask & valid_features].reset_index(drop=True)
    y_train = train_data[TARGET_COLUMN]
    y_test = test_data[TARGET_COLUMN]

    if train_data.empty or test_data.empty:
        raise ValueError("특성 생성 후 학습 또는 테스트 데이터가 비어 있습니다.")

    # 시계열 분할은 고유 날짜를 기준으로 해 같은 날의 매장이 나뉘지 않게 합니다.
    train_dates = pd.Index(train_data["date"].drop_duplicates().sort_values())
    validation_days = 14
    validation_splits = 4
    if len(train_dates) <= validation_days * validation_splits:
        raise ValueError("14일 시계열 교차 검증을 수행할 학습 날짜가 부족합니다.")
    date_splitter = TimeSeriesSplit(
        n_splits=validation_splits,
        test_size=validation_days,
    )
    cv_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fit_date_indices, validation_date_indices in date_splitter.split(train_dates):
        fit_dates = train_dates[fit_date_indices]
        validation_dates = train_dates[validation_date_indices]
        fit_rows = np.flatnonzero(train_data["date"].isin(fit_dates).to_numpy())
        validation_rows = np.flatnonzero(
            train_data["date"].isin(validation_dates).to_numpy()
        )
        cv_splits.append((fit_rows, validation_rows))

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
        f"매장별 데이터: {len(data)}행, 매장 {data['store_id'].nunique()}개, "
        f"{data['date'].min().date()} ~ {data['date'].max().date()}"
    )
    print(
        f"학습 날짜: {train_data['date'].min().date()} ~ "
        f"{train_data['date'].max().date()}"
    )
    print(
        f"테스트 날짜: {test_data['date'].min().date()} ~ "
        f"{test_data['date'].max().date()}"
    )
    print(
        f"시간순 교차 검증: {validation_splits}회, "
        f"각 {validation_days}일"
    )
    print("검증·테스트 특성에는 해당 날짜보다 앞선 실제 매출만 사용합니다.")

    results: dict[str, dict[str, object]] = {}
    for model_name, (regressor, parameter_grid) in model_options.items():
        search = GridSearchCV(
            estimator=create_pipeline(regressor),
            param_grid=parameter_grid,
            scoring="r2",
            cv=cv_splits,
            refit=True,
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        predictions = search.best_estimator_.predict(X_test)
        metrics = calculate_metrics(y_test, predictions)
        results[model_name] = {
            "cv_r2": float(search.best_score_),
            "parameters": search.best_params_,
            "metrics": metrics,
        }

        print(f"\n{model_name}")
        print(f"  교차 검증 평균 R²: {search.best_score_:.4f}")
        print(f"  최적 하이퍼파라미터: {search.best_params_}")
        print(
            "  테스트 성능: "
            + ", ".join(
                f"{metric}={value:.4f}" for metric, value in metrics.items()
            )
        )

    selected_name = max(results, key=lambda name: float(results[name]["cv_r2"]))
    selected_metrics = results[selected_name]["metrics"]
    print(f"\n교차 검증 기준 선택 모델: {selected_name}")
    print(f"선택 모델 테스트 성능: {selected_metrics}")
    if selected_metrics["R²"] < 0.8:
        print("테스트 R²가 목표 0.8에 도달하지 못했습니다. 실제 결과를 그대로 보고합니다.")


if __name__ == "__main__":
    main()
