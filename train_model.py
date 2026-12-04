from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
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


FEATURE_VERSION = "calendar_lags_1_7_14_rolling_7_14"
EXISTING_FEATURES = [
    "day_index",
    "day_of_week",
    "month",
    "month_sin",
    "month_cos",
    "is_weekend",
    "store_id",
    "store_weekday",
    "sales_lag_1",
    "sales_lag_7",
    "sales_rolling_mean_7",
]
EXTENDED_FEATURES = EXISTING_FEATURES + [
    "sales_lag_14",
    "sales_rolling_mean_14",
]


def create_features(data: pd.DataFrame, start_date: pd.Timestamp) -> pd.DataFrame:
    """날짜, 매장 정보와 예측 시점까지 관측된 과거 매출로 특성을 만듭니다."""
    dates = data["date"]
    store_sales = data.groupby("store_id", sort=False)["daily_sales"]
    features = pd.DataFrame(
        {
            "day_index": (dates - start_date).dt.days,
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
    return features


def create_pipeline(regressor: object, feature_columns: list[str]) -> Pipeline:
    """범주형 정보를 인코딩한 뒤 회귀 모델을 학습하는 파이프라인을 만듭니다."""
    categorical_features = [
        column
        for column in ["day_of_week", "store_id", "store_weekday"]
        if column in feature_columns
    ]
    numeric_features = [
        column for column in feature_columns if column not in categorical_features
    ]

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            ("numeric", StandardScaler(), numeric_features),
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
    """예측값과 실제값의 성능 지표를 계산합니다."""
    return {
        "R²": float(r2_score(actual, predicted)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": float(mean_absolute_percentage_error(actual, predicted) * 100),
    }


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "daily_sales.csv"
    model_path = project_dir / "models" / "sales_model.joblib"

    data = pd.read_csv(data_path)
    required_columns = ["date", "store_id", "daily_sales"]
    missing_columns = set(required_columns) - set(data.columns)
    if missing_columns:
        raise ValueError(f"CSV에 필요한 열이 없습니다: {', '.join(sorted(missing_columns))}")

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["daily_sales"] = pd.to_numeric(data["daily_sales"], errors="coerce")
    if data[required_columns].isna().any().any():
        raise ValueError("날짜, 매장 또는 매출액에 결측값이 있어 학습을 중단합니다.")
    if data["date"].isna().any():
        raise ValueError("날짜로 변환할 수 없는 값이 있어 학습을 중단합니다.")
    if data.duplicated(["date", "store_id"]).any():
        raise ValueError("날짜와 매장 조합이 중복되어 학습을 중단합니다.")
    data = data.sort_values(["date", "store_id"]).reset_index(drop=True)

    # 고유 날짜를 기준으로 마지막 20%를 테스트에 두어 미래 날짜를 평가합니다.
    unique_dates = pd.Index(data["date"].drop_duplicates().sort_values())
    test_date_count = max(1, int(np.ceil(len(unique_dates) * 0.2)))
    test_start_date = unique_dates[-test_date_count]
    train_mask = data["date"] < test_start_date
    test_mask = ~train_mask

    if data.loc[train_mask, "date"].nunique() < 5 or not test_mask.any():
        raise ValueError("시간 순서 분할과 교차 검증에 필요한 데이터가 부족합니다.")

    # 각 매장의 과거 14일까지만 사용하며, 매일 실적 확인 후 다음 날을 예측합니다.
    start_date = data.loc[train_mask, "date"].min()
    all_features = create_features(data, start_date)
    valid_feature_rows = all_features.notna().all(axis=1)
    train_data = data.loc[train_mask & valid_feature_rows].copy().reset_index(drop=True)
    test_data = data.loc[test_mask & valid_feature_rows].copy().reset_index(drop=True)
    X_train = all_features.loc[train_mask & valid_feature_rows].reset_index(drop=True)
    X_test = all_features.loc[test_mask & valid_feature_rows].reset_index(drop=True)
    y_train = train_data["daily_sales"]
    y_test = test_data["daily_sales"]

    if train_data["date"].nunique() < 5 or test_data.empty:
        raise ValueError("과거 매출 특성을 만든 뒤 학습 또는 테스트 데이터가 부족합니다.")

    # 날짜 단위 14일 검증을 4회 수행해 매장별 같은 날짜가 나뉘지 않게 합니다.
    train_dates = pd.Index(train_data["date"].drop_duplicates().sort_values())
    validation_days = 14
    validation_splits = 4
    if len(train_dates) <= validation_days * validation_splits:
        raise ValueError("14일 시간순 교차 검증을 수행할 학습 날짜가 부족합니다.")
    time_series_split = TimeSeriesSplit(
        n_splits=validation_splits,
        test_size=validation_days,
    )
    cv_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fit_date_indices, validation_date_indices in time_series_split.split(train_dates):
        fit_dates = train_dates[fit_date_indices]
        validation_dates = train_dates[validation_date_indices]
        fit_rows = np.flatnonzero(train_data["date"].isin(fit_dates).to_numpy())
        validation_rows = np.flatnonzero(
            train_data["date"].isin(validation_dates).to_numpy()
        )
        cv_splits.append((fit_rows, validation_rows))

    # 각 모델은 학습 구간의 시간 순서 교차 검증에서 하이퍼파라미터를 고릅니다.
    model_options = {
        "Linear Regression": (
            LinearRegression(),
            {"regressor__fit_intercept": [True, False]},
        ),
        "Ridge Regression": (
            Ridge(),
            {"regressor__alpha": [0.1, 1.0, 10.0, 100.0]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=42),
            {
                "regressor__n_estimators": [100, 300],
                "regressor__max_depth": [None, 5],
                "regressor__min_samples_leaf": [5, 10],
                "regressor__max_features": [0.7, 1.0],
            },
        ),
        "Extra Trees": (
            ExtraTreesRegressor(random_state=42),
            {
                "regressor__n_estimators": [100, 300],
                "regressor__max_depth": [None, 5],
                "regressor__min_samples_leaf": [5, 10],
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

    feature_sets = {
        "기존 7일 특성": EXISTING_FEATURES,
        "14일 확장 특성": EXTENDED_FEATURES,
    }
    searches: dict[str, GridSearchCV] = {}
    test_metrics: dict[str, dict[str, float]] = {}
    search_details: dict[str, tuple[str, str, list[str]]] = {}
    print(f"학습 날짜: {train_data['date'].min().date()} ~ {train_data['date'].max().date()}")
    print(f"테스트 날짜: {test_data['date'].min().date()} ~ {test_data['date'].max().date()}")
    print(
        f"학습 행: {len(train_data)}, 테스트 행: {len(test_data)}, "
        f"교차 검증: {len(cv_splits)}회 × {validation_days}일"
    )
    print("테스트 방식: 직전 날짜의 실제 매출을 사용할 수 있는 일일 순차 예측")

    for feature_set_name, feature_columns in feature_sets.items():
        feature_train = X_train[feature_columns]
        feature_test = X_test[feature_columns]
        print(f"\n[{feature_set_name}]")
        for model_name, (regressor, parameter_grid) in model_options.items():
            candidate_name = f"{model_name} / {feature_set_name}"
            search = GridSearchCV(
                estimator=create_pipeline(regressor, feature_columns),
                param_grid=parameter_grid,
                scoring="r2",
                cv=cv_splits,
                refit=True,
                n_jobs=1,
            )
            search.fit(feature_train, y_train)
            searches[candidate_name] = search
            search_details[candidate_name] = (
                model_name,
                feature_set_name,
                feature_columns,
            )
            predictions = search.best_estimator_.predict(feature_test)
            test_metrics[candidate_name] = calculate_metrics(y_test, predictions)

            print(
                f"  {model_name}: 교차 검증 R²={search.best_score_:.4f}, "
                f"테스트={test_metrics[candidate_name]}, "
                f"최적 파라미터={search.best_params_}"
            )

    # 테스트 성능을 보고 모델을 고르지 않고, 학습 데이터의 교차 검증 결과로 선택합니다.
    selected_candidate = max(searches, key=lambda name: searches[name].best_score_)
    selected_search = searches[selected_candidate]
    selected_name, selected_feature_set, selected_feature_columns = search_details[
        selected_candidate
    ]
    selected_valid_rows = all_features[selected_feature_columns].notna().all(axis=1)
    selected_train_mask = train_mask & selected_valid_rows
    selected_test_mask = test_mask & selected_valid_rows
    final_model = clone(selected_search.best_estimator_)
    final_model.fit(
        all_features.loc[selected_train_mask, selected_feature_columns],
        data.loc[selected_train_mask, "daily_sales"],
    )
    final_predictions = final_model.predict(
        all_features.loc[selected_test_mask, selected_feature_columns]
    )
    selected_metrics = calculate_metrics(
        data.loc[selected_test_mask, "daily_sales"], final_predictions
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "model_name": selected_name,
            "feature_set": selected_feature_set,
            "feature_columns": selected_feature_columns,
            "target_column": "daily_sales",
            "start_date": start_date,
            "best_cv_r2": float(selected_search.best_score_),
            "test_metrics": selected_metrics,
            "feature_version": f"{FEATURE_VERSION}:{selected_feature_set}",
        },
        model_path,
    )

    print(f"\n교차 검증 기준 최종 모델: {selected_name} ({selected_feature_set})")
    print(f"최종 학습 행: {int(selected_train_mask.sum())}")
    print(f"최종 테스트 성능: {selected_metrics}")
    print(f"모델 및 전처리 파이프라인 저장 완료: {model_path}")


if __name__ == "__main__":
    main()
