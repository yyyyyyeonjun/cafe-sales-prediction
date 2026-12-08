from pathlib import Path

import numpy as np
import pandas as pd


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
TRANSACTION_COLUMNS = {
    "transaction_date",
    "transaction_time",
    "transaction_qty",
    "store_id",
    "unit_price",
    "product_category",
}


def read_transactions(file_path: Path) -> pd.DataFrame:
    """Excel 또는 CSV 거래 파일을 읽고 필요한 열과 값을 검증합니다."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        transactions = pd.read_csv(file_path)
    elif suffix == ".xlsx":
        transactions = pd.read_excel(file_path)
    else:
        raise ValueError("거래 파일은 CSV 또는 Excel(.xlsx) 형식이어야 합니다.")

    missing_columns = TRANSACTION_COLUMNS - set(transactions.columns)
    if missing_columns:
        raise ValueError(
            f"거래 파일에 필요한 열이 없습니다: {', '.join(sorted(missing_columns))}"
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
    numeric_store_ids = pd.to_numeric(transactions["store_id"], errors="coerce")
    categories = transactions["product_category"].astype("string").str.strip()

    if (
        transactions["transaction_date"].isna().any()
        or parsed_times.isna().any()
        or transactions["transaction_qty"].isna().any()
        or transactions["unit_price"].isna().any()
        or numeric_store_ids.isna().any()
        or categories.isna().any()
        or categories.eq("").any()
    ):
        raise ValueError(
            "날짜, 시간, 매장, 판매 수량, 단가 또는 상품 분류에 잘못된 값이 있습니다."
        )
    if not np.isfinite(
        transactions[["transaction_qty", "unit_price"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("판매 수량이나 단가에 유한하지 않은 값이 있습니다.")
    if not np.equal(numeric_store_ids, np.floor(numeric_store_ids)).all():
        raise ValueError("매장 번호는 정수여야 합니다.")

    transactions["store_id"] = numeric_store_ids.astype("int64")
    transactions["product_category"] = categories
    transactions["transaction_hour"] = parsed_times.dt.hour.astype("int64")
    transactions["_transaction_amount"] = (
        transactions["transaction_qty"] * transactions["unit_price"]
    )
    return transactions


def category_feature_map(category_names: list[str]) -> dict[str, str]:
    """훈련 구간에서 확인한 분류 목록을 고정된 특성 열 이름에 연결합니다."""
    if OTHER_CATEGORY in category_names:
        raise ValueError(f"상품 분류 이름으로 예약어 {OTHER_CATEGORY!r}를 사용할 수 없습니다.")
    return {
        category: f"pre14_category_{index:02d}_sales"
        for index, category in enumerate(sorted(set(category_names)))
    }


def category_feature_columns(category_names: list[str]) -> list[str]:
    return [
        *category_feature_map(category_names).values(),
        "pre14_category_other_sales",
    ]


def training_category_names(
    transactions: pd.DataFrame,
    training_dates: pd.Index,
) -> list[str]:
    """학습 구간의 14시 이전 거래에서만 상품 분류 사전을 만듭니다."""
    training_rows = transactions.loc[
        transactions["transaction_date"].isin(training_dates)
        & transactions["transaction_hour"].lt(TIME_CUTOFF_HOUR)
    ]
    categories = sorted(training_rows["product_category"].unique().tolist())
    if not categories:
        raise ValueError("학습 구간에 14시 이전 상품 분류 거래가 없습니다.")
    return categories


def aggregate_daily_data(
    transactions: pd.DataFrame,
    category_names: list[str],
) -> pd.DataFrame:
    """일일 전체 매출과 14시 이전에 관측 가능한 특성을 집계합니다."""
    category_map = category_feature_map(category_names)
    category_columns = category_feature_columns(category_names)
    keys = ["transaction_date", "store_id"]
    before_cutoff = transactions.loc[
        transactions["transaction_hour"].lt(TIME_CUTOFF_HOUR)
    ].copy()
    before_cutoff["_category_feature"] = (
        before_cutoff["product_category"]
        .map(category_map)
        .fillna("pre14_category_other_sales")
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
        .reindex(columns=category_columns, fill_value=0)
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

    input_columns = [
        "pre14_sales",
        "pre14_transaction_count",
        "pre14_quantity",
        *HOURLY_FEATURES,
        *category_columns,
    ]
    daily_data[input_columns] = daily_data[input_columns].fillna(0)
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

    store_count = daily_data["store_id"].nunique()
    if not daily_data.groupby("date")["store_id"].nunique().eq(store_count).all():
        raise ValueError("일부 날짜에 매장별 거래 데이터가 누락되어 있습니다.")
    for store_id, store_data in daily_data.groupby("store_id"):
        expected_dates = pd.date_range(
            store_data["date"].min(),
            store_data["date"].max(),
            freq="D",
        )
        actual_dates = pd.DatetimeIndex(store_data["date"].sort_values())
        if not actual_dates.equals(expected_dates):
            raise ValueError(
                f"매장 {store_id}의 일일 이력에 날짜 누락이 있어 과거 특성을 만들 수 없습니다."
            )

    return daily_data.sort_values(["store_id", "date"]).reset_index(drop=True)


def create_features(
    data: pd.DataFrame,
    start_date: pd.Timestamp,
    category_names: list[str],
) -> pd.DataFrame:
    """당일 14시 이전 거래와 예측일 이전의 완결된 매출만 특성으로 만듭니다."""
    data = data.sort_values(["store_id", "date"]).reset_index(drop=True)
    dates = data["date"]
    store_sales = data.groupby("store_id", sort=False)[TARGET_COLUMN]
    pre14_share = data["pre14_sales"] / data[TARGET_COLUMN]
    store_pre14_share = pre14_share.groupby(data["store_id"], sort=False)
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
    hourly_features = HOURLY_FEATURES
    category_features = category_feature_columns(category_names)
    features[hourly_features] = data[hourly_features]
    features[category_features] = data[category_features]
    features["store_weekday"] = (
        features["store_id"] + "_" + features["day_of_week"]
    )
    return features[
        CATEGORICAL_FEATURES
        + BASE_NUMERIC_FEATURES
        + hourly_features
        + category_features
    ]


def aggregate_current_day(
    transactions: pd.DataFrame,
    prediction_date: pd.Timestamp,
    store_id: int,
    category_names: list[str],
) -> dict[str, float]:
    """선택 날짜·매장의 당일 거래 중 14시 이전 값만 집계합니다."""
    selected_rows = transactions.loc[
        transactions["transaction_date"].eq(prediction_date)
        & transactions["store_id"].eq(store_id)
    ]
    if selected_rows.empty:
        raise ValueError("거래 파일에서 입력한 날짜와 매장의 거래를 찾을 수 없습니다.")

    early_rows = selected_rows.loc[
        selected_rows["transaction_hour"].lt(TIME_CUTOFF_HOUR)
    ]
    category_map = category_feature_map(category_names)
    category_columns = category_feature_columns(category_names)
    category_values = {
        column: 0.0 for column in category_columns
    }
    if not early_rows.empty:
        category_values = {column: 0.0 for column in category_columns}
        mapped_categories = early_rows["product_category"].map(category_map).fillna(
            "pre14_category_other_sales"
        )
        for feature_name, amount in early_rows.assign(
            _category_feature=mapped_categories
        ).groupby("_category_feature")["_transaction_amount"].sum().items():
            category_values[feature_name] = float(amount)

    hourly_values = {column: 0.0 for column in HOURLY_FEATURES}
    if not early_rows.empty:
        hourly_totals = early_rows.groupby("transaction_hour")[
            "_transaction_amount"
        ].sum()
        for hour, amount in hourly_totals.items():
            hourly_values[HOURLY_FEATURES[int(hour)]] = float(amount)

    pre14_sales = float(early_rows["_transaction_amount"].sum())
    transaction_count = int(len(early_rows))
    quantity = float(early_rows["transaction_qty"].sum())
    return {
        "pre14_sales": pre14_sales,
        "pre14_transaction_count": float(transaction_count),
        "pre14_quantity": quantity,
        "pre14_average_ticket": (
            pre14_sales / transaction_count if transaction_count else 0.0
        ),
        "pre14_average_quantity": (
            quantity / transaction_count if transaction_count else 0.0
        ),
        **hourly_values,
        **category_values,
    }


def build_prediction_features(
    history_data: pd.DataFrame,
    current_day_transactions: pd.DataFrame,
    prediction_date: pd.Timestamp,
    store_id: int,
    category_names: list[str],
    start_date: pd.Timestamp,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, float]:
    """현재 누적 입력과 과거 이력으로 단일 매장 예측 행을 만듭니다."""
    current_features = aggregate_current_day(
        current_day_transactions,
        prediction_date,
        store_id,
        category_names,
    )
    prediction_row = {
        "date": prediction_date,
        "store_id": store_id,
        TARGET_COLUMN: np.nan,
        **current_features,
    }
    combined_data = pd.concat(
        [history_data, pd.DataFrame([prediction_row])],
        ignore_index=True,
    ).sort_values(["store_id", "date"]).reset_index(drop=True)
    all_features = create_features(
        combined_data,
        start_date,
        category_names,
    )
    row_mask = (
        combined_data["date"].eq(prediction_date)
        & combined_data["store_id"].eq(store_id)
    )
    prediction_features = all_features.loc[row_mask, feature_columns].reset_index(
        drop=True
    )
    if prediction_features.empty:
        raise ValueError("해당 날짜와 매장에 대한 예측 특성을 만들 수 없습니다.")
    missing_features = prediction_features.columns[
        prediction_features.isna().any()
    ].tolist()
    if missing_features:
        raise ValueError(
            "예측에 필요한 과거 매출 이력이 부족합니다. "
            "선택한 매장의 완결된 일일 매출 데이터가 최소 14일 필요합니다."
        )
    return prediction_features, float(current_features["pre14_sales"])
