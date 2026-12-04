from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from train_model import create_features


def load_resources() -> tuple[pd.DataFrame, dict[str, Any]]:
    """매출 데이터와 저장된 모델을 불러오고 기본 유효성을 확인합니다."""
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "daily_sales.csv"
    model_path = project_dir / "models" / "sales_model.joblib"

    data = pd.read_csv(data_path)
    required_columns = {"date", "store_id", "daily_sales"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"매출 데이터에 필요한 열이 없습니다: {', '.join(sorted(missing_columns))}")

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["daily_sales"] = pd.to_numeric(data["daily_sales"], errors="coerce")
    if data[list(required_columns)].isna().any().any():
        raise ValueError("매출 데이터의 날짜, 매장 또는 매출액에 결측값이 있습니다.")
    if data.duplicated(["date", "store_id"]).any():
        raise ValueError("날짜와 매장 조합이 중복된 매출 데이터가 있습니다.")

    data = data.sort_values(["date", "store_id"]).reset_index(drop=True)
    artifact = joblib.load(model_path)
    if "model" not in artifact or "feature_columns" not in artifact:
        raise ValueError("저장된 모델 파일에 예측 모델 또는 특성 정보가 없습니다.")
    return data, artifact


def predict_daily_sales(
    data: pd.DataFrame,
    artifact: dict[str, Any],
    prediction_date: pd.Timestamp,
    store_id: int,
) -> float:
    """예측일 이전의 매출만으로 해당 매장의 일일 매출을 예측합니다."""
    available_stores = set(data["store_id"].astype(int).unique())
    if store_id not in available_stores:
        store_list = ", ".join(str(store) for store in sorted(available_stores))
        raise ValueError(f"매장 번호 {store_id}를 찾을 수 없습니다. 사용 가능한 매장: {store_list}")

    latest_date = data["date"].max()
    if prediction_date > latest_date + pd.Timedelta(days=1):
        next_date = (latest_date + pd.Timedelta(days=1)).date()
        raise ValueError(
            f"현재 실제 매출 데이터는 {latest_date.date()}까지 있습니다. "
            f"다음 날인 {next_date} 예측까지만 가능합니다. "
            "그 이후 날짜는 사이 날짜의 실제 매출 데이터가 필요합니다."
        )

    # 예측일 당일과 이후의 실제 매출은 특성 생성에 포함하지 않습니다.
    history = data.loc[data["date"] < prediction_date]
    prediction_row = pd.DataFrame(
        {
            "date": [prediction_date],
            "store_id": [store_id],
            "daily_sales": [float("nan")],
        }
    )
    feature_input = (
        pd.concat([history, prediction_row], ignore_index=True)
        .sort_values(["date", "store_id"])
        .reset_index(drop=True)
    )
    all_features = create_features(feature_input, artifact["start_date"])
    row_mask = (feature_input["date"] == prediction_date) & (
        feature_input["store_id"] == store_id
    )
    feature_columns = artifact["feature_columns"]
    prediction_features = all_features.loc[row_mask, feature_columns]

    if prediction_features.empty:
        raise ValueError("입력한 날짜와 매장에 해당하는 예측 특성을 만들 수 없습니다.")
    missing_features = prediction_features.columns[
        prediction_features.isna().any()
    ].tolist()
    if missing_features:
        required_history = max(
            (
                int("".join(character for character in name if character.isdigit()))
                for name in missing_features
                if name.startswith(("sales_lag_", "sales_rolling_mean_"))
            ),
            default=1,
        )
        raise ValueError(
            f"예측에 필요한 과거 매출 데이터가 부족합니다. "
            f"이 모델은 최소 {required_history}일의 매장별 이력이 필요합니다. "
            "과거 데이터가 충분한 날짜를 입력하거나 매출 데이터를 보완해 주세요."
        )

    model = artifact["model"]
    return float(model.predict(prediction_features)[0])


def read_prediction_date() -> pd.Timestamp:
    """ISO 날짜를 입력받고 형식이 맞지 않으면 다시 요청합니다."""
    while True:
        date_text = input("예측할 날짜를 입력하세요 (YYYY-MM-DD): ").strip()
        try:
            parsed_date = datetime.strptime(date_text, "%Y-%m-%d")
        except ValueError:
            print("날짜 형식이 올바르지 않습니다. 예: 2023-07-01")
            continue
        return pd.Timestamp(parsed_date.date())


def read_store_id(available_stores: set[int]) -> int:
    """사용 가능한 매장 번호를 입력받습니다."""
    store_list = ", ".join(str(store) for store in sorted(available_stores))
    while True:
        store_text = input(f"매장 번호를 입력하세요 ({store_list}): ").strip()
        try:
            store_id = int(store_text)
        except ValueError:
            print("매장 번호는 정수로 입력해 주세요.")
            continue
        if store_id not in available_stores:
            print(f"존재하지 않는 매장 번호입니다. 사용 가능한 매장: {store_list}")
            continue
        return store_id


def main() -> None:
    data, artifact = load_resources()
    print("카페 일일 매출 예측 서비스")
    print(f"학습된 모델: {artifact['model_name']}")
    prediction_date = read_prediction_date()
    available_stores = set(data["store_id"].astype(int).unique())
    store_id = read_store_id(available_stores)

    try:
        prediction = predict_daily_sales(data, artifact, prediction_date, store_id)
    except ValueError as error:
        print(f"\n예측할 수 없습니다: {error}")
        return

    print(
        f"\n{prediction_date.date()} 매장 {store_id}의 "
        f"예상 일일 매출액: ${prediction:,.2f} USD"
    )


if __name__ == "__main__":
    main()
