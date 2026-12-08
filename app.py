from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from afternoon_sales_features import (
    aggregate_daily_data,
    build_prediction_features,
    read_transactions,
)


MODEL_FILENAME = "afternoon_sales_model.joblib"
REQUIRED_ARTIFACT_KEYS = {
    "artifact_version",
    "model",
    "model_name",
    "target_mode",
    "feature_columns",
    "category_names",
    "cutoff_hour",
    "start_date",
    "history_end_date",
}


def load_resources() -> tuple[pd.DataFrame, dict[str, Any]]:
    """과거 거래 이력과 새 잔여 매출 모델을 불러와 일치 여부를 확인합니다."""
    project_dir = Path(__file__).resolve().parent
    workbook_path = project_dir / "data" / "Coffee Shop Sales.xlsx"
    model_path = project_dir / "models" / MODEL_FILENAME

    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or not REQUIRED_ARTIFACT_KEYS.issubset(artifact):
        raise ValueError("저장된 잔여 매출 모델에 필수 메타데이터가 없습니다.")
    if artifact["artifact_version"] != 1 or artifact["target_mode"] != "remaining_sales":
        raise ValueError("지원하지 않는 모델 버전 또는 예측 대상입니다.")
    if artifact["cutoff_hour"] != 14:
        raise ValueError("저장된 모델의 예측 기준 시각이 14시가 아닙니다.")

    history_transactions = read_transactions(workbook_path)
    history_end_date = pd.Timestamp(
        history_transactions["transaction_date"].max()
    )
    if history_end_date != pd.Timestamp(artifact["history_end_date"]):
        raise ValueError(
            "원본 이력의 마지막 날짜가 모델 학습 당시와 다릅니다. "
            "먼저 train_model.py를 실행해 모델을 다시 학습해 주세요."
        )
    history_data = aggregate_daily_data(
        history_transactions,
        artifact["category_names"],
    )
    return history_data, artifact


def predict_daily_sales(
    history_data: pd.DataFrame,
    artifact: dict[str, Any],
    prediction_date: pd.Timestamp,
    store_id: int,
    current_day_file: Path,
) -> tuple[float, float, float]:
    """14시 누적 매출에 예측한 잔여 매출을 더해 당일 전체 매출을 계산합니다."""
    available_stores = set(history_data["store_id"].astype(int).unique())
    if store_id not in available_stores:
        store_list = ", ".join(str(store) for store in sorted(available_stores))
        raise ValueError(
            f"매장 번호 {store_id}를 찾을 수 없습니다. 사용 가능한 매장: {store_list}"
        )

    latest_date = pd.Timestamp(history_data["date"].max())
    expected_date = latest_date + pd.Timedelta(days=1)
    if prediction_date != expected_date:
        raise ValueError(
            f"과거 완결 매출은 {latest_date.date()}까지 있습니다. "
            f"오늘 입력할 날짜는 바로 다음 날인 {expected_date.date()}이어야 합니다."
        )

    current_day_transactions = read_transactions(current_day_file)
    prediction_features, observed_pre14_sales = build_prediction_features(
        history_data=history_data,
        current_day_transactions=current_day_transactions,
        prediction_date=prediction_date,
        store_id=store_id,
        category_names=artifact["category_names"],
        start_date=pd.Timestamp(artifact["start_date"]),
        feature_columns=artifact["feature_columns"],
    )
    remaining_sales = float(artifact["model"].predict(prediction_features)[0])
    remaining_sales = max(remaining_sales, 0.0)
    total_sales = observed_pre14_sales + remaining_sales
    return total_sales, observed_pre14_sales, remaining_sales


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


def read_transaction_file_path(project_dir: Path) -> Path:
    """당일 거래 파일 경로를 입력받고 지원 형식과 파일 존재 여부를 확인합니다."""
    while True:
        file_text = input(
            "14시 이전 거래가 포함된 당일 CSV/XLSX 파일 경로를 입력하세요: "
        ).strip()
        if not file_text:
            print("거래 파일 경로를 입력해 주세요.")
            continue

        file_path = Path(file_text).expanduser()
        if not file_path.is_absolute():
            file_path = project_dir / file_path
        if file_path.suffix.lower() not in {".csv", ".xlsx"}:
            print("거래 파일은 CSV 또는 Excel(.xlsx) 형식이어야 합니다.")
            continue
        if not file_path.is_file():
            print(f"파일을 찾을 수 없습니다: {file_path}")
            continue
        return file_path


def main() -> None:
    history_data, artifact = load_resources()
    project_dir = Path(__file__).resolve().parent
    print("카페 14시 기준 당일 매출 예측 서비스")
    print(f"학습된 모델: {artifact['model_name']} (잔여 매출 예측)")
    print(f"과거 매출 기준일: {history_data['date'].max().date()}")
    print("당일 거래 파일은 14:00 이후 거래를 입력 특성에서 자동 제외합니다.")
    print(
        "필수 열: transaction_date, transaction_time, transaction_qty, "
        "store_id, unit_price, product_category"
    )

    prediction_date = read_prediction_date()
    available_stores = set(history_data["store_id"].astype(int).unique())
    store_id = read_store_id(available_stores)
    current_day_file = read_transaction_file_path(project_dir)

    try:
        total_sales, observed_sales, remaining_sales = predict_daily_sales(
            history_data,
            artifact,
            prediction_date,
            store_id,
            current_day_file,
        )
    except (OSError, ValueError) as error:
        print(f"\n예측할 수 없습니다: {error}")
        return

    print(f"\n14시 이전 실제 누적 매출: ${observed_sales:,.2f} USD")
    print(f"14시 이후 예상 잔여 매출: ${remaining_sales:,.2f} USD")
    print(f"{prediction_date.date()} 매장 {store_id} 예상 전체 매출: ${total_sales:,.2f} USD")


if __name__ == "__main__":
    main()
