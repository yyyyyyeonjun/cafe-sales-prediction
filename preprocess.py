from pathlib import Path

import pandas as pd


def preprocess_sales() -> None:
    """거래 데이터를 매장별 일일 매출로 집계해 CSV 파일로 저장합니다."""
    project_dir = Path(__file__).resolve().parent
    input_path = project_dir / "data" / "Coffee Shop Sales.xlsx"
    output_path = project_dir / "data" / "daily_sales.csv"

    df = pd.read_excel(input_path)

    # 결측값과 완전히 동일한 행의 개수를 확인합니다.
    missing_by_column = df.isna().sum()
    duplicate_count = int(df.duplicated().sum())
    print("열별 결측값 개수:")
    print(missing_by_column.to_string())
    print(f"\n완전 중복 행 개수: {duplicate_count}")

    required_columns = [
        "transaction_date",
        "store_id",
        "transaction_qty",
        "unit_price",
    ]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"필수 열이 없습니다: {', '.join(missing_columns)}")

    # 집계에 필요한 값이 비어 있으면 데이터가 조용히 누락되지 않도록 중단합니다.
    if df[required_columns].isna().any().any():
        raise ValueError("날짜, 매장, 수량 또는 단가에 결측값이 있어 집계를 중단합니다.")

    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"], errors="coerce"
    ).dt.normalize()
    if df["transaction_date"].isna().any():
        raise ValueError("날짜로 변환할 수 없는 값이 있어 집계를 중단합니다.")

    # 거래별 매출액을 계산한 뒤 날짜와 매장 단위로 합산합니다.
    df["sales_amount"] = df["transaction_qty"] * df["unit_price"]
    daily_sales = (
        df.groupby(["transaction_date", "store_id"], as_index=False)["sales_amount"]
        .sum()
        .rename(columns={"transaction_date": "date", "sales_amount": "daily_sales"})
        .sort_values(["date", "store_id"])
    )

    daily_sales.to_csv(output_path, index=False)
    print(f"\n일별 매출 데이터 저장 완료: {output_path}")
    print(f"집계 행 개수: {len(daily_sales)}")


if __name__ == "__main__":
    preprocess_sales()
