from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# 이 파이썬 파일이 있는 폴더를 기준으로 데이터와 그래프 경로를 정합니다.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "SeoulBikeData.csv"
CHARTS_DIR = PROJECT_DIR / "charts"


def main():
    # 원본 CSV 파일은 읽기만 하고 수정하지 않습니다.
    data = pd.read_csv(DATA_PATH, encoding="latin1")

    # 데이터의 기본 정보를 출력합니다.
    print("데이터 행과 열 개수:", data.shape)
    print("\n전체 열 이름과 자료형:")
    print(data.dtypes.to_string())

    print("\n처음 5개 행:")
    print(data.head())

    print("\n열별 결측치 개수:")
    print(data.isnull().sum().to_string())

    print("\n열별 중복 값 개수:")
    print(data.apply(lambda column: column.duplicated().sum()).to_string())
    print("\n완전히 중복된 행 개수:", data.duplicated().sum())

    print("\n수치형 변수의 기초 통계량:")
    print(data.describe().to_string())

    # Functioning Day가 Yes이면 정상 운영, No이면 운영 중단을 뜻합니다.
    functioning_counts = data["Functioning Day"].value_counts(dropna=False)
    print("\nFunctioning Day 값별 데이터 개수:")
    print(functioning_counts.to_string())
    print("정상 운영 데이터 개수:", functioning_counts.get("Yes", 0))
    print("운영 중단 데이터 개수:", functioning_counts.get("No", 0))

    # 그래프를 저장할 폴더가 없으면 새로 만듭니다.
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 정상 운영일 데이터만 골라 시간대별 평균 대여량을 계산합니다.
    operating_data = data[data["Functioning Day"] == "Yes"]
    hourly_average = (
        operating_data.groupby("Hour")["Rented Bike Count"]
        .mean()
        .reindex(range(24))
    )
    plt.figure(figsize=(10, 5))
    plt.plot(hourly_average.index, hourly_average.values, marker="o")
    plt.title("Average Bike Rentals by Hour on Operating Days")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Rented Bike Count")
    plt.xticks(range(24))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "hourly_average_rentals.png")
    plt.close()

    # 계절 순서가 일정하게 보이도록 평균 대여량을 정렬합니다.
    season_order = ["Spring", "Summer", "Autumn", "Winter"]
    seasonal_average = (
        data.groupby("Seasons")["Rented Bike Count"]
        .mean()
        .reindex(season_order)
    )
    plt.figure(figsize=(8, 5))
    plt.bar(seasonal_average.index, seasonal_average.values)
    plt.title("Average Bike Rentals by Season")
    plt.xlabel("Season")
    plt.ylabel("Average Rented Bike Count")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "seasonal_average_rentals.png")
    plt.close()

    # 각 데이터의 기온과 대여량을 점 하나로 표시합니다.
    plt.figure(figsize=(8, 5))
    plt.scatter(
        data["Temperature(°C)"],
        data["Rented Bike Count"],
        alpha=0.5,
    )
    plt.title("Temperature vs. Bike Rentals")
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Rented Bike Count")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "temperature_vs_rentals.png")
    plt.close()

    # 강수량이 0보다 크면 비가 온 날, 0이면 비가 오지 않은 날로 구분합니다.
    rain_status = data["Rainfall(mm)"].gt(0).map(
        {False: "No Rain", True: "Rain"}
    )
    rainfall_average = (
        data.groupby(rain_status)["Rented Bike Count"]
        .mean()
        .reindex(["No Rain", "Rain"])
    )
    plt.figure(figsize=(7, 5))
    plt.bar(rainfall_average.index, rainfall_average.values)
    plt.title("Average Bike Rentals by Rainfall")
    plt.xlabel("Rainfall")
    plt.ylabel("Average Rented Bike Count")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "rainfall_average_rentals.png")
    plt.close()

    print(f"\n그래프 4개를 {CHARTS_DIR} 폴더에 저장했습니다.")


if __name__ == "__main__":
    main()