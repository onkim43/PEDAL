from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


# 이 파일이 있는 폴더에서 CSV와 결과 파일을 찾고 저장합니다.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "SeoulBikeData.csv"
CHARTS_DIR = PROJECT_DIR / "charts"

# 대여량은 음수가 될 수 없으므로, 평가할 때 음수 예측을 0으로 보정합니다.
def score_non_negative_predictions(estimator, features, actual_values):
    """음수 예측을 0으로 바꾼 뒤 세 가지 회귀 성능 지표를 계산합니다."""
    predicted_values = np.maximum(estimator.predict(features), 0)
    return {
        "r2": r2_score(actual_values, predicted_values),
        "mae": mean_absolute_error(actual_values, predicted_values),
        "rmse": np.sqrt(mean_squared_error(actual_values, predicted_values)),
    }


def main():
    # latin1 인코딩으로 원본 CSV를 읽고 실제 열 이름을 확인합니다.
    data = pd.read_csv(DATA_PATH, encoding="latin1")
    print("CSV의 실제 열 이름:")
    print(data.columns.tolist())

    # 이번 분석에 사용할 열이 CSV에 모두 있는지 먼저 확인합니다.
    required_columns = [
        "Date",
        "Rented Bike Count",
        "Hour",
        "Temperature(°C)",
        "Humidity(%)",
        "Wind speed (m/s)",
        "Rainfall(mm)",
        "Snowfall (cm)",
        "Seasons",
        "Holiday",
        "Functioning Day",
    ]
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(f"CSV에서 필요한 열을 찾을 수 없습니다: {missing_columns}")

    # 자전거가 정상 운영된 날의 데이터만 학습과 평가에 사용합니다.
    data = data.loc[data["Functioning Day"] == "Yes"].copy()

    # 결측치와 완전히 같은 행이 있는지 확인하고 개수를 출력합니다.
    print("\n정상 운영 데이터의 열별 결측치 개수:")
    print(data.isna().sum().to_string())
    print("\n정상 운영 데이터의 완전히 중복된 행 개수:", data.duplicated().sum())

    # 날짜 문자열을 지정된 형식으로 날짜 자료형으로 바꿉니다.
    data["Date"] = pd.to_datetime(data["Date"], format="%d/%m/%Y")

    # 날짜에서 요일 이름을 추출해 범주형 입력 변수로 사용합니다.
    data["Weekday"] = data["Date"].dt.day_name()

    # 입력 변수와 목표 변수에 결측치가 있으면 해당 행을 제외합니다.
    numeric_features = [
        "Hour",
        "Temperature(°C)",
        "Humidity(%)",
        "Wind speed (m/s)",
        "Rainfall(mm)",
        "Snowfall (cm)",
    ]
    categorical_features = ["Seasons", "Holiday", "Weekday"]
    feature_columns = numeric_features + categorical_features
    target_column = "Rented Bike Count"
    rows_before_dropna = len(data)
    data = data.dropna(subset=feature_columns + [target_column]).copy()
    print("결측치가 있는 학습 행 제거 개수:", rows_before_dropna - len(data))

    # 완전히 중복된 행이 있으면 한 행만 남깁니다.
    duplicate_count = data.duplicated().sum()
    if duplicate_count:
        data = data.drop_duplicates().copy()
    print("중복 행 제거 개수:", duplicate_count)

    # 모델에 넣을 입력값(X)과 예측할 정답(y)을 나눕니다.
    features = data[feature_columns]
    target = data[target_column]

    # 테스트 데이터는 분리만 하고, 교차검증 및 모델 선택에는 사용하지 않습니다.
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=0,
    )
    print(f"\n학습 데이터 행 개수: {len(X_train)}")
    print("테스트 데이터는 최종 후보 선정 후 평가를 위해 따로 보관합니다.")

    # 숫자형 열은 그대로 전달하고, 범주형 열은 원-핫 인코딩합니다.
    # 이 전처리기는 각 교차검증 학습 구간에서만 학습되어 데이터 누출을 막습니다.
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    # 난수를 사용하는 모델에는 모두 random_state=0을 지정합니다.
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=0),
        "Random Forest": RandomForestRegressor(random_state=0),
        "Gradient Boosting": GradientBoostingRegressor(random_state=0),
    }

    # 학습 데이터만 섞어 5개 구간으로 나누어 교차검증합니다.
    cross_validation = KFold(n_splits=5, shuffle=True, random_state=0)
    result_rows = []

    for model_name, model in models.items():
        # 파이프라인으로 전처리와 모델 학습을 한 번에 묶습니다.
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", model),
            ]
        )

        # 각 fold의 평가에서 음수 예측을 0으로 보정해 지표를 계산합니다.
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cross_validation,
            scoring=score_non_negative_predictions,
            return_train_score=False,
        )
        result_rows.append(
            {
                "Model": model_name,
                "Mean CV R2": scores["test_r2"].mean(),
                "Mean CV MAE": scores["test_mae"].mean(),
                "Mean CV RMSE": scores["test_rmse"].mean(),
            }
        )

    # 모델별 교차검증 평균 결과를 표로 출력하고 CSV 파일로 저장합니다.
    results = pd.DataFrame(result_rows)
    print("\n모델별 5-fold 교차검증 평균 결과:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    results.to_csv(PROJECT_DIR / "model_comparison.csv", index=False)

    # 평균 R²가 가장 높은 모델을 최적 모델 후보로 선택합니다.
    best_model = results.loc[results["Mean CV R2"].idxmax()]
    print(
        "\n최적 모델 후보:",
        best_model["Model"],
        f"(평균 CV R²: {best_model['Mean CV R2']:.4f})",
    )

    # 교차검증 평균 R²를 비교하는 막대그래프를 저장합니다.
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    plt.bar(results["Model"], results["Mean CV R2"])
    plt.title("Model Comparison by Mean Cross-Validation R²")
    plt.xlabel("Model")
    plt.ylabel("Mean Cross-Validation R²")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "model_comparison.png")
    plt.close()

    print(f"\n모델 비교 결과 저장: {PROJECT_DIR / 'model_comparison.csv'}")
    print(f"모델 비교 그래프 저장: {CHARTS_DIR / 'model_comparison.png'}")


if __name__ == "__main__":
    main()