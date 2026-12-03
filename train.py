import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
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


def score_non_negative_r2(estimator, features, actual_values):
    """RandomizedSearchCV에서도 음수 예측을 보정한 R²를 계산합니다."""
    predicted_values = np.maximum(estimator.predict(features), 0)
    return r2_score(actual_values, predicted_values)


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
        "Random Forest": RandomForestRegressor(random_state=0, n_jobs=1),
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

    # 기존 기본 Random Forest의 평균 교차검증 R²를 이후 비교에 사용합니다.
    baseline_rf_r2 = float(
        results.loc[
            results["Model"] == "Random Forest", "Mean CV R2"
        ].iloc[0]
    )

    # 파이프라인의 실제 단계 이름인 regressor를 사용해 탐색 범위를 지정합니다.
    parameter_distributions = {
        "regressor__n_estimators": [100, 200, 300],
        "regressor__max_depth": [10, 15, 20, None],
        "regressor__min_samples_split": [2, 5, 10],
        "regressor__min_samples_leaf": [1, 2, 4],
        "regressor__max_features": [1.0, "sqrt", 0.7],
    }
    search_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(random_state=0, n_jobs=1),
            ),
        ]
    )

    # 기존과 동일한 5개 교차검증 fold와 음수 보정 R²를 사용해 탐색합니다.
    # 모델 안쪽은 단일 작업으로 두고, 탐색 작업만 최대 4개 병렬로 실행합니다.
    search = RandomizedSearchCV(
        estimator=search_pipeline,
        param_distributions=parameter_distributions,
        n_iter=15,
        cv=cross_validation,
        scoring=score_non_negative_r2,
        random_state=0,
        n_jobs=4,
        refit=True,
    )
    search.fit(X_train, y_train)
    tuned_rf_r2 = float(search.best_score_)

    print("\nRandom Forest 하이퍼파라미터 탐색 결과:")
    print("최적 파라미터:", search.best_params_)
    print(f"최적 교차검증 R²: {tuned_rf_r2:.4f}")
    print(f"기본 Random Forest 교차검증 R²: {baseline_rf_r2:.4f}")

    # 튜닝 점수가 더 낮으면 기존 기본 Random Forest를 선택합니다.
    if tuned_rf_r2 >= baseline_rf_r2:
        final_model = search.best_estimator_
        selected_model_name = "Tuned Random Forest"
    else:
        final_model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", models["Random Forest"]),
            ]
        )
        final_model.fit(X_train, y_train)
        selected_model_name = "Baseline Random Forest"
    print("최종 선택 모델:", selected_model_name)

    # 최종 모델을 고른 뒤에만 보관해 둔 테스트 데이터로 성능을 평가합니다.
    test_predictions = np.maximum(final_model.predict(X_test), 0)
    test_r2 = r2_score(y_test, test_predictions)
    test_mae = mean_absolute_error(y_test, test_predictions)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
    print("\n최종 테스트 성능 (음수 예측은 0으로 보정):")
    print(f"R²:   {test_r2:.4f}")
    print(f"MAE:  {test_mae:.4f}")
    print(f"RMSE: {test_rmse:.4f}")
    print(f"학습 데이터 개수: {len(X_train)}")
    print(f"테스트 데이터 개수: {len(X_test)}")

    # 실제 대여량과 예측 대여량의 관계를 y=x 기준선과 함께 그립니다.
    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, test_predictions, alpha=0.5)
    plot_min = min(float(y_test.min()), float(test_predictions.min()))
    plot_max = max(float(y_test.max()), float(test_predictions.max()))
    plt.plot(
        [plot_min, plot_max],
        [plot_min, plot_max],
        color="red",
        linestyle="--",
        label="Perfect Prediction (y=x)",
    )
    plt.title("Actual vs. Predicted Bike Rentals")
    plt.xlabel("Actual Rented Bike Count")
    plt.ylabel("Predicted Rented Bike Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "actual_vs_predicted.png")
    plt.close()

    # 지표를 일반 파이썬 숫자로 바꿔 JSON으로 저장합니다.
    final_metrics = {
        "baseline_random_forest_cv_r2": baseline_rf_r2,
        "tuned_random_forest_cv_r2": tuned_rf_r2,
        "tuned_random_forest_best_parameters": search.best_params_,
        "selected_model": selected_model_name,
        "final_test_metrics": {
            "r2": float(test_r2),
            "mae": float(test_mae),
            "rmse": float(test_rmse),
        },
        "data_counts": {
            "train": int(len(X_train)),
            "test": int(len(X_test)),
        },
    }
    with (PROJECT_DIR / "final_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(final_metrics, file, ensure_ascii=False, indent=2)

    # 앱에서 입력값을 만들 때 필요한 이름, 자료형, 범주, 학습 범위를 저장합니다.
    model_metadata = {
        "input_features": feature_columns,
        "data_types": {
            column: str(X_train[column].dtype) for column in feature_columns
        },
        "categorical_values": {
            column: sorted(X_train[column].dropna().unique().tolist())
            for column in categorical_features
        },
        "numeric_training_ranges": {
            column: {
                "min": float(X_train[column].min()),
                "max": float(X_train[column].max()),
            }
            for column in numeric_features
        },
    }
    with (PROJECT_DIR / "model_metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(model_metadata, file, ensure_ascii=False, indent=2)

    # 표준 sklearn Pipeline만 저장하므로 app.py에서 그대로 불러올 수 있습니다.
    joblib.dump(final_model, PROJECT_DIR / "model.joblib")

    print(f"\n최종 지표 저장: {PROJECT_DIR / 'final_metrics.json'}")
    print(f"앱 입력 메타데이터 저장: {PROJECT_DIR / 'model_metadata.json'}")
    print(f"최종 Pipeline 저장: {PROJECT_DIR / 'model.joblib'}")
    print(f"실제값-예측값 그래프 저장: {CHARTS_DIR / 'actual_vs_predicted.png'}")
    print(
        "\n한계: 이번 평가는 과거 데이터의 무작위 분할 평가이며, "
        "미래 수요 예측 성능을 직접 보장하지 않습니다."
    )


if __name__ == "__main__":
    main()