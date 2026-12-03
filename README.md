# PEDAL

## Predict Your Ride.

서울시 공유 자전거 이용량과 날씨 정보를 활용해 시간당 수요를 예측하고, 시간대 및 날씨 조건별 예측 결과를 비교하는 Python CLI 프로젝트입니다.

## 1. 프로젝트 소개 및 개발 목적

PEDAL은 데이터과학과 인공지능을 배우는 대학 1학년 개인 프로젝트입니다. 공개된 서울시 공유 자전거 데이터를 탐색하고 회귀 모델을 학습해, 과거 데이터에서 관찰된 이용 패턴을 터미널에서 확인할 수 있도록 만들었습니다.

프로젝트의 목적은 데이터 전처리, 회귀 모델 비교와 평가, 입력 검증, 저장된 모델을 사용하는 간단한 CLI 서비스까지의 흐름을 직접 구현하고 이해하는 것입니다. 현재 서비스는 실시간 대여 정보나 대여소별 재고를 조회하지 않습니다.

## 2. 공개 데이터셋, 출처, 라이선스 및 전처리

### 데이터 출처와 이용 조건

- 데이터셋: [Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)
- 원본 출처: [UCI Machine Learning Repository 공식 페이지](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)
- 제작자: Sathishkumar Veerappampalayam Easwaramoorthy (UCI 페이지에 기재된 제작자)
- 데이터 인용: Easwaramoorthy, S. (2020). *Seoul Bike Sharing Demand* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5F62R](https://doi.org/10.24432/C5F62R)
- 라이선스: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

이 프로젝트는 원본 [SeoulBikeData.csv](SeoulBikeData.csv)를 수정하지 않습니다. 데이터셋을 재사용하거나 배포할 때는 위 출처와 제작자를 표시하고 CC BY 4.0 조건을 따라야 합니다.

### 데이터와 전처리

UCI 자료는 시간별 자전거 대여량, 날짜, 날씨 및 공휴일 정보를 포함합니다. 프로젝트의 CSV에는 **8,760행, 14열**이 있으며 날짜 범위는 **2017-12-01~2018-11-30**입니다. 탐색 시 Functioning Day가 `Yes`인 정상 운영 행은 8,465건, `No`인 행은 295건으로 확인했습니다.

`train.py`의 전처리 흐름은 다음과 같습니다.

1. CSV를 `encoding="latin1"`로 읽고 `Functioning Day == "Yes"`인 행만 사용합니다.
2. `Date`를 `%d/%m/%Y` 형식으로 날짜로 변환하고 `Weekday`를 생성합니다. `Date` 자체는 모델 입력에서 제외합니다.
3. 결측치와 완전 중복 행을 확인합니다. 현재 데이터에서는 결측치와 완전 중복 행이 없어 제거된 행이 없습니다.
4. 다음 9개 입력 변수로 `Rented Bike Count`를 예측합니다.
   - 수치형: `Hour`, `Temperature(°C)`, `Humidity(%)`, `Wind speed (m/s)`, `Rainfall(mm)`, `Snowfall (cm)`
   - 범주형: `Seasons`, `Holiday`, `Weekday`
5. 범주형 변수는 `OneHotEncoder(handle_unknown="ignore")`로 변환하며, `ColumnTransformer`와 `Pipeline`으로 전처리와 모델을 묶습니다.

| 입력 변수 | 학습 자료형 | 범주 또는 학습 데이터 범위 |
|---|---|---|
| `Hour` | int64 | 0~23 |
| `Temperature(°C)` | float64 | -17.5~39.4°C |
| `Humidity(%)` | int64 | 0~98% |
| `Wind speed (m/s)` | float64 | 0~7.4m/s |
| `Rainfall(mm)` | float64 | 0~35mm |
| `Snowfall (cm)` | float64 | 0~8.8cm |
| `Seasons` | str | Spring, Summer, Autumn, Winter |
| `Holiday` | str | Holiday, No Holiday |
| `Weekday` | str | Monday~Sunday |

### 탐색 시각화

![정상 운영일의 시간대별 평균 대여량](charts/hourly_average_rentals.png)

![계절별 평균 대여량](charts/seasonal_average_rentals.png)

![기온과 대여량의 관계](charts/temperature_vs_rentals.png)

![강수 여부별 평균 대여량](charts/rainfall_average_rentals.png)

## 3. 머신러닝 알고리즘 및 성능 비교

데이터를 학습용 80%, 테스트용 20%로 `train_test_split(test_size=0.2, random_state=0)`에 따라 나누었습니다. 학습 데이터 내부에서 `KFold(n_splits=5, shuffle=True, random_state=0)` 교차검증으로 네 회귀 모델을 비교했습니다. 비교 지표는 fold별 R², MAE, RMSE의 평균입니다. 대여량 예측이 음수인 경우 평가 전에 0으로 보정했습니다.

| 모델 | 평균 교차검증 R² | 평균 교차검증 MAE | 평균 교차검증 RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.5544 | 316.3320 | 431.0989 |
| Decision Tree | 0.8411 | 149.5783 | 256.4074 |
| Random Forest | **0.9118** | **113.3636** | **191.1242** |
| Gradient Boosting | 0.8580 | 160.0837 | 243.2901 |

R²는 회귀 성능 지표이며 **예측 성공 확률이나 정확도가 아닙니다**. 전체 교차검증 결과는 [model_comparison.csv](model_comparison.csv)에 저장되어 있습니다.

![회귀 모델별 평균 교차검증 R²](charts/model_comparison.png)

## 4. 하이퍼파라미터 튜닝과 최종 모델 성능

교차검증에서 가장 높은 R²를 보인 Random Forest에 `RandomizedSearchCV`를 적용했습니다. 학습 데이터 안에서 5-fold 교차검증으로 15회 조합을 탐색했으며, 테스트 데이터는 최종 후보를 정한 뒤 한 번만 평가했습니다.

- 탐색한 항목: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`
- 최적 파라미터:
  - `n_estimators=100`
  - `max_depth=20`
  - `min_samples_split=5`
  - `min_samples_leaf=1`
  - `max_features=0.7`
- 기본 Random Forest 평균 CV R²: 0.9117877
- 튜닝 Random Forest 평균 CV R²: 0.9117911
- 선택 모델: **Tuned Random Forest**

튜닝 CV 점수는 기본 모델보다 약 0.0000034 높았습니다. 최종 테스트 결과는 다음과 같습니다.

| 지표 | 테스트 데이터 결과 |
|---|---:|
| R² | 0.8946 |
| MAE | 119.7039대 |
| RMSE | 203.5672대 |
| 학습 데이터 | 6,772건 |
| 테스트 데이터 | 1,693건 |

테스트 R²는 무작위 분할한 테스트 표본에 대한 회귀 평가 결과이지, 미래 예측의 성공 확률이 아닙니다. 상세 결과와 파라미터는 [final_metrics.json](final_metrics.json)에 있습니다.

![테스트 데이터 실제 대여량과 예측 대여량](charts/actual_vs_predicted.png)

## 5. 서비스 세부 기능

서비스는 `python app.py`로 실행하는 한국어 터미널 CLI입니다. 예측 결과는 음수를 0으로 보정하고 정수 대여 건수로 표시합니다.

1. **시간당 자전거 이용량 예측**
   날짜, 시간, 날씨, 공휴일 여부를 입력받아 해당 조건의 예상 대여량을 표시합니다. 날짜에서 요일과 계절을 계산합니다.
2. **시간대별 수요 비교**
   날짜와 날씨 조건을 한 번 입력받아 0시부터 23시까지의 예측을 시간순으로 보여줍니다. 정규화 가로 막대그래프, 상·하위 시간대 3개, 24시간 합계 및 시간당 평균을 출력합니다. 이 기능은 하루 동안 날씨가 일정하다고 가정합니다.
3. **날씨 변화에 따른 수요 분석**
   날짜, 시간, 공휴일 여부는 고정하고 기준 날씨 A와 비교 날씨 B의 예측을 나란히 표시합니다. B-A 차이와 변화율을 계산합니다. 두 예측의 비교는 모델 결과이며 실제 인과관계를 증명하지 않습니다.

모든 기능은 과거 데이터 기반의 정상 운영 시 수요를 추정합니다. 현재 실제 수요, 미래 수요 또는 개별 대여소의 자전거 재고를 보장하지 않습니다.

## 6. 프로젝트 파일 구조

```text
PEDAL/
├── README.md
├── SeoulBikeData.csv
├── explore.py
├── train.py
├── app.py
├── requirements.txt
├── model.joblib
├── model_comparison.csv
├── final_metrics.json
├── model_metadata.json
└── charts/
    ├── hourly_average_rentals.png
    ├── seasonal_average_rentals.png
    ├── temperature_vs_rentals.png
    ├── rainfall_average_rentals.png
    ├── model_comparison.png
    └── actual_vs_predicted.png
```

- `explore.py`: 데이터 요약을 출력하고 탐색 그래프를 생성합니다.
- `train.py`: 전처리, 네 모델 교차검증, Random Forest 튜닝, 최종 평가를 수행합니다.
- `app.py`: 저장된 Pipeline으로 세 가지 CLI 기능을 제공합니다.
- `model.joblib`: 전처리기와 최종 회귀 모델이 포함된 Pipeline입니다.
- `model_metadata.json`: 앱 입력 변수명, 자료형, 범주 및 학습 범위를 기록합니다.
- `model_comparison.csv`, `final_metrics.json`: 모델 비교와 최종 평가 결과입니다.
- `charts/`: 탐색 및 평가 그래프입니다.

## 7. macOS와 Windows에서 설치 및 실행

권장 Python 버전은 **3.13**입니다. 터미널 또는 명령 프롬프트에서 프로젝트 폴더로 이동한 뒤 운영체제에 맞는 명령을 사용합니다.

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

현재 저장된 모델을 그대로 이용할 때는 `app.py`를 실행하면 됩니다. 데이터 탐색 그래프를 다시 만들려면 `python explore.py`를 실행합니다. 모델을 다시 학습하면 아래 8절의 명령을 사용합니다.

## 8. 모델 재학습 방법

가상환경을 활성화하고 프로젝트 루트에서 다음 명령을 실행합니다.

```bash
python train.py
```

Windows에서도 활성화된 가상환경에서 같은 명령을 사용할 수 있습니다. 스크립트는 `SeoulBikeData.csv`를 다시 읽고 네 모델 비교, Random Forest 하이퍼파라미터 탐색 및 테스트 평가를 수행합니다. 실행 결과로 `model.joblib`, `model_metadata.json`, `final_metrics.json`, `model_comparison.csv`, `charts/model_comparison.png`, `charts/actual_vs_predicted.png`를 다시 저장합니다. 따라서 기존 결과를 보존하려면 실행 전에 파일을 별도로 보관하세요.

## 9. 프로젝트 한계 및 개선 방향

- 평가는 2017~2018년 데이터에서 무작위로 나눈 학습·테스트 표본을 사용했습니다. 시간 순서에 따른 미래 구간 평가가 아니므로 실제 미래 수요 성능을 직접 보장하지 않습니다.
- 입력 데이터는 과거 시간별 도시 단위 기록이며, 현재 날씨나 실시간 대여 현황을 연결하지 않습니다.
- 서비스에는 대여소별 위치·재고 정보가 없어 개별 대여소의 수요나 자전거 가용성을 안내하지 않습니다.
- 날씨 시나리오 비교는 모델 예측값 비교일 뿐, 날씨가 대여량 변화를 일으켰다는 인과관계의 증거가 아닙니다.
- 향후 개선 방향으로 시간 순서를 고려한 검증, 최신 데이터와 날씨 예보 연동, 대여소별 위치·재고 정보 활용, 운영 환경에서의 성능 모니터링을 고려할 수 있습니다. 이 항목들은 현재 구현된 기능이 아닙니다.

## 10. 참고문헌 및 GitHub Copilot 활용 과정

### 참고문헌

1. Easwaramoorthy, S. (2020). *Seoul Bike Sharing Demand* [Dataset]. UCI Machine Learning Repository. [공식 데이터셋 페이지](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand). DOI: [10.24432/C5F62R](https://doi.org/10.24432/C5F62R). 라이선스: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
2. Sathishkumar V. E., Park, J., & Cho, Y. (2020). “Using data mining techniques for bike sharing demand prediction in metropolitan city.” *Computer Communications*. 논문 링크는 [UCI 데이터셋 페이지](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)의 Introductory Paper 항목을 참고했습니다.

### GitHub Copilot 활용

GitHub Copilot을 코드 작성과 오류 분석을 돕는 보조 도구로 활용했습니다. 데이터 탐색, 전처리·모델 비교, CLI 기능 구현 과정에서 제안된 코드를 검토하고, 현재 `.venv`에서 실행 및 입력·예측 흐름을 확인했습니다. 프로젝트의 데이터 출처, 결과 수치와 최종 변경 사항은 저장된 코드·결과 파일을 기준으로 검토했습니다.
