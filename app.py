import json
import math
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


# 이 파일이 있는 폴더를 기준으로 저장된 모델과 메타데이터를 찾습니다.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"
METADATA_PATH = PROJECT_DIR / "model_metadata.json"

# 학습에 사용한 열 이름과 순서를 그대로 유지합니다.
EXPECTED_FEATURES = [
    "Hour",
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Rainfall(mm)",
    "Snowfall (cm)",
    "Seasons",
    "Holiday",
    "Weekday",
]

# 비정상적인 기상 입력을 걸러내기 위한 넓은 물리적 유효 범위입니다.
# 학습 범위와는 별도로 두어, 학습 범위 밖의 유효한 값은 사용자가 선택할 수 있습니다.
PHYSICAL_LIMITS = {
    "Temperature(°C)": (-90.0, 60.0),
    "Humidity(%)": (0.0, 100.0),
    "Wind speed (m/s)": (0.0, 150.0),
    "Rainfall(mm)": (0.0, 500.0),
    "Snowfall (cm)": (0.0, 100.0),
}

DISPLAY_NAMES = {
    "Temperature(°C)": "기온",
    "Humidity(%)": "습도",
    "Wind speed (m/s)": "풍속",
    "Rainfall(mm)": "강수량",
    "Snowfall (cm)": "적설량",
}


def load_model_and_metadata():
    """저장된 Pipeline과 그 입력 규격을 읽고 서로 맞는지 확인합니다."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"저장된 모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"모델 메타데이터 파일을 찾을 수 없습니다: {METADATA_PATH}"
        )

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    model = joblib.load(MODEL_PATH)

    if not isinstance(model, Pipeline):
        raise TypeError("model.joblib에 저장된 객체가 sklearn Pipeline이 아닙니다.")
    if metadata.get("input_features") != EXPECTED_FEATURES:
        raise ValueError("메타데이터의 입력 열 이름 또는 순서가 예상과 다릅니다.")
    if not all(name in metadata.get("data_types", {}) for name in EXPECTED_FEATURES):
        raise ValueError("메타데이터에 입력 열의 자료형 정보가 없습니다.")

    return model, metadata


def convert_date_to_features(date_text, metadata):
    """날짜 문자열을 학습 때 사용한 요일과 계절 범주로 변환합니다."""
    try:
        date_value = datetime.strptime(date_text, "%Y-%m-%d")
    except ValueError as error:
        raise ValueError("날짜는 YYYY-MM-DD 형식의 유효한 날짜여야 합니다.") from error

    # strptime은 일부 한 자리 월·일도 허용하므로 입력 형식을 다시 확인합니다.
    if date_value.strftime("%Y-%m-%d") != date_text:
        raise ValueError("날짜는 YYYY-MM-DD 형식으로 입력해 주세요.")

    month = date_value.month
    if 3 <= month <= 5:
        season = "Spring"
    elif 6 <= month <= 8:
        season = "Summer"
    elif 9 <= month <= 11:
        season = "Autumn"
    else:
        season = "Winter"

    # 시스템의 언어 설정과 관계없이 학습 데이터와 같은 영어 요일 이름을 만듭니다.
    weekday_names = (
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    )
    weekday = weekday_names[date_value.weekday()]
    category_values = metadata["categorical_values"]
    if season not in category_values["Seasons"]:
        raise ValueError(f"학습된 계절 범주에 {season} 값이 없습니다.")
    if weekday not in category_values["Weekday"]:
        raise ValueError(f"학습된 요일 범주에 {weekday} 값이 없습니다.")

    return {
        "date": date_value,
        "Weekday": weekday,
        "Seasons": season,
    }


def read_date_input(metadata):
    """올바른 YYYY-MM-DD 날짜를 입력받을 때까지 다시 질문합니다."""
    while True:
        date_text = input("날짜를 입력하세요 (YYYY-MM-DD): ").strip()
        try:
            return date_text, convert_date_to_features(date_text, metadata)
        except ValueError as error:
            print(f"입력 오류: {error}")


def read_number(prompt, minimum, maximum, require_integer=False):
    """유한한 숫자이며 지정한 범위에 포함되는 입력을 받습니다."""
    while True:
        raw_value = input(prompt).strip()
        try:
            value = float(raw_value)
        except ValueError:
            print("입력 오류: 숫자로 입력해 주세요.")
            continue

        if not math.isfinite(value):
            print("입력 오류: NaN이나 무한대가 아닌 유한한 숫자를 입력해 주세요.")
            continue
        if require_integer and not value.is_integer():
            print("입력 오류: 정수로 입력해 주세요.")
            continue
        if value < minimum or value > maximum:
            print(f"입력 오류: {minimum:g}부터 {maximum:g} 사이의 값이어야 합니다.")
            continue

        if require_integer:
            return int(value)
        return value


def collect_weather_inputs(metadata, scenario_label=""):
    """기상값을 확인하고 학습 범위 밖의 값은 사용자에게 선택을 받습니다."""
    while True:
        weather_values = {}
        for column, (minimum, maximum) in PHYSICAL_LIMITS.items():
            label = DISPLAY_NAMES[column]
            integer_input = column == "Humidity(%)"
            unit = {
                "Temperature(°C)": "°C",
                "Humidity(%)": "%",
                "Wind speed (m/s)": "m/s",
                "Rainfall(mm)": "mm",
                "Snowfall (cm)": "cm",
            }[column]
            weather_values[column] = read_number(
                f"{scenario_label}{label} ({unit})을(를) 입력하세요: ",
                minimum,
                maximum,
                require_integer=integer_input,
            )

        out_of_training_range = []
        for column, value in weather_values.items():
            training_range = metadata["numeric_training_ranges"][column]
            if value < training_range["min"] or value > training_range["max"]:
                out_of_training_range.append((column, value, training_range))

        if not out_of_training_range:
            return weather_values

        print(f"\n{scenario_label}경고: 다음 입력은 학습 데이터의 범위를 벗어납니다.")
        for column, value, training_range in out_of_training_range:
            print(
                f"- {DISPLAY_NAMES[column]} {value:g}: "
                f"학습 범위 {training_range['min']:g}~{training_range['max']:g}"
            )
        print("입력값이 물리적으로 가능한 범위 안에 있으므로 계속할 수 있습니다.")

        while True:
            choice = input(
                f"{scenario_label}1. 계속 진행  2. 기상값 다시 입력: "
            ).strip()
            if choice == "1":
                return weather_values
            if choice == "2":
                break
            print("1 또는 2를 입력해 주세요.")


def collect_holiday_input(metadata):
    """학습 데이터의 범주와 일치하는 공휴일 여부를 입력받습니다."""
    holiday_categories = metadata["categorical_values"]["Holiday"]
    if "Holiday" not in holiday_categories or "No Holiday" not in holiday_categories:
        raise ValueError("메타데이터에 Holiday와 No Holiday 범주가 모두 필요합니다.")
    print("\n공휴일 여부를 선택하세요:")
    print("1. 공휴일")
    print("2. 공휴일 아님")
    while True:
        holiday_choice = input("선택 (1 또는 2): ").strip()
        if holiday_choice == "1":
            return "Holiday"
        if holiday_choice == "2":
            return "No Holiday"
        print("입력 오류: 1 또는 2를 선택해 주세요.")


def collect_user_inputs(metadata):
    """예측에 필요한 날짜, 시간, 기상 및 공휴일 입력을 모읍니다."""
    date_text, date_features = read_date_input(metadata)

    hour = read_number("시간을 입력하세요 (0~23): ", 0, 23, require_integer=True)
    weather_values = collect_weather_inputs(metadata)
    holiday = collect_holiday_input(metadata)

    # 키 이름은 train.py와 메타데이터에 기록된 열 이름을 그대로 사용합니다.
    return {
        "Hour": hour,
        **weather_values,
        "Seasons": date_features["Seasons"],
        "Holiday": holiday,
        "Weekday": date_features["Weekday"],
        "_date": date_features["date"],
    }


def collect_comparison_inputs(metadata):
    """시간대 비교를 위해 날짜와 공통 날씨 조건을 한 번씩 입력받습니다."""
    date_text, date_features = read_date_input(metadata)
    weather_values = collect_weather_inputs(metadata)
    holiday = collect_holiday_input(metadata)

    return {
        **weather_values,
        "Seasons": date_features["Seasons"],
        "Holiday": holiday,
        "Weekday": date_features["Weekday"],
        "_date": date_features["date"],
    }


def collect_scenario_context(metadata):
    """날씨 시나리오에 공통으로 적용할 날짜, 시간과 공휴일을 입력받습니다."""
    date_text, date_features = read_date_input(metadata)
    hour = read_number("시간을 입력하세요 (0~23): ", 0, 23, require_integer=True)
    holiday = collect_holiday_input(metadata)
    return {
        "Hour": hour,
        "Seasons": date_features["Seasons"],
        "Holiday": holiday,
        "Weekday": date_features["Weekday"],
        "_date": date_features["date"],
    }


def build_model_input(input_values, metadata):
    """모델 열 이름, 열 순서와 자료형에 맞춘 한 행의 DataFrame을 만듭니다."""
    columns = {}
    for column in metadata["input_features"]:
        columns[column] = pd.Series(
            [input_values[column]],
            dtype=metadata["data_types"][column],
        )
    return pd.DataFrame(columns, columns=metadata["input_features"])


def predict_rentals(model, input_values, metadata):
    """저장된 Pipeline으로 예측하고 음수를 0으로 보정해 정수로 반환합니다."""
    model_input = build_model_input(input_values, metadata)
    prediction = float(model.predict(model_input)[0])
    return int(round(max(prediction, 0.0)))


def predict_hourly_demand(model, shared_inputs, metadata):
    """같은 조건에서 시각만 바꾸어 0시부터 23시까지 예측합니다."""
    hourly_predictions = []
    for hour in range(24):
        input_values = {**shared_inputs, "Hour": hour}
        hourly_predictions.append(
            {
                "hour": hour,
                "rentals": predict_rentals(model, input_values, metadata),
            }
        )
    return hourly_predictions


def compare_weather_scenarios(
    model,
    common_inputs,
    weather_a,
    weather_b,
    metadata,
):
    """공통 조건을 유지하면서 두 날씨 시나리오의 예측과 차이를 계산합니다."""
    scenario_a_inputs = {**common_inputs, **weather_a}
    scenario_b_inputs = {**common_inputs, **weather_b}
    prediction_a = predict_rentals(model, scenario_a_inputs, metadata)
    prediction_b = predict_rentals(model, scenario_b_inputs, metadata)
    difference = prediction_b - prediction_a
    change_percent = (
        None
        if prediction_a == 0
        else difference / prediction_a * 100
    )
    return {
        "common_inputs": common_inputs,
        "weather_a": weather_a,
        "weather_b": weather_b,
        "prediction_a": prediction_a,
        "prediction_b": prediction_b,
        "difference": difference,
        "change_percent": change_percent,
    }


def rank_hourly_predictions(hourly_predictions):
    """예측값 기준 상·하위 세 시간대를 동률이면 이른 시간 순으로 정렬합니다."""
    highest_demand = sorted(
        hourly_predictions,
        key=lambda item: (-item["rentals"], item["hour"]),
    )[:3]
    lowest_demand = sorted(
        hourly_predictions,
        key=lambda item: (item["rentals"], item["hour"]),
    )[:3]
    return highest_demand, lowest_demand


def display_result(input_values, predicted_count):
    """입력 조건과 예상 대여 건수를 읽기 쉽게 출력합니다."""
    holiday_label = (
        "공휴일" if input_values["Holiday"] == "Holiday" else "공휴일 아님"
    )
    season_labels = {
        "Spring": "봄",
        "Summer": "여름",
        "Autumn": "가을",
        "Winter": "겨울",
    }
    weekday_labels = {
        "Monday": "월요일",
        "Tuesday": "화요일",
        "Wednesday": "수요일",
        "Thursday": "목요일",
        "Friday": "금요일",
        "Saturday": "토요일",
        "Sunday": "일요일",
    }

    print("\n" + "-" * 42)
    print("예측 조건")
    print(
        f"- 날짜: {input_values['_date']:%Y-%m-%d} "
        f"({weekday_labels[input_values['Weekday']]}, "
        f"{season_labels[input_values['Seasons']]})"
    )
    print(f"- 시간: {input_values['Hour']}시")
    print(f"- 기온: {input_values['Temperature(°C)']:.1f}°C")
    print(f"- 습도: {input_values['Humidity(%)']}%")
    print(f"- 풍속: {input_values['Wind speed (m/s)']:.1f}m/s")
    print(f"- 강수량: {input_values['Rainfall(mm)']:g}mm")
    print(f"- 적설량: {input_values['Snowfall (cm)']:g}cm")
    print(f"- 공휴일 여부: {holiday_label}")
    print(f"\n예상 대여 건수: {predicted_count:,}대")
    print(
        "안내: 이 결과는 2017~2018년 과거 데이터 기반의 정상 운영 시 수요 추정이며, "
        "현재 실제 대여량이나 개별 대여소의 자전거 재고를 보장하지 않습니다."
    )
    print("-" * 42)


def display_hourly_comparison(shared_inputs, hourly_predictions):
    """24시간 예측표, 정규화 막대그래프와 요약을 출력합니다."""
    season_labels = {
        "Spring": "봄",
        "Summer": "여름",
        "Autumn": "가을",
        "Winter": "겨울",
    }
    weekday_labels = {
        "Monday": "월요일",
        "Tuesday": "화요일",
        "Wednesday": "수요일",
        "Thursday": "목요일",
        "Friday": "금요일",
        "Saturday": "토요일",
        "Sunday": "일요일",
    }
    holiday_label = (
        "공휴일"
        if shared_inputs["Holiday"] == "Holiday"
        else "공휴일 아님"
    )

    print("\n" + "=" * 58)
    print(
        f"날짜: {shared_inputs['_date']:%Y-%m-%d} "
        f"({weekday_labels[shared_inputs['Weekday']]}, "
        f"{season_labels[shared_inputs['Seasons']]}) | "
        f"공휴일 여부: {holiday_label}"
    )
    print(
        f"기온 {shared_inputs['Temperature(°C)']:.1f}°C, "
        f"습도 {shared_inputs['Humidity(%)']}%, "
        f"풍속 {shared_inputs['Wind speed (m/s)']:.1f}m/s, "
        f"강수량 {shared_inputs['Rainfall(mm)']:g}mm, "
        f"적설량 {shared_inputs['Snowfall (cm)']:g}cm"
    )

    print("\n시간순 예상 대여 건수")
    print("시간   예상 대여량")
    for item in hourly_predictions:
        print(f"{item['hour']:02d}시   {item['rentals']:,}대")

    maximum_demand = max(item["rentals"] for item in hourly_predictions)
    bar_width = 40
    print("\n시간대별 수요 비교 (최대값 기준 정규화)")
    for item in hourly_predictions:
        if maximum_demand == 0:
            bar_length = 0
        else:
            bar_length = round(item["rentals"] / maximum_demand * bar_width)
        bar = "#" * bar_length
        print(f"{item['hour']:02d}시 |{bar:<{bar_width}}| {item['rentals']:,}대")

    highest_demand, lowest_demand = rank_hourly_predictions(hourly_predictions)
    print("\n예상 수요가 가장 높은 시간대 3개:")
    for item in highest_demand:
        print(f"- {item['hour']:02d}시: {item['rentals']:,}대")
    print("예상 수요가 가장 낮은 시간대 3개:")
    for item in lowest_demand:
        print(f"- {item['hour']:02d}시: {item['rentals']:,}대")

    total_demand = sum(item["rentals"] for item in hourly_predictions)
    average_demand = total_demand / len(hourly_predictions)
    print(f"\n24시간 예상 대여 건수 합계: {total_demand:,}대")
    print(f"시간당 평균 예상 대여 건수: {average_demand:,.2f}대")
    print(
        "안내: 하루 동안 날씨가 일정하다고 가정한 시뮬레이션입니다. "
        "실제 미래 수요나 개별 대여소의 자전거 재고를 보장하지 않습니다."
    )
    print("=" * 58)


def display_weather_scenario_comparison(comparison):
    """두 날씨 시나리오의 입력과 예측값, 변화량을 나란히 출력합니다."""
    common_inputs = comparison["common_inputs"]
    season_labels = {
        "Spring": "봄",
        "Summer": "여름",
        "Autumn": "가을",
        "Winter": "겨울",
    }
    weekday_labels = {
        "Monday": "월요일",
        "Tuesday": "화요일",
        "Wednesday": "수요일",
        "Thursday": "목요일",
        "Friday": "금요일",
        "Saturday": "토요일",
        "Sunday": "일요일",
    }
    holiday_label = (
        "공휴일" if common_inputs["Holiday"] == "Holiday" else "공휴일 아님"
    )

    print("\n" + "=" * 66)
    print(
        f"공통 조건: {common_inputs['_date']:%Y-%m-%d} "
        f"({weekday_labels[common_inputs['Weekday']]}, "
        f"{season_labels[common_inputs['Seasons']]}), "
        f"{common_inputs['Hour']}시, {holiday_label}"
    )
    print("\n시나리오별 입력 및 예상 대여량")
    print(f"{'조건':<18} {'시나리오 A (기준)':>20} {'시나리오 B (비교)':>20}")
    print("-" * 62)

    unit_by_column = {
        "Temperature(°C)": "°C",
        "Humidity(%)": "%",
        "Wind speed (m/s)": "m/s",
        "Rainfall(mm)": "mm",
        "Snowfall (cm)": "cm",
    }
    for column, label in DISPLAY_NAMES.items():
        value_a = comparison["weather_a"][column]
        value_b = comparison["weather_b"][column]
        formatted_a = f"{value_a:g} {unit_by_column[column]}"
        formatted_b = f"{value_b:g} {unit_by_column[column]}"
        print(
            f"{label:<18} {formatted_a:>20} {formatted_b:>20}"
        )
    prediction_a_text = f"{comparison['prediction_a']:,}대"
    prediction_b_text = f"{comparison['prediction_b']:,}대"
    print(
        f"{'예상 대여 건수':<18} {prediction_a_text:>20} "
        f"{prediction_b_text:>20}"
    )

    maximum_demand = max(comparison["prediction_a"], comparison["prediction_b"])
    bar_width = 40
    print("\n예상 수요 비교 (두 예측값의 최댓값 기준 정규화)")
    for label, prediction in (
        ("A", comparison["prediction_a"]),
        ("B", comparison["prediction_b"]),
    ):
        if maximum_demand == 0:
            bar_length = 0
        else:
            bar_length = round(prediction / maximum_demand * bar_width)
        bar = "#" * bar_length
        print(f"시나리오 {label} |{bar:<{bar_width}}| {prediction:,}대")

    difference = comparison["difference"]
    print(f"\n예상 대여량 차이 (B-A): {difference:+,}대")
    if comparison["change_percent"] is None:
        print("수요 변화율: 기준 시나리오 A의 예측이 0대여서 계산할 수 없습니다.")
    else:
        print(f"수요 변화율: {comparison['change_percent']:+.2f}%")

    if difference > 0:
        interpretation = (
            f"시나리오 B의 예상 수요가 A보다 {difference:,}대 증가합니다."
        )
    elif difference < 0:
        interpretation = (
            f"시나리오 B의 예상 수요가 A보다 {abs(difference):,}대 감소합니다."
        )
    else:
        interpretation = "두 시나리오의 예상 수요 변화가 없습니다."
    print(f"해석: {interpretation}")
    print(
        "안내: 이 비교는 여러 기상 조건에 대한 모델의 예측이며, "
        "실제 인과관계를 증명하지 않습니다."
    )
    print(
        "2017~2018년 과거 데이터 기반의 정상 운영 시 수요 추정이며, "
        "현재 실제 수요나 개별 대여소의 자전거 재고를 보장하지 않습니다."
    )
    print("=" * 66)


def run_menu(model, metadata):
    """사용자에게 기능 메뉴를 보여주고 선택한 기능을 실행합니다."""
    print("=" * 42)
    print("PEDAL")
    print("Predict Your Ride")
    print("=" * 42)

    while True:
        print("\n메인 메뉴")
        print("1. 시간당 자전거 이용량 예측")
        print("2. 시간대별 수요 비교")
        print("3. 날씨 변화에 따른 수요 분석")
        print("0. 프로그램 종료")
        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "0":
            print("PEDAL을 이용해 주셔서 감사합니다.")
            return
        if choice == "1":
            input_values = collect_user_inputs(metadata)
            predicted_count = predict_rentals(model, input_values, metadata)
            display_result(input_values, predicted_count)
            continue
        if choice == "2":
            shared_inputs = collect_comparison_inputs(metadata)
            hourly_predictions = predict_hourly_demand(
                model,
                shared_inputs,
                metadata,
            )
            display_hourly_comparison(shared_inputs, hourly_predictions)
            continue
        if choice == "3":
            common_inputs = collect_scenario_context(metadata)
            print("\n시나리오 A: 기준 날씨")
            weather_a = collect_weather_inputs(metadata, "시나리오 A - ")
            print("\n시나리오 B: 비교 날씨")
            weather_b = collect_weather_inputs(metadata, "시나리오 B - ")
            comparison = compare_weather_scenarios(
                model,
                common_inputs,
                weather_a,
                weather_b,
                metadata,
            )
            display_weather_scenario_comparison(comparison)
            continue
        print("입력 오류: 1, 2, 3 또는 0을 선택해 주세요.")


def main():
    """저장된 모델과 메타데이터를 불러와 CLI를 시작합니다."""
    model, metadata = load_model_and_metadata()
    run_menu(model, metadata)


if __name__ == "__main__":
    main()