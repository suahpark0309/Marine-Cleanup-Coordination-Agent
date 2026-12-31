"""역할 3: 기상청 단기예보 조회 도구.
팀 공용 함수 get_weather(day): day는 수/목/금 중 하나.
.env에 KMA_API_KEY, KMA_NX, KMA_NY를 설정한다.
선택: EVENT_DATE=YYYY-MM-DD (해당 행사의 토요일).
"""
import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, unquote
from urllib.request import urlopen

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")
KMA_API_KEY = os.getenv("KMA_API_KEY")
KST = timezone(timedelta(hours=9))
ENDPOINT = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst"
DAY_OFFSET = {"수": 3, "목": 2, "금": 1}
BASE_HOURS = (2, 5, 8, 11, 14, 17, 20, 23)


def _failed(day):
    """날씨가 없을 때도 팀에서 정한 반환 형식을 유지한다."""
    return {"ok": False, "day": day, "wind_ms": None, "rain_prob": None}


def _target_date(day, now):
    """행사일을 기준으로 수, 목, 금의 실제 날짜를 계산한다."""
    event_date = os.getenv("EVENT_DATE", "").strip()
    if event_date:
        saturday = date.fromisoformat(event_date)
        if saturday.weekday() != 5:
            raise ValueError("EVENT_DATE는 토요일이어야 합니다.")
    else:
        today = now.date()
        saturday = today + timedelta(days=(5 - today.weekday()) % 7)
    return saturday - timedelta(days=DAY_OFFSET[day])


def _base_datetime(now):
    """예보 발표 시간을 찾는다. 업로드 지연을 고려해 15분 여유를 둔다."""
    ready_time = now - timedelta(minutes=15)
    for offset in (0, 1):
        base_date = ready_time.date() - timedelta(days=offset)
        for hour in reversed(BASE_HOURS):
            candidate = datetime.combine(base_date, datetime.min.time(), tzinfo=KST).replace(hour=hour)
            if candidate <= ready_time:
                return candidate
    raise ValueError("예보 발표 시간을 계산할 수 없습니다.")


def _parse_forecast(items, target):
    """작업시간(09~18시)의 모든 시간대 WSD, POP 중 최댓값."""
    times = {f"{hour:02d}00" for hour in range(9, 19)}
    wind = {}
    rain = {}
    for row in items:
        if row.get("fcstDate") != target.strftime("%Y%m%d"):
            continue
        hour = row.get("fcstTime")
        category = row.get("category")
        if hour not in times or category not in ("WSD", "POP"):
            continue
        try:
            value = float(row["fcstValue"])
        except (KeyError, ValueError, TypeError):
            continue
        if not math.isfinite(value) or value < 0:
            continue
        if category == "WSD":
            wind[hour] = value
        elif value <= 100:
            rain[hour] = value

    # 일부 시간대가 없으면 최대값을 실제 하루의 최대값이라고 말하지 않는다.
    if set(wind) != times or set(rain) != times:
        return None
    return max(wind.values()), max(rain.values())


def get_weather(day):
    """기상청 API로 지정 요일의 작업시간 최대 풍속 및 강수확률을 반환한다."""
    if day not in DAY_OFFSET:
        return _failed(day)

    try:
        api_key = os.getenv("KMA_API_KEY", "").strip()
        nx = int(os.getenv("KMA_NX", ""))
        ny = int(os.getenv("KMA_NY", ""))
        if not api_key or nx <= 0 or ny <= 0:
            return _failed(day)

        now = datetime.now(KST)
        target = _target_date(day, now)
        if not 0 <= (target - now.date()).days <= 3:
            return _failed(day)

        base = _base_datetime(now)
        params = {
            "serviceKey": unquote(api_key),
            "pageNo": 1,
            "numOfRows": 2000,
            "dataType": "JSON",
            "base_date": base.strftime("%Y%m%d"),
            "base_time": base.strftime("%H%M"),
            "nx": nx,
            "ny": ny,
        }
        # 인증키는 .env에서만 읽고, 출력하거나 로그에 기록하지 않는다.
        with urlopen(ENDPOINT + "?" + urlencode(params), timeout=10) as response:
            payload = json.load(response)

        response = payload["response"]
        if str(response["header"]["resultCode"]) != "00":
            return _failed(day)

        items = response["body"]["items"]["item"]
        values = _parse_forecast(items, target)
        if values is None:
            return _failed(day)

        wind_ms, rain_prob = values
        return {
            "ok": True, "day": day,
            "wind_ms": wind_ms,
            "rain_prob": int(rain_prob) if rain_prob.is_integer() else rain_prob,
        }

    except Exception:
        # 키 누락, API 오류, 날짜 오류, 네트워크 오류에도 앱이 멈추지 않도록 한다.
        return _failed(day)


if __name__ == "__main__":
    for day in ("수", "목", "금"):
        print(get_weather(day))
