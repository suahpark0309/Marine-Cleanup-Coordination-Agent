import os
import pandas as pd

# 현재 파일(plan_tools.py)이 있는 폴더 기준으로 data/ 폴더 경로 찾기
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def _load_data():
    zones = pd.read_csv(os.path.join(DATA_DIR, "zones.csv"), encoding="utf-8-sig")
    teams = pd.read_csv(os.path.join(DATA_DIR, "teams.csv"), encoding="utf-8-sig")
    return zones, teams


def find_team(equipment, day):
    """장비와 요일에 맞는 팀 찾기 (장비를 안 따지면 equipment=None)"""
    _, teams = _load_data()
    result = []

    for _, row in teams.iterrows():
        days = str(row["available_days"]).split(";")
        equips = str(row["equipment"]).split(";")

        if day not in days:
            continue
        if equipment and equipment not in equips:
            continue

        result.append({
            "team": row["team"],
            "workers": int(row["workers"]),
            "capacity_kg": int(row["capacity_kg"]),
        })

    return result


def check_plan(plan, workers=None):
    """계획의 처리량, 마감(금), 팀 가능 요일, 빠진 구역 검사"""
    zones, teams = _load_data()
    workers = workers or {}
    problems = []

    # 구역별 예상량 (length_m * kg_per_m)
    zone_kg = {}
    for _, row in zones.iterrows():
        zone_kg[row["zone"]] = row["length_m"] * row["kg_per_m"]

    # 팀 정보 딕셔너리
    team_info = {}
    for _, row in teams.iterrows():
        team_info[row["team"]] = {
            "workers": int(row["workers"]),
            "capacity_kg": int(row["capacity_kg"]),
            "available_days": str(row["available_days"]).split(";"),
        }

    # 1. 빠진 구역 확인
    planned_zones = {item["zone"] for item in plan}
    for z in zone_kg:
        if z not in planned_zones:
            problems.append(f"{z}구역이 계획에서 빠졌습니다.")

    # 2. (팀, 요일)별로 맡은 양과 오전 여부 모으기
    load = {}       # {(team, day): 총 무게}
    has_am = {}     # {(team, day): 오전 포함 여부}
    day_names = {"수": "수요일", "목": "목요일", "금": "금요일"}

    for item in plan:
        z = item["zone"]
        t = item["team"]
        d = item["day"]
        part = item.get("part", "종일")

        if z not in zone_kg:
            problems.append(f"알 수 없는 구역입니다: {z}")
            continue
        if t not in team_info:
            problems.append(f"알 수 없는 팀입니다: {t}")
            continue

        # 마감 확인
        if d not in ("수", "목", "금"):
            problems.append(f"{z}구역({t})의 날짜 '{d}'는 마감(금)을 지키지 못합니다.")

        # 팀 가능 요일 확인
        if d not in team_info[t]["available_days"]:
            problems.append(f"{t}은 {day_names.get(d, d)}에 일할 수 없습니다.")

        key = (t, d)
        load[key] = load.get(key, 0) + zone_kg[z]
        if part == "오전":
            has_am[key] = True

    # 3. 처리량 초과 확인
    for (t, d), total_kg in load.items():
        base_workers = team_info[t]["workers"]
        base_cap = team_info[t]["capacity_kg"]

        # 인원 변동 반영 (예: 4명 300kg -> 3명 225kg)
        actual_workers = workers.get(t, base_workers)
        limit = base_cap * actual_workers / base_workers

        # 오전만 작업하면 한도 절반
        if has_am.get((t, d), False):
            limit = limit / 2

        if total_kg > limit:
            problems.append(
                f"{t} {day_names.get(d, d)} {int(total_kg)}kg, 한도 {int(limit)}kg 초과"
            )

    return {"ok": len(problems) == 0, "problems": problems}


if __name__ == "__main__":
    print("1) 절단기 + 금요일:", find_team("절단기", "금"))

    # 처음 계획 테스트
    init_plan = pd.read_csv(os.path.join(DATA_DIR, "plan.csv"), encoding="utf-8-sig").to_dict("records")
    print("2) 처음 계획:", check_plan(init_plan))

    # 3팀에 A와 C 몰아주기 (400kg 초과 테스트)
    over_plan = [
        {"zone": "A", "team": "3팀", "day": "금", "part": "종일"},
        {"zone": "B", "team": "2팀", "day": "금", "part": "종일"},
        {"zone": "C", "team": "3팀", "day": "금", "part": "종일"},
    ]
    print("3) 3팀 A+C 초과:", check_plan(over_plan))

    # A는 3팀, C는 1팀(3명) 교체 테스트
    swap_plan = [
        {"zone": "A", "team": "3팀", "day": "금", "part": "종일"},
        {"zone": "B", "team": "2팀", "day": "금", "part": "종일"},
        {"zone": "C", "team": "1팀", "day": "금", "part": "종일"},
    ]
    print("4) 교체 + 1팀 3명:", check_plan(swap_plan, workers={"1팀": 3}))

    # A를 1팀이 금요일 오전만 작업 (300kg vs 한도 150kg 테스트)
    am_plan = [
        {"zone": "A", "team": "1팀", "day": "금", "part": "오전"},
        {"zone": "B", "team": "2팀", "day": "금", "part": "종일"},
        {"zone": "C", "team": "3팀", "day": "금", "part": "종일"},
    ]
    print("5) 1팀 오전 작업:", check_plan(am_plan))