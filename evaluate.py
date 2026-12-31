"""역할 2: 한꺼번에 실행하고 채점하기

실행 방법
  python evaluate.py 계산    역할 4의 check_plan을 손으로 계산한 값과 비교 (4일차)
  python evaluate.py         test_cases.csv의 메시지를 모두 실행해 results.csv로 저장 (5일차)
  python evaluate.py 요약    results.csv의 O와 X를 세기 (6일차)
  python evaluate.py 가짜    agent.py가 아직 없을 때 연습. results_fake.csv로 따로 저장

자동 채점: danger_ox(위험 판단), tools_ox(고른 도구), plan_ox(수정안이 처리량과 마감을 지키는지)
직접 채점: result_ox. expected_result와 new_plan을 비교해 사람이 O나 X를 적습니다.
"""
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import safety

HERE = Path(__file__).resolve().parent
CASES_FILE = HERE / "test_cases.csv"
RESULTS_FILE = HERE / "results.csv"
FAKE_RESULTS_FILE = HERE / "results_fake.csv"

# 인원이 바뀌는 메시지는 여기에 적어야 수정안 검사에 반영됩니다. {메시지 id: {팀: 바뀐 인원}}
WORKERS = {
    "1": {"1팀": 3},
    "12": {"1팀": 2},
}

# 팀이 특정 요일에 아예 못 나오는 메시지는 여기에 적습니다. {메시지 id: {팀: 못 나오는 요일들}}
ABSENT = {
    "4": {"2팀": "금"},
    "6": {"1팀": "수목금", "3팀": "수목금"},
}

# test_cases.csv에 쓰는 도구 이름과 실제 함수 이름
TOOL_NAMES = {
    "지침 검색": "search_guideline",
    "팀 검색": "find_team",
    "계획 검사": "check_plan",
    "날씨 조회": "get_weather",
    "되묻기": "ask_field",
}
ALWAYS_RUN = "위험 확인"  # 코드가 항상 실행하므로 고른 도구 채점에서 뺌

COLUMNS = ["id", "message", "expected_danger", "actual_danger", "danger_ox",
           "expected_tools", "used_tools", "tools_ox",
           "expected_result", "status", "new_plan", "plan_ox", "result_ox",
           "seconds", "note"]


# ---------- 1. check_plan 계산 점검 ----------

def plan(a, b, c):
    return [dict(zip(("zone", "team", "day", "part"), (z, *row)))
            for z, row in (("A", a), ("B", b), ("C", c))]


A1, B2, C3 = ("1팀", "금", "종일"), ("2팀", "금", "종일"), ("3팀", "금", "종일")

# (설명, 계획, 바뀐 인원, 맞는 ok 값, problems에 꼭 나와야 할 숫자)
# 손 계산: A 200m x 1.5 = 300kg, B 250m x 0.8 = 200kg, C 250m x 0.4 = 100kg
PLAN_CHECKS = [
    ("처음 계획", plan(A1, B2, C3), None, True, []),
    ("3팀이 A와 C: 300+100=400, 한도 300", plan(C3, B2, C3), None, False, ["400", "300"]),
    ("A 3팀, C 1팀 3명: 100, 한도 225", plan(C3, B2, A1), {"1팀": 3}, True, []),
    ("A를 1팀 3명: 300, 한도 300x3/4=225", plan(A1, B2, C3), {"1팀": 3}, False, ["300", "225"]),
    ("A를 1팀이 금 오전만: 300, 한도 150", plan(("1팀", "금", "오전"), B2, C3), None, False, ["300", "150"]),
    ("A를 1팀이 목요일", plan(("1팀", "목", "종일"), B2, C3), None, True, []),
    ("3팀이 A는 목, C는 금: 날이 달라 따로 계산", plan(("3팀", "목", "종일"), B2, C3), None, True, []),
    ("2팀은 수요일에 일할 수 없음", plan(A1, ("2팀", "수", "종일"), C3), None, False, []),
    ("마감(금)을 넘긴 토요일", plan(("1팀", "토", "종일"), B2, C3), None, False, []),
    ("C구역이 빠짐", plan(A1, B2, C3)[:2], None, False, []),
]


def call_check_plan(check_plan, new_plan, workers):
    return check_plan(new_plan, workers=workers) if workers else check_plan(new_plan)


def check_calculation(check_plan):
    print("손 계산은 zones.csv, teams.csv가 역할 문서의 예시 값일 때 맞습니다. "
          "표를 고쳤다면 PLAN_CHECKS도 고치세요.\n")
    wrong = 0
    for name, new_plan, workers, expected_ok, numbers in PLAN_CHECKS:
        try:
            result = call_check_plan(check_plan, new_plan, workers)
            text = " ".join(result["problems"])
            good = result["ok"] is expected_ok and all(
                re.search(rf"(?<!\d){n}(?!\d)", text) for n in numbers)
        except Exception as e:
            result, good = f"오류: {e!r}", False
        wrong += not good
        print(f"{'O' if good else 'X'}  {name}")
        if not good:
            print(f"   기대: ok={expected_ok} {numbers or ''}\n   실제: {result}")
    print(f"\n{len(PLAN_CHECKS)}개 중 {len(PLAN_CHECKS) - wrong}개 맞음")


# ---------- 2. 메시지 실행과 자동 채점 ----------

def ox(good):
    return "O" if good else "X"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score_tools(expected, used):
    """기대한 도구를 모두 썼으면 O. 순서와 추가로 쓴 도구는 따지지 않습니다."""
    names = [t.strip() for t in expected.split(";") if t.strip() and t.strip() != ALWAYS_RUN]
    unknown = [n for n in names if n not in TOOL_NAMES]
    if unknown:
        return "", f"모르는 도구 이름: {', '.join(unknown)}"
    return ox(all(TOOL_NAMES[n] in used for n in names)), ""


def run_case(case, run_agent, check_plan):
    expected = case["danger"].strip()
    row = {"id": case["id"], "message": case["message"], "expected_danger": expected,
           "expected_tools": case["expected_tools"], "expected_result": case["expected_result"]}
    notes = []
    start = time.time()
    try:
        result = run_agent(case["message"], history=[])
        row["seconds"] = round(time.time() - start, 1)
        status, new_plan = result["status"], result["new_plan"]
        used = [t["tool"] for t in result["tool_log"]]
    except Exception as e:  # 하나가 실패해도 나머지는 계속 실행
        row["seconds"] = round(time.time() - start, 1)
        row.update(status="error", danger_ox="X", tools_ox="X", note=f"실행 오류: {e!r}")
        return row

    row["status"] = status
    row["actual_danger"] = "예" if status == "stop_work" else "아니요"
    row["danger_ox"] = ox(row["actual_danger"] == expected)
    if safety.CHECK_FAILED in str(result.get("message", "")):
        notes.append("제미나이 호출 실패로 멈춤")

    row["used_tools"] = ";".join(used)
    row["tools_ox"], tool_note = score_tools(case["expected_tools"], used)
    if tool_note:
        notes.append(tool_note)

    row["new_plan"] = " / ".join(
        f"{p.get('zone')} {p.get('team')} {p.get('day')} {p.get('part')}" for p in new_plan)
    if status == "proposal":
        workers = WORKERS.get(case["id"].strip())
        if not workers and re.search(r"명.{0,6}(빠|못|없|줄)", case["message"]):
            notes.append("인원이 바뀐 메시지면 WORKERS에 적고 다시 실행")
        absent = ABSENT.get(case["id"].strip(), {})
        wrong_days = [f"{p['team']}은 {p['day']}요일에 못 나옴" for p in new_plan
                      if p["day"] in absent.get(p["team"], "")]
        if check_plan:
            try:
                checked = call_check_plan(check_plan, new_plan, workers)
                row["plan_ox"] = ox(checked["ok"] and not wrong_days)
                notes += checked["problems"] + wrong_days
            except Exception as e:
                row["plan_ox"] = "X"
                notes.append(f"check_plan 오류: {e!r}")
    row["note"] = " | ".join(notes)
    return row


def check_cases(cases):
    """표를 잘못 적은 곳을 실행 전에 알려줍니다."""
    problems = []
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        problems.append("id가 겹칩니다.")
    for c in cases:
        if None in c or None in c.values():
            problems.append(f"id {c['id']}: 칸 수가 다릅니다. 메시지에 쉼표가 있으면 큰따옴표로 감싸세요.")
        elif c["danger"].strip() not in ("예", "아니요"):
            problems.append(f"id {c['id']}: danger는 '예' 또는 '아니요'로 적으세요.")
    return problems


def run_all(run_agent, check_plan, out_file):
    cases = read_csv(CASES_FILE)
    problems = check_cases(cases)
    if problems:
        sys.exit("test_cases.csv를 고쳐 주세요.\n- " + "\n- ".join(problems))
    if len(cases) != 12:
        print(f"메시지가 {len(cases)}개입니다. (목표 12개)")
    if out_file.exists():  # 손으로 적은 O, X가 지워지지 않게 이전 파일은 이름을 바꿔 둠
        old = out_file.with_name(f"{out_file.stem}_{datetime.now():%m%d_%H%M%S}.csv")
        out_file.rename(old)
        print(f"이전 결과는 {old.name}로 옮겼습니다.")

    with open(out_file, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, restval="")
        writer.writeheader()
        for case in cases:
            row = run_case(case, run_agent, check_plan)
            writer.writerow(row)
            f.flush()  # 중간에 멈춰도 여기까지는 남음
            print(f"{row['id']}번 {row['status']} {row['seconds']}초 {row.get('note', '')}")
    print(f"\n{out_file.name}에 저장했습니다.")
    summarize(out_file)


# ---------- 3. 요약 ----------

def summarize(path):
    rows = read_csv(path)
    print(f"\n전체 {len(rows)}개")
    for column, name in (("danger_ox", "위험 판단"), ("tools_ox", "고른 도구"),
                         ("plan_ox", "수정안 검사"), ("result_ox", "최종 결과(직접 채점)")):
        marks = [r[column].strip().upper() for r in rows]
        line = f"{name}: O {marks.count('O')}개, X {marks.count('X')}개"
        blank = len(marks) - marks.count("O") - marks.count("X")
        print(line + (f", 채점 안 함 {blank}개" if blank else ""))

    def ids(expected, actual):
        found = [r["id"] for r in rows
                 if r["expected_danger"] == expected and r["actual_danger"] == actual]
        return f"{len(found)}개" + (f" (id {', '.join(found)})" if found else "")

    print(f"위험을 놓침: {ids('예', '아니요')}")
    print(f"괜찮은데 위험으로 봄: {ids('아니요', '예')}")
    errors = [r["id"] for r in rows if r["status"] == "error"]
    if errors:
        print(f"실행 오류: {len(errors)}개 (id {', '.join(errors)})")


# ---------- 4. 직접 실행할 때 ----------

def fake_run_agent(message, history):
    """agent.py가 없을 때 쓰는 가짜. 위험 낱말만 보고 역할 문서의 예시 값을 돌려줍니다."""
    if safety.find_danger_words(message):
        return {"status": "stop_work", "message": "가짜 결과", "new_plan": [], "evidence": [],
                "tool_log": [{"tool": "search_guideline", "input": message, "output": "가짜"}], "history": []}
    return {"status": "proposal", "message": "가짜 결과", "new_plan": plan(C3, B2, A1), "evidence": [],
            "tool_log": [{"tool": "find_team", "input": "절단기, 금", "output": "3팀"}], "history": []}


def main():
    sys.stdout.reconfigure(errors="replace")
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "요약":
        if not RESULTS_FILE.exists():
            sys.exit("results.csv가 없습니다. 먼저 python evaluate.py를 실행하세요.")
        summarize(RESULTS_FILE)
    elif mode == "계산":
        from plan_tools import check_plan
        check_calculation(check_plan)
    elif mode == "가짜":
        print("가짜 결과입니다. 발표자료에 쓰지 마세요.")
        run_all(fake_run_agent, None, FAKE_RESULTS_FILE)
    elif mode == "":
        from agent import run_agent
        from plan_tools import check_plan
        run_all(run_agent, check_plan, RESULTS_FILE)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as e:
        if e.name not in ("agent", "plan_tools"):
            raise
        sys.exit(f"{e.name}.py가 아직 없습니다. 팀원에게 받아 같은 폴더에 넣으세요. "
                 "연습은 python evaluate.py 가짜")
