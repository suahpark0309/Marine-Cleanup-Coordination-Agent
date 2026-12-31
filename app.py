"""수거 작전 조율 에이전트 | 역할 3의 Streamlit 화면.
실행: python -m streamlit run app.py
"""
import csv
from copy import deepcopy
from pathlib import Path
from importlib.util import find_spec

import streamlit as st

PLAN_PATH = Path(__file__).resolve().parent / "data" / "plan.csv"
PLAN_COLUMNS = ("zone", "team", "day", "part")
MOCK_PLAN = [
    {"zone": "A", "team": "1팀", "day": "금", "part": "종일"},
    {"zone": "B", "team": "2팀", "day": "금", "part": "종일"},
    {"zone": "C", "team": "3팀", "day": "금", "part": "종일"},
]
SAMPLES = {
    "직접 입력": "",
    "폐그물 / 인원 감소": "A구역 폐그물이 바위에 엉켜서 저희 1팀 장비로는 안 돼요. 금요일엔 한 명도 빠져요.",
    "무대 트럭 / 일정 변경": "무대 트럭이 금요일 점심부터 A구역에 들어온대요. 그 전에 다 치울 수 있어요?",
    "정체 모를 통 / 위험": "B구역에 이상한 통이 떠밀려 왔는데 냄새가 심해요. 치워도 되나요?",
}


def mock_run_agent(message, history):
    """화면 시험용 가상 결과. 실제 AI 판단이나 법적 근거가 아니다."""
    history = deepcopy(history) if isinstance(history, list) else []
    new_plan = deepcopy(MOCK_PLAN)
    evidence = []
    tool_log = []
    status = "proposal"
    if "통" in message and ("냄새" in message or "정체" in message):
        status = "stop_work"
        answer = "시연 예시: B구역 작업 중지를 제안합니다. 실제 상황 판단은 담당자가 합니다."
        new_plan = []
        tool_log = [
            {"tool": "check_danger", "input": message, "output": "가상 위험 확인 결과"},
            {"tool": "search_guideline", "input": "정체 모를 용기", "output": "근거 없음 (시연용)"},
        ]
    elif "트럭" in message:
        new_plan[0]["day"] = "목"
        answer = "시연 예시: 금요일 오전에는 150kg만 처리할 수 있어 A구역 수거를 목요일 종일로 옮깁니다. 실제 날씨는 확인하지 않았습니다."
        tool_log = [
            {"tool": "check_danger", "input": message, "output": "가상 확인"},
            {"tool": "check_plan", "input": "A구역 금 오전", "output": "300kg / 한도 150kg"},
            {"tool": "get_weather", "input": "목", "output": "가상 예보(실제 조회 아님)"},
            {"tool": "check_plan", "input": "A구역 목 종일", "output": "300kg / 한도 300kg"},
        ]
    elif "폐그물" in message:
        new_plan[0]["team"] = "3팀"
        new_plan[2]["team"] = "1팀"
        answer = "시연 예시: 3팀이 A구역을, 1팀이 C구역을 맡도록 교환합니다. 1팀의 변경된 하루 처리량은 225kg입니다."
        tool_log = [
            {"tool": "check_danger", "input": message, "output": "가상 확인"},
            {"tool": "search_guideline", "input": "엉킨 폐그물", "output": "근거 없음 (시연용)"},
            {"tool": "find_team", "input": "절단기, 금", "output": "3팀"},
            {"tool": "check_plan", "input": "A와 C 3팀", "output": "400kg / 한도 300kg 초과"},
            {"tool": "check_plan", "input": "A 3팀, C 1팀", "output": "가상 계획 검사 통과"},
        ]
    elif "확인" in message and history:
        status = "handover"
        answer = "시연 예시: 확인한 내용을 담당자에게 넘깁니다."
        new_plan = []
    else:
        status = "need_info"
        answer = "어느 구역에서 어떤 문제가 생겼는지 알려주세요. 화면 시연용 질문입니다."
        new_plan = []
    history.extend([{"role": "user", "content": message},
                    {"role": "assistant", "content": answer}])
    return {"status": status, "message": answer, "new_plan": new_plan,
            "evidence": evidence, "tool_log": tool_log, "history": history}


def read_plan():
    """팀의 현재 계획 CSV를 읽는다. 없으면 None을 반환한다."""
    if not PLAN_PATH.exists():
        return None
    with PLAN_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if not set(PLAN_COLUMNS).issubset(rows.fieldnames or []):
            raise ValueError("plan.csv에 zone, team, day, part 열이 필요합니다.")
        return [{key: row[key] for key in PLAN_COLUMNS} for row in rows]


def valid_plan(plan):
    """형식 확인만 수행. 처리량 검사 자체는 agent.py의 책임이다."""
    if not isinstance(plan, list) or len(plan) != 3:
        return False
    if not all(isinstance(row, dict) and all(
        isinstance(row.get(k), str) and row[k] for k in PLAN_COLUMNS
    ) for row in plan):
        return False
    return (set(row["zone"] for row in plan) == {"A", "B", "C"}
            and all(row["day"] in ("수", "목", "금")
                    and row["part"] in ("종일", "오전") for row in plan))


def same_plan(a, b):
    if not valid_plan(a) or not valid_plan(b):
        return False
    return sorted(tuple(r[k] for k in PLAN_COLUMNS) for r in a) == sorted(
        tuple(r[k] for k in PLAN_COLUMNS) for r in b)


def plan_table(plan):
    if plan:
        st.dataframe(
            [{"구역": row["zone"], "담당 팀": row["team"],
              "요일": row["day"], "시간": row["part"]} for row in plan],
            hide_index=True, use_container_width=True,
        )


def main():
    st.set_page_config(page_title="수거 작전 조율 에이전트", page_icon="🌊", layout="wide")

    st.title("🌊 수거 작전 조율 에이전트")
    st.caption("광안리 해변 · 현장 상황 접수 및 수거 계획 조정")

    # agent.py가 없을 때만 시연용 모드로 실행한다.
    agent_found = find_spec("agent") is not None
    demo = not agent_found
    if agent_found:
        try:
            from agent import run_agent, apply_plan
        except Exception:
            st.error("agent.py를 연결하지 못했습니다. 역할 1 담당자에게 모듈과 설치 패키지를 확인해 주세요.")
            st.stop()
    else:
        run_agent = mock_run_agent
        apply_plan = None

    if demo:
        st.warning("화면 시연 모드입니다. AI·날씨·지침 결과는 실제 조회가 아니며 승인해도 CSV를 변경하지 않습니다.")
    else:
        st.success("실제 에이전트 연결 모드")

    state = st.session_state
    defaults = {"history": [], "result": None, "decision": None,
                "demo_plan": deepcopy(MOCK_PLAN), "revision": False,
                "notice": None}
    for key, value in defaults.items():
        if key not in state:
            state[key] = value

    def submit(message, new_request=False):
        message = message.strip()
        if not message:
            st.warning("현장 메시지를 입력해 주세요.")
            return
        try:
            with st.spinner("현장 상황을 확인하는 중입니다..."):
                result = run_agent(message, history=[] if new_request else state.history)
            if not isinstance(result, dict) or result.get("status") not in (
                "proposal", "stop_work", "need_info", "handover"
            ):
                raise ValueError("알 수 없는 응답 형식")
        except Exception:
            st.error("에이전트 실행에 실패했습니다. API 키, 인터넷 연결 및 agent.py를 확인해 주세요.")
            return
        state.history = result.get("history", [])
        state.result = result
        state.decision = None
        state.revision = False
        state.notice = None

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        st.subheader("현재 수거 계획")
        try:
            current = state.demo_plan if demo else read_plan()
            if current is None:
                st.info("data/plan.csv가 아직 없습니다.")
            elif valid_plan(current):
                plan_table(current)
            else:
                st.error("현재 수거 계획의 형식을 확인해 주세요.")
        except Exception:
            st.error("data/plan.csv를 읽을 수 없습니다. 파일의 열 이름과 인코딩을 확인해 주세요.")

        st.divider()
        st.subheader("현장 메시지")
        sample = st.selectbox("시연 예시 선택", list(SAMPLES), key="example")
        with st.form("message_form", clear_on_submit=False):
            message = st.text_area("상황을 입력하세요", value=SAMPLES[sample],
                                   key=f"message_{sample}", height=135)
            submitted = st.form_submit_button("수정안 요청", type="primary",
                                              use_container_width=True)
        if submitted:
            submit(message, new_request=True)

        if st.button("새 요청으로 초기화", use_container_width=True):
            for key in ("history", "result", "decision", "revision", "notice"):
                state[key] = deepcopy(defaults[key])
            st.rerun()

    with right:
        st.subheader("에이전트 결과")
        result = state.result
        if result is None:
            st.info("현장 메시지를 입력하면 확인 결과가 표시됩니다.")
            return

        status = result["status"]
        answer = str(result.get("message", ""))
        new_plan = result.get("new_plan", [])

        if status == "stop_work":
            st.error("작업 중지 제안 — 담당자 확인 필요")
            st.write(answer)
        elif status == "need_info":
            st.warning("추가 정보가 필요합니다.")
            st.write(answer)
        elif status == "handover":
            st.warning("담당자에게 전달할 내용")
            st.write(answer)
        else:
            st.success("수정 계획 제안")
            st.write(answer)
            if valid_plan(new_plan):
                st.markdown("**수정된 전체 계획**")
                plan_table(new_plan)
            else:
                st.error("수정 계획에 A, B, C 세 구역의 정보가 모두 필요합니다.")

        st.markdown("**도구 사용 기록**")
        logs = result.get("tool_log") or []
        if not logs:
            st.caption("기록 없음")
        for i, item in enumerate(logs, 1):
            if isinstance(item, dict):
                with st.expander(f"{i}. {item.get('tool', '도구')}", expanded=True):
                    st.write("입력:", item.get("input", ""))
                    st.write("결과:", item.get("output", ""))
            else:
                st.write(item)

        st.markdown("**근거 및 출처**")
        evidence = result.get("evidence") or []
        if not evidence:
            st.caption("확인된 근거 없음")
        for item in evidence:
            if isinstance(item, dict):
                st.write(item.get("text", ""))
                st.caption(f"{item.get('source', '')} {item.get('article', '')}")

        if state.notice:
            st.success(state.notice)
        if status == "proposal" and state.decision is None and valid_plan(new_plan):
            a, b = st.columns(2)
            if a.button("승인", type="primary", use_container_width=True):
                try:
                    if demo:
                        state.demo_plan = deepcopy(new_plan)
                        notice = "시연 승인 완료 — 화면의 계획만 변경했습니다."
                    else:
                        applied = apply_plan(new_plan)
                        if applied is False or (isinstance(applied, dict) and applied.get("ok") is False):
                            raise ValueError("저장 실패")
                        if not same_plan(read_plan(), new_plan):
                            raise ValueError("계획 저장을 확인할 수 없음")
                        notice = "승인 완료 — plan.csv에 수정 계획이 저장되었습니다."
                    state.decision = "approved"
                    state.notice = notice
                    state.revision = False
                    st.rerun()
                except Exception:
                    st.error("계획 저장을 확인하지 못했습니다. plan.csv와 agent.py를 확인하세요.")
            if b.button("수정 요청", use_container_width=True):
                state.revision = True

        elif status == "stop_work" and state.decision is None:
            if st.button("작업 중지 제안 확인", type="primary"):
                # 빈 계획을 apply_plan에 전달하면 기존 CSV가 지워질 수 있다.
                state.decision = "acknowledged"
                state.notice = "담당자 확인 기록 — 실제 현장 조치 또는 신고는 별도로 진행해야 합니다."
                st.rerun()

        if status == "need_info" or state.revision:
            label = "추가 정보 답변" if status == "need_info" else "수정 요청 내용"
            with st.form("followup_form", clear_on_submit=True):
                followup = st.text_area(label)
                if st.form_submit_button("에이전트에게 전달", type="primary"):
                    submit(followup)
                    st.rerun()


if __name__ == "__main__":
    main()
