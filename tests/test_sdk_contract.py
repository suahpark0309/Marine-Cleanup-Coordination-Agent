"""Gemini SDK가 주고받는 요청과 응답, 팀 공용 함수의 반환값을 검사한다.

기본 검사에서는 모의 응답을 사용한다. MARINE_LIVE_AGENT=1로 설정하면
실제 Gemini API를 호출하는 검사도 실행하므로 비용이 발생할 수 있다.
"""
import csv
import os
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

try:
    import httpx2 as http
except ImportError:
    import httpx as http
from google import genai
from google.genai import types

import agent
from plan_tools import find_team, check_plan

ROOT = Path(__file__).resolve().parents[1]
SAFE = {"danger": False, "reason": "위험 보고 없음"}


class SDKContractTests(unittest.TestCase):
    def test_real_sdk_serializes_multi_tool_responses(self):
        requests = []

        def respond(request):
            requests.append(json.loads(request.content.decode("utf-8")))
            if len(requests) == 1:
                parts = [
                    {"functionCall": {"name": "find_team", "args": {"equipment": None, "day": "목"}}},
                    {"functionCall": {"name": "get_weather", "args": {"day": "목"}}},
                ]
            else:
                parts = [{"text": json.dumps({"status": "handover", "message": "SDK 확인", "new_plan": []})}]
            return http.Response(200, json={"candidates": [
                {"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}]})

        # Transport only accepts local fake responses. No credential or external network.
        transport = http.MockTransport(respond)
        with http.Client(transport=transport) as transport_client:
            with genai.Client(api_key="offline-fake-key",
                              http_options=types.HttpOptions(httpx_client=transport_client)) as client:
                result = agent._run_agent("팀과 날씨 확인", [], model=client.models,
                    safety_fn=Mock(return_value=SAFE), tools={
                        "find_team": find_team,
                        "get_weather": lambda day: {"ok": False, "day": day,
                                                    "wind_ms": None, "rain_prob": None}})
        self.assertEqual(len(requests), 2)
        declarations = requests[0]["tools"][0]["functionDeclarations"]
        self.assertEqual({d["name"] for d in declarations}, set(agent.TOOL_NAMES))
        self.assertNotIn("apply_plan", {d["name"] for d in declarations})
        latest = requests[1]["contents"][-1]["parts"]
        self.assertEqual([p["functionResponse"]["name"] for p in latest], ["find_team", "get_weather"])
        self.assertFalse(latest[1]["functionResponse"]["response"]["result"]["ok"])
        self.assertEqual(result["message"], "SDK 확인")

    def test_actual_plan_tool_in_graph(self):
        with (ROOT / "data" / "plan.csv").open(encoding="utf-8-sig", newline="") as f:
            plan = list(csv.DictReader(f))
        model = Mock()
        def response(part):
            return types.GenerateContentResponse(candidates=[types.Candidate(
                content=types.Content(role="model", parts=[part]))])
        model.generate_content.side_effect = [
            response(types.Part(function_call=types.FunctionCall(name="check_plan",
                args={"plan": plan}))),
            response(types.Part(text='{"status":"handover","message":"확인","new_plan":[]}'))
        ]
        checked = Mock(side_effect=check_plan)
        result = agent._run_agent("계획 확인", [], model=model, safety_fn=Mock(return_value=SAFE),
                                  tools={"check_plan": checked})
        checked.assert_called_once_with(plan=plan)
        self.assertEqual(json.loads(result["tool_log"][-1]["output"])["result"], check_plan(plan))

    def test_public_run_agent_real_keyword_stops_without_client(self):
        with patch("agent.genai.Client") as client:
            result = agent.run_agent("이상한 통에서 냄새가 심해요", [])
        client.assert_not_called()
        self.assertEqual(result["status"], "stop_work")
        self.assertEqual(result["new_plan"], [])
        self.assertEqual(result["tool_log"][0]["tool"], "check_danger")

    def test_legacy_unknown_budget_cannot_be_reset_by_followup(self):
        model = Mock()
        history = [{"role": "user", "content": "구형 기록"}, {"role": "assistant", "content": "확인"}]
        first = agent._run_agent("추가", history, model=model, safety_fn=Mock(return_value=SAFE))
        second = agent._run_agent("추가 답", first["history"], model=model,
                                  safety_fn=Mock(return_value=SAFE))
        self.assertEqual(first["status"], "handover")
        self.assertEqual(second["status"], "handover")
        model.generate_content.assert_not_called()

    def test_model_failure_hands_over_without_exception_text(self):
        model = Mock()
        model.generate_content.side_effect = RuntimeError("sensitive-key")
        result = agent._run_agent("확인", [], model=model, safety_fn=Mock(return_value=SAFE))
        self.assertEqual(result["status"], "handover")
        self.assertNotIn("sensitive-key", str(result))
        self.assertEqual(result["new_plan"], [])


    @unittest.skipUnless(os.getenv("MARINE_LIVE_AGENT") == "1", "실제 V0.4.1 그래프 비용 발생, 별도 선택")
    def test_live_agent_declarations_and_final_response(self):
        # 실제 안전 판별과 그래프를 통과하고, 저장 없이 공개 반환값만 확인한다.
        result = agent.run_agent(
            "금요일 절단기 사용 가능 팀을 find_team으로 조회하여 담당자에게 인계해 주세요.", [])
        self.assertEqual(result["status"], "handover")
        self.assertEqual(result["new_plan"], [])
        self.assertTrue(any(item["tool"] == "find_team" and "result" in json.loads(item["output"])
                            for item in result["tool_log"]))
        self.assertTrue(result["message"].strip())
        for failure in ("응답 형식", "실행 환경 오류", "응답을 확보하지", "도구 사용 한도", "같은 도구 호출"):
            self.assertNotIn(failure, result["message"])


if __name__ == "__main__":
    unittest.main()
