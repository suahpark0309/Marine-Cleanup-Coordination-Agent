"""Gemini 응답을 미리 정해 두고 도구 호출 순서와 오류 처리, 후속 질문을 검사한다."""
import os
import sys
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from google.genai import types
import agent
from plan_tools import find_team, check_plan

SAFE = {"danger": False, "reason": "위험 보고 없음"}
EVIDENCE = {"text": "지침 원문", "source": "팀 지침", "article": "제1조"}
PUBLIC_KEYS = {"status", "message", "new_plan", "evidence", "tool_log", "history"}


def call(name, args, id=None):
    return types.Part(function_call=types.FunctionCall(name=name, args=args, id=id))


def response(*parts):
    return types.GenerateContentResponse(candidates=[
        types.Candidate(content=types.Content(role="model", parts=list(parts)))])


def final(status="handover", message="확인 결과 인계", plan=None):
    return response(types.Part(text=json.dumps({
        "status": status, "message": message, "new_plan": plan or []
    }, ensure_ascii=False)))


def exercise(*responses, message="현장 조건이 변경되었습니다.", history=None,
             safety=SAFE, handlers=None):
    model = Mock()
    model.generate_content.side_effect = list(responses)
    safety_fn = Mock(return_value=safety)
    tools = {
        "find_team": Mock(side_effect=find_team),
        "check_plan": Mock(side_effect=check_plan),
        "search_guideline": Mock(return_value={"found": True, "results": [EVIDENCE]}),
        "get_weather": Mock(return_value={
            "ok": True, "day": "목", "wind_ms": 4.2, "rain_prob": 20}),
    }
    tools.update(handlers or {})
    result = agent._run_agent(message, history if history is not None else [],
                              model=model, safety_fn=safety_fn, tools=tools)
    return result, model, tools, safety_fn


def selected(result):
    return [log for log in result["tool_log"] if log["tool"] != "check_danger"]


class GraphTests(unittest.TestCase):
    def test_safety_stops_before_model_and_lookup(self):
        result, model, tools, safety = exercise(safety={"danger": True, "reason": "위험"})
        self.assertEqual(set(result), PUBLIC_KEYS)
        self.assertEqual(result["status"], "stop_work")
        self.assertEqual(result["new_plan"], [])
        safety.assert_called_once()
        model.generate_content.assert_not_called()
        for tool in tools.values():
            tool.assert_not_called()

    def test_invalid_safety_result_fails_closed(self):
        result, model, _, _ = exercise(safety={"danger": "false", "reason": "?"})
        self.assertEqual(result["status"], "stop_work")
        self.assertIn(agent.CHECK_FAILED, result["message"])
        model.generate_content.assert_not_called()

    def test_safety_exception_fails_closed(self):
        with patch("agent._default_safety", side_effect=RuntimeError("secret")):
            result = agent.run_agent("메시지", [])
        self.assertEqual(result["status"], "stop_work")
        self.assertIn(agent.CHECK_FAILED, result["message"])
        self.assertNotIn("secret", str(result))

    def test_parallel_calls_and_thought_signature_roundtrip(self):
        team_call = call("find_team", {"equipment": "절단기", "day": "금"}, "t1")
        team_call.thought_signature = b"signature"
        result, model, tools, _ = exercise(
            response(team_call, call("search_guideline", {"question": "안전 지침"}, "t2")),
            response(call("get_weather", {"day": "목"}, "t3")), final())
        self.assertEqual(result["status"], "handover")
        self.assertEqual([x["tool"] for x in selected(result)],
                         ["find_team", "search_guideline", "get_weather"])
        self.assertEqual(result["evidence"], [EVIDENCE])
        tools["find_team"].assert_called_once_with(equipment="절단기", day="금")
        second = model.generate_content.call_args_list[1].kwargs["contents"]
        self.assertEqual(second[-2].parts[0].thought_signature, b"signature")
        returned = [p.function_response for p in second[-1].parts]
        self.assertEqual([r.id for r in returned], ["t1", "t2"])
        self.assertIn("3팀", json.dumps(returned[0].response, ensure_ascii=False))
        self.assertNotIn("signature", json.dumps(result, ensure_ascii=False))

    def test_error_then_corrected_argument(self):
        result, model, tools, _ = exercise(
            response(call("find_team", {"equipment": None, "day": "월"}, "bad")),
            response(call("find_team", {"equipment": None, "day": "목"}, "good")),
            final())
        self.assertEqual(len(selected(result)), 2)
        self.assertIn("error", selected(result)[0]["output"])
        tools["find_team"].assert_called_once_with(equipment=None, day="목")
        self.assertEqual(model.generate_content.call_count, 3)

    def test_unknown_tool_never_calls_save(self):
        with patch("agent.apply_plan") as save:
            result, _, _, _ = exercise(
                response(call("apply_plan", {"new_plan": []}, "bad")), final())
            save.assert_not_called()
        self.assertIn("error", selected(result)[0]["output"])

    def test_duplicate_id_is_not_executed_twice(self):
        c = call("find_team", {"equipment": None, "day": "목"}, "same")
        result, model, tools, _ = exercise(response(c), response(c), final())
        tools["find_team"].assert_called_once()
        self.assertEqual(result["status"], "handover")
        self.assertLessEqual(model.generate_content.call_count, 3)

    def test_repeated_arguments_new_id_no_progress(self):
        result, model, tools, _ = exercise(
            response(call("find_team", {"equipment": None, "day": "목"}, "a")),
            response(call("find_team", {"day": "목", "equipment": None}, "b")), final())
        tools["find_team"].assert_called_once()
        self.assertEqual(result["status"], "handover")
        self.assertLessEqual(model.generate_content.call_count, 3)

    def test_budget_parallel_overflow_and_final_result(self):
        many = [call("search_guideline", {"question": f"질문 {i}"}, f"id-{i}")
                for i in range(10)]
        result, model, tools, _ = exercise(response(*many), final(message="8번째 결과까지 확인"))
        self.assertEqual(len(selected(result)), 8)
        self.assertEqual(tools["search_guideline"].call_count, 8)
        contents = model.generate_content.call_args_list[1].kwargs["contents"]
        returned = [part.function_response for part in contents[-1].parts]
        self.assertEqual(len(returned), 10)
        self.assertIn("error", returned[-1].response)
        self.assertFalse(model.generate_content.call_args_list[1].kwargs["config"].tools)
        self.assertIn("8번째 결과까지 확인", result["message"])

    def test_budget_no_more_execution_even_if_model_asks(self):
        first = [call("search_guideline", {"question": str(i)}, str(i)) for i in range(8)]
        result, model, tools, _ = exercise(
            response(*first), response(call("find_team", {"equipment": None, "day": "목"})))
        tools["find_team"].assert_not_called()
        self.assertEqual(result["status"], "handover")
        self.assertEqual(model.generate_content.call_count, 2)

    def test_followup_keeps_budget_and_runs_safety_again(self):
        first, _, _, _ = exercise(
            response(*[call("search_guideline", {"question": str(i)}, str(i)) for i in range(7)]),
            response(call("ask_field", {"question": "언제까지인가요?"}, "ask")),
            final())
        # ask_field is selected call 8, so no further query can be requested.
        self.assertEqual(first["status"], "handover")
        second, model, tools, safety = exercise(
            final(), history=json.loads(json.dumps(first["history"])), message="추가 조건")
        safety.assert_called_once_with("추가 조건")
        self.assertFalse(model.generate_content.call_args.kwargs["config"].tools)
        for tool in tools.values():
            tool.assert_not_called()

    def test_ask_field_returns_need_info_and_new_incident_resets(self):
        first, _, _, _ = exercise(response(call("ask_field", {"question": "마감일은?"})))
        self.assertEqual(first["status"], "need_info")
        self.assertIn("마감일은?", first["message"])
        self.assertEqual(selected(first)[0]["tool"], "ask_field")
        next_result, model, _, safety = exercise(
            final(), history=first["history"], message="목요일")
        self.assertEqual(next_result["status"], "handover")
        safety.assert_called_once_with("목요일")
        self.assertTrue(model.generate_content.call_args.kwargs["config"].tools)
        fresh, _, _, _ = exercise(response(call("ask_field", {"question": "새 마감일?"})))
        self.assertEqual(fresh["status"], "need_info")

    def test_unvalidated_proposal_is_not_approvable(self):
        plan = [{"zone": "A", "team": "1팀", "day": "금", "part": "종일"}]
        result, _, _, _ = exercise(final("proposal", "수정안", plan))
        self.assertEqual(result["status"], "handover")
        self.assertEqual(result["new_plan"], [])
        self.assertIn("미검증", result["message"])

    def test_invalid_tool_result_never_becomes_evidence(self):
        result, _, _, _ = exercise(
            response(call("search_guideline", {"question": "지침"})), final(),
            handlers={"search_guideline": Mock(return_value={"found": True, "results": [{"text": "가짜"}]})})
        self.assertEqual(result["evidence"], [])
        self.assertIn("error", selected(result)[0]["output"])

    def test_tool_exception_redacted_and_model_can_continue(self):
        result, model, _, _ = exercise(
            response(call("search_guideline", {"question": "지침"})), final(),
            handlers={"search_guideline": Mock(side_effect=RuntimeError("private-key"))})
        self.assertNotIn("private-key", str(result))
        self.assertEqual(model.generate_content.call_count, 2)

    def test_malformed_final_hands_over(self):
        result, _, _, _ = exercise(response(types.Part(text="invalid json")))
        self.assertEqual(result["status"], "handover")
        self.assertEqual(result["new_plan"], [])

    def test_apply_plan_refuses_and_preserves_csv(self):
        file = Path(__file__).resolve().parents[1] / "data" / "plan.csv"
        before = hashlib.sha256(file.read_bytes()).digest()
        result = agent.apply_plan([])
        self.assertFalse(result["ok"])
        self.assertEqual(hashlib.sha256(file.read_bytes()).digest(), before)


    def test_equipment_omitted_and_null_deduplicated(self):
        result, _, tools, _ = exercise(response(
            call("find_team", {"day": "목"}),
            call("find_team", {"equipment": None, "day": "목"})), final())
        tools["find_team"].assert_called_once_with(equipment=None, day="목")
        self.assertIn("result", json.loads(selected(result)[0]["output"]))
        self.assertIn("error", json.loads(selected(result)[1]["output"]))

    def test_single_json_with_wrapping(self):
        obj = json.dumps({"status":"need_info","message":"요일?"})
        for wrapper in ("설명 {} 끝", "```\n{}\n```", "설명\n```JSON\n{}\n```"):
            with self.subTest(wrapper=wrapper):
                result, *_ = exercise(response(types.Part(text=wrapper.format(obj))))
                self.assertEqual(result["status"], "need_info")

    def test_multiple_json_objects_rejected(self):
        obj = json.dumps({"status":"need_info","message":"요일?"})
        result, *_ = exercise(response(types.Part(text=obj + obj)))
        self.assertEqual(result["status"], "handover")

    def test_missing_safety_stops_public_run(self):
        with patch.dict(sys.modules, {"safety": None}), patch("agent.genai.Client") as client:
            result = agent.run_agent("계획 확인", [])
        self.assertEqual(result["status"], "stop_work")
        self.assertIn(agent.CHECK_FAILED, result["message"])
        client.assert_not_called()

    def test_model_override_independent_of_safety_constant(self):
        with patch.dict(sys.modules, {"safety": None}), patch.dict(os.environ, {"GEMINI_MODEL":"offline"}):
            result, model, *_ = exercise(final())
        self.assertEqual(model.generate_content.call_args.kwargs["model"], "offline")
        self.assertEqual(result["message"], "확인 결과 인계")

    def test_missing_dependencies_no_model_execution(self):
        with patch.object(agent, "genai", None):
            result, model, *_ = exercise(final())
        self.assertEqual(result["status"], "handover")
        model.generate_content.assert_not_called()

    def test_no_unknown_arguments_passed_to_team(self):
        result, _, tools, _ = exercise(response(call("find_team", {"day":"금","extra":1})), final())
        tools["find_team"].assert_not_called()
        self.assertIn("error", selected(result)[0]["output"])


if __name__ == "__main__":
    unittest.main()
