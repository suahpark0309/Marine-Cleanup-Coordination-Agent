"""Streamlit에 위험 단어가 포함된 메시지를 입력해 작업 중지 제안과 승인 버튼 표시 여부를 확인한다."""
from importlib.util import find_spec
from pathlib import Path
import unittest


@unittest.skipUnless(find_spec("streamlit"), "Streamlit 필요")
class AgentUI(unittest.TestCase):
    def test_real_agent_keyword_stops_without_approval(self):
        from streamlit.testing.v1 import AppTest
        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "app.py"), default_timeout=15).run()
        self.assertFalse(app.error)
        app.text_area[0].input("현장에 주사기가 있습니다.")
        next(b for b in app.button if b.label == "수정안 요청").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["result"]["status"], "stop_work")
        self.assertFalse(any(b.label == "승인" for b in app.button))
