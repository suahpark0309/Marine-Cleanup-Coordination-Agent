# 해양 쓰레기 수거 작전 조율 에이전트

광안리 해변 청소 중 생긴 문제를 문장으로 입력하면, AI가 필요한 도구를 스스로 골라 확인하고 수정 계획을 제안합니다. 마지막 결정은 담당자가 합니다.

## 파일과 담당

| 파일 | 담당 | 상태 |
|---|---|---|
| `agent.py` | 팀원 1 (역할 1 · 에이전트) | 빈 파일 |
| `rag.py`, `safety.py`, `evaluate.py`, `test_cases.csv` | 팀원 2 (역할 2 · RAG·안전) | 초안 있음 |
| `app.py`, `weather.py` | 팀원 3 (역할 3 · 화면) | 초안 있음 |
| `plan_tools.py`, `data/`, `docs/` | 팀원 4 (역할 4 · 데이터) | 초안 있음 |

빈 파일에는 담당을 적은 주석 한 줄만 있습니다.

## 시작하기

1. `pip install google-genai python-dotenv pandas streamlit`
2. `env_example.txt`를 복사해 이름을 `.env`로 바꾸고 제미나이 API 키를 넣습니다. 날씨 조회에는 기상청 키와 격자 좌표(`KMA_`로 시작하는 값)도 필요합니다. `.env`는 GitHub에 올리지 않습니다.
3. `python evaluate.py 가짜`로 연습 실행을 해 봅니다. `python evaluate.py 계산`은 계획 검사를 점검합니다. 옵션 없는 `python evaluate.py`는 `agent.py`가 채워진 뒤에 실행됩니다.
4. `python -m streamlit run app.py`로 화면을 엽니다. `agent.py`가 빈 파일인 동안에는 연결 오류가 나오므로, 시연 모드로 보려면 자기 컴퓨터에서 `agent.py`를 잠시 다른 폴더로 옮기고 실행합니다.

역할 2 코드의 자세한 사용법은 [역할2_사용법.md](역할2_사용법.md)에 있습니다.
