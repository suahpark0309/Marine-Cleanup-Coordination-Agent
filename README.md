# 해양 쓰레기 수거 작전 조율 에이전트

광안리 해변 청소 중 생긴 문제를 문장으로 입력하면, AI가 필요한 도구를 스스로 골라 확인하고 수정 계획을 제안합니다. 마지막 결정은 담당자가 합니다.

## 파일과 담당

| 파일 | 담당 | 상태 |
|---|---|---|
| `agent.py` | 팀원 1 (역할 1 · 에이전트) | 빈 파일 |
| `rag.py`, `safety.py`, `evaluate.py`, `test_cases.csv` | 팀원 2 (역할 2 · RAG·안전) | 초안 있음 |
| `app.py`, `weather.py` | 팀원 3 (역할 3 · 화면) | 빈 파일 |
| `plan_tools.py`, `data/`, `docs/` | 팀원 4 (역할 4 · 데이터) | 빈 파일 |

빈 파일에는 담당을 적은 주석 한 줄만 있습니다. `data/`와 `docs/`의 파일은 그 줄을 지우고 내용을 넣어 주세요. 주석이 남아 있으면 표를 제대로 읽을 수 없습니다.

## 시작하기

1. `pip install google-genai python-dotenv`
2. `env_example.txt`를 복사해 이름을 `.env`로 바꾸고 제미나이 API 키를 넣습니다. `.env`는 GitHub에 올리지 않습니다.
3. `python evaluate.py 가짜`로 연습 실행을 해 봅니다. `agent.py`와 `plan_tools.py`가 채워지기 전에는 이 연습 모드만 끝까지 실행됩니다.

역할 2 코드의 자세한 사용법은 [역할2_사용법.md](역할2_사용법.md)에 있습니다.
