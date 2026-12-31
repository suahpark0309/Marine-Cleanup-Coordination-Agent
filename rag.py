"""역할 2: 지침 검색 (RAG)

docs/ 폴더의 지침 문서에서 질문과 뜻이 비슷한 부분을 찾아, 글을 고치지 않고 출처와 함께 돌려줍니다.

문서(.txt) 모양:  1줄 법 이름 / 2줄 조항 번호와 제목 / 3줄 확인한 날짜 / 4줄부터 조항 내용

실행 방법
  python rag.py                  문서를 제대로 읽었는지 확인 (API를 쓰지 않음)
  python rag.py "질문"           검색해 보기
  python rag.py 기준             MIN_SCORE를 얼마로 할지 점수 비교
"""
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
DOCS_DIR = HERE / "docs"
CACHE_FILE = HERE / "embeddings.json"  # 한 번 만든 임베딩을 저장해 두는 파일

# 모델 이름 확인: https://ai.google.dev/gemini-api/docs/models
EMBED_MODEL = "gemini-embedding-2"
EMBED_SIZE = 768

TOP_K = 3         # 최대 몇 개를 돌려줄지
MIN_SCORE = 0.60  # 임시 값입니다. 문서 5개가 모이면 `python rag.py 기준`으로 정하세요.
MAX_CHARS = 600   # 한 조항이 이보다 길면 ①②③ 항 단위로 나눔

# `python rag.py 기준`에서 쓰는 질문입니다. 모은 문서에 맞게 고치세요.
QUESTIONS_IN_DOCS = [
    "엉킨 폐그물 작업 주의사항",
    "정체를 모르는 통을 발견하면 어떻게 해야 하나요",
    "작업할 때 어떤 보호구를 써야 하나요",
]
QUESTIONS_NOT_IN_DOCS = [
    "김치찌개 맛있게 끓이는 법",
    "야구 경기 규칙",
    "주차장 요금은 얼마인가요",
]

# "제32조(보호구의 지급 등)"처럼 조항이 시작되는 줄
ARTICLE_LINE = re.compile(r"^\s*(제\d+조(?:의\d+)?\s*\([^)\n]+\))(?=\s|[①-⑳]|$)", re.M)
DATE_LINE = re.compile(r"\d{4}\s*[-./년]\s*\d{1,2}")


# ---------- 1. 문서 읽고 나누기 ----------

def read_text(path):
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp949")  # 윈도우 메모장의 옛 저장 형식


def split_article(text):
    """긴 조항을 ①②③ 항 단위로 나눕니다. 글은 바꾸지 않습니다."""
    text = text.strip()
    if len(text) <= MAX_CHARS:
        return [text] if text else []
    parts = re.split(r"(?m)(?=^\s*[①-⑳])|(?<=\))\s*(?=①)", text)
    return [p.strip() for p in parts if p.strip()]


def load_chunks():
    """docs/의 모든 문서를 조각 목록으로 바꿉니다. 모양이 틀린 파일은 알리고 건너뜁니다."""
    chunks = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        try:
            lines = read_text(path).strip().splitlines()
        except (UnicodeDecodeError, OSError) as e:
            print(f"[rag] {path.name}: 읽을 수 없어 건너뜁니다. ({e})")
            continue
        if (len(lines) < 4 or not re.search(r"제\s*\d+\s*조", lines[1])
                or not DATE_LINE.search(lines[2])):
            print(f"[rag] {path.name}: 1줄 법 이름, 2줄 조항, 3줄 날짜, 4줄부터 내용이어야 합니다. 건너뜁니다.")
            continue

        source, article = lines[0].strip(), lines[1].strip()
        body = "\n".join(lines[3:])

        # 한 파일에 조항이 여러 개면 조항마다 나누고, 각각의 조항 번호를 붙입니다.
        marks = list(ARTICLE_LINE.finditer(body))
        first = marks[0].start() if marks else len(body)
        pieces = [(article, body[:first])]
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
            pieces.append((m.group(1), body[m.start():end]))

        for name, piece in pieces:
            for text in split_article(piece):
                if text != name:  # 제목만 있는 조각은 버림
                    chunks.append({"text": text, "source": source, "article": name})
    return chunks


# ---------- 2. 임베딩: 글을 숫자 목록으로 바꾸기 ----------

def embed(texts):
    from google import genai
    from google.genai import types

    load_dotenv(HERE / ".env")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(".env 파일에 GEMINI_API_KEY가 없습니다.")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(
        timeout=30_000, retry_options=types.HttpRetryOptions(attempts=3)))

    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        # 글마다 Content로 따로 감싸야 글 하나에 숫자 목록 하나가 나옵니다.
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=[types.Content(parts=[types.Part(text=t)]) for t in batch],
            config=types.EmbedContentConfig(output_dimensionality=EMBED_SIZE),
        )
        if len(result.embeddings) != len(batch):
            raise RuntimeError("보낸 글과 받은 임베딩의 개수가 다릅니다.")
        vectors += [e.values for e in result.embeddings]
    return vectors


def embed_chunks(chunks):
    """문서 조각의 임베딩을 돌려줍니다. 새로 생긴 조각만 제미나이에 보냅니다."""
    try:
        cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    texts = [f"title: {c['source']} {c['article']} | text: {c['text']}" for c in chunks]
    keys = [hashlib.sha256(f"{EMBED_MODEL}/{EMBED_SIZE}/{t}".encode()).hexdigest() for t in texts]

    new = {k: t for k, t in zip(keys, texts) if k not in cache}
    if new:
        cache.update(zip(new, embed(list(new.values()))))
        cache = {k: cache[k] for k in keys}  # 지운 문서의 임베딩은 버림
        CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
    return [cache[k] for k in keys]


def similarity(a, b):
    """두 숫자 목록이 얼마나 비슷한지 (1에 가까울수록 비슷함)"""
    size = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


# ---------- 3. 검색 ----------

def rank(question):
    """모든 조각에 점수를 매겨 높은 순서로 돌려줍니다."""
    chunks = load_chunks()
    if not chunks:
        print("[rag] docs/ 폴더에 쓸 수 있는 문서가 없습니다.")
        return []
    vectors = embed_chunks(chunks)
    q = embed([f"task: search result | query: {question}"])[0]
    scored = [(similarity(q, v), c) for v, c in zip(vectors, chunks)]
    return sorted(scored, key=lambda x: x[0], reverse=True)


def search_guideline(question):
    """질문과 비슷한 지침을 찾습니다. 못 찾으면 {"found": False, "results": []}

    제미나이 호출이 실패해도 멈추지 않고 '못 찾음'으로 돌려주며, 이유는 터미널에 남깁니다.
    """
    if not str(question or "").strip():
        return {"found": False, "results": []}
    try:
        ranked = rank(question)
    except Exception as e:
        print(f"[rag] 검색 실패(문서에 없다는 뜻이 아님): {e}")
        return {"found": False, "results": []}
    results = [chunk for score, chunk in ranked[:TOP_K] if score >= MIN_SCORE]
    return {"found": bool(results), "results": results}


# ---------- 4. 직접 실행할 때 ----------

def compare_scores():
    best = {}
    for label, questions in (("문서에 있음", QUESTIONS_IN_DOCS), ("문서에 없음", QUESTIONS_NOT_IN_DOCS)):
        best[label] = []
        for q in questions:
            ranked = rank(q)
            if not ranked:
                return
            best[label].append(ranked[0][0])
            print(f"{label}  {ranked[0][0]:.3f}  {q}  ->  {ranked[0][1]['article']}")
    low, high = min(best["문서에 있음"]), max(best["문서에 없음"])
    if low > high:
        print(f"\nMIN_SCORE를 {(low + high) / 2:.2f}로 바꾸세요. (지금 {MIN_SCORE})")
    else:
        print("\n점수가 겹칩니다. '문서에 있음' 질문의 답이 정말 문서에 있는지 먼저 확인하세요.")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    arg = " ".join(sys.argv[1:])
    if not arg:
        found = load_chunks()
        for c in found:
            print(f"- {c['source']} / {c['article']} / {len(c['text'])}자 / {c['text'][:30]!r}")
        print(f"조각 {len(found)}개를 읽었습니다.")
    elif arg == "기준":
        compare_scores()
    else:
        top = rank(arg)[:TOP_K]
        for score, c in top:
            mark = "사용" if score >= MIN_SCORE else "기준 미달"
            print(f"\n[{score:.3f} {mark}] {c['source']} {c['article']}\n{c['text']}")
        if not any(score >= MIN_SCORE for score, _ in top):
            print("\n근거 없음")
