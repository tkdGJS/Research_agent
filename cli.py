"""명령행 옵션, 질문 입력 및 실행 로그."""
import argparse
import os
import sys


def read_question(argument, encoding):
    """터미널에서 잘린 글자를 모델로 보내지 않는다. 잘못된 줄은 다시 받는다."""
    while True:
        if argument is not None:
            raw = os.fsencode(argument)
        else:
            print("질문 (Enter로 DistServe 예제 실행)> ", end="", flush=True)
            raw = sys.stdin.buffer.readline()
            if not raw:
                raise SystemExit("입력이 종료됐습니다.")
        try:
            return raw.decode(encoding).strip()
        except UnicodeDecodeError as exc:
            tip = (f"[입력 오류] {encoding}로 읽을 수 없는 바이트가 있습니다(위치 {exc.start}). "
                   "질문 전체를 다시 붙여넣으세요. CP949 터미널이면 --input-encoding cp949 옵션을 사용하세요.")
            if argument is not None or not sys.stdin.isatty():
                raise SystemExit(tip) from None
            print(tip, file=sys.stderr)


def print_trace(trace):
    if trace:
        print("\n[실제 Tool 실행 내역]")
        for i,(name,q,via,count) in enumerate(trace,1):
            unit = "개 조각" if name in ("search_local", "search_codegraph") else "편"
            result = f"{count}{unit}" if isinstance(count, int) else count
            print(f"{i}. {name}(query={q!r}) · {via} · {result}")


def make_parser():
    ap=argparse.ArgumentParser(description="LangGraph 논문 검색 · arXiv + USENIX / --root 로컬 코드 RAG")
    ap.add_argument("question",nargs="?")
    ap.add_argument("--provider",choices=["ollama","vllm","openai"],default="ollama")
    ap.add_argument("--model")
    ap.add_argument("--source",choices=["auto","usenix","arxiv","both"],default="auto")
    ap.add_argument("--query",help="영어 검색어 직접 지정. 도구 선택 LLM 생략, 출처 미지정 시 둘 다")
    ap.add_argument("--limit",type=int,default=5,help="출처별 목록 편수(기본 5, 최대 100)")
    ap.add_argument("--all-usenix",action="store_true",help="USENIX 검색 일치 항목 전부 표시")
    ap.add_argument("--latest",metavar="TOPIC",help="영어 검색어 지정 및 최신순 정렬")
    ap.add_argument("--timeout",type=int,default=600)
    ap.add_argument("--list-only",action="store_true",help="최종 요약 생략")
    ap.add_argument("--plan",action="store_true",help="도구 선택만 확인")
    ap.add_argument("--check",action="store_true",help="모델 없이 검색 확인. 기본 DistServe")
    ap.add_argument("--self-test",action="store_true",help="네트워크 없는 모의 테스트")
    ap.add_argument("--input-encoding",choices=["utf-8","cp949"],default="utf-8")
    paths = ap.add_mutually_exclusive_group()
    paths.add_argument("--index", help="폴더의 ChromaDB 색인을 새로 구축")
    ap.add_argument("--update", action="store_true", help="--index에서 변경 사항만 갱신")
    paths.add_argument("--root", help="지정한 로컬 폴더만 검색")
    ap.add_argument("--retriever", choices=["rag","codegraph","hybrid","auto"],
                    help="로컬 검색 방식 (기본 rag)")
    ap.add_argument("--llm-tool",action="store_true",help="로컬 검색어를 Ollama Tool Call로 추가 생성")
    ap.add_argument("--keyword",action="store_true",help="임베딩 생략")
    ap.add_argument("--reindex",action="store_true",help="로컬 벡터 캐시 재생성")
    ap.add_argument("--top-k",type=int,default=4,help="로컬 근거 조각 수")
    evaluation = ap.add_argument_group("로컬 검색 비교 평가")
    evaluation.add_argument("--evaluate", metavar="CASES.json", help="정답셋 평가 (기본 네 검색 방식 모두 실행)")
    evaluation.add_argument("--judge-model", help="채점용 로컬 Ollama 모델 (기본 답변 모델)")
    evaluation.add_argument("--eval-output", metavar="FILE.json", help="새 평가 보고서 경로")
    evaluation.add_argument("--repeat", type=int, default=1, help="각 평가 질문 반복 횟수")
    return ap
