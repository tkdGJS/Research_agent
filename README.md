# Research Agent

Python 3.12에서 실행하는 논문 검색 및 로컬 코드 RAG 프로젝트입니다. 기존 단일 파일은 필요하지 않습니다.

## 시작

압축을 푼 research_agent 폴더에서 실행합니다. 기존 가상환경에 패키지가 설치되어 있으면 설치 단계는 생략하세요.

```bash
source ~/research-agent/.venv312/bin/activate
python main.py --self-test
python main.py --help
```

새 가상환경은 아래처럼 준비할 수 있습니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
```

## 호출 예시

```bash
# 모델 없이 tools 폴더에서 함수 정의와 줄 번호 확인
python main.py --root ./tools --check "search_usenix"
# Ollama가 로컬 검색어를 생성한 후 코드 근거로 답변
python main.py --root ./tools --llm-tool "검색 결과의 연도를 어떻게 처리해?"
# 인덱스를 만들지 않고 키워드로만 검색한 후 답변
python main.py --root ~/research-agent --keyword "search_local은 어떻게 동작해?"
# LLM이 선택한 논문 도구만 확인
python main.py --plan "arXiv와 OSDI에서 DistServe를 찾아줘"
# 모델 없이 USENIX 검색. DBLP 및 USENIX 링크 정보 사용
python main.py --source usenix --query DistServe --check --all-usenix
# 논문 두 출처를 검색하고 답변
python main.py --provider ollama "arXiv와 USENIX에서 LLM 서빙 논문을 검색해줘"
```

## 파일을 수정할 때

| 작업 | 파일 |
|---|---|
| 프로그램 시작, 모드 분기와 종료 | main.py |
| 인자, 한글 입력과 실행 내역 표시 | cli.py |
| LangGraph 노드, 도구 실행과 결과 조합 | agent.py |
| 질문별 출처 선택, 호출 인자 검증 | routing.py |
| 모델 요청, 스트리밍과 답변 프롬프트 | llm.py |
| 도구 실행 함수 및 모델용 스키마 등록 | tools/registry.py |
| arXiv 검색 | tools/arxiv.py |
| DBLP 페이지 순회, USENIX 링크 검증 및 초록 추출 | tools/usenix.py |
| 파일 탐색, 청킹, 키워드와 벡터 검색 | tools/local.py |
| 논문 검색 HTTP 제한과 공통 검색어 처리 | tools/web.py |
| 네트워크 없는 테스트 | tests/test_agent.py |

새 논문 도구를 추가하려면 tools에 파일을 만들고 기존 검색 함수의 인자와 응답 형식을 따르세요.
tools/registry.py의 TOOLS와 DESCRIPTIONS에 함수를 등록하면 SCHEMAS에 포함됩니다.
routing.py의 SYSTEM과 requested, cli.py의 --source 선택지, agent.py의 실행·근거 선택 규칙과 테스트도 확인하세요.
현재 both는 기존 두 논문 출처를 기준으로 설계했습니다. 로컬 검색은 별도 LOCAL_TOOLS와 LOCAL_SCHEMA로 분리합니다.

## 동작 범위

- --root는 로컬 Ollama만 허용하며 논문 검색을 실행하지 않습니다. 로컬 검색 기본값은 질문 직접 사용입니다. --llm-tool로 검색어 추출을 모델에 요청할 수 있습니다.
- --plan은 선택 결과만 출력합니다. 실행한 도구 이름, 검색어, 선택 방식, 결과 수는 종료 시 표시됩니다. 로그에 검색어가 보이므로 비밀값을 입력하지 마세요.
- 로컬 검색은 지정한 폴더의 UTF-8 코드와 텍스트를 읽습니다. 숨김 파일과 심볼릭 링크, 일부 민감 파일, 2MB 초과 파일은 제외합니다. 민감정보 필터는 완전하지 않으므로 공개 가능한 디렉터리만 지정하세요.
- 벡터는 ~/.cache/paper-agent-local 아래 SQLite에 저장합니다. --reindex는 벡터를 다시 만듭니다. 임베딩 실패 시 키워드 검색을 사용합니다.
- USENIX는 연도 필터 없이 DBLP에 등록된 USENIX 원문 링크를 검색합니다. 색인과 페이지 한도에 따른 누락이 가능합니다. 기본 목록은 출처별 5편, 요약은 최대 4편입니다.
- --self-test는 외부 API와 임베딩을 모의 처리합니다. 실제 검색은 네트워크와 해당 서비스가 필요합니다.
