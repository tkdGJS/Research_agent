# Research Agent

시스템 연구를 위한 Python 명령줄 도구입니다. **논문을 찾고, 로컬 저장소에서 관련 구현을 찾아 한국어로 질문할 수 있습니다.** 논문 검색은 arXiv와 USENIX를 지원하며, 코드 검색은 답변의 근거가 된 파일 경로와 줄 번호를 함께 표시합니다.

예를 들어 KV 캐시 관리 기법을 조사한다면, 먼저 관련 논문을 찾고 이어서 분석할 저장소의 스케줄러가 메모리를 회수하는 조건을 확인할 수 있습니다.

```bash
python main.py "arXiv와 USENIX에서 KV cache 관리 기법을 다룬 논문을 찾아줘"
python main.py --root ./my-project "스케줄러가 KV cache 블록을 회수하는 조건은 뭐야?"
```

## 요청 처리 구조

[main.py](main.py)가 명령행 옵션으로 실행 경로를 결정합니다. 논문 검색과 로컬 질의에서는 [LangGraph 워크플로우](agent.py)가 검색 계획, 검색 결과, 답변을 상태로 전달합니다.

```text
python main.py
├── 논문 검색 (기본)
│   ├── 검색어와 출처 선택
│   ├── arXiv 또는 USENIX 검색 (두 출처 동시 지정 가능)
│   └── 논문 목록과 링크 출력 → 한국어 요약
│
├── 로컬 색인 구축 (--index DIR)
│   ├── 소스코드와 문서 탐색 → 텍스트 조각으로 분할
│   ├── Ollama로 각 조각의 임베딩 생성
│   └── ChromaDB에 벡터, 원문, 파일 경로와 줄 번호 저장
│
└── 로컬 코드 질의 (--root DIR)
    ├── 질문과 관련된 코드 조각 검색
    ├── 근거 파일 경로와 줄 번호 출력
    └── 검색한 코드를 바탕으로 한국어 답변 생성
```

### 로컬 질문 한 건의 처리 과정

LangGraph가 검색 방식을 선택하고, 각 도구가 돌려준 코드 조각을 모아 답변 모델에 전달합니다. ChromaDB와 CodeGraph는 각각 독립된 인덱스를 사용합니다.

```text
질문 + --root DIR
  │
  ├─ select · 검색 전략 결정
  │  ├── rag (기본) / codegraph / hybrid → 지정한 방식 사용
  │  └── auto → Ollama가 검색 방식과 영어 검색어를 함께 선택
  │
  ├─ 검색 · hybrid에서는 두 노드를 병렬 실행
  │  ├── vector → search_local
  │  │   ├── Ollama 질문 임베딩 → ChromaDB HNSW 검색
  │  │   ├── 파일명, 함수 정의, 본문 키워드 검색
  │  │   └── RRF로 순위 통합 → vector_rows
  │  └── codegraph → search_codegraph
  │      ├── 영문 심볼 검색 → 정의 위치 확인
  │      ├── 직접 호출하는 함수와 호출되는 함수 조회
  │      └── 지정한 폴더 안의 소스 발췌 → graph_rows
  │
  ├─ merge · 두 결과를 번갈아 선택하고 중복 제거 → rows
  │  └── 검색 결과가 없거나 --list-only 사용 시 종료
  │
  └─ answer · 원본 질문과 근거를 Ollama에 전달
     └── 답변 형식과 한국어 사용 여부 검사 (실패 시 1회 재시도)
```

**결과 병합**은 CodeGraph 결과부터 시작합니다. 최종 근거는 기본 4개이며 `--top-k`로 1~8개를 지정합니다. 코드 본문 합계는 최대 8,000자로 제한합니다. 파일 경로와 줄 번호는 원본에서 근거를 확인하는 데 사용합니다.

**검색 순위**는 코드 본문, 파일명, 함수·클래스 정의를 이용한 키워드 검색과 벡터 검색을 결합해 정합니다. RRF(Reciprocal Rank Fusion)는 각 검색에서 높은 순위에 오른 조각에 더 많은 점수를 줍니다. 기본적으로 상위 4개 조각을 답변 모델에 전달합니다.

**근거 확인**이 필요하면 `--list-only`로 모델에 전달할 발췌문을 먼저 볼 수 있습니다. 현재 그래프는 검색 결과가 있으면 답변 단계로 넘어갑니다. 질문에 필요한 구현이 빠져 있어도 자동으로 재검색하지 않습니다.

## 시작하기

Linux에서 Python 3.12와 로컬 Ollama 서버를 사용하는 예시입니다. 저장소 루트에서 실행하세요.

```bash
python3.12 -m venv .venv-research
source .venv-research/bin/activate
python -m pip install -r requirements.txt
python main.py --self-test
```

### 모델 없이 검색 확인하기

이 저장소의 도구 디렉토리에서 키워드를 검색하고, 두 논문 출처에서 DistServe를 조회합니다. 논문 조회에는 인터넷 연결이 필요합니다.

```bash
python main.py --root ./tools --check "search_local"
python main.py --check --source both --query "DistServe"
```

### 로컬 코드에 질문하기

Ollama가 실행 중인 환경에서 기본 답변 모델과 임베딩 모델을 준비합니다.

```bash
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
```

아래 예시는 이 저장소의 `tools` 폴더를 사용합니다. 다른 프로젝트를 분석하려면 `./tools`를 해당 디렉토리 경로로 바꾸세요.

```bash
# 최초 색인
python main.py --index ./tools

# 검색 근거 확인
python main.py --root ./tools --list-only "search_local"

# 코드 기반 질의
python main.py --root ./tools --top-k 6 "search_local은 두 검색 순위를 어떻게 합쳐?"

# 파일을 수정하거나 삭제한 뒤 색인 갱신
python main.py --index ./tools --update
```

| 사용 방식 | 변경 사항이 반영되는 시점 |
|---|---|
| `--index DIR`로 미리 구축 | 마지막 색인을 재사용합니다. `--index DIR --update`로 변경된 조각을 임베딩하고 사라진 조각을 삭제합니다. |
| 처음부터 `--root DIR`만 사용 | 검색할 때마다 폴더를 확인하고 변경된 조각을 반영합니다. |
| `--root DIR --keyword` | 실행 시점의 파일을 직접 읽어 키워드로 검색합니다. |

색인에는 코드 원문, 상대 경로, 줄 번호와 임베딩이 포함됩니다. ChromaDB는 `~/.cache/paper-agent-local/chroma/` 아래에 폴더와 임베딩 모델별로 데이터를 저장합니다. 숨김 파일, 심볼릭 링크, 2MB 초과 파일과 일부 민감 파일은 탐색에서 제외합니다.

### CodeGraph로 함수 호출 관계 찾기

| `--retriever` | 적합한 질문 | 동작 |
|---|---|---|
| `rag` | 프로젝트 개요, 문서에 설명된 개념 | ChromaDB와 키워드 검색을 결합합니다. |
| `codegraph` | 특정 함수를 어디서 호출하는가? | CodeGraph CLI에서 심볼과 직접 호출 관계를 조회합니다. |
| `hybrid` | 문서에서 설명한 정책을 코드에서 어떻게 구현했는가? | 두 검색을 병렬 실행합니다. CodeGraph를 사용할 수 없으면 RAG 결과로 계속합니다. |
| `auto` | 질문마다 검색 방식을 선택하고 싶은 경우 | Ollama가 도구 호출 한 번으로 전략과 검색어를 정합니다. 선택에 실패하면 hybrid로 진행합니다. |

CodeGraph를 쓰려면 `codegraph` CLI가 실행 경로에 있어야 합니다. 대상 프로젝트 또는 상위 폴더에 기존 인덱스가 있으면 재사용합니다. 새로 구축하려면 해당 프로젝트에서 아래 명령을 실행하세요.

```bash
codegraph init .
codegraph status .
# 소스 변경 후 인덱스 동기화
codegraph sync .
```

Research Agent 루트에서 다음과 같이 실행합니다. 예시는 `scheduled_prefill_reclaim_blocks`가 있는 저장소를 가정합니다. 경로와 심볼을 분석 대상에 맞게 변경하세요.

```bash
# 모델 호출 없이 정의와 호출 위치 확인
python main.py --root ./my-project --retriever codegraph --check "scheduled_prefill_reclaim_blocks"

# 문서와 구현을 함께 검색해 한국어로 답변
python main.py --root ./my-project --retriever hybrid --top-k 6 "vendor_v8의 리클레임 정책은 어떻게 동작해?"

# 검색 방식을 자동 선택하고 답변 생성 전 근거만 표시
python main.py --root ./my-project --retriever auto --list-only "scheduled_prefill_reclaim_blocks를 어디서 호출해?"
```

CodeGraph는 영문 식별자 후보를 최대 5개 검색하고 상위 정의 2개의 호출 관계를 조회합니다. 한국어 질문에 심볼이 없으면 `--llm-tool`로 영어 검색어를 생성할 수 있습니다. `--check`는 모델 호출을 생략하므로 auto에서는 키워드와 CodeGraph를 함께 사용합니다.

상위 인덱스를 사용해도 최종 근거는 `--root` 내부 파일로 제한합니다. `--index`와 `--update`는 ChromaDB를 관리하며 CodeGraph는 별도로 동기화합니다.

### 논문 검색하기

```bash
# 자연어 질문에서 출처와 검색어 선택
python main.py "OSDI에서 LLM serving 관련 논문을 찾아줘"

# 영어 검색어를 직접 지정하고 두 출처에서 목록만 조회
python main.py --source both --query "KV cache" --list-only

# 검색 도구를 실행하기 전에 계획만 확인
python main.py --plan "USENIX에서 메모리 관리 논문을 찾아줘"
```

논문 모드는 Ollama, vLLM, OpenAI를 지원합니다. `--provider`와 `--model`로 선택할 수 있습니다. 로컬 코드 모드는 로컬 Ollama를 사용합니다. 전체 옵션은 `python main.py --help`에서 확인할 수 있습니다.

## 로컬 검색 비교 평가

### RAG, CodeGraph, Hybrid 비교

[compare_retrievers.sh](compare_retrievers.sh)는 세 가지 고정 모드에 동일한 정답셋과 K를 적용하고 지표별로 결과를 나란히 출력합니다. 각 질문을 세 모드에서 실행한 뒤 로컬 모델로 채점합니다. `--from-report`를 사용하면 저장된 JSON에서 세 열만 읽어 모델 호출 없이 표를 다시 볼 수 있습니다.

```bash
./compare_retrievers.sh --root ../zoneatten_gpu/spanmux --judge-model qwen3:4b --eval-output results.json
./compare_retrievers.sh --from-report results.json
```

기본 정답셋은 `eval/spanmux.json`입니다. `--evaluate FILE.json`으로 다른 정답셋을 지정할 수 있습니다. `--llm-tool`을 추가하면 세 모드 모두 검색어를 모델로 생성하고 인자 정확도를 평가합니다. 고정 모드의 도구 선택 정확도는 `N/A`입니다. 실행 옵션은 `./compare_retrievers.sh --help`로 확인하세요.

### 자동 선택까지 포함한 평가

동일한 질문과 근거 개수로 `rag`, `codegraph`, `hybrid`, `auto`를 순차 실행합니다. [예제 정답셋](eval/spanmux.json)은 spanmux의 문서, 함수 호출 관계, 문서와 구현의 일치 여부를 묻는 세 질문입니다. 해당 소스와 두 인덱스가 준비된 환경에서 실행하세요.

```bash
python main.py --root ../zoneatten_gpu/spanmux --evaluate eval/spanmux.json --top-k 4 --judge-model qwen3:4b
```

- `--retriever hybrid`를 추가하면 한 방식만 평가합니다. `--repeat 3`은 질문과 검색 방식의 각 조합을 세 번 실행합니다. 질문마다 먼저 실행하는 방식을 바꿉니다.
- `--judge-model`에 로컬 Ollama 채점 모델을 지정합니다. 생략하면 답변 모델을 사용합니다. 모든 요청을 마친 뒤 생성된 답변마다 별도로 한 번 채점합니다.
- 질문, 실제 도구 호출, 발췌문, 답변, 판정 근거와 집계를 `~/.cache/paper-agent-local/evaluations/`에 JSON으로 저장합니다. `--eval-output FILE.json`으로 새 파일 경로를 지정할 수 있습니다. 각 실행과 채점이 끝날 때 저장하며 전체 집계가 끝나면 `complete`가 참이 됩니다.

다른 프로젝트는 정답셋을 복사해 `id`, `question`, `strategy`, `query_terms`, `reference`, `evidence`를 작성하세요. 근거마다 `--root` 기준 상대 경로 `file`, 1부터 시작하는 줄 번호 `line`, 해당 줄의 핵심 문자열 `contains`가 필요합니다. 평가 전에 현재 파일과 대조합니다. 선택 항목 `answer_terms`에는 답변에 반드시 들어가야 할 정확한 식별자를 지정합니다. 정답셋과 보고서는 검색 폴더 밖에 두세요.

| 지표 | 측정 기준 |
|---|---|
| Task Success Rate | 기준 답변의 핵심 내용을 충족한다고 판정되고 필수 식별자가 모두 일치한 비율. 검색 결과 없음과 답변 생성 실패는 0점 |
| Tool Selection Accuracy | `auto`에서 모델이 제안한 검색 전략과 정답 전략의 일치율. 기본값으로 대체된 선택은 오답 |
| Tool Argument Accuracy | `auto` 또는 `--llm-tool`에서 모델이 생성한 검색어에 `query_terms`의 필수 용어가 모두 포함된 비율. 영문 대소문자는 무시 |
| Recall@K | 최종 상위 K개 발췌에서 찾은 서로 다른 정답 위치 수 ÷ 전체 정답 위치 수 |
| Faithfulness | 채점 모델이 추출한 사실 주장 중 제공한 발췌에서 뒷받침하는 구절을 확인한 비율 |
| Citation Correctness | 답변의 인용 중 해당 번호의 발췌가 연결된 주장을 뒷받침하는 비율. 같은 번호도 등장 위치별로 계산하며 사실 주장에 인용이 전혀 없으면 0점 |
| E2E Latency | 질문별 검색 계획부터 최종 답변까지 경과 시간(ms). 평균, 중앙값, p95 기록. 모델 로드와 요청 중 발생한 색인 작업 포함 |
| Token Usage | 모델이 보고한 입력·출력 토큰 합계. 도구 선택과 재시도 포함. 임베딩 토큰과 채점 비용(`judge_usage`)은 별도 기록 |

점수는 질문별로 계산한 뒤 각 모드에서 평균을 냅니다. 괄호는 유효 표본 수입니다. 고정 모드의 도구 선택처럼 해당하지 않는 지표, 채점 오류가 발생한 항목, 모델이 보고하지 않은 토큰 수는 평균에서 제외합니다. 채점 모델의 주장 분해와 의미 판정에는 오류가 있을 수 있으므로 `records[].review`의 판단을 `answer`, `rows`와 함께 확인하세요.

## 코드 안내

| 파일 | 역할 |
|---|---|
| [main.py](main.py) · [cli.py](cli.py) | 명령행 인자 처리와 실행 모드 선택 |
| [agent.py](agent.py) | LangGraph 상태, 노드, 조건부 분기와 도구 실행 |
| [routing.py](routing.py) · [tools/registry.py](tools/registry.py) | 검색어와 출처 선택, 도구 등록 및 호출 스키마 |
| [tools/local.py](tools/local.py) | 파일 분할, ChromaDB 색인, 하이브리드 검색과 순위 통합 |
| [tools/codegraph.py](tools/codegraph.py) · [tools/context.py](tools/context.py) | 심볼과 호출 관계 조회, 경로 제한, 근거 병합 |
| [tools/arxiv.py](tools/arxiv.py) · [tools/usenix.py](tools/usenix.py) | 논문 출처별 검색과 결과 처리 |
| [llm.py](llm.py) | Ollama 요청, 근거 기반 프롬프트 구성과 답변 검증 |
| [tools/evaluate.py](tools/evaluate.py) · [tools/grading.py](tools/grading.py) · [tools/metrics.py](tools/metrics.py) | 평가 실행, 주장과 인용 검증, 시간과 토큰 집계 |
