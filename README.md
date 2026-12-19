# Research Agent

시스템 연구를 위한 Python 명령줄 도구입니다. **논문을 찾고, 로컬 저장소에서 관련 구현을 찾아 한국어로 질문할 수 있습니다.** 논문 검색은 arXiv와 USENIX를 지원하며, 코드 검색은 답변의 근거가 된 파일 경로와 줄 번호를 함께 표시합니다.

예를 들어 KV 캐시 관리 기법을 조사한다면, 먼저 관련 논문을 찾고 이어서 분석할 저장소의 스케줄러가 메모리를 회수하는 조건을 확인할 수 있습니다.

```bash
python main.py "arXiv와 USENIX에서 KV cache 관리 기법을 다룬 논문을 찾아줘"
python main.py --root ./my-project "스케줄러가 KV cache 블록을 회수하는 조건은 뭐야?"
```

## 요청 처리 구조

[main.py](main.py)가 명령행 옵션으로 실행 경로를 결정합니다. 논문 검색과 로컬 질의에서는 [LangGraph 워크플로우](agent.py)가 검색 계획, 검색 결과, 답변을 상태로 전달합니다.

```mermaid
flowchart TD
    CLI["python main.py"] --> Mode{"실행 옵션"}
    Mode -->|"기본"| Papers["논문 검색 계획"]
    Mode -->|"--root DIR"| Local["로컬 검색 계획"]
    Mode -->|"--index DIR"| Index["파일 탐색 · 분할 · 임베딩"]
    Papers --> Sources["arXiv 또는 USENIX 검색"]
    Local --> Hybrid["벡터 검색과 키워드 검색"]
    Index --> DB[("ChromaDB")]
    DB --> Hybrid
    Sources --> List["논문 목록과 링크"]
    Hybrid --> Code["코드 발췌와 파일 위치"]
    List --> Summary["논문 요약"]
    Code --> Answer["근거를 인용한 한국어 답변"]
```

### 로컬 질문 한 건의 처리 과정

다음은 미리 색인한 폴더에 `--root`로 질문할 때의 일반적인 실행 순서입니다. ChromaDB는 Python 프로세스에서 로컬 저장소를 열고, Ollama는 임베딩과 답변 생성을 담당합니다.

```mermaid
sequenceDiagram
    actor U as 사용자
    participant G as LangGraph
    participant R as 로컬 검색 도구
    participant C as ChromaDB
    participant O as Ollama
    U->>G: 질문과 검색할 폴더
    G->>G: select · 검색 계획 생성
    opt --llm-tool 사용
        G->>O: 영어 검색어 생성 요청
        O-->>G: 키워드 검색에 추가할 용어
    end
    G->>R: tools · search_local 호출
    R->>C: collection.get()
    C-->>R: 전체 조각의 본문, ID, 메타데이터
    R->>O: 원본 질문 임베딩 요청
    O-->>R: 질문 벡터
    R->>C: collection.query()
    C-->>R: HNSW 후보 ID와 코사인 거리
    R->>R: 키워드 검색 후 두 순위를 RRF로 통합
    R-->>G: 상위 코드 조각을 rows에 저장
    alt 검색 결과가 없거나 --list-only 사용
        G-->>U: 검색 단계에서 종료
    else 답변 생성
        G->>O: answer · 원본 질문과 근거 조각 전달
        O-->>G: 한국어 답변
        G-->>U: 파일 경로, 줄 번호, 답변과 도구 실행 내역
    end
```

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

## 코드 안내

| 파일 | 역할 |
|---|---|
| [main.py](main.py) · [cli.py](cli.py) | 명령행 인자 처리와 실행 모드 선택 |
| [agent.py](agent.py) | LangGraph 상태, 노드, 조건부 분기와 도구 실행 |
| [routing.py](routing.py) · [tools/registry.py](tools/registry.py) | 검색어와 출처 선택, 도구 등록 및 호출 스키마 |
| [tools/local.py](tools/local.py) | 파일 분할, ChromaDB 색인, 하이브리드 검색과 순위 통합 |
| [tools/arxiv.py](tools/arxiv.py) · [tools/usenix.py](tools/usenix.py) | 논문 출처별 검색과 결과 처리 |
| [llm.py](llm.py) | Ollama 요청, 근거 기반 프롬프트 구성과 답변 검증 |
