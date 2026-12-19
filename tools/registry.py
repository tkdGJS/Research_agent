"""도구별 실행 함수 및 LLM용 스키마. 논문과 로컬 모드의 권한을 분리합니다."""
from .arxiv import search_arxiv
from .usenix import search_usenix
from .local import search_local
from .codegraph import search_codegraph


# Tool Registry와 모델에 제공할 JSON Schema
TOOLS = {"search_arxiv": search_arxiv, "search_usenix": search_usenix}
DESCRIPTIONS = {
    "search_arxiv": "Search preprint titles and abstracts on arXiv. Use for preprints, e-prints.",
    "search_usenix": "Search USENIX publications via DBLP and official links, all years. Includes OSDI, NSDI, FAST, USENIX Security and ATC."
}
SCHEMAS = [{"type":"function","function":{"name":name,"description":desc,
            "parameters":{"type":"object","properties":{"query":{"type":"string",
            "description":"Short English topic or paper name only. Omit years, venues, source names and instructions."}},
            "required":["query"],"additionalProperties":False}}} for name,desc in DESCRIPTIONS.items()]


LOCAL_TOOLS = {"search_local": search_local, "search_codegraph": search_codegraph}


LOCAL_SCHEMA = {"type":"function","function":{"name":"search_local",
    "description":"Search local source code and text. Preserve exact symbols, add English equivalents for Korean concepts.",
    "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":False}}}
