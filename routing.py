"""검색 출처 선택 규칙, 인자 검증, LLM Tool Call 해석."""
from tools.metrics import record_usage, stage
import json
import re

from llm import local_post
from tools.registry import LOCAL_SCHEMA, SCHEMAS, TOOLS
from tools.web import ERRORS


SYSTEM = """Select search tools for the user's paper request. Return tool calls only.
Use an English topic, e.g. LLM 서빙 -> LLM serving. Do not include dates or venues.
Use search_usenix for USENIX, OSDI, NSDI, FAST, ATC and USENIX Security.
Use search_arxiv for preprints. For both sources, call each once. For unspecified sources choose
the most relevant source(s) from the descriptions. Never invent tool names or paper metadata."""


def venues(q):
    found = [name for name in ("OSDI","NSDI","HotCloud","HotStorage","SREcon")
             if re.search(r"(?i)(?<![a-z])"+name+r"(?![a-z])", q)]
    if re.search(r"(?<![A-Za-z])FAST(?![A-Za-z])|(?i:usenix\s+fast|fast\s*(?:학회|['’]?\d\d))", q):
        found.append("FAST")
    if re.search(r"(?i)(?<![a-z])atc(?![a-z])",q):
        found.append("USENIX ATC")
    if re.search(r"(?i)(?:usenix|유즈닉스|유세닉스)\s*(?:security|시큐리티)",q):
        found.append("USENIX Security")
    return found


def requested(q, source="auto"):
    if source != "auto":
        return list(TOOLS) if source=="both" else ["search_"+source]
    ar = r"(?:arxiv|아카이브|아카이브닷오알지|프리프린트|preprints?)"
    us = r"(?:usenix|유즈닉스|유세닉스|유제닉스|OSDI|NSDI|FAST|ATC)"
    excluded = r"\s*(?:은|는|을|를|말고는)?\s*(?:제외|빼고|말고|아닌)"
    if re.search(ar+excluded,q,re.I):
        return ["search_usenix"]
    if re.search(us+excluded,q,re.I):
        return ["search_arxiv"]
    if re.search(r"양쪽|두\s*(?:곳|출처|사이트)|둘\s*다|both sources|모든\s*출처", q, re.I):
        return list(TOOLS)
    names = []
    if re.search(ar,q,re.I) and not re.search(r"usenix\s*아카이브",q,re.I):
        names.append("search_arxiv")
    if venues(q) or re.search(r"usenix|유즈닉스|유세닉스|유제닉스",q,re.I):
        names.append("search_usenix")
    return names


def valid_query(value):
    if not isinstance(value, str):
        return ""
    value = " ".join(value.split())
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 ._+/-]{0,99}",value):
        return ""
    return value


def guess(q):
    if re.search(r"(?i)distserve", q):
        return "DistServe"
    if re.search(r"(?i)(?:LLM|large language model|대규모 언어 모델)\s*(?:서빙|serving)",q):
        return "LLM serving"
    if re.search(r"(?i)kv[ -]?(?:cache|캐시)",q):
        return "KV cache"
    return ""


def choose(q, calls, source="auto", query=""):
    required = requested(q,source)
    selected = {}
    for call in calls:
        fn = call.function
        if fn.name not in TOOLS:
            continue
        try:
            args = json.loads(fn.arguments) if isinstance(fn.arguments,str) else fn.arguments
        except ValueError:
            continue
        if isinstance(args,dict) and set(args)=={"query"}:
            term = valid_query(args["query"])
            if term:
                selected.setdefault(fn.name, term)
    fallback = query or guess(q) or next(iter(selected.values()), "")
    names = required or list(selected) or list(TOOLS)
    if not fallback:
        raise SystemExit('검색어 추출 실패. --query "영문 주제" --source both 로 시도하세요.')
    plan = []
    for name in names:
        term = query or selected.get(name) or fallback
        if not query:
            term = re.sub(r"(?i)\b(?:usenix|arxiv|osdi|nsdi|atc)\b|\bFAST\b", " ",term).strip() or fallback
        term = re.sub(r"\b(?:19|20)\d{2}\b", " ",term).strip()
        if not valid_query(term):
            raise SystemExit("검색어를 --query 옵션으로 지정하세요.")
        origin = "직접 지정" if query else "LLM" if name in selected else "출처 보완" if required else "기본값"
        plan.append((name,valid_query(term),origin))
    return plan


@stage("논문 검색 계획")
def select_node(state, cfg, client):
    q = state["question"]
    calls = []
    if not cfg.query:
        with stage("도구 선택 요청", llm=True):
            response = client.chat.completions.create(model=cfg.model, tools=SCHEMAS,
                messages=[{"role":"system","content":SYSTEM},
                          {"role":"user","content":q+cfg.suffix}])
            if response.usage:
                record_usage(response.usage.prompt_tokens, response.usage.completion_tokens)
            msg = response.choices[0].message
        calls = msg.tool_calls or []
        for call in calls:
            print("[LLM Tool Call]", repr(call.function.name), repr(call.function.arguments)[:150])
        if not calls:
            print("[LLM] 유효한 호출 없음 · 명시한 출처와 기본 검색어로 보완합니다.")
    plan = choose(q,calls,cfg.source,cfg.query)
    for name,term,origin in plan:
        print(f"[선택 · {origin}] {name}({term!r})",flush=True)
    return {"plan":plan}


@stage("로컬 검색 계획")
def local_select(state,cfg):
    q=state["question"]
    term=q
    origin="--root 로컬 지정"
    mode = getattr(cfg, "retriever", "rag")
    strategy = "hybrid" if mode == "auto" else mode
    decision = {}
    if mode != "rag":
        term = re.sub("리클레임|메모리 회수", "reclaim", q)
    if cfg.llm_tool or (mode == "auto" and not cfg.check):
        req={"model":cfg.model,"stream":False,"tools":[LOCAL_SCHEMA],
             "messages":[{"role":"system","content":"Call search_local once. Keep symbol names. Add short English code search terms. Do not answer."},
                         {"role":"user","content":q}]}
        if mode == "auto":
            req["tools"] = [{"type": "function", "function": {
                "name": "search_local",
                "description": "Choose a local retrieval strategy and English code search terms.",
                "parameters": {"type": "object", "properties": {
                    "strategy": {"type": "string", "enum": ["rag", "codegraph", "hybrid"]},
                    "query": {"type": "string"}},
                    "required": ["strategy", "query"]}}}]
            req["messages"][0]["content"] = (
                "Call search_local once. Use rag for docs, codegraph for exact symbol calls, "
                "hybrid for implementation questions. Put English identifiers first. Do not answer.")
        if cfg.model.startswith("qwen3:"):
            req["think"]=False
        try:
            with stage("검색어 및 전략 요청", llm=True):
                msg=local_post("chat",req,cfg.timeout)["message"]
            for call in msg.get("tool_calls") or []:
                fn=call["function"]
                args=fn["arguments"]
                if isinstance(args,str):
                    args=json.loads(args)
                if fn["name"]=="search_local" and isinstance(args,dict) and isinstance(args.get("query"),str) and args["query"].strip():
                    if mode == "auto" and args.get("strategy") in ("rag", "codegraph", "hybrid"):
                        strategy = args["strategy"]
                    term=args["query"].strip()[:300]
                    # Keep the model's decision separate from the fallback strategy.
                    decision = {"strategy": args.get("strategy"), "query": term}
                    origin="LLM Tool Call"
                    break
        except ERRORS as e:
            print(f"[선택 오류] {e}")
        if origin!="LLM Tool Call":
            print("[LLM 호출 제안 없음] 원래 질문으로 로컬 검색")
    print(f"[선택 · {origin}] {strategy}(query={term!r})")
    return {"plan":[("search_local",term,origin)], "strategy": strategy, "decision": decision}
