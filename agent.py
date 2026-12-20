"""LangGraph 노드 구성과 실행, 검색 결과 전달 및 답변 생성."""
from tools.metrics import record_usage, stage
import json
import os
import re
import sys
from getpass import getpass
from pathlib import Path
from typing import TypedDict
from subprocess import SubprocessError
from tools.context import merge_context

from cli import read_question
from llm import RULES, explain_429, summarize_local
from routing import guess, local_select, select_node, valid_query, venues
from tools.registry import LOCAL_TOOLS, TOOLS
from tools.usenix import get_abstract
from tools.web import ERRORS


class State(TypedDict, total=False):
    question: str
    plan: list
    strategy: str
    decision: dict
    vector_rows: list
    graph_rows: list
    rows: list
    failures: list
    answer: str


def run_tools(state,cfg):
    rows, failures = [], []
    for name,term,via in state["plan"]:
        limit = cfg.limit if name=="search_arxiv" or not cfg.all_usenix else 0
        selected_venues = venues(state["question"]) if name=="search_usenix" else []
        print(f"[실행] {name} · 학회 {', '.join(selected_venues) or '전체'}",flush=True)
        try:
            with stage(name):
                found = TOOLS[name](term,limit,cfg.latest,selected_venues)
        except ERRORS as exc:
            getattr(cfg,"trace",[]).append((name,term,via,"실패"))
            failures.append(name)
            print(f"[검색 오류] {name} · {exc}",file=sys.stderr)
            continue
        getattr(cfg,"trace",[]).append((name,term,via,len(found)))
        print(f"[목록] {len(found)}편")
        for paper in found:
            paper["number"] = len(rows)+1
            rows.append(paper)
            print(f"[{len(rows)}] {paper['date']} · {paper['venue']} · {paper['title']}\n    {paper['url']}",flush=True)
    return {"rows":rows, "failures":failures}


def evidence(rows):
    # 한쪽 출처가 요약 예산을 모두 차지하지 않도록 교대로 선택한다.
    groups = [[p for p in rows if p["source"]==s] for s in ("arXiv","USENIX")]
    return [dict(g[i]) for i in range(3) for g in groups if i<len(g)][:4]


@stage("논문 요약")
def answer_node(state,cfg,client):
    papers = evidence(state["rows"])
    print("[요약 대상]", [p["number"] for p in papers], flush=True)
    for p in papers:
        if p["source"]=="USENIX":
            try:
                with stage("USENIX 초록 조회"):
                    p["abstract"]=get_abstract(p["url"])
            except ERRORS as exc:
                print(f"[초록 조회 실패] {p['number']} · {exc}")
        p["abstract"]=p["abstract"][:600]
    if cfg.provider=="ollama":
        return {"answer":summarize_local(cfg.model,papers,state["question"],cfg.timeout)}
    with stage("요약 모델 요청", llm=True):
        response=client.chat.completions.create(model=cfg.model,messages=[
            {"role":"system","content":RULES},
            {"role":"user","content":state["question"]+"\n"+json.dumps(papers,ensure_ascii=False)}
        ])
        if response.usage:
            record_usage(response.usage.prompt_tokens, response.usage.completion_tokens)
        answer = response.choices[0].message.content or ""
    print(answer)
    return {"answer":answer}


def build_graph(cfg,client):
    from langgraph.graph import StateGraph, START, END
    builder = StateGraph(State)
    builder.add_node("select",lambda state:select_node(state,cfg,client))
    builder.add_node("tools",lambda state:run_tools(state,cfg))
    builder.add_node("answer",lambda state:answer_node(state,cfg,client))
    builder.add_edge(START,"select")
    builder.add_conditional_edges("select",lambda s:END if cfg.plan else "tools",["tools",END])
    builder.add_conditional_edges("tools",lambda s:END if cfg.list_only or not s["rows"] else "answer",
                                  ["answer",END])
    builder.add_edge("answer",END)
    return builder.compile()


def local_tools(state,cfg):
    name,term,origin=state["plan"][0]
    print(f"[실행] {name} · root={cfg.root}",flush=True)
    rows=LOCAL_TOOLS[name](state["question"],cfg,term)
    cfg.trace.append((name,term,origin,len(rows)))
    return show_evidence(rows, cfg)


def show_evidence(rows, cfg):
    for r in rows:
        if "relation" in r:
            print(f"[CodeGraph] {r['relation']}")
        print(f"[{r['number']}] {r['file']}:{r['start']}-{r['end']}")
        if cfg.list_only:
            print(r["text"])
    if not rows:
        print("[검색] 일치하는 근거가 없습니다.")
    return {"rows":rows,"failures":[]}


def run_local(cfg):
    cfg.root=Path(cfg.root).expanduser().resolve(strict=True)
    if not cfg.root.is_dir() or cfg.root in (Path("/"),Path.home()):
        raise SystemExit("프로젝트 하위 디렉터리를 지정하세요.")
    if cfg.provider!="ollama" or cfg.source!="auto" or cfg.latest or cfg.all_usenix:
        raise SystemExit("--root에서는 로컬 Ollama만 사용합니다. 논문용 출처 옵션은 빼세요.")
    cfg.model=cfg.model or "qwen3:8b"
    if not re.fullmatch(r"[\w./:-]+",cfg.model) or "cloud" in cfg.model.lower():
        raise SystemExit("로컬 Ollama 모델명을 지정하세요.")
    if cfg.timeout<1 or not 1<=cfg.top_k<=8:
        raise SystemExit("--top-k 1~8, --timeout 1 이상")
    if getattr(cfg, "index", None) is not None:
        from tools.local import build_index
        return build_index(cfg)
    if cfg.check:
        cfg.list_only=cfg.keyword=True
        cfg.llm_tool=False
    q=read_question(cfg.question or cfg.query,cfg.input_encoding)
    if not q:
        raise SystemExit("검색할 질문을 입력하세요.")
    state={"question":q}
    def select(s):
        return local_select(s,cfg)
    def route(s):
        if cfg.plan:
            return END
        if s["strategy"] == "hybrid":
            return ["vector", "codegraph"]
        return ["vector"] if s["strategy"] == "rag" else ["codegraph"]

    def vector(s):
        _, term, _ = s["plan"][0]
        return {"vector_rows": LOCAL_TOOLS["search_local"](q, cfg, term)}

    def codegraph(s):
        _, term, _ = s["plan"][0]
        try:
            rows = LOCAL_TOOLS["search_codegraph"](q, cfg, term)
        except (OSError, ValueError, KeyError, TypeError, SubprocessError) as exc:
            if cfg.retriever == "codegraph":
                raise SystemExit(f"CodeGraph 검색 실패: {exc}") from exc
            print(f"[CodeGraph 검색 실패] {exc}")
            rows = []
        if not rows and s["strategy"] == "codegraph" and cfg.retriever == "auto":
            print("[자동 선택] 코드 그래프 결과가 없어 RAG로 검색합니다.")
            return {"graph_rows": [], **vector(s)}
        return {"graph_rows": rows}

    def merge(s):
        _, term, origin = s["plan"][0]
        for key, name in (("vector_rows", "search_local"), ("graph_rows", "search_codegraph")):
            if key in s:
                cfg.trace.append((name, term, origin, len(s[key])))
        rows = merge_context(s.get("graph_rows", []), s.get("vector_rows", []), cfg.top_k)
        return show_evidence(rows, cfg)

    def answer(s):
        return {"answer":summarize_local(cfg.model,s["rows"],q,cfg.timeout,code=True)}
    try:
        from langgraph.graph import StateGraph, START, END
    except ImportError:
        state.update(select(state))
        if not cfg.plan:
            for node in route(state):
                state.update(vector(state) if node == "vector" else codegraph(state))
            state.update(merge(state))
            if state["rows"] and not cfg.list_only:
                state.update(answer(state))
        return state
    graph=StateGraph(State)
    graph.add_node("select",select)
    graph.add_node("vector", vector)
    graph.add_node("codegraph", codegraph)
    graph.add_node("merge", merge)
    graph.add_node("answer",answer)
    graph.add_edge(START,"select")
    graph.add_conditional_edges("select", route, ["vector", "codegraph", END])
    graph.add_edge("vector", "merge")
    graph.add_edge("codegraph", "merge")
    graph.add_conditional_edges("merge",lambda s: END if cfg.list_only or not s["rows"] else "answer",["answer",END])
    graph.add_edge("answer",END)
    return graph.compile().invoke(state)


def run_papers(cfg, ap):
    if not 1<=cfg.limit<=100 or cfg.timeout<1:
        ap.error("--limit 1~100, --timeout 1 이상")
    if cfg.query and cfg.latest:
        ap.error("--query 또는 --latest 중 하나만 지정하세요.")
    if cfg.check:
        cfg.list_only=True
    if cfg.check and cfg.question and not (cfg.query or cfg.latest):
        cfg.query=guess(cfg.question) or valid_query(cfg.question)
        if not cfg.query:
            ap.error('--check 검색어는 --query "영문 주제"로 지정하세요.')
    term=cfg.query or cfg.latest or ("DistServe" if cfg.check else "")
    cfg.query=valid_query(term)
    if term and not cfg.query:
        ap.error("영문 주제나 논문명(100자 이내)을 지정하세요.")
    q=read_question(cfg.question or cfg.query or None,cfg.input_encoding) or "DistServe 논문을 한국어로 요약해줘."
    if re.search(r"전부\s*(?:표시|출력)|모두\s*(?:표시|출력)|전체\s*목록|검색\s*결과\s*전부",q):
        cfg.all_usenix=True
    cfg.latest=bool(cfg.latest or re.search(r"최신|최근|\b(latest|recent|newest)\b",q,re.I))
    state={"question":q}
    if cfg.query and (cfg.list_only or cfg.plan):
        state.update(select_node(state,cfg,None))
        if not cfg.plan:
            result=run_tools(state,cfg)
            if result["failures"]:
                raise SystemExit(1)
        return
    from openai import OpenAI, APIError, RateLimitError
    if cfg.provider=="ollama":
        url,key="http://localhost:11434/v1","ollama"
        cfg.model=cfg.model or "qwen3:8b"
    elif cfg.provider=="vllm":
        if not cfg.model:
            ap.error("--model에 vLLM 서버의 모델명을 지정하세요.")
        url,key="http://localhost:8000/v1",os.getenv("VLLM_API_KEY") or "local"
    else:
        url="https://api.openai.com/v1"
        key=os.getenv("OPENAI_API_KEY") or getpass("OpenAI API Key: ").strip()
        if not key:
            ap.error("API 키가 필요합니다.")
        cfg.model=cfg.model or "gpt-4.1-mini"
    cfg.suffix=" /no_think" if cfg.provider=="ollama" and cfg.model.startswith("qwen3:") else ""
    client=OpenAI(base_url=url,api_key=key,timeout=cfg.timeout,max_retries=0)
    try:
        result=build_graph(cfg,client).invoke(state)
        if result.get("failures"):
            raise SystemExit("일부 검색에 실패했습니다. 위 출처별 로그를 확인하세요.")
    except RateLimitError as exc:
        raise SystemExit(explain_429(exc) if cfg.provider=="openai" else "모델 요청 제한") from None
    except APIError as exc:
        raise SystemExit(f"{cfg.provider} · {type(exc).__name__} · 검색만 테스트하려면 --check --source both --query DistServe") from None
