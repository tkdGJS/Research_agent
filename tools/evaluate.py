"""Compare the local retrieval modes with the same questions and evidence labels."""
import json
import math
import re
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

from agent import run_local
from .grading import contains_term, grade_answer
from .local import source_files
from .metrics import report

FIXED_MODES = ("rag", "codegraph", "hybrid")
MODES = (*FIXED_MODES, "auto")
QUALITY = {
    "task_success": "Task Success Rate",
    "tool_selection": "Tool Selection Accuracy",
    "tool_argument": "Tool Argument Accuracy",
    "recall_at_k": "Recall@{k}",
    "faithfulness": "Faithfulness",
    "citation_correctness": "Citation Correctness",
}


def load_cases(path, root):
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("평가 파일에 하나 이상의 질문이 필요합니다.")
    ids = set()
    paths = set()
    for case in cases:
        for key in ("id", "question", "reference"):
            if not isinstance(case[key], str) or not case[key].strip():
                raise ValueError(f"빈 항목: {key}")
        if case["id"] in ids or case["strategy"] not in FIXED_MODES:
            raise ValueError(f"중복 ID 또는 잘못된 전략: {case['id']}")
        ids.add(case["id"])
        for key in ("query_terms", "answer_terms"):
            terms = case.get(key, [])
            if (not isinstance(terms, list) or (key == "query_terms" and not terms)
                    or not all(isinstance(t, str) and t.strip() for t in terms)):
                raise ValueError(f"{case['id']}: {key} 목록을 확인하세요.")
        targets = case["evidence"]
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"{case['id']}: 정답 위치가 필요합니다.")
        seen = set()
        for target in targets:
            file, line = target["file"], target["line"]
            path = root / file
            if (not path.resolve().is_relative_to(root) or Path(file).is_absolute()
                    or type(line) is not int or line < 1 or (file, line) in seen
                    or not isinstance(target["contains"], str) or not target["contains"].strip()):
                raise ValueError(f"잘못되거나 중복된 근거: {file}:{line}")
            seen.add((file, line))
            paths.add(path)
    # Catch stale labels before starting any inference.
    files = dict(source_files(root, paths))
    for case in cases:
        for target in case["evidence"]:
            file, line = target["file"], target["line"]
            lines = files.get(file, [])
            if line > len(lines) or target["contains"] not in lines[line-1]:
                raise ValueError(f"{case['id']}: 현재 파일과 정답이 다릅니다. {file}:{line}")
    return cases


def covers(row, target):
    if row["file"] != target["file"] or not row["start"] <= target["line"] <= row["end"]:
        return False
    lines = row["text"].splitlines()
    offset = target["line"] - row["start"]
    return offset < len(lines) and target["contains"] in lines[offset]


def retrieval_scores(case, state, cfg):
    rows = state.get("rows", [])[:cfg.top_k]
    hits = [any(covers(row, target) for row in rows) for target in case["evidence"]]
    decision = state.get("decision", {})
    selection = argument = None
    if cfg.retriever == "auto":
        selection = int(decision.get("strategy") == case["strategy"])
    if cfg.retriever == "auto" or cfg.llm_tool:
        query = decision.get("query", "")
        argument = int(all(contains_term(query, term, case_sensitive=False)
                           for term in case["query_terms"]))
    return {"tool_selection": selection, "tool_argument": argument,
            "recall_at_k": sum(hits) / len(hits), "hits": hits}


def measurement(total):
    return {"latency_ms": round(total.elapsed * 1000, 2), "llm_calls": total.llm,
            "embedding_calls": total.embed, "tokens": total.usage()}


def collect(cfg, case, mode, repeat):
    run = Namespace(**vars(cfg))
    run.retriever = mode
    run.trace = []
    run.question = case["question"]
    log = StringIO()
    state = {}
    error = None
    with report(display=False) as total, redirect_stdout(log):
        try:
            state = run_local(run)
        except (Exception, SystemExit) as exc:
            error = f"{type(exc).__name__}: {exc}"
    warnings = [line for line in log.getvalue().splitlines()
                if line.startswith("[") and any(word in line for word in ("실패", "오류", "없어", "제안 없음"))]
    answer = state.get("answer", "")
    if not answer or "한국어 답변을 생성하지 못했습니다." in answer:
        error = error or ("답변 생성 실패" if state.get("rows") else "검색 결과 없음")
    return {
        "id": case["id"], "mode": mode, "repeat": repeat, "error": error, "warnings": warnings,
        "decision": state.get("decision"), "strategy": state.get("strategy"), "tools": run.trace,
        "rows": state.get("rows", []), "answer": answer, **measurement(total),
        **retrieval_scores(case, state, run),
        "task_success": 0 if error else None, "faithfulness": None, "citation_correctness": None,
    }


def summarize(records):
    summary = {}
    for mode in dict.fromkeys(r["mode"] for r in records):
        group = [r for r in records if r["mode"] == mode]
        stats = {"n": len(group), "errors": sum(bool(r["error"]) for r in group),
                 "judge_errors": sum("judge_error" in r for r in group)}
        for key in QUALITY:
            values = [r[key] for r in group if r[key] is not None]
            stats[key] = {"mean": mean(values) if values else None, "n": len(values)}
        times = sorted(r["latency_ms"] for r in group)
        stats["latency_ms"] = {"mean": mean(times), "p50": median(times),
                               "p95": times[math.ceil(0.95 * len(times)) - 1]}
        stats["tokens"] = {}
        for key in ("input", "output", "total", "embedding"):
            values = [r["tokens"][key] for r in group if r["tokens"][key] is not None]
            stats["tokens"][key] = {"mean": mean(values) if values else None, "n": len(values)}
        summary[mode] = stats
    return summary


def print_summary(summary, k):
    def row(label, values):
        print(f"{label:<25}" + "".join(f" | {value:>16}" for value in values))

    def average(item, fmt):
        if not item["n"]:
            return "N/A"
        return f"{item['mean']:{fmt}} ({item['n']})"

    print("\n[검색 방식별 평가] 괄호는 유효 표본 수 · N/A는 평가 대상이 없거나 값 미제공")
    row("Metric", summary)
    print("-" * (25 + 19 * len(summary)))
    groups = summary.values()
    row("Requests", (s["n"] for s in groups))
    for key, label in QUALITY.items():
        row(label.format(k=k), (average(s[key], ".1%") for s in groups))
    for key in ("mean", "p50", "p95"):
        row(f"E2E Latency {key} (ms)", (f"{s['latency_ms'][key]:,.2f}" for s in groups))
    for key in ("total", "input", "output", "embedding"):
        row(f"Token Usage {key}", (average(s["tokens"][key], ",.1f") for s in groups))
    row("Request errors", (s["errors"] for s in groups))
    row("Judge errors", (s["judge_errors"] for s in groups))
    print("토큰은 요청당 평균입니다. total은 LLM 입력과 출력의 합계이며 임베딩과 채점은 제외합니다.")


def save(path, data):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, ensure_ascii=False, indent=2)
    Path(tmp.name).replace(path)


def evaluate(cfg, parser, *, modes=None):
    if not cfg.root or not cfg.root.strip() or cfg.provider != "ollama":
        parser.error("평가에는 --root DIR과 로컬 Ollama가 필요합니다.")
    if (cfg.question or cfg.query or cfg.plan or cfg.check or cfg.list_only or cfg.update or cfg.keyword
            or cfg.reindex or cfg.latest or cfg.all_usenix or cfg.source != "auto"):
        parser.error("평가에는 질문 파일과 --root, --retriever, --top-k, 모델 및 평가 옵션을 사용하세요.")
    cfg.root = Path(cfg.root).expanduser().resolve(strict=True)
    if not cfg.root.is_dir() or cfg.root in (Path("/"), Path.home()):
        parser.error("프로젝트 하위 디렉터리를 지정하세요.")
    if cfg.repeat < 1 or not 1 <= cfg.top_k <= 8 or cfg.timeout < 1:
        parser.error("--repeat 및 --timeout 1 이상, --top-k 1~8")
    cfg.model = cfg.model or "qwen3:8b"
    judge = cfg.judge_model or cfg.model
    for model in (cfg.model, judge):
        if not re.fullmatch(r"[\w./:-]+", model) or "cloud" in model.lower():
            parser.error("로컬 Ollama 모델명을 지정하세요.")
    try:
        cases = load_cases(cfg.evaluate, cfg.root)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(f"평가 데이터 오류: {exc}")
    if modes is None:
        modes = (cfg.retriever,) if cfg.retriever else MODES
    base = Path.home() / ".cache" / "paper-agent-local" / "evaluations"
    path = Path(cfg.eval_output).expanduser() if cfg.eval_output else base / f"{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        path.touch(mode=0o600, exist_ok=False)
    except FileExistsError:
        parser.error(f"이미 존재하는 보고서입니다. 새 경로를 지정하세요. {path}")
    records = []
    data = {"root": str(cfg.root), "model": cfg.model, "judge_model": judge, "k": cfg.top_k,
            "llm_tool": cfg.llm_tool, "modes": modes, "repeats": cfg.repeat,
            "cases": cases, "records": records, "complete": False}
    print(f"[평가 보고서] {path.resolve()}", flush=True)
    count = len(cases) * len(modes) * cfg.repeat
    for repeat in range(cfg.repeat):
        for index, case in enumerate(cases):
            # Rotate the starting mode, keeping each case identical for every retriever.
            offset = (repeat + index) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                print(f"[실행 {len(records)+1}/{count}] {case['id']} · {mode}", flush=True)
                record = collect(cfg, case, mode, repeat + 1)
                records.append(record)
                print(f"  {record['latency_ms']} ms · Recall@{cfg.top_k} {record['recall_at_k']:.1%}"
                      f" · LLM 토큰 {record['tokens']['total']} · {record['error'] or '완료'}", flush=True)
                save(path, data)

    grade_records(data, path, cfg.timeout)


def grade_records(data, path, timeout):
    # Finish all timed requests before loading the judge on the same GPU.
    records = data["records"]
    judge = data["judge_model"]
    by_id = {case["id"]: case for case in data["cases"]}
    for record in records:
        if record["error"]:
            continue
        print(f"[채점] {record['id']} · {record['mode']} · {judge}", flush=True)
        with report(display=False) as total:
            try:
                record.update(grade_answer(by_id[record["id"]], record["answer"], record["rows"],
                                           judge, timeout))
            except Exception as exc:
                record["judge_error"] = f"{type(exc).__name__}: {exc}"
                print(f"  [채점 실패] {exc}")
        record["judge_usage"] = measurement(total)
        save(path, data)
    data["summary"] = summarize(records)
    data["complete"] = True
    save(path, data)
    print_summary(data["summary"], data["k"])
    if any("judge_error" in r for r in records) or all(r["error"] for r in records):
        raise SystemExit("일부 채점 실패 또는 전 실행 실패. 상세 보고서를 확인하세요.")
