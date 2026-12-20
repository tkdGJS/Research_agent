"""Request-local timings shared by parallel LangGraph branches."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock
from time import perf_counter


@dataclass
class Timing:
    runs: int = 0
    elapsed: float = 0
    llm: int = 0
    embed: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    llm_reports: int = 0
    embed_reports: int = 0

    def usage(self):
        # Missing provider metadata (including a failed request) is not zero usage.
        complete = self.llm_reports == self.llm
        return {
            "input": self.prompt_tokens if complete else None,
            "output": self.output_tokens if complete else None,
            "total": self.prompt_tokens + self.output_tokens if complete else None,
            "embedding": self.embedding_tokens if self.embed_reports == self.embed else None,
        }


_request = ContextVar("request_metrics", default=None)
_path = ContextVar("stage_path", default=())


def record_usage(prompt, output=None, *, embedding=False):
    """Account for a provider response once, including rejected answers."""
    request = _request.get()
    if request is None or prompt is None or (not embedding and output is None):
        return
    timings, lock = request
    path = _path.get()
    with lock:
        for depth in range(len(path) + 1):
            timing = timings[path[:depth]]
            if embedding:
                timing.embedding_tokens += prompt
                timing.embed_reports += 1
            else:
                timing.prompt_tokens += prompt
                timing.output_tokens += output
                timing.llm_reports += 1


@contextmanager
def stage(name, *, llm=False, embed=False):
    request = _request.get()
    if request is None:
        yield
        return
    timings, lock = request
    path = _path.get() + (name,)
    token = _path.set(path)
    with lock:
        current = timings.setdefault(path, Timing())
        current.runs += 1
        # Parent rows include child calls. Count each request only once per level.
        for depth in range(len(path) + 1):
            parent = timings[path[:depth]]
            parent.llm += int(llm)
            parent.embed += int(embed)
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        _path.reset(token)
        with lock:
            current.elapsed += elapsed


@contextmanager
def report(*, display=True):
    total = Timing(runs=1)
    timings = {(): total}
    token = _request.set((timings, Lock()))
    start = perf_counter()
    try:
        yield total
    finally:
        total.elapsed = perf_counter() - start
        _request.reset(token)
        if display and len(timings) > 1:
            print("\n[실행 성능] 단계별 누적 시간 · 하위 단계 포함")
            order = {path: i for i, path in enumerate(timings)}
            def sort_key(path):
                return tuple(order[path[:i]] for i in range(1, len(path) + 1))

            def print_row(label, item):
                print(f"{item.elapsed * 1000:10.2f} ms | LLM {item.llm:2}회 | "
                      f"임베딩 {item.embed:3}회 | {label}")

            for path in sorted(timings, key=sort_key):
                if path:
                    item = timings[path]
                    label = "  " * (len(path) - 1) + path[-1]
                    if item.runs > 1:
                        label += f" ({item.runs}회)"
                    print_row(label, item)
            print_row("전체 경과 시간", total)
            if total.llm or total.embed:
                usage = {k: v if v is not None else "N/A" for k, v in total.usage().items()}
                print("[토큰] LLM 입력 {input} · 출력 {output} · 합계 {total} | 임베딩 {embedding}".format(**usage))
