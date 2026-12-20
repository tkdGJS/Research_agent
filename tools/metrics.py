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


_request = ContextVar("request_metrics", default=None)
_path = ContextVar("stage_path", default=())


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
def report():
    total = Timing(runs=1)
    timings = {(): total}
    token = _request.set((timings, Lock()))
    start = perf_counter()
    try:
        yield
    finally:
        total.elapsed = perf_counter() - start
        _request.reset(token)
        if len(timings) > 1:
            print("\n[실행 성능] 단계별 누적 시간 · 하위 단계 포함")
            order = {path: i for i, path in enumerate(timings)}
            def sort_key(path):
                return tuple(order[path[:i]] for i in range(1, len(path) + 1))

            def display(label, item):
                print(f"{item.elapsed * 1000:10.2f} ms | LLM {item.llm:2}회 | "
                      f"임베딩 {item.embed:3}회 | {label}")

            for path in sorted(timings, key=sort_key):
                if path:
                    item = timings[path]
                    label = "  " * (len(path) - 1) + path[-1]
                    if item.runs > 1:
                        label += f" ({item.runs}회)"
                    display(label, item)
            display("전체 경과 시간", total)
