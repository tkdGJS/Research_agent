"""논문 검색 및 로컬 RAG 실행 진입점."""
from tools.metrics import report
from agent import run_local, run_papers
from cli import make_parser, print_trace


def main():
    parser = make_parser()
    cfg = parser.parse_args()
    cfg.trace = []
    if cfg.self_test:
        from tests.test_agent import self_test
        return self_test()
    if cfg.evaluate:
        from tools.evaluate import evaluate
        return evaluate(cfg, parser)
    if cfg.judge_model or cfg.eval_output or cfg.repeat != 1:
        parser.error("--evaluate CASES.json과 함께 사용하세요.")
    cfg.retriever = cfg.retriever or "rag"
    with report():
        try:
            if cfg.retriever != "rag" and cfg.root is None:
                parser.error("--retriever는 --root DIR과 함께 사용하세요.")
            if cfg.retriever in ("codegraph", "auto") and cfg.reindex:
                parser.error("--reindex는 rag 또는 hybrid에서 사용하세요.")
            if cfg.update and cfg.index is None:
                parser.error("--update에는 --index DIR이 필요합니다.")
            if cfg.index is not None:
                if cfg.question or cfg.query or cfg.keyword or cfg.check or cfg.plan or cfg.reindex:
                    parser.error("--index DIR [--update] 형식으로 실행하세요.")
                cfg.root = cfg.index
            if cfg.root is not None:
                if not cfg.root.strip():
                    parser.error("폴더 경로를 지정하세요.")
                return run_local(cfg)
            if cfg.keyword or cfg.llm_tool or cfg.reindex:
                parser.error("--root DIR 을 함께 지정하세요.")
            return run_papers(cfg, parser)
        finally:
            print_trace(cfg.trace)


if __name__=="__main__":
    try:
        main()
    except ModuleNotFoundError as exc:
        raise SystemExit(f"{exc.name} 설치가 필요합니다. 기존 .venv312 환경을 확인하세요.") from None
    except OSError as exc:
        raise SystemExit(f"파일 또는 연결 오류: {exc}") from None
    except KeyboardInterrupt:
        raise SystemExit("실행 중단") from None
