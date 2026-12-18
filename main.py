"""논문 검색 및 로컬 RAG 실행 진입점."""
from agent import run_local, run_papers
from cli import make_parser, print_trace


def main():
    parser = make_parser()
    cfg = parser.parse_args()
    cfg.trace = []
    if cfg.self_test:
        from tests.test_agent import self_test
        return self_test()
    try:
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
