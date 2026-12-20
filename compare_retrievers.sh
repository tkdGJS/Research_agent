#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

usage() {
    cat <<'HELP'
사용법
  ./compare_retrievers.sh --root DIR [옵션]
  ./compare_retrievers.sh --from-report FILE.json

같은 질문으로 rag, codegraph, hybrid를 비교합니다.

  --evaluate FILE.json    정답셋 (기본 eval/spanmux.json)
  --top-k N               답변에 전달할 최대 근거 수 (기본 4)
  --repeat N              질문별 반복 횟수 (기본 1)
  --model NAME            답변 모델 (기본 qwen3:8b)
  --judge-model NAME      로컬 채점 모델 (기본 답변 모델)
  --llm-tool              세 모드 모두 검색어 생성을 켜고 인자 정확도 평가
  --timeout SECONDS       모델 요청 제한 시간 (기본 600)
  --eval-output FILE.json 결과를 저장할 새 경로
  --from-report FILE.json 기존 보고서를 다시 표시 (검색 및 모델 호출 없음)

고정 모드에서는 Tool Selection Accuracy가 N/A입니다.
HELP
}

if [[ $# -eq 0 || $1 == -h || $1 == --help ]]; then
    usage
    exit 0
fi

if [[ -n ${PYTHON_BIN:-} ]]; then
    python_bin=$PYTHON_BIN
elif [[ -n ${VIRTUAL_ENV:-} && -x $VIRTUAL_ENV/bin/python ]]; then
    python_bin=$VIRTUAL_ENV/bin/python
elif [[ -x $project_dir/.venv312/bin/python ]]; then
    python_bin=$project_dir/.venv312/bin/python
else
    python_bin=python3
fi

# Reuse the evaluator so all timed runs finish before loading the judge model.
exec "$python_bin" -B - "$project_dir" "$@" <<'PY'
import json
import sys
from pathlib import Path

project = Path(sys.argv[1])
sys.path.insert(0, str(project))
from cli import make_parser
from tools.evaluate import FIXED_MODES, evaluate, print_summary

args = sys.argv[2:]
parser = make_parser()
parser.prog = "compare_retrievers.sh"
parser.set_defaults(evaluate=str(project / "eval/spanmux.json"))
if args[0] == "--from-report":
    if len(args) != 2:
        parser.error("--from-report FILE.json 형식으로 실행하세요.")
    try:
        data = json.loads(Path(args[1]).expanduser().read_text(encoding="utf-8"))
        if not data["complete"]:
            parser.error("완료된 평가 보고서가 필요합니다.")
        summary = {mode: data["summary"][mode] for mode in FIXED_MODES}
        print_summary(summary, data["k"])
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(f"세 검색 방식의 보고서를 읽지 못했습니다. {exc}")
else:
    if not args[0].startswith("-"):
        args.insert(0, "--root")
    cfg = parser.parse_args(args)
    if cfg.retriever or cfg.self_test:
        parser.error("세 검색 방식을 함께 비교합니다. --retriever와 --self-test는 제외하세요.")
    try:
        evaluate(cfg, parser, modes=FIXED_MODES)
    except (OSError, ImportError) as exc:
        raise SystemExit(f"평가 실행 실패: {exc}") from None
    except KeyboardInterrupt:
        raise SystemExit("평가 중단") from None
PY
