"""Read indexed symbol relationships and resolve evidence inside --root."""
import json
import re
import subprocess
from .metrics import stage
from pathlib import Path

from .local import source_files


def run_graph(project, command, symbol, timeout, file=None):
    args = ["codegraph", command, "--path", str(project), "--json",
            "--limit", "500" if command == "query" else "30"]
    if file:
        args.extend(["--file", file])
    with stage(f"codegraph {command}"):
        result = subprocess.run(args + ["--", symbol], capture_output=True,
                                text=True, timeout=min(timeout, 30), check=True)
        return json.loads(result.stdout)


@stage("CodeGraph 검색")
def search_codegraph(question, cfg, term):
    root = cfg.root
    project = next((p for p in (root, *root.parents)
                    if (p / ".codegraph" / "codegraph.db").is_file()), None)
    if project is None:
        raise ValueError("상위 경로에서 .codegraph 색인을 찾지 못했습니다.")

    def in_scope(node):
        path = project / node["filePath"]
        return path.is_relative_to(root) and path.resolve().is_relative_to(root)

    tokens = re.findall(r"[A-Za-z_][A-Za-z_0-9]+", term + " " + question)
    symbols = list(dict.fromkeys(tokens))[:5]
    if not symbols:
        print("[CodeGraph] 영문 심볼을 입력하거나 --llm-tool을 사용하세요.")
        return []
    matches = {}
    for symbol in symbols:
        for hit in run_graph(project, "query", symbol, cfg.timeout):
            node = hit["node"]
            if node["kind"] not in {"function", "method", "class", "interface", "struct"}:
                continue
            if symbol.lower() not in node["name"].lower() or not in_scope(node):
                continue
            matches[node["id"]] = node

    def priority(node):
        name = node["name"]
        return (name not in tokens, "tests" in Path(node["filePath"]).parts,
                node["kind"] != "function", len(name))

    targets = sorted(matches.values(), key=priority)[:cfg.top_k]
    locations = []
    for target in targets:
        name = target["name"]
        locations.append((target, target["startLine"], name))
    for target in targets[:2]:
        name = target["name"]
        for direction in ("callers", "callees"):
            data = run_graph(project, direction, name, cfg.timeout, target["filePath"])
            for group in data["definitions"]:
                if group["definition"]["id"] != target["id"]:
                    continue
                for peer in group[direction]:
                    if "calls" not in peer["relationships"] or not in_scope(peer):
                        continue
                    if direction == "callers":
                        line = next(iter(peer.get("lines") or []), peer["startLine"])
                        relation = f"{peer['name']} → {name}"
                    else:
                        line = peer["startLine"]
                        relation = f"{name} → {peer['name']}"
                    locations.append((peer, line, relation))

    # Use the same file exclusions and secret masking as local RAG.
    paths = {project / node["filePath"] for node, _, _ in locations}
    with stage("소스 파일 조회"):
        sources = dict(source_files(root, paths))
    results = []
    for node, line, relation in locations:
        relative = str((project / node["filePath"]).relative_to(root))
        lines = sources.get(relative, [])
        if not 1 <= line <= len(lines):
            continue
        start = max(1, line - 3) if line != node["startLine"] else line
        end = min(len(lines), start + 34, node.get("endLine") or len(lines))
        while end > line and len("\n".join(lines[start-1:end])) > 1300:
            end -= 1
        text = "\n".join(lines[start-1:end])
        if not text.strip() or len(text) > 1300:
            continue
        results.append(dict(file=relative, start=start, end=end, text=text, relation=relation))
    return results
