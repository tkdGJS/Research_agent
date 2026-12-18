"""도구 선택 및 논문 검색 테스트. 실제 네트워크에 접속하지 않습니다."""
import json
from types import SimpleNamespace
from urllib.parse import urlsplit

from agent import run_tools
from routing import choose
from tools.registry import TOOLS
from tools.arxiv import search_arxiv
from tools.usenix import search_usenix, get_abstract
from tools.web import official


def self_test():
    from unittest.mock import patch
    from contextlib import redirect_stderr
    from io import StringIO
    from urllib.parse import parse_qs
    def call(name,term):
        return SimpleNamespace(function=SimpleNamespace(name=name,arguments=json.dumps({"query":term})))
    a,u = "search_arxiv","search_usenix"
    tests=[
        ("USENIX에서 LLM 서빙", [call(a,"LLM serving")],[u]),
        ("NSDI 논문", [call(u,"cache")],[u]),
        ("arXiv 논문", [call(a,"cache")],[a]),
        ("OSDI와 arXiv에서 DistServe", [call(a,"DistServe")],[a,u]),
        ("둘 다 LLM 서빙", [],[a,u]),
        ("서빙 논문", [call(u,"serving"),call(u,"serving")],[u]),
        ("USENIX 말고 arXiv에서 DistServe", [call(u,"DistServe")],[a]),
        ("LLM 서빙", [call("invalid_tool","illegal")],[a,u]),
        ("FAST와 OSDI 논문", [call(u,"storage")],[u]),
    ]
    for q,calls,expected in tests:
        assert [x[0] for x in choose(q,calls)]==expected,q
    assert not official("https://www.usenix.org.example.org/paper")
    assert not official("http://localhost/")
    def fake(url,service):
        if service=="usenix":
            return b"<div>Abstract:</div><p>Example body</p><h2>Open Access</h2>"
        if service=="arxiv":
            return b'<feed><entry><title>Test</title><id>http://arxiv.org/abs/1234.12345</id><published>2000-01-01</published></entry></feed>'
        args=parse_qs(urlsplit(url).query)
        assert args["q"]==["cache"]
        page=int(args["f"][0])
        recs=[("1997","OSDI","www.usenix.org"),("2025","FAST","www.usenix.org"),("2026","Other","example.org")]
        year,venue,host=recs[page]
        info=dict(year=year,venue=venue,title="Cache "+year,key="conf/paper/test",ee="https://"+host+"/presentation/test")
        return json.dumps({"result":{"hits":{"@total":"3","@first":page,"hit":[{"info":info}]}}}).encode()
    with patch("tools.arxiv.download",fake), patch("tools.usenix.download",fake):
        rows=search_usenix("cache",0,False)
        assert [p["date"] for p in rows]==["2025","1997"]
        assert search_usenix("cache",3,False,["OSDI"])[0]["date"]=="1997"
        assert get_abstract(rows[0]["url"])=="Example body"
        assert search_arxiv("cache",3,True)[0]["date"]=="2000-01-01"
        with redirect_stderr(StringIO()), patch.dict(TOOLS,search_arxiv=lambda *args: (_ for _ in ()).throw(TimeoutError("모의 오류"))):
            res=run_tools({"question":"둘 다","plan":[(a,"cache","test"),(u,"cache","test")]},
                          SimpleNamespace(limit=3,latest=False,all_usenix=False))
            assert res["failures"]==[a] and len(res["rows"])==2
    print("[PASS] 선택 9건, 페이지 이동, 연도·학회, URL 검증, 초록, XML, 부분 실패 (모의 테스트)")

    test_local()
    print("[PASS] 로컬 검색, 경로 제외, Tool Call, 임베딩 캐시 및 수정 반영")


def test_local():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from agent import local_tools
    from routing import local_select
    from tools.local import search_local, chunks

    def fake(endpoint, payload, timeout):
        if endpoint == "chat":
            fn = {"name": "search_local", "arguments": {"query": "reclaim_kv_cache"}}
            return {"message": {"tool_calls": [{"function": fn}]}}
        batches.append(len(payload["input"]))
        return {"embeddings": [[1., 0.] for _ in payload["input"]]}

    with TemporaryDirectory() as directory:
        home = Path(directory)
        root = home / "repo"
        root.mkdir()
        code = root / "cache.py"
        code.write_text("def reclaim_kv_cache(): pass", encoding="utf-8")
        (root / ".env").write_text("hidden")
        (root / "secret.txt").write_text("hidden")
        assert len(list(chunks(root))) == 1
        batches = []
        cfg = SimpleNamespace(model="qwen3:4b", root=root, llm_tool=True, trace=[],
                              keyword=False, reindex=False, top_k=2, list_only=False, timeout=5)
        with patch("routing.local_post", fake), patch("tools.local.local_post", fake), patch.object(Path, "home", return_value=home):
            state = {"question": "캐시 반환 함수"}
            state.update(local_select(state, cfg))
            assert local_tools(state, cfg)["rows"][0]["file"] == "cache.py"
            assert cfg.trace[0][:2] == ("search_local", "reclaim_kv_cache")
            search_local("cache", cfg)
            assert batches == [1, 1, 1]
            code.write_text("def new_func(): pass", encoding="utf-8")
            assert "new_func" in search_local("new_func", cfg)[0]["text"]
            assert len(batches) == 5
            code.unlink()
            assert search_local("cache", cfg) == []
