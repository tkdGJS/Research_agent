"""Offline checks for retrieval, grading, and request accounting."""
import json
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from cli import make_parser
from tools.evaluate import evaluate, load_cases, retrieval_scores
from tools.grading import mark_citations, score_verdict
from tools.metrics import record_usage, report, stage
from tools.registry import LOCAL_TOOLS


CASE = {
    "id": "calls", "question": "run이 호출하는 함수는?", "strategy": "hybrid",
    "query_terms": ["run"], "reference": "read를 호출한다.",
    "evidence": [{"file": "app.py", "line": 2, "contains": "read()"},
                 {"file": "app.py", "line": 4, "contains": "def read"}],
}
ROW = {"file": "app.py", "start": 1, "end": 2, "text": "def run():\n    read()", "number": 1}


class EvaluationTests(unittest.TestCase):
    def test_recall_counts_unique_targets_and_respects_k(self):
        cfg = SimpleNamespace(retriever="rag", llm_tool=False, top_k=2)
        state = {"rows": [ROW, ROW, dict(ROW, start=4, end=4, text="def read(): pass")]}
        scores = retrieval_scores(CASE, state, cfg)
        self.assertEqual(scores["recall_at_k"], 0.5)
        self.assertIsNone(scores["tool_selection"])
        self.assertIsNone(scores["tool_argument"])
        state["rows"] = [dict(ROW, text="def run():\n    pass")]
        self.assertEqual(retrieval_scores(CASE, state, cfg)["recall_at_k"], 0)

    def test_fallback_does_not_count_as_model_selection(self):
        cfg = SimpleNamespace(retriever="auto", llm_tool=False, top_k=4)
        scores = retrieval_scores(CASE, {"strategy": "hybrid"}, cfg)
        self.assertEqual((scores["tool_selection"], scores["tool_argument"]), (0, 0))
        state = {"decision": {"strategy": "hybrid", "query": "runner"}}
        scores = retrieval_scores(CASE, state, cfg)
        self.assertEqual((scores["tool_selection"], scores["tool_argument"]), (1, 0))

    def test_wrong_citation_and_unsupported_claim(self):
        _, citations = mark_citations("배열 `a[0]`은 [1, 9]이고, 다른 설명은 [1].")
        self.assertEqual(citations, {"c1": 1, "c2": 9, "c3": 1})
        verdict = {
            "success": True, "reason": "정답",
            "claims": [
                {"text": "A", "cites": ["c1"], "proofs": [{"number": 1, "quote": "read()"}]},
                {"text": "B", "cites": ["c2", "c3"], "proofs": [
                    {"number": 9, "quote": "read()"}, {"number": 1, "quote": "missing()"}]},
            ],
        }
        scores = score_verdict(verdict, citations, [ROW], ["required_id"])
        self.assertEqual(scores["task_success"], 0)
        self.assertEqual(scores["faithfulness"], 0.5)
        self.assertEqual(scores["citation_correctness"], 1/3)
        self.assertEqual(score_verdict(verdict, {}, [ROW], [])["citation_correctness"], 0)

    def test_grounded_claim_citing_wrong_source(self):
        rows = [ROW, {"number": 2, "text": "mappings = {\n  'a': value,\n  'b': other,\n}"}]
        claim = {"text": "매핑", "cites": ["c1"],
                 "proofs": [{"number": 1, "quote": "mappings = {'a': value, ...}"}]}
        verdict = {"success": True, "reason": "정답", "claims": [claim]}
        scores = score_verdict(verdict, {"c1": 1}, rows, [])
        self.assertEqual(scores["faithfulness"], 1)
        self.assertEqual(scores["citation_correctness"], 0)

    def test_missing_token_metadata(self):
        with report(display=False) as total:
            with stage("embedding", embed=True):
                record_usage(7, embedding=True)
            with stage("no response", llm=True):
                pass
        self.assertEqual(total.usage()["embedding"], 7)
        self.assertIsNone(total.usage()["total"])

    def test_end_to_end_auto_and_retry(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = root / "cases.json"
            cases.write_text(json.dumps([CASE]))
            with self.assertRaises(ValueError):
                load_cases(cases, root)
            (root / "app.py").write_text(ROW["text"] + "\n\ndef read(): pass\n")
            output = root / "report.json"
            parser = make_parser()
            cfg = parser.parse_args(["--root", tmp, "--evaluate", str(cases), "--retriever", "auto",
                                     "--judge-model", "judge", "--eval-output", str(output)])
            tool = {"function": {"name": "search_local", "arguments": {"strategy": "hybrid", "query": "run"}}}
            verdict = {"success": True, "reason": "정답", "claims": [
                {"text": "호출", "cites": ["c1"], "proofs": [{"number": 1, "quote": "read()"}]}]}
            messages = [{"tool_calls": [tool]}, {"content": "invalid"},
                        {"content": json.dumps({"answer": "read를 호출합니다 [1]"})},
                        {"content": json.dumps(verdict)}]
            responses = [BytesIO(json.dumps({"message": msg, "prompt_eval_count": 10,
                                              "eval_count": 5}).encode()) for msg in messages]
            def search(*args):
                return [ROW]

            with (patch.dict(LOCAL_TOOLS, search_local=search, search_codegraph=search),
                  patch("llm.build_opener") as opener, redirect_stdout(StringIO())):
                opener.return_value.open.side_effect = responses
                evaluate(cfg, parser)
            data = json.loads(output.read_text())
            record = data["records"][0]
            self.assertTrue(data["complete"])
            self.assertEqual(record["tokens"]["total"], 45)
            self.assertEqual(record["judge_usage"]["tokens"]["total"], 15)
            self.assertEqual(record["llm_calls"], 3)
            self.assertEqual(record["tool_argument"], 1)
            self.assertEqual(record["tool_selection"], 1)
            self.assertEqual(data["summary"]["auto"]["task_success"]["mean"], 1)
            self.assertEqual(record["recall_at_k"], 0.5)
