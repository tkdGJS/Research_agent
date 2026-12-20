"""Combine ranked snippets while keeping the final prompt bounded."""
from .metrics import stage
from itertools import zip_longest


@stage("검색 결과 병합")
def merge_context(graph_rows, vector_rows, limit):
    results = []
    remaining = 8000  # Character budget for source excerpts, before JSON formatting.
    for pair in zip_longest(graph_rows, vector_rows):
        for row in pair:
            if row is None:
                continue
            if any(previous["file"] == row["file"] and previous["start"] == row["start"]
                   for previous in results):
                continue
            if len(row["text"]) > remaining:
                continue
            remaining -= len(row["text"])
            results.append(dict(row, number=len(results) + 1))
            if len(results) == limit:
                return results
    return results
