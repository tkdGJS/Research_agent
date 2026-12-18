"""arXiv API를 호출하고 Atom XML을 논문 목록으로 변환합니다."""
import xml.etree.ElementTree as ET
from urllib.parse import urlencode

from .web import download, topics


def search_arxiv(query, limit, latest, venue=""):
    expr = " OR ".join(f'{k}:"{term}"' for term in topics(query) for k in ("ti", "abs"))
    params = dict(search_query=expr, max_results=limit, sortBy="submittedDate" if latest else "relevance",
                  sortOrder="descending")
    root = ET.fromstring(download("https://export.arxiv.org/api/query?" + urlencode(params), "arxiv"))
    if not root.tag.endswith("feed"):
        raise ValueError("arXiv 응답 형식 오류")
    rows = []
    for e in root.findall("{*}entry"):
        def get(key):
            return " ".join(e.findtext("{*}" + key, "").split())
        url = get("id").replace("http://arxiv.org/", "https://arxiv.org/")
        if not url.startswith("https://arxiv.org/abs/"):
            raise ValueError("arXiv 검색식 오류")
        rows.append(dict(source="arXiv", title=get("title"), url=url, venue="arXiv",
                         date=get("published")[:10], abstract=get("summary")[:850]))
    return rows
