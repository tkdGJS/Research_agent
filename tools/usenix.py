"""DBLP에서 연도 제한 없이 검색하고 USENIX 원문 및 초록을 확인합니다."""
import json
import re
from collections import Counter
from html import unescape
from html.parser import HTMLParser
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit

from .web import ERRORS, download, official, topics


def dblp_hits(query):
    # 연도 조건이 없다. 종료 조건은 검색 결과의 끝 또는 DBLP의 페이지 한도다.
    offset = 0
    while offset <= 10000:
        params = urlencode(dict(q=query, format="json", h=1000, f=offset, c=0))
        path = "/search/publ/api?" + params
        try:
            data = download("https://api.dblp.org/v1" + path, "dblp")
        except HTTPError:
            raise
        except OSError:
            data = download("https://dblp.org" + path, "dblp")
        hits = json.loads(data)["result"]["hits"]
        total = int(hits["@total"])
        page = hits.get("hit") or []
        if isinstance(page, dict):
            page = [page]
        if not page or int(hits.get("@first", offset)) != offset:
            if offset < total:
                print("[DBLP] 페이지 누락. 일부 결과만 수집했습니다.")
            return
        for hit in page:
            yield hit["info"]
        offset += len(page)
        if offset >= total:
            return
    print(f"[DBLP] API 페이지 한도 도달 · 후보 {offset}/{total}개 확인. 검색어를 좁혀 주세요.")


def values(x):
    if isinstance(x, list):
        for v in x:
            yield from values(v)
    elif isinstance(x, dict):
        yield from values(x.get("text", x.get("#text", "")))
    elif isinstance(x, str):
        yield x




def search_usenix(query, limit, latest, venue=""):
    rows = {}
    for term in topics(query):
        try:
            for info in dblp_hits(term):
                if not info.get("key", "").startswith(("conf/", "journals/")):
                    continue
                links = [official(x) for x in values(info.get("ee")) if official(x)]
                if not links:
                    continue
                url = min(links, key=lambda x: ("/presentation/" not in x, ".pdf" in x.lower()))
                label = ", ".join(values(info.get("venue"))) or "USENIX"
                title = " ".join(unescape(str(info.get("title", ""))).split())
                year = str(info.get("year", ""))
                if not title or not re.fullmatch(r"\d{4}", year):
                    continue
                if venue and not any(match_venue(v, label, url, info.get("key","")) for v in venue):
                    continue
                rows[(year, title.lower().rstrip("."))] = dict(source="USENIX", title=title,
                    date=year, venue=label, url=url, abstract="")
        except ERRORS as err:
            if not rows:
                raise
            print(f"[DBLP] 일부 검색만 성공 · {err}")
    out = sorted(rows.values(), key=lambda p: (-int(p["date"]), p["title"]))
    counts = Counter(p["date"] for p in out)
    print("[USENIX] 전체 연도 검색 · 확인된 논문", len(out), "편")
    if counts:
        print("  " + "  ".join(f"{y}년 {n}편" for y,n in counts.items()))
    return out[:limit] if limit else out


def match_venue(v, label, url, key):
    code = {"USENIX ATC":"atc", "USENIX Security":"usenixsecurity"}.get(v, v.lower())
    return (re.search(r"\b" + re.escape(v) + r"\b", label, re.I)
            or re.search(r"/conference/" + code + r"\d", url.lower())
            or (key.startswith("conf/" + code + "/") and code not in ("atc","usenixsecurity")))


class Abstract(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script","style"):
            self.skip = True

    def handle_endtag(self, tag):
        if tag in ("script","style"):
            self.skip = False

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.parts.append(data.strip())


def get_abstract(url):
    if not official(url) or ".pdf" in url.lower():
        return ""
    parser = Abstract()
    parser.feed(download(url, "usenix").decode("utf-8", "replace"))
    page = "\n".join(parser.parts)
    found = re.search(r"(?im)^abstract\s*:?\s*\n", page)
    if not found:
        return ""
    body = re.split(r"(?im)^\s*(?:Open Access|Download|Presentation Video|Presentation Slides|"
                    r"BibTeX|Paper|Slides|Authors?|Login|USENIX is committed|@inproceedings)\b",
                    page[found.end():])[0]
    return " ".join(body.split())[:850]
