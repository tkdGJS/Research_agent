"""논문 검색용 HTTP 요청, 요청 간격 및 USENIX 주소 검사."""
import re
import time
import xml.etree.ElementTree as ET
from http.client import HTTPException
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener, urlopen


# 검색엔진에서 반환한 링크로 임의의 서버에 접속하지 않는다.
HOSTS = {"usenix.org", "www.usenix.org"}
UA = {"User-Agent": "PaperAgentMulti/1.0 (interactive academic search)"}
last = {}
ERRORS = (OSError, HTTPException, ValueError, ET.ParseError, KeyError, TypeError, AttributeError)


def official(url):
    if not isinstance(url, str):
        return ""
    p = urlsplit(url)
    if p.scheme not in ("http", "https") or p.netloc.lower() not in HOSTS:
        return ""
    if not p.path.startswith("/") or re.search(r"[\x00-\x20\\]", url):
        return ""
    return urlunsplit(("https", p.netloc.lower(), p.path, p.query, ""))


class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not official(newurl) or not newurl.startswith("https://"):
            raise ValueError("USENIX 외부 리디렉션 차단")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url, service):
    gap = {"dblp": 1.1, "arxiv": 3.1, "usenix": 1.2}[service]
    if service in last:
        time.sleep(max(0, last[service] + gap - time.monotonic()))
    last[service] = time.monotonic()
    open_url = build_opener(SafeRedirect()).open if service == "usenix" else urlopen
    with open_url(Request(url, headers=UA), timeout=25) as resp:
        data = resp.read(8_000_001)
        if len(data) > 8_000_000:
            raise ValueError("응답 크기 제한 초과")
        return data


def topics(query):
    if query.lower() == "llm serving":
        return [query, "large language model serving"]
    return [query]
