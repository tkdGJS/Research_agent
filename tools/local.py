"""파일 탐색과 청킹, 키워드 검색, 벡터 캐시 및 하이브리드 순위 계산."""
import os
import re
from .metrics import stage
from collections import Counter
from http.client import HTTPException
import hashlib
import fcntl
import math
from contextlib import contextmanager
from pathlib import Path
from contextlib import closing

from llm import local_post


EXT = set("py pyi c cc cpp cxx h hpp cu cuh rs go java kt js jsx ts tsx vue rb php cs sh bash zsh sql scala swift lua md mdx rst txt toml yaml yml json ini cfg cmake html css xml scl".split())
IGNORE = set("node_modules build dist target vendor __pycache__ venv env site-packages out coverage".split())
SECRET = re.compile(r"(?i)(?:api[_-]?key|secret|passwd|password|access[_-]?token|private[_-]?key|authorization)\s*['\"]?\s*[:=]|-----BEGIN .*PRIVATE KEY|sk-[\w-]{16,}|gh[pousr]_[\w]{20,}")
EMBED = "qwen3-embedding:0.6b"


def source_files(root, files=None):
    skipped=0
    if files is not None:
        parents = {parent for path in files for parent in path.parents}
    for base,dirs,names in os.walk(root,followlinks=False):
        if files is not None:
            dirs[:] = [d for d in dirs if Path(base)/d in parents]
            names = [name for name in names if Path(base)/name in files]
        dirs[:]=sorted(d for d in dirs if not d.startswith(".") and d.lower() not in IGNORE
                       and not (Path(base)/d).is_symlink())
        for name in sorted(names):
            p=Path(base)/name
            if (name.startswith(".") or re.search(r"(?i)secret|credential|password|^id_rsa|^env\.|\.min\.",name)
                    or (p.suffix.lower()[1:] not in EXT and name not in ("Makefile","Dockerfile","CMakeLists.txt"))):
                continue
            try:
                if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root):
                    continue
                if p.stat().st_size>2_000_000:
                    skipped+=1
                    continue
                data=p.read_bytes()
                if b"\0" in data:
                    continue
                lines=data.decode("utf-8-sig").splitlines()
            except (UnicodeError,OSError):
                skipped+=1
                continue
            rel=str(p.relative_to(root))
            if any("PRIVATE KEY-----" in line for line in lines):
                continue
            lines=["[민감정보 줄 제외]" if SECRET.search(line) else line for line in lines]
            yield rel, lines
    if skipped:
        print(f"[제외] 2MB 초과, 읽기 실패 또는 UTF-8 외 파일 {skipped}개")


def chunks(root):
    for rel, lines in source_files(root):
        start=0
        while start<len(lines):
            end=start
            size=0
            while end<len(lines) and end-start<35 and size+len(lines[end])+1<=1300:
                size+=len(lines[end])+1
                end+=1
            if end==start:
                end+=1
            body="\n".join(lines[start:end])
            if body.strip():
                for offset in range(0,len(body),1300):
                    yield {"file":rel,"start":start+1,"end":end,"text":body[offset:offset+1300]}
            if end==len(lines):
                break
            start=end-min(5,(end-start)//4)


def words(text):
    result=[]
    for t in re.findall(r"[a-zA-Z0-9_]+|[가-힣]+",text.lower()):
        if re.fullmatch("[가-힣]+",t):
            t=re.sub(r"(에서는|에서|으로|을|를|이|가|은|는|의|에|와|과)$","",t)
        if len(t)<2 or t in {"어디","어떻게","설명해줘","알려줘","찾아줘","코드","파일","the","and","where","what","is","in","이거"}:
            continue
        result.append(t)
        if "_" in t:
            result.extend(x for x in t.split("_") if len(x)>2)
    return result


@stage("키워드 점수 계산")
def lexical(rows,q):
    query=set(words(q))
    counts=[Counter(words(r["text"])) for r in rows]
    freq=Counter(t for c in counts for t in query.intersection(c))
    scores=[]
    for r,c in zip(rows,counts):
        score=0
        for t in query:
            f=c[t]
            weight=math.log(1+(len(rows)-freq[t]+0.5)/(freq[t]+0.5))
            if f:
                score+=weight*(1.8*f/(f+0.8))*(2 if "_" in t else 1)
            if t in r["file"].lower():
                score+=1.3*weight
            if f and re.search(r"(?im)^\s*(?:async\s+)?(?:def|class|fn|function|func)\s+"+re.escape(t)+r"\b",r["text"]):
                score+=4*weight
        scores.append(score)
    return scores


@stage("임베딩 요청", embed=True)
def embed(inputs, timeout):
    data=local_post("embed",{"model":EMBED,"input":inputs,"truncate":False},timeout)
    vectors=data["embeddings"]
    if len(vectors)!=len(inputs) or not all(vectors):
        raise ValueError("임베딩 수 불일치")
    return vectors


@contextmanager
def open_index(root):
    import chromadb
    from chromadb.config import Settings

    key = hashlib.sha256(f"{root}\0{EMBED}".encode()).hexdigest()
    directory = Path.home() / ".cache" / "paper-agent-local" / "chroma" / key
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        client = chromadb.PersistentClient(
            path=str(directory), settings=Settings(anonymized_telemetry=False)
        )
        with closing(client):
            collection = client.get_or_create_collection(
                name="chunks", embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}}
            )
            yield collection, directory


@stage("색인 동기화")
def synchronize(collection, directory, cfg, rebuild):
    records = {}
    for row in chunks(cfg.root):
        content = f"{row['file']}\0{row['start']}\0{row['end']}\0{row['text']}"
        records[hashlib.sha256(content.encode()).hexdigest()] = row

    existing = set(collection.get(include=[])["ids"])
    pending = [key for key in records if rebuild or key not in existing]
    obsolete = list(existing - records.keys())
    print(f"[색인] 전체 {len(records)}개 · 임베딩 {len(pending)}개 · 삭제 {len(obsolete)}개", flush=True)
    # A failed write must be reconciled before serving a saved snapshot.
    dirty = directory / "incomplete"
    dirty.touch()
    for offset in range(0, len(pending), 8):
        ids = pending[offset:offset + 8]
        batch = [records[key] for key in ids]
        vectors = embed([row["file"] + "\n" + row["text"] for row in batch], cfg.timeout)
        collection.upsert(
            ids=ids, embeddings=vectors,
            documents=[row["text"] for row in batch],
            metadatas=[{k: row[k] for k in ("file", "start", "end")} for row in batch]
        )
    for offset in range(0, len(obsolete), 500):
        collection.delete(ids=obsolete[offset:offset + 500])
    dirty.unlink()


@stage("인덱스 구축")
def build_index(cfg):
    try:
        with open_index(cfg.root) as (collection, directory):
            synchronize(collection, directory, cfg, rebuild=not cfg.update)
            (directory / "snapshot").touch()
            print(f"[완료] {cfg.root} · {collection.count()}개 조각")
    except (OSError, ValueError, KeyError, TypeError, HTTPException) as exc:
        raise SystemExit(f"색인 실패: {exc}") from exc


@stage("벡터 검색")
def indexed_search(query, cfg):
    with open_index(cfg.root) as (collection, directory):
        if cfg.reindex or not (directory / "snapshot").exists() or (directory / "incomplete").exists():
            synchronize(collection, directory, cfg, rebuild=cfg.reindex)
        with stage("ChromaDB 문서 조회"):
            data = collection.get(include=["documents", "metadatas"])
        rows = [dict(meta, text=doc) for meta, doc in zip(data["metadatas"], data["documents"])]
        if not rows:
            return [], []
        if project_overview(query, cfg.root, rows):
            return rows, []
        prompt = "Instruct: Retrieve relevant code and documentation for the question\nQuery: "
        vector = embed([prompt + query], cfg.timeout)
        with stage("ChromaDB 유사도 검색"):
            result = collection.query(
                query_embeddings=vector,
                n_results=min(len(rows), max(50, cfg.top_k * 10)),
                include=["distances"]
            )
        scores = dict(zip(result["ids"][0], result["distances"][0]))
        return rows, [1 - scores.get(key, 1) for key in data["ids"]]


def project_overview(query, root, rows):
    name = root.name.casefold()
    question = query.casefold()
    if not name or name not in question:
        return []
    remainder = question.replace(name, " ", 1)
    remainder = re.sub(r"한글로|한국어로|말해줘|말해|설명해줘|알려줘|뭐야|무엇인가요|개요|what is", " ", remainder)
    if remainder.strip(" ?!.\t\n") not in ("", "가", "이", "은", "는", "란"):
        return []
    if any(name in row["text"].casefold() or name in row["file"].casefold() for row in rows):
        return []
    docs = [row for row in rows if row["start"] == 1 and "/" not in row["file"]
            and row["file"].lower().startswith("readme")]
    return sorted(docs, key=lambda row: (len(row["file"]), row["file"]))


@stage("파일 탐색 및 분할")
def read_chunks(root):
    return list(chunks(root))


@stage("RAG 검색")
def search_local(query, cfg, extra=""):
    vectors = []
    if cfg.keyword:
        rows = read_chunks(cfg.root)
    else:
        try:
            rows, vectors = indexed_search(extra or query, cfg)
        except (ImportError, OSError, ValueError, KeyError, TypeError, HTTPException) as exc:
            print(f"[벡터 검색 실패] {exc} · 키워드 검색으로 계속합니다.")
            rows = read_chunks(cfg.root)
    if not rows:
        return []
    print(f"[범위] {len(set(r['file'] for r in rows))}개 파일 · {len(rows)}개 조각")
    overview = project_overview(query, cfg.root, rows)
    if overview:
        return [dict(row, number=i, missing_project_name=cfg.root.name)
                for i, row in enumerate(overview[:cfg.top_k], 1)]
    methods = [(lexical(rows, query + " " + extra), 1.2)]
    if vectors:
        methods.append((vectors, 1.0))
    return rank_rows(rows, methods, query, cfg)


@stage("RRF 순위 통합")
def rank_rows(rows, methods, query, cfg):
    # Reciprocal rank fusion. 검색 결과가 없는 키워드는 순위에 포함하지 않는다.
    ranks=Counter()
    for scores,weight in methods:
        for rank,i in enumerate(sorted(range(len(rows)),key=scores.__getitem__,reverse=True)):
            if scores[i]>0:
                ranks[i]+=weight/(10+rank)
    result=[]
    # Keep explicit version context alongside implementation hits.
    if getattr(cfg, "retriever", "rag") in ("auto", "hybrid") and cfg.top_k > 1:
        versions = re.findall(r"[a-zA-Z]+[_-]v\d+", query.lower())
        for row in rows if versions else ():
            if row["start"] != 1 or not row["file"].lower().startswith("readme"):
                continue
            title = row["text"].splitlines()[0].lower()
            if any(re.search(r"\b" + version + r"\b", title) for version in versions):
                result.append(dict(row, number=1))
                break
    for i,_ in ranks.most_common():
        r=rows[i]
        if any(p["file"]==r["file"] and p["start"]==r["start"] for p in result):
            continue
        result.append(dict(r,number=len(result)+1))
        if len(result)>=cfg.top_k:
            break
    return result
