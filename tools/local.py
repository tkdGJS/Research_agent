"""파일 탐색과 청킹, 키워드 검색, 벡터 캐시 및 하이브리드 순위 계산."""
import os
import re
from collections import Counter
from http.client import HTTPException
import hashlib
import sqlite3
import math
from array import array
from pathlib import Path
from contextlib import closing

from llm import local_post


EXT = set("py pyi c cc cpp cxx h hpp cu cuh rs go java kt js jsx ts tsx vue rb php cs sh bash zsh sql scala swift lua md mdx rst txt toml yaml yml json ini cfg cmake html css xml scl".split())
IGNORE = set("node_modules build dist target vendor __pycache__ venv env site-packages out coverage".split())
SECRET = re.compile(r"(?i)(?:api[_-]?key|secret|passwd|password|access[_-]?token|private[_-]?key|authorization)\s*['\"]?\s*[:=]|-----BEGIN .*PRIVATE KEY|sk-[\w-]{16,}|gh[pousr]_[\w]{20,}")
EMBED = "qwen3-embedding:0.6b"


def chunks(root):
    skipped=0
    for base,dirs,names in os.walk(root,followlinks=False):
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
    if skipped:
        print(f"[제외] 2MB 초과, 읽기 실패 또는 UTF-8 외 파일 {skipped}개")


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


def embed(inputs, timeout):
    data=local_post("embed",{"model":EMBED,"input":inputs,"truncate":False},timeout)
    vectors=data["embeddings"]
    if len(vectors)!=len(inputs) or not all(vectors):
        raise ValueError("임베딩 수 불일치")
    return [array("f",v) for v in vectors]


def similarity(rows,q,cfg):
    cache=Path.home()/".cache"/"paper-agent-local"
    cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    prefix=hashlib.sha256(str(cfg.root).encode()).hexdigest()
    texts=[r["file"]+"\n"+r["text"] for r in rows]
    keys=[hashlib.sha256((EMBED+"\0"+s).encode()).hexdigest() for s in texts]
    with closing(sqlite3.connect(cache/(prefix+".sqlite3"))) as db:
        db.execute("CREATE TABLE IF NOT EXISTS vec (k TEXT PRIMARY KEY,v BLOB)")
        if cfg.reindex:
            db.execute("DELETE FROM vec")
            db.commit()
        indexed={k for k, in db.execute("SELECT k FROM vec")}
        missing=list({k:s for k,s in zip(keys,texts) if k not in indexed}.items())
        print(f"[임베딩] 전체 {len(rows)}개 조각 · 신규/변경 {len(missing)}개",flush=True)
        for i in range(0,len(missing),8):
            batch=missing[i:i+8]
            vectors=embed([s for k,s in batch],cfg.timeout)
            db.executemany("INSERT OR REPLACE INTO vec VALUES (?,?)",
                           [(k,v.tobytes()) for (k,s),v in zip(batch,vectors)])
            db.commit()
            if i%80==0 or i+8>=len(missing):
                print(f"[색인] {min(i+8,len(missing))}/{len(missing)}",flush=True)
        db.executemany("DELETE FROM vec WHERE k=?",[(k,) for k in indexed-set(keys)])
        db.commit()
        v=embed(["Instruct: Retrieve relevant code and documentation for the question\nQuery: "+q],cfg.timeout)[0]
        scores=[]
        for k in keys:
            w=array("f",db.execute("SELECT v FROM vec WHERE k=?",(k,)).fetchone()[0])
            if len(w)!=len(v):
                raise ValueError("임베딩 차원 변경. --reindex 사용")
            scores.append(sum(a*b for a,b in zip(v,w)))
        return scores


def search_local(query,cfg,extra=""):
    rows=list(chunks(cfg.root))
    if not rows:
        return []
    print(f"[범위] {len(set(r['file'] for r in rows))}개 파일 · {len(rows)}개 조각")
    lex=lexical(rows,query+" "+extra)
    methods=[(lex,1.2)]
    if not cfg.keyword:
        try:
            methods.append((similarity(rows,query,cfg),1.0))
        except (OSError,ValueError,KeyError,TypeError,HTTPException,sqlite3.Error) as e:
            print(f"[임베딩 실패] {e} · 키워드 검색으로 계속합니다. ollama pull {EMBED}")
    # Reciprocal rank fusion. 검색 결과가 없는 키워드는 순위에 포함하지 않는다.
    ranks=Counter()
    for scores,weight in methods:
        for rank,i in enumerate(sorted(range(len(rows)),key=scores.__getitem__,reverse=True)):
            if scores[i]>0:
                ranks[i]+=weight/(10+rank)
    result=[]
    for i,_ in ranks.most_common():
        r=rows[i]
        if any(p["file"]==r["file"] and p["start"]==r["start"] for p in result):
            continue
        result.append(dict(r,number=len(result)+1))
        if len(result)>=cfg.top_k:
            break
    return result
