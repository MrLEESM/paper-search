"""평가용 코퍼스 5만 건: 수집 · 벡터화 · 합치기 (HANDOFF 11의 M4)"""
import argparse
import asyncio
import json
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import numpy as np

from .paper import Paper, SearchError
from .perf import stage
from .search import MODEL_NAME, load_model
from .sources import ARXIV, ArxivSource, client, get, retry
from .storage import SqliteRepository, VectorCache

# 분야 비율
MIX = {"cs.LG": 14000, "cs.CV": 12000, "cs.CL": 9000,
       "quant-ph": 6000, "cs.RO": 5000, "cs.IR": 4000}
YEARS = tuple(range(2016, 2027))
PAGE = 2000  # arXiv 한 요청의 최대 건수
TOTAL = "{http://a9.com/-/spec/opensearch/1.1/}totalResults"
# 같은 벡터로 볼 기준
SAME = 0.999


def _range(cat: str, year: int) -> str:
    """한 분야·한 해의 범위 질의"""
    return f"cat:{cat} AND submittedDate:[{year}01010000 TO {year}12312359]"


def _row(p: Paper) -> dict:
    d = asdict(p)
    d.pop("refs", None)  # arXiv에는 인용 정보가  없음
    return d


def _paper(row: dict) -> Paper:
    return Paper(**{k: v for k, v in row.items() if k != "refs"})


def rows(path: Path, size: int, skip: int = 0) -> Iterator[list[dict]]:
    """jsonl을 size줄씩"""
    chunk: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            chunk.append(json.loads(line))
            if len(chunk) == size:
                yield chunk
                chunk = []
    if chunk:
        yield chunk


# ── 1. 수집 ────────────────────────────────────────────
@retry(times=3, wait=3.0)
async def count(src: ArxivSource, cli, query: str) -> int:
    """건수만 받아 온다(max_results=1)"""
    with stage("arxiv_wait"):
        await src.limiter.wait()
    with stage("arxiv_count", query=query):
        r = await get(cli, ARXIV, {"search_query": query, "start": 0, "max_results": 1}, "arXiv")
    try:
        return int(ET.fromstring(r.content).findtext(TOTAL, "0"))
    except (ET.ParseError, ValueError) as e:
        raise SearchError(f"arXiv 건수 응답 해석 실패: {e}") from e


async def fetch(out: Path, mix: dict[str, int] | None = None,
                years=YEARS, src: ArxivSource | None = None) -> dict:
    """분야별로 연도마다 같은 비율만큼 받아 jsonl에 이어  사용"""
    mix = mix or MIX
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_suffix(".state.json")
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    src = src or ArxivSource()
    wrote, blank, dup = 0, 0, 0
    seen = {r["id"] for part in rows(out, 5000) for r in part} if out.exists() else set()

    def save() -> None:
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")

    async with client() as cli:
        for cat, want in mix.items():
            totals = {}
            for y in years:
                key = f"count {cat} {y}"
                if key not in state:
                    state[key] = await count(src, cli, _range(cat, y))
                totals[y] = state[key]
            save()
            whole = sum(totals.values()) or 1
            for y in years:
                key, quota = f"{cat} {y}", round(want * totals[y] / whole)
                done = state.get(key, 0)
                while done < quota:
                    got = await src._one(cli, _range(cat, y), min(PAGE, quota - done),
                                         start=done, sort="submittedDate")
                    if not got:
                        break  # 건수보다 실제로 주는 게 적을 때(철회된 논문 등)
                    with out.open("a", encoding="utf-8") as f:
                        for p in got:
                            if not p.abstract:
                                blank += 1  # 인코딩할 글이 없는 논문은 버
                                continue
                            if p.id in seen:  # 분야가 겹쳐 이미 받은 논문
                                dup += 1
                                continue
                            seen.add(p.id)
                            f.write(json.dumps(_row(p), ensure_ascii=False) + "\n")
                            wrote += 1
                    done += len(got)
                    state[key] = done
                    save()
    return {"wrote": wrote, "no_abstract": blank, "duplicate": dup,
            "total": len(seen), "state": str(state_path)}


# ── 2. 벡터화 (Colab) ──────────────────────────────────
def encode(src: Path, vecs_path: Path, ids_path: Path, device: str = "",
           batch: int = 16, fp16: bool = False, chunk: int = 2000, model=None) -> int:
    """jsonl -> 벡터 파일 + id 파일"""
    done = sum(1 for _ in ids_path.open(encoding="utf-8")) if ids_path.exists() else 0
    model = model or load_model()
    if fp16:
        model.half()  # GPU에서만 의미가  있음
    # 새 sentence-transformers는 get_embedding_dimension, 옛 쪽은 긴 이…
    dim = (getattr(model, "get_embedding_dimension", None)
           or model.get_sentence_embedding_dimension)()
    if vecs_path.exists() and vecs_path.stat().st_size != done * dim * 2:
        # 벡터는 썼는데 id를 쓰기 전에 끊긴 경우
        with vecs_path.open("r+b") as f:
            f.truncate(done * dim * 2)
    n = 0
    for batch_rows in rows(src, chunk, skip=done):
        texts = [f"{r['title']}. {r['abstract']}" for r in batch_rows]
        order = np.argsort([len(t) for t in texts])  # 길이순 배치: 긴 글 하나가 배치를 끌지 않음
        with stage("encode_corpus", n=len(texts), device=device or "cpu", batch=batch):
            got = model.encode([texts[i] for i in order], normalize_embeddings=True,
                               batch_size=batch, **({"device": device} if device else {}))
        got = np.asarray(got, dtype=np.float16)
        vecs = np.empty_like(got)
        vecs[order] = got  # 원래 순서로 되돌림
        with vecs_path.open("ab") as f:
            f.write(vecs.tobytes())
        with ids_path.open("a", encoding="utf-8") as f:  # 벡터 뒤에 id: 끊기면 위에서 잘
            f.write("".join(r["id"] + "\n" for r in batch_rows))
        n += len(batch_rows)
    return n


# ── 3. 합치기 ──────────────────────────────────────────
def merge(jsonl: Path, vecs_path: Path, ids_path: Path, repo=None,
          check: int = 50, model=None) -> dict:
    """Colab이 만든 벡터를 로컬 DB·벡터 파일에 넣는다"""
    ids = ids_path.read_text(encoding="utf-8").split()
    size = vecs_path.stat().st_size
    dim = size // (len(ids) * 2) if ids else 0
    if not ids or len(ids) * dim * 2 != size:  # 검사 1: 줄 수 × dim × 2 == 파일 크기
        raise SearchError(f"id {len(ids)}개와 벡터 파일 {size}바이트가 맞지 않습니다 "
                          "— 두 파일이 같은 실행에서 나온 것인지 확인하세요")
    vecs = np.fromfile(vecs_path, dtype=np.float16).reshape(len(ids), dim)
    bad = int(np.sum(np.abs(np.linalg.norm(vecs.astype(np.float32), axis=1) - 1) > 0.01))
    if bad:  # 검사 2: 정규화 확인(normalize_embeddings를 빠뜨렸는지…
        raise SearchError(f"노름이 1에서 벗어난 벡터 {bad}행 — 인코딩 조건이 다릅니다")

    by_id = {r["id"]: _paper(r) for part in rows(jsonl, 5000) for r in part}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SearchError(f"jsonl에 없는 id {len(missing)}개(예: {missing[0]})")

    if check:  # 검사 3: 몇 건을 로컬에서 다시 인코딩해 같은 벡터인지 (M4 완료 조…
        pick = np.random.default_rng(0).choice(len(ids), min(check, len(ids)), replace=False)
        model = model or load_model()
        with stage("corpus_verify", n=len(pick)):
            again = np.asarray(model.encode([by_id[ids[i]].text for i in pick],
                                            normalize_embeddings=True, batch_size=16),
                               dtype=np.float32)
        cos = float((again * vecs[pick].astype(np.float32)).sum(axis=1).min())
        if cos < SAME:
            raise SearchError(f"GPU 벡터와 재인코딩의 코사인 최소 {cos:.6f} < {SAME} "
                              "— 모델이나 max_seq_length가 다릅니다")
    else:
        cos = 0.0

    repo = repo or SqliteRepository()
    cache = VectorCache(MODEL_NAME, repo)
    if cache.dim and cache.dim != dim:
        raise SearchError(f"기존 벡터는 {cache.dim}차원인데 넣으려는 것은 {dim}차원입니다")
    have = set(cache.index)
    keep = [i for i, ident in enumerate(ids)
            if ident not in have and not have.add(ident)]  # 파일 안 중복도 한 번만
    with stage("corpus_import", n=len(keep)):
        if keep:
            cache._append([by_id[ids[i]] for i in keep], vecs[keep])
    return {"added": len(keep), "skipped": len(ids) - len(keep), "dim": dim, "cosine": cos}


# ── CLI ────────────────────────────────────────────────
def parse_mix(text: str) -> dict[str, int]:
    """'cs.IR=200,cs.LG=300' -> {'cs.IR': 200, 'cs.LG': 300}"""
    out = {}
    for part in text.split(","):
        cat, _, n = part.partition("=")
        out[cat.strip()] = int(n)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m src.corpus", description="평가용 코퍼스")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="arXiv에서 모아 jsonl로")
    f.add_argument("--out", type=Path, default=Path("data/corpus/corpus.jsonl"))
    f.add_argument("--mix", default="", help="예: cs.IR=200,cs.LG=300 (없으면 기본 5만 건 비율)")
    f.add_argument("--years", default="", help="예: 2025-2026")
    # 권장 3초로도 5만 건을 받다 보면 429가 온다(2026-12-08에 28,724건에서 막힘)
    f.add_argument("--interval", type=float, default=3.0, help="arXiv 요청 간격(초)")

    e = sub.add_parser("encode", help="jsonl -> 벡터 파일 (Colab에서 실행)")
    e.add_argument("--in", dest="src", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--ids", type=Path, required=True)
    e.add_argument("--device", default="")
    e.add_argument("--batch", type=int, default=16)
    e.add_argument("--fp16", action="store_true")

    m = sub.add_parser("import", help="벡터 파일을 로컬 DB에 합치기")
    m.add_argument("--jsonl", type=Path, required=True)
    m.add_argument("--vecs", type=Path, required=True)
    m.add_argument("--ids", type=Path, required=True)
    m.add_argument("--check", type=int, default=50, help="재인코딩해 볼 건수(0이면 건너뜀)")

    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        years = YEARS
        if a.years:
            lo, _, hi = a.years.partition("-")
            years = tuple(range(int(lo), int(hi or lo) + 1))
        print(asyncio.run(fetch(a.out, parse_mix(a.mix) if a.mix else None, years,
                                ArxivSource(a.interval))))
    elif a.cmd == "encode":
        print({"encoded": encode(a.src, a.out, a.ids, a.device, a.batch, a.fp16)})
    else:
        print(merge(a.jsonl, a.vecs, a.ids, check=a.check))


if __name__ == "__main__":
    main()
