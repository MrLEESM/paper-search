"""논문 가져오기: HTTP 공통(요청 간격·재시도·오류 변환)과 arXiv·OpenAlex 수집 (HANDOFF 6)"""
import asyncio
import functools
import inspect
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import AsyncIterator, Protocol

import httpx

from .paper import Paper, RateLimited, SourceError
from .perf import stage


# ── HTTP 공통 ──────────────────────────────────────────
# 파이썬 기본 User-Agent는 막히는 곳이 있음(Groq는 Cloudflare 1010)
UA = os.getenv("USER_AGENT", "paper-search-course-project/0.2 (+httpx)")


class RateLimiter:
    """소스가 정한 요청 간격을 지킴"""

    def __init__(self, interval: float):
        self.interval = interval
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self) -> float:
        """다음 요청을 보낼 수 있을 때까지 기다리고, 기다린 초를 돌려줌"""
        async with self._lock:
            now = asyncio.get_running_loop().time()
            delay = max(0.0, self._next - now)
            if delay:
                await asyncio.sleep(delay)
            self._next = max(now, self._next) + self.interval
            return delay


def client(timeout: float = 60.0) -> httpx.AsyncClient:
    """소스들이 함께 쓰는 비동기 클라이언트(연결 재사용)"""
    return httpx.AsyncClient(timeout=timeout, headers={"User-Agent": UA}, follow_redirects=True)


async def get(cli: httpx.AsyncClient, url: str, params: dict, what: str) -> httpx.Response:
    """GET 1회"""
    try:
        r = await cli.get(url, params=params)
    except httpx.HTTPError as e:
        raise SourceError(f"{what} 요청 실패: {e}") from e
    if r.status_code in (429, 503):  # arXiv는 바쁠 때 503을 돌려줌
        after = r.headers.get("Retry-After", "")
        raise RateLimited(f"{what} 요청 한도 또는 과부하(HTTP {r.status_code})",
                          float(after) if after.replace(".", "", 1).isdigit() else 0)
    if r.status_code >= 400:
        raise SourceError(f"{what} HTTP {r.status_code}")
    return r


# ── 재시도 ─────────────────────────────────────────────
GIVE_UP_AFTER = 30.0
"""서버가 이보다 길게 기다리라고 하면 기다리지 않고 바로 포기한다.

OpenAlex는 하루 한도를 넘기면 `Retry-After: 14786`(4시간)을 돌려준다. 그 말을
그대로 따르면 검색 한 번이 몇 시간 멈추고, 재시도 3번이면 반나절이 된다.
규칙 6은 "429는 지수 백오프 후 다음 소스로"이므로, 긴 대기는 다음 소스로 넘기는 게 맞다.
"""


def retry(times: int = 3, wait: float = 2.0, on=(SourceError,)):
    """실패하면 wait를 2배씩 늘리며 다시 시도"""
    times = max(1, times)  # 0이면 함수를 부르지도 않고 None을 돌려주게 됨

    def deco(fn):
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*args, **kwargs):
                delay = wait
                for attempt in range(times):
                    try:
                        return await fn(*args, **kwargs)
                    except on as e:
                        after = getattr(e, "retry_after", 0) or 0
                        if attempt == times - 1 or after > GIVE_UP_AFTER:
                            raise
                        await asyncio.sleep(max(delay, after))
                        delay *= 2
            return awrapper

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            delay = wait
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except on as e:
                    after = getattr(e, "retry_after", 0) or 0
                    if attempt == times - 1 or after > GIVE_UP_AFTER:
                        raise
                    time.sleep(max(delay, after))
                    delay *= 2
        return wrapper
    return deco


class PaperSource(Protocol):
    name: str

    def fetch(self, cli: httpx.AsyncClient, queries: list[str], n: int) -> AsyncIterator[Paper]:
        """검색어들로 후보를 하나씩 내보냄(비동기 제너레이터)"""
        ...


# ── arXiv ──────────────────────────────────────────────
ARXIV = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
DOI = "10.48550/arxiv.{}"  # arXiv 논문의 DOI 규칙


MAX_TERMS = 4  # AND가 늘수록 모두 들어 있는 논문만 남아 결과가 0건이


def terms(keywords: str) -> str:
    """arXiv는 영어 색인이라 한국어는 걸리지 않음"""
    found = re.findall(r"[A-Za-z0-9\-]+", keywords)[:MAX_TERMS]
    return " AND ".join(f"all:{t}" for t in found)


def parse(xml: bytes) -> list[Paper]:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        raise SourceError(f"arXiv 응답 해석 실패: {e}") from e
    papers = []
    for e in root.findall("a:entry", NS):
        link = e.findtext("a:id", "", NS)
        ident = re.sub(r"v\d+$", "", link.rsplit("/abs/", 1)[-1])  # 버전 표기(v2)를 떼야 1건
        papers.append(Paper(
            id=ident,
            title=" ".join(e.findtext("a:title", "", NS).split()),
            abstract=" ".join(e.findtext("a:summary", "", NS).split()),
            published=e.findtext("a:published", "", NS)[:10],
            url=link,
            categories=[c.get("term") for c in e.findall("a:category", NS)],
            doi=DOI.format(ident),
            source="arxiv",
        ))
    return papers


async def each_query(one, cli: httpx.AsyncClient, queries: list[str],
                     n: int) -> AsyncIterator[list[Paper]]:
    """검색어를 하나씩 보낸다"""
    last, ok = None, 0
    for q in queries:
        try:
            papers = await one(cli, q, n)
        except Exception as e:
            last = e
            continue
        ok += 1
        yield papers
    if last is not None and not ok:
        raise last


class ArxivSource:
    name = "arxiv"

    def __init__(self, interval: float = 3.0):
        self.limiter = RateLimiter(interval)  # arXiv 권장 요청 간격 3초

    @retry(times=3, wait=3.0)
    async def _one(self, cli: httpx.AsyncClient, query: str, n: int,
                   start: int = 0, sort: str = "relevance") -> list[Paper]:
        # start/sort는 코퍼스 수집(corpus.py)이  사용
        with stage("arxiv_wait"):
            await self.limiter.wait()
        with stage("arxiv_fetch", query=query) as rec:
            # 날짜순은 오래된 쪽부터
            r = await get(cli, ARXIV, {"search_query": query, "start": start, "max_results": n,
                                       "sortBy": sort,
                                       "sortOrder": "ascending" if sort == "submittedDate"
                                       else "descending"}, "arXiv")
            papers = parse(r.content)
            rec["n"] = len(papers)
            return papers

    async def fetch(self, cli: httpx.AsyncClient, queries: list[str],
                    n: int) -> AsyncIterator[Paper]:
        # 같은 소스 안은 간격 때문에 순차
        qs = [t for t in (terms(q) for q in queries) if t]
        async for papers in each_query(self._one, cli, qs, n):
            for p in papers:
                yield p


# ── OpenAlex ───────────────────────────────────────────
API = "https://api.openalex.org/works"
FIELDS = ("id,doi,title,abstract_inverted_index,publication_date,primary_topic,"
          "referenced_works")  # referenced_works = 인용랭크(PageRank)의 간선


def abstract_of(inverted: dict | None) -> str:
    """abstract_inverted_index(낱말 -> 나온 위치들)를 원문 순서로 되돌림"""
    if not inverted:
        return ""  # OpenAlex는 저작권 때문에 초록이 없는 논문이 많음
    at = sorted((i, word) for word, idxs in inverted.items() for i in idxs)
    return " ".join(word for _, word in at)


def _paper(w: dict) -> Paper:
    doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
    topic = (w.get("primary_topic") or {}).get("display_name")
    return Paper(
        id=(w.get("id") or "").rsplit("/", 1)[-1],  # https://openalex.org/W123 -> W123
        title=" ".join((w.get("title") or "").split()),
        abstract=abstract_of(w.get("abstract_inverted_index")),
        published=(w.get("publication_date") or "")[:10],
        url=f"https://doi.org/{doi}" if doi else (w.get("id") or ""),
        categories=[topic] if topic else [],
        doi=doi,
        source="openalex",
        refs=[r.rsplit("/", 1)[-1] for r in (w.get("referenced_works") or [])],
    )


class OpenAlexSource:
    """arXiv와 달리 한국어 검색어도 그대로 넘김(한국어 제목 논문이 색인되어 있음)"""

    name = "openalex"

    def __init__(self, interval: float = 0.2, mailto: str | None = None):
        self.limiter = RateLimiter(interval)
        # mailto를 붙이면 한도가 넉넉해지지만 주소가 외부로 나감
        self.mailto = mailto if mailto is not None else os.getenv("OPENALEX_MAILTO", "")

    @retry(times=3, wait=1.0)
    async def _one(self, cli: httpx.AsyncClient, query: str, n: int) -> list[Paper]:
        params = {"search": query, "per-page": min(max(n, 1), 200), "select": FIELDS}
        if self.mailto:
            params["mailto"] = self.mailto
        with stage("openalex_wait"):
            await self.limiter.wait()
        with stage("openalex_fetch", query=query) as rec:
            r = await get(cli, API, params, "OpenAlex")
            try:
                works = r.json().get("results", [])
            except ValueError as e:
                raise SourceError(f"OpenAlex 응답 해석 실패: {e}") from e
            rec["n"] = len(works)
            return [_paper(w) for w in works]

    async def fetch(self, cli: httpx.AsyncClient, queries: list[str],
                    n: int) -> AsyncIterator[Paper]:
        qs = [q for q in queries if q.strip()]
        async for papers in each_query(self._one, cli, qs, n):
            for p in papers:
                if p.id:
                    yield p


# ── 여러 소스를 한꺼번에 ────────────────────────────────
def default_sources() -> list[PaperSource]:
    return [ArxivSource(), OpenAlexSource()]  # KCI는 키 발급 후 추가


async def collect(queries: list[str], n: int = 100,
                  sources: list[PaperSource] | None = None) -> tuple[list[Paper], list[str]]:
    """반환: (후보 목록, 소스별 문제 메시지)"""
    sources = sources if sources is not None else default_sources()
    papers: list[Paper] = []
    seen: set[str] = set()
    problems: list[str] = []

    async def drain(src: PaperSource) -> None:
        try:
            async for p in src.fetch(cli, queries, n):
                key = (p.doi or p.id).lower()
                if key and key not in seen:
                    seen.add(key)
                    papers.append(p)
        except Exception as e:  # 한 소스가 죽어도 검색은 계속되어야 함
            problems.append(f"{src.name}: {e}")

    async with client() as cli:
        await asyncio.gather(*(drain(s) for s in sources))
    if problems and not papers:
        raise SourceError(" / ".join(problems))
    return papers, problems
