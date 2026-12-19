"""전체 테스트 (가짜 서버·가짜 모델만 씀, 실제 API 호출 없음)"""
import asyncio
import json
import math
import time
import urllib.error

import httpx
import numpy as np
import pytest

from . import analyze as an
from . import corpus as cp
from . import perf
from . import search as llm
from .paper import Paper, SearchError, SourceError
from .search import bm25, expand_query, parse_queries, rrf, split_lang, tokenize
from .sources import ArxivSource, OpenAlexSource, RateLimiter, abstract_of, collect
from .storage import InMemoryRepository, SqliteRepository, VectorCache
from . import evaluate as ev
from .evaluate import (boot_ci, evaluate, kappa, mrr, ndcg_at, precision_at,
                              read_labels, recall_at, score_one, sign_flip_test, win_loss)
from .measure import fix_ids, migrate


@pytest.fixture(autouse=True)
def tmp_perf_log(tmp_path, monkeypatch):
    # 테스트 기록이 실제 성능 통계(data/perf)에 섞이지 않게 함
    monkeypatch.setenv("PERF_LOG", str(tmp_path / "perf.jsonl"))


@pytest.fixture(params=["memory", "sqlite"])
def repo(request, tmp_path):
    """같은 테스트를 두 저장소로 돌림 (Repository Protocol 교체 확인)"""
    return InMemoryRepository() if request.param == "memory" else SqliteRepository(tmp_path / "t.db")


# ══ 패키지: 검색어·점수·성능 기록·저장소·벡터 파일 ════


# ── 검색어 만들기 (AI) ─────────────────────────────────


def test_parse_queries_keeps_clean_english_lines():
    text = "1. prompt injection defense\n- indirect prompt injection\n\"LLM agent security\"\n간접 인젝션 방어\nEnglish:\n"
    assert parse_queries(text) == ["prompt injection defense", "indirect prompt injection",
                                   "LLM agent security", "간접 인젝션 방어"]


def test_split_lang():
    assert split_lang(["prompt injection", "간접 인젝션 방어", "LLM 보안"]) == (
        ["prompt injection"], ["간접 인젝션 방어", "LLM 보안"])


def test_expand_without_key_uses_english_words(monkeypatch):
    for env in ("GEMINI_API_KEY", "MISTRAL_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    assert expand_query("RAG 기반 prompt injection 방어") == (["RAG prompt injection"], None)
    # 영어가 없으면 요청 문장을 그대로  사용
    assert expand_query("한국어만") == (["한국어만"], None)


def test_chain_falls_through_to_next_model(monkeypatch):
    calls = []

    def fake_chat(url, key, model, prompt):
        calls.append(model)
        if model == "bad":
            raise urllib.error.HTTPError(url, 429, "limit", None, None)
        return "prompt injection defense"

    monkeypatch.setattr(llm, "_chat", fake_chat)
    monkeypatch.setattr(llm, "_paused", {})
    monkeypatch.setenv("MODEL_CHAIN", "groq:bad,openrouter:good")
    monkeypatch.setenv("GROQ_API_KEY", "k1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k2")
    assert llm.ask_llm("x", llm.parse_queries) == (["prompt injection defense"], "openrouter:good")
    assert calls == ["bad", "good"]


def test_no_ai_switch_falls_back_to_english_words(monkeypatch):
    """NO_AI=1이면 AI를 부르지 않고 요청 속 영어 낱말로만 검색한다 (규칙 9)"""
    from . import search as llm

    monkeypatch.setenv("NO_AI", "1")
    queries, used = llm.expand_query("그래프 신경망으로 recommender system의 cold start 문제")

    assert used is None  # 모델을 쓰지 않
    assert queries == ["recommender system cold start"]

    # 영어가 한 글자도 없으면 요청 문장을 그대로  사용
    assert llm.expand_query("그래프 신경망 콜드 스타트") == (["그래프 신경망 콜드 스타트"], None)
    assert llm.expand_query("   ") == ([], None)  # 빈 요청은 그대로 빈 목록


# ── 점수·순위 ──────────────────────────────────────────


def test_bm25_prefers_matching_doc():
    s = bm25("prompt injection", ["prompt injection attack on llm", "image segmentation network"])
    assert s[0] > s[1] == 0


def test_bm25_matches_korean_with_different_endings():
    s = bm25("프롬프트 인젝션", ["프롬프트 인젝션을 막는 방법", "이미지 분할 신경망"])
    assert s[0] > s[1] == 0


def test_rrf_combines_ranks():
    a = np.array([3.0, 2.0, 1.0])
    b = np.array([1.0, 3.0, 2.0])
    assert rrf(a, b).argmax() == 1  # 두 목록 모두 상위인 문서가 1등


def test_tokenize_mixes_korean_bigrams_and_english_words():
    assert tokenize("Prompt 인젝션을") == ["prompt", "인젝", "젝션", "션을"]


# ── 성능 기록 ──────────────────────────────────────────


def test_stage_records_time_items_and_failure():
    with perf.stage("ok_step", n=10):
        pass
    with pytest.raises(ValueError):
        with perf.stage("bad_step"):
            raise ValueError
    recs = perf.load()
    assert [(r["stage"], r["ok"], r["n"]) for r in recs] == [("ok_step", True, 10), ("bad_step", False, None)]
    assert recs[1]["error"] == "ValueError"


def test_timed_works_for_sync_and_async():
    @perf.timed("sync_fn")
    def f():
        return 1

    @perf.timed("async_fn")
    async def g():
        return 2

    assert f() == 1 and asyncio.run(g()) == 2
    assert [r["stage"] for r in perf.load()] == ["sync_fn", "async_fn"]


def test_run_groups_stages_and_summary_share():
    with perf.run("search") as recs:
        with perf.stage("a", n=4):
            pass
    assert [r["stage"] for r in recs] == ["a", "total"]
    assert recs[0]["run"] == recs[1]["run"] != "-"
    rows = {r["stage"]: r for r in perf.summarize()}
    assert rows["a"]["count"] == 1 and rows["total"]["share_pct"] is None
    assert 0 <= rows["a"]["share_pct"] <= 100


def test_summary_stats():
    recs = [{"run": "r", "stage": "total", "sec": 10.0, "ok": True},
            {"run": "r", "stage": "x", "sec": 2.0, "n": 4, "ok": True},
            {"run": "r", "stage": "x", "sec": 6.0, "n": 4, "ok": False}]
    x = {r["stage"]: r for r in perf.summarize(recs)}["x"]
    assert (x["count"], x["mean_s"], x["total_s"], x["items_per_s"], x["fail_rate"], x["share_pct"]) == (2, 4.0, 8.0, 1.0, 0.5, 80.0)


# ── 저장소 ─────────────────────────────────────────────


def _paper(pid="1"):
    return Paper(id=pid, title="T", abstract="A", published="2026-01-02", url="u",
                 categories=["cs.CR", "cs.AI"])


def test_papers_vec_rows_and_meta_roundtrip(repo):
    repo.add_papers([_paper()], [0])
    got = repo.papers(["1", "없는id"])
    assert len(got) == 1 and got[0].title == "T" and got[0].categories == ["cs.CR", "cs.AI"]
    assert got[0].year == 2026
    assert repo.vec_rows() == {"1": 0}
    assert repo.meta("vec_model") is None
    repo.set_meta("vec_model", "m1")
    assert repo.meta("vec_model") == "m1"
    repo.clear_vectors()
    assert repo.vec_rows() == {} and len(repo.papers(["1"])) == 1  # 논문은 남고 행 번호만 지워짐


def test_same_id_updates_instead_of_duplicating(repo):
    repo.add_papers([_paper()], [0])
    repo.add_papers([Paper(id="1", title="새 제목", abstract="A", published="2026-01-02", url="u")], [3])
    assert repo.vec_rows() == {"1": 3}
    assert [p.title for p in repo.papers(["1"])] == ["새 제목"]


def test_papers_handles_more_ids_than_sqlite_placeholder_limit(repo):
    """SQLite는 한 질의의 물음표를 32,766개로 제한"""
    many = [_paper(str(i)) for i in range(2000)]
    repo.add_papers(many, range(2000))

    got = repo.papers([str(i) for i in range(2000)] + ["없는id"])

    assert len(got) == 2000
    assert [p.id for p in got[:3]] == ["0", "1", "2"]  # 물어본 순서 그대로


# ── 벡터 파일 ──────────────────────────────────────────


class FakeModel:
    """인코딩 호출을 기록하는 가짜 모델 (BGE 없이 캐시 동작만 확인)"""

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts, normalize_embeddings=False, batch_size=None):
        self.calls.append(list(texts))
        return np.array([[1.0, len(t) / 100] for t in texts], dtype=np.float32)


def _vec_paper(pid, pad=""):
    return Paper(id=pid, title=pid.upper(), abstract=pid * 3 + pad, published="2026-01-01",
                 url=f"u/{pid}")


def test_cache_encodes_only_new_papers(repo, tmp_path):
    model, cache = FakeModel(), VectorCache("m1", repo, tmp_path)
    a, b, c = _vec_paper("a"), _vec_paper("b", "길게" * 20), _vec_paper("c")
    first = cache.vectors([a, b], model)
    second = cache.vectors([b, a, c], model)
    assert [len(call) for call in model.calls] == [2, 1]  # 두 번째 검색은 새 논문 1건만
    assert model.calls[1] == ["C. ccc"]
    assert len(cache) == 3
    np.testing.assert_allclose(second[:2], first[::-1], atol=1e-3)  # 길이순 배치 뒤에도 짝이 유지됨


def test_cache_reloads_from_disk_and_resets_when_model_changes(repo, tmp_path):
    VectorCache("m1", repo, tmp_path).vectors([_vec_paper("a"), _vec_paper("b")], FakeModel())
    again, model = VectorCache("m1", repo, tmp_path), FakeModel()
    assert len(again) == 2 and again.index == {"a": 0, "b": 1}
    assert again.vectors([_vec_paper("b")], model).shape == (1, 2) and model.calls == []  # 재인코딩 없음
    assert len(VectorCache("m2", repo, tmp_path)) == 0  # 모델이 바뀌면 처음부터


def test_cache_appends_instead_of_rewriting(repo, tmp_path):
    cache = VectorCache("m1", repo, tmp_path)
    cache.vectors([_vec_paper("a")], FakeModel())
    one_row = (tmp_path / "vecs.f16.raw").stat().st_size
    cache.vectors([_vec_paper("b")], FakeModel())
    assert (tmp_path / "vecs.f16.raw").stat().st_size == one_row * 2


def test_cache_keeps_rows_it_did_not_write(repo, tmp_path):
    """DB가 모르는 행은 자르 안 함"""
    first = VectorCache("m1", repo, tmp_path)
    first.vectors([_vec_paper("a")], FakeModel())
    before = first.vectors([_vec_paper("a")], FakeModel())[0].copy()
    with (tmp_path / "vecs.f16.raw").open("ab") as f:  # 남이 붙였거나 멈춘 흔적
        f.write(np.zeros(2, dtype=np.float16).tobytes())

    again = VectorCache("m1", repo, tmp_path)
    assert (tmp_path / "vecs.f16.raw").stat().st_size == 8  # 자르지 않음
    assert len(again.index) == 1  # 그 행은 아무 논문도 가리키지 않음

    # 다음 벡터는 남는 행 뒤(2번)에 붙고, 먼저 넣은 논문의 벡터는 그대로여야
    again.vectors([_vec_paper("b")], FakeModel())
    assert again.index["b"] == 2
    assert (again.vectors([_vec_paper("a")], FakeModel())[0] == before).all()


def test_cache_survives_deleted_papers(repo, tmp_path):
    """논문을 지워 행 번호에 빈칸이 생겨도 남은 벡터를 자르거나 덮어쓰 안 함"""
    cache = VectorCache("m1", repo, tmp_path)
    cache.vectors([_vec_paper("a"), _vec_paper("b"), _vec_paper("c")], FakeModel())
    kept = cache.vectors([_vec_paper("c")], FakeModel())[0].copy()  # 마지막 행(2번)

    repo.add_papers([], [])  # 저장소에서 a, b를 지움 (fix_ids가 하는 일)
    for gone in ("a", "b"):
        if hasattr(repo, "db"):
            with repo._lock, repo.db:
                repo.db.execute("DELETE FROM papers WHERE id = ?", (gone,))
        else:
            repo._papers.pop(gone), repo._rows.pop(gone)

    again, model = VectorCache("m1", repo, tmp_path), FakeModel()
    assert again.index == {"c": 2}
    np.testing.assert_allclose(again.vectors([_vec_paper("c")], model)[0], kept, atol=1e-3)
    assert model.calls == []  # c는 다시 인코딩하지 않음

    again.vectors([_vec_paper("d")], model)  # 새 논문은 파일 끝에 붙어야 함 (행 3)
    assert again.index["d"] == 3
    np.testing.assert_allclose(again.vectors([_vec_paper("c")], model)[0], kept, atol=1e-3)


def test_refuses_when_db_and_cache_do_not_match(tmp_path):
    """새 DB + 옛 캐시 조합이면 벡터 파일을 지우지 않고 멈춘다"""
    import pytest

    from .storage import VectorCache
    from .paper import SearchError
    from .storage import SqliteRepository

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    raw = cache_dir / "vecs.f16.raw"
    raw.write_bytes(b"x" * 1024)

    with pytest.raises(SearchError, match="짝이 맞지 않습니다"):
        VectorCache("m1", SqliteRepository(tmp_path / "새DB.db"), cache_dir)

    assert raw.exists() and raw.stat().st_size == 1024  # 파일은 그대로


def test_cache_dir_follows_the_database(tmp_path):
    """CACHE_DIR을 따로 주지 않으면 캐시는 DB 파일 옆에 생긴다"""
    from .storage import VectorCache
    from .storage import SqliteRepository

    (tmp_path / "데이터").mkdir()
    repo = SqliteRepository(tmp_path / "데이터" / "papers.db")

    assert VectorCache("m1", repo).dir == tmp_path / "데이터" / "cache"


def test_two_caches_on_one_file_do_not_reuse_row_numbers(repo, tmp_path):
    """화면과 수집 스크립트가 같은 벡터 파일에 동시에 붙이는 경우"""
    first = VectorCache("m1", repo, tmp_path)
    second = VectorCache("m1", repo, tmp_path)  # 같은 시점에 뜬 다른 프로세스

    first.vectors([_vec_paper("a")], FakeModel())
    second.vectors([_vec_paper("b", "길게" * 20)], FakeModel())

    assert repo.vec_rows() == {"a": 0, "b": 1}

    fresh = VectorCache("m1", repo, tmp_path)  # 다시 띄워 파일에서 읽기
    model = FakeModel()
    got = fresh.vectors([_vec_paper("a"), _vec_paper("b", "길게" * 20)], model)
    assert model.calls == []  # 둘 다 캐시에 있음
    assert got[0][1] != got[1][1]  # 초록 길이가 다르므로 벡터도 달라야 함(남의 벡터가 아님)


def test_missing_vector_file_rebuilds_instead_of_crashing(repo, tmp_path):
    """캐시 파일만 지우고 DB를 남기면 없는 행을 읽어 IndexError로 죽던 자리"""
    VectorCache("m1", repo, tmp_path).vectors([_vec_paper("a")], FakeModel())
    (tmp_path / "vecs.f16.raw").unlink()

    cache, model = VectorCache("m1", repo, tmp_path), FakeModel()
    assert len(cache) == 0  # 행 번호를 버렸음
    assert cache.vectors([_vec_paper("a")], model).shape == (1, 2)  # 다시 인코딩해서 돌려줌
    assert len(model.calls) == 1


# ══ 비동기 소스: 파싱·간격·429 재시도·합치기 ══════════


ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v2</id>
    <title>Indirect Prompt
      Injection Defense</title>
    <summary>  We study   defenses.  </summary>
    <published>2024-01-02T00:00:00Z</published>
    <category term="cs.CR"/>
    <category term="cs.AI"/>
  </entry>
</feed>"""


def fake_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def atom_handler(calls: list):
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, content=ATOM.encode())
    return handler


@pytest.fixture
def no_wait(monkeypatch):
    """재시도 대기를 건너뜀(간격 자체는 test_rate_limiter_keeps_interval에서 확인)"""
    slept = []

    async def instant(sec):
        slept.append(sec)

    monkeypatch.setattr(asyncio, "sleep", instant)
    return slept


async def test_arxiv_parses_entry_and_strips_version():
    calls: list = []
    src = ArxivSource(interval=0)
    async with fake_client(atom_handler(calls)) as cli:
        got = [p async for p in src.fetch(cli, ["prompt injection defense"], 10)]

    assert len(got) == 1
    p = got[0]
    assert p.id == "2401.00001"  # 버전 표기 v2 제거
    assert p.doi == "10.48550/arxiv.2401.00001"
    assert p.source == "arxiv"
    assert p.title == "Indirect Prompt Injection Defense"  # 줄바꿈·여백 정리
    assert p.abstract == "We study defenses."
    assert p.year == 2024
    assert p.categories == ["cs.CR", "cs.AI"]
    assert "all%3Aprompt" in calls[0] and "AND" in calls[0]


async def test_arxiv_skips_korean_only_query():
    """arXiv는 영어 색인이라 한국어만인 검색어는 요청조차 보내지 않음(간격도 쓰지 않음)"""
    calls: list = []
    async with fake_client(atom_handler(calls)) as cli:
        got = [p async for p in ArxivSource(interval=0).fetch(cli, ["프롬프트 인젝션 방어"], 10)]

    assert got == []
    assert calls == []


async def test_arxiv_retries_after_429_with_server_wait(no_wait):
    tries = []

    def handler(request):
        tries.append(1)
        if len(tries) == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, content=ATOM.encode())

    async with fake_client(handler) as cli:
        got = [p async for p in ArxivSource(interval=0).fetch(cli, ["defense"], 5)]

    assert len(got) == 1
    assert len(tries) == 2
    assert max(no_wait) >= 7  # 서버가 알려준 시간을 기본 대기보다 우선


async def test_arxiv_gives_up_after_all_retries(no_wait):
    tries = []

    def handler(request):
        tries.append(1)
        return httpx.Response(500)

    with pytest.raises(SourceError):
        async with fake_client(handler) as cli:
            [p async for p in ArxivSource(interval=0).fetch(cli, ["defense"], 5)]

    assert len(tries) == 3  # @retry(times=3)


async def test_arxiv_keeps_other_queries_when_one_fails(no_wait):
    """검색어 하나가 실패해도 나머지 검색어는 계속 보낸다"""
    tries: list[str] = []

    def handler(request):
        tries.append(str(request.url))
        if "broken" in str(request.url):
            return httpx.Response(500)
        return httpx.Response(200, content=ATOM.encode())

    async with fake_client(handler) as cli:
        got = [p async for p in ArxivSource(interval=0).fetch(
            cli, ["broken thing", "defense"], 5)]

    assert len(got) == 1  # 두 번째 검색어의 결과는 살아남는다
    assert sum("broken" in u for u in tries) == 3  # 첫 검색어는 재시도 후 포기


def test_perf_load_skips_broken_line(tmp_path):
    """기록 중 꺼져 마지막 줄이 반쯤 써져도 성능 표는 나와야"""
    log = tmp_path / "perf.jsonl"
    good = json.dumps({"run": "a", "stage": "total", "sec": 1.0})
    log.write_text(good + "\n" + '{"run": "b", "sta' + "\n", encoding="utf-8")
    assert [r["run"] for r in perf.load(log)] == ["a"]


async def test_long_retry_after_gives_up_instead_of_sleeping(no_wait):
    """하루 한도를 넘긴 OpenAlex는 Retry-After로 4시간을 요구"""
    tries = []

    def handler(request):
        tries.append(1)
        return httpx.Response(429, headers={"Retry-After": "14786"})

    with pytest.raises(SourceError):
        async with fake_client(handler) as cli:
            [p async for p in OpenAlexSource(interval=0).fetch(cli, ["defense"], 5)]

    assert len(tries) == 1  # 다시 시도하지 않음
    assert no_wait == []  # 한 번도 잠들지 않음


def test_openalex_abstract_rebuilt_in_order():
    assert abstract_of({"defense": [2], "Prompt": [0], "injection": [1]}) == "Prompt injection defense"
    assert abstract_of(None) == ""  # 초록이 없는 논문(저작권)도 그대로 통과


async def test_openalex_takes_korean_query():
    def handler(request):
        assert "search=" in str(request.url)
        return httpx.Response(200, json={"results": [{
            "id": "https://openalex.org/W123",
            "doi": "https://doi.org/10.1234/ABC",
            "title": "간접 프롬프트 인젝션",
            "abstract_inverted_index": {"방어": [1], "기법": [0]},
            "publication_date": "2025-03-04",
            "primary_topic": {"display_name": "Security"},
        }]})

    src = OpenAlexSource(interval=0, mailto="")  # 주소는 보내지 않음
    async with fake_client(handler) as cli:
        got = [p async for p in src.fetch(cli, ["프롬프트 인젝션 방어"], 5)]

    assert len(got) == 1
    p = got[0]
    assert p.id == "W123"
    assert p.doi == "10.1234/abc"  # 대소문자 통일(중복 제거 기준)
    assert p.source == "openalex"
    assert p.abstract == "기법 방어"
    assert p.categories == ["Security"]
    assert p.year == 2025


class FakeSource:
    """collect 시험용"""

    def __init__(self, name, papers=(), error=""):
        self.name, self._papers, self._error = name, papers, error

    async def fetch(self, cli, queries, n):
        if self._error:
            raise SourceError(self._error)
        for p in self._papers:
            await asyncio.sleep(0)  # 다른 소스에 차례를 넘김
            yield p


def paper(pid, doi, source) -> Paper:
    return Paper(id=pid, title=pid, abstract="", published="2024-01-01", url="",
                 doi=doi, source=source)


async def test_collect_merges_sources_and_dedupes_by_doi():
    a = paper("2401.1", "10.48550/arxiv.2401.1", "arxiv")
    same = paper("W1", "10.48550/ARXIV.2401.1", "openalex")  # 같은 논문, 대소문자만 다름
    other = paper("W2", "10.1/x", "openalex")

    papers, problems = await collect(["q"], 5, [FakeSource("arxiv", [a]),
                                                FakeSource("openalex", [same, other])])

    assert {p.id for p in papers} == {"2401.1", "W2"}
    assert problems == []


async def test_collect_survives_one_source_failing():
    ok = paper("W2", "10.1/x", "openalex")

    papers, problems = await collect(["q"], 5, [FakeSource("arxiv", error="HTTP 500"),
                                                FakeSource("openalex", [ok])])

    assert [p.id for p in papers] == ["W2"]
    assert len(problems) == 1 and "arxiv" in problems[0]


async def test_collect_raises_when_every_source_fails():
    with pytest.raises(SourceError):
        await collect(["q"], 5, [FakeSource("a", error="x"), FakeSource("b", error="y")])


async def test_rate_limiter_keeps_interval():
    lim = RateLimiter(0.05)
    assert await lim.wait() == 0  # 첫 요청은 바로

    t0 = time.perf_counter()
    await asyncio.gather(lim.wait(), lim.wait())  # 동시에 깨어나도 간격을 지켜야 함
    assert time.perf_counter() - t0 >= 0.09


# ══ 평가 지표·검정·일치율, 풀 이어받기, 옛 자료 정비 ══


# ── 평가 지표·검정 ─────────────────────────────────────


def test_ndcg_matches_hand_calculation():
    # 순위 [2, 0, 1], 이상적 순위 [2, 1, 0]
    got = ndcg_at([2, 0, 1], [2, 1, 0], 10)
    assert got == pytest.approx(3.5 / (3 + 1 / math.log2(3)), rel=1e-6)
    assert ndcg_at([2, 1, 0], [2, 1, 0], 10) == pytest.approx(1.0)  # 완벽한 순위
    assert ndcg_at([0, 0, 0], [2, 1, 0], 10) == 0.0
    assert ndcg_at([0], [0], 10) == 0.0  # 관련 논문이 없으면 0 (0으로 나누지 않음)


def test_precision_recall_mrr():
    assert precision_at([2, 0, 1, 0], 10) == pytest.approx(0.2)  # 10건 기준이라 2/10
    assert precision_at([2, 1], 2) == pytest.approx(1.0)
    assert recall_at([2, 0, 1], [2, 1, 1], 20) == pytest.approx(2 / 3)
    assert mrr([0, 0, 1]) == pytest.approx(1 / 3)
    assert mrr([0, 0, 0]) == 0.0


def test_unjudged_counts_as_irrelevant_only_outside_pool():
    qrels = {("q1", "a"): 2, ("q1", "b"): 0}
    judged = {"a", "b", "c"}  # c는 풀에 있지만 라벨이 비어 있음
    s = score_one(["a", "c", "z"], "q1", qrels, judged)
    assert s["MRR"] == pytest.approx(1.0)
    # c(라벨 없음)도 z(풀 밖)도 관련으로 세지 않음 -> 상위 10건 중 1건만 관련
    assert s["P@10"] == pytest.approx(0.1)


def test_bootstrap_interval_contains_mean_and_is_repeatable():
    values = [0.1, 0.4, 0.5, 0.9, 0.3]
    low, high = boot_ci(values, 500)
    assert low <= sum(values) / len(values) <= high
    assert boot_ci(values, 500) == (low, high)  # 시드 고정이라 다시 돌려도 같음


def _runs() -> dict:
    order = {"bm25": ["b", "a"], "dense": ["a", "b"], "hybrid": ["a", "b"]}
    forms = {f: {"text": f, "order": order} for f in ("ko", "mixed", "en")}
    return {"made_at": "2026-11-25", "model": "m", "questions": {"q1": {"forms": forms}}}


def test_evaluate_and_win_loss():
    qrels = {("q1", "a"): 2, ("q1", "b"): 0}
    res = evaluate(_runs(), qrels, rounds=50)

    assert res["questions"] == 1 and res["labels"] == 2
    assert res["by_config"]["hybrid"]["nDCG@10"]["mean"] == pytest.approx(1.0)
    assert res["by_config"]["bm25"]["nDCG@10"]["mean"] < 1.0  # 관련 논문을 2등에 둠
    assert res["by_form"]["ko"]["dense"]["MRR"]["mean"] == pytest.approx(1.0)

    assert win_loss(_runs(), qrels, "hybrid", "bm25") == {"win": 1, "tie": 0, "loss": 0}
    assert win_loss(_runs(), qrels, "hybrid", "dense") == {"win": 0, "tie": 1, "loss": 0}


def test_read_labels_skips_blank_rows(tmp_path):
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "라벨링"
    ws.append(["질문번호", "질문", "논문 id", "제목", "초록", "출처", "링크", "라벨", "메모"])
    ws.append(["q1", "질문", "a", "제목", "초록", "arxiv", "u", 2, None])
    ws.append(["q1", "질문", "b", "제목", "초록", "arxiv", "u", None, None])  # 아직 안 매김
    ws.append(["q1", "질문", "c", "제목", "초록", "arxiv", "u", "0", None])  # 문자열로 들어와도 됨
    path = tmp_path / "labels.xlsx"
    wb.save(path)

    qrels = read_labels(path)

    assert qrels == {("q1", "a"): 2, ("q1", "c"): 0}


def test_sign_flip_test_is_exact_and_symmetric():
    from .evaluate import sign_flip_test

    # 5개 질문에서 모두 a가 이기면, 부호를 전부 맞게 뽑을 경우는 2^5=32 중 2가지
    s = sign_flip_test([1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0])
    assert s["exact"] and s["n"] == 5 and s["wins"] == 5
    assert s["p"] == pytest.approx(2 / 32)
    assert s["mean_diff"] == pytest.approx(1.0)

    # 같은 값이면 비교할 차이가 없으므로 p=1
    assert sign_flip_test([0.5, 0.5], [0.5, 0.5]) == {
        "n": 0, "wins": 0, "mean_diff": 0.0, "p": 1.0, "exact": True}

    # 방향을 바꿔도 p는 같고 평균 차이의 부호만 뒤집힌다
    a = sign_flip_test([0.3, 0.9, 0.1], [0.5, 0.2, 0.4])
    b = sign_flip_test([0.5, 0.2, 0.4], [0.3, 0.9, 0.1])
    assert a["p"] == b["p"] and a["mean_diff"] == pytest.approx(-b["mean_diff"])


def test_kappa_matches_hand_calculation():
    
    assert kappa([(2, 2), (1, 1), (0, 0)], False) == pytest.approx(1.0)  # 완전 일치
    # 2x2 교차표: 사람 0/AI 0 둘, 사람 2/AI 2 둘, 엇갈림 없음 -> 1.0
    assert kappa([(0, 0), (0, 0), (2, 2), (2, 2)], True) == pytest.approx(1.0)
    # 등급이 2 차이 나는 쪽이 1 차이보다 더 깎인다
    far = kappa([(2, 0), (1, 1), (0, 0), (2, 2)], True)
    near = kappa([(2, 1), (1, 1), (0, 0), (2, 2)], True)
    assert far < near


def test_by_config_bootstraps_questions_not_question_form_pairs():
    """주 표의 표본은 질문 수여야"""
    from .evaluate import evaluate

    runs = {"questions": {}}
    for qid in ("q1", "q2"):
        runs["questions"][qid] = {"forms": {f: {"order": {c: ["a", "b"] for c in
                                                          ("bm25", "dense", "hybrid")}}
                                            for f in ("ko", "mixed", "en")}}
    qrels = {("q1", "a"): 2, ("q1", "b"): 0, ("q2", "a"): 0, ("q2", "b"): 2}

    out = evaluate(runs, qrels, rounds=50)

    assert out["by_config"]["hybrid"]["nDCG@10"]["n"] == 2  # 6이 아니라 2(질문 수)


def test_make_pool_resumes_and_keeps_other_questions(tmp_path, monkeypatch):
    """끊긴 뒤 다시 돌리면 끝난 질문은 검색하지 않고, 다른 질문 기록도 지우 안 함"""

    out = tmp_path / "eval"
    out.mkdir()
    forms = {f: {"text": "t", "order": {c: ["p1"] for c in ev.CONFIGS}}
             for f in ev.FORMS}
    ev.save_runs({"questions": {"q01": {"field": "a", "forms": forms},
                                       "q99": {"field": "b", "forms": forms}}}, out)

    def boom(*a, **k):  # 이어받기가 되면 검색은 한 번도 불리지 않아야
        raise AssertionError("끝난 질문을 다시 검색했다")

    monkeypatch.setattr(ev, "search_one", boom)
    monkeypatch.setattr(ev, "load_model", lambda: None)
    monkeypatch.setattr(ev, "VectorCache", lambda *a, **k: None)
    monkeypatch.setenv("DB_PATH", str(tmp_path / "t.db"))

    runs, pool = ev.build([{"qid": "q01", "field": "a", "ko": "", "mixed": "", "en": ""}],
                                 n=1, top=1, out=out)
    assert set(runs["questions"]) == {"q01", "q99"}  # 안 돌린 질문도 남음
    assert pool == {"q01": {}}  # DB가 비어 있으니 풀은 비지만 검색은 하지 않음


# ── 옛 arXiv id 정리 ───────────────────────────────────


def _db_paper(pid, source="") -> Paper:
    return Paper(id=pid, title=pid, abstract="초록", published="2024-01-01", url="",
                 doi="", source=source)


def test_fix_ids_renames_old_and_drops_duplicates(tmp_path):
    repo = SqliteRepository(tmp_path / "t.db")
    repo.add_papers(
        [_db_paper("2302.12173v2"),  # 옛 id, 새 id 없음 -> 이름만 바꿈
         _db_paper("2306.00978v6"),  # 옛 id, 새 id 있음 -> 삭제
         _db_paper("2306.00978", "arxiv"),  # M2 이후에 다시 받은 같은 논문
         _db_paper("W123", "openalex")],  # 건드리면 안 됨
        [0, 1, 2, 3])

    renamed, dropped = fix_ids(repo.db)

    assert (renamed, dropped) == (1, 1)
    ids = {r[0]: r[1] for r in repo.db.execute("SELECT id, vec_row FROM papers")}
    assert set(ids) == {"2302.12173", "2306.00978", "W123"}
    assert ids["2302.12173"] == 0  # 벡터 행 번호가 그대로라 다시 인코딩하지 않음
    assert ids["W123"] == 3
    got = repo.papers(["2302.12173"])[0]
    assert got.doi == "10.48550/arxiv.2302.12173" and got.source == "arxiv"


def test_fix_ids_is_safe_to_run_twice(tmp_path):
    repo = SqliteRepository(tmp_path / "t.db")
    repo.add_papers([_db_paper("2302.12173v2")], [0])

    fix_ids(repo.db)
    assert fix_ids(repo.db) == (0, 0)  # 두 번째 실행은 아무것도 바꾸지 않음


# ── 옛 캐시 이관 ───────────────────────────────────────


def test_migrate_moves_old_vector_cache(tmp_path):
    data = tmp_path / "data"
    (data / "cache").mkdir(parents=True)
    np.save(data / "cache" / "vecs.f16.npy", np.ones((2, 4), dtype=np.float16))
    (data / "cache" / "vec_ids.json").write_text(json.dumps({"model": "m1", "ids": ["a", "b"]}),
                                                 encoding="utf-8")

    assert migrate(data) == {"vectors": 2}
    assert migrate(data) == {"vectors": 2}  # 다시 실행해도 같음

    repo = SqliteRepository(data / "papers.db")
    assert repo.vec_rows() == {"a": 0, "b": 1} and repo.meta("vec_dim") == "4"
    cache = VectorCache("m1", repo, data / "cache")
    assert len(cache) == 2 and cache.vecs.shape == (2, 4)


def test_migrate_without_old_files_does_nothing(tmp_path):
    assert migrate(tmp_path / "data") == {"vectors": 0}


# ══ 분석: 주제 묶기·분야 분류·인용랭크·동향 ═════════════
def _av(x: float, y: float) -> list[float]:
    """2차원 단위 벡터 하나를 1024차원 대신 짧게 흉내 냄(정규화 상태)"""
    import math as _m
    n = _m.hypot(x, y) or 1.0
    return [x / n, y / n]


def test_kmeans_separates_two_obvious_groups():
    """서로 반대 방향인 두 무리는 같은 묶음에 들어가 안 함"""
    vecs = np.array([_av(1, 0.1), _av(1, -0.1), _av(1, 0.05),
                     _av(-1, 0.1), _av(-1, -0.1), _av(-1, 0.05)])
    labels = an.kmeans(vecs, 2, seed=1)
    assert len(set(labels[:3])) == 1 and len(set(labels[3:])) == 1
    assert labels[0] != labels[3]


def test_kmeans_handles_k_larger_than_papers():
    labels = an.kmeans(np.array([_av(1, 0), _av(0, 1)]), 5)
    assert sorted(labels) == [0, 1]  # 묶음 수가 건수보다 많으면 건수만큼만


def test_knn_predicts_field_by_weighted_vote():
    """이웃 분야의 유사도 가중 투표"""
    vecs = np.array([_av(1, 0), _av(1, 0.05), _av(-1, 0)])
    got = an.knn_predict(vecs, ["cs.CR", "cs.CR", "math.NT"],
                         np.array([_av(1, 0.02)]), k=3)
    assert got[0][0] == "cs.CR" and got[0][1] > 0.6


def test_pagerank_puts_the_most_cited_paper_first():
    """0·1·2가 모두 3을 인용"""
    r = an.pagerank(4, [(0, 3), (1, 3), (2, 3)])
    assert int(np.argmax(r)) == 3
    assert abs(r.sum() - 1.0) < 1e-9


def test_pagerank_prefers_cited_by_an_important_paper():
    """인용 수가 같아도, 점수 높은 논문이 인용한 쪽이 더 높다"""
    # 0..4 -> 5 (5가 중요해짐), 5 -> 6, 7 -> 8  (6과 8은 각각 1번 인용)
    r = an.pagerank(9, [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 6), (7, 8)])
    assert r[6] > r[8]


def test_citation_edges_only_inside_the_candidate_set():
    a = Paper("W1", "a", "", "2024-01-01", "", refs=["W2", "W999"])
    b = Paper("W2", "b", "", "2024-01-01", "")
    assert an.citation_edges([a, b]) == [(0, 1)]  # 후보에 없는 W999는 버림


def test_rank_by_citation_keeps_order_without_citations():
    papers = [Paper(f"W{i}", f"t{i}", "", "2024-01-01", "") for i in range(3)]
    assert [p.id for p, _ in an.rank_by_citation(papers)] == ["W0", "W1", "W2"]


def test_trend_counts_years_and_growth():
    years_in = [2020, 2021, 2024, 2025, 2026, 2026]
    papers = [Paper(f"x{i}", "t", "", f"{y}-01-01", "") for i, y in enumerate(years_in)]
    years, growth = an.trend(papers, span=3, now=2026)
    assert years == {2020: 1, 2021: 1, 2024: 1, 2025: 1, 2026: 2}
    assert growth == 4.0  # 최근 2024~2026 네 건 / 그 앞 2021~2023 한 건


def test_topic_name_picks_words_special_to_the_group():
    """모든 제목에 있는 낱말(injection)보다 묶음에만 있는 낱말이 앞에 온다"""
    titles = ["prompt injection defense", "injection attack on agents"]
    name = an.topic_name(titles, titles + ["injection survey", "injection benchmark"])
    assert "injection" not in name.split(" · ")[0]


def test_group_makes_topics_largest_first_without_ai(monkeypatch):
    """규칙 9: AI를 꺼도 묶기·이름·동향이 모두 나온다"""
    monkeypatch.setenv("NO_AI", "1")
    papers = ([Paper(f"A{i}", "prompt injection defense for agents", "", "2026-01-01", "")
               for i in range(4)]
              + [Paper(f"B{i}", "elliptic curve number theory", "", "2020-01-01", "")
                 for i in range(2)])
    vecs = np.array([_av(1, 0.02 * i) for i in range(4)] + [_av(-1, 0.02 * i) for i in range(2)])
    topics = an.group(papers, vecs, k=2, now=2026)
    assert [t.size for t in topics] == [4, 2]
    assert topics[0].name and topics[0].span == "2026~2026"


def test_stored_reads_papers_and_vectors_from_the_cache(repo, tmp_path):
    cache = VectorCache("m", repo, tmp_path)
    papers = [Paper("W1", "a", "aa", "2024-01-01", ""), Paper("W2", "b", "bb", "2024-01-01", "")]
    cache.encode_and_add(papers, FakeModel())
    got, vecs = an.stored(cache)
    assert sorted(p.id for p in got) == ["W1", "W2"]
    assert vecs.shape == (2, 2)  # FakeModel은 2차원 벡터를 돌려준다


# ── 평가용 코퍼스 (corpus.py) ──────────────────────────
class FakeArxiv:
    """ArxivSource 대신"""

    def __init__(self, total: int):
        self.total, self.calls = total, []

    async def _one(self, cli, query, n, start=0, sort=""):
        self.calls.append((query, start, n))
        return [Paper(id=f"p{start + i}", title="t", abstract="" if start + i == 0 else "a",
                      published="2025-05-05", url="u")
                for i in range(max(0, min(n, self.total - start)))]


class DimModel(FakeModel):
    """FakeModel + corpus.encode가 묻는 차원 수"""

    def get_sentence_embedding_dimension(self):
        return 2


def test_corpus_fetch_pages_then_resumes_where_it_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "PAGE", 2)  # 2건씩 끊어 받게 해서 페이징을 확인
    monkeypatch.setattr(cp, "count", lambda src, cli, q: _done(4))
    out, src = tmp_path / "c.jsonl", FakeArxiv(4)
    got = asyncio.run(cp.fetch(out, {"cs.IR": 4}, (2025,), src))
    assert [c[1] for c in src.calls] == [0, 2]  # start 0 -> 2
    assert got == {"wrote": 3, "no_abstract": 1, "duplicate": 0, "total": 3,
                   "state": str(out.with_suffix(".state.json"))}

    again = FakeArxiv(4)  # 같은 명령을 다시: 이미 받은 자리라 요청을 보내 안 함
    assert asyncio.run(cp.fetch(out, {"cs.IR": 4}, (2025,), again))["wrote"] == 0
    assert again.calls == []
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3

    # 자리 기록을 잃어 같은 논문을 다시 받아도 id가 겹치면 쓰 안 함
    out.with_suffix(".state.json").unlink()
    twice = asyncio.run(cp.fetch(out, {"cs.IR": 4}, (2025,), FakeArxiv(4)))
    assert (twice["wrote"], twice["duplicate"], twice["total"]) == (0, 3, 3)
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3


def _done(value):
    """await 가능한 값 하나 (가짜 count용)"""
    f = asyncio.Future(loop=asyncio.get_event_loop())
    f.set_result(value)
    return f


def test_corpus_encode_resumes_and_cuts_vectors_written_without_ids(tmp_path):
    jsonl, vecs, ids = tmp_path / "c.jsonl", tmp_path / "v.raw", tmp_path / "ids.txt"
    jsonl.write_text("".join(json.dumps({"id": f"p{i}", "title": "t", "abstract": "a" * i}) + "\n"
                             for i in range(3)), encoding="utf-8")
    assert cp.encode(jsonl, vecs, ids, chunk=3, model=DimModel()) == 3
    # 벡터는 3행 썼는데 id는 2줄까지만 남은 채로 끊긴 상태를 만든다
    ids.write_text("p0\np1\n", encoding="utf-8")
    assert cp.encode(jsonl, vecs, ids, chunk=3, model=DimModel()) == 1
    assert vecs.stat().st_size == 3 * 2 * 2  # 3행 × 2차원 × float16
    assert ids.read_text(encoding="utf-8").split() == ["p0", "p1", "p2"]


def _corpus_files(tmp_path, n=2, dim=2):
    jsonl, vecs, ids = tmp_path / "c.jsonl", tmp_path / "v.raw", tmp_path / "ids.txt"
    jsonl.write_text("".join(json.dumps({"id": f"c{i}", "title": "t", "abstract": "a",
                                         "published": "2025-01-01", "url": "u"}) + "\n"
                             for i in range(n)), encoding="utf-8")
    ids.write_text("".join(f"c{i}\n" for i in range(n)), encoding="utf-8")
    rows = np.zeros((n, dim), dtype=np.float16)
    rows[:, 0] = 1.0  # 노름 1 (정규화 검사를 통과해야 함)
    vecs.write_bytes(rows.tobytes())
    return jsonl, vecs, ids


def test_corpus_import_shifts_rows_past_the_vectors_already_there(repo, tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))
    VectorCache(cp.MODEL_NAME, repo, tmp_path).encode_and_add(
        [Paper("old", "o", "oo", "2024-01-01", "u")], FakeModel())
    got = cp.merge(*_corpus_files(tmp_path), repo=repo, check=0)
    assert got["added"] == 2 and got["dim"] == 2
    assert repo.vec_rows() == {"old": 0, "c0": 1, "c1": 2}  # 기존 행 뒤로 밀렸다
    assert (tmp_path / "vecs.f16.raw").stat().st_size == 3 * 2 * 2


def test_corpus_import_refuses_files_that_do_not_match(repo, tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))
    jsonl, vecs, ids = _corpus_files(tmp_path)
    ids.write_text("c0\nc1\nc2\n", encoding="utf-8")  # id는 3개, 벡터는 2행
    with pytest.raises(SearchError):
        cp.merge(jsonl, vecs, ids, repo=repo, check=0)
    ids.write_text("c0\nc1\n", encoding="utf-8")
    vecs.write_bytes(np.full((2, 2), 0.3, dtype=np.float16).tobytes())  # 노름이 1이 아님
    with pytest.raises(SearchError):
        cp.merge(jsonl, vecs, ids, repo=repo, check=0)


def test_group_puts_papers_closest_to_the_centre_first():
    """주제 묶음의 대표 논문은 저장 순서가 아니라 중심에 가까운 순이어야"""
    import numpy as np
    from src import analyze

    papers = [Paper("far", "Concrete chloride", "", "2020-01-01", ""),
              Paper("near1", "Quantum entanglement", "", "2021-01-01", ""),
              Paper("near2", "Quantum states", "", "2022-01-01", "")]
    vecs = np.array([[0.0, 1.0], [1.0, 0.0], [0.995, 0.0998]], dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    [topic] = analyze.group(papers, vecs, k=1)
    assert [p.id for p, _ in topic.papers][0] in ("near1", "near2")
    assert topic.papers[-1][0].id == "far"
    assert 0.0 < topic.fit < 1.0


def test_knn_holdout_scores_separable_fields_near_perfect():
    """kNN 분야 분류의 홀드아웃 정확도"""
    import numpy as np

    from src.evaluate import knn_holdout

    rng = np.random.default_rng(0)
    papers, rows = [], []
    for i in range(120):
        f = "cs.LG" if i % 2 else "cs.CV"
        papers.append(Paper(f"p{i}", "t", "", "2024-01-01", "", categories=[f]))
        base = np.array([1.0, 0.0]) if f == "cs.LG" else np.array([0.0, 1.0])
        rows.append(base + rng.normal(0, 0.05, 2))
    vecs = np.array(rows, dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    res = knn_holdout(papers, vecs, ks=(5,), test_n=24)
    assert res["n_test"] == 24 and res["n_train"] == 96
    assert res["by_k"]["5"] > 0.95
    assert 0.4 < res["baseline"] < 0.6  # 두 분야가 반반이므로 찍기는 50% 근처


def test_load_queries_takes_several_qids(tmp_path):
    from src.evaluate import load_queries
    f = tmp_path / "q.jsonl"
    f.write_text("\n".join(
        '{"qid": "q%02d", "ko": "x", "mixed": "x", "en": "x"}' % i for i in (1, 2, 3)
    ), encoding="utf-8")
    assert [r["qid"] for r in load_queries(f)] == ["q01", "q02", "q03"]
    assert [r["qid"] for r in load_queries(f, "q02")] == ["q02"]
    assert [r["qid"] for r in load_queries(f, "q03, q01")] == ["q01", "q03"]
