"""저장소: SQLite(논문 메타데이터·벡터 행 번호), 메모리 저장소, 벡터 파일(VectorCache)"""
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from .paper import Paper, SearchError
from .perf import stage

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY, title TEXT, abstract TEXT, published TEXT, year INTEGER,
    categories TEXT, url TEXT, doi TEXT, source TEXT, vec_row INTEGER, fetched_at REAL);
CREATE INDEX IF NOT EXISTS papers_vec_row ON papers(vec_row);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class Repository(Protocol):
    """저장소 교체 지점"""

    def vec_rows(self) -> dict[str, int]:
        """논문 id -> 벡터 행 번호"""

    def add_papers(self, papers: Iterable[Paper], rows: Iterable[int]) -> None:
        """논문 메타데이터와 벡터 행 번호를 저장(한 번의 트랜잭션)"""

    def papers(self, ids: Iterable[str]) -> list[Paper]:
        """id 순서대로 논문"""

    def clear_vectors(self) -> None:
        """벡터 행 번호를 모두 지움(모델이 바뀌었을 때)"""

    def meta(self, key: str) -> str | None: ...

    def set_meta(self, key: str, value: str) -> None: ...


def _row_to_paper(r) -> Paper:
    return Paper(id=r[0], title=r[1], abstract=r[2], published=r[3], url=r[4],
                 categories=json.loads(r[5]) if r[5] else [],
                 doi=r[6] or "", source=r[7] or "")


class SqliteRepository:
    def __init__(self, path: Path | str = "data/papers.db"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # 쓰기는 한 곳에서만
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")  # 화면이 읽는 동안 수집이 써도 됨
        with self._lock, self.db:
            self.db.executescript(SCHEMA)
            have = {r[1] for r in self.db.execute("PRAGMA table_info(papers)")}
            for col in ("doi", "source"):  # M2에서 생긴 열: 옛 DB를 지우지 않고 붙임
                if col not in have:
                    self.db.execute(f"ALTER TABLE papers ADD COLUMN {col} TEXT")

    def vec_rows(self) -> dict[str, int]:
        return dict(self.db.execute("SELECT id, vec_row FROM papers WHERE vec_row IS NOT NULL"))

    def add_papers(self, papers: Iterable[Paper], rows: Iterable[int]) -> None:
        now = time.time()
        values = [(p.id, p.title, p.abstract, p.published, p.year, json.dumps(p.categories),
                   p.url, p.doi, p.source, row, now) for p, row in zip(papers, rows)]
        with self._lock, self.db:  # 여러 건을 트랜잭션 한 번에
            self.db.executemany(
                "INSERT INTO papers (id, title, abstract, published, year, categories, url, "
                "doi, source, vec_row, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "title=excluded.title, abstract=excluded.abstract, published=excluded.published, "
                "year=excluded.year, categories=excluded.categories, url=excluded.url, "
                "doi=excluded.doi, source=excluded.source, "
                "vec_row=excluded.vec_row, fetched_at=excluded.fetched_at", values)

    def papers(self, ids: Iterable[str]) -> list[Paper]:
        ids = list(ids)
        found: dict[str, Paper] = {}
        # 물음표 개수에 한도(기본 32,766)가 있어 5만 건을 한 번에 물으면 터진다
        for i in range(0, len(ids), 900):
            chunk = ids[i:i + 900]
            rows = self.db.execute(
                "SELECT id, title, abstract, published, url, categories, doi, source FROM papers "
                f"WHERE id IN ({','.join('?' * len(chunk))})", chunk).fetchall()
            found.update((r[0], _row_to_paper(r)) for r in rows)
        return [found[i] for i in ids if i in found]

    def clear_vectors(self) -> None:
        with self._lock, self.db:
            self.db.execute("UPDATE papers SET vec_row = NULL")

    def meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self.db:
            self.db.execute("INSERT INTO meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET "
                            "value=excluded.value", (key, value))


class InMemoryRepository:
    """테스트용"""

    def __init__(self):
        self._papers: dict[str, Paper] = {}
        self._rows: dict[str, int] = {}
        self._meta: dict[str, str] = {}

    def vec_rows(self) -> dict[str, int]:
        return dict(self._rows)

    def add_papers(self, papers: Iterable[Paper], rows: Iterable[int]) -> None:
        for p, row in zip(papers, rows):
            self._papers[p.id] = p
            self._rows[p.id] = row

    def papers(self, ids: Iterable[str]) -> list[Paper]:
        return [self._papers[i] for i in ids if i in self._papers]

    def clear_vectors(self) -> None:
        self._rows.clear()

    def meta(self, key: str) -> str | None:
        return self._meta.get(key)

    def set_meta(self, key: str, value: str) -> None:
        self._meta[key] = value


# ── 벡터 파일 ──────────────────────────────────────────


def _beside(repo) -> Path:
    """저장소 파일 옆의 cache 폴더"""
    path = getattr(repo, "path", None)
    return Path(path).parent / "cache" if path else Path("data/cache")


class VectorCache:
    """논문 id -> 벡터"""

    def __init__(self, model_name: str, repo: Repository, path=None):
        self.repo = repo
        self.model_name = model_name
        # 캐시 폴더는 DB 옆에 둔다
        self.dir = Path(path or os.getenv("CACHE_DIR") or _beside(repo))
        self.raw = self.dir / "vecs.f16.raw"
        stored = repo.meta("vec_model")
        if stored != model_name:
            if stored is None and self.raw.exists():
                raise SearchError(
                    f"{self.raw}에 벡터 파일이 있는데 저장소에는 벡터 기록이 없습니다. "
                    "DB와 캐시 폴더의 짝이 맞지 않습니다 — 둘을 같이 옮기거나 CACHE_DIR을 맞추세요.")
            repo.clear_vectors()  # 모델이 바뀌면 이전 벡터와 비교할 수 없음
            self.raw.unlink(missing_ok=True)
            repo.set_meta("vec_model", model_name)
            repo.set_meta("vec_dim", "")
        self.index: dict[str, int] = repo.vec_rows()
        self.dim = int(repo.meta("vec_dim") or 0)
        self._buf = self._load()
        self._used = len(self._buf)

    @property
    def vecs(self) -> np.ndarray:
        """지금까지의 벡터 행렬"""
        return self._buf[:self._used]

    def _load(self) -> np.ndarray:
        empty = np.zeros((0, self.dim), dtype=np.float16)
        vecs = (np.fromfile(self.raw, dtype=np.float16).reshape(-1, self.dim)
                if self.dim and self.raw.exists() else empty)
        # 논문을 지우면 행 번호에 빈칸이 생기므로 건수가 아니라 '가장 큰 행 번호'가 기준
        used = max(self.index.values(), default=-1) + 1
        if len(vecs) < used:
            # 파일이 지워졌거나 잘렸는데 DB에는 행 번호가 남은 경우
            self.repo.clear_vectors()
            self.index = {}
            self.raw.unlink(missing_ok=True)
            return empty
        # 남는 행은 자르 안 함
        return vecs

    def __len__(self) -> int:
        return len(self.index)

    def encode_and_add(self, papers: Iterable[Paper], model) -> None:
        """캐시에 없는 논문만 인코딩해 추가 저장"""
        new, seen = [], set()
        for p in papers:
            if p.id not in self.index and p.id not in seen:
                seen.add(p.id)
                new.append(p)
        if not new:
            return
        order = np.argsort([len(p.text) for p in new])  # 길이순 배치: 긴 글 하나가 배치를 끌지 않음
        with stage("encode_docs", n=len(new)):
            encoded = model.encode([new[i].text for i in order],
                                   normalize_embeddings=True, batch_size=16)
        encoded = np.asarray(encoded, dtype=np.float16)
        vecs = np.empty_like(encoded)
        vecs[order] = encoded  # 원래 순서로 되돌림
        self._append(new, vecs)

    def _append(self, papers: list[Paper], vecs: np.ndarray) -> None:
        self.dim = self.dim or vecs.shape[1]
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.raw.open("ab") as f:  # 전체 재작성 없이 뒤에 이어 씀
            f.seek(0, os.SEEK_END)
            # 행 번호는 메모리 카운터가 아니라 '지금 파일 크기'에서 센다
            start = f.tell() // (self.dim * 2)  # float16 = 2바이트
            f.write(vecs.tobytes())
        rows = [start + i for i in range(len(papers))]
        self.repo.add_papers(papers, rows)  # 파일 뒤 DB: 중간에 멈추면 남은 행은 다음에 버려짐
        self.repo.set_meta("vec_dim", str(self.dim))
        self.index.update((p.id, row) for p, row in zip(papers, rows))
        self._used = start  # 그사이 남이 붙인 만큼 건너뛴다(그 자리는 이 프로세스가 읽지 않음)
        self._grow(len(vecs))
        self._buf[self._used - len(vecs):self._used] = vecs

    def _grow(self, extra: int) -> None:
        """쓸 자리를 두 배씩 넓혀 둔다"""
        need = self._used + extra
        if need > len(self._buf):
            cap = max(need, max(256, len(self._buf) * 2))
            buf = np.empty((cap, self.dim), dtype=np.float16)
            have = min(self._used, len(self._buf))  # _used가 남이 쓴 행까지 건너뛰었을 수 있음
            if have:
                buf[:have] = self._buf[:have]
            self._buf = buf
        self._used = need

    def vectors(self, papers: list[Paper], model) -> np.ndarray:
        """papers 순서대로의 벡터(float32)"""
        self.encode_and_add(papers, model)
        return self.vecs[[self.index[p.id] for p in papers]].astype(np.float32)
