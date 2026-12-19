"""검색 뒤 분석: 주제 묶기(k-means) · 분야 분류(kNN) · 인용랭크(PageRank) · 동향"""
import datetime
import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .paper import Paper
from .perf import stage


# ── 주제 묶기 (k-means, 직접 구현) ─────────────────────
def auto_k(n: int) -> int:
    """묶음 수를 정하지 않았을 때"""
    return max(2, min(10, round(math.sqrt(max(n, 1) / 2))))


def _init(vecs: np.ndarray, k: int, rng) -> np.ndarray:
    """k-means++ 초기 중심: 이미 고른 중심에서 먼 점이 뽑힐 확률이 높게"""
    picks = [int(rng.integers(len(vecs)))]
    while len(picks) < k:
        d = 1.0 - (vecs @ vecs[picks].T).max(axis=1)  # 가장 가까운 중심과의 거리
        w = np.clip(d, 0, None) ** 2
        total = w.sum()
        picks.append(int(rng.choice(len(vecs), p=w / total) if total > 0
                         else rng.integers(len(vecs))))
    return vecs[picks].astype(np.float64)


def kmeans(vecs: np.ndarray, k: int, iters: int = 25, seed: int = 0) -> np.ndarray:
    """구면 k-means"""
    k = max(1, min(k, len(vecs)))
    if not len(vecs):
        return np.zeros(0, dtype=int)
    rng = np.random.default_rng(seed)
    centers = _init(vecs, k, rng)
    labels = None
    for _ in range(iters):
        new = np.argmax(vecs @ centers.T, axis=1)
        if labels is not None and np.array_equal(new, labels):
            break  # 배정이 바뀌지 않으면 더 돌려도 같다
        labels = new
        for c in range(k):
            members = vecs[labels == c]
            if not len(members):
                continue  # 빈 묶음은 중심을 그대로 둔다(다음 번에 다시 받을 수 있게)
            mid = members.mean(axis=0)
            norm = float(np.linalg.norm(mid))
            if norm:
                centers[c] = mid / norm  # 정규화해야 내적이 코사인으로 남는다
    return labels


# ── 분야 분류 (kNN, 직접 구현) ─────────────────────────
def knn_predict(vecs: np.ndarray, labels: list[str], targets: np.ndarray,
                k: int = 10) -> list[tuple[str, float]]:
    """이웃 k개의 분야를 유사도로 가중 투표"""
    out: list[tuple[str, float]] = []
    if not len(vecs) or not len(targets):
        return [("", 0.0)] * len(targets)
    for row in targets @ vecs.T:
        votes: Counter[str] = Counter()
        for i in np.argsort(-row)[:k]:
            votes[labels[i]] += max(float(row[i]), 0.0)
        total = sum(votes.values())
        best, score = votes.most_common(1)[0]
        out.append((best, score / total) if total else ("", 0.0))
    return out


# ── 인용랭크 (PageRank, 직접 구현) ─────────────────────
def citation_edges(papers: list[Paper]) -> list[tuple[int, int]]:
    """(인용한 논문, 인용된 논문)의 자리 번호"""
    pos = {p.id: i for i, p in enumerate(papers)}
    return [(i, pos[r]) for i, p in enumerate(papers) for r in p.refs if r in pos]


def pagerank(n: int, edges: list[tuple[int, int]], d: float = 0.85,
             iters: int = 60, tol: float = 1e-10) -> np.ndarray:
    """거듭제곱법"""
    if n <= 0:
        return np.zeros(0)
    src = np.array([a for a, _ in edges], dtype=np.int64)
    dst = np.array([b for _, b in edges], dtype=np.int64)
    out = np.bincount(src, minlength=n)  # 내보내는 인용 수
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        got = np.zeros(n)
        if len(src):
            np.add.at(got, dst, r[src] / out[src])
        dangling = float(r[out == 0].sum())  # 아무것도 인용하지 않는 논문의 점수는 모두에게
        new = (1 - d) / n + d * (got + dangling / n)
        done = float(np.abs(new - r).sum()) < tol
        r = new
        if done:
            break
    return r


def rank_by_citation(papers: list[Paper]) -> list[tuple[Paper, float]]:
    """인용랭크 순"""
    edges = citation_edges(papers)
    with stage("pagerank", n=len(papers), edges=len(edges)):
        scores = pagerank(len(papers), edges)
    if not edges:
        return [(p, 0.0) for p in papers]
    order = np.argsort(-scores)
    return [(papers[i], float(scores[i])) for i in order]


# ── 주제 이름과 동향 ───────────────────────────────────
STOP = {"the", "a", "an", "of", "and", "for", "with", "on", "in", "to", "from", "by", "at",
        "is", "are", "be", "we", "our", "this", "that", "these", "its", "as", "or", "not",
        "using", "used", "use", "based", "via", "new", "novel", "toward", "towards",
        "approach", "approaches", "method", "methods", "study", "paper", "survey",
        "analysis", "model", "models", "system", "systems", "learning", "데이터", "연구",
        "방법", "기반", "이용한", "대한", "분석", "통한", "위한"}


def _words(title: str) -> list[str]:
    found = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}|[가-힣]{2,}", title)
    return [w for w in (t.lower() for t in found) if w not in STOP]


def topic_name(titles: list[str], all_titles: list[str], top: int = 3) -> str:
    """묶음 제목에서 '이 묶음에만 자주 나오는' 낱말 몇 개"""
    df = Counter(w for t in all_titles for w in set(_words(t)))
    cnt = Counter(w for t in titles for w in set(_words(t)))
    n = max(len(all_titles), 1)
    best = sorted(cnt, key=lambda w: -cnt[w] * math.log(1 + n / max(df[w], 1)))
    return " · ".join(best[:top]) or "이름 없음"


def trend(papers: list[Paper], span: int = 3, now: int | None = None
          ) -> tuple[dict[int, int], float]:
    """반환: (연도 -> 건수, 증감배)"""
    now = now or datetime.date.today().year
    counts = Counter(p.year for p in papers if p.year)
    recent = sum(c for y, c in counts.items() if y > now - span)
    before = sum(c for y, c in counts.items() if now - 2 * span < y <= now - span)
    growth = recent / before if before else (float("inf") if recent else 0.0)
    return dict(sorted(counts.items())), growth


@dataclass
class Topic:
    """논문 묶음 하나"""

    name: str
    papers: list[tuple[Paper, float]] = field(default_factory=list)
    years: dict[int, int] = field(default_factory=dict)
    growth: float = 0.0
    fit: float = 0.0  # 묶음 중심과의 평균 코사인

    @property
    def size(self) -> int:
        return len(self.papers)

    @property
    def span(self) -> str:
        return f"{min(self.years)}~{max(self.years)}" if self.years else "-"


def group(papers: list[Paper], vecs: np.ndarray, k: int = 0, now: int | None = None,
          seed: int = 0) -> list[Topic]:
    """논문을 비슷한 주제끼리 묶어 큰 묶음 순으로"""
    if not papers:
        return []
    with stage("kmeans", n=len(papers), k=k or auto_k(len(papers))):
        labels = kmeans(vecs, k or auto_k(len(papers)), seed=seed)
    titles = [p.title for p in papers]
    topics = []
    for c in sorted(set(labels.tolist())):
        idx = np.flatnonzero(labels == c)
        # k-means는 모든 논문을 어딘가에 넣는다
        center = vecs[idx].mean(axis=0)
        norm = float(np.linalg.norm(center))
        fit = vecs[idx] @ (center / norm) if norm else np.zeros(len(idx))
        idx = idx[np.argsort(-fit)]
        members = [papers[i] for i in idx]
        years, growth = trend(members, now=now)
        topics.append(Topic(topic_name([p.title for p in members], titles),
                            rank_by_citation(members), years, growth,
                            float(np.mean(fit)) if len(idx) else 0.0))
    return sorted(topics, key=lambda t: -t.size)


def stored(cache, limit: int = 0) -> tuple[list[Paper], np.ndarray]:
    """저장소에 쌓인 논문과 그 벡터"""
    ids = list(cache.index)[-limit:] if limit else list(cache.index)
    papers = cache.repo.papers(ids)
    return papers, cache.vecs[[cache.index[p.id] for p in papers]].astype(np.float32)
