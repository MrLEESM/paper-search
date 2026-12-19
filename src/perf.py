"""처리 단계별 시간 기록과 통계"""
import contextvars
import functools
import inspect
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

_lock = threading.Lock()
_run_id = contextvars.ContextVar("run_id", default="-")
_run_recs: contextvars.ContextVar[list | None] = contextvars.ContextVar("run_recs", default=None)


def log_path() -> Path:
    return Path(os.getenv("PERF_LOG", "data/perf/perf.jsonl"))


_made: set[Path] = set()  # 폴더는 경로마다 한 번만 만든다(기록 1건마다 mkdir하지 않게)


def _write(rec: dict) -> None:
    path = log_path()
    if path not in _made:
        path.parent.mkdir(parents=True, exist_ok=True)
        _made.add(path)
    with _lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    recs = _run_recs.get()
    if recs is not None:
        recs.append(rec)


@contextmanager
def stage(name: str, n: int | None = None, **extra):
    """블록 실행 시간을 기록"""
    rec = {"run": _run_id.get(), "stage": name, "n": n, **extra}
    t0 = time.perf_counter()
    rec["ok"] = True
    try:
        yield rec
    except BaseException as e:
        rec["ok"], rec["error"] = False, type(e).__name__
        raise
    finally:
        rec["sec"] = round(time.perf_counter() - t0, 4)
        rec["ts"] = round(time.time(), 3)
        _write(rec)


def timed(name: str):
    def deco(fn):
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*args, **kwargs):
                with stage(name):
                    return await fn(*args, **kwargs)
            return awrapper

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with stage(name):
                return fn(*args, **kwargs)
        return wrapper
    return deco


@contextmanager
def run(label: str = ""):
    """여러 단계를 한 회차로 묶음"""
    recs: list[dict] = []
    t_id = _run_id.set(uuid.uuid4().hex[:8])
    t_recs = _run_recs.set(recs)
    try:
        with stage("total", label=label):
            yield recs
    finally:
        _run_id.reset(t_id)
        _run_recs.reset(t_recs)


def load(path: Path | None = None) -> list[dict]:
    path = path or log_path()
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [r for r in (_parse(line) for line in f) if r is not None]


def _parse(line: str) -> dict | None:
    """깨진 줄은 건너뛴다"""
    if not line.strip():
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def summarize(records: list[dict] | None = None) -> list[dict]:
    """단계별 횟수, 평균·중앙값·p95·최대, 합계, 처리량, 실패율, 전체 시간 중 비중"""
    records = load() if records is None else records
    totals = {r["run"]: r["sec"] for r in records if r["stage"] == "total" and r["sec"] > 0}
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r["stage"], []).append(r)
    whole = sum(totals.values())  # 회차 전체 시간의 합
    rows = []
    for name, rs in groups.items():
        sec = np.array([r["sec"] for r in rs])
        n = sum(r.get("n") or 0 for r in rs)
        spent = sum(r["sec"] for r in rs if name != "total" and r["run"] in totals)
        rows.append({
            "stage": name,
            "count": len(rs),
            "mean_s": round(float(sec.mean()), 4),
            "p50_s": round(float(np.percentile(sec, 50)), 4),
            "p95_s": round(float(np.percentile(sec, 95)), 4),
            "max_s": round(float(sec.max()), 4),
            "total_s": round(float(sec.sum()), 3),
            "items_per_s": round(float(n / sec.sum()), 2) if n and sec.sum() > 0 else None,
            "fail_rate": round(sum(not r["ok"] for r in rs) / len(rs), 3),
            "share_pct": None if name == "total" or not whole else round(100 * spent / whole, 1),
        })
    return sorted(rows, key=lambda r: (r["stage"] != "total", -r["total_s"]))


if __name__ == "__main__":
    rows = summarize()
    if not rows:
        print(f"기록 없음: {log_path()}")
    else:
        cols = list(rows[0])
        print("\t".join(cols))
        for r in rows:
            print("\t".join("" if r[c] is None else str(r[c]) for c in cols))
