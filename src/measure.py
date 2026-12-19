"""성능 표와 일회성 정비"""
import argparse
import json
import os
import shutil
import sqlite3
import sys
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .paper import Paper
from .storage import SqliteRepository

EVAL = Path("eval")
OUTLIER_SEC = 3600.0  # 한 단계가 1시간을 넘으면 절전·중단으로 본다
LIMIT_PCT = 80  # 추정 최대 사용량이 사용 가능 메모리의 이 %를 넘으면 돌리 안 함
LAYERS, HIDDEN, HEADS, FFN = 24, 1024, 16, 4096  # bge-m3 = XLM-RoBERTa large 구조
WEIGHTS_GB = 2.27  # float32 가중치 (폴더 크기와 일치)
OVERHEAD_GB = 0.5  # 파이썬·torch 런타임


# ══ 성능 표 ═══════════════════════════════════════════


FETCH = ("arxiv_wait", "arxiv_fetch", "openalex_wait", "openalex_fetch")
SOURCE_OF = {"arxiv_wait": "arxiv", "arxiv_fetch": "arxiv",
             "openalex_wait": "openalex", "openalex_fetch": "openalex"}
STAGE_NAME = {
    "total": "검색 한 번 전체", "encode_docs": "논문 인코딩(CPU)", "encode_query": "질문 인코딩",
    "arxiv_wait": "arXiv 요청 간격 대기", "arxiv_fetch": "arXiv 내려받기",
    "openalex_wait": "OpenAlex 요청 간격 대기", "openalex_fetch": "OpenAlex 내려받기",
    "bm25": "BM25 점수", "dense_score": "의미 점수(코사인)", "rrf": "RRF 순위 결합",
    "model_load": "모델 적재(첫 실행만)", "make_pool": "평가 풀 생성",
}


def load(path: Path) -> tuple[list[dict], int]:
    rows, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["sec"] > OUTLIER_SEC:
            dropped += 1
            continue
        rows.append(r)
    return rows, dropped


def stages(rows: list[dict]) -> list[dict]:
    """항목 4"""
    totals = {r["run"]: r["sec"] for r in rows if r["stage"] == "total" and r["sec"] > 0}
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["stage"]].append(r)

    # 분모는 모든 단계가 같아야
    whole = sum(totals.values())
    out = []
    for name, rs in groups.items():
        if name.startswith("ai:"):  # AI 호출은 모델마다 달라 따로 본다
            continue
        sec = np.array([r["sec"] for r in rs])
        n = sum(r.get("n") or 0 for r in rs)
        spent = sum(r["sec"] for r in rs if name != "total" and r["run"] in totals)
        out.append({
            "stage": name, "name": STAGE_NAME.get(name, name), "count": len(rs),
            "mean_s": round(float(sec.mean()), 3), "p95_s": round(float(np.percentile(sec, 95)), 3),
            "max_s": round(float(sec.max()), 3), "total_s": round(float(sec.sum()), 1),
            "per_s": round(n / float(sec.sum()), 1) if n and sec.sum() else None,
            "share_pct": None if name == "total" or not whole else round(100 * spent / whole, 1),
            "fail": sum(not r["ok"] for r in rs),
        })
    return sorted(out, key=lambda r: (r["stage"] != "total", -r["total_s"]))


def async_gain(rows: list[dict]) -> dict:
    """항목 5"""
    by_run: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        # run이 "-"인 기록은 회차로 묶이지 않은 것(evaluate pool은 run()을 쓰지 않는다)
        if r["stage"] in FETCH and r["run"] != "-":
            by_run[r["run"]].append(r)

    cases, skipped = [], 0
    for run, rs in by_run.items():
        per_source: dict[str, float] = defaultdict(float)
        for r in rs:
            per_source[SOURCE_OF[r["stage"]]] += r["sec"]
        if len(per_source) < 2:  # 소스가 하나뿐이면 비동기로 얻을 것이  없음
            continue
        seq = sum(per_source.values())
        ideal = max(per_source.values())  # 겹쳐 받으면 가장 느린 소스에 묶인다
        measured = max(r["ts"] for r in rs) - min(r["ts"] - r["sec"] for r in rs)
        if measured > seq * 1.5:  # 수집 중간에 다른 일이 끼어든 회차는 뺀다
            skipped += 1
            continue
        cases.append({"run": run, "measured_s": round(measured, 2), "ideal_s": round(ideal, 2),
                      "sequential_s": round(seq, 2), "saved_s": round(seq - measured, 2),
                      "speedup": round(seq / measured, 2) if measured > 0 else None,
                      "per_source": {k: round(v, 2) for k, v in per_source.items()}})

    if not cases:
        return {"cases": 0, "skipped": skipped}
    meas = np.array([c["measured_s"] for c in cases])
    seq = np.array([c["sequential_s"] for c in cases])
    src_mean = {s: round(float(np.mean([c["per_source"].get(s, 0.0) for c in cases])), 2)
                for s in ("arxiv", "openalex")}
    slow, fast = max(src_mean.values()), min(src_mean.values())
    return {
        "cases": len(cases), "skipped": skipped,
        "measured_mean_s": round(float(meas.mean()), 2),
        "sequential_mean_s": round(float(seq.mean()), 2),
        "saved_mean_s": round(float((seq - meas).mean()), 2),
        "speedup_mean": round(float((seq / meas).mean()), 2),
        "per_source_mean_s": src_mean,
        # 소스를 더하면(KCI 등) 순차는 합으로 커지고, 비동기는 가장 느린 소스에 묶인다
        "projection": {str(k): {"sequential_s": round(slow + fast * (k - 1), 1),
                                "parallel_s": round(slow, 1)} for k in (2, 3, 4)},
        "slowest_source_mean_s": slow,
        "detail": sorted(cases, key=lambda c: -c["saved_s"])[:5],
    }


def sources(runs_path: Path, db_path: str) -> dict:
    """항목 8"""
    from .storage import SqliteRepository

    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    repo = SqliteRepository(db_path)

    pool_ids, top_ids = set(), defaultdict(list)
    for q in runs["questions"].values():
        for form in q["forms"].values():
            for config, order in form["order"].items():
                pool_ids.update(order[:runs.get("top_per_config", 8)])
                top_ids[config] += order[:10]

    src = {p.id: (p.source or "?") for p in repo.papers(pool_ids | {i for v in top_ids.values() for i in v})}

    def share(ids) -> dict:
        c: dict[str, int] = defaultdict(int)
        for i in ids:
            c[src.get(i, "?")] += 1
        n = sum(c.values())
        return {k: {"n": v, "pct": round(100 * v / n, 1)} for k, v in sorted(c.items())} if n else {}

    return {"pool": share(pool_ids), "pool_n": len(pool_ids),
            "top10": {c: share(v) for c, v in top_ids.items()}}


def report(st: list[dict], ag: dict, sc: dict, dropped: int, rows: int) -> str:
    L = ["# 처리 성능 측정 결과", "",
         f"- 기록 {rows}건 (단계 {len(st)}종). 한 단계가 {OUTLIER_SEC / 3600:.0f}시간을 넘은 {dropped}건은 뺐다 —",
         "  풀을 만들던 밤에 PC가 절전으로 들어가 21.9시간이 찍힌 기록이다. 평균을 망가뜨리므로 제외했다.",
         "- 측정 PC: AMD Ryzen 5 2600(6코어 12스레드), RAM 16GB, Windows 11, torch 2.15.0+cpu, 스레드 6개.",
         "", "## 4. 한 번의 검색에서 무엇이 오래 걸리나", "",
         "| 단계 | 횟수 | 평균(초) | p95(초) | 최대(초) | 합계(초) | 초당 건수 | 검색 1회 중 비중 |",
         "|---|---|---|---|---|---|---|---|"]
    for r in st:
        share = "—" if r["share_pct"] is None else f"{r['share_pct']}%"
        L.append(f"| {r['name']} | {r['count']} | {r['mean_s']} | {r['p95_s']} | {r['max_s']} "
                 f"| {r['total_s']} | {r['per_s'] or '—'} | {share} |")

    enc = next((r for r in st if r["stage"] == "encode_docs"), None)
    if enc and enc["per_s"]:
        L += ["", f"- 인코딩의 {enc['per_s']}건/초는 **실제 사용 중의 값**이다. 논문마다 초록 길이가 "
              "다르고, 다른 작업이 끼어든 회차도 섞여 있다. 7절의 0.9건/초대는 같은 논문 300건을 "
              "반복해 잰 **통제된 값**이라 더 빠르다 — 두 숫자는 재는 대상이 다르다."]

    L += ["", "## 5. 비동기로 소스를 겹쳐 받아 줄어든 시간", ""]
    if ag.get("cases"):
        s = ag["per_source_mean_s"]
        L += [f"- 소스 두 곳을 모두 쓴 회차 {ag['cases']}번을 집계했다"
              + (f" (수집 중간에 다른 일이 끼어든 {ag['skipped']}회차는 뺐다)." if ag.get("skipped") else "."),
              f"- 한 회차에 arXiv는 평균 {s['arxiv']}초, OpenAlex는 {s['openalex']}초가 걸린다.",
              f"- 순차로 했다면 평균 **{ag['sequential_mean_s']}초**, 겹쳐 받은 실측은 **{ag['measured_mean_s']}초** "
              f"— 회차마다 {ag['saved_mean_s']}초, {ag['speedup_mean']}배 빠르다.",
              f"- 그래도 가장 느린 소스 하나가 {ag['slowest_source_mean_s']}초를 쓴다. 비동기는 이 시간을 "
              "줄이지 못하고, 다른 소스를 그 안에 숨길 뿐이다.", "",
              "| 소스 수 | 순차(초) | 비동기(초) |", "|---|---|---|"]
        for k, v in ag["projection"].items():
            L.append(f"| {k}개 | {v['sequential_s']} | {v['parallel_s']} |")
        L += ["", "소스가 늘수록 순차는 합으로 커지지만 비동기는 가장 느린 소스에 묶여 거의 그대로다.",
              "(KCI를 더하면 3개가 된다.)"]
    else:
        L.append("- 소스를 두 곳 모두 쓴 회차가 없어 집계하지 못했다.")

    return "\n".join(L) + "\n"


def sources_section(sc: dict) -> str:
    """8절"""
    L = ["", "## 8. 어느 소스가 얼마나 보태나", "",
         f"라벨링 풀 {sc['pool_n']}건의 출처와, 각 구성이 상위 10위에 올린 논문의 출처다.", "",
         "| 구분 | arXiv | OpenAlex |", "|---|---|---|"]

    def cell(d: dict) -> tuple[str, str]:
        a, o = d.get("arxiv", {}), d.get("openalex", {})
        return (f"{a.get('n', 0)}건 ({a.get('pct', 0)}%)", f"{o.get('n', 0)}건 ({o.get('pct', 0)}%)")

    L.append("| 풀 전체 | {} | {} |".format(*cell(sc["pool"])))
    for c, name in (("bm25", "BM25만 상위 10"), ("dense", "의미만 상위 10"),
                    ("hybrid", "하이브리드 상위 10")):
        if c in sc["top10"]:
            L.append(f"| {name} | " + " | ".join(cell(sc["top10"][c])) + " |")
    return "\n".join(L) + "\n"


def bar(value: float, biggest: float, width: int = 28) -> str:
    """고정폭 막대"""
    n = max(1, round(width * value / biggest)) if biggest > 0 else 0
    return "█" * n + "░" * (width - n)


def extras(out: Path, sources_md: str = "") -> str:
    """따로 돌린 측정(항목 6·7·9)이 있으면 덧붙인다"""
    L: list[str] = []

    cache = out / "cache.json"
    if cache.exists():
        c = json.loads(cache.read_text(encoding="utf-8"))
        r = c["reuse"]
        L += ["", "## 6. 벡터 캐시(방식 C)가 버는 시간", "",
              f"같은 논문 {c['n']}건을 캐시가 빈 상태와 찬 상태로 가져와 쟀다. "
              "진짜 캐시는 건드리지 않고 임시 저장소로 측정했다.", "",
              "| 상태 | 시간(초) |", "|---|---|",
              f"| 캐시 빔 — 전부 인코딩 | {c['cold_s']} |",
              f"| 캐시 참 — 파일에서 읽음 (3회 중앙값) | "
              + (f"{c['warm_median_s']}" if c.get("measurable") else
                 ("1 밀리초 미만" if c["warm_median_s"] * 1000 < 0.1
                  else f"{c['warm_median_s'] * 1000:.1f} 밀리초")) + " |", "",
              (f"- **{c['speedup']}배** 빠르다 ({c['saved_s']}초 절약)."
               if c.get("measurable") else
               f"- 인코딩 {c['saved_s']}초가 통째로 사라진다. 캐시가 찬 쪽은 파일에서 읽기만 해서 "
               "측정 한계(1밀리초) 아래로 떨어지므로, 배수로 적지 않고 아낀 시간으로 적는다.")
              + " 인코딩이 검색 시간의 92%를 차지하므로 이 절약이 곧 체감 속도다.",
              f"- 평가 풀을 만들 때 검색 {r['searches']}번이 {r['scored']}건에 점수를 매겼는데 "
              f"서로 다른 논문은 {r['unique']}건이었다 — **{r['reuse_pct']}%가 재사용**이다."]

    bench = out / "bench.json"
    if bench.exists():
        b = json.loads(bench.read_text(encoding="utf-8"))
        L += ["", "## 7. 배치 크기와 인코딩 처리량", "",
              f"같은 논문 {b['n']}건을 배치 크기만 바꿔 인코딩했다. 돌리기 전에 배치마다 필요한 "
              f"메모리를 먼저 계산해, 사용 가능 메모리({b['avail_gb']} GB)의 {b['limit_pct']}%를 "
              "넘는 배치는 돌리지 않았다 — 넘치면 디스크로 스왑해 수치가 망가지기 때문이다. "
              f"배치마다 {b.get('repeat', 1)}번 반복해, 차이가 잡음보다 큰지 확인했다.", "",
              "| 배치 | 추정 메모리(GB) | 누적 최대(GB) | 중앙값(초) | 초당 건수 | 반복 측정 폭 |",
              "|---|---|---|---|---|---|"]
        done = {r["batch"]: r for r in b["results"]}
        for p in b["plan"]:
            r = done.get(p["batch"])
            if r:
                span = (f"{r['per_s_min']}~{r['per_s_max']}" if "per_s_min" in r else "1회만 측정")
                L.append(f"| {p['batch']} | {p['total_gb']} | {r['peak_rss_gb']} | {r['sec']} "
                         f"| {r['per_s']} | {span} |")
            else:
                L.append(f"| {p['batch']} | {p['total_gb']} | — | 제외 | — | {p['reason']} |")
        if done:
            top = max(r["per_s"] for r in done.values())
            L += ["", "```"]
            for r in b["results"]:
                L.append(f"배치 {r['batch']:3}  {bar(r['per_s'], top)} {r['per_s']:5.2f} 건/초")
            L += ["```", ""]
            fast = max(b["results"], key=lambda r: r["per_s"])
            # 폭이 겹치는 배치는 구분이 안 된 것, 폭이 완전히 아래인 배치는 실제로 느린 것
            same = [r["batch"] for r in b["results"] if r["batch"] != fast["batch"]
                    and r.get("per_s_max", 0) >= fast.get("per_s_min", 0)]
            slow = [r["batch"] for r in b["results"] if r["batch"] != fast["batch"]
                    and r.get("per_s_max", 0) < fast.get("per_s_min", 0)]
            tie = " · ".join(str(x) for x in [fast["batch"]] + same)
            L += [f"배치 **{tie}**는 반복 측정의 폭이 겹쳐 구분되지 않는다."
                  + (f" 배치 {' · '.join(str(x) for x in slow)}는 폭이 완전히 아래라 "
                     "실제로 느리다." if slow else "")
                  + " 배치 크기로 얻을 것이 거의 없으므로 현재 값 16을 그대로 둔다."]
            gaps = [r["estimate_gb"] - r["peak_rss_gb"] for r in b["results"] if r["peak_rss_gb"]]
            if gaps:
                L += ["", f"추정 메모리는 실제보다 {min(gaps):.1f}~{max(gaps):.1f} GB 높게 나왔다. "
                      "모델 가중치를 넉넉히 잡은 탓이다. 즉 배치 64를 제외한 판단은 **안전한 쪽으로 "
                      "기운 추정**에 따른 것이고, 실제로는 들어갔을 수도 있다 — 돌리기 전에 정하는 "
                      "규칙을 지킨 결과이므로 그대로 두고, 이 치우침을 밝혀 둔다."]

    if sources_md:
        L.append(sources_md.rstrip("\n"))

    noai, base = out / "results_noai.json", out / "results.json"
    if noai.exists() and base.exists():
        a = json.loads(base.read_text(encoding="utf-8"))
        n = json.loads(noai.read_text(encoding="utf-8"))
        L += ["", "## 9. AI를 끄면 어떻게 되나", "",
              "AI는 요청을 검색어로 바꾸는 데만 쓴다. NO_AI=1로 끄면 요청에서 영어 낱말만 뽑아 "
              "검색한다. 같은 질문 10개를 다시 돌려 품질 차이를 봤다.", "",
              "| 구성 | AI 켬 | AI 끔 | 차이 |", "|---|---|---|---|"]
        for c, name in CONFIG_NAME_LOCAL.items():
            x = a["by_config"][c]["nDCG@10"]["mean"]
            y = n["by_config"][c]["nDCG@10"]["mean"]
            L.append(f"| {name} | {x:.3f} | {y:.3f} | {y - x:+.3f} |")
        L += ["", "AI가 없어도 검색은 돈다(규칙 9). 다만 풀은 AI를 켠 검색으로 만들었으므로,",
              "AI를 끈 쪽이 새로 찾아온 논문은 라벨이 없어 0점으로 세어진다 — 이 표는",
              "AI를 끈 쪽에 불리하게 기울어 있고, 그만큼 하한으로 읽어야 한다."]
    return "\n".join(L)


CONFIG_NAME_LOCAL = {"bm25": "A. BM25만", "dense": "B. 의미만", "hybrid": "C. 하이브리드"}


def main_report() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=os.getenv("PERF_LOG", "data/perf/perf.jsonl"))
    ap.add_argument("--runs", default=str(EVAL / "runs.json"))
    ap.add_argument("--db", default=os.getenv("DB_PATH", "data/papers.db"))
    ap.add_argument("--out", default=str(EVAL))
    args = ap.parse_args()

    rows, dropped = load(Path(args.log))
    st, ag = stages(rows), async_gain(rows)
    sc = sources(Path(args.runs), args.db)

    out = Path(args.out)
    (out / "perf.json").write_text(
        json.dumps({"rows": len(rows), "dropped": dropped, "stages": st,
                    "async": ag, "sources": sc}, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report(st, ag, sc, dropped, len(rows)) + extras(out, sources_section(sc))
    (out / "perf.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # 윈도우 기본 cp949는 —·≥에서 죽음
    print(text)
    print(f"-> {out / 'perf.json'}, {out / 'perf.md'}")


# ══ 인코딩 처리량·배치 크기 ═══════════════════════════



# bge-m3 = XLM-RoBERTa large 구조


def estimate_gb(batch: int, seq: int = 512) -> dict:
    """한 층을 지날 때 동시에 떠 있는 텐서로 최대 사용량을 어림한다 (float32, 4바이트)"""
    b4 = 4
    attn = batch * HEADS * seq * seq * b4 * 2  # 점수 + 소프트맥스 결과
    ffn = batch * seq * FFN * b4
    hid = batch * seq * HIDDEN * b4 * 4  # 입력·출력·잔차 등 몇 벌
    act = (attn + ffn + hid) / 1024 ** 3
    return {"batch": batch, "seq": seq, "activation_gb": round(act, 2),
            "total_gb": round(WEIGHTS_GB + OVERHEAD_GB + act, 2)}


def free_gb() -> float:
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1024 ** 3


def rss_gb() -> float:
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    p = PMC()
    p.cb = ctypes.sizeof(PMC)
    # 핸들을 c_void_p로 감싸야
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(p), p.cb)
    if not ok:
        raise OSError("GetProcessMemoryInfo 실패 — 메모리 사용량을 잴 수 없습니다")
    return p.PeakWorkingSetSize / 1024 ** 3


def texts(n: int, db: str) -> list[str]:
    """DB에서 초록이 있는 논문 n건"""
    import sqlite3

    con = sqlite3.connect(db)
    rows = con.execute(
        "SELECT title, abstract FROM papers WHERE abstract != '' ORDER BY id LIMIT ?", (n,)
    ).fetchall()
    con.close()
    return [f"{t}\n{a}" for t, a in rows]


def main_bench_encode() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="인코딩할 논문 수")
    ap.add_argument("--sizes", default="8,16,32,64")
    ap.add_argument("--db", default=os.getenv("DB_PATH", "data/papers.db"))
    ap.add_argument("--out", default=str(EVAL))
    ap.add_argument("--repeat", type=int, default=3,
                    help="배치마다 몇 번 반복해 잴지 (1회만 재면 차이가 잡음인지 알 수 없다)")
    args = ap.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    avail = free_gb()
    budget = avail * LIMIT_PCT / 100
    print(f"사용 가능 메모리 {avail:.1f} GB · 한도 {LIMIT_PCT}% = {budget:.1f} GB\n")

    plan = []
    for b in sizes:
        e = estimate_gb(b)
        e["run"] = e["total_gb"] <= budget
        e["reason"] = "" if e["run"] else f"추정 {e['total_gb']} GB > 한도 {budget:.1f} GB"
        plan.append(e)
        mark = "돌림" if e["run"] else "제외 — 메모리"
        print(f"  배치 {b:3}  추정 {e['total_gb']:5.2f} GB (활성값 {e['activation_gb']:.2f})  {mark}")

    todo = [e["batch"] for e in plan if e["run"]]
    if not todo:
        raise SystemExit("\n돌릴 수 있는 배치가 없습니다.")

    docs = texts(args.n, args.db)
    print(f"\n논문 {len(docs)}건 · 평균 {sum(len(d) for d in docs) / len(docs):.0f}자\n")

    from .search import load_model

    t0 = time.perf_counter()
    model = load_model()
    load_s = time.perf_counter() - t0
    print(f"모델 적재 {load_s:.1f}초\n")

    results = []
    for b in todo:
        secs = []
        for i in range(max(1, args.repeat)):
            t0 = time.perf_counter()
            model.encode(docs, normalize_embeddings=True, batch_size=b)
            secs.append(time.perf_counter() - t0)
            print(f"  배치 {b:3}  {i + 1}회  {secs[-1]:7.1f}초")
        peak = rss_gb()  # 프로세스가 지금까지 찍은 최고치
        sec = sorted(secs)[len(secs) // 2]
        est = next(e for e in plan if e["batch"] == b)
        results.append({"batch": b, "sec": round(sec, 1), "per_s": round(len(docs) / sec, 2),
                        "secs": [round(s, 1) for s in secs],
                        "per_s_min": round(len(docs) / max(secs), 2),
                        "per_s_max": round(len(docs) / min(secs), 2),
                        "peak_rss_gb": round(peak, 2), "estimate_gb": est["total_gb"]})
        r = results[-1]
        print(f"  배치 {b:3}  중앙값 {sec:7.1f}초  {r['per_s']:5.2f}건/초 "
              f"({r['per_s_min']}~{r['per_s_max']})  누적 최대 {peak:.2f} GB "
              f"(추정 {est['total_gb']:.2f})")

    # 가장 빠른 배치의 범위가 다른 배치와 겹치면 "제일 빠르다"고 말할 수  없음
    best = max(results, key=lambda r: r["per_s"])
    others = [r for r in results if r["batch"] != best["batch"]]
    separated = all(best["per_s_min"] > r["per_s_max"] for r in others) if others else True
    out = Path(args.out)
    (out / "bench.json").write_text(json.dumps(
        {"n": len(docs), "model_load_s": round(load_s, 1), "avail_gb": round(avail, 1),
         "limit_pct": LIMIT_PCT, "repeat": max(1, args.repeat), "plan": plan,
         "results": results, "best_batch": best["batch"] if separated else None},
        ensure_ascii=False, indent=1), encoding="utf-8")
    if separated:
        print(f"\n가장 빠른 배치: {best['batch']} ({best['per_s']}건/초)")
    else:
        print(f"\n배치끼리 차이가 반복 측정의 폭 안에 있다 — 어느 쪽이 빠르다고 말할 수 없다")
    print(f"-> {out / 'bench.json'}")


# ══ 벡터 캐시 효과 ════════════════════════════════════


def papers_from_db(n: int, db: str) -> list:
    from .paper import Paper

    import sqlite3
    con = sqlite3.connect(db)
    rows = con.execute(
        "SELECT id, title, abstract, published, url, doi, source FROM papers "
        "WHERE abstract != '' ORDER BY id LIMIT ?", (n,)).fetchall()
    con.close()
    return [Paper(id=i, title=t, abstract=a, published=p or "", url=u or "",
                  doi=d or "", source=s or "") for i, t, a, p, u, d, s in rows]


def hit_rate(runs_path: Path) -> dict:
    """풀을 만들 때 같은 논문이 몇 번이나 다시 나왔나 = 캐시가 받아 낸 몫"""
    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    seen, total, searches = set(), 0, 0
    for q in runs["questions"].values():
        for form in q["forms"].values():
            searches += 1
            # order는 그 검색이 점수를 매긴 논문 전부(최대 50)
            ids = form["order"]["hybrid"]
            total += len(ids)
            seen.update(ids)
    return {"searches": searches, "scored": total, "unique": len(seen),
            "reuse_pct": round(100 * (1 - len(seen) / total), 1) if total else 0.0}


def main_bench_cache() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--repeat", type=int, default=3, help="캐시가 찬 상태를 몇 번 반복해 잴지")
    ap.add_argument("--db", default=os.getenv("DB_PATH", "data/papers.db"))
    ap.add_argument("--runs", default=str(EVAL / "runs.json"))
    ap.add_argument("--out", default=str(EVAL))
    args = ap.parse_args()

    docs = papers_from_db(args.n, args.db)
    print(f"논문 {len(docs)}건 (진짜 캐시는 건드리지 않고 임시 저장소로 측정)\n")

    from .search import MODEL_NAME, load_model
    from .storage import SqliteRepository, VectorCache

    model = load_model()
    tmp = Path(tempfile.mkdtemp(prefix="bench_cache_"))
    try:
        repo = SqliteRepository(str(tmp / "tmp.db"))
        cache = VectorCache(MODEL_NAME, repo, path=tmp)

        t0 = time.perf_counter()
        cache.vectors(docs, model)  # 캐시가 비었으므로 전부 인코딩
        cold = time.perf_counter() - t0
        print(f"  캐시 빈 상태   {cold:7.1f}초  ({len(docs) / cold:.2f}건/초)")

        warm = []
        for i in range(args.repeat):
            t0 = time.perf_counter()
            cache.vectors(docs, model)  # 전부 캐시에 있음
            w = time.perf_counter() - t0
            warm.append(w)
            print(f"  캐시 찬 상태 {i + 1}  {w:7.3f}초")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    warm_med = sorted(warm)[len(warm) // 2]
    hr = hit_rate(Path(args.runs))
    # 캐시가 찬 쪽은 파일에서 읽기만 하므로 보통 1밀리초도 걸리 안 함
    floor = 0.01
    res = {"n": len(docs), "cold_s": round(cold, 1), "warm_s": [round(w, 4) for w in warm],
           "warm_median_s": round(warm_med, 4), "measurable": warm_med >= floor,
           "speedup": round(cold / warm_med, 1) if warm_med >= floor else None,
           "saved_s": round(cold - warm_med, 1), "reuse": hr}

    out = Path(args.out)
    (out / "cache.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  {res['speedup']}배 빠름 ({cold:.1f}초 -> {warm_med:.3f}초, {res['saved_s']}초 절약)")
    print(f"  풀 생성 때 검색 {hr['searches']}번이 {hr['scored']}건에 점수를 매겼고 "
          f"서로 다른 논문은 {hr['unique']}건 — 재사용 {hr['reuse_pct']}%")
    print(f"-> {out / 'cache.json'}")


# ══ 옛 캐시 이관 (일회성) ═════════════════════════════


def migrate(data: Path = Path("data")) -> dict:
    data = Path(data)
    repo = SqliteRepository(data / "papers.db")
    moved = {"vectors": 0}

    old_vecs, old_ids = data / "cache" / "vecs.f16.npy", data / "cache" / "vec_ids.json"
    if old_vecs.exists() and old_ids.exists():
        meta = json.loads(old_ids.read_text(encoding="utf-8"))
        vecs = np.load(old_vecs).astype(np.float16)[:len(meta.get("ids", []))]
        raw = data / "cache" / "vecs.f16.raw"
        raw.unlink(missing_ok=True)
        repo.clear_vectors()
        with raw.open("wb") as f:
            f.write(vecs.tobytes())
        # 옛 캐시는 id만 저장했음
        repo.add_papers([Paper(id=i, title="", abstract="", published="", url="")
                         for i in meta["ids"][:len(vecs)]], range(len(vecs)))
        repo.set_meta("vec_model", meta.get("model", ""))
        repo.set_meta("vec_dim", str(vecs.shape[1]))
        moved["vectors"] = len(vecs)
    return moved


def main_migrate() -> None:
    where = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    moved = migrate(where)
    print(f"{where}: 벡터 {moved['vectors']}건을 {where / 'papers.db'}로 옮겼습니다."
          if any(moved.values()) else f"{where}: 옮길 자료 없음")


# ══ 옛 arXiv id 정리 (일회성) ═════════════════════════


VERSIONED = re.compile(r"^(.+?)v\d+$")


def fix_ids(db: sqlite3.Connection) -> tuple[int, int]:
    """반환: (id를 바꾼 건수, 중복이라 지운 건수)"""
    old = db.execute("SELECT id FROM papers WHERE source IS NULL OR source = ''").fetchall()
    have = {r[0] for r in db.execute("SELECT id FROM papers")}
    renamed = dropped = 0
    with db:
        for (ident,) in old:
            m = VERSIONED.match(ident)
            if not m:
                continue
            bare = m.group(1)
            if bare in have:  # 새 id로 이미 저장됨 -> 옛 행은 버림(벡터 한 줄은 그대로 남음)
                db.execute("DELETE FROM papers WHERE id = ?", (ident,))
                dropped += 1
            else:  # 벡터 행 번호를 그대로 둔 채 id만 교체 -> 다시 인코딩하지 않아도…
                db.execute("UPDATE papers SET id = ?, doi = ?, source = 'arxiv' WHERE id = ?",
                           (bare, f"10.48550/arxiv.{bare}", ident))
                have.discard(ident)
                have.add(bare)
                renamed += 1
    return renamed, dropped


def main_fix_ids(path: str = "") -> None:
    path = path or (sys.argv[1] if len(sys.argv) > 1 else "data/papers.db")
    db = sqlite3.connect(path)
    before = db.execute("SELECT count(*) FROM papers").fetchone()[0]
    renamed, dropped = fix_ids(db)
    after = db.execute("SELECT count(*) FROM papers").fetchone()[0]
    print(f"{path}: {before}건 -> {after}건 (id 교체 {renamed}건, 중복 삭제 {dropped}건)")
    if dropped:
        print(f"벡터 파일에 쓰이지 않는 행 {dropped}개가 남습니다({dropped * 2048:,}바이트). "
              "다음 인코딩에 영향 없음.")


def main() -> None:
    cmds = {"report": main_report, "bench-encode": main_bench_encode,
            "bench-cache": main_bench_cache, "migrate": main_migrate, "fix-ids": main_fix_ids}
    name = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in cmds else "report"
    if len(sys.argv) > 1 and sys.argv[1] in cmds:
        del sys.argv[1]
    cmds[name]()


if __name__ == "__main__":
    main()
