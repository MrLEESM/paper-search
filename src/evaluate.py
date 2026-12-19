"""평가 한 줄기: 풀 만들기 -> AI 라벨 펼치기 -> 점수 -> 판정자 둘의 일치율"""
import argparse
import asyncio
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

from .perf import run, stage
from .search import MODEL_NAME, expand_query, load_model, rank, split_lang
from .sources import collect
from .storage import SqliteRepository, VectorCache

EVAL = Path("eval")
CONFIG_NAME = {"bm25": "A. BM25만", "dense": "B. 의미만", "hybrid": "C. 하이브리드(RRF)"}
FORM_NAME = {"ko": "한국어", "mixed": "한국어+영어 혼용", "en": "영어"}
FORMS = ("ko", "mixed", "en")  # 요청을 적는 세 가지 방식
CONFIGS = ("bm25", "dense", "hybrid")
K = 3  # 라벨 등급 0,1,2


# ══ 풀 만들기 (E2) ═════════════════════════════════════




def load_queries(path: Path, only: str = "") -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    want = {q.strip() for q in only.split(",") if q.strip()}  # q11,q12 처럼 여럿도 받는다
    return [r for r in rows if not want or r["qid"] in want]


def orders(scored: list[tuple]) -> dict[str, list[str]]:
    """rank()의 결과에서 구성별 순위 목록을 뽑음 (점수는 한 번만 계산)"""
    return {
        "hybrid": [p.id for p, _, _, _ in scored],  # rank()가 이미 RRF 순
        "dense": [p.id for p, _, _, _ in sorted(scored, key=lambda r: -r[2])],
        "bm25": [p.id for p, _, _, _ in sorted(scored, key=lambda r: -r[3])],
    }


def search_one(text: str, n: int, model, cache) -> tuple[dict[str, list[str]], dict, list]:
    """한 요청 문장으로 검색"""
    queries, used = expand_query(text)
    en, ko = split_lang(queries)
    papers, problems = asyncio.run(collect(en + ko, n=n))
    papers = [p for p in papers if p.abstract.strip()]  # 초록이 없으면 의미 점수가 뜻이 없음
    if not papers:
        return {c: [] for c in CONFIGS}, {"queries_en": en, "queries_ko": ko, "model": used,
                                          "candidates": 0, "problems": problems}, []
    scored = rank(papers, text, " ".join(en + ko), model, cache)
    info = {"queries_en": en, "queries_ko": ko, "model": used,
            "candidates": len(papers), "problems": problems}
    return orders(scored), info, [p for p, _, _, _ in scored]


def pool_of(done: dict, repo: SqliteRepository, top: int) -> dict:
    """이미 끝난 질문 하나의 풀을 runs 기록과 DB로 되살림 (검색하지 않음)"""
    want: list[str] = []
    for form in done.get("forms", {}).values():
        for config in CONFIGS:
            want += form["order"][config][:top]
    return {p.id: p for p in repo.papers(dict.fromkeys(want))}


def build(queries: list[dict], n: int, top: int, out: Path) -> tuple[dict, dict]:
    """반환: (runs, pool)"""
    repo = SqliteRepository(os.getenv("DB_PATH", "data/papers.db"))
    model = load_model()
    cache = VectorCache(MODEL_NAME, repo)
    runs: dict = {"made_at": time.strftime("%Y-%m-%d %H:%M"), "model": MODEL_NAME,
                  "n_per_query": n, "top_per_config": top, "questions": {}}
    pool: dict = {}
    # 끊긴 자리에서 이어받기
    saved = out / "runs.json"
    done: dict = {}
    if saved.exists():
        done = json.loads(saved.read_text(encoding="utf-8")).get("questions", {})
        runs["questions"].update(done)  # --qid로 한 질문만 돌려도 나머지 기록을 지우지 않음

    for q in queries:
        qid = q["qid"]
        before = done.get(qid, {})
        if all(f in before.get("forms", {}) for f in FORMS):
            runs["questions"][qid] = before
            pool[qid] = pool_of(before, repo, top)
            print(f"  {qid} 이미 끝남 — 건너뜀 (풀 {len(pool[qid])}건)")
            continue
        runs["questions"][qid] = {"field": q["field"], "forms": {}}
        pool[qid] = {}
        for form in FORMS:
            t0 = time.perf_counter()
            with run(f"{qid}/{form}"):  # 검색 한 번 = 회차 하나 (기록을 회차로 묶어야 비교가 됨)
                order, info, papers = search_one(q[form], n, model, cache)
            info["sec"] = round(time.perf_counter() - t0, 1)
            runs["questions"][qid]["forms"][form] = {"text": q[form], **info,
                                                     "order": {c: order[c][:50] for c in CONFIGS}}
            by_id = {p.id: p for p in papers}
            for config in CONFIGS:
                for pid in order[config][:top]:  # 세 구성 상위 k의 합집합이 라벨링 대상
                    pool[qid].setdefault(pid, by_id[pid])
            print(f"  {qid} {form:5} 후보 {info['candidates']:3}건 / 풀 누적 {len(pool[qid]):3}건 "
                  f"/ {info['sec']}초 / 모델 {info['model']}")
            if info["problems"]:
                print("    소스 문제:", info["problems"])
        save_runs(runs, out)  # 질문 하나가 끝날 때마다: 여기서 멈춰도 앞의 결과는 남는다
    return runs, pool


def save_runs(runs: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs.json").write_text(json.dumps(runs, ensure_ascii=False, indent=1),
                                   encoding="utf-8")


def write_xlsx(queries: list[dict], pool: dict, path: Path) -> int:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    KO = "맑은 고딕"
    wb = Workbook()

    guide = wb.active
    guide.title = "기준"
    for i, line in enumerate([
        ("라벨링 기준", True),
        ("", False),
        ("2  관련 — 이 논문이 질문이 찾는 방법·결과를 직접 다룬다", False),
        ("1  부분 — 주제는 맞지만 초점이 다르다(설문 논문, 응용만 다룬 것, 일부만 겹침)", False),
        ("0  무관 — 단어만 겹친다", False),
        ("", False),
        ("제목과 초록만 보고 판단한다. 한 건 15~20초. 고민되면 1.", False),
        ("본문·결론까지 읽지 않는다. 이 시스템이 보는 것도 제목과 초록뿐이라,", False),
        ("초록에 없는 내용으로 2를 주면 '볼 수 없었던 것을 놓쳤다'고 채점하게 된다.", False),
        ("정 애매하면 링크를 30초만 훑어도 되지만, 그러고도 애매하면 2가 아니라 1.", False),
        ("'라벨링' 시트의 노란 칸(H열)에만 0 / 1 / 2를 적는다. 다른 칸은 건드리지 않는다.", False),
        ("메모(I열)는 선택. 판단이 애매했던 이유를 적어 두면 나중에 기준을 다듬을 때 쓴다.", False),
        ("", False),
        ("같은 논문이 여러 질문에 나올 수 있다. 질문마다 따로 판단한다.", False),
        ("줄 순서는 섞여 있다. 어느 방식이 위로 올린 논문인지 모르게 하기 위한 것이다.", False),
    ], start=1):
        c = guide.cell(row=i, column=1, value=line[0])
        c.font = Font(name=KO, size=14 if line[1] else 11, bold=line[1])
    guide.column_dimensions["A"].width = 100

    ws = wb.create_sheet("라벨링")
    headers = ["질문번호", "질문", "논문 id", "제목", "초록", "출처", "링크", "라벨", "메모"]
    widths = [10, 38, 16, 52, 90, 10, 34, 8, 24]
    for col, (head, width) in enumerate(zip(headers, widths), start=1):
        c = ws.cell(row=1, column=col, value=head)
        c.font = Font(name=KO, bold=True)
        c.fill = PatternFill("solid", fgColor="DDDDDD")
        c.alignment = Alignment(vertical="center")
        ws.column_dimensions[get_column_letter(col)].width = width

    rng = random.Random(42)  # 줄 순서를 섞되 다시 만들어도 같게
    row = 2
    for q in queries:
        items = list(pool.get(q["qid"], {}).values())
        rng.shuffle(items)
        for p in items:
            # 모델이 512토큰(대략 2,000자)까지 읽으므로 사람도 그만큼은 봐야 판단 기준이 같아짐
            abstract = " ".join(p.abstract.split())
            values = [q["qid"], q["ko"], p.id, " ".join(p.title.split()),
                      abstract[:2000] + ("…" if len(abstract) > 2000 else ""),
                      p.source, p.url, None, None]
            for col, v in enumerate(values, start=1):
                c = ws.cell(row=row, column=col, value=v)
                c.font = Font(name=KO, size=10)
                c.alignment = Alignment(vertical="top", wrap_text=col in (2, 4, 5, 9))
            ws.cell(row=row, column=8).fill = PatternFill("solid", fgColor="FFF2A8")  # 적을 칸
            ws.cell(row=row, column=8).alignment = Alignment(horizontal="center", vertical="center")
            row += 1  # 줄 높이는 지정하지 않음 -> 엑셀이 초록 전체가 보이게 맞춤

    last = row - 1
    dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True, showErrorMessage=True,
                        errorTitle="0, 1, 2만", error="0 무관 / 1 부분 / 2 관련 중 하나를 고르세요.",
                        promptTitle="라벨", prompt="2 관련 · 1 부분 · 0 무관")
    ws.add_data_validation(dv)
    dv.add(f"H2:H{last}")
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:I{last}"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return last - 1


def main_pool() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", default="", help="한 질문만 (시험용)")
    ap.add_argument("--n", type=int, default=15, help="검색어당 후보 수")
    ap.add_argument("--top", type=int, default=8, help="구성별로 풀에 넣을 상위 건수")
    ap.add_argument("--out", default="eval", help="결과 폴더")
    ap.add_argument("--rebuild", action="store_true",
                    help="검색하지 않고 runs.json + DB로 엑셀만 다시 만듦")
    args = ap.parse_args()

    out = Path(args.out)
    queries = load_queries(EVAL / "queries.jsonl", args.qid)

    if args.rebuild:  # 엑셀 서식만 고칠 때 50분짜리 검색을 되풀이하지 않도록
        runs = json.loads((out / "runs.json").read_text(encoding="utf-8"))
        repo = SqliteRepository(os.getenv("DB_PATH", "data/papers.db"))
        top = runs.get("top_per_config", args.top)
        pool = {q["qid"]: pool_of(runs["questions"].get(q["qid"], {}), repo, top)
                for q in queries}
        rows = write_xlsx(queries, pool, out / "labels.xlsx")
        print(f"엑셀만 다시 만듦: {rows}줄 -> {out / 'labels.xlsx'}")
        return

    print(f"질문 {len(queries)}개 · 형태 {len(FORMS)}가지 · 검색어당 후보 {args.n}건")

    with stage("make_pool", n=len(queries)):
        runs, pool = build(queries, args.n, args.top, out)

    save_runs(runs, out)
    rows = write_xlsx(queries, pool, out / "labels.xlsx")
    total = sum(len(v) for v in pool.values())
    print(f"\n풀 {total}건 (질문당 평균 {total / max(len(queries), 1):.0f}건) -> {out / 'labels.xlsx'} {rows}줄")
    print(f"순위 기록 -> {out / 'runs.json'}")


# ══ AI 라벨 펼치기 ════════════════════════════════════


def read_txt(path: Path) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        qid, _, rest = line.partition(" ")
        grades = [int(x) for x in rest.split(",") if x.strip()]
        if any(g not in (0, 1, 2) for g in grades):
            raise SystemExit(f"{qid}: 0/1/2 아닌 값이 있습니다")
        out[qid] = grades
    return out


def fill(src: Path, dst: Path, grades: dict[str, list[int]]) -> int:
    from openpyxl import load_workbook

    shutil.copy(src, dst)
    wb = load_workbook(dst)
    ws = wb["라벨링"]

    rows: dict[str, list[int]] = {}  # 질문별 줄 번호 (엑셀 순서 그대로)
    for r in range(2, ws.max_row + 1):
        qid = ws.cell(r, 1).value
        if qid:
            rows.setdefault(str(qid), []).append(r)

    missing = set(rows) - set(grades)
    if missing:
        raise SystemExit(f"라벨이 없는 질문: {sorted(missing)}")

    n = 0
    for qid, rs in rows.items():
        g = grades[qid]
        if len(g) != len(rs):
            raise SystemExit(f"{qid}: 엑셀 {len(rs)}줄 vs 라벨 {len(g)}개 — 순서가 어긋났습니다")
        for r, v in zip(rs, g):
            ws.cell(r, 8).value = v
            n += 1
    wb.save(dst)
    return n


def main_labels() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--txt", default=str(EVAL / "labels_ai.txt"))
    ap.add_argument("--src", default=str(EVAL / "labels.xlsx"), help="빈 라벨링 파일(틀)")
    ap.add_argument("--out", default=str(EVAL / "labels_ai.xlsx"))
    args = ap.parse_args()

    grades = read_txt(Path(args.txt))
    n = fill(Path(args.src), Path(args.out), grades)
    print(f"{len(grades)}개 질문 · {n}건 -> {args.out}")


# ══ 점수 내기 (E4) ════════════════════════════════════




def read_labels(path: Path) -> dict[tuple[str, str], int]:
    """엑셀에서 (질문번호, 논문 id) -> 등급"""
    from openpyxl import load_workbook

    ws = load_workbook(path, data_only=True)["라벨링"]
    qrels: dict[tuple[str, str], int] = {}
    blank = 0
    for row in ws.iter_rows(min_row=2, values_only=True):
        qid, _, pid, *_rest = row
        grade = row[7]
        if qid is None or pid is None:
            continue
        if grade is None or str(grade).strip() == "":
            blank += 1
            continue
        qrels[(str(qid), str(pid))] = int(str(grade).strip())
    if blank:
        print(f"※ 라벨이 비어 있는 줄 {blank}개는 평가에서 뺍니다(0으로 치지 않음).")
    return qrels


def grade(qrels, qid: str, pid: str, judged: set[str]) -> int:
    """풀 안인데 라벨이 없으면 평가 대상에서 빠지므로 -1, 풀 밖이면 0"""
    if (qid, pid) in qrels:
        return qrels[(qid, pid)]
    return -1 if pid in judged else 0


def precision_at(grades: list[int], k: int) -> float:
    return sum(1 for g in grades[:k] if g >= 1) / k  # 라벨 없는 건은 0점, 분모는 늘 k


def dcg(grades: list[int], k: int) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2)
               for i, g in enumerate(grades[:k]) if g > 0)


def ndcg_at(grades: list[int], ideal: list[int], k: int) -> float:
    best = dcg(sorted(ideal, reverse=True), k)
    return dcg(grades, k) / best if best else 0.0


def recall_at(grades: list[int], ideal: list[int], k: int) -> float:
    total = sum(1 for g in ideal if g >= 1)
    return sum(1 for g in grades[:k] if g >= 1) / total if total else 0.0


def mrr(grades: list[int]) -> float:
    for i, g in enumerate(grades):
        if g >= 1:
            return 1 / (i + 1)
    return 0.0


def score_one(order: list[str], qid: str, qrels, judged: set[str]) -> dict[str, float]:
    grades = [grade(qrels, qid, pid, judged) for pid in order]
    ideal = [g for (q, _), g in qrels.items() if q == qid]
    return {"nDCG@10": ndcg_at(grades, ideal, 10), "P@10": precision_at(grades, 10),
            "Recall@20": recall_at(grades, ideal, 20), "MRR": mrr(grades)}


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def boot_ci(per_question: list[float], rounds: int, seed: int = 42) -> tuple[float, float]:
    """질문을 복원 추출해 평균의 95% 구간"""
    if len(per_question) < 2:
        return (mean(per_question), mean(per_question))
    rng = random.Random(seed)
    n = len(per_question)
    means = sorted(mean([per_question[rng.randrange(n)] for _ in range(n)]) for _ in range(rounds))
    return (means[int(rounds * 0.025)], means[int(rounds * 0.975)])


def evaluate(runs: dict, qrels: dict, rounds: int) -> dict:
    judged_by_q: dict[str, set[str]] = {}
    for (qid, pid) in qrels:
        judged_by_q.setdefault(qid, set()).add(pid)

    out: dict = {"made_at": runs.get("made_at"), "model": runs.get("model"),
                 "questions": len(runs["questions"]), "labels": len(qrels), "boot": rounds,
                 "by_form": {}, "by_config": {}, "per_question": {}}

    for form in FORM_NAME:
        for config in CONFIG_NAME:
            scores: dict[str, list[float]] = {}
            for qid, q in runs["questions"].items():
                judged = judged_by_q.get(qid, set())
                if not judged:
                    continue
                order = q["forms"][form]["order"][config]
                for metric, value in score_one(order, qid, qrels, judged).items():
                    scores.setdefault(metric, []).append(value)
                    out["per_question"].setdefault(qid, {}).setdefault(f"{form}/{config}", {})[metric] = value
            if not scores:
                continue
            row = {}
            for metric, values in scores.items():
                low, high = boot_ci(values, rounds)
                row[metric] = {"mean": round(mean(values), 4),
                               "ci95": [round(low, 4), round(high, 4)]}
            out["by_form"].setdefault(form, {})[config] = row

    # 형태 3가지를 합친 구성별 평균 (발표의 주 표)
    for config in CONFIG_NAME:
        # 표본 하나는 '질문 하나'다
        by_q: dict[str, dict[str, list[float]]] = {}
        for form in FORM_NAME:
            for qid, q in runs["questions"].items():
                judged = judged_by_q.get(qid, set())
                if not judged:
                    continue
                for metric, value in score_one(q["forms"][form]["order"][config], qid, qrels, judged).items():
                    by_q.setdefault(metric, {}).setdefault(qid, []).append(value)
        row = {}
        for metric, per_q in by_q.items():
            values = [mean(xs) for xs in per_q.values()]  # 질문당 1개
            low, high = boot_ci(values, rounds)
            row[metric] = {"mean": round(mean(values), 4),
                           "ci95": [round(low, 4), round(high, 4)], "n": len(values)}
        out["by_config"][config] = row
    return out


def win_loss(runs: dict, qrels: dict, a: str, b: str, form: str = "ko") -> dict:
    """구성 a와 b를 질문별로 비교 (nDCG@10 기준)"""
    judged_by_q: dict[str, set[str]] = {}
    for (qid, pid) in qrels:
        judged_by_q.setdefault(qid, set()).add(pid)
    win = tie = loss = 0
    for qid, q in runs["questions"].items():
        judged = judged_by_q.get(qid, set())
        if not judged:
            continue
        sa = score_one(q["forms"][form]["order"][a], qid, qrels, judged)["nDCG@10"]
        sb = score_one(q["forms"][form]["order"][b], qid, qrels, judged)["nDCG@10"]
        win += sa > sb + 1e-9
        loss += sb > sa + 1e-9
        tie += abs(sa - sb) <= 1e-9
    return {"win": win, "tie": tie, "loss": loss}


def per_question(runs: dict, qrels: dict, config: str, form: str, metric: str) -> list[float]:
    """구성 하나의 질문별 점수"""
    judged_by_q: dict[str, set[str]] = {}
    for (qid, pid) in qrels:
        judged_by_q.setdefault(qid, set()).add(pid)
    out = []
    for qid in sorted(runs["questions"]):
        judged = judged_by_q.get(qid, set())
        if judged:
            order = runs["questions"][qid]["forms"][form]["order"][config]
            out.append(score_one(order, qid, qrels, judged)[metric])
    return out


def sign_flip_test(a: list[float], b: list[float], seed: int = 42, cap: int = 20) -> dict:
    """짝지은 두 구성의 차이를 비모수로 검정 (부호 뒤집기 정확 검정)"""
    pairs = [(x - y) for x, y in zip(a, b)]
    d = [v for v in pairs if abs(v) > 1e-12]
    n = len(d)
    wins = sum(v > 0 for v in d)
    if n == 0:
        return {"n": 0, "wins": 0, "mean_diff": 0.0, "p": 1.0, "exact": True}
    obs = abs(sum(d))

    if n <= cap:  # 2^20 = 약 100만, 여기까지는 전부 센다
        hits = 0
        for mask in range(1 << n):
            s = sum(v if (mask >> i) & 1 else -v for i, v in enumerate(d))
            hits += abs(s) >= obs - 1e-12
        p, exact = hits / (1 << n), True
    else:  # 질문이 늘면 무작위로 뽑아 센다(시드 고정)
        rng = random.Random(seed)
        rounds = 20000
        hits = sum(abs(sum(v if rng.random() < 0.5 else -v for v in d)) >= obs - 1e-12
                   for _ in range(rounds))
        p, exact = hits / rounds, False

    return {"n": n, "wins": wins, "mean_diff": round(sum(d) / n, 4),
            "p": round(p, 4), "exact": exact}


def cell(row: dict, metric: str) -> str:
    v = row[metric]
    return f"{v['mean']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"


def report(res: dict, runs: dict, qrels: dict) -> str:
    lines = [
        "# 검색 품질 평가 결과", "",
        f"- 질문 {res['questions']}개 × 요청 형태 3가지, 라벨 {res['labels']}건 — 매긴 주체: {res.get('labeler', '사람')}",
        f"- 임베딩 모델 {res['model']}, 풀 생성 {res['made_at']}",
        f"- 대괄호는 95% 신뢰구간(질문 {res['questions']}개를 부트스트랩 {res.get('boot', 0):,}회).",
        "- 판정은 제목·초록만 보고 했고, 풀 밖 논문은 0으로 본다. 모든 구성이 같은 풀을 썼으므로",
        "  구성 사이의 비교는 유효하고 절대값은 낙관적이다.", "",
        "## 1. 구성별 (요청 형태 3가지를 합친 평균)", "",
        f"표본 {res['by_config']['hybrid']['nDCG@10'].get('n', 0)}개 "
        "— 질문 하나가 표본 하나이고, 그 값은 같은 질문의 세 형태를 평균한 것이다.", "",
        "| 구성 | nDCG@10 | P@10 | Recall@20 | MRR |", "|---|---|---|---|---|",
    ]
    for config, name in CONFIG_NAME.items():
        r = res["by_config"][config]
        lines.append(f"| {name} | {cell(r, 'nDCG@10')} | {cell(r, 'P@10')} | "
                     f"{cell(r, 'Recall@20')} | {r['MRR']['mean']:.3f} |")

    lines += ["", "## 2. 요청을 어떤 언어로 적었나", "",
              "| 요청 형태 | 구성 | nDCG@10 | P@10 |", "|---|---|---|---|"]
    for form, fname in FORM_NAME.items():
        for config, cname in CONFIG_NAME.items():
            r = res["by_form"].get(form, {}).get(config)
            if r:
                lines.append(f"| {fname} | {cname} | {cell(r, 'nDCG@10')} | {cell(r, 'P@10')} |")

    lines += ["", "## 3. 하이브리드가 단독 구성보다 나은가 (한국어 요청, nDCG@10)", "",
              f"질문 {res['questions']}개로는 평균 차이만으로 운을 가릴 수 없다. 정규분포를 가정하지 않는",
              "부호 뒤집기 정확 검정(모든 2^n 경우를 전부 셈)과 질문별 우세·동점·열세를 함께 본다.", "",
              "| 비교 | 우세·동점·열세 | 평균 차이 | p (양측) |", "|---|---|---|---|"]
    for other in ("bm25", "dense"):
        w = win_loss(runs, qrels, "hybrid", other)
        t = res.get("test", {}).get(other, {})
        p = t.get("p")
        mark = "" if p is None else ("  ← 유의" if p < 0.05 else "")
        lines.append(f"| 하이브리드 vs {CONFIG_NAME[other]} | 우세 {w['win']} · 동점 {w['tie']} · 열세 {w['loss']} "
                     f"| {t.get('mean_diff', 0):+.3f} | {p if p is None else f'{p:.4f}'}{mark} |")
    lines += ["", "p는 '두 구성이 같다'는 가정에서 관측된 차이만큼 큰 차이가 나올 확률이다.",
              "0.05보다 크면 차이를 단정할 수 없다는 뜻이고, 질문 수가 적을 때는 흔히 그렇게 나온다."]

    lines += ["", "## 4. 질문별 nDCG@10 (한국어 요청)", "",
              "| 질문 | BM25만 | 의미만 | 하이브리드 |", "|---|---|---|---|"]
    for qid in sorted(res["per_question"]):
        row = res["per_question"][qid]
        vals = [row.get(f"ko/{c}", {}).get("nDCG@10") for c in CONFIG_NAME]
        lines.append(f"| {qid} | " + " | ".join(f"{v:.3f}" if v is not None else "—" for v in vals) + " |")
    return "\n".join(lines) + "\n"


def main_score() -> None:
    ap = argparse.ArgumentParser()
    # labels.xlsx는 빈 서식
    ap.add_argument("--labels", default=str(EVAL / "labels_ai.xlsx"))
    ap.add_argument("--runs", default=str(EVAL / "runs.json"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--labeler", default="AI(Claude)", help="라벨을 누가 매겼는지 (보고서에 적음)")
    ap.add_argument("--out", default=str(EVAL))
    args = ap.parse_args()

    runs = json.loads(Path(args.runs).read_text(encoding="utf-8"))
    qrels = read_labels(Path(args.labels))
    if not qrels:
        raise SystemExit("라벨이 하나도 없습니다. 엑셀 H열을 채운 뒤 다시 실행하세요.")

    res = evaluate(runs, qrels, args.boot)
    res["labeler"] = args.labeler
    # 발표 자료가 이 파일만 읽어도 우세·동점·열세와 검정 결과를 그릴 수 있게 같이 담는다
    res["win_loss"] = {o: win_loss(runs, qrels, "hybrid", o) for o in ("bm25", "dense")}
    hyb = per_question(runs, qrels, "hybrid", "ko", "nDCG@10")
    res["test"] = {o: sign_flip_test(hyb, per_question(runs, qrels, o, "ko", "nDCG@10"))
                   for o in ("bm25", "dense")}
    out = Path(args.out)
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report(res, runs, qrels)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {out / 'results.json'}, {out / 'report.md'}")


# ══ 판정자 둘의 일치율 ════════════════════════════════




def read_grades(path: Path) -> dict[tuple[str, str], int]:
    from openpyxl import load_workbook

    ws = load_workbook(path, data_only=True)["라벨링"]
    out: dict[tuple[str, str], int] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        qid, _, pid, *_ = row
        g = row[7]
        if qid and pid and g is not None and str(g).strip() != "":
            out[(str(qid), str(pid))] = int(str(g).strip())
    return out


def kappa(pairs: list[tuple[int, int]], weighted: bool) -> float:
    """코헨 카파"""
    n = len(pairs)
    if n == 0:
        return 0.0
    ra = [sum(1 for a, _ in pairs if a == i) / n for i in range(K)]
    rb = [sum(1 for _, b in pairs if b == i) / n for i in range(K)]
    # w[i][j] = 틀린 정도 (0이면 일치)
    w = [[((i - j) ** 2 if weighted else (i != j)) / ((K - 1) ** 2 if weighted else 1)
          for j in range(K)] for i in range(K)]
    obs = sum(w[a][b] for a, b in pairs) / n  # 관측된 불일치
    exp = sum(w[i][j] * ra[i] * rb[j] for i in range(K) for j in range(K))  # 우연의 불일치
    return 1 - obs / exp if exp else 1.0


def main_agree() -> None:
    ap = argparse.ArgumentParser()
    # 라벨 두 벌 모두 AI가 매겼다
    ap.add_argument("--a", default=str(EVAL / "labels_ai_neon.xlsx"), help="판정자 A (Neon)")
    ap.add_argument("--b", default=str(EVAL / "labels_ai.xlsx"), help="판정자 B (Claude)")
    args = ap.parse_args()

    a, b = read_grades(Path(args.a)), read_grades(Path(args.b))
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit(f"겹치는 라벨이 없습니다 (사람 {len(a)}건, AI {len(b)}건). "
                         "엑셀 H열을 채운 뒤 다시 실행하세요.")
    pairs = [(a[k], b[k]) for k in keys]
    qs = sorted({q for q, _ in keys})

    print(f"A {len(a)}건 · B {len(b)}건 · 겹치는 {len(pairs)}건 (질문 {len(qs)}개: {', '.join(qs)})\n")
    print("        B→   0     1     2")
    for i in range(K):
        row = [sum(1 for x, y in pairs if x == i and y == j) for j in range(K)]
        print(f"A {i}      " + "".join(f"{v:6}" for v in row))

    same = sum(x == y for x, y in pairs)
    near = sum(abs(x - y) <= 1 for x, y in pairs)
    print(f"\n그대로 맞음      {same}/{len(pairs)} = {same / len(pairs):.1%}")
    print(f"한 등급 안쪽     {near}/{len(pairs)} = {near / len(pairs):.1%}")
    print(f"카파             {kappa(pairs, False):.3f}")
    print(f"이차 가중 카파   {kappa(pairs, True):.3f}")
    print("\n해석 기준(Landis & Koch): 0.41~0.60 보통, 0.61~0.80 상당, 0.81~ 거의 일치")

    worst = [(abs(a[k] - b[k]), k, a[k], b[k]) for k in keys if a[k] != b[k]]
    worst.sort(reverse=True)
    if worst:
        print(f"\n많이 엇갈린 줄 (상위 {min(10, len(worst))}개):")
        for d, (q, pid), x, y in worst[:10]:
            print(f"  {q} {pid:16} 사람 {x} / AI {y}")

# ══ kNN 분야 분류 홀드아웃 정확도 (M10) ════════════════
# 저장된 논문의 arXiv 분야를 정답으로 보고, 일부를 가려 둔 뒤 맞히게

FIELDS = ("cs.LG", "cs.CV", "cs.CL", "quant-ph", "cs.RO", "cs.IR")  # 코퍼스를 모은 6개 분야


def knn_holdout(papers, vecs, ks=(5, 10, 20), test_n: int = 2000, seed: int = 42) -> dict:
    """분야가 있는 논문을 학습/시험으로 갈라 kNN 정확도를 잰다"""
    import numpy as np

    from .analyze import knn_predict

    keep = [i for i, p in enumerate(papers) if p.categories and p.categories[0] in FIELDS]
    if len(keep) < 50:
        raise SystemExit(f"분야가 있는 논문이 너무 적습니다({len(keep)}건). 먼저 코퍼스를 넣으세요.")
    idx = np.array(keep)
    labels = np.array([papers[i].categories[0] for i in idx])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(idx))
    # shortcut: 시험 표본을 test_n으로 자른다(전수면 2000×38900 행렬이 메모리를 넘본다).
    # 표본을 늘리려면 --test-n을 올리고 chunk도 함께 줄일 것
    n_test = min(test_n, len(idx) // 5)
    test, train = order[:n_test], order[n_test:]
    tr_v, tr_l = vecs[idx[train]], list(labels[train])
    te_v, te_l = vecs[idx[test]], labels[test]

    counts = Counter(tr_l)
    baseline = counts.most_common(1)[0][1] / len(tr_l)  # 늘 최다 분야로 찍었을 때

    out = {"n_train": len(train), "n_test": int(n_test), "fields": list(FIELDS),
           "baseline": round(baseline, 4), "baseline_field": counts.most_common(1)[0][0],
           "seed": seed, "by_k": {}, "by_field": {}, "confusion": {}}
    for k in ks:
        pred = []
        for s in range(0, n_test, 250):  # 묶어서
            pred += [f for f, _ in knn_predict(tr_v, tr_l, te_v[s:s + 250], k=k)]
        hit = [a == b for a, b in zip(pred, te_l)]
        out["by_k"][str(k)] = round(sum(hit) / len(hit), 4)
        if k == 10:  # 화면 기본값 k=10에서만 분야별·혼동표를 남긴다
            for f in FIELDS:
                pos = [i for i, t in enumerate(te_l) if t == f]
                if pos:
                    out["by_field"][f] = {"n": len(pos),
                                          "acc": round(sum(hit[i] for i in pos) / len(pos), 4)}
            wrong = Counter((t, p) for t, p, ok in zip(te_l, pred, hit) if not ok)
            out["confusion"] = {f"{a} → {b}": n for (a, b), n in wrong.most_common(5)}
    return out


def main_knn() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-n", type=int, default=2000, help="시험 표본 수 (기본 2000)")
    ap.add_argument("--k", type=int, nargs="*", default=[5, 10, 20])
    ap.add_argument("--out", default=str(EVAL / "knn.json"))
    a = ap.parse_args()

    from .analyze import stored

    repo = SqliteRepository(os.getenv("DB_PATH", "data/papers.db"))
    cache = VectorCache(MODEL_NAME, repo)
    with run("knn_holdout"):
        papers, vecs = stored(cache)
        res = knn_holdout(papers, vecs, ks=tuple(a.k), test_n=a.test_n)
    res["stored"] = len(papers)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"저장 논문 {len(papers):,}건 중 분야 있는 논문으로 측정")
    print(f"학습 {res['n_train']:,}건 · 시험 {res['n_test']:,}건 · 분야 {len(FIELDS)}개")
    print(f"늘 최다 분야({res['baseline_field']})로 찍기 = {res['baseline']:.1%}\n")
    for k, acc in res["by_k"].items():
        print(f"  k={k:<3} 정확도 {acc:.1%}")
    print("\n분야별 (k=10)")
    for f, v in res["by_field"].items():
        print(f"  {f:<10} {v['acc']:.1%}  ({v['n']}건)")
    if res["confusion"]:
        print("\n많이 틀린 쪽")
        for key, n in res["confusion"].items():
            print(f"  {key:<24} {n}건")
    print(f"\n저장: {a.out}")


def main() -> None:
    """첫 낱말이 명령이면 그것을, 아니면 점수 내기(기본)를 돌"""
    # 윈도우 콘솔(cp949)은 보고서의 em dash를 못 찍어 끝에서 죽는다
    sys.stdout.reconfigure(errors="replace")
    cmds = {"pool": main_pool, "labels": main_labels, "score": main_score,
            "agree": main_agree, "knn": main_knn}
    name = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in cmds else "score"
    if len(sys.argv) > 1 and sys.argv[1] in cmds:
        del sys.argv[1]  # 뒤의 옵션은 각 명령이 그대로 읽는다
    cmds[name]()


if __name__ == "__main__":
    main()
