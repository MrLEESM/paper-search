import asyncio
import os
from pathlib import Path

import src  # noqa: F401

# 맥에 이미 받아 둔 ~/.cache/huggingface 의 bge-m3를 네트워크 확인 없이 바로 씀
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pandas as pd
import streamlit as st

from src import analyze, perf
from src.search import english_words, expand_query, split_lang
from src.search import load_model as encode_model
from src.search import rank
from src.sources import collect
from src.storage import SqliteRepository, VectorCache

st.set_page_config(page_title="맞춤형 논문 검색", layout="wide")


MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-m3")  # 벡터 캐시 구분용 이름
# 폴더에 함께 넣어 둔 모델이 있으면 그것을 씀 (윈도우 PC에서 다시 받지 않도록)
LOCAL_MODEL = Path(__file__).resolve().parent / "models" / MODEL_NAME.split("/")[-1]


@st.cache_resource
def load_model():
    return encode_model(MODEL_NAME)  # 평가 스크립트와 같은 로더를 씀


@st.cache_resource
def load_cache():
    # 논문 메타데이터·벡터 행 번호는 SQLite, 벡터는 data/cache의 파일 하나
    return VectorCache(MODEL_NAME, SqliteRepository(os.getenv("DB_PATH", "data/papers.db")))


def growth_text(g: float) -> str:
    """증감배를 사람이 읽는 말로"""
    return "신규" if g == float("inf") else ("-" if not g else f"{g:.1f}배")


def search(need: str, n: int, since: int):
    """반환: (결과 목록, 영어 검색어, 한국어 검색어, 사용한 AI 모델, 문제 메시지)"""
    try:
        with st.spinner("요청을 한국어·영어 검색어로 바꾸는 중"):
            queries, used = expand_query(need)
    except Exception:
        queries, used = [], None
    en, ko = split_lang(queries)
    if not en and english_words(need):
        en = [english_words(need)]
    if not en and not ko:
        return [], en, ko, used, "검색어를 만들지 못했습니다. .env의 AI 키를 확인하거나 요청에 영어 단어를 함께 적으세요."
    try:
        with st.spinner("arXiv·OpenAlex에서 후보 가져오는 중"):
            # 소스 요청은 전부 비동기
            papers, problems = asyncio.run(collect(en + ko, n))
    except Exception as e:
        return [], en, ko, used, f"후보 수집 실패: {e}. 잠시 뒤 다시 시도하세요."
    if problems:
        st.warning("일부 소스 실패(나머지 결과로 진행): " + " / ".join(problems))
    papers = [p for p in papers if p.year and p.year >= since]  # 날짜가 없는 논문은 제외
    if not papers:
        return [], en, ko, used, "후보가 없습니다. 요청을 조금 넓게 적어 보세요."
    with st.spinner(f"{len(papers)}건을 요청과 의미 비교 중"):
        # 의미 점수는 원래 요청(한국어·영어 혼용 가능)으로, 키워드 점수는 한국어·영어 검색어 모두로
        return rank(papers, need, " ".join(en + ko), load_model(), load_cache()), en, ko, used, None


def analyze_results(results):
    """검색 결과 -> (주제 클러스터, 인용 순위 상위 10, 논문 id -> 추정 분야)"""
    papers = [p for p, *_ in results]
    if not papers:
        return [], [], {}
    vecs = load_cache().vectors(papers, load_model())
    # 분야가 비어 있는 논문(arXiv 외)에 이웃 10개의 분야를 가중 투표로 붙임
    known = [i for i, p in enumerate(papers) if p.categories]
    blank = [i for i, p in enumerate(papers) if not p.categories]
    guessed = {}
    if known and blank:
        with perf.stage("knn", n=len(blank), k=10):
            got = analyze.knn_predict(vecs[known], [papers[i].categories[0] for i in known],
                                      vecs[blank])
        guessed = {papers[i].id: g for i, g in zip(blank, got)}
    return analyze.group(papers, vecs), analyze.rank_by_citation(papers)[:10], guessed


def show_topics(topics, show_members: int = 5) -> None:
    """주제 클러스터 표 + 클러스터마다 인용 순위 상위 논문"""
    st.dataframe(pd.DataFrame([{"주제": t.name, "논문 수": t.size, "연도": t.span,
                                "최근 3년 증감": growth_text(t.growth),
                                "응집도(Cohesion)": round(t.fit, 3),
                                "대표 논문": t.papers[0][0].title if t.papers else ""}
                               for t in topics]), hide_index=True, use_container_width=True)
    st.caption("응집도(Cohesion) = 각 논문과 클러스터 중심 벡터(Centroid)의 평균 코사인 유사도. "
               "k-means는 모든 논문을 어느 한 클러스터에 배정하므로 주제 밖 논문도 가장 가까운 "
               "Centroid로 들어간다 — 응집도가 낮을수록 주제가 섞여 있다. 아래 목록은 Centroid에 가까운 순."
               )
    for t in topics:
        with st.expander(f"{t.name} ({t.size}건)"):
            years = pd.DataFrame({"건수": t.years.values()}, index=list(t.years))
            if not years.empty:
                st.bar_chart(years)
            for p, score in t.papers[:show_members]:
                st.markdown(f"- [{p.title}]({p.url}) · {p.published}"
                            + (f" · PageRank {score:.4f}" if score else ""))


tab_search, tab_db = st.tabs(["검색", "저장된 논문 주제"])

with tab_search:
    st.title("맞춤형 논문 검색")
    need = st.text_area("어떤 논문을 찾나요? (한국어·영어 섞어서 적어도 됨)",
                        "LLM 에이전트를 노린 간접 프롬프트 인젝션을 막는 방어 기법")
    c1, c2, c3 = st.columns(3)
    n = c1.slider("검색어당 후보 수", 20, 300, 100, step=20)
    top = c2.slider("보여줄 수", 5, 50, 20)
    since = c3.number_input("이 연도 이후", 1990, 2100, 2020)

    if st.button("검색", type="primary"):
        with perf.run("search") as recs:
            results, en, ko, used, problem = search(need, n, since)
            topics, cited, guessed = analyze_results(results)
        st.caption(f"영어 검색어: {' / '.join(en) or '없음'} · 한국어 검색어: {' / '.join(ko) or '없음'} "
                   f"(변환 모델: {used or '없음'})")
        if problem:
            st.error(problem)
        rows = []
        for i, (p, final, dense, sparse) in enumerate(results[:top], 1):
            guess, conf = guessed.get(p.id, ("", 0.0))
            area = ", ".join(p.categories[:3]) or (f"{guess}(추정 {conf:.0%})" if guess else "-")
            st.markdown(f"**{i}. [{p.title}]({p.url})**  \n"
                        f"{p.published} · {p.source} · {area} · "
                        f"의미 {dense:.2f} · 키워드 {sparse:.1f}")
            with st.expander("초록"):
                st.write(p.abstract)
            rows.append({"순위": i, "제목": p.title, "날짜": p.published, "출처": p.source,
                         "분야": area,
                         "의미": round(dense, 3), "키워드": round(sparse, 2), "링크": p.url})
        if rows:
            st.download_button("결과 CSV 저장",
                               pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                               "papers.csv", "text/csv")
        if topics:
            st.subheader("이 결과의 주제 클러스터 (k-means)")
            show_topics(topics)
        if cited and cited[0][1]:
            st.subheader("인용 순위 상위 (PageRank)")
            st.caption("후보들 사이의 인용 관계만으로 계산. 인용 정보는 OpenAlex 논문에만 있다.")
            st.dataframe(pd.DataFrame([{"논문": p.title, "점수": round(s, 5), "날짜": p.published}
                                       for p, s in cited]), hide_index=True,
                         use_container_width=True)
        elif results:
            st.caption("PageRank: 후보들 사이에 인용 관계가 없어 생략했습니다(arXiv만 들어온 경우).")
        with st.expander("이번 검색의 단계별 처리 시간", expanded=False):
            st.dataframe(pd.DataFrame([{"단계": r["stage"], "초": r["sec"], "건수": r.get("n"),
                                        "성공": r["ok"]} for r in recs]), hide_index=True)

    with st.expander("누적 성능 통계 (모든 검색)"):
        st.caption(f"저장된 논문 벡터: {len(load_cache()):,}건 (한 번 가져온 논문은 다시 인코딩하지 않음)")
        stats = perf.summarize()
        if stats:
            st.dataframe(pd.DataFrame(stats), hide_index=True)
            st.caption("share_pct = 모든 검색을 합한 시간 중 그 단계가 차지한 비율. 비중이 큰 단계가 병목.")
        else:
            st.write("아직 기록이 없습니다.")

with tab_db:
    st.title("저장된 논문 주제")
    st.caption("지금까지 검색으로 모아 둔 논문을 벡터만으로 묶어 본다 — 새로 가져오거나 "
               "인코딩하지 않으므로 몇 초 안에 끝난다.")
    cache = load_cache()
    st.metric("저장된 논문(벡터 있음)", f"{len(cache):,}건")
    k = st.slider("클러스터 수 (k)", 3, 20, 8)
    if st.button("주제 클러스터링"):
        with perf.run("browse"):
            papers, vecs = analyze.stored(cache)
            if not papers:
                st.info("아직 저장된 논문이 없습니다. 먼저 검색을 한 번 해 보세요.")
            else:
                show_topics(analyze.group(papers, vecs, k=k), show_members=10)
