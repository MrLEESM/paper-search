# 맞춤형 논문 검색·분류 시스템

한국어나 영어 한 문장으로 의미가 맞는 논문을 찾습니다. 낱말이 그대로 겹쳐야 찾을 수 있는 키워드 검색의 한계를 보완합니다.

- 검색: BM25(키워드)와 Dense(문장 임베딩)를 RRF로 합친 Hybrid 검색
- 평가: 검색 지표와 통계 검정(`src/evaluate.py`, `src/measure.py`)
- UI: Streamlit(`app.py`)

## 화면
| 검색 결과 | 주제 클러스터 (논문 50,295건) |
|---|---|
| ![검색](docs/images/search.jpg) | ![클러스터](docs/images/clusters.jpg) |

## 실행
```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q    # 83 passed
```

## 구조
| 파일 | 역할 |
|---|---|
| `src/sources.py`, `src/corpus.py` | 논문 수집, 말뭉치 구성 |
| `src/search.py` | BM25, Dense, Hybrid 검색 |
| `src/evaluate.py`, `src/measure.py`, `src/analyze.py` | 평가와 분석 |
| `src/storage.py` | 저장 |
| `src/test_all.py` | 테스트 |

2026-2 고급파이썬프로그래밍 기말 프로젝트입니다. 데모 영상: https://youtube.com/shorts/G2SDxrNYfMI
