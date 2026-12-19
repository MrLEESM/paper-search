"""프로그램 전체가 쓰는 데이터 구조와 사용자 정의 예외"""
from dataclasses import dataclass, field


@dataclass
class Paper:
    id: str
    title: str
    abstract: str
    published: str
    url: str
    categories: list[str] = field(default_factory=list)
    doi: str = ""  # 소스가 달라도 같은 논문인지 판단하는 기준 (arXiv는 10.48550…
    source: str = ""  # arxiv / openalex / kci
    # 이 논문이 인용한 논문들의 id
    refs: list[str] = field(default_factory=list)

    @property
    def year(self) -> int | None:
        """출판 연도"""
        head = self.published[:4]
        return int(head) if head.isdigit() else None

    @property
    def text(self) -> str:
        """인코딩·BM25에 쓰는 문자열"""
        return f"{self.title}. {self.abstract}"


class SearchError(Exception):
    """이 프로그램이 내는 모든 오류의 부모"""


class SourceError(SearchError):
    """논문 DB 요청 실패"""


class RateLimited(SourceError):
    """요청 한도 초과(HTTP 429)"""

    def __init__(self, message: str, retry_after: float = 0):
        super().__init__(message)
        self.retry_after = retry_after


class NoModelAvailable(SearchError):
    """AI 모델 체인이 모두 실패"""
