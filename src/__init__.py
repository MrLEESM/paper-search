"""맞춤형 논문 검색·분류 시스템"""
import os
from pathlib import Path

# .env의 API 키를 모든 진입점(화면·스크립트·평가)에서 같은 방식으로 읽음
_env = Path(__file__).resolve().parent.parent / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        _k, _sep, _v = _line.partition("=")
        if _sep and not _k.strip().startswith("#"):
            os.environ.setdefault(_k.strip(), _v.strip().strip("'\""))

# 윈도우 인증서 저장소에 중간 인증서가 없어 arXiv 등 HTTPS 요청이 막히는 경우가 있음
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ModuleNotFoundError:  # 인증서 묶음이 없으면 운영체제 저장소를 그대로 씀
    pass
