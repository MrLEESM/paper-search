@echo off
chcp 65001 > nul
cd /d "%~dp0"

rem  run.bat          검색 화면 열기 (처음이면 설치부터)
rem  run.bat test     테스트
rem  run.bat perf     누적 성능 통계
rem  run.bat setup    설치만 다시

if not exist .venv\Scripts\python.exe goto setup
if /i "%~1"=="setup" goto setup
goto run

:setup
echo [1/3] 가상환경 만들기 (.venv)
if not exist .venv\Scripts\python.exe (
  where py > nul 2>&1 && (py -3.12 -m venv .venv || py -3 -m venv .venv) || python -m venv .venv
)
if not exist .venv\Scripts\python.exe (
  echo Python이 없습니다. python.org에서 3.12를 설치하고 "Add to PATH"를 켜세요.
  pause & exit /b 1
)
echo [2/3] CPU용 PyTorch 설치
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
echo [3/3] 나머지 패키지 설치
.venv\Scripts\python -m pip install -r requirements.txt
if not exist .env copy .env.example .env > nul
echo.
echo 설치 끝. .env에 API 키를 넣고 run.bat을 다시 실행하세요.
if /i "%~1"=="setup" (pause & exit /b 0)
pause

:run
if /i "%~1"=="test" (
  .venv\Scripts\python -m pytest -q
  pause & exit /b 0
)
if /i "%~1"=="perf" (
  .venv\Scripts\python -m src.perf
  pause & exit /b 0
)
.venv\Scripts\python -m streamlit run app.py
