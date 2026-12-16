@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
title Case 2-5 placement + routing + fix4

rem ===========================================================================
rem  Case 2-5: 배치 -> 라우팅 -> 지표 계산 (runs\<TAG>\case{c}_seed{s}) 후
rem  미연결이 남은 실행에만 100% 연결 후처리(fix4) -> postprocess\fix4_out\<TAG>\case{c}_seed{s}
rem  TAG, SEEDS 값만 바꿔서 쓰세요. 이미 성공한 실행은 건너뜁니다.
rem ===========================================================================
set "TAG=new_run"
set "SEEDS=1"

echo Finding conda environment...
set "CONDA=%USERPROFILE%\anaconda3"
set "ENVNAME="
for %%E in ("%CONDA%\envs\ogc2025" "%CONDA%") do (
  if not defined ENVNAME (
    if exist "%%~E\python.exe" (
      call "%CONDA%\Scripts\activate.bat" "%%~E" >nul 2>&1
      python -c "import numba, gurobipy, sklearn, pandas, matplotlib.pyplot, scipy" >nul 2>&1 && set "ENVNAME=%%~E"
    )
  )
)
if not defined ENVNAME (
  echo [ERROR] numba, gurobipy, sklearn, pandas, matplotlib, scipy 가 있는 conda 환경을 찾지 못했습니다.
  pause
  exit /b 1
)
call "%CONDA%\Scripts\activate.bat" "%ENVNAME%"
echo env: %ENVNAME%

python run_experiments.py --profile thesis --skip-existing --timeout-hours 6 --cases 2 3 4 5 --seeds %SEEDS% --tag %TAG%
cd postprocess
python run_fix_set.py fix4_out 4 "%TAG%/case*"
cd ..
echo Done. 결과: runs\%TAG%\ (후처리 전), postprocess\fix4_out\%TAG%\ (후처리 후)
pause