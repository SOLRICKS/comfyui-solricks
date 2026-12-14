@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "SUITE=%~1"
set "TEST_PYTHON="
set "PYTHON_ARGS=-X utf8"
if not "%~2"=="" set "TEST_PYTHON=%~f2"

pushd "%~dp0.." || exit /b 1
if defined TEST_PYTHON goto check_python
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "TEST_PYTHON=%VIRTUAL_ENV%\Scripts\python.exe"
if not defined TEST_PYTHON if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "TEST_PYTHON=%CONDA_PREFIX%\python.exe"
if not defined TEST_PYTHON if exist "..\..\..\python_embeded\python.exe" set "TEST_PYTHON=..\..\..\python_embeded\python.exe"
if not defined TEST_PYTHON if exist "..\..\..\python_embedded\python.exe" set "TEST_PYTHON=..\..\..\python_embedded\python.exe"
if not defined TEST_PYTHON if exist "..\..\.venv\Scripts\python.exe" set "TEST_PYTHON=..\..\.venv\Scripts\python.exe"
if not defined TEST_PYTHON if exist "..\..\venv\Scripts\python.exe" set "TEST_PYTHON=..\..\venv\Scripts\python.exe"
if not defined TEST_PYTHON if exist ".venv\Scripts\python.exe" set "TEST_PYTHON=.venv\Scripts\python.exe"
if not defined TEST_PYTHON if exist "venv\Scripts\python.exe" set "TEST_PYTHON=venv\Scripts\python.exe"
if not defined TEST_PYTHON for /f "delims=" %%P in ('where.exe python.exe 2^>nul') do if not defined TEST_PYTHON set "TEST_PYTHON=%%P"
if defined TEST_PYTHON goto check_python
for /f "delims=" %%P in ('where.exe py.exe 2^>nul') do if not defined TEST_PYTHON set "TEST_PYTHON=%%P"
if not defined TEST_PYTHON goto missing_python
set "PYTHON_ARGS=-3 -X utf8"

:check_python
if not exist "%TEST_PYTHON%" goto missing_python
"%TEST_PYTHON%" %PYTHON_ARGS% -c "import sys; assert sys.version_info >= (3, 10), 'Python 3.10 or newer is required'; import torch; print('Python:', sys.executable); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
if errorlevel 1 goto invalid_python

if /i "%SUITE%"=="all" goto all
call :run_suite "%SUITE%"
set "RESULT=%ERRORLEVEL%"
goto finish

:all
for %%S in (gpu_optimizer minimax_h3 taa_dlaa trainers truehdr video_text video_fx smoke) do (
    call :run_suite "%%S"
    if errorlevel 1 goto failed
)
where.exe node.exe >nul 2>nul
if errorlevel 1 goto no_node
echo.
echo Running SOLRICKS GPU Optimizer JavaScript tests...
node --test "tests\gpu_optimizer\test_gpu_optimizer_ui.mjs"
set "RESULT=%ERRORLEVEL%"
goto finish

:no_node
echo [SKIP] JavaScript tests require Node.js on PATH.
set "RESULT=0"
goto finish

:run_suite
set "GROUP=%~1"
set "TEST_DIR="
set "TEST_PATTERN="
set "TEST_FILE="
if /i "%GROUP%"=="gpu_optimizer" (
    set "TEST_DIR=tests/gpu_optimizer"
    set "TEST_PATTERN=test_gpu_optimizer_*.py"
    set "TEST_FILE=tests\gpu_optimizer\test_gpu_optimizer_autotune_cache.py"
)
if /i "%GROUP%"=="minimax_h3" (
    set "TEST_DIR=tests/minimax_h3"
    set "TEST_PATTERN=test_h3*.py"
    set "TEST_FILE=tests\minimax_h3\test_h3_memory_recovery.py"
)
if /i "%GROUP%"=="taa_dlaa" (
    set "TEST_DIR=tests/taa_dlaa"
    set "TEST_PATTERN=test_video_taadlaa.py"
    set "TEST_FILE=tests\taa_dlaa\test_video_taadlaa.py"
)
if /i "%GROUP%"=="trainers" (
    set "TEST_DIR=tests"
    set "TEST_PATTERN=test_trainers.py"
    set "TEST_FILE=tests\test_trainers.py"
)
if /i "%GROUP%"=="truehdr" (
    set "TEST_DIR=tests/truehdr"
    set "TEST_PATTERN=test_*.py"
    set "TEST_FILE=tests\truehdr\test_truehdr.py"
    if not exist "tests\truehdr\test_hdr10.py" goto missing_tests
    if not exist "tests\truehdr\test_hdr_metadata.py" goto missing_tests
)
if /i "%GROUP%"=="video_fx" goto video_fx
if /i "%GROUP%"=="video_text" goto video_text
if /i "%GROUP%"=="smoke" goto smoke
if not defined TEST_DIR (
    echo [ERROR] Unknown test suite: %GROUP% 1>&2
    exit /b 1
)
if not exist "%TEST_FILE%" goto missing_tests
echo.
echo Running SOLRICKS %GROUP% regression tests...
"%TEST_PYTHON%" %PYTHON_ARGS% -m unittest discover -s "%TEST_DIR%" -t . -p "%TEST_PATTERN%" -v
exit /b %ERRORLEVEL%

:video_fx
if not exist "tests\test_video_cinematic_fx.py" goto missing_tests
if not exist "tests\test_video_detail_refiner.py" goto missing_tests
echo.
echo Running SOLRICKS Video FX regression tests...
"%TEST_PYTHON%" %PYTHON_ARGS% -m unittest discover -s tests -t . -p "test_video_[cd]*.py" -v
exit /b %ERRORLEVEL%

:video_text
if not exist "tests\test_video_text.py" goto missing_tests
echo.
echo Running SOLRICKS Video Text Tracking regression tests...
"%TEST_PYTHON%" %PYTHON_ARGS% -m pytest "tests\test_video_text.py" -q
exit /b %ERRORLEVEL%

:smoke
if not exist "tests\smoke_test.py" goto missing_tests
echo.
echo Running SOLRICKS smoke test...
"%TEST_PYTHON%" %PYTHON_ARGS% "tests\smoke_test.py"
exit /b %ERRORLEVEL%

:missing_tests
echo [ERROR] Test files not found. Keep the scripts in the tests directory. 1>&2
exit /b 1

:missing_python
echo [ERROR] Python executable not found. 1>&2
goto environment_help

:invalid_python
echo [ERROR] The selected Python environment could not load PyTorch or is unsupported. 1>&2

:environment_help
echo Activate the ComfyUI Python environment or pass its Python executable as the first argument. 1>&2
set "RESULT=1"
goto finish

:failed
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="0" set "RESULT=1"

:finish
popd
endlocal & exit /b %RESULT%
