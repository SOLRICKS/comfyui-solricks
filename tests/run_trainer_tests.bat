@echo off
call "%~dp0_run_tests.bat" trainers %*
exit /b %ERRORLEVEL%
