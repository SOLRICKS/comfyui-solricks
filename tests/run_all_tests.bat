@echo off
call "%~dp0_run_tests.bat" all %*
exit /b %ERRORLEVEL%
