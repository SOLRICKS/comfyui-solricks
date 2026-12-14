@echo off
call "%~dp0_run_tests.bat" truehdr %*
exit /b %ERRORLEVEL%
