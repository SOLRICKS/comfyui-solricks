@echo off
call "%~dp0_run_tests.bat" minimax_h3 %*
exit /b %ERRORLEVEL%
