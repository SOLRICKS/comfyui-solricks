@echo off
call "%~dp0_run_tests.bat" smoke %*
exit /b %ERRORLEVEL%
