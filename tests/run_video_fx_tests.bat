@echo off
call "%~dp0_run_tests.bat" video_fx %*
exit /b %ERRORLEVEL%
