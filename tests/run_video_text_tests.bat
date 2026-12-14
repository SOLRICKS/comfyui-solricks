@echo off
call "%~dp0_run_tests.bat" video_text %*
exit /b %ERRORLEVEL%
