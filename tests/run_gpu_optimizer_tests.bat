@echo off
call "%~dp0_run_tests.bat" gpu_optimizer %*
exit /b %ERRORLEVEL%
