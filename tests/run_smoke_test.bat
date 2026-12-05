@echo off
pushd "%~dp0.." || exit /b 1
"..\..\..\python_embeded\python.exe" "tests\smoke_test.py"
popd
pause