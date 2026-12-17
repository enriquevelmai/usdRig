@echo off
rem Headless end-to-end test of proxy avars in the viewer
rem (tests\testUsdviewProxyAvars.py) on tests\fixtures\proxy_avars.usda.
rem The Windows twin of run_testusdview_proxy_avars.sh.
rem
rem Usage: run_testusdview_proxy_avars.bat [rendererDisplayName]  (e.g. Embree)
call "%~dp0..\_vcvars.bat"
call "%~dp0..\_env.bat"
call "%~dp0..\_require_python.bat"
if errorlevel 1 exit /b 1
if exist "%_RIGEXEC_BUILD%\CMakeCache.txt" (
    cmake --build "%_RIGEXEC_BUILD%" >nul
    if errorlevel 1 exit /b 1
)
set RENDERER_ARG=
if not "%~1"=="" set RENDERER_ARG=--renderer %~1
"%PY%" "%USD%\bin\testusdview" --testScript "%RIG%\tests\testUsdviewProxyAvars.py" %RENDERER_ARG% "%RIG%\tests\fixtures\proxy_avars.usda"
exit /b %errorlevel%
