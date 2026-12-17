@echo off
rem Headless end-to-end test of a selected control drawn while its guide is
rem hidden (tests\testUsdviewSelectedHiddenControl.py) on
rem examples\biped\Biped.usda.
rem The Windows twin of run_testusdview_selected_hidden_control.sh.
rem
rem Usage: run_testusdview_selected_hidden_control.bat [rendererDisplayName]  (e.g. Embree)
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
"%PY%" "%USD%\bin\testusdview" --testScript "%RIG%\tests\testUsdviewSelectedHiddenControl.py" %RENDERER_ARG% "%RIG%\examples\biped\Biped.usda"
exit /b %errorlevel%
