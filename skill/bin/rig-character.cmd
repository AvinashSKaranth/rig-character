@echo off
setlocal
set "DIR=%~dp0"
set "ROOT=%DIR%..\.."

if defined RIG_CHARACTER if exist "%RIG_CHARACTER%" (
  "%RIG_CHARACTER%" %*
  exit /b %ERRORLEVEL%
)

if exist "%DIR%rig-character-windows-x86_64.exe" (
  "%DIR%rig-character-windows-x86_64.exe" %*
  exit /b %ERRORLEVEL%
)

if exist "%ROOT%\rigcli\target\release\rig-character.exe" (
  "%ROOT%\rigcli\target\release\rig-character.exe" %*
  exit /b %ERRORLEVEL%
)

where cargo >nul 2>nul
if %ERRORLEVEL%==0 (
  echo Building rig-character from %ROOT%\rigcli ... 1>&2
  pushd "%ROOT%\rigcli"
  cargo build --release
  popd
  if exist "%ROOT%\rigcli\target\release\rig-character.exe" (
    "%ROOT%\rigcli\target\release\rig-character.exe" %*
    exit /b %ERRORLEVEL%
  )
)

echo error: no rig-character binary found in %DIR% and cargo build failed 1>&2
exit /b 1
