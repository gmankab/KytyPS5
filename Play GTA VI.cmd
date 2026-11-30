@echo off
setlocal
title GTA VI - PSVI
set "game=D:\GTAVIPS5\GTAVIPS5"
set "emulator=%~dp0target\kyty-build\kyty_emulator.exe"
set "run=%~dp0data"
for /f "tokens=1 delims==" %%V in ('set KYTY_ 2^>nul') do set "%%V="
for /f "tokens=1 delims==" %%V in ('set PSVI_ 2^>nul') do set "%%V="
set "KYTY_PSVI=%~dp0target\release\psvi_ffi.dll"
set "KYTY_PSVI_MODE=observe"
set "KYTY_SAVE_DIR=%run%\saves"
if not exist "%game%\eboot.bin" (
    echo Could not find the game in "%game%".
    goto :failed
)
if not exist "%emulator%" goto :build
if not exist "%KYTY_PSVI%" goto :build
if not exist "%run%" mkdir "%run%"
pushd "%run%" || goto :failed
echo Launching GTA VI. The log is in "%run%\game.log".
"%emulator%" --game "%game%" --shader-cache > game.log 2>&1
set "result=%errorlevel%"
popd
if "%result%"=="0" exit /b 0
echo GTA VI exited with code %result%. See "%run%\game.log".
if not exist "%game%\anim.rpf" echo The game folder is missing anim.rpf.
goto :failed

:build
echo Build the emulator with scripts\build-windows.ps1 first.
:failed
pause
exit /b 1
