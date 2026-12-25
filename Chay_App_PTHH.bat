@echo off
setlocal
chcp 65001 >nul
title Nhan dien Phuong trinh Hoa hoc (PTHH)

set "ROOT_DIR=%~dp0"
set "APP_DIR=%ROOT_DIR%pthh"
set "VENV_DIR=%ROOT_DIR%.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "SYS_PY="
set "SYS_PY_ARGS="

if not exist "%APP_DIR%\chay_giao_dien.py" (
    echo [LOI] Khong tim thay file "%APP_DIR%\chay_giao_dien.py".
    pause
    exit /b 1
)

:check_venv
if not exist "%VENV_PY%" goto find_python
"%VENV_PY%" -c "import os, sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12); assert os.path.normcase(os.path.realpath(sys.prefix)) == os.path.normcase(os.path.realpath(r'%VENV_DIR%'))" >nul 2>nul
if errorlevel 1 goto recreate_venv
"%VENV_PY%" -m pip --version >nul 2>nul
if errorlevel 1 goto recreate_venv
goto check_deps

:recreate_venv
echo [1/3] Phat hien .venv bi loi, sai phien ban Python (can 3.10-3.12), hoac copy tu may khac. Dang xoa va tao lai...
rmdir /s /q "%VENV_DIR%"
if exist "%VENV_DIR%" (
    echo [LOI] Khong xoa duoc thu muc "%VENV_DIR%". Hay dong cac cua so dang dung .venv va thu lai.
    pause
    exit /b 1
)

:find_python
echo [1/3] Chua co moi truong ao hop le. Dang tim Python 3.10-3.12...
call :try_py "py" "-3.11"
if defined SYS_PY goto create_venv
call :try_py "py" "-3.12"
if defined SYS_PY goto create_venv
call :try_py "py" "-3.10"
if defined SYS_PY goto create_venv
call :try_py "python" ""
if defined SYS_PY goto create_venv
call :try_py "%LocalAppData%\Programs\Python\Python311\python.exe" ""
if defined SYS_PY goto create_venv
call :try_py "%LocalAppData%\Programs\Python\Python312\python.exe" ""
if defined SYS_PY goto create_venv
call :try_py "%LocalAppData%\Programs\Python\Python310\python.exe" ""
if defined SYS_PY goto create_venv
call :try_py "C:\Python311\python.exe" ""
if defined SYS_PY goto create_venv
call :try_py "C:\Python312\python.exe" ""
if defined SYS_PY goto create_venv
call :try_py "C:\Program Files\Python311\python.exe" ""
if defined SYS_PY goto create_venv
call :try_py "C:\Program Files\Python\Python312\python.exe" ""
if defined SYS_PY goto create_venv

:install_python
echo [1/3] May chua cai Python 3.10-3.12. Dang tu dong tai va cai Python 3.11.9 (khong can quyen Admin)...
set "PY_INSTALLER=%TEMP%\python-3.11.9-amd64.exe"
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' -OutFile '%PY_INSTALLER%' } catch { exit 1 }"
if errorlevel 1 (
    echo [LOI] Khong tai duoc bo cai Python 3.11.9. Kiem tra ket noi mang hoac cai thu cong Python 3.11.
    pause
    exit /b 1
)
"%PY_INSTALLER%" /quiet InstallAllUsers=0 PrependPath=0 Include_test=0 Include_pip=1
set "INSTALL_ERR=%errorlevel%"
if exist "%PY_INSTALLER%" del /f /q "%PY_INSTALLER%" >nul 2>nul
if not "%INSTALL_ERR%"=="0" (
    echo [LOI] Cai dat Python 3.11.9 that bai ^(ma loi %INSTALL_ERR%^). Vui long cai thu cong Python 3.11 va tick "Add Python to PATH".
    pause
    exit /b 1
)
call :try_py "%LocalAppData%\Programs\Python\Python311\python.exe" ""
if not defined SYS_PY (
    echo [LOI] Khong tim thay Python sau khi cai dat. Vui long kiem tra mang hoac cai thu cong Python 3.11.
    pause
    exit /b 1
)

:create_venv
echo [1/3] Dang tao moi truong ao tai "%VENV_DIR%" bang "%SYS_PY%" %SYS_PY_ARGS%...
"%SYS_PY%" %SYS_PY_ARGS% -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo [LOI] Khong tao duoc moi truong ao .venv.
    pause
    exit /b 1
)

:check_deps
echo [2/3] Dang kiem tra thu vien...
"%VENV_PY%" -c "import flask, cv2, numpy, PIL, matplotlib, requests, rapidocr_onnxruntime, rapid_latex_ocr, transformers, sentencepiece, torch" >nul 2>nul
if not errorlevel 1 goto run_app

echo [2/3] Dang cai dat cac thu vien thieu tu requirements.txt...
"%VENV_PY%" -m pip install --upgrade pip >nul 2>nul
"%VENV_PY%" -m pip install -r "%APP_DIR%\requirements.txt"
if errorlevel 1 (
    echo [LOI] Cai dat thu vien that bai. Kiem tra ket noi mang va thu lai.
    pause
    exit /b 1
)

:run_app
echo [3/3] Dang khoi dong may chu web tai http://127.0.0.1:5000 ...
echo (Trinh duyet se tu mo sau vai giay. Giu cua so nay mo khi dang su dung app.)
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 60;$i++){try{$r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:5000/thong_tin' -TimeoutSec 2;if($r.StatusCode -eq 200){Start-Process 'http://127.0.0.1:5000';break}}catch{};Start-Sleep -Milliseconds 500}"

cd /d "%APP_DIR%"
"%VENV_PY%" chay_giao_dien.py
if errorlevel 1 (
    echo.
    echo [LOI] Ung dung da dung dot ngot.
    pause
    exit /b 1
)
exit /b 0

:try_py
set "CAND_EXE=%~1"
set "CAND_ARG=%~2"
if "%CAND_ARG%"=="" (
    "%CAND_EXE%" -c "import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12)" >nul 2>nul
) else (
    "%CAND_EXE%" %CAND_ARG% -c "import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12)" >nul 2>nul
)
if not errorlevel 1 (
    set "SYS_PY=%CAND_EXE%"
    set "SYS_PY_ARGS=%CAND_ARG%"
)
exit /b 0
