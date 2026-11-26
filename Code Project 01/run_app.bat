@echo off
title DIABETES CLINICAL DECISION SYSTEM - PROJECT 01 DEMO
echo ===============================================================================
echo     HE THONG THONG MINH HAI NHANH HO TRO QUYET DINH LAM SANG - PROJECT 01
echo ===============================================================================
echo  [1] Dang khoi dong Web Dashboard tai: http://127.0.0.1:8501 ...
echo  [2] Trinh duyet web se tu dong mo len.
echo  [3] Nhan Ctrl + C de dung Web Server.
echo ===============================================================================
pushd "%~dp0"
"C:\Users\The Hoang\AppData\Local\Programs\Python\Python313\python.exe" app.py
popd
pause
