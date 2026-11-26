@echo off
title DIABETES CLINICAL DECISION SYSTEM - STREAMLIT EDITION
echo ===============================================================================
echo     KHOI DONG STREAMLIT DASHBOARD - PROJECT 01
echo ===============================================================================
pushd "%~dp0"
"C:\Users\The Hoang\AppData\Local\Programs\Python\Python313\python.exe" -m streamlit run app_streamlit.py
popd
pause
