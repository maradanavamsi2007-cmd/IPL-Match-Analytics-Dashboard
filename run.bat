@echo off
title IPL Match Analytics Dashboard
cd /d "%~dp0"
echo Starting IPL Match Analytics Dashboard...
echo URL: http://localhost:8501
python -m streamlit run app.py --server.port 8501 --server.headless false
pause

