@echo off
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m streamlit run streamlit_app/app.py --server.address=127.0.0.1 --server.port=8556 --browser.gatherUsageStats=false
) else (
  python -m streamlit run streamlit_app/app.py --server.address=127.0.0.1 --server.port=8556 --browser.gatherUsageStats=false
)
