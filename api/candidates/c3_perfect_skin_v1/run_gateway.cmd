@echo off
setlocal
cd /d "%~dp0..\..\.."
if exist ".env.c3_perfect_skin_v1" (
  ".cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe" -u api\candidates\c3_perfect_skin_v1\server.py --env-file .env.c3_perfect_skin_v1
) else (
  ".cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe" -u api\candidates\c3_perfect_skin_v1\server.py
)
