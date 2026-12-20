@echo off
setlocal
pushd "%~dp0..\..\.."
if not exist ".cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe" (
  echo Missing the project's RF-DETR Python environment.
  popd
  exit /b 1
)
echo C3 S1T1 research-only demo: http://127.0.0.1:8012
echo Press Ctrl+C here to stop this server.
".cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe" -u "api\candidates\c3_s1t1_local_demo_v1\server.py" --port 8012
set "demoExit=%ERRORLEVEL%"
popd
exit /b %demoExit%
