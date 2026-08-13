@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo ==========================================
echo  RoadSceneAgent LLM One-Click Demo
echo ==========================================
echo.
echo Please enter a scenario description when prompted.
echo The generated visualization will open automatically if the run succeeds.
echo.

"C:\Users\HP\.conda\envs\roadsceneagent\python.exe" -m roadscene_agent.pipeline.interactive_cli ^
  --provider deepseek ^
  --model deepseek-v4-pro ^
  --stream-llm ^
  --timeout-s 120

echo.
echo Demo finished. Press any key to close this window.
pause >nul
