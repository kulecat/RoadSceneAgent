@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo ==========================================
echo  RoadSceneAgent Trajectory Video Renderer
echo ==========================================
echo.
echo Please paste the path to a generated scenario\trajectory.json file.
echo Example:
echo outputs\llm_pipeline\llm_xxxxxxxx\scenario\trajectory.json
echo.

"C:\Users\HP\.conda\envs\roadsceneagent\python.exe" -m roadscene_agent.showcase_video.render_trajectory_cli --stop-on-collision

echo.
echo Video rendering finished. Press any key to close this window.
pause >nul
