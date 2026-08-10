@echo off
echo Starting Pothole Detection Server...
echo.

:: Start API server in new window
start "API Server" cmd /k "cd /d C:\Users\krish\Downloads\dbscan-cuda-master\dbscan-cuda-master && python api.py"

:: Wait 5 seconds for API to load
timeout /t 5 /nobreak > nul

:: Start ngrok in new window
start "Ngrok Tunnel" cmd /k "C:\ngrok\ngrok.exe http 8000"

:: Wait 3 more seconds then open ngrok dashboard
timeout /t 3 /nobreak > nul
start "" "http://localhost:4040"

echo.
echo Both windows started! Check http://localhost:4040 for your public URL.
pause
