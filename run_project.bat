@echo off
echo Starting 4th Year Final Project...
echo make sure you have python installed and added to PATH
echo Installing/Verifying dependencies...
pip install -r requirements.txt
echo.
echo Starting Flask Server...
echo Please wait for the message: "Running on http://127.0.0.1:5001"
echo.
python app.py
echo.
echo Server stopped.
pause
