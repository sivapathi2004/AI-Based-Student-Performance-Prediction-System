@echo off
call venv\Scripts\activate.bat
python database_setup.py
python app.py
