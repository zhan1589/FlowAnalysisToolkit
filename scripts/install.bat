@echo off
echo Upgrading pip and installing dependencies from requirements.txt
python -m pip install --upgrade pip
pip install -r requirements.txt
