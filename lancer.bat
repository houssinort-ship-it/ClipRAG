@echo off
chcp 65001 >nul
title ClipRAG - atelier ESSAT Gabes
cd /d "%~dp0"

echo ============================================
echo  ClipRAG : retrouve l'instant exact
echo  Pose une question, saute au bon moment.
echo ============================================
echo.

where uv >nul 2>nul
if errorlevel 1 (
    echo ERREUR : "uv" est introuvable dans le PATH.
    echo Installer uv : https://docs.astral.sh/uv/
    pause
    exit /b 1
)

echo Ouverture du navigateur sur http://localhost:8501 ...
uv run streamlit run app.py

echo.
echo Le serveur ClipRAG s'est arrete.
pause
