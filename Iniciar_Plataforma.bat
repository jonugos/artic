@echo off
cd /d "%~dp0"
echo A iniciar ARTIC (ARTIC: Alerta de Risco Térmico e Impacto Climático)...
python scripts/05_serve.py --port 8769
pause
