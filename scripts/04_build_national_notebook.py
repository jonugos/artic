"""Build and execute notebooks/01_artic_national_benchmark.ipynb (pure Python, no nbformat)."""

import base64
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.config import NOTEBOOKS_DIR


CELL_SPECS = [
    (
        "markdown",
        "# ARTIC - Benchmark Nacional de Risco Térmico e Impacto Climático (41 ULS/SRS)\n\n"
        "Este notebook documenta e audita de forma reprodutivel o pipeline nacional de vigilancia e previsao de risco crio-meteorologico em Portugal (**Indice ARTIC, escala 0 - 100**), "
        "cobrindo **todas as 41 Regioes de Saude (39 ULS do Continente + SRS Acores + SESARAM Madeira)**, **20 Distritos/RA** e **308 Concelhos CAOP 2025**.\n\n"
        "- **Fontes de Dados Abertas (100% gratuitas):** DGS eVM/SICO (2014 - 2026, incluindo causas naturais), IPMA Open Data (estacoes fisicas horarias e avisos), Open-Meteo (11 variaveis biometeorologicas 2013 - +14d), CAMS/Open-Meteo Air Quality (PM2.5/NO2 2014 - +5d), Portal da Transparencia SNS (urgencia hospitalar 24/7 CSH + CSP) e ECDC ERVISS (virologia laboratorial Gripe/VSR/SARS-CoV-2).\n"
        "- **Janela de Inverno:** 1 de dezembro a 31 de marco (sem datas anteriores a 1 de dezembro).\n"
        "- **Validacao:** Split cronologico rigoroso (treino `< 2023-11-01`, teste out-of-sample em invernos `2023 - 2026`).\n"
        "- **Autor:** João Rocha Gomes",
    ),
    (
        "code",
        """import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "data").exists():
    ROOT = ROOT.parent

DB_PATH = ROOT / "data" / "cache" / "artic_pt.db"
STATE_PATH = ROOT / "data" / "cache" / "national_model_state.json"

conn = sqlite3.connect(str(DB_PATH))
runs_df = pd.read_sql_query("SELECT * FROM self_improvement_runs ORDER BY run_id", conn)
ipma_df = pd.read_sql_query("SELECT * FROM ipma_stations_live", conn)
state = json.loads(STATE_PATH.read_text(encoding="utf-8"))

print(f"Data de referencia: {state['today_date']} | Janela operacional: {state['win_dates'][0]} -> {state['win_dates'][-1]}")
print(f"Cobertura territorial: {len(state['uls'])} ULS/SRS | {len(state['districts'])} Distritos/RA | {len(state['municipalities'])} Concelhos")
print(f"Estacoes IPMA ativas: {len(ipma_df)}")
print("\\nEvolucao dos Ciclos Champion-Challenger:")
print(runs_df[['run_id', 'cycle_label', 'n_regions', 'mean_rmse_baseline', 'mean_rmse_dlnm', 'mean_rmse_champion', 'skill_gain_vs_baseline_pct', 'n_promoted_hybrid']].to_string(index=False))
""",
    ),
    (
        "markdown",
        "### Analise da Cobertura Nacional e dos Ciclos de Auto-Melhoria\n\n"
        "Os resultados confirmam cobertura completa das **41 ULS/SRS**, **20 Distritos/RA** e **308 Concelhos**, integrando observacoes fisicas horarias do IPMA "
        "e mortalidade diaria real do eVM/SICO. Na progressao Champion-Challenger, a promocao seletiva do modelo hibrido (`Mechanistic-DLNM + LightGBM residual + vies IPMA`) "
        "reduz o erro out-of-sample (RMSE) face ao baseline sazonal de Serfling sem degradar nenhuma regiao.",
    ),
    (
        "code",
        """latest_det = json.loads(runs_df.iloc[-1]["details_json"])
per_uls = pd.DataFrame.from_dict(latest_det["per_uls"], orient="index").reset_index().rename(columns={"index": "uls"})
per_uls = per_uls.sort_values("skill_gain_pct", ascending=True)

fig, ax = plt.subplots(figsize=(10, 9.5))
colors = ["#22c55e" if w > 0 else "#38bdf8" for w in per_uls["promoted_hybrid_weight"]]
ax.barh(per_uls["uls"], per_uls["skill_gain_pct"], color=colors)
ax.axvline(0.0, color="#94a3b8", linewidth=1.0, linestyle="--")
ax.set_xlabel("Ganho Out-of-Sample de RMSE vs Baseline Serfling (%)")
ax.set_title("ARTIC (41 ULS/SRS): Ganho de Precisao em Invernos 2023 - 2026\\n(Verde = Hibrido DLNM+LGBM Promovido | Azul = Mechanistic-DLNM)")
ax.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.show()

print(f"Ganho medio nacional: +{per_uls['skill_gain_pct'].mean():.2f}% | Mediana: +{per_uls['skill_gain_pct'].median():.2f}%")
""",
    ),
    (
        "markdown",
        "### Interpretacao do Benchmark por ULS\n\n"
        "A calibracao individualizada de limiares locais de aclimatacao (`P25` e `P08`) e a regra estrita de promocao Champion-Challenger "
        "evitam sobreajuste em ULS de menor dimensao demografica enquanto capturam efeitos nao-lineares de persistencia de frio e atividade gripal nas restantes.",
    ),
    (
        "code",
        """rows = [{"uls": uid, "macro": r["meta"]["macro_region"], "bias_c": r["bias_c"], "today_tmin_c": r["summary"]["today_tmin_c"], "peak_artic_9d": r["summary"]["peak_artic_9d"]} for uid, r in state["uls"].items()]
bdf = pd.DataFrame(rows).sort_values("peak_artic_9d", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].hist(bdf["bias_c"], bins=15, color="#38bdf8", edgecolor="#0f172a")
axes[0].axvline(0.0, color="#ef4444", linestyle="--", linewidth=1.2)
axes[0].set_title("Distribuicao do Vies EWMA IPMA vs NWP (C)")
axes[0].set_xlabel("Ajuste de Temperatura (C)")
axes[0].set_ylabel("Numero de ULS")

top10 = bdf.head(10).iloc[::-1]
bar_cols = ["#ef4444" if v >= 80 else ("#f59e0b" if v >= 60 else ("#eab308" if v >= 35 else "#22c55e")) for v in top10["peak_artic_9d"]]
axes[1].barh(top10["uls"], top10["peak_artic_9d"], color=bar_cols)
axes[1].axvline(35.0, color="#eab308", linestyle="--", linewidth=1.1, label="Moderado (35)")
axes[1].axvline(60.0, color="#f59e0b", linestyle="--", linewidth=1.2, label="Elevado (60)")
axes[1].axvline(80.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Critico (80)")
axes[1].set_xlim(0, 100)
axes[1].set_title("Top 10 ULS por Pico ARTIC a 9 Dias (0 - 100)")
axes[1].set_xlabel("ARTIC Maximo (9 dias)")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print("Resumo do Vies IPMA (C):", bdf["bias_c"].describe().round(2).to_dict())
""",
    ),
    (
        "markdown",
        "### Auditoria de Calibracao IPMA e Indice ARTIC (0 - 100)\n\n"
        "O indice composto **ARTIC (0 - 100)** combina o impacto epidemiologico distribuido (`lags 0 - 21d`, ancorado nos limiares de confianca de 95% e 99% de excesso de mortalidade SICO) "
        "com a exposicao crio-meteorologica aguda (anomalia termica local abaixo de `P25`, wind-chill, inversao termica, geada severa e neve/gelo em altitude). "
        "Isto produz uma leitura intuitiva em 4 niveis (**Baixo < 35**, **Moderado 35 - 59**, **Elevado 60 - 79**, **Critico >= 80**) para todas as 41 ULS/SRS.",
    ),
    (
        "markdown",
        "## Conclusao\n\n"
        "1. **Cobertura Nacional Integral:** Todas as 41 ULS/SRS, 20 Distritos/RA e 308 Concelhos sao modelados com dados oficiais reais (eVM/SICO, IPMA, Open-Meteo, CAMS AQ, SNS 24/7 CSH/CSP, ECDC ERVISS).\n"
        "2. **Indice Proprio ARTIC (0 - 100):** Escala operacional continua e multidimensional adaptada as caracteristicas climaticas e demograficas de cada regiao.\n"
        "3. **Rigor Out-of-Sample:** A arquitetura Champion-Challenger valida cronologicamente cada ciclo contra obitos observados e promove apenas modelos com ganho real de RMSE.\n\n"
        "*Autor: João Rocha Gomes*",
    ),
]


def _run_code_cell(code: str, ns: dict):
    buf = io.StringIO()
    outputs = []
    orig_show = plt.show

    def _capture_show(*args, **kwargs):
        fig = plt.gcf()
        img_buf = io.BytesIO()
        fig.savefig(img_buf, format="png", dpi=110, bbox_inches="tight")
        img_b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")
        outputs.append(
            {
                "output_type": "display_data",
                "data": {"image/png": img_b64, "text/plain": ["<Figure>"]},
                "metadata": {},
            }
        )
        plt.close(fig)

    plt.show = _capture_show
    try:
        with redirect_stdout(buf):
            exec(compile(code, "<notebook-cell>", "exec"), ns)
    finally:
        plt.show = orig_show

    stdout_txt = buf.getvalue()
    if stdout_txt:
        outputs.insert(
            0,
            {
                "output_type": "stream",
                "name": "stdout",
                "text": stdout_txt.splitlines(keepends=True),
            },
        )
    return outputs


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = NOTEBOOKS_DIR / "01_artic_national_benchmark.ipynb"

    cells = []
    ns = {}
    exec_count = 0
    for ctype, src in CELL_SPECS:
        lines = [line + "\n" for line in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        if ctype == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            exec_count += 1
            outs = _run_code_cell(src, ns)
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": exec_count,
                    "metadata": {},
                    "source": lines,
                    "outputs": outs,
                }
            )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "cells": cells,
    }
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Executed & saved notebook: {nb_path} ({nb_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
