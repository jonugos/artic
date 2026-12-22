# ARTIC: Alerta de Risco Térmico e Impacto Climático

Plataforma aberta, interativa e autocalibrada para vigilancia epidemiologica e previsao de risco de mortalidade associada ao frio e fenomenos meteorologicos adversos em **todo o territorio portugues** (**41 Regioes de Saude [39 ULS do Continente + SRS Acores + SESARAM Madeira]**, **20 Distritos/RA** e **308 Concelhos CAOP 2025**).

## Indice Proprio: `ARTIC` (Índice ARTIC - Alerta de Risco Térmico e Impacto Climático, 0 - 100)

O **ARTIC** introduz o indice composto **`ARTIC` (`0 - 100`)**, desenvolvido especificamente para vigilancia territorial equitativa em todas as 41 ULS/SRS:

1. **Impacto Epidemiologico Distribuido (DLNM, lags 0 - 21 dias):** Calibrado diariamente na mortalidade real SICO por ULS com limiares locais de aclimatacao (`P25` frio moderado e `P08` frio severo), ancorado nos limites superiores de confianca de 95% e 99% face ao baseline sazonal de Serfling.
2. **Exposicao Crio-Meteorologica Aguda:** Incorpora anomalia termica local, sensacao termica (wind-chill), precipitacao fria, inversao termica de vale, geada severa e neve/gelo em altitude, ajustados por ~200 estacoes fisicas horarias do IPMA e downscaling altimetrico (`-0.0062 C/m`).
3. **Co-Circulacao Respiratoria e Vulnerabilidade:** Integra a vigilancia diaria regional de sindrome gripal (SNS CSP + Urgencias Hospitalares) e estrutura etaria (`% >= 65 anos`).

| Nivel `ARTIC` | Escala | Cor | Orientacao Operacional |
|---|---|---|---|
| **Nivel 0 - Baixo** | `0 - 34` | Verde | Vigilancia epidemiologica e meteorologica de rotina |
| **Nivel 1 - Moderado** | `35 - 59` | Amarelo | Atencao reforcada a grupos vulneraveis e monitorizacao diaria |
| **Nivel 2 - Elevado** | `60 - 79` | Laranja | Limiar epidemiologico IC 95% - Emissao de comunicado preventivo regional |
| **Nivel 3 - Critico** | `80 - 100` | Vermelho | Limiar epidemiologico IC 99% - Ativacao de plano de contingencia de inverno |

## Fontes de Dados Abertas (100% Gratuitas, sem API Keys)

1. **DGS eVM / SICO (`evm.min-saude.pt`)**: Mortalidade diaria real por ACeS/CS (agregada nas 41 ULS/SRS), por Distrito, por Grupo Etario e semanal por Concelho (`2017 - presente`).
2. **IPMA Open Data (`api.ipma.pt/open-data/`)**: Observacoes horarias em tempo real da rede fisica nacional de estacoes meteorologicas e avisos meteorologicos oficiais por distrito.
3. **Open-Meteo (`archive-api.open-meteo.com` & `api.open-meteo.com`)**: Historico diario (`2016 - presente`) e previsao meteorologica a 14 dias em 22 ancoras sinoticas nacionais.
4. **Portal da Transparencia do SNS (`transparencia.sns.gov.pt`)**: Atividade gripal diaria nos Cuidados de Saude Primarios (`atendimentos-nos-csp-gripe`) e urgencias hospitalares (`atividade-sindrome-gripal-csh`).

## Motor Autonomo Champion-Challenger

- **Janela de Inverno:** 1 de dezembro a 31 de marco (sem datas anteriores a 1 de dezembro na linha temporal nem no historico multi-inverno).
- **Auto-Melhoria Continua:** Avalia cronologicamente fora da amostra (`2023 - 2026`) o modelo `Mechanistic-DLNM` contra um modelo `Adaptive-Hybrid (DLNM + LightGBM residual + vies EWMA IPMA)`, promovendo o hibrido apenas nas ULS onde o RMSE out-of-sample melhora efetivamente.
- **Consulta Rapida A-Z:** Todas as listas (41 ULS/SRS, Concelhos, Estacoes IPMA e Avisos IPMA) estao organizadas por ordem alfabetica portuguesa (`A-Z`).

## Execucao Rapida

```bash
# 1. Instalar dependencias
pip install -e .

# 2. Sincronizar dados reais e treinar modelos nacionais (41 ULS + 20 Distritos + 308 Concelhos)
python scripts/02_sync_and_train_national.py

# 3. Executar ciclos de auto-melhoria Champion-Challenger
python scripts/03_run_self_improvement_cycles.py

# 4. Iniciar a plataforma WebGL interativa em http://127.0.0.1:8769/
python scripts/05_serve.py --port 8769
```

Em Windows, pode tambem abrir diretamente com duplo clique em `Iniciar_Plataforma.bat`.

## Estrutura do Repositorio

- `src/artic_pt/config.py` - Mapeamento territorial das 41 ULS/SRS, 87 ACeS/CS, 22 ancoras sinoticas e limiares `ARTIC`.
- `src/artic_pt/geo/builder.py` - Gerador de TopoJSON nacionais (`41 ULS`, `20 Distritos`, `308 Concelhos`).
- `src/artic_pt/data/` - Conectores SQLite WAL para eVM/SICO, IPMA, Open-Meteo e SNS.
- `src/artic_pt/models/national_dlnm.py` - Motor epidemiologico Serfling + Two-Kink DLNM + Indice `ARTIC` (`0 - 100`).
- `src/artic_pt/learning/self_improver.py` - Loop autonomo Champion-Challenger e registo de previsoes.
- `src/artic_pt/server.py` & `web/index.html` - Backend FastAPI com auto-sync de 6h e interface WebGL MapLibre.
- `notebooks/01_artic_national_benchmark.ipynb` - Notebook executado de auditoria e validacao nacional.
- `tests/` - Testes automatizados do pipeline nacional, ordenacao A-Z, janela pos-1 Dezembro e higiene do repositorio.

## Licenca e Autoria

Distribuido sob licenca MIT (`LICENSE`).

**Autor:** João Rocha Gomes
