# ARTIC: Adaptive Risk & Thermal Impact Climate Early-Warning System (Alerta de Risco Térmico e Impacto Climático)

Plataforma aberta, interativa e autocalibrada de arquitetura **multi-escala (Global, Pan-Europeia e Local)** para vigilancia epidemiologica e previsao de risco de mortalidade associada ao frio e fenomenos meteorologicos adversos:
- **Nivel 1 (Global Semanal Continuo):** `39` paises soberanos ativos em ambos os hemisferios (`OECD SDMX DF_MORTALITY` + `Eurostat` + `US CDC/NCHS` + `Statistics Canada`, `2015 - presente`, com estratificacao `>= 65a`, `GeoNames cities15000`, `NASA POWER MERRA-2 QV2M`, `Meteostat WMO`, `WHO FluNet`, `ECDC ERVISS`, verificacao NWP arquivada `NOAA GFS-MEX`, transferibilidade zero-shot `LOCO`, e ensemble `ECMWF IFS` de `51` membros).
- **Nivel 2 (Sub-Nacional Transatlantico & Distrital):** `63` jurisdicoes da America do Norte (`53` EUA `CDC/NCHS 2014 - presente` + hospitalizacoes semanais `CDC NHSN` + `10` provincias do Canada `StatCan 13-10-0768`), `206` regioes europeias `NUTS-2` e `746` distritos `NUTS-3` (`Eurostat` + demografia sub-nacional `demo_r_pjangrp3` + `ECDC ERVISS` + motor multiplicativo Log-NB2 Cross-Basis DLNM, matriz `mvmeta` BLUP e `CRPS` discreto exato `NB2`).
- **Nivel 3 (Clinico-Sindromico Diario de Alta Resolucao - Portugal):** **41 Regioes de Saude [39 ULS do Continente + SRS Acores + SESARAM Madeira]**, **20 Distritos/RA** e **308 Concelhos CAOP 2025**.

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

1. **DGS eVM / SICO (`evm.min-saude.pt`)**: Mortalidade diaria real por ACeS/CS (agregada nas 41 ULS/SRS), por Distrito, por Grupo Etario, por Causa de Morte (`Morte natural` vs `Causa externa`) e semanal por Concelho (`2014 - presente`).
2. **IPMA Open Data (`api.ipma.pt/open-data/`)**: Observacoes horarias em tempo real da rede fisica nacional de estacoes meteorologicas e avisos meteorologicos oficiais por distrito.
3. **Open-Meteo (`archive-api.open-meteo.com` & `api.open-meteo.com`)**: Historico diario (`2013 - presente`) e previsao a 14 dias de 11 variaveis biometeorologicas (`Tmin`, `Tmax`, `Tmean`, `Tapp`, precipitacao, vento, humidade relativa/absoluta, radiacao solar e pressao) em 22 ancoras sinoticas nacionais.
4. **CAMS / Open-Meteo Air Quality (`air-quality-api.open-meteo.com`)**: Qualidade do ar diaria (`PM2.5`, `PM10`, `NO2`, `O3`, `2014 - +5d`) em 9 ancoras atmosfericas nacionais.
5. **Portal da Transparencia do SNS (`transparencia.sns.gov.pt`)**: Atividade gripal diaria nos Cuidados de Saude Primarios (`atendimentos-nos-csp-gripe`) e serie integral 24/7 de urgencias hospitalares (`atividade-sindrome-gripal-csh`, `2016 - presente`).
6. **ECDC ERVISS (`EU-ECDC/Respiratory_viruses_weekly_data`)**: Positividade laboratorial semanal em Portugal para Influenza, VSR (RSV) e SARS-CoV-2 (`2022 - presente`).

## Motor Autonomo Champion-Challenger (Bilateral Multi-Estrato em Tempo Real)

- **Janela de Inverno:** 1 de dezembro a 31 de marco (sem datas anteriores a 1 de dezembro na linha temporal nem no historico multi-inverno).
- **Exposicao Ponderada por Populacao Idosa (`>= 65a`):** Agrega a meteorologia e qualidade do ar (`PM2.5/NO2`) de todos os concelhos de cada ULS, Distrito e do proprio prior nacional do Continente ponderados por `Pop * (% >= 65a)`.
- **Arquitetura Bilateral Ortogonal em 2 Estagios & 4 Estratos:** Estagio 1 puramente meteorologico ancorado na Temperatura de Mortalidade Minima (`MMT = P68` anual, `lags 2 - 17d`, expurgado de gripe) -> **`ARTIC-Frio`**; Estagio 2 bilateral multi-hazard (gradiente sub-MMT `P68`, serie integral de 10 anos de `Urgencia Hospitalar 24/7 CSH` centrada na mediana movel causal de 365 dias, `CSP`, `PM2.5/NO2 > P80`, alivio termico protetor em invernos amenos, efeito de deplecao de fragilidade pos-pico *harvesting* nos `lags 18 - 35d`, *Empirical-Bayes partial pooling* com minimo de James-Stein para ULS pequenas, comutacao automatica para modo meteorologico puro em caso de indisponibilidade de feeds clinicos, validacao prospetiva em arquivos historicos NWP `D+1` a `D+7` e baseline estrutural de Natal/Ano Novo) -> **`ARTIC Global`**, **`ARTIC 65+`**, **`ARTIC C&R (Naturais/Cardiorrespiratorias)`**, calibracao continua sem achatamento de fundo, **probabilidade calibrada `P(Excesso >= 15%)`** e intervalos heteroescedasticos Quasi-Poisson a 95%.
- **Auto-Melhoria Continua (5 Ciclos Rolling 4-Winter CV):** Validacao cronologica em 4 invernos pre-2023 (`2018-2019` a `2022-2023`, zero leakage no teste `2023 - 2026`), com verificacao recorrente autonoma (`scripts/07_recurring_self_improve.py`).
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
