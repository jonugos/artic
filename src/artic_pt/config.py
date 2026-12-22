"""National territorial configuration for ARTIC: 41 Health Regions (39 Mainland ULS + Acores + Madeira),
statutory 87 eVM/SICO ACeS -> 41 ULS mapping, 20 Districts/RA, 22 synoptic NWP anchors,
ARTIC (0 - 100) risk thresholds, and Portuguese accent-aware alphabetical sorting helper.
"""

import os
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_GEO_DIR = ROOT_DIR / "data" / "geo"
DATA_CACHE_DIR = ROOT_DIR / "data" / "cache"
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
WEB_DIR = ROOT_DIR / "web"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

DB_PATH = DATA_CACHE_DIR / "artic_pt.db"

# Optional local raw geospatial sources for regenerating TopoJSONs (prebuilt TopoJSONs live in data/geo/)
SOURCE_CAOP_2025_GEOJSON = Path(os.environ.get("ARTIC_CAOP_GEOJSON", str(DATA_RAW_DIR / "municipalities.caop2025.geojson")))
SOURCE_ULS_CROSSWALK_JSON = Path(os.environ.get("ARTIC_ULS_CROSSWALK", str(DATA_RAW_DIR / "uls-municipality-crosswalk.json")))
SOURCE_PT278_BENCHMARK_CSV = Path(os.environ.get("ARTIC_PT278_CSV", str(DATA_RAW_DIR / "pt_278_benchmark.csv")))
SOURCE_H3_FEATURES_PARQUET = Path(os.environ.get("ARTIC_ELEV_PARQUET", str(DATA_RAW_DIR / "features.parquet")))


def pt_sort_key(text: str) -> str:
    """Accent-insensitive Portuguese alphabetical sort key (e.g., 'Évora' sorts under 'e')."""
    norm = unicodedata.normalize("NFD", str(text or ""))
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn").casefold()


# Macro-region classification for clean rapid ULS directory filtering
ULS_TO_MACRO_REGION: Dict[str, str] = {
    "SESARAM Madeira": "Açores e Madeira",
    "SRS Açores": "Açores e Madeira",
    "ULS Alentejo Central": "Alentejo",
    "ULS Algarve": "Algarve",
    "ULS Almada / Seixal": "Lisboa e Vale do Tejo",
    "ULS Alto Alentejo": "Alentejo",
    "ULS Alto Ave": "Norte",
    "ULS Alto Minho": "Norte",
    "ULS Amadora / Sintra": "Lisboa e Vale do Tejo",
    "ULS Arco Ribeirinho": "Lisboa e Vale do Tejo",
    "ULS Arrábida": "Lisboa e Vale do Tejo",
    "ULS Baixo Alentejo": "Alentejo",
    "ULS Baixo Mondego": "Centro",
    "ULS Barcelos / Esposende": "Norte",
    "ULS Braga": "Norte",
    "ULS Castelo Branco": "Centro",
    "ULS Coimbra": "Centro",
    "ULS Cova da Beira": "Centro",
    "ULS Entre Douro e Vouga": "Norte",
    "ULS Estuário do Tejo": "Lisboa e Vale do Tejo",
    "ULS Gaia / Espinho": "Norte",
    "ULS Guarda": "Centro",
    "ULS Lezíria": "Lisboa e Vale do Tejo",
    "ULS Lisboa Ocidental": "Lisboa e Vale do Tejo",
    "ULS Litoral Alentejano": "Alentejo",
    "ULS Loures / Odivelas": "Lisboa e Vale do Tejo",
    "ULS Matosinhos": "Norte",
    "ULS Médio Ave": "Norte",
    "ULS Médio Tejo": "Lisboa e Vale do Tejo",
    "ULS Nordeste": "Norte",
    "ULS Oeste": "Lisboa e Vale do Tejo",
    "ULS Póvoa Varzim / Vila do Conde": "Norte",
    "ULS Região de Aveiro": "Centro",
    "ULS Região de Leiria": "Centro",
    "ULS Santa Maria": "Lisboa e Vale do Tejo",
    "ULS Santo António": "Norte",
    "ULS São João": "Norte",
    "ULS São José": "Lisboa e Vale do Tejo",
    "ULS Tâmega e Sousa": "Norte",
    "ULS Trás-os-Montes Alto Douro": "Norte",
    "ULS Viseu Dão-Lafões": "Centro",
}

MACRO_TO_SNS_FLU_REGION: Dict[str, str] = {
    "Açores e Madeira": "Nacional",
    "Alentejo": "Alentejo",
    "Algarve": "Algarve",
    "Centro": "Centro",
    "Lisboa e Vale do Tejo": "LVT",
    "Norte": "Norte",
}

# Exact statutory mapping: 87 eVM/SICO ACeS + Island CS units -> 41 Portuguese Health Regions (weight)
ULS_TO_EVM_ACES: Dict[str, List[Tuple[str, float]]] = {
    "ULS Alto Minho": [("ACES ULS Alto Minho", 1.0)],
    "ULS Braga": [("ACES Cávado I - Braga", 1.0), ("ACES Cávado II - Gerês/Cabreira", 1.0)],
    "ULS Barcelos / Esposende": [("ACES Cávado III - Barcelos/Esposende", 1.0)],
    "ULS Alto Ave": [("ACES Alto Ave - Guimarães/Vizela/Terras de Basto", 1.0)],
    "ULS Médio Ave": [("ACES Ave - Famalicão", 1.0), ("ACES Grande Porto I - Santo Tirso/Trofa", 1.0)],
    "ULS Póvoa Varzim / Vila do Conde": [("ACES Grande Porto IV - Póvoa de Varzim/Vila do Conde", 1.0)],
    "ULS Matosinhos": [("ACES ULS Matosinhos", 1.0)],
    "ULS São João": [("ACES Grande Porto III - Maia/Valongo", 1.0), ("ACES Grande Porto VI - Porto Oriental", 1.0)],
    "ULS Santo António": [("ACES Grande Porto II - Gondomar", 1.0), ("ACES Grande Porto V - Porto Ocidental", 1.0)],
    "ULS Gaia / Espinho": [("ACES Grande Porto VII - Gaia", 1.0), ("ACES Grande Porto VIII - Espinho/Gaia", 1.0)],
    "ULS Entre Douro e Vouga": [
        ("ACES Entre Douro e Vouga I - Feira/Arouca", 1.0),
        ("ACES Entre Douro e Vouga II - Aveiro Norte", 1.0),
    ],
    "ULS Tâmega e Sousa": [
        ("ACES Tâmega I - Baixo Tâmega", 1.0),
        ("ACES Tâmega II - Vale do Sousa Sul", 1.0),
        ("ACES Tâmega III - Vale do Sousa Norte", 1.0),
    ],
    "ULS Trás-os-Montes Alto Douro": [
        ("ACES Douro I - Marão e Douro Norte", 1.0),
        ("ACES Douro II - Douro Sul", 1.0),
        ("ACES Trás-os-Montes - Alto Tâmega e Barroso", 1.0),
    ],
    "ULS Nordeste": [("ACES ULS Nordeste", 1.0)],
    "ULS Região de Aveiro": [("ACES Baixo Vouga", 1.0)],
    "ULS Viseu Dão-Lafões": [("ACES Dão Lafões", 1.0)],
    "ULS Guarda": [("ACES ULS Guarda", 1.0)],
    "ULS Cova da Beira": [("ACES Cova da Beira", 1.0)],
    "ULS Castelo Branco": [("Beira Interior Sul", 1.0), ("Pinhal Interior Sul", 1.0)],
    "ULS Baixo Mondego": [("ACES Baixo Mondego", 0.30)],
    "ULS Coimbra": [("ACES Baixo Mondego", 0.70), ("ACES Pinhal Interior Norte", 1.0)],
    "ULS Região de Leiria": [("ACES Pinhal Litoral", 1.0)],
    "ULS Médio Tejo": [("ACES Médio Tejo", 1.0)],
    "ULS Oeste": [("ACES Oeste Norte", 1.0), ("ACES Oeste Sul", 0.72)],
    "ULS Santa Maria": [("ACES Lisboa Norte", 1.0), ("ACES Oeste Sul", 0.28)],
    "ULS São José": [("ACES Lisboa Central", 1.0), ("ACES Loures - Odivelas", 0.25)],
    "ULS Loures / Odivelas": [("ACES Loures - Odivelas", 0.75)],
    "ULS Lisboa Ocidental": [("ACES Lisboa Ocidental e Oeiras", 1.0), ("ACES Cascais", 1.0)],
    "ULS Amadora / Sintra": [("ACES Amadora", 1.0), ("ACES Sintra", 1.0)],
    "ULS Estuário do Tejo": [("ACES Estuário do Tejo", 1.0)],
    "ULS Lezíria": [("ACES Lezíria", 1.0)],
    "ULS Almada / Seixal": [("ACES Almada-Seixal", 1.0)],
    "ULS Arco Ribeirinho": [("ACES Arco Ribeirinho", 1.0)],
    "ULS Arrábida": [("ACES Arrábida", 1.0)],
    "ULS Alto Alentejo": [("ACES São Mamede ULS Norte Alentejano)", 1.0)],
    "ULS Alentejo Central": [("ACES Alentejo Central", 1.0)],
    "ULS Baixo Alentejo": [("ACES ULS Baixo Alentejo", 1.0)],
    "ULS Litoral Alentejano": [("ACES Alentejo Litoral (ULS Litoral Alentejano)", 1.0)],
    "ULS Algarve": [
        ("ACES Algarve I - Central", 1.0),
        ("ACES Algarve II - Barlavento", 1.0),
        ("ACES Algarve III - Sotavento", 1.0),
    ],
    "SRS Açores": [
        ("CS Angra do Heroísmo", 1.0),
        ("CS Calheta (Açores)", 1.0),
        ("CS Corvo", 1.0),
        ("CS Horta", 1.0),
        ("CS Lages do Pico", 1.0),
        ("CS Lagoa", 1.0),
        ("CS Lajes das Flores", 1.0),
        ("CS Madalena", 1.0),
        ("CS Nordeste", 1.0),
        ("CS Ponta Delgada", 1.0),
        ("CS Povoação", 1.0),
        ("CS Ribeira Grande", 1.0),
        ("CS Santa Cruz da Graciosa", 1.0),
        ("CS Santa Cruz das Flores", 1.0),
        ("CS São Roque do Pico", 1.0),
        ("CS Velas", 1.0),
        ("CS Vila Franca do Campo", 1.0),
        ("CS Vila da Praia da Vitória", 1.0),
        ("CS Vila do Porto", 1.0),
    ],
    "SESARAM Madeira": [
        ("CS Calheta", 1.0),
        ("CS Câmara de Lobos", 1.0),
        ("CS Funchal", 1.0),
        ("CS Machico", 1.0),
        ("CS Ponta do Sol", 1.0),
        ("CS Porto Moniz", 1.0),
        ("CS Porto Santo", 1.0),
        ("CS Ribeira Brava", 1.0),
        ("CS Santa Cruz", 1.0),
        ("CS Santana", 1.0),
        ("CS São Vicente", 1.0),
    ],
}

# IPMA warning area code -> District / Autonomous Region name
IPMA_AREA_TO_DISTRICT: Dict[str, str] = {
    "AVR": "Aveiro",
    "BJA": "Beja",
    "BRG": "Braga",
    "BGC": "Bragança",
    "CBB": "Castelo Branco",
    "CBR": "Coimbra",
    "EVR": "Évora",
    "FAR": "Faro",
    "GDA": "Guarda",
    "LRA": "Leiria",
    "LSB": "Lisboa",
    "PTG": "Portalegre",
    "PRT": "Porto",
    "STM": "Santarém",
    "STB": "Setúbal",
    "VCT": "Viana do Castelo",
    "VRL": "Vila Real",
    "VIS": "Viseu",
    "MCN": "Madeira",
    "MCS": "Madeira",
    "MRN": "Madeira",
    "MPS": "Madeira",
    "AOR": "Açores",
    "ACE": "Açores",
    "AOC": "Açores",
}

# 22 national synoptic weather reference points
SYNOPTIC_ANCHORS: Dict[str, Tuple[float, float]] = {
    "Viana_Castelo": (41.693, -8.832),
    "Braga": (41.545, -8.426),
    "Porto_Costa": (41.242, -8.678),
    "Penafiel_Interior": (41.207, -8.285),
    "Vila_Real": (41.300, -7.744),
    "Braganca": (41.806, -6.757),
    "Aveiro": (40.641, -8.654),
    "Viseu": (40.657, -7.914),
    "Guarda": (40.537, -7.268),
    "Coimbra": (40.203, -8.410),
    "Covilha_Estrela": (40.280, -7.504),
    "Castelo_Branco": (39.823, -7.493),
    "Leiria": (39.744, -8.807),
    "Santarem": (39.236, -8.686),
    "Lisboa": (38.763, -9.128),
    "Setubal": (38.524, -8.888),
    "Portalegre": (39.297, -7.428),
    "Evora": (38.571, -7.913),
    "Beja": (38.015, -7.863),
    "Faro": (37.019, -7.930),
    "Funchal_Madeira": (32.667, -16.924),
    "Ponta_Delgada_Acores": (37.741, -25.676),
}

# ARTIC (Índice ARTIC - Alerta de Risco Térmico e Impacto Climático, 0 - 100) operational thresholds
ARTIC_MODERADO = 35.0   # Nivel 1 - Moderado (Atencao / Populacao Vulneravel)
ARTIC_ELEVADO = 60.0    # Nivel 2 - Elevado (Limiar 95% UCL -> Comunicado Preventivo Regional)
ARTIC_CRITICO = 80.0    # Nivel 3 - Critico (Limiar 99% UCL -> Plano de Contingencia)

PHENOMENON_LABELS: Dict[int, str] = {
    0: "Sem Fenomeno Critico",
    1: "Frio Humido Precipitante",
    2: "Vento Frio / Wind Chill",
    3: "Inversao Termica de Vale",
    4: "Geada Severa / Sincelo",
    5: "Neve / Gelo em Altitude",
}

PHENOMENON_HAZARD_BONUS: Dict[int, float] = {
    0: 0.0,
    1: 2.0,
    2: 3.5,
    3: 3.0,
    4: 5.0,
    5: 7.5,
}
