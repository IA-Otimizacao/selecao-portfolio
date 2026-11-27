"""Configuracao autocontida do piloto RF75/target 2%."""

from pathlib import Path


PASTA_SCRIPT = Path(__file__).resolve().parent
PASTA_PROJETO = PASTA_SCRIPT.parents[1]
PASTA_CURATED = PASTA_PROJETO / "data" / "pre_process" / "curated"
PASTA_BASELINE = (
    PASTA_PROJETO
    / "data"
    / "estudos"
    / "rf75_target2_gap4_original"
    / "resultados"
    / "01_predicoes"
)
PASTA_RESULTADOS_PADRAO = (
    PASTA_PROJETO / "data" / "estudos" / "piloto_rf75_target2_economico"
)

TARGET = 1.02
TARGET_TEXTO = "1.02"
JANELA = 75
GAP = 4
SEMENTE = 42
LIMIAR_SINAL = 0.50
CORRELACAO_MAXIMA = 0.80
CV_SPLITS = 3
CV_TEST_SIZE = 12
MIN_SINAIS_CV = 5

FEATURES = [
    "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10",
    "r11", "r12", "r13", "r14", "r15", "Momentum", "RSI",
    "Parabolic_SAR", "ATR", "True_Range", "Chaikin_AD", "OBV",
]

# Quinze ativos escolhidos antes do teste, com setores e historicos distintos.
# A lista nao foi escolhida pelo resultado do piloto.
ATIVOS_PADRAO = [
    "ABEV3",
    "AZUL4",
    "B3SA3",
    "BBDC4",
    "BRKM5",
    "CPLE6",
    "CSAN3",
    "CSNA3",
    "CYRE3",
    "ECOR3",
    "EMBR3",
    "HYPE3",
    "JBSS3",
    "KLBN11",
    "LREN3",
]

# Mesma grade do RF original. Assim o piloto isola as tres mudancas pedidas:
# selecao de variaveis, cache por target e criterio economico/temporal.
GRADE_RF = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5, 10],
}


def pastas_resultado(raiz):
    raiz = Path(raiz).expanduser().resolve()
    return {
        "raiz": raiz,
        "predicoes": raiz / "01_predicoes",
        "cache": raiz / "02_cache",
        "relatorios": raiz / "03_relatorios",
        "logs": raiz / "logs",
    }


def criar_pastas(raiz):
    pastas = pastas_resultado(raiz)
    for pasta in pastas.values():
        pasta.mkdir(parents=True, exist_ok=True)
    return pastas

