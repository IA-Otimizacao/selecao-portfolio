"""Configuracao do teste rapido e temporalmente isolado.

Nada neste modulo importa ou altera o pipeline original. Os unicos insumos
externos sao as bases de dados e as previsoes baseline ja gravadas.
"""

from pathlib import Path


PASTA_SCRIPT = Path(__file__).resolve().parent
PASTA_PROJETO = PASTA_SCRIPT.parents[1]
PASTA_CURATED = PASTA_PROJETO / "data" / "pre_process" / "curated"
PASTA_PRECOS_BRUTOS = PASTA_PROJETO / "data" / "pre_process" / "raw" / "refinitiv"
PASTA_BASELINE = (
    PASTA_PROJETO
    / "data"
    / "estudos"
    / "rf75_target2_gap4_original"
    / "resultados"
    / "01_predicoes"
)
PASTA_RESULTADOS_PADRAO = (
    PASTA_PROJETO / "data" / "estudos" / "teste_rf75_hiperparametros_rapido"
)

TARGET = 1.02
TARGET_TEXTO = "1.02"
JANELA = 75
GAP = 4
HORIZONTE_OPERACAO = 4
LIMIAR_SINAL = 0.50
SEMENTE = 42
CORRELACAO_MAXIMA = 0.80
CUSTO_VALIDACAO = 0.001  # 10 bps por sinal, usado somente para escolher o RF.
MIN_SINAIS_VALIDACAO_GLOBAL = 20

INICIO_VALIDACAO = "2015-01-01"
FIM_VALIDACAO = "2019-12-31"
INICIO_HOLDOUT = "2020-01-01"
FIM_HOLDOUT = "2025-12-31"

CAPITAL_INICIAL = 100.0
JANELA_COVARIANCIA = 75

FEATURES = [
    "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10",
    "r11", "r12", "r13", "r14", "r15", "Momentum", "RSI",
    "Parabolic_SAR", "ATR", "True_Range", "Chaikin_AD", "OBV",
]

# Ativos definidos antes de abrir o holdout. Todos possuem historico bem
# anterior a 2015, evitando privilegiar ativos pelo resultado recente.
ATIVOS_PADRAO = [
    "B3SA3",
    "BBDC4",
    "BRKM5",
    "CPLE6",
    "CSAN3",
    "CSNA3",
    "CYRE3",
    "EMBR3",
    "JBSS3",
    "LREN3",
]

# Tres alternativas regulares mostraram potencial usando somente datas antigas.
# Incluimos ainda uma variante balanceada e a referencia profunda do grid velho.
# Fixar 100 arvores preserva a configuracao usada no benchmark pre-2020 e ainda
# mantem a triagem curta; nao se aumenta esse numero depois de abrir o holdout.
CONFIGURACOES_RF = [
    {
        "id": "moderada_d5_folha3_sqrt",
        "params": {
            "n_estimators": 100,
            "max_depth": 5,
            "min_samples_split": 2,
            "min_samples_leaf": 3,
            "max_features": "sqrt",
            "class_weight": None,
        },
    },
    {
        "id": "rasa_d3_folha3_sqrt",
        "params": {
            "n_estimators": 100,
            "max_depth": 3,
            "min_samples_split": 2,
            "min_samples_leaf": 3,
            "max_features": "sqrt",
            "class_weight": None,
        },
    },
    {
        "id": "moderada_d4_folha8_metade",
        "params": {
            "n_estimators": 100,
            "max_depth": 4,
            "min_samples_split": 2,
            "min_samples_leaf": 8,
            "max_features": 0.5,
            "class_weight": None,
        },
    },
    {
        "id": "moderada_d5_folha3_balanceada",
        "params": {
            "n_estimators": 100,
            "max_depth": 5,
            "min_samples_split": 2,
            "min_samples_leaf": 3,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
        },
    },
    {
        "id": "referencia_profunda",
        "params": {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": None,
        },
    },
]

VERSAO_METODO = "rf75_t2_grid_regularizado_global_features_anuais_v1"


def pastas_resultado(raiz):
    raiz = Path(raiz).expanduser().resolve()
    return {
        "raiz": raiz,
        "validacao": raiz / "01_validacao_2015_2019",
        "cache": raiz / "02_cache_target_1.02",
        "predicoes": raiz / "03_predicoes_holdout_2020_2025",
        "relatorios": raiz / "04_relatorios",
        "capital": raiz / "05_capital_mv75",
        "logs": raiz / "logs",
    }


def criar_pastas(raiz):
    pastas = pastas_resultado(raiz)
    for pasta in pastas.values():
        pasta.mkdir(parents=True, exist_ok=True)
    return pastas

