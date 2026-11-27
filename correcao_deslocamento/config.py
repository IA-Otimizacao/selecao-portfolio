import os
from pathlib import Path


PASTA_PROJETO = Path(__file__).resolve().parent.parent
PASTA_EXPERIMENTO = Path(
    os.environ.get("CORRECAO_EXPERIMENTO_ROOT", Path(__file__).resolve().parent)
).expanduser().resolve()
PASTA_DADOS = PASTA_PROJETO / "data"
PASTA_CURATED = PASTA_DADOS / "pre_process" / "curated"
PASTA_PRECOS = PASTA_DADOS / "pre_process" / "raw" / "refinitiv"
ARQUIVO_PARAMETROS_LEGADOS = PASTA_DADOS / "train" / "params_cache.json"
ARQUIVO_CAPITAL_LEGADO = (
    PASTA_DADOS
    / "tecnicas"
    / "capital_mv_min_variancia_tecnicas_11"
    / "RandomForest_75_target_1_02.csv"
)

PASTA_SAIDA = PASTA_EXPERIMENTO / "resultados"
PASTA_PREDICOES = PASTA_SAIDA / "01_predicoes"
PASTA_OPERACOES = PASTA_SAIDA / "02_operacoes"
PASTA_MARKOWITZ = PASTA_SAIDA / "03_markowitz"
PASTA_CAPITAL = PASTA_SAIDA / "04_capital"
PASTA_RELATORIOS = PASTA_SAIDA / "05_relatorios"

ARQUIVO_SINAIS = PASTA_OPERACOES / "rf75_target_1_02_sinais_operacoes.csv.gz"
ARQUIVO_PRECOS = PASTA_OPERACOES / "rf75_target_1_02_precos_close.csv.gz"
ARQUIVO_PESOS = PASTA_MARKOWITZ / "rf75_target_1_02_pesos_min_variancia.csv.gz"
ARQUIVO_CAPITAL_CORRIGIDO = PASTA_CAPITAL / "rf75_target_1_02_capital_corrigido.csv"
ARQUIVO_COMPARACAO = PASTA_RELATORIOS / "comparacao_capital_legado_vs_corrigido.csv"

FEATURES = [
    "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10",
    "r11", "r12", "r13", "r14", "r15", "Momentum", "RSI",
    "Parabolic_SAR", "ATR", "True_Range", "Chaikin_AD", "OBV",
]

ALVO_MULTIPLICADOR = 1.02
ALVO_TEXTO = "1.02"
JANELA_TREINO = 75
HORIZONTE_ALVO = int(os.environ.get("CORRECAO_HORIZONTE_ALVO", "4"))
DESLOCAMENTO_TESTE = int(
    os.environ.get("CORRECAO_DESLOCAMENTO_TESTE", str(HORIZONTE_ALVO))
)
JANELA_COVARIANCIA = int(os.environ.get("CORRECAO_JANELA_COVARIANCIA", "60"))
USAR_HISTORICO_PREVIO_MARKOWITZ = (
    os.environ.get("CORRECAO_MARKOWITZ_HISTORICO_PREVIO", "0") == "1"
)
CAPITAL_INICIAL = 100.0
SEMENTE = 42


def criar_pastas_saida():
    for pasta in (
        PASTA_PREDICOES,
        PASTA_OPERACOES,
        PASTA_MARKOWITZ,
        PASTA_CAPITAL,
        PASTA_RELATORIOS,
    ):
        pasta.mkdir(parents=True, exist_ok=True)
