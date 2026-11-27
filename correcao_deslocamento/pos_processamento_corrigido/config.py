"""Configuracao do pos-processamento corrigido.

Este pacote apenas le os artefatos do treinamento concluido e grava em uma
pasta nova. Nenhum arquivo de ``src`` ou do treino e reescrito.
"""

from pathlib import Path


PASTA_SCRIPT = Path(__file__).resolve().parent
PASTA_PROJETO = PASTA_SCRIPT.parents[1]
RAIZ_EXPERIMENTO_PADRAO = (
    PASTA_PROJETO
    / "data"
    / "experimentos"
    / "correcao_deslocamento_completo"
)

TARGETS = (1.01, 1.015, 1.02)
JANELAS = (60, 75, 90)
TECNICAS = ("RNA", "RandomForest", "SVC")
COMPONENTES = tuple(
    f"{tecnica}_{janela}"
    for tecnica in TECNICAS
    for janela in JANELAS
)
LIMIAR_PARCIAL_FRACAO = 0.55
LIMIAR_PARCIAL_VOTOS = 5  # ceil(9 * 0.55), nunca int(...)=4.

VERSAO_METODO = (
    "ensemble_causal_gap4_individuais_completos_ensemble_intersecao9_v2"
)


def pasta_treino(raiz_experimento):
    return Path(raiz_experimento).expanduser().resolve() / "data" / "train"


def raiz_saida_padrao(raiz_experimento):
    return (
        Path(raiz_experimento).expanduser().resolve()
        / "data"
        / "pos_processamento_corrigido"
    )


def pastas_saida(raiz_saida):
    raiz = Path(raiz_saida).expanduser().resolve()
    return {
        "raiz": raiz,
        "auditoria": raiz / "01_auditoria",
        "sinais": raiz / "02_sinais",
        "operacoes": raiz / "03_operacoes",
        "pesos": raiz / "04_pesos_mv75",
        "capital": raiz / "05_capital",
        "relatorios": raiz / "06_relatorios",
        "logs": raiz / "logs",
    }


def criar_pastas_saida(raiz_saida):
    pastas = pastas_saida(raiz_saida)
    for pasta in pastas.values():
        pasta.mkdir(parents=True, exist_ok=True)
    return pastas

