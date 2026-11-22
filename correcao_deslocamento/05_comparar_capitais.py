"""Gera tabelas comparáveis entre o capital legado e o capital corrigido."""

import pandas as pd

from config import (
    ARQUIVO_CAPITAL_CORRIGIDO,
    ARQUIVO_CAPITAL_LEGADO,
    ARQUIVO_COMPARACAO,
    ALVO_TEXTO,
    PASTA_CURATED,
    PASTA_PREDICOES,
    PASTA_RELATORIOS,
    criar_pastas_saida,
)
from util import carregar_json, resumo_curva


ARQUIVO_CURVAS = PASTA_RELATORIOS / "curvas_capital_legado_vs_corrigido.csv"
ARQUIVO_PROVENIENCIA = PASTA_PREDICOES / "proveniencia_validacao.json"


def main():
    criar_pastas_saida()
    ativos_esperados = {
        caminho.name.split("_target_")[0]
        for caminho in PASTA_CURATED.glob(f"*_target_{ALVO_TEXTO}.csv")
    }
    ativos_processados = {
        caminho.name.replace(".csv.gz", "")
        for caminho in PASTA_PREDICOES.glob("*.csv.gz")
    }
    faltantes = sorted(ativos_esperados - ativos_processados)
    if faltantes:
        raise RuntimeError(
            "Comparação oficial bloqueada: o treino corrigido ainda não cobre todo o universo. "
            f"Faltam {len(faltantes)} de {len(ativos_esperados)} ativos."
        )
    if not ARQUIVO_CAPITAL_CORRIGIDO.exists():
        raise FileNotFoundError(f"Execute primeiro a pipeline: {ARQUIVO_CAPITAL_CORRIGIDO}")
    if not ARQUIVO_CAPITAL_LEGADO.exists():
        raise FileNotFoundError(f"Capital legado não encontrado: {ARQUIVO_CAPITAL_LEGADO}")

    legado = pd.read_csv(
        ARQUIVO_CAPITAL_LEGADO,
        usecols=["data", "capital_total_min_variancia"],
    ).rename(columns={"capital_total_min_variancia": "capital_legado"})
    corrigido = pd.read_csv(
        ARQUIVO_CAPITAL_CORRIGIDO,
        usecols=["data", "capital_total_corrigido"],
    ).rename(columns={"capital_total_corrigido": "capital_corrigido"})

    for df in [legado, corrigido]:
        df["data"] = pd.to_datetime(df["data"], errors="coerce")
    curvas = legado.merge(corrigido, on="data", how="outer").sort_values("data")

    inicio_comum = max(legado["data"].min(), corrigido["data"].min())
    fim_comum = min(legado["data"].max(), corrigido["data"].max())
    comum = curvas.loc[curvas["data"].between(inicio_comum, fim_comum)].dropna().copy()
    for coluna in ["capital_legado", "capital_corrigido"]:
        comum[f"{coluna}_normalizado_100"] = comum[coluna] / comum[coluna].iloc[0] * 100.0

    curvas = curvas.merge(
        comum[["data", "capital_legado_normalizado_100", "capital_corrigido_normalizado_100"]],
        on="data",
        how="left",
    )
    curvas["data"] = curvas["data"].dt.strftime("%Y-%m-%d")
    curvas.to_csv(ARQUIVO_CURVAS, index=False)

    resumos = [
        resumo_curva(legado, "capital_legado", "legado_deslocamento_incorreto"),
        resumo_curva(corrigido, "capital_corrigido", "corrigido_embargo_4"),
        resumo_curva(
            comum.rename(columns={"capital_legado_normalizado_100": "capital"}),
            "capital",
            "legado_periodo_comum_base_100",
        ),
        resumo_curva(
            comum.rename(columns={"capital_corrigido_normalizado_100": "capital"}),
            "capital",
            "corrigido_periodo_comum_base_100",
        ),
    ]
    comparacao = pd.DataFrame(resumos)
    proveniencia = carregar_json(ARQUIVO_PROVENIENCIA)
    importados = len(proveniencia.get("ativos_importados", []))
    locais = len(proveniencia.get("ativos_com_treino_local_preservado", []))
    origem_corrigida = (
        f"validacao: {locais} treino(s) local(is), {importados} importado(s)"
        if importados else "retreino local completo"
    )
    comparacao["origem_previsoes"] = [
        "resultado legado existente",
        origem_corrigida,
        "resultado legado existente",
        origem_corrigida,
    ]
    comparacao.to_csv(ARQUIVO_COMPARACAO, index=False)
    print(comparacao.to_string(index=False))
    print(f"[ok] {ARQUIVO_COMPARACAO}")


if __name__ == "__main__":
    main()
