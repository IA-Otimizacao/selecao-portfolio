"""Compara o vencedor novo e o baseline somente em observacoes pareadas."""

import argparse

import numpy as np
import pandas as pd

from comum import carregar_json, salvar_csv_atomico
from config import (
    ATIVOS_PADRAO,
    PASTA_BASELINE,
    PASTA_RESULTADOS_PADRAO,
    criar_pastas,
)


PERIODOS = {
    "2020_2022": (pd.Timestamp("2020-01-01"), pd.Timestamp("2022-12-31")),
    "2023_2025_final": (pd.Timestamp("2023-01-01"), pd.Timestamp("2025-12-31")),
    "2020_2025_total": (pd.Timestamp("2020-01-01"), pd.Timestamp("2025-12-31")),
}


def metricas(df, estrategia, ativo, periodo):
    pred = pd.to_numeric(df[f"target_pred_{estrategia}"], errors="coerce").fillna(0).astype(int)
    real = pd.to_numeric(df["target_real_novo"], errors="coerce")
    retorno = pd.to_numeric(df["resultado_real_novo"], errors="coerce")
    mascara = pred.eq(1)
    retornos = retorno[mascara].dropna()
    ganhos = retornos[retornos > 0].sum()
    perdas = retornos[retornos < 0].sum()
    return {
        "periodo": periodo,
        "ativo": ativo,
        "estrategia": "novo_regularizado" if estrategia == "novo" else "baseline_rf75",
        "observacoes_pareadas": int(len(df)),
        "sinais": int(mascara.sum()),
        "taxa_sinais": float(mascara.mean()) if len(df) else np.nan,
        "acuracia": float(pred.eq(real).mean()) if len(df) else np.nan,
        "precision": float(real[mascara].mean()) if mascara.any() else np.nan,
        "retorno_medio_sinal": float(retornos.mean()) if len(retornos) else np.nan,
        "retorno_por_oportunidade": (
            float((pred * retorno).sum() / len(df)) if len(df) else np.nan
        ),
        "retorno_liquido_10bps_por_oportunidade": (
            float((pred * (retorno - 0.001)).sum() / len(df)) if len(df) else np.nan
        ),
        "profit_factor": float(ganhos / abs(perdas)) if perdas < 0 else np.nan,
    }


def parear_ativo(ativo, pastas):
    caminho_novo = pastas["predicoes"] / f"{ativo}.csv.gz"
    caminho_base = PASTA_BASELINE / f"{ativo}.csv.gz"
    if not caminho_novo.exists() or not caminho_base.exists():
        print(f"[pular] {ativo}: novo ou baseline ausente", flush=True)
        return None
    novo = pd.read_csv(caminho_novo)
    base = pd.read_csv(caminho_base)
    novo["data"] = pd.to_datetime(novo["data"], errors="coerce")
    base["data"] = pd.to_datetime(base["data"], errors="coerce")
    colunas = ["data", "target_pred", "target_real", "resultado_real"]
    pareado = novo[colunas].merge(
        base[colunas], on="data", how="inner", suffixes=("_novo", "_baseline")
    )
    pareado.insert(0, "ativo", ativo)
    divergencia_real = (
        pd.to_numeric(pareado["target_real_novo"], errors="coerce")
        != pd.to_numeric(pareado["target_real_baseline"], errors="coerce")
    )
    divergencia_retorno = ~np.isclose(
        pd.to_numeric(pareado["resultado_real_novo"], errors="coerce"),
        pd.to_numeric(pareado["resultado_real_baseline"], errors="coerce"),
        equal_nan=True,
    )
    if divergencia_real.any() or divergencia_retorno.any():
        raise ValueError(f"{ativo}: baseline e novo discordam sobre a verdade pareada")
    return pareado.sort_values("data").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", default=str(PASTA_RESULTADOS_PADRAO))
    parser.add_argument("--ativos", nargs="*", default=ATIVOS_PADRAO)
    args = parser.parse_args()
    ativos = [ativo.upper() for ativo in args.ativos]
    pastas = criar_pastas(args.raiz)
    escolha = carregar_json(pastas["cache"] / "escolha_global.json")
    if not escolha:
        raise FileNotFoundError("Escolha global ainda nao foi produzida")

    pareados = [parear_ativo(ativo, pastas) for ativo in ativos]
    pareados = [frame for frame in pareados if frame is not None and not frame.empty]
    if not pareados:
        raise FileNotFoundError("Nenhuma previsao completa para comparar")
    conjunto = pd.concat(pareados, ignore_index=True)
    linhas = []
    acordos = []
    for nome_periodo, (inicio, fim) in PERIODOS.items():
        periodo_geral = conjunto.loc[conjunto["data"].between(inicio, fim)]
        for ativo in sorted(periodo_geral["ativo"].unique()):
            parte = periodo_geral.loc[periodo_geral["ativo"].eq(ativo)]
            linhas.extend(
                [
                    metricas(parte, "novo", ativo, nome_periodo),
                    metricas(parte, "baseline", ativo, nome_periodo),
                ]
            )
        linhas.extend(
            [
                metricas(periodo_geral, "novo", "TODOS", nome_periodo),
                metricas(periodo_geral, "baseline", "TODOS", nome_periodo),
            ]
        )
        sinal_novo = pd.to_numeric(
            periodo_geral["target_pred_novo"], errors="coerce"
        ).fillna(0).astype(int)
        sinal_base = pd.to_numeric(
            periodo_geral["target_pred_baseline"], errors="coerce"
        ).fillna(0).astype(int)
        acordos.append(
            {
                "periodo": nome_periodo,
                "observacoes": int(len(periodo_geral)),
                "acordo_sinais": float(sinal_novo.eq(sinal_base).mean()),
                "novo_1_baseline_0": int(((sinal_novo == 1) & (sinal_base == 0)).sum()),
                "novo_0_baseline_1": int(((sinal_novo == 0) & (sinal_base == 1)).sum()),
            }
        )

    comparacao = pd.DataFrame(linhas)
    salvar_csv_atomico(comparacao, pastas["relatorios"] / "comparacao_sinais_pareada.csv")
    salvar_csv_atomico(
        pd.DataFrame(acordos), pastas["relatorios"] / "acordo_sinais.csv"
    )
    resumo = comparacao.loc[
        (comparacao["ativo"] == "TODOS")
        & (comparacao["periodo"] == "2020_2025_total")
    ]
    print(f"Vencedor congelado: {escolha['config_id']}")
    print(resumo.to_string(index=False))
    print(f"Relatorios: {pastas['relatorios']}")


if __name__ == "__main__":
    main()

