"""Compara o piloto com o RF75 gap4 original nas mesmas datas."""

import argparse
import json
import os

import numpy as np
import pandas as pd

from config import (
    ATIVOS_PADRAO,
    PASTA_BASELINE,
    PASTA_RESULTADOS_PADRAO,
    criar_pastas,
)


def metricas(df, estrategia, ativo):
    df = df.copy()
    pred = pd.to_numeric(df["target_pred"], errors="coerce").fillna(0).astype(int)
    real = pd.to_numeric(df["target_real"], errors="coerce")
    retorno = pd.to_numeric(df["resultado_real"], errors="coerce")
    validas = pred.notna() & real.notna() & retorno.notna()
    pred = pred[validas]
    real = real[validas]
    retorno = retorno[validas]
    mascara = pred == 1
    retornos_sinal = retorno[mascara]
    ganhos = retornos_sinal[retornos_sinal > 0].sum()
    perdas = retornos_sinal[retornos_sinal < 0].sum()

    return {
        "ativo": ativo,
        "estrategia": estrategia,
        "observacoes": int(len(pred)),
        "sinais": int(mascara.sum()),
        "taxa_sinais": float(mascara.mean()) if len(pred) else np.nan,
        "precision": float(real[mascara].mean()) if mascara.any() else np.nan,
        "retorno_medio_sinal": (
            float(retornos_sinal.mean()) if len(retornos_sinal) else np.nan
        ),
        "retorno_por_oportunidade": (
            float((pred * retorno).sum() / len(pred)) if len(pred) else np.nan
        ),
        "retorno_soma_sinais": float(retornos_sinal.sum()),
        "profit_factor": (
            float(ganhos / abs(perdas)) if perdas < 0 else np.nan
        ),
        "score_liquido_10bps_por_oportunidade": (
            float((pred * (retorno - 0.001)).sum() / len(pred))
            if len(pred)
            else np.nan
        ),
    }


def alinhar(novo, baseline):
    novo = novo.copy()
    baseline = baseline.copy()
    novo["data"] = pd.to_datetime(novo["data"], errors="coerce")
    baseline["data"] = pd.to_datetime(baseline["data"], errors="coerce")
    datas = sorted(set(novo["data"].dropna()) & set(baseline["data"].dropna()))
    return (
        novo[novo["data"].isin(datas)].sort_values("data"),
        baseline[baseline["data"].isin(datas)].sort_values("data"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", default=str(PASTA_RESULTADOS_PADRAO))
    parser.add_argument("--ativos", nargs="*", default=ATIVOS_PADRAO)
    args = parser.parse_args()

    pastas = criar_pastas(args.raiz)
    linhas = []
    frames_gerais = {"piloto_economico": [], "rf75_original_gap4": []}
    frequencias_features = {}

    for ativo in [valor.upper() for valor in args.ativos]:
        caminho_novo = pastas["predicoes"] / f"{ativo}.csv.gz"
        if not caminho_novo.exists():
            print(f"[pular] {ativo}: previsao do piloto ainda nao existe")
            continue
        novo = pd.read_csv(caminho_novo)
        caminho_baseline = PASTA_BASELINE / f"{ativo}.csv.gz"

        if caminho_baseline.exists():
            baseline = pd.read_csv(caminho_baseline)
            novo_alinhado, baseline_alinhado = alinhar(novo, baseline)
            linhas.append(metricas(novo_alinhado, "piloto_economico", ativo))
            linhas.append(metricas(baseline_alinhado, "rf75_original_gap4", ativo))
            frames_gerais["piloto_economico"].append(novo_alinhado)
            frames_gerais["rf75_original_gap4"].append(baseline_alinhado)
        else:
            linhas.append(metricas(novo, "piloto_economico", ativo))
            frames_gerais["piloto_economico"].append(novo)

        if "features" in novo.columns:
            novo_features = novo[["data", "features"]].copy()
            novo_features["ano"] = pd.to_datetime(
                novo_features["data"], errors="coerce"
            ).dt.year
            # Uma lista por ativo/ano: contar todas as linhas mediria datas,
            # enquanto usar apenas unique() esconderia repeticoes entre anos.
            listas_anuais = novo_features.dropna().drop_duplicates(
                subset=["ano", "features"]
            )
            for valor in listas_anuais["features"]:
                try:
                    colunas = json.loads(valor)
                except (TypeError, json.JSONDecodeError):
                    continue
                for coluna in colunas:
                    frequencias_features[coluna] = frequencias_features.get(coluna, 0) + 1

    for estrategia, frames in frames_gerais.items():
        if frames:
            geral = pd.concat(frames, ignore_index=True)
            linhas.append(metricas(geral, estrategia, "TODOS"))

    if not linhas:
        raise FileNotFoundError("Nenhuma previsao do piloto encontrada para avaliar")

    comparacao = pd.DataFrame(linhas)
    caminho_comparacao = pastas["relatorios"] / "comparacao_sinais.csv"
    temporario = caminho_comparacao.with_suffix(".csv.tmp")
    comparacao.to_csv(temporario, index=False)
    os.replace(temporario, caminho_comparacao)

    freq = pd.DataFrame(
        sorted(frequencias_features.items(), key=lambda item: (-item[1], item[0])),
        columns=["feature", "quantidade_janelas_anuais"],
    )
    freq.to_csv(pastas["relatorios"] / "frequencia_features.csv", index=False)

    colunas_tela = [
        "ativo",
        "estrategia",
        "observacoes",
        "sinais",
        "precision",
        "retorno_medio_sinal",
        "retorno_por_oportunidade",
        "profit_factor",
    ]
    print("\nComparacao nas mesmas datas:")
    print(comparacao[colunas_tela].to_string(index=False))
    print(f"\nRelatorio salvo em: {caminho_comparacao}")


if __name__ == "__main__":
    main()

