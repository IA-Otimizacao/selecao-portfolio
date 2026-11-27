"""Reconcilia o RF75/2% novo com o estudo isolado usado como referencia."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


PASTA_SCRIPT = Path(__file__).resolve().parent
PROJETO = PASTA_SCRIPT.parents[1]
EXPERIMENTO = PROJETO / "data" / "experimentos" / "correcao_deslocamento_completo"
ESTUDO_ANTERIOR = PROJETO / "data" / "estudos" / "rf75_target2_gap4_original"


def salvar_csv(df: pd.DataFrame, caminho: Path) -> None:
    temporario = caminho.with_name(caminho.name + ".tmp")
    df.to_csv(temporario, index=False)
    os.replace(temporario, caminho)


def salvar_json(conteudo: dict, caminho: Path) -> None:
    temporario = caminho.with_name(caminho.name + ".tmp")
    temporario.write_text(
        json.dumps(conteudo, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporario, caminho)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz-experimento", default=str(EXPERIMENTO))
    parser.add_argument("--raiz-estudo-anterior", default=str(ESTUDO_ANTERIOR))
    args = parser.parse_args()

    raiz = Path(args.raiz_experimento).expanduser().resolve()
    anterior = Path(args.raiz_estudo_anterior).expanduser().resolve()
    pos = raiz / "data" / "pos_processamento_corrigido"
    pasta_sinais = pos / "02_sinais"
    pasta_auditoria = pos / "01_auditoria"
    pasta_pred_anterior = anterior / "resultados" / "01_predicoes"
    pasta_auditoria.mkdir(parents=True, exist_ok=True)

    registros = []
    for caminho_novo in sorted(pasta_sinais.glob("*.csv.gz")):
        ativo = caminho_novo.name.removesuffix(".csv.gz")
        caminho_antigo = pasta_pred_anterior / f"{ativo}.csv.gz"
        if not caminho_antigo.exists():
            raise FileNotFoundError(caminho_antigo)
        novo = pd.read_csv(
            caminho_novo, usecols=["target", "data", "RandomForest_75"]
        )
        novo = novo.loc[
            np.isclose(pd.to_numeric(novo["target"]), 1.02),
            ["data", "RandomForest_75"],
        ].dropna()
        antigo = pd.read_csv(
            caminho_antigo, usecols=["data", "target_pred"]
        )
        combinado = antigo.merge(novo, on="data", how="outer", indicator=True)
        comum = combinado.loc[combinado["_merge"].eq("both")].copy()
        iguais = comum["target_pred"].astype(int).eq(
            comum["RandomForest_75"].astype(int)
        )
        somente_antigo = combinado.loc[combinado["_merge"].eq("left_only")]
        registros.append(
            {
                "ativo": ativo,
                "sinais_comparados": int(len(comum)),
                "sinais_iguais": int(iguais.sum()),
                "sinais_divergentes": int((~iguais).sum()),
                "linhas_antigas_sem_futuro": int(len(somente_antigo)),
                "sinais_positivos_antigos_sem_futuro": int(
                    somente_antigo["target_pred"].fillna(0).astype(int).sum()
                ),
                "linhas_novas_sem_correspondencia": int(
                    combinado["_merge"].eq("right_only").sum()
                ),
            }
        )

    detalhe = pd.DataFrame(registros).sort_values("ativo")
    sinais_comparados = int(detalhe["sinais_comparados"].sum())
    sinais_iguais = int(detalhe["sinais_iguais"].sum())
    resumo = {
        "cenario": "RandomForest_75_target_1.02_MV75",
        "ativos_comparados": int(len(detalhe)),
        "sinais_observaveis_comparados": sinais_comparados,
        "sinais_observaveis_iguais": sinais_iguais,
        "sinais_observaveis_divergentes": int(
            detalhe["sinais_divergentes"].sum()
        ),
        "coincidencia_sinais_pct": (
            100.0 * sinais_iguais / sinais_comparados
            if sinais_comparados else None
        ),
        "linhas_antigas_finais_sem_quatro_pregoes": int(
            detalhe["linhas_antigas_sem_futuro"].sum()
        ),
        "sinais_positivos_antigos_nessa_cauda": int(
            detalhe["sinais_positivos_antigos_sem_futuro"].sum()
        ),
        "linhas_novas_sem_correspondencia": int(
            detalhe["linhas_novas_sem_correspondencia"].sum()
        ),
    }

    capital_novo = (
        pos / "05_capital" / "RandomForest_75__target_1_02.csv"
    )
    capital_antigo = (
        anterior
        / "resultados"
        / "04_capital"
        / "auditoria"
        / "teste_historico_previo_markowitz_janela75"
        / "capital_com_historico_previo.csv"
    )
    if capital_novo.exists() and capital_antigo.exists():
        novo = pd.read_csv(capital_novo)
        antigo = pd.read_csv(capital_antigo)
        final_novo = float(novo["capital_total"].iloc[-1])
        final_antigo = float(antigo["capital_total_corrigido"].iloc[-1])
        resumo.update(
            {
                "capital_final_referencia_anterior": final_antigo,
                "capital_final_novo": final_novo,
                "diferenca_capital": final_novo - final_antigo,
                "posicoes_abertas_no_final_anterior": int(
                    antigo["posicoes_abertas"].iloc[-1]
                ),
                "posicoes_abertas_no_final_novo": int(
                    novo["posicoes_abertas"].iloc[-1]
                ),
                "interpretacao": (
                    "As previsoes observaveis sao reconciliadas separadamente. "
                    "O novo capital remove as quatro caudas sem futuro de cada "
                    "ativo e exige liquidacao de todas as posicoes."
                ),
            }
        )

    caminho_detalhe = pasta_auditoria / "reconciliacao_rf75_target2_por_ativo.csv"
    caminho_resumo = pasta_auditoria / "reconciliacao_rf75_target2_resumo.json"
    salvar_csv(detalhe, caminho_detalhe)
    salvar_json(resumo, caminho_resumo)
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print(f"Detalhe: {caminho_detalhe}")
    print(f"Resumo: {caminho_resumo}")


if __name__ == "__main__":
    main()
