"""Verificacoes pequenas do pos-processamento; nao grava na raiz oficial."""

from __future__ import annotations

import random

import pandas as pd

from config import JANELAS, TARGETS, TECNICAS
from gerar_sinais import construir_sinais, mapear_precision_causal
from teste_sinais import main as testar_regras_sinais, montar_sintetico


def testar_regras_votacao() -> None:
    base = montar_sintetico()

    # O total so pode ligar quando os nove componentes votam positivo.
    todos = base.copy()
    todos["target_pred"] = 1
    linha_total = construir_sinais(todos).iloc[0]
    assert linha_total["votos_positivos"] == 9
    assert linha_total["ensemble_total"] == 1

    # Cinco votos de apenas duas familias nao satisfazem o parcial. O teste
    # importado abaixo tambem prova o caso positivo: 5/9 com as tres familias.
    sem_svc = base.copy()
    sem_svc["target_pred"] = 0
    componentes_positivos = {
        "RNA_60", "RNA_75", "RNA_90", "RandomForest_60", "RandomForest_75",
    }
    sem_svc.loc[
        sem_svc["componente"].isin(componentes_positivos), "target_pred"
    ] = 1
    linha_parcial = construir_sinais(sem_svc).iloc[0]
    assert linha_parcial["votos_positivos"] == 5
    assert linha_parcial["ensemble_parcial"] == 0


def testar_mapeamento_ordinal_causal() -> None:
    entradas = []
    saidas = []
    for target in TARGETS:
        for janela in JANELAS:
            for tecnica in TECNICAS:
                for ordem in range(2):
                    data_inicio = pd.Timestamp("2019-01-02") + pd.offsets.BDay(ordem)
                    data_final = data_inicio + pd.offsets.BDay(janela - 1)
                    data_oos = data_final + pd.offsets.BDay(5)
                    entradas.append(
                        {
                            "ativo": "TESTE3",
                            "target": target,
                            "janela": janela,
                            "tecnica": tecnica,
                            "data_inicio_janela": data_inicio,
                            "data_final_janela": data_final,
                            "precision": 0.60 + 0.10 * ordem,
                        }
                    )
                    saidas.append(
                        {
                            "ativo": "TESTE3",
                            "target": target,
                            "janela": janela,
                            "tecnica": tecnica,
                            "data": data_oos,
                            "target_real": ordem,
                            "target_pred": ordem,
                            "resultado_real": 0.02 if ordem else -0.01,
                        }
                    )

    # A associacao nao pode depender da ordem fisica do CSV.
    random.Random(42).shuffle(entradas)
    random.Random(43).shuffle(saidas)
    mapeado = mapear_precision_causal(
        pd.DataFrame(entradas), pd.DataFrame(saidas)
    )
    assert len(mapeado) == len(saidas)
    assert (mapeado["data_final_janela"] < mapeado["data"]).all()
    por_ordem = mapeado.groupby("ordem")["precision"].unique().to_dict()
    assert por_ordem[0].tolist() == [0.60]
    assert por_ordem[1].tolist() == [0.70]


def main() -> None:
    testar_regras_votacao()
    testar_mapeamento_ordinal_causal()
    testar_regras_sinais()

    # O modulo de capital possui um self-test proprio para a maquina de quatro
    # dias e para as tres formas de alocacao.
    from simular_capital import self_test as testar_capital

    testar_capital()
    print("SMOKE_OK: causalidade, votos, operacao, 1/n, Sharpe75 e MV75")


if __name__ == "__main__":
    main()
