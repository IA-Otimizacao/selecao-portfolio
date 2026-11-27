"""Smoke tests pequenos; nao executam o experimento nem gravam resultados."""

import numpy as np
import pandas as pd

from comum import (
    ajustar_e_prever,
    features_por_ano,
    indices_validacao_mensal,
    selecionar_features,
)
from config import CONFIGURACOES_RF, FEATURES, GAP, JANELA


def base_sintetica():
    rng = np.random.default_rng(42)
    n = 420
    datas = pd.bdate_range("2014-01-02", periods=n)
    dados = {"Exchange Date": datas}
    for indice, coluna in enumerate(FEATURES):
        escala = 1e-4 if coluna.startswith("r") else indice + 1.0
        dados[coluna] = rng.normal(0, escala, n)
    dados["r15"] = 1.0
    dados["target"] = rng.integers(0, 2, n)
    dados["resultado_real"] = rng.normal(0, 0.02, n)
    dados["Open"] = 10.0
    dados["High"] = 10.2
    dados["Close"] = 10.1
    return pd.DataFrame(dados)


def main():
    base = base_sintetica()
    colunas = selecionar_features(base.iloc[:JANELA])
    assert "r1" in colunas, "retorno pequeno nao pode ser removido pela escala"
    assert "r15" not in colunas, "feature constante deveria ser removida"

    x_treino = base.loc[: JANELA - 1, FEATURES]
    y_treino = base.loc[: JANELA - 1, "target"].to_numpy()
    x_teste = base.loc[[JANELA + GAP], FEATURES]
    prob, pred, usadas = ajustar_e_prever(
        x_treino,
        y_treino,
        x_teste,
        CONFIGURACOES_RF[0]["params"],
        n_jobs=1,
        colunas_fixadas=colunas,
    )
    assert len(prob) == len(pred) == 1
    assert 0 <= prob[0] <= 1
    assert usadas == colunas

    indices = indices_validacao_mensal(base, "2015-01-01", "2015-08-31")
    assert indices
    assert len({base.at[i, "Exchange Date"].to_period("M") for i in indices}) == len(indices)
    mapa = features_por_ano(base, indices)
    assert set(mapa) == {2015}
    assert "r15" not in mapa[2015]
    print("OK: selecao anual, gap4, RF regularizado e amostragem mensal validados")


if __name__ == "__main__":
    main()

