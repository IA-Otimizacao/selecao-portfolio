"""Testes rapidos das partes metodologicas que nao exigem treino completo."""

import numpy as np
import pandas as pd

from config import FEATURES
from treinar import (
    buscar_parametros_economicos,
    selecionar_colunas_corrigida,
    transformar_treino_teste,
)


def base_sintetica():
    rng = np.random.default_rng(42)
    dados = {}
    for indice, coluna in enumerate(FEATURES):
        escala = 1e-4 if coluna.startswith("r") else 1.0 + indice
        dados[coluna] = rng.normal(0, escala, 75)
    dados["r15"] = np.ones(75)
    return pd.DataFrame(dados)


def main():
    base = base_sintetica()
    colunas = selecionar_colunas_corrigida(base.iloc[:60])
    assert "r1" in colunas, "retorno pequeno foi removido por escala"
    assert "r15" not in colunas, "coluna constante deveria ser removida"
    treino, teste = transformar_treino_teste(base.iloc[:60], base.iloc[60:61], colunas)
    assert treino.shape == (60, len(colunas))
    assert teste.shape == (1, len(colunas))
    assert np.isfinite(treino).all() and np.isfinite(teste).all()
    print("OK: retornos pequenos mantidos, constante removida e escala sem leakage")

    # Caso sem sinais suficientes: a resposta correta e ficar em caixa, nao
    # interromper o estudo nem escolher a forca um candidato sem evidencia.
    y_sem_sinais = np.zeros(len(base), dtype=int)
    retornos = np.full(len(base), -0.01, dtype=float)
    decisao, candidatos = buscar_parametros_economicos(
        x=base,
        y=y_sem_sinais,
        retornos=retornos,
        n_jobs=1,
    )
    assert candidatos
    assert decisao["operar"] is False
    assert decisao["params"] is None
    assert decisao["sinais"] == 0
    assert "nenhum candidato" in decisao["motivo"]
    print("OK: regime sem sinais vira decisao auditavel de nao operar")


if __name__ == "__main__":
    main()

