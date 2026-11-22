"""Transforma previsões RF75 em sinais e retornos de operações de até quatro pregões."""

import argparse

import numpy as np
import pandas as pd

from config import (
    ALVO_MULTIPLICADOR,
    ALVO_TEXTO,
    ARQUIVO_SINAIS,
    HORIZONTE_ALVO,
    PASTA_CURATED,
    PASTA_PREDICOES,
    criar_pastas_saida,
)


def calcular_trilha_ativo(base):
    n = len(base)
    rend_decisao = np.zeros(n, dtype=float)
    rend_venda = np.zeros(n, dtype=float)
    dias_posicao = np.zeros(n, dtype=int)
    sinais = base["sinal"].to_numpy(dtype=int)
    opens = base["Open"].to_numpy(dtype=float)
    highs = base["High"].to_numpy(dtype=float)
    closes = base["Close"].to_numpy(dtype=float)
    limite = ALVO_MULTIPLICADOR - 1.0

    # Passo 1: mesma máquina econômica do cálculo monetário. Ela usa o sinal
    # deslocado em um dia e ignora sinais novos enquanto a posição está aberta.
    preco_compra = 0.0
    contador = 0
    for i in range(n):
        sinal_anterior = sinais[i - 1] if i > 0 else 0
        if contador == 0:
            if sinal_anterior == 1:
                preco_compra = opens[i]
                contador = 1
            else:
                continue

        rend_decisao[i] = (highs[i] / preco_compra) - 1.0
        rend_venda[i] = (closes[i] / preco_compra) - 1.0
        if rend_decisao[i] >= limite:
            contador = 0
            preco_compra = 0.0
        else:
            dias_posicao[i] = contador
            contador += 1
            if contador > HORIZONTE_ALVO:
                contador = 0
                preco_compra = 0.0

    # Passo 2: máscara investível usada pelo Markowitz. É deliberadamente uma
    # segunda máquina de estados alimentada pelos retornos calculados acima.
    entrada_liberada = np.zeros(n, dtype=int)
    posicao_aberta = False
    dias = 0
    for i in range(n):
        if i > 0 and not posicao_aberta and sinais[i - 1] == 1:
            posicao_aberta = True
            dias = 1

        if posicao_aberta:
            if rend_decisao[i] >= limite:
                posicao_aberta = False
                dias = 0
            elif dias >= HORIZONTE_ALVO:
                posicao_aberta = False
                dias = 0
            else:
                dias += 1

        entrada_liberada[i] = 0 if posicao_aberta else sinais[i]

    base["entrada_liberada"] = entrada_liberada
    base["rend_decisao"] = rend_decisao
    base["rend_venda"] = rend_venda
    base["dias_posicao_referencia"] = dias_posicao
    return base


def processar_ativo(caminho_predicao):
    ativo = caminho_predicao.name.replace(".csv.gz", "")
    caminho_curated = PASTA_CURATED / f"{ativo}_target_{ALVO_TEXTO}.csv"
    if not caminho_curated.exists():
        raise FileNotFoundError(caminho_curated)

    try:
        pred = pd.read_csv(caminho_predicao)
    except pd.errors.EmptyDataError:
        print(f"  [ignorar] {ativo}: sem histórico suficiente para previsões")
        return None
    if pred.empty:
        print(f"  [ignorar] {ativo}: nenhuma previsão disponível")
        return None
    pred["data"] = pd.to_datetime(pred["data"], errors="coerce")
    pred = pred.rename(columns={"target_pred": "sinal"})
    if {"Open", "High", "Close"}.issubset(pred.columns):
        base = pred[["data", "Open", "High", "Close", "sinal"]].copy()
    else:
        precos = pd.read_csv(
            caminho_curated,
            usecols=["Exchange Date", "Open", "High", "Close"],
        ).rename(columns={"Exchange Date": "data"})
        precos["data"] = pd.to_datetime(precos["data"], errors="coerce")
        primeira_data = pred["data"].min()
        base = precos.loc[precos["data"] >= primeira_data].merge(
            pred[["data", "sinal"]], on="data", how="left"
        )
    for coluna in ["Open", "High", "Close"]:
        base[coluna] = pd.to_numeric(base[coluna], errors="coerce")
    base = base.dropna(subset=["data", "Open", "High", "Close"]).sort_values("data")
    base["sinal"] = pd.to_numeric(base["sinal"], errors="coerce").fillna(0).astype(int)
    base.insert(0, "ativo", ativo)
    return calcular_trilha_ativo(base.reset_index(drop=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ativos", nargs="*")
    args = parser.parse_args()
    criar_pastas_saida()

    caminhos = sorted(PASTA_PREDICOES.glob("*.csv.gz"))
    if args.ativos:
        filtro = {a.upper() for a in args.ativos}
        caminhos = [p for p in caminhos if p.name.replace(".csv.gz", "").upper() in filtro]
    if not caminhos:
        raise FileNotFoundError(
            "Nenhuma previsão local. Execute primeiro 01_treinar_rf75.py."
        )

    partes = []
    for indice, caminho in enumerate(caminhos, start=1):
        parte = processar_ativo(caminho)
        if parte is not None:
            partes.append(parte)
        print(f"  operações: {indice}/{len(caminhos)} - {caminho.name}")

    if not partes:
        raise RuntimeError("Nenhum ativo produziu previsões utilizáveis.")

    final = pd.concat(partes, ignore_index=True).sort_values(["data", "ativo"])
    final.to_csv(ARQUIVO_SINAIS, index=False, compression="gzip")
    print(f"[ok] {ARQUIVO_SINAIS} ({len(final)} linhas)")


if __name__ == "__main__":
    main()
