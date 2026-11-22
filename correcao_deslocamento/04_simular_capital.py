"""Simula o capital da carteira RF75 + mínima variância, sem importar código legado."""

import numpy as np
import pandas as pd

from config import (
    ALVO_MULTIPLICADOR,
    ARQUIVO_CAPITAL_CORRIGIDO,
    ARQUIVO_PESOS,
    ARQUIVO_SINAIS,
    CAPITAL_INICIAL,
    HORIZONTE_ALVO,
    criar_pastas_saida,
)
from util import normalizar_pesos


EPSILON = 1e-12


def main():
    criar_pastas_saida()
    for caminho in [ARQUIVO_SINAIS, ARQUIVO_PESOS]:
        if not caminho.exists():
            raise FileNotFoundError(f"Arquivo ausente: {caminho}")

    operacoes = pd.read_csv(
        ARQUIVO_SINAIS,
        usecols=["data", "ativo", "rend_decisao", "rend_venda"],
    )
    pesos = pd.read_csv(ARQUIVO_PESOS)
    operacoes["data"] = pd.to_datetime(operacoes["data"], errors="coerce")
    pesos["data"] = pd.to_datetime(pesos["data"], errors="coerce")
    datas = sorted(pesos["data"].dropna().unique())

    retornos_por_data = {
        data: grupo.set_index("ativo")[["rend_decisao", "rend_venda"]].to_dict("index")
        for data, grupo in operacoes.groupby("data")
    }
    pesos_por_data = {
        data: {
            str(linha.ativo): float(linha.peso)
            for linha in grupo.itertuples()
            if pd.notna(linha.ativo) and str(linha.ativo) and float(linha.peso) > EPSILON
        }
        for data, grupo in pesos.groupby("data")
    }
    status_por_data = pesos.groupby("data")["status"].first().to_dict()

    capital_disponivel = CAPITAL_INICIAL
    capital_total_anterior = CAPITAL_INICIAL
    posicoes = {}
    registros = []
    limite = ALVO_MULTIPLICADOR - 1.0

    for indice, data in enumerate(datas, start=1):
        capital_inicio = capital_disponivel
        pesos_dia = pesos_por_data.get(data, {})
        livres = {ativo: peso for ativo, peso in pesos_dia.items() if ativo not in posicoes}
        pesos_alocacao = normalizar_pesos(livres)
        alocado = 0.0

        for ativo, peso in pesos_alocacao.items():
            valor = capital_inicio * peso
            posicoes[ativo] = {"capital": valor, "dias": 1}
            alocado += valor
        capital_disponivel -= alocado

        fechamentos_target = 0
        fechamentos_limite = 0
        retornos_dia = retornos_por_data.get(data, {})

        for ativo in list(posicoes):
            posicao = posicoes[ativo]
            retorno = retornos_dia.get(ativo, {"rend_decisao": 0.0, "rend_venda": 0.0})
            decisao = float(retorno["rend_decisao"])
            venda = float(retorno["rend_venda"])

            if decisao >= limite:
                capital_disponivel += posicao["capital"] * ALVO_MULTIPLICADOR
                del posicoes[ativo]
                fechamentos_target += 1
            elif posicao["dias"] >= HORIZONTE_ALVO:
                capital_disponivel += posicao["capital"] * (1.0 + venda)
                del posicoes[ativo]
                fechamentos_limite += 1
            else:
                posicao["dias"] += 1

        capital_retido = sum(p["capital"] for p in posicoes.values())
        capital_total = capital_disponivel + capital_retido
        retorno_dia = capital_total / capital_total_anterior - 1.0
        registros.append(
            {
                "data": pd.Timestamp(data).strftime("%Y-%m-%d"),
                "status_markowitz": status_por_data.get(data, ""),
                "capital_disponivel_inicio": capital_inicio,
                "capital_alocado_novo": alocado,
                "capital_disponivel_fim": capital_disponivel,
                "capital_retido": capital_retido,
                "capital_total_corrigido": capital_total,
                "retorno_diario": retorno_dia,
                "posicoes_abertas": len(posicoes),
                "fechamentos_target": fechamentos_target,
                "fechamentos_limite": fechamentos_limite,
            }
        )
        capital_total_anterior = capital_total

        if indice % 500 == 0 or indice == len(datas):
            print(f"  capital: {indice}/{len(datas)} - {pd.Timestamp(data).date()} - {capital_total:.2f}")

    pd.DataFrame(registros).to_csv(ARQUIVO_CAPITAL_CORRIGIDO, index=False)
    print(f"[ok] {ARQUIVO_CAPITAL_CORRIGIDO}")


if __name__ == "__main__":
    main()
