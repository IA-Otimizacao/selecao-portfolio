"""Calcula diariamente pesos long-only de Markowitz com mínima variância."""

import warnings

import pandas as pd
from pypfopt import EfficientFrontier, risk_models

from config import (
    ARQUIVO_PESOS,
    ARQUIVO_SINAIS,
    JANELA_COVARIANCIA,
    PASTA_PRECOS,
    USAR_HISTORICO_PREVIO_MARKOWITZ,
    criar_pastas_saida,
)
from util import carregar_precos_validos_refinitiv, normalizar_pesos, pesos_iguais


def otimizar(precos_historicos, ativos_selecionados):
    if not ativos_selecionados:
        return {}, "sem_ativos"
    if len(ativos_selecionados) == 1:
        return {ativos_selecionados[0]: 1.0}, "ativo_unico"

    dados = precos_historicos[ativos_selecionados].tail(JANELA_COVARIANCIA).copy()
    dados = dados.dropna(axis=1, thresh=JANELA_COVARIANCIA).ffill().dropna()
    ativos_validos = list(dados.columns)
    if len(dados) < JANELA_COVARIANCIA or len(ativos_validos) < 2:
        fallback = ativos_validos or ativos_selecionados
        return pesos_iguais(fallback), "pesos_iguais_historico_insuficiente"

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cov = risk_models.sample_cov(dados)
            fronteira = EfficientFrontier(None, cov, weight_bounds=(0, 1))
            pesos = normalizar_pesos(fronteira.min_volatility())
        return pesos or pesos_iguais(ativos_validos), "min_variancia"
    except Exception:
        return pesos_iguais(ativos_validos), "pesos_iguais_falha_otimizador"


def main():
    criar_pastas_saida()
    if not ARQUIVO_SINAIS.exists():
        raise FileNotFoundError(
            f"Arquivo ausente: {ARQUIVO_SINAIS}. Execute 02_preparar_operacoes.py."
        )

    operacoes = pd.read_csv(
        ARQUIVO_SINAIS,
        usecols=["data", "ativo", "entrada_liberada", "Close"],
    )
    operacoes["data"] = pd.to_datetime(operacoes["data"], errors="coerce")
    operacoes = operacoes.dropna(subset=["data", "ativo"])

    sinais = (
        operacoes.pivot(index="data", columns="ativo", values="entrada_liberada")
        .sort_index()
        .fillna(0)
        .astype(int)
    )
    # A otimização usa preços brutos válidos. `curated` contém preenchimentos para
    # alinhar calendários; usá-los aqui daria volatilidade artificialmente zero a
    # ativos já sem negociação e faria o otimizador concentrar 100% neles.
    series_close = []
    for ativo in sinais.columns:
        caminho = PASTA_PRECOS / f"{ativo}.csv"
        if not caminho.exists():
            continue
        bruto = carregar_precos_validos_refinitiv(caminho)
        serie = bruto[["Exchange Date", "Close"]].rename(
            columns={"Exchange Date": "data", "Close": ativo}
        )
        serie["data"] = pd.to_datetime(serie["data"], errors="coerce")
        serie[ativo] = pd.to_numeric(serie[ativo], errors="coerce")
        serie = serie.dropna().drop_duplicates("data", keep="last").set_index("data")
        series_close.append(serie)
    if not series_close:
        raise RuntimeError("Nenhum preço bruto válido foi encontrado para o Markowitz.")
    precos_brutos = pd.concat(series_close, axis=1).sort_index()
    if USAR_HISTORICO_PREVIO_MARKOWITZ:
        datas_anteriores = precos_brutos.index[precos_brutos.index < sinais.index.min()]
        calendario = datas_anteriores.union(sinais.index)
        precos = precos_brutos.reindex(calendario).sort_index()
    else:
        precos = precos_brutos.reindex(sinais.index).sort_index()

    registros = []
    datas_decisao = list(sinais.index)
    for i, data in enumerate(datas_decisao):
        if i == 0:
            pesos, status = {}, "sem_pesos"
        else:
            ativos = sinais.columns[sinais.iloc[i - 1].eq(1)].tolist()
            historico = precos.loc[precos.index < data]
            pesos, status = otimizar(historico, ativos)

        if pesos:
            registros.extend(
                {"data": data, "ativo": ativo, "peso": peso, "status": status}
                for ativo, peso in pesos.items()
            )
        else:
            registros.append({"data": data, "ativo": "", "peso": 0.0, "status": status})

        if (i + 1) % 250 == 0 or i + 1 == len(datas_decisao):
            print(f"  Markowitz: {i + 1}/{len(datas_decisao)} - {data.date()} - {status}")

    pd.DataFrame(registros).to_csv(ARQUIVO_PESOS, index=False, compression="gzip")
    print(f"[ok] {ARQUIVO_PESOS} ({len(registros)} linhas)")


if __name__ == "__main__":
    main()
