"""Testa o Markowitz usando o histórico anterior ao primeiro sinal do modelo.

O teste altera somente o calendário de preços disponível para estimar a
covariância. Sinais, defasagem da decisão, alvo, horizonte e simulador de
capital permanecem iguais aos do estudo RF75 target 2% gap 4 original.
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, risk_models


JANELA_COVARIANCIA = 60
CAPITAL_INICIAL = 100.0
ALVO_MULTIPLICADOR = 1.02
HORIZONTE_ALVO = 4
EPSILON = 1e-12


def localizar_projeto():
    candidatos = [Path.cwd().resolve(), *Path(__file__).resolve().parents]
    for candidato in candidatos:
        if (candidato / "data" / "estudos").is_dir():
            return candidato
    raise RuntimeError("Não foi possível localizar a raiz do projeto.")


def pesos_iguais(ativos):
    ativos = list(ativos)
    if not ativos:
        return {}
    peso = 1.0 / len(ativos)
    return {ativo: peso for ativo in ativos}


def normalizar_pesos(pesos):
    limpos = {ativo: max(0.0, float(valor)) for ativo, valor in pesos.items()}
    soma = sum(limpos.values())
    if soma <= EPSILON:
        return {}
    return {ativo: valor / soma for ativo, valor in limpos.items() if valor > EPSILON}


def otimizar(precos_historicos, ativos_selecionados):
    """Replica a otimização oficial e devolve também a janela auditada."""
    if not ativos_selecionados:
        return {}, "sem_ativos", pd.DataFrame()
    if len(ativos_selecionados) == 1:
        return {ativos_selecionados[0]: 1.0}, "ativo_unico", pd.DataFrame()

    dados = precos_historicos[ativos_selecionados].tail(JANELA_COVARIANCIA).copy()
    dados = dados.dropna(axis=1, thresh=JANELA_COVARIANCIA).ffill().dropna()
    ativos_validos = list(dados.columns)
    if len(dados) < JANELA_COVARIANCIA or len(ativos_validos) < 2:
        fallback = ativos_validos or ativos_selecionados
        return pesos_iguais(fallback), "pesos_iguais_historico_insuficiente", dados

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cov = risk_models.sample_cov(dados)
            fronteira = EfficientFrontier(None, cov, weight_bounds=(0, 1))
            pesos = normalizar_pesos(fronteira.min_volatility())
        return pesos or pesos_iguais(ativos_validos), "min_variancia", dados
    except Exception:
        return pesos_iguais(ativos_validos), "pesos_iguais_falha_otimizador", dados


def simular_capital(operacoes, pesos):
    operacoes = operacoes.copy()
    pesos = pesos.copy()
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

    for data in datas:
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

        capital_retido = sum(posicao["capital"] for posicao in posicoes.values())
        capital_total = capital_disponivel + capital_retido
        registros.append(
            {
                "data": pd.Timestamp(data).strftime("%Y-%m-%d"),
                "status_markowitz": status_por_data.get(data, ""),
                "capital_disponivel_inicio": capital_inicio,
                "capital_alocado_novo": alocado,
                "capital_disponivel_fim": capital_disponivel,
                "capital_retido": capital_retido,
                "capital_total_corrigido": capital_total,
                "retorno_diario": capital_total / capital_total_anterior - 1.0,
                "posicoes_abertas": len(posicoes),
                "fechamentos_target": fechamentos_target,
                "fechamentos_limite": fechamentos_limite,
            }
        )
        capital_total_anterior = capital_total

    return pd.DataFrame(registros)


def drawdown_maximo(serie):
    serie = pd.to_numeric(serie, errors="coerce").dropna()
    return float((serie / serie.cummax() - 1.0).min() * 100)


def main():
    global JANELA_COVARIANCIA

    projeto = localizar_projeto()
    sys.path.insert(0, str(projeto / "correcao_deslocamento"))
    from util import carregar_precos_validos_refinitiv

    raiz_padrao = projeto / "data" / "estudos" / "rf75_target2_gap4_original"
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", default=str(raiz_padrao))
    parser.add_argument("--janela-covariancia", type=int, default=60)
    args = parser.parse_args()
    if args.janela_covariancia < 2:
        raise ValueError("A janela de covariância deve ter pelo menos 2 pregões.")
    JANELA_COVARIANCIA = args.janela_covariancia

    raiz = Path(args.raiz).expanduser().resolve()
    resultados = raiz / "resultados"
    arquivo_operacoes = resultados / "02_operacoes" / "rf75_target_1_02_sinais_operacoes.csv.gz"
    arquivo_pesos_original = resultados / "03_markowitz" / "rf75_target_1_02_pesos_min_variancia.csv.gz"
    arquivo_capital_original = resultados / "04_capital" / "rf75_target_1_02_capital_corrigido.csv"
    pasta_precos = projeto / "data" / "pre_process" / "raw" / "refinitiv"
    sufixo_janela = "" if JANELA_COVARIANCIA == 60 else f"_janela{JANELA_COVARIANCIA}"
    pasta_saida = (
        resultados
        / "04_capital"
        / "auditoria"
        / f"teste_historico_previo_markowitz{sufixo_janela}"
    )
    pasta_saida.mkdir(parents=True, exist_ok=True)

    for caminho in (arquivo_operacoes, arquivo_pesos_original, arquivo_capital_original):
        if not caminho.exists():
            raise FileNotFoundError(caminho)

    operacoes = pd.read_csv(
        arquivo_operacoes,
        usecols=["data", "ativo", "entrada_liberada", "Close", "rend_decisao", "rend_venda"],
    )
    operacoes["data"] = pd.to_datetime(operacoes["data"], errors="coerce")
    operacoes = operacoes.dropna(subset=["data", "ativo"])
    sinais = (
        operacoes.pivot(index="data", columns="ativo", values="entrada_liberada")
        .sort_index()
        .fillna(0)
        .astype(int)
    )

    series_close = []
    for ativo in sinais.columns:
        caminho = pasta_precos / f"{ativo}.csv"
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
        raise RuntimeError("Nenhum preço bruto válido foi encontrado.")

    precos_brutos = pd.concat(series_close, axis=1).sort_index()
    primeira_data_sinal = sinais.index.min()
    datas_anteriores = precos_brutos.index[precos_brutos.index < primeira_data_sinal]
    calendario = datas_anteriores.union(sinais.index)
    precos_expandidos = precos_brutos.reindex(calendario).sort_index()

    registros_pesos = []
    registros_janela = []
    datas_sinais = list(sinais.index)
    for i, data in enumerate(datas_sinais):
        if i == 0:
            pesos, status, dados = {}, "sem_pesos", pd.DataFrame()
            ativos = []
            data_sinal = pd.NaT
        else:
            data_sinal = datas_sinais[i - 1]
            ativos = sinais.columns[sinais.loc[data_sinal].eq(1)].tolist()
            historico = precos_expandidos.loc[precos_expandidos.index < data]
            pesos, status, dados = otimizar(historico, ativos)

        if pesos:
            registros_pesos.extend(
                {"data": data, "ativo": ativo, "peso": peso, "status": status}
                for ativo, peso in pesos.items()
            )
        else:
            registros_pesos.append({"data": data, "ativo": "", "peso": 0.0, "status": status})

        registros_janela.append(
            {
                "data_decisao": data,
                "data_sinal_utilizado": data_sinal,
                "primeira_data_covariancia": dados.index.min() if not dados.empty else pd.NaT,
                "ultima_data_covariancia": dados.index.max() if not dados.empty else pd.NaT,
                "observacoes_covariancia": len(dados),
                "ativos_sinal_1": len(ativos),
                "ativos_validos_covariancia": len(dados.columns),
                "status": status,
            }
        )
        if (i + 1) % 500 == 0 or i + 1 == len(datas_sinais):
            print(f"  teste Markowitz: {i + 1}/{len(datas_sinais)} - {data.date()} - {status}")

    pesos_teste = pd.DataFrame(registros_pesos)
    auditoria_janela = pd.DataFrame(registros_janela)
    capital_teste = simular_capital(operacoes, pesos_teste)

    capital_original = pd.read_csv(arquivo_capital_original)
    curva = capital_original[["data", "capital_total_corrigido"]].rename(
        columns={"capital_total_corrigido": "capital_original_sem_historico_previo"}
    ).merge(
        capital_teste[["data", "capital_total_corrigido"]].rename(
            columns={"capital_total_corrigido": "capital_teste_com_historico_previo"}
        ),
        on="data",
        how="outer",
    ).sort_values("data")
    curva["diferenca_capital"] = (
        curva["capital_teste_com_historico_previo"]
        - curva["capital_original_sem_historico_previo"]
    )

    pesos_original = pd.read_csv(arquivo_pesos_original)
    status_original = pesos_original.groupby("data")["status"].first()
    status_teste = pesos_teste.assign(data=lambda x: x["data"].dt.strftime("%Y-%m-%d")).groupby("data")["status"].first()
    primeira_mv_original = status_original[status_original.eq("min_variancia")].index.min()
    primeira_mv_teste = status_teste[status_teste.eq("min_variancia")].index.min()
    final_original = float(capital_original["capital_total_corrigido"].iloc[-1])
    final_teste = float(capital_teste["capital_total_corrigido"].iloc[-1])
    resumo = pd.DataFrame(
        [
            {
                "cenario": "original_sem_historico_anterior_ao_primeiro_sinal",
                "janela_covariancia": 60,
                "primeira_data_min_variancia": primeira_mv_original,
                "dias_pesos_iguais_historico_insuficiente": int(status_original.eq("pesos_iguais_historico_insuficiente").sum()),
                "capital_final": final_original,
                "diferenca_capital_final_vs_original": 0.0,
                "drawdown_maximo_pct": drawdown_maximo(capital_original["capital_total_corrigido"]),
            },
            {
                "cenario": f"teste_com_historico_previo_janela_{JANELA_COVARIANCIA}",
                "janela_covariancia": JANELA_COVARIANCIA,
                "primeira_data_min_variancia": primeira_mv_teste,
                "dias_pesos_iguais_historico_insuficiente": int(status_teste.eq("pesos_iguais_historico_insuficiente").sum()),
                "capital_final": final_teste,
                "diferenca_capital_final_vs_original": final_teste - final_original,
                "drawdown_maximo_pct": drawdown_maximo(capital_teste["capital_total_corrigido"]),
            },
        ]
    )

    arquivo_pesos = pasta_saida / "pesos_min_variancia_com_historico_previo.csv.gz"
    arquivo_janela = pasta_saida / "auditoria_janela_covariancia.csv"
    arquivo_capital = pasta_saida / "capital_com_historico_previo.csv"
    arquivo_curva = pasta_saida / "curvas_capital_original_vs_historico_previo.csv"
    arquivo_resumo = pasta_saida / "resumo_teste_historico_previo.csv"
    pesos_teste.to_csv(arquivo_pesos, index=False, compression="gzip")
    auditoria_janela.to_csv(arquivo_janela, index=False)
    capital_teste.to_csv(arquivo_capital, index=False)
    curva.to_csv(arquivo_curva, index=False)
    resumo.to_csv(arquivo_resumo, index=False)

    print("\nResumo:")
    print(resumo.to_string(index=False))
    for caminho in (arquivo_pesos, arquivo_janela, arquivo_capital, arquivo_curva, arquivo_resumo):
        print(f"[ok] {caminho}")


if __name__ == "__main__":
    main()
