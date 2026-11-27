"""Reconstrói a trilha auditável de pesos, alocações e encerramentos do estudo RF75."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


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


def normalizar_pesos(pesos):
    limpos = {ativo: max(0.0, float(valor)) for ativo, valor in pesos.items()}
    soma = sum(limpos.values())
    if soma <= EPSILON:
        return {}
    return {ativo: valor / soma for ativo, valor in limpos.items() if valor > EPSILON}


def main():
    global HORIZONTE_ALVO

    projeto = localizar_projeto()
    raiz_padrao = projeto / "data" / "estudos" / "rf75_target2_gap4_original"

    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", default=str(raiz_padrao))
    parser.add_argument("--horizonte", type=int, default=4)
    args = parser.parse_args()
    HORIZONTE_ALVO = args.horizonte

    raiz = Path(args.raiz).expanduser().resolve()
    resultados = raiz / "resultados"
    arquivo_operacoes = (
        resultados / "02_operacoes" / "rf75_target_1_02_sinais_operacoes.csv.gz"
    )
    arquivo_pesos = (
        resultados / "03_markowitz" / "rf75_target_1_02_pesos_min_variancia.csv.gz"
    )
    arquivo_capital = (
        resultados / "04_capital" / "rf75_target_1_02_capital_corrigido.csv"
    )
    pasta_saida = resultados / "04_capital" / "auditoria"
    arquivo_decisoes = pasta_saida / "auditoria_decisoes_alocacao.csv"
    arquivo_posicoes = pasta_saida / "auditoria_posicoes.csv"

    for caminho in (arquivo_operacoes, arquivo_pesos, arquivo_capital):
        if not caminho.exists():
            raise FileNotFoundError(caminho)

    operacoes = pd.read_csv(
        arquivo_operacoes,
        usecols=[
            "data", "ativo", "Open", "High", "Close", "rend_decisao", "rend_venda"
        ],
    )
    pesos = pd.read_csv(arquivo_pesos)
    capital_referencia = pd.read_csv(arquivo_capital)

    operacoes["data"] = pd.to_datetime(operacoes["data"], errors="coerce")
    pesos["data"] = pd.to_datetime(pesos["data"], errors="coerce")
    capital_referencia["data"] = pd.to_datetime(
        capital_referencia["data"], errors="coerce"
    )

    datas = sorted(pesos["data"].dropna().unique())
    retornos_por_data = {
        data: grupo.set_index("ativo")[
            ["Open", "High", "Close", "rend_decisao", "rend_venda"]
        ].to_dict("index")
        for data, grupo in operacoes.groupby("data")
    }
    pesos_por_data = {
        data: {
            str(linha.ativo): float(linha.peso)
            for linha in grupo.itertuples()
            if pd.notna(linha.ativo)
            and str(linha.ativo)
            and float(linha.peso) > EPSILON
        }
        for data, grupo in pesos.groupby("data")
    }
    status_por_data = pesos.groupby("data")["status"].first().to_dict()

    capital_disponivel = CAPITAL_INICIAL
    capital_total_anterior = CAPITAL_INICIAL
    posicoes_abertas = {}
    sequencia_posicao = 0
    decisoes = []
    posicoes = []
    indice_posicao = {}
    reconciliacao_diaria = []
    limite = ALVO_MULTIPLICADOR - 1.0

    for data in datas:
        data_texto = pd.Timestamp(data).strftime("%Y-%m-%d")
        capital_disponivel_inicio = capital_disponivel
        capital_total_inicio = capital_total_anterior
        pesos_dia = pesos_por_data.get(data, {})
        abertos_no_inicio = set(posicoes_abertas)
        livres = {
            ativo: peso
            for ativo, peso in pesos_dia.items()
            if ativo not in posicoes_abertas
        }
        pesos_efetivos = normalizar_pesos(livres)
        quantidade_pesos_markowitz = len(pesos_dia)
        quantidade_ativos_livres = len(livres)
        dados_mercado_dia = retornos_por_data.get(data, {})

        for ativo, peso_markowitz in pesos_dia.items():
            peso_efetivo = pesos_efetivos.get(ativo, 0.0)
            valor_investido = capital_disponivel_inicio * peso_efetivo
            mercado = dados_mercado_dia.get(ativo, {})
            decisoes.append(
                {
                    "data": data_texto,
                    "ativo": ativo,
                    "Open": mercado.get("Open", np.nan),
                    "High": mercado.get("High", np.nan),
                    "Close": mercado.get("Close", np.nan),
                    "status_markowitz": status_por_data.get(data, ""),
                    "peso_markowitz_original": peso_markowitz,
                    "posicao_ja_aberta_no_inicio": int(ativo in abertos_no_inicio),
                    "elegivel_para_nova_alocacao": int(ativo in livres),
                    "peso_efetivo_apos_renormalizacao": peso_efetivo,
                    "capital_total_inicio_dia": capital_total_inicio,
                    "capital_disponivel_inicio_dia": capital_disponivel_inicio,
                    "valor_investido_novo": valor_investido,
                    "percentual_capital_total_investido": (
                        valor_investido / capital_total_inicio
                        if abs(capital_total_inicio) > EPSILON
                        else np.nan
                    ),
                    "quantidade_ativos_com_peso_markowitz": quantidade_pesos_markowitz,
                    "quantidade_ativos_livres_para_alocar": quantidade_ativos_livres,
                }
            )

        total_alocado = 0.0
        for ativo, peso_efetivo in pesos_efetivos.items():
            sequencia_posicao += 1
            id_posicao = f"{ativo}_{sequencia_posicao:07d}"
            valor_investido = capital_disponivel_inicio * peso_efetivo
            mercado_entrada = dados_mercado_dia.get(ativo, {})
            posicoes_abertas[ativo] = {
                "id_posicao": id_posicao,
                "capital": valor_investido,
                "dias": 1,
            }
            indice_posicao[id_posicao] = len(posicoes)
            posicoes.append(
                {
                    "id_posicao": id_posicao,
                    "ativo": ativo,
                    "data_entrada": data_texto,
                    "status_markowitz_entrada": status_por_data.get(data, ""),
                    "peso_markowitz_original": pesos_dia[ativo],
                    "peso_efetivo_apos_renormalizacao": peso_efetivo,
                    "capital_total_inicio_dia": capital_total_inicio,
                    "capital_disponivel_inicio_dia": capital_disponivel_inicio,
                    "valor_investido": valor_investido,
                    "Open_entrada": mercado_entrada.get("Open", np.nan),
                    "High_entrada": mercado_entrada.get("High", np.nan),
                    "Close_entrada": mercado_entrada.get("Close", np.nan),
                    "data_saida": pd.NA,
                    "Open_saida": pd.NA,
                    "High_saida": pd.NA,
                    "Close_saida": pd.NA,
                    "motivo_saida": pd.NA,
                    "dias_posicao": pd.NA,
                    "retorno_aplicado": pd.NA,
                    "valor_resgate": pd.NA,
                    "lucro_prejuizo": pd.NA,
                }
            )
            total_alocado += valor_investido

        capital_disponivel -= total_alocado
        retornos_dia = dados_mercado_dia

        for ativo in list(posicoes_abertas):
            posicao = posicoes_abertas[ativo]
            retorno = retornos_dia.get(
                ativo,
                {
                    "Open": np.nan,
                    "High": np.nan,
                    "Close": np.nan,
                    "rend_decisao": 0.0,
                    "rend_venda": 0.0,
                },
            )
            retorno_decisao = float(retorno["rend_decisao"])
            retorno_venda = float(retorno["rend_venda"])
            motivo_saida = None
            retorno_aplicado = None

            if retorno_decisao >= limite:
                motivo_saida = "atingiu_target_2pct"
                retorno_aplicado = limite
            elif posicao["dias"] >= HORIZONTE_ALVO:
                motivo_saida = "limite_4_pregoes"
                retorno_aplicado = retorno_venda

            if motivo_saida is not None:
                valor_resgate = posicao["capital"] * (1.0 + retorno_aplicado)
                capital_disponivel += valor_resgate
                linha = posicoes[indice_posicao[posicao["id_posicao"]]]
                linha["data_saida"] = data_texto
                linha["Open_saida"] = retorno["Open"]
                linha["High_saida"] = retorno["High"]
                linha["Close_saida"] = retorno["Close"]
                linha["motivo_saida"] = motivo_saida
                linha["dias_posicao"] = posicao["dias"]
                linha["retorno_aplicado"] = retorno_aplicado
                linha["valor_resgate"] = valor_resgate
                linha["lucro_prejuizo"] = valor_resgate - posicao["capital"]
                del posicoes_abertas[ativo]
            else:
                posicao["dias"] += 1

        capital_retido = sum(posicao["capital"] for posicao in posicoes_abertas.values())
        capital_total = capital_disponivel + capital_retido
        reconciliacao_diaria.append(
            {
                "data": pd.Timestamp(data),
                "capital_alocado_novo_recalculado": total_alocado,
                "capital_total_recalculado": capital_total,
            }
        )
        capital_total_anterior = capital_total

    reconciliacao = capital_referencia.merge(
        pd.DataFrame(reconciliacao_diaria), on="data", how="outer", validate="one_to_one"
    )
    diferenca_alocado = (
        reconciliacao["capital_alocado_novo"]
        - reconciliacao["capital_alocado_novo_recalculado"]
    ).abs()
    diferenca_capital = (
        reconciliacao["capital_total_corrigido"]
        - reconciliacao["capital_total_recalculado"]
    ).abs()
    maior_diferenca = max(diferenca_alocado.max(), diferenca_capital.max())
    if pd.isna(maior_diferenca) or maior_diferenca > 1e-8:
        raise RuntimeError(
            "A reconstrução não reconciliou com a curva de capital existente. "
            f"Maior diferença: {maior_diferenca}"
        )

    pasta_saida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(decisoes).to_csv(arquivo_decisoes, index=False)
    pd.DataFrame(posicoes).to_csv(arquivo_posicoes, index=False)

    print(f"[ok] decisões: {arquivo_decisoes} ({len(decisoes)} linhas)")
    print(f"[ok] posições: {arquivo_posicoes} ({len(posicoes)} linhas)")
    print(f"[ok] maior diferença de reconciliação: {maior_diferenca:.3e}")


if __name__ == "__main__":
    main()
