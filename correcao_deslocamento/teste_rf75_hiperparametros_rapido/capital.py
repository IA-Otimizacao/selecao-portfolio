"""Compara o capital do RF regularizado com o RF75 gap 4 de referencia.

O script e autocontido: importa somente bibliotecas e le arquivos de dados.
As duas estrategias sao avaliadas nos mesmos ativos e, para cada ativo, na
intersecao exata de datas. A unica diferenca entre os cenarios e o sinal do
modelo.

Metodologia preservada do estudo auditado:

* o sinal de hoje permite entrada na abertura do proximo pregao;
* a posicao encerra ao tocar +2% na maxima ou ao completar quatro pregoes;
* os pesos usam o sinal investivel do pregao anterior;
* Markowitz e long-only, soma dos pesos igual a 1 e janela de 75 precos;
* o historico de precos anterior ao holdout entra na estimativa de covariancia.

O projeto nao possui PyPortfolioOpt no ambiente atual. A minima variancia e
resolvida por SLSQP (scipy.optimize), formulacao matematicamente equivalente e
ja confrontada neste projeto com a implementacao anterior.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


ATIVOS_PADRAO = [
    "B3SA3",
    "BBDC4",
    "BRKM5",
    "CPLE6",
    "CSAN3",
    "CSNA3",
    "CYRE3",
    "EMBR3",
    "JBSS3",
    "LREN3",
]

TARGET = 1.02
GAP = 4
HORIZONTE = 4
JANELA_COVARIANCIA = 75
CAPITAL_INICIAL = 100.0
EPSILON = 1e-12

MAPA_COLUNAS_REFINITIV = {
    "Date": "Exchange Date",
    "ACVOL_UNS": "Volume",
    "OPEN_PRC": "Open",
    "HIGH_1": "High",
    "LOW_1": "Low",
    "TRDPRC_1": "Close",
}


def localizar_projeto() -> Path:
    candidatos = [Path.cwd().resolve(), *Path(__file__).resolve().parents]
    for candidato in candidatos:
        if (candidato / "data" / "pre_process").is_dir():
            return candidato
    raise RuntimeError("Nao foi possivel localizar a raiz do projeto")


def salvar_csv_atomico(df: pd.DataFrame, caminho: Path, compactar: bool = False) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + ".tmp")
    df.to_csv(
        temporario,
        index=False,
        compression="gzip" if compactar else None,
    )
    os.replace(temporario, caminho)


def salvar_json_atomico(conteudo: dict, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + ".tmp")
    temporario.write_text(
        json.dumps(conteudo, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporario, caminho)


def ler_csv_refinitiv(caminho: Path) -> pd.DataFrame:
    with caminho.open("r", encoding="utf-8-sig") as arquivo:
        primeira_linha = arquivo.readline()
    separador = ";" if primeira_linha.count(";") > primeira_linha.count(",") else ","
    df = pd.read_csv(caminho, sep=separador, encoding="utf-8-sig")
    df.columns = [str(coluna).strip().replace("\ufeff", "") for coluna in df]
    return df.rename(columns=MAPA_COLUNAS_REFINITIV)


def converter_numero_refinitiv(serie: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(serie):
        return pd.to_numeric(serie, errors="coerce")
    valores = serie.astype(str).str.strip().str.replace("\u00a0", "", regex=False)
    valores = valores.replace(
        {"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan}
    )
    tem_virgula = valores.str.contains(",", na=False)
    valores.loc[tem_virgula] = (
        valores.loc[tem_virgula]
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(valores, errors="coerce")


def carregar_precos_validos_refinitiv(caminho: Path) -> pd.DataFrame:
    """Replica a higiene usada no Markowitz auditado, sem importar o legado."""
    df = ler_csv_refinitiv(caminho)
    colunas = ["Exchange Date", "Close", "Open", "Low", "High", "Volume"]
    faltantes = [coluna for coluna in colunas if coluna not in df]
    if faltantes:
        raise ValueError(f"Colunas ausentes em {caminho}: {faltantes}")
    df["Exchange Date"] = pd.to_datetime(df["Exchange Date"], errors="coerce")
    for coluna in colunas[1:]:
        df[coluna] = converter_numero_refinitiv(df[coluna])
    df = df.dropna(subset=colunas)
    for coluna in colunas[1:]:
        df = df.loc[df[coluna] > 0]
    return (
        df[colunas]
        .drop_duplicates("Exchange Date", keep="last")
        .sort_values("Exchange Date")
        .reset_index(drop=True)
    )


def validar_metodologia_predicoes(df: pd.DataFrame, caminho: Path) -> None:
    obrigatorias = {"data", "target_pred", "Open", "High", "Close"}
    faltantes = sorted(obrigatorias - set(df.columns))
    if faltantes:
        raise ValueError(f"{caminho}: colunas ausentes: {faltantes}")

    if "target" in df:
        alvos = pd.to_numeric(df["target"], errors="coerce").dropna().unique()
        if len(alvos) and not np.allclose(alvos, TARGET):
            raise ValueError(f"{caminho}: ha target diferente de {TARGET}")
    if "deslocamento_teste" in df:
        gaps = pd.to_numeric(
            df["deslocamento_teste"], errors="coerce"
        ).dropna().unique()
        if len(gaps) and not np.allclose(gaps, GAP):
            raise ValueError(f"{caminho}: ha deslocamento diferente de {GAP}")


def carregar_predicao(caminho: Path, inicio: pd.Timestamp, fim: pd.Timestamp) -> pd.DataFrame:
    if not caminho.exists():
        raise FileNotFoundError(caminho)
    df = pd.read_csv(caminho)
    validar_metodologia_predicoes(df, caminho)
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    for coluna in ["target_pred", "Open", "High", "Close"]:
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")
    return (
        df.loc[df["data"].between(inicio, fim)]
        .dropna(subset=["data", "target_pred", "Open", "High", "Close"])
        .drop_duplicates("data", keep="last")
        .sort_values("data")
        .reset_index(drop=True)
    )


def parear_predicoes(
    pasta_nova: Path,
    pasta_baseline: Path,
    ativos: list[str],
    inicio: pd.Timestamp,
    fim: pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, list[str]]:
    """Pareia cada ativo por data e fixa os mesmos precos nos dois cenarios."""
    pares = {}
    auditoria = []
    configs_novas = set()
    for ativo in ativos:
        caminho_novo = pasta_nova / f"{ativo}.csv.gz"
        caminho_baseline = pasta_baseline / f"{ativo}.csv.gz"
        novo = carregar_predicao(caminho_novo, inicio, fim)
        baseline = carregar_predicao(caminho_baseline, inicio, fim)
        if novo.empty or baseline.empty:
            raise ValueError(f"{ativo}: uma das estrategias nao possui holdout")

        if "config_id" in novo:
            configs_novas.update(novo["config_id"].dropna().astype(str).unique())

        combinado = novo[
            ["data", "target_pred", "Open", "High", "Close"]
        ].rename(columns={"target_pred": "sinal_novo"}).merge(
            baseline[["data", "target_pred", "Open", "High", "Close"]].rename(
                columns={
                    "target_pred": "sinal_baseline",
                    "Open": "Open_baseline",
                    "High": "High_baseline",
                    "Close": "Close_baseline",
                }
            ),
            on="data",
            how="inner",
            validate="one_to_one",
        )
        if combinado.empty:
            raise ValueError(f"{ativo}: nenhuma data comum no holdout")

        diferencas_preco = []
        for coluna in ["Open", "High", "Close"]:
            diferencas_preco.append(
                np.abs(combinado[coluna] - combinado[f"{coluna}_baseline"])
            )
        maior_diferenca_preco = float(pd.concat(diferencas_preco).max())
        combinado["sinal_novo"] = combinado["sinal_novo"].astype(int)
        combinado["sinal_baseline"] = combinado["sinal_baseline"].astype(int)
        combinado.insert(0, "ativo", ativo)
        pares[ativo] = combinado[
            [
                "ativo",
                "data",
                "Open",
                "High",
                "Close",
                "sinal_novo",
                "sinal_baseline",
            ]
        ].copy()
        auditoria.append(
            {
                "ativo": ativo,
                "observacoes_novo_antes_pareamento": len(novo),
                "observacoes_baseline_antes_pareamento": len(baseline),
                "observacoes_pareadas": len(combinado),
                "data_inicial": combinado["data"].min().strftime("%Y-%m-%d"),
                "data_final": combinado["data"].max().strftime("%Y-%m-%d"),
                "sinais_novo": int(combinado["sinal_novo"].sum()),
                "sinais_baseline": int(combinado["sinal_baseline"].sum()),
                "concordancia_sinais_pct": float(
                    combinado["sinal_novo"].eq(combinado["sinal_baseline"]).mean()
                    * 100
                ),
                "maior_diferenca_absoluta_precos": maior_diferenca_preco,
            }
        )

    if len(configs_novas) > 1:
        raise ValueError(
            "O holdout novo mistura mais de uma configuracao: "
            + ", ".join(sorted(configs_novas))
        )
    return pares, pd.DataFrame(auditoria), sorted(configs_novas)


def calcular_trilha_ativo(base: pd.DataFrame, coluna_sinal: str) -> pd.DataFrame:
    """Replica as duas maquinas de estado do simulador RF75 gap 4."""
    base = base.copy().sort_values("data").reset_index(drop=True)
    n = len(base)
    rend_decisao = np.zeros(n, dtype=float)
    rend_venda = np.zeros(n, dtype=float)
    dias_posicao = np.zeros(n, dtype=int)
    sinais = base[coluna_sinal].to_numpy(dtype=int)
    opens = base["Open"].to_numpy(dtype=float)
    highs = base["High"].to_numpy(dtype=float)
    closes = base["Close"].to_numpy(dtype=float)
    limite = TARGET - 1.0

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

        rend_decisao[i] = highs[i] / preco_compra - 1.0
        rend_venda[i] = closes[i] / preco_compra - 1.0
        if rend_decisao[i] >= limite:
            contador = 0
            preco_compra = 0.0
        else:
            dias_posicao[i] = contador
            contador += 1
            if contador > HORIZONTE:
                contador = 0
                preco_compra = 0.0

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
            elif dias >= HORIZONTE:
                posicao_aberta = False
                dias = 0
            else:
                dias += 1

        entrada_liberada[i] = 0 if posicao_aberta else sinais[i]

    base["sinal"] = sinais
    base["entrada_liberada"] = entrada_liberada
    base["rend_decisao"] = rend_decisao
    base["rend_venda"] = rend_venda
    base["dias_posicao_referencia"] = dias_posicao
    return base[
        [
            "ativo",
            "data",
            "Open",
            "High",
            "Close",
            "sinal",
            "entrada_liberada",
            "rend_decisao",
            "rend_venda",
            "dias_posicao_referencia",
        ]
    ]


def preparar_operacoes(
    pares: dict[str, pd.DataFrame], coluna_sinal: str
) -> pd.DataFrame:
    partes = [calcular_trilha_ativo(base, coluna_sinal) for base in pares.values()]
    return pd.concat(partes, ignore_index=True).sort_values(["data", "ativo"])


def pesos_iguais(ativos: list[str]) -> dict[str, float]:
    if not ativos:
        return {}
    peso = 1.0 / len(ativos)
    return {ativo: peso for ativo in ativos}


def normalizar_pesos(pesos: dict[str, float]) -> dict[str, float]:
    limpos = {ativo: max(0.0, float(valor)) for ativo, valor in pesos.items()}
    soma = sum(limpos.values())
    if soma <= EPSILON:
        return {}
    return {
        ativo: valor / soma for ativo, valor in limpos.items() if valor > EPSILON
    }


def otimizar_minima_variancia(
    precos_historicos: pd.DataFrame,
    ativos_selecionados: list[str],
    janela: int,
) -> tuple[dict[str, float], str]:
    if not ativos_selecionados:
        return {}, "sem_ativos"
    if len(ativos_selecionados) == 1:
        return {ativos_selecionados[0]: 1.0}, "ativo_unico"

    dados = precos_historicos[ativos_selecionados].tail(janela).copy()
    dados = dados.dropna(axis=1, thresh=janela).ffill().dropna()
    ativos_validos = list(dados.columns)
    if len(dados) < janela or len(ativos_validos) < 2:
        fallback = ativos_validos or ativos_selecionados
        return pesos_iguais(fallback), "pesos_iguais_historico_insuficiente"

    retornos = dados.pct_change(fill_method=None).dropna(how="any")
    cov = retornos.cov().to_numpy(dtype=float) * 252.0
    if len(retornos) < 2 or not np.isfinite(cov).all():
        return pesos_iguais(ativos_validos), "pesos_iguais_covariancia_invalida"
    escala = float(np.max(np.abs(cov)))
    if escala <= EPSILON:
        return pesos_iguais(ativos_validos), "pesos_iguais_covariancia_nula"
    cov_normalizada = cov / escala
    quantidade = len(ativos_validos)
    inicial = np.repeat(1.0 / quantidade, quantidade)

    resultado = minimize(
        fun=lambda w: float(w @ cov_normalizada @ w),
        x0=inicial,
        jac=lambda w: 2.0 * cov_normalizada @ w,
        bounds=[(0.0, 1.0)] * quantidade,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
        method="SLSQP",
        options={"maxiter": 1_000, "ftol": 1e-12},
    )
    if not resultado.success or not np.isfinite(resultado.x).all():
        return pesos_iguais(ativos_validos), "pesos_iguais_falha_otimizador"
    pesos = normalizar_pesos(dict(zip(ativos_validos, resultado.x)))
    return (
        (pesos, "min_variancia_slsqp")
        if pesos
        else (pesos_iguais(ativos_validos), "pesos_iguais_falha_otimizador")
    )


def carregar_painel_precos(pasta_precos: Path, ativos: list[str]) -> pd.DataFrame:
    series = []
    for ativo in ativos:
        caminho = pasta_precos / f"{ativo}.csv"
        if not caminho.exists():
            raise FileNotFoundError(caminho)
        bruto = carregar_precos_validos_refinitiv(caminho)
        serie = bruto[["Exchange Date", "Close"]].rename(
            columns={"Exchange Date": "data", "Close": ativo}
        )
        series.append(serie.set_index("data"))
    return pd.concat(series, axis=1).sort_index()


def calcular_pesos(
    operacoes: pd.DataFrame,
    precos_brutos: pd.DataFrame,
    janela: int,
) -> pd.DataFrame:
    sinais = (
        operacoes.pivot(index="data", columns="ativo", values="entrada_liberada")
        .sort_index()
        .fillna(0)
        .astype(int)
    )
    datas_anteriores = precos_brutos.index[precos_brutos.index < sinais.index.min()]
    calendario_precos = datas_anteriores.union(sinais.index)
    precos = precos_brutos.reindex(calendario_precos).sort_index()

    registros = []
    datas = list(sinais.index)
    for i, data in enumerate(datas):
        if i == 0:
            pesos, status = {}, "sem_pesos_primeira_data"
        else:
            ativos = sinais.columns[sinais.iloc[i - 1].eq(1)].tolist()
            historico = precos.loc[precos.index < data]
            pesos, status = otimizar_minima_variancia(historico, ativos, janela)
        if pesos:
            registros.extend(
                {
                    "data": data,
                    "ativo": ativo,
                    "peso": peso,
                    "status": status,
                }
                for ativo, peso in pesos.items()
            )
        else:
            registros.append(
                {"data": data, "ativo": "", "peso": 0.0, "status": status}
            )
    return pd.DataFrame(registros)


def simular_capital(
    operacoes: pd.DataFrame,
    pesos: pd.DataFrame,
    capital_inicial: float,
) -> pd.DataFrame:
    operacoes = operacoes.copy()
    pesos = pesos.copy()
    operacoes["data"] = pd.to_datetime(operacoes["data"], errors="coerce")
    pesos["data"] = pd.to_datetime(pesos["data"], errors="coerce")
    datas = sorted(pesos["data"].dropna().unique())

    retornos_por_data = {
        data: grupo.set_index("ativo")[["rend_decisao", "rend_venda"]].to_dict(
            "index"
        )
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

    capital_disponivel = float(capital_inicial)
    capital_total_anterior = float(capital_inicial)
    posicoes = {}
    registros = []
    limite = TARGET - 1.0

    for data in datas:
        capital_inicio = capital_disponivel
        pesos_dia = pesos_por_data.get(data, {})
        livres = {
            ativo: peso for ativo, peso in pesos_dia.items() if ativo not in posicoes
        }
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
            retorno = retornos_dia.get(
                ativo, {"rend_decisao": 0.0, "rend_venda": 0.0}
            )
            decisao = float(retorno["rend_decisao"])
            venda = float(retorno["rend_venda"])
            if decisao >= limite:
                capital_disponivel += posicao["capital"] * TARGET
                del posicoes[ativo]
                fechamentos_target += 1
            elif posicao["dias"] >= HORIZONTE:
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
                "capital_total": capital_total,
                "retorno_diario": capital_total / capital_total_anterior - 1.0,
                "posicoes_abertas": len(posicoes),
                "fechamentos_target": fechamentos_target,
                "fechamentos_limite": fechamentos_limite,
            }
        )
        capital_total_anterior = capital_total
    return pd.DataFrame(registros)


def resumir_cenario(
    nome: str,
    operacoes: pd.DataFrame,
    pesos: pd.DataFrame,
    capital: pd.DataFrame,
    capital_inicial: float,
) -> dict:
    serie = pd.to_numeric(capital["capital_total"], errors="coerce").dropna()
    drawdown = serie / serie.cummax() - 1.0
    status = pesos.groupby("data")["status"].first()
    return {
        "cenario": nome,
        "data_inicial": capital["data"].min(),
        "data_final": capital["data"].max(),
        "dias": len(capital),
        "ativos": int(operacoes["ativo"].nunique()),
        "sinais_modelo": int(operacoes["sinal"].sum()),
        "entradas_liberadas": int(operacoes["entrada_liberada"].sum()),
        "dias_minima_variancia": int(status.eq("min_variancia_slsqp").sum()),
        "capital_inicial": float(capital_inicial),
        "capital_final": float(serie.iloc[-1]),
        "drawdown_maximo_pct": float(drawdown.min() * 100.0),
        "fechamentos_target": int(capital["fechamentos_target"].sum()),
        "fechamentos_limite": int(capital["fechamentos_limite"].sum()),
    }


def executar(args: argparse.Namespace) -> None:
    raiz_saida = Path(args.raiz).expanduser().resolve()
    pasta_saida = raiz_saida / "05_capital_mv75"
    pasta_saida.mkdir(parents=True, exist_ok=True)
    ativos = [ativo.upper() for ativo in args.ativos]
    inicio = pd.Timestamp(args.inicio)
    fim = pd.Timestamp(args.fim)
    if inicio > fim:
        raise ValueError("--inicio deve ser anterior a --fim")
    if args.janela_covariancia < 2:
        raise ValueError("--janela-covariancia deve ser pelo menos 2")

    pares, auditoria, configs_novas = parear_predicoes(
        Path(args.predicoes_novas).expanduser().resolve(),
        Path(args.baseline).expanduser().resolve(),
        ativos,
        inicio,
        fim,
    )
    operacoes_novo = preparar_operacoes(pares, "sinal_novo")
    operacoes_baseline = preparar_operacoes(pares, "sinal_baseline")
    precos = carregar_painel_precos(
        Path(args.precos).expanduser().resolve(), ativos
    )
    pesos_novo = calcular_pesos(
        operacoes_novo, precos, args.janela_covariancia
    )
    pesos_baseline = calcular_pesos(
        operacoes_baseline, precos, args.janela_covariancia
    )
    capital_novo = simular_capital(
        operacoes_novo, pesos_novo, args.capital_inicial
    )
    capital_baseline = simular_capital(
        operacoes_baseline, pesos_baseline, args.capital_inicial
    )

    resumo = pd.DataFrame(
        [
            resumir_cenario(
                "hiperparametros_regularizados",
                operacoes_novo,
                pesos_novo,
                capital_novo,
                args.capital_inicial,
            ),
            resumir_cenario(
                "rf75_gap4_original",
                operacoes_baseline,
                pesos_baseline,
                capital_baseline,
                args.capital_inicial,
            ),
        ]
    )
    capital_final_baseline = float(
        resumo.loc[resumo["cenario"].eq("rf75_gap4_original"), "capital_final"].iloc[0]
    )
    resumo["diferenca_capital_final_vs_baseline"] = (
        resumo["capital_final"] - capital_final_baseline
    )
    capital_novo_curva = capital_novo[["data", "capital_total"]].rename(
        columns={"capital_total": "capital_hiperparametros_regularizados"}
    )
    capital_baseline_curva = capital_baseline[["data", "capital_total"]].rename(
        columns={"capital_total": "capital_rf75_gap4_original"}
    )
    curvas = capital_novo_curva.merge(
        capital_baseline_curva, on="data", how="inner", validate="one_to_one"
    )
    curvas["diferenca_capital"] = (
        curvas["capital_hiperparametros_regularizados"]
        - curvas["capital_rf75_gap4_original"]
    )

    salvar_csv_atomico(auditoria, pasta_saida / "auditoria_pareamento.csv")
    salvar_csv_atomico(
        operacoes_novo, pasta_saida / "operacoes_regularizado.csv.gz", compactar=True
    )
    salvar_csv_atomico(
        operacoes_baseline, pasta_saida / "operacoes_baseline.csv.gz", compactar=True
    )
    salvar_csv_atomico(
        pesos_novo, pasta_saida / "pesos_regularizado_mv75.csv.gz", compactar=True
    )
    salvar_csv_atomico(
        pesos_baseline, pasta_saida / "pesos_baseline_mv75.csv.gz", compactar=True
    )
    salvar_csv_atomico(capital_novo, pasta_saida / "capital_regularizado.csv")
    salvar_csv_atomico(capital_baseline, pasta_saida / "capital_baseline.csv")
    salvar_csv_atomico(curvas, pasta_saida / "curvas_capital.csv")
    salvar_csv_atomico(resumo, pasta_saida / "resumo_capital.csv")
    salvar_json_atomico(
        {
            "descricao": (
                "comparacao pareada; sinais diferem, precos/ativos/datas e "
                "metodologia de capital sao iguais"
            ),
            "ativos": ativos,
            "inicio_solicitado": args.inicio,
            "fim_solicitado": args.fim,
            "target": TARGET,
            "gap_predicao": GAP,
            "horizonte_operacao": HORIZONTE,
            "janela_covariancia": args.janela_covariancia,
            "capital_inicial": args.capital_inicial,
            "config_id_nova": configs_novas[0] if configs_novas else None,
            "otimizador": "scipy.optimize.minimize/SLSQP",
            "historico_pre_holdout_usado": True,
        },
        pasta_saida / "manifesto_capital.json",
    )

    print("\nComparacao de capital concluida:")
    print(
        resumo[
            [
                "cenario",
                "capital_final",
                "drawdown_maximo_pct",
                "sinais_modelo",
                "entradas_liberadas",
            ]
        ].to_string(index=False)
    )
    print(f"\nResultados: {pasta_saida}")


def self_test() -> None:
    datas = pd.bdate_range("2020-01-01", periods=12)
    base = pd.DataFrame(
        {
            "ativo": "TESTE3",
            "data": datas,
            "Open": np.repeat(100.0, len(datas)),
            "High": [100, 100, 103, 100, 100, 100, 100, 100, 100, 100, 100, 100],
            "Close": np.repeat(100.0, len(datas)),
            "sinal_teste": [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        }
    )
    operacoes = calcular_trilha_ativo(base, "sinal_teste")
    assert list(operacoes.columns).count("entrada_liberada") == 1
    assert operacoes["rend_decisao"].max() >= TARGET - 1.0

    rng = np.random.default_rng(42)
    precos = pd.DataFrame(
        {
            "A": 100 * np.cumprod(1 + rng.normal(0, 0.01, 90)),
            "B": 100 * np.cumprod(1 + rng.normal(0, 0.02, 90)),
        },
        index=pd.bdate_range("2019-01-01", periods=90),
    )
    pesos, status = otimizar_minima_variancia(precos, ["A", "B"], 75)
    assert status == "min_variancia_slsqp"
    assert abs(sum(pesos.values()) - 1.0) < 1e-9
    assert all(0.0 <= peso <= 1.0 for peso in pesos.values())
    print("SELF_TEST_OK")


def construir_parser() -> argparse.ArgumentParser:
    projeto = localizar_projeto()
    raiz_padrao = projeto / "data" / "estudos" / "teste_rf75_hiperparametros_rapido"
    parser = argparse.ArgumentParser(
        description="Capital pareado do teste rapido RF75 com MV75"
    )
    parser.add_argument("--raiz", default=str(raiz_padrao))
    parser.add_argument(
        "--predicoes-novas",
        default=str(raiz_padrao / "03_predicoes_holdout_2020_2025"),
    )
    parser.add_argument(
        "--baseline",
        default=str(
            projeto
            / "data"
            / "estudos"
            / "rf75_target2_gap4_original"
            / "resultados"
            / "01_predicoes"
        ),
    )
    parser.add_argument(
        "--precos", default=str(projeto / "data" / "pre_process" / "raw" / "refinitiv")
    )
    parser.add_argument("--ativos", nargs="+", default=ATIVOS_PADRAO)
    parser.add_argument("--inicio", default="2020-01-01")
    parser.add_argument("--fim", default="2025-12-31")
    parser.add_argument("--janela-covariancia", type=int, default=JANELA_COVARIANCIA)
    parser.add_argument("--capital-inicial", type=float, default=CAPITAL_INICIAL)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    args = construir_parser().parse_args()
    if args.self_test:
        self_test()
        return
    executar(args)


if __name__ == "__main__":
    main()
