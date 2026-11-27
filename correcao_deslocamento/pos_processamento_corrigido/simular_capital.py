"""Simula sinais corrigidos com operacao de quatro pregoes e tres alocacoes.

Modulo autocontido: nao importa o pipeline legado. Cada combinacao de
estrategia, target e alocacao tem arquivos e marcador proprios, permitindo
retomada segura.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


COMPONENTES = [
    "RNA_60", "RandomForest_60", "SVC_60",
    "RNA_75", "RandomForest_75", "SVC_75",
    "RNA_90", "RandomForest_90", "SVC_90",
]
ENSEMBLES = ["ensemble_total", "ensemble_parcial", "ensemble_precision"]
ESTRATEGIAS = [*COMPONENTES, *ENSEMBLES]
TARGETS = [1.01, 1.015, 1.02]
ALOCACOES = ["1_n", "max_sharpe", "minima_variancia"]
JANELA_COVARIANCIA_PADRAO = 75
CAPITAL_INICIAL_PADRAO = 100.0
TAXA_LIVRE_RISCO_PADRAO = 0.02
HORIZONTE_OPERACAO = 4
EPSILON = 1e-12
VERSAO_METODO = "pos_corrigido_gap4_mv75_gaps_neutros_legado_v3"
VERSAO_GRADE = "pos_corrigido_gap4_1n_sharpe75_minvar75_v4"

MAPA_COLUNAS_REFINITIV = {
    "Date": "Exchange Date", "ACVOL_UNS": "Volume", "OPEN_PRC": "Open",
    "HIGH_1": "High", "LOW_1": "Low", "TRDPRC_1": "Close",
}


def localizar_projeto() -> Path:
    for candidato in [Path.cwd().resolve(), *Path(__file__).resolve().parents]:
        if (candidato / "data" / "pre_process" / "curated").is_dir():
            return candidato
    raise RuntimeError("Nao foi possivel localizar a raiz do projeto")


def target_texto(target: float) -> str:
    return f"{float(target):.3f}".rstrip("0").rstrip(".")


def slug_estrategia(estrategia: str, target: float) -> str:
    estrategia = re.sub(r"[^A-Za-z0-9_-]+", "_", estrategia)
    return f"{estrategia}__target_{target_texto(target).replace('.', '_')}"


def slug_cenario(
    estrategia: str,
    target: float,
    alocacao: str,
    preservar_min_variancia_legada: bool = True,
) -> str:
    """Identifica a combinacao sem colidir entre formas de alocacao.

    Os 36 artefatos de minima variancia ja concluidos usam o slug antigo.
    Preservar esse nome permite retomada sem recalcular horas de trabalho.
    O ranking, por outro lado, usa sempre o nome canonico com a alocacao.
    """
    base = slug_estrategia(estrategia, target)
    if preservar_min_variancia_legada and alocacao == "minima_variancia":
        return base
    return f"{base}__alocacao_{alocacao}"


def pastas_saida(raiz: Path) -> dict[str, Path]:
    raiz = Path(raiz).expanduser().resolve()
    return {
        "raiz": raiz,
        "sinais": raiz / "02_sinais",
        "operacoes": raiz / "03_operacoes",
        "pesos_min_variancia": raiz / "04_pesos_mv75",
        "pesos_alocacoes": raiz / "04_pesos_alocacoes",
        "capital": raiz / "05_capital",
        "relatorios": raiz / "06_relatorios",
    }


def criar_pastas(pastas: dict[str, Path]) -> None:
    for chave, pasta in pastas.items():
        if chave != "sinais":
            pasta.mkdir(parents=True, exist_ok=True)


def salvar_json_atomico(conteudo: dict, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=caminho.parent,
        prefix=caminho.name + ".",
        suffix=".tmp",
        delete=False,
    ) as arquivo:
        temporario = Path(arquivo.name)
        arquivo.write(
            json.dumps(conteudo, indent=2, ensure_ascii=False, sort_keys=True)
        )
    os.replace(temporario, caminho)


def salvar_csv_atomico(df: pd.DataFrame, caminho: Path, compactar=False) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=caminho.parent,
        prefix=caminho.name + ".",
        suffix=".tmp",
        delete=False,
    ) as arquivo:
        temporario = Path(arquivo.name)
    df.to_csv(temporario, index=False, compression="gzip" if compactar else None)
    os.replace(temporario, caminho)


def listar_ativos_sinais(pasta: Path) -> list[str]:
    if not pasta.is_dir():
        raise FileNotFoundError(f"Pasta de sinais ausente: {pasta}")
    ativos = sorted(p.name.removesuffix(".csv.gz").upper() for p in pasta.glob("*.csv.gz"))
    if not ativos:
        raise FileNotFoundError(f"Nenhum sinal encontrado em {pasta}")
    return ativos


def fingerprint_sinais(pasta: Path, ativos: list[str]) -> str:
    partes = []
    for ativo in sorted(ativos):
        caminho = pasta / f"{ativo}.csv.gz"
        if not caminho.exists():
            raise FileNotFoundError(caminho)
        stat = caminho.stat()
        partes.append(f"{ativo}|{stat.st_size}|{stat.st_mtime_ns}")
    return hashlib.sha256("\n".join(partes).encode()).hexdigest()


def ler_csv_refinitiv(caminho: Path) -> pd.DataFrame:
    with caminho.open("r", encoding="utf-8-sig") as arquivo:
        linha = arquivo.readline()
    sep = ";" if linha.count(";") > linha.count(",") else ","
    df = pd.read_csv(caminho, sep=sep, encoding="utf-8-sig")
    df.columns = [str(c).strip().replace("\ufeff", "") for c in df]
    return df.rename(columns=MAPA_COLUNAS_REFINITIV)


def converter_numero_refinitiv(serie: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(serie):
        return pd.to_numeric(serie, errors="coerce")
    valores = serie.astype(str).str.strip().str.replace("\u00a0", "", regex=False)
    valores = valores.replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan})
    tem_virgula = valores.str.contains(",", na=False)
    valores.loc[tem_virgula] = (
        valores.loc[tem_virgula].str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(valores, errors="coerce")


def carregar_precos_validos_refinitiv(caminho: Path) -> pd.DataFrame:
    df = ler_csv_refinitiv(caminho)
    colunas = ["Exchange Date", "Close", "Open", "Low", "High", "Volume"]
    faltantes = [c for c in colunas if c not in df]
    if faltantes:
        raise ValueError(f"{caminho}: colunas ausentes: {faltantes}")
    df["Exchange Date"] = pd.to_datetime(df["Exchange Date"], errors="coerce")
    for coluna in colunas[1:]:
        df[coluna] = converter_numero_refinitiv(df[coluna])
    df = df.dropna(subset=colunas)
    for coluna in colunas[1:]:
        df = df.loc[df[coluna] > 0]
    return df[colunas].drop_duplicates("Exchange Date", keep="last").sort_values("Exchange Date")


def carregar_painel_precos_raw(pasta: Path, ativos: list[str]) -> pd.DataFrame:
    series = []
    for i, ativo in enumerate(ativos, 1):
        caminho = pasta / f"{ativo}.csv"
        if not caminho.exists():
            raise FileNotFoundError(caminho)
        bruto = carregar_precos_validos_refinitiv(caminho)
        serie = bruto[["Exchange Date", "Close"]].rename(columns={"Exchange Date": "data", "Close": ativo})
        series.append(serie.set_index("data"))
        if i % 25 == 0 or i == len(ativos):
            print(f"  precos raw: {i}/{len(ativos)}", flush=True)
    return pd.concat(series, axis=1).sort_index()


def carregar_sinal_ativo(
    pasta_sinais: Path,
    pasta_curated: Path,
    ativo: str,
    target: float,
    estrategia: str,
) -> pd.DataFrame:
    caminho = pasta_sinais / f"{ativo}.csv.gz"
    if not caminho.exists():
        raise FileNotFoundError(caminho)
    colunas = pd.read_csv(caminho, nrows=0).columns
    faltantes = sorted({"ativo", "target", "data", estrategia} - set(colunas))
    if faltantes:
        raise ValueError(f"{caminho}: colunas ausentes: {faltantes}")
    sinais = pd.read_csv(caminho, usecols=["ativo", "target", "data", estrategia])
    sinais["target"] = pd.to_numeric(sinais["target"], errors="coerce")
    sinais["data"] = pd.to_datetime(sinais["data"], errors="coerce")
    sinais[estrategia] = pd.to_numeric(sinais[estrategia], errors="coerce").fillna(0).astype(int)
    sinais = sinais.loc[np.isclose(sinais["target"], target)].dropna(subset=["data"])
    sinais = sinais.drop_duplicates("data", keep="last")
    if sinais.empty:
        raise ValueError(f"{ativo}: sem sinais para target {target_texto(target)}")

    curated = pasta_curated / f"{ativo}_target_{target_texto(target)}.csv"
    if not curated.exists():
        raise FileNotFoundError(curated)
    precos = pd.read_csv(curated, usecols=["Exchange Date", "Open", "High", "Close"]).rename(columns={"Exchange Date": "data"})
    precos["data"] = pd.to_datetime(precos["data"], errors="coerce")
    for coluna in ["Open", "High", "Close"]:
        precos[coluna] = pd.to_numeric(precos[coluna], errors="coerce")
    precos = precos.dropna().drop_duplicates("data", keep="last").sort_values("data")
    precos = precos.loc[precos["data"] >= sinais["data"].min()]
    combinado = precos.merge(sinais[["data", estrategia]], on="data", how="left", validate="one_to_one")
    combinado[estrategia] = combinado[estrategia].fillna(0).astype(int)
    combinado.insert(0, "ativo", ativo)
    return combinado.rename(columns={estrategia: "sinal"}).reset_index(drop=True)


def calcular_trilha_ativo(base: pd.DataFrame, target: float) -> pd.DataFrame:
    """Sinal em t, entrada no Open de t+1 e saida em ate quatro pregoes."""
    base = base.copy().sort_values("data").reset_index(drop=True)
    n = len(base)
    sinais = base["sinal"].to_numpy(dtype=int)
    opens, highs, closes = (base[c].to_numpy(dtype=float) for c in ["Open", "High", "Close"])
    entrada = np.zeros(n, dtype=int)
    rend_decisao = np.zeros(n)
    rend_venda = np.zeros(n)
    dias_ref = np.zeros(n, dtype=int)
    origem = np.full(n, "", dtype=object)
    limite = target - 1.0
    aberta, compra, dias = False, 0.0, 0
    for i in range(n):
        if i > 0 and not aberta and sinais[i - 1] == 1:
            aberta, compra, dias = True, opens[i], 1
            entrada[i] = 1
            origem[i] = pd.Timestamp(base.at[i - 1, "data"]).strftime("%Y-%m-%d")
        if not aberta:
            continue
        rend_decisao[i] = highs[i] / compra - 1.0
        rend_venda[i] = closes[i] / compra - 1.0
        dias_ref[i] = dias
        if rend_decisao[i] >= limite or dias >= HORIZONTE_OPERACAO:
            aberta, compra, dias = False, 0.0, 0
        else:
            dias += 1
    base["entrada_liberada"] = entrada
    base["data_sinal_origem"] = origem
    base["rend_decisao"] = rend_decisao
    base["rend_venda"] = rend_venda
    base["dias_posicao_referencia"] = dias_ref
    return base[["ativo", "data", "Open", "High", "Close", "sinal", "entrada_liberada", "data_sinal_origem", "rend_decisao", "rend_venda", "dias_posicao_referencia"]]


def preparar_operacoes(pasta_sinais, pasta_curated, ativos, target, estrategia):
    partes = []
    for i, ativo in enumerate(ativos, 1):
        base = carregar_sinal_ativo(pasta_sinais, pasta_curated, ativo, target, estrategia)
        partes.append(calcular_trilha_ativo(base, target))
        if i % 25 == 0 or i == len(ativos):
            print(f"  operacoes: {i}/{len(ativos)}", flush=True)
    return pd.concat(partes, ignore_index=True).sort_values(["data", "ativo"])


def normalizar_pesos(pesos: dict[str, float]) -> dict[str, float]:
    limpos = {
        str(ativo): max(0.0, float(valor))
        for ativo, valor in pesos.items()
        if np.isfinite(valor)
    }
    soma = sum(limpos.values())
    if soma <= EPSILON:
        return {}
    return {
        ativo: valor / soma
        for ativo, valor in limpos.items()
        if valor > EPSILON
    }


def pesos_iguais(ativos) -> dict[str, float]:
    ativos = list(dict.fromkeys(str(ativo) for ativo in ativos))
    if not ativos:
        return {}
    peso = 1.0 / len(ativos)
    return {ativo: peso for ativo in ativos}


def otimizar_minima_variancia(
    precos_historicos: pd.DataFrame,
    ativos_selecionados: list[str],
    janela: int,
) -> tuple[dict[str, float], str, pd.DataFrame]:
    """Peso long-only usando somente fechamentos anteriores a decisao."""
    ativos = list(dict.fromkeys(ativos_selecionados))
    if not ativos:
        return {}, "sem_ativos", pd.DataFrame()
    if len(ativos) == 1:
        return {ativos[0]: 1.0}, "ativo_unico", pd.DataFrame()

    existentes = [ativo for ativo in ativos if ativo in precos_historicos.columns]
    if not existentes:
        return pesos_iguais(ativos), "pesos_iguais_sem_preco_raw", pd.DataFrame()

    dados = precos_historicos[existentes].tail(janela).copy()
    dados = dados.dropna(axis=1, thresh=janela).ffill().dropna()
    validos = list(dados.columns)
    if len(dados) < janela or len(validos) < 2:
        fallback = validos or ativos
        return (
            pesos_iguais(fallback),
            "pesos_iguais_historico_insuficiente",
            dados,
        )

    retornos = dados.pct_change(fill_method=None).dropna(how="any")
    if len(retornos) < 2:
        return pesos_iguais(validos), "pesos_iguais_retorno_insuficiente", dados

    cov = retornos.cov().to_numpy(dtype=float) * 252.0
    if not np.isfinite(cov).all():
        return pesos_iguais(validos), "pesos_iguais_covariancia_invalida", dados

    # Equivalente ao reparo PSD usado pelos pacotes de fronteira eficiente.
    cov = (cov + cov.T) / 2.0
    try:
        autovalores, autovetores = np.linalg.eigh(cov)
        autovalores = np.clip(autovalores, 0.0, None)
        cov = (autovetores * autovalores) @ autovetores.T
    except np.linalg.LinAlgError:
        return pesos_iguais(validos), "pesos_iguais_covariancia_singular", dados

    quantidade = len(validos)
    inicial = np.full(quantidade, 1.0 / quantidade)
    resultado = minimize(
        lambda w: float(w @ cov @ w),
        inicial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * quantidade,
        constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not resultado.success or not np.isfinite(resultado.x).all():
        return pesos_iguais(validos), "pesos_iguais_falha_otimizador", dados

    vetor = np.maximum(resultado.x, 0.0)
    vetor[np.abs(vetor) < 1e-10] = 0.0
    pesos = normalizar_pesos(dict(zip(validos, vetor)))
    if not pesos:
        return pesos_iguais(validos), "pesos_iguais_pesos_nulos", dados
    return pesos, "minima_variancia", dados


def otimizar_max_sharpe(
    precos_historicos: pd.DataFrame,
    ativos_selecionados: list[str],
    janela: int,
    taxa_livre_risco: float,
) -> tuple[dict[str, float], str, pd.DataFrame]:
    """Maximo Sharpe long-only com precos estritamente anteriores a decisao.

    Replica a convencao do PyPortfolioOpt legado: retorno geometrico e
    covariancia amostral anualizados em 252 pregoes, com taxa livre de risco
    anual de 2% por padrao. A formulacao transformada evita dividir diretamente
    por uma volatilidade quase nula durante a otimizacao.
    """
    ativos = list(dict.fromkeys(ativos_selecionados))
    if not ativos:
        return {}, "sem_ativos", pd.DataFrame()
    if len(ativos) == 1:
        return {ativos[0]: 1.0}, "ativo_unico", pd.DataFrame()

    existentes = [ativo for ativo in ativos if ativo in precos_historicos.columns]
    if not existentes:
        return (
            pesos_iguais(ativos),
            "pesos_iguais_sharpe_sem_preco_raw",
            pd.DataFrame(),
        )

    dados = precos_historicos[existentes].tail(janela).copy()
    dados = dados.dropna(axis=1, thresh=janela).ffill().dropna()
    validos = list(dados.columns)
    if len(dados) < janela or len(validos) < 2:
        fallback = validos or ativos
        return (
            pesos_iguais(fallback),
            "pesos_iguais_sharpe_historico_insuficiente",
            dados,
        )

    retornos = dados.pct_change(fill_method=None).dropna(how="any")
    if len(retornos) < 2:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_retorno_insuficiente",
            dados,
        )

    crescimento = (1.0 + retornos).prod(axis=0)
    mu = crescimento.pow(252.0 / len(retornos)).to_numpy(dtype=float) - 1.0
    cov = retornos.cov().to_numpy(dtype=float) * 252.0
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_estimativas_invalidas",
            dados,
        )

    cov = (cov + cov.T) / 2.0
    try:
        autovalores, autovetores = np.linalg.eigh(cov)
        autovalores = np.clip(autovalores, 0.0, None)
        cov = (autovetores * autovalores) @ autovetores.T
    except np.linalg.LinAlgError:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_covariancia_singular",
            dados,
        )

    excesso = mu - float(taxa_livre_risco)
    maior_excesso = float(np.max(excesso))
    if maior_excesso <= EPSILON:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_sem_retorno_acima_rf",
            dados,
        )

    escala_cov = float(np.max(np.abs(cov)))
    if escala_cov <= EPSILON:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_covariancia_nula",
            dados,
        )
    cov_escalada = cov / escala_cov

    quantidade = len(validos)
    melhor = int(np.argmax(excesso))
    inicial = np.zeros(quantidade + 1, dtype=float)
    inicial[melhor] = 1.0
    inicial[-1] = 1.0

    def objetivo(z):
        y = z[:-1]
        return float(y @ cov_escalada @ y)

    restricoes = [
        {
            "type": "eq",
            "fun": lambda z: float(excesso @ z[:-1] - maior_excesso),
        },
        {
            "type": "eq",
            "fun": lambda z: float(z[:-1].sum() - z[-1]),
        },
    ]
    resultado = minimize(
        objetivo,
        inicial,
        method="SLSQP",
        bounds=[(0.0, None)] * (quantidade + 1),
        constraints=restricoes,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not resultado.success or not np.isfinite(resultado.x).all():
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_falha_otimizador",
            dados,
        )

    k = float(resultado.x[-1])
    if k <= EPSILON:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_escala_nula",
            dados,
        )
    vetor = np.maximum(resultado.x[:-1] / k, 0.0)
    vetor[np.abs(vetor) < 1e-10] = 0.0
    pesos = normalizar_pesos(dict(zip(validos, vetor)))
    if not pesos:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_pesos_nulos",
            dados,
        )
    return pesos, "max_sharpe", dados


def calcular_pesos_alocacao(
    operacoes: pd.DataFrame,
    painel_precos: pd.DataFrame,
    janela: int,
    alocacao: str,
    taxa_livre_risco: float,
) -> pd.DataFrame:
    entradas = operacoes.loc[
        operacoes["entrada_liberada"].eq(1), ["data", "ativo"]
    ].drop_duplicates()
    registros = []
    for indice, (data, grupo) in enumerate(entradas.groupby("data", sort=True), 1):
        data = pd.Timestamp(data)
        ativos = sorted(grupo["ativo"].astype(str).unique())
        if alocacao == "1_n":
            pesos, status, dados = pesos_iguais(ativos), "1_n", pd.DataFrame()
        else:
            posicao = painel_precos.index.searchsorted(data, side="left")
            historico = painel_precos.iloc[:posicao]
            if alocacao == "minima_variancia":
                pesos, status, dados = otimizar_minima_variancia(
                    historico, ativos, janela
                )
            elif alocacao == "max_sharpe":
                pesos, status, dados = otimizar_max_sharpe(
                    historico, ativos, janela, taxa_livre_risco
                )
            else:
                raise ValueError(f"Alocacao desconhecida: {alocacao}")
        data_inicio = dados.index.min().strftime("%Y-%m-%d") if not dados.empty else ""
        data_fim = dados.index.max().strftime("%Y-%m-%d") if not dados.empty else ""
        for ativo in ativos:
            registros.append(
                {
                    "data": data,
                    "ativo": ativo,
                    "peso": float(pesos.get(ativo, 0.0)),
                    "status": status,
                    "alocacao": alocacao,
                    "ativos_candidatos": len(ativos),
                    "observacoes_historico": int(len(dados)),
                    "data_inicio_historico": data_inicio,
                    "data_fim_historico": data_fim,
                }
            )
        if indice % 250 == 0 or indice == entradas["data"].nunique():
            print(
                f"  {alocacao}: {indice}/{entradas['data'].nunique()} - "
                f"{data.date()} - {status}",
                flush=True,
            )
    colunas = [
        "data", "ativo", "peso", "status", "alocacao",
        "ativos_candidatos", "observacoes_historico",
        "data_inicio_historico", "data_fim_historico",
    ]
    return pd.DataFrame(registros, columns=colunas)


def simular_carteira(
    operacoes: pd.DataFrame,
    pesos: pd.DataFrame,
    target: float,
    capital_inicial: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    operacoes = operacoes.copy()
    pesos = pesos.copy()
    operacoes["data"] = pd.to_datetime(operacoes["data"], errors="coerce")
    pesos["data"] = pd.to_datetime(pesos["data"], errors="coerce")
    if operacoes["data"].isna().any() or pesos["data"].isna().any():
        raise ValueError("Datas invalidas nas operacoes ou pesos")

    retornos = {
        (pd.Timestamp(linha.data), str(linha.ativo)): (
            float(linha.rend_decisao),
            float(linha.rend_venda),
        )
        for linha in operacoes[
            [
                "data", "ativo", "rend_decisao", "rend_venda",
                "dias_posicao_referencia",
            ]
        ].itertuples(index=False)
    }
    pesos_por_data = {
        pd.Timestamp(data): {
            str(linha.ativo): float(linha.peso)
            for linha in grupo.itertuples(index=False)
            if float(linha.peso) > EPSILON
        }
        for data, grupo in pesos.groupby("data", sort=True)
    }
    status_por_data = (
        pesos.groupby("data")["status"].first().to_dict()
        if not pesos.empty else {}
    )

    datas = sorted(pd.Timestamp(data) for data in operacoes["data"].unique())
    capital_disponivel = float(capital_inicial)
    capital_total_anterior = float(capital_inicial)
    posicoes: dict[str, dict[str, float]] = {}
    curva = []
    eventos = []
    limite = float(target) - 1.0

    for indice, data in enumerate(datas, 1):
        capital_inicio = capital_disponivel
        pesos_dia = pesos_por_data.get(data, {})
        livres = {
            ativo: peso
            for ativo, peso in pesos_dia.items()
            if ativo not in posicoes
        }
        pesos_efetivos = normalizar_pesos(livres)
        alocado = 0.0
        for ativo, peso in pesos_efetivos.items():
            valor = capital_inicio * peso
            if valor <= EPSILON:
                continue
            posicoes[ativo] = {"capital": valor, "dias": 1.0, "peso": peso}
            alocado += valor
            eventos.append(
                {
                    "data": data,
                    "ativo": ativo,
                    "evento": "entrada",
                    "peso_efetivo": peso,
                    "valor_principal": valor,
                    "retorno_aplicado": np.nan,
                    "valor_resgate": np.nan,
                    "lucro_prejuizo": np.nan,
                }
            )
        capital_disponivel -= alocado

        fechamentos_target = 0
        fechamentos_limite = 0
        posicoes_sem_linha_no_dia = 0
        for ativo in list(posicoes):
            chave = (data, ativo)
            if chave not in retornos:
                # Replica a regra do simulador original: o calendario da
                # carteira continua andando e, quando o ativo nao possui uma
                # linha nessa data, o retorno aplicado e neutro. A ocorrencia
                # deixa de ser silenciosa e fica contabilizada no relatorio.
                posicoes_sem_linha_no_dia += 1
                decisao, venda = 0.0, 0.0
            else:
                decisao, venda = retornos[chave]
            posicao_aberta = posicoes[ativo]
            retorno_aplicado = None
            evento = None
            if decisao >= limite:
                retorno_aplicado = limite
                evento = "saida_alvo"
                fechamentos_target += 1
            elif int(posicao_aberta["dias"]) >= HORIZONTE_OPERACAO:
                retorno_aplicado = venda
                evento = "saida_limite_4"
                fechamentos_limite += 1

            if evento is None:
                posicao_aberta["dias"] += 1
                continue

            principal = float(posicao_aberta["capital"])
            resgate = principal * (1.0 + float(retorno_aplicado))
            capital_disponivel += resgate
            eventos.append(
                {
                    "data": data,
                    "ativo": ativo,
                    "evento": evento,
                    "peso_efetivo": float(posicao_aberta["peso"]),
                    "valor_principal": principal,
                    "retorno_aplicado": float(retorno_aplicado),
                    "valor_resgate": resgate,
                    "lucro_prejuizo": resgate - principal,
                }
            )
            del posicoes[ativo]

        capital_retido = sum(item["capital"] for item in posicoes.values())
        capital_total = capital_disponivel + capital_retido
        curva.append(
            {
                "data": data,
                "status_alocacao": status_por_data.get(data, "sem_entradas"),
                "status_markowitz": status_por_data.get(data, "sem_entradas"),
                "capital_disponivel_inicio": capital_inicio,
                "capital_alocado_novo": alocado,
                "capital_disponivel_fim": capital_disponivel,
                "capital_retido": capital_retido,
                "capital_total": capital_total,
                "retorno_diario": capital_total / capital_total_anterior - 1.0,
                "posicoes_abertas": len(posicoes),
                "fechamentos_target": fechamentos_target,
                "fechamentos_limite": fechamentos_limite,
                "posicoes_sem_linha_no_dia": posicoes_sem_linha_no_dia,
            }
        )
        capital_total_anterior = capital_total
        if indice % 750 == 0 or indice == len(datas):
            print(
                f"  capital: {indice}/{len(datas)} - {data.date()} - "
                f"R$ {capital_total:.2f}",
                flush=True,
            )

    if posicoes:
        raise RuntimeError(
            "A simulacao terminou com posicoes abertas; faltam os quatro "
            f"pregoes posteriores para: {sorted(posicoes)}"
        )
    return pd.DataFrame(curva), pd.DataFrame(eventos)


def assinatura_cenario(
    fingerprint: str,
    ativos: list[str],
    estrategia: str,
    target: float,
    janela: int,
    capital_inicial: float,
    alocacao: str,
    taxa_livre_risco: float,
) -> str:
    if alocacao == "minima_variancia":
        # Forma exata da assinatura v3: preserva os 36 checkpoints ja pagos.
        conteudo = {
            "versao": VERSAO_METODO,
            "fingerprint_sinais": fingerprint,
            "ativos": sorted(ativos),
            "estrategia": estrategia,
            "target": round(float(target), 3),
            "janela": int(janela),
            "capital_inicial": float(capital_inicial),
            "horizonte": HORIZONTE_OPERACAO,
        }
    else:
        conteudo = {
            "versao": VERSAO_GRADE,
            "fingerprint_sinais": fingerprint,
            "ativos": sorted(ativos),
            "estrategia": estrategia,
            "target": round(float(target), 3),
            "alocacao": alocacao,
            "janela": int(janela),
            "capital_inicial": float(capital_inicial),
            "horizonte": HORIZONTE_OPERACAO,
        }
        if alocacao == "max_sharpe":
            conteudo["taxa_livre_risco"] = float(taxa_livre_risco)
    bruto = json.dumps(conteudo, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(bruto.encode()).hexdigest()


def resumir_cenario(
    slug: str,
    estrategia: str,
    target: float,
    alocacao: str,
    ativos: list[str],
    operacoes: pd.DataFrame,
    pesos: pd.DataFrame,
    curva: pd.DataFrame,
    eventos: pd.DataFrame,
    capital_inicial: float,
    duracao: float,
) -> dict:
    capital = pd.to_numeric(curva["capital_total"], errors="coerce")
    drawdown = capital / capital.cummax() - 1.0
    saidas = eventos.loc[eventos["evento"].str.startswith("saida")] if not eventos.empty else eventos
    lucros = pd.to_numeric(saidas.get("lucro_prejuizo"), errors="coerce") if not saidas.empty else pd.Series(dtype=float)
    perdas = float(-lucros.loc[lucros < 0].sum()) if not lucros.empty else 0.0
    ganhos = float(lucros.loc[lucros > 0].sum()) if not lucros.empty else 0.0
    fator_lucro = ganhos / perdas if perdas > EPSILON else None
    status = pesos["status"].astype(str) if not pesos.empty else pd.Series(dtype=str)
    por_data = pesos["data"] if not pesos.empty else pd.Series(dtype="datetime64[ns]")

    def contar_dias_status(valor: str) -> int:
        if pesos.empty:
            return 0
        return int(status.eq(valor).groupby(por_data).max().sum())

    return {
        "cenario": slug,
        "estrategia": estrategia,
        "target": float(target),
        "alocacao": alocacao,
        "ativos": len(ativos),
        "data_inicial": pd.Timestamp(curva["data"].min()).strftime("%Y-%m-%d"),
        "data_final": pd.Timestamp(curva["data"].max()).strftime("%Y-%m-%d"),
        "capital_inicial": float(capital_inicial),
        "capital_final": float(capital.iloc[-1]),
        "retorno_acumulado_pct": float((capital.iloc[-1] / capital_inicial - 1) * 100),
        "drawdown_maximo_pct": float(drawdown.min() * 100),
        "sinais_positivos": int(operacoes["sinal"].sum()),
        "entradas_liberadas": int(operacoes["entrada_liberada"].sum()),
        "entradas_carteira": int(eventos["evento"].eq("entrada").sum()) if not eventos.empty else 0,
        "saidas_alvo": int(eventos["evento"].eq("saida_alvo").sum()) if not eventos.empty else 0,
        "saidas_limite_4": int(eventos["evento"].eq("saida_limite_4").sum()) if not eventos.empty else 0,
        "dias_com_posicao_sem_linha_do_ativo": int(
            curva["posicoes_sem_linha_no_dia"].gt(0).sum()
        ),
        "ocorrencias_posicao_sem_linha_do_ativo": int(
            curva["posicoes_sem_linha_no_dia"].sum()
        ),
        "fator_lucro": fator_lucro,
        "dias_com_1_n": contar_dias_status("1_n"),
        "dias_com_max_sharpe": contar_dias_status("max_sharpe"),
        "dias_com_minima_variancia": contar_dias_status("minima_variancia"),
        "dias_com_fallback_pesos_iguais": int(
            status.str.startswith("pesos_iguais").groupby(por_data).max().sum()
        ) if not pesos.empty else 0,
        "duracao_segundos": round(float(duracao), 3),
        "versao_metodo": (
            VERSAO_METODO if alocacao == "minima_variancia" else VERSAO_GRADE
        ),
    }


def caminhos_cenario(
    pastas: dict[str, Path],
    slug: str,
    slug_operacoes: str,
    alocacao: str,
) -> dict[str, Path]:
    pasta_pesos = (
        pastas["pesos_min_variancia"]
        if alocacao == "minima_variancia"
        else pastas["pesos_alocacoes"] / alocacao
    )
    return {
        "operacoes": pastas["operacoes"] / f"{slug_operacoes}.csv.gz",
        "eventos": pastas["operacoes"] / f"{slug}__eventos.csv.gz",
        "pesos": pasta_pesos / f"{slug}.csv.gz",
        "capital": pastas["capital"] / f"{slug}.csv",
        "resumo": pastas["relatorios"] / "cenarios" / f"{slug}.json",
        "marcador": pastas["relatorios"] / "checkpoints" / f"{slug}.json",
    }


def processar_cenario(
    pastas: dict[str, Path],
    pasta_curated: Path,
    painel_precos: pd.DataFrame,
    ativos: list[str],
    estrategia: str,
    target: float,
    alocacao: str,
    janela: int,
    capital_inicial: float,
    taxa_livre_risco: float,
    fingerprint: str,
    sobrescrever: bool,
) -> tuple[dict, bool]:
    slug_operacoes = slug_estrategia(estrategia, target)
    slug = slug_cenario(estrategia, target, alocacao)
    caminhos = caminhos_cenario(pastas, slug, slug_operacoes, alocacao)
    assinatura = assinatura_cenario(
        fingerprint, ativos, estrategia, target, janela, capital_inicial,
        alocacao, taxa_livre_risco,
    )
    marcador = {}
    if caminhos["marcador"].exists():
        marcador = json.loads(caminhos["marcador"].read_text(encoding="utf-8"))
    arquivos_prontos = all(
        caminhos[chave].exists()
        for chave in ["operacoes", "eventos", "pesos", "capital", "resumo"]
    )
    if (
        not sobrescrever
        and arquivos_prontos
        and marcador.get("assinatura") == assinatura
    ):
        print(f"[pular] {slug}: cenario ja concluido", flush=True)
        return json.loads(caminhos["resumo"].read_text(encoding="utf-8")), False
    if marcador and marcador.get("assinatura") != assinatura:
        print(f"[recalcular] {slug}: fonte ou parametros mudaram", flush=True)

    inicio = time.time()
    print(f"[cenario] {slug} | {alocacao}", flush=True)
    operacoes_novas = not caminhos["operacoes"].exists()
    if operacoes_novas:
        operacoes = preparar_operacoes(
            pastas["sinais"], pasta_curated, ativos, target, estrategia
        )
        salvar_csv_atomico(operacoes, caminhos["operacoes"], compactar=True)
    else:
        operacoes = pd.read_csv(caminhos["operacoes"])
        operacoes["data"] = pd.to_datetime(operacoes["data"], errors="coerce")
        if operacoes["data"].isna().any():
            raise ValueError(f"Datas invalidas em {caminhos['operacoes']}")

    pesos = calcular_pesos_alocacao(
        operacoes, painel_precos, janela, alocacao, taxa_livre_risco
    )
    curva, eventos = simular_carteira(
        operacoes, pesos, target, capital_inicial
    )
    resumo = resumir_cenario(
        slug, estrategia, target, alocacao, ativos, operacoes, pesos, curva,
        eventos, capital_inicial, time.time() - inicio,
    )
    resumo["assinatura"] = assinatura
    salvar_csv_atomico(eventos, caminhos["eventos"], compactar=True)
    salvar_csv_atomico(pesos, caminhos["pesos"], compactar=True)
    salvar_csv_atomico(curva, caminhos["capital"])
    salvar_json_atomico(resumo, caminhos["resumo"])
    salvar_json_atomico(
        {
            "assinatura": assinatura,
            "cenario": slug,
            "alocacao": alocacao,
            "concluido_em": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        caminhos["marcador"],
    )
    print(
        f"[ok] {slug}: capital final R$ {resumo['capital_final']:.2f} | "
        f"{resumo['duracao_segundos'] / 60:.1f} min",
        flush=True,
    )
    return resumo, True


def consolidar_relatorios(
    pastas: dict[str, Path],
    estrategias_esperadas: list[str],
    targets_esperados: list[float],
    alocacoes_esperadas: list[str],
) -> tuple[pd.DataFrame, bool]:
    pasta_cenarios = pastas["relatorios"] / "cenarios"
    resumos = []
    for caminho in sorted(pasta_cenarios.glob("*.json")):
        resumo = json.loads(caminho.read_text(encoding="utf-8"))
        alocacao = resumo.get("alocacao", "minima_variancia")
        resumo["alocacao"] = alocacao
        resumo["cenario_arquivo"] = resumo["cenario"]
        resumo["cenario"] = slug_cenario(
            resumo["estrategia"],
            float(resumo["target"]),
            alocacao,
            preservar_min_variancia_legada=False,
        )
        resumo.setdefault("dias_com_1_n", 0)
        resumo.setdefault("dias_com_max_sharpe", 0)
        resumo.setdefault("dias_com_minima_variancia", 0)
        resumo.setdefault("dias_com_fallback_pesos_iguais", 0)
        resumos.append(resumo)
    if not resumos:
        raise RuntimeError("Nenhum cenario concluido para consolidar")
    df = pd.DataFrame(resumos)
    df["target"] = pd.to_numeric(df["target"], errors="raise").round(3)
    chaves = ["estrategia", "target", "alocacao"]
    duplicadas = df.duplicated(chaves, keep=False)
    if duplicadas.any():
        exemplos = df.loc[duplicadas, chaves + ["cenario_arquivo"]].to_dict("records")
        raise RuntimeError(f"Cenarios duplicados na grade: {exemplos[:10]}")
    df = df.sort_values(
        ["capital_final", "estrategia", "target", "alocacao"],
        ascending=[False, True, True, True],
    )
    salvar_csv_atomico(df, pastas["relatorios"] / "resumo_cenarios.csv")

    esperados = {
        (estrategia, round(float(target), 3), alocacao)
        for estrategia in estrategias_esperadas
        for target in targets_esperados
        for alocacao in alocacoes_esperadas
    }
    presentes = {
        (str(linha.estrategia), round(float(linha.target), 3), str(linha.alocacao))
        for linha in df.itertuples(index=False)
    }
    completo = esperados.issubset(presentes)

    for alocacao in alocacoes_esperadas:
        esperados_alocacao = {
            (estrategia, round(float(target), 3), alocacao)
            for estrategia in estrategias_esperadas
            for target in targets_esperados
        }
        if not esperados_alocacao.issubset(presentes):
            continue
        ranking_alocacao = df.loc[df["alocacao"].eq(alocacao)].copy()
        ranking_alocacao.insert(0, "posicao", range(1, len(ranking_alocacao) + 1))
        salvar_csv_atomico(
            ranking_alocacao,
            pastas["relatorios"] / f"ranking_{alocacao}.csv",
        )
        salvar_csv_atomico(
            ranking_alocacao.head(6),
            pastas["relatorios"] / f"ranking_top6_{alocacao}.csv",
        )

    if completo:
        mascara = [
            (str(linha.estrategia), round(float(linha.target), 3), str(linha.alocacao))
            in esperados
            for linha in df.itertuples(index=False)
        ]
        ranking = df.loc[mascara].copy()
        ranking.insert(0, "posicao", range(1, len(ranking) + 1))
        salvar_csv_atomico(
            ranking, pastas["relatorios"] / "ranking_completo.csv"
        )
        salvar_csv_atomico(
            ranking.head(6), pastas["relatorios"] / "ranking_top6.csv"
        )
    return df, completo


def self_test() -> None:
    datas = pd.bdate_range("2020-01-02", periods=6)
    base = pd.DataFrame(
        {
            "ativo": "TESTE3",
            "data": datas,
            "Open": [10.0] * 6,
            "High": [10.0, 10.1, 10.1, 10.1, 10.1, 10.1],
            "Close": [10.0, 10.0, 10.0, 10.0, 9.5, 10.0],
            "sinal": [1, 1, 1, 1, 0, 0],
        }
    )
    trilha = calcular_trilha_ativo(base, 1.02)
    assert trilha.loc[1, "entrada_liberada"] == 1
    assert trilha["entrada_liberada"].sum() == 1
    assert trilha.loc[4, "dias_posicao_referencia"] == 4
    assert abs(trilha.loc[4, "rend_venda"] + 0.05) < 1e-12

    pesos = pd.DataFrame(
        [{"data": datas[1], "ativo": "TESTE3", "peso": 1.0, "status": "ativo_unico"}]
    )
    curva, eventos = simular_carteira(trilha, pesos, 1.02, 100.0)
    assert abs(curva.iloc[-1]["capital_total"] - 95.0) < 1e-9
    assert eventos["evento"].tolist() == ["entrada", "saida_limite_4"]

    # A reproducao conserva a convencao legada: dias do calendario global sem
    # linha do ativo consomem horizonte com retorno neutro e sao auditados.
    datas_globais = pd.bdate_range("2020-02-03", periods=7)
    datas_ativo = datas_globais[[0, 1, 4, 5, 6]]
    base_gap = pd.DataFrame(
        {
            "ativo": "GAP3",
            "data": datas_ativo,
            "Open": [10.0] * 5,
            "High": [10.0, 10.1, 10.1, 10.1, 10.1],
            "Close": [10.0, 10.0, 10.0, 10.0, 9.5],
            "sinal": [1, 0, 0, 0, 0],
        }
    )
    trilha_gap = calcular_trilha_ativo(base_gap, 1.02)
    calendario = pd.DataFrame(
        {
            "ativo": "CAL3",
            "data": datas_globais,
            "Open": 10.0,
            "High": 10.0,
            "Close": 10.0,
            "sinal": 0,
            "entrada_liberada": 0,
            "data_sinal_origem": "",
            "rend_decisao": 0.0,
            "rend_venda": 0.0,
            "dias_posicao_referencia": 0,
        }
    )
    operacoes_gap = pd.concat([trilha_gap, calendario], ignore_index=True)
    pesos_gap = pd.DataFrame(
        [{"data": datas_ativo[1], "ativo": "GAP3", "peso": 1.0, "status": "ativo_unico"}]
    )
    curva_gap, _ = simular_carteira(operacoes_gap, pesos_gap, 1.02, 100.0)
    assert abs(curva_gap.iloc[-1]["capital_total"] - 100.0) < 1e-9
    assert curva_gap["posicoes_sem_linha_no_dia"].sum() == 2

    indice = pd.bdate_range("2019-01-01", periods=80)
    painel = pd.DataFrame(
        {
            "A": 100.0 * np.cumprod(np.full(80, 1.0002)),
            "B": 100.0 * np.cumprod(1.0 + 0.01 * np.sin(np.arange(80))),
        },
        index=indice,
    )
    p, status, dados = otimizar_minima_variancia(painel, ["A", "B"], 75)
    assert status == "minima_variancia"
    assert len(dados) == 75
    assert abs(sum(p.values()) - 1.0) < 1e-8
    assert p["A"] > p.get("B", 0.0)

    indice_sharpe = pd.bdate_range("2019-01-01", periods=80)
    passo = np.arange(80, dtype=float)
    retornos_a = 0.0010 + 0.0015 * np.sin(passo / 5.0)
    retornos_b = 0.0001 + 0.0100 * np.cos(passo / 3.0)
    painel_sharpe = pd.DataFrame(
        {
            "A": 100.0 * np.cumprod(1.0 + retornos_a),
            "B": 100.0 * np.cumprod(1.0 + retornos_b),
        },
        index=indice_sharpe,
    )
    p_sharpe, status_sharpe, dados_sharpe = otimizar_max_sharpe(
        painel_sharpe, ["A", "B"], 75, TAXA_LIVRE_RISCO_PADRAO
    )
    assert status_sharpe == "max_sharpe"
    assert len(dados_sharpe) == 75
    assert abs(sum(p_sharpe.values()) - 1.0) < 1e-8
    assert all(0.0 <= peso <= 1.0 for peso in p_sharpe.values())
    assert p_sharpe.get("A", 0.0) > p_sharpe.get("B", 0.0)

    data_decisao = indice_sharpe[75]
    entradas_teste = pd.DataFrame(
        {
            "data": [data_decisao, data_decisao],
            "ativo": ["A", "B"],
            "entrada_liberada": [1, 1],
        }
    )
    pesos_sem_choque = calcular_pesos_alocacao(
        entradas_teste,
        painel_sharpe,
        75,
        "max_sharpe",
        TAXA_LIVRE_RISCO_PADRAO,
    )
    painel_com_futuro_alterado = painel_sharpe.copy()
    painel_com_futuro_alterado.loc[
        painel_com_futuro_alterado.index > data_decisao, "B"
    ] *= 100.0
    pesos_com_choque_futuro = calcular_pesos_alocacao(
        entradas_teste,
        painel_com_futuro_alterado,
        75,
        "max_sharpe",
        TAXA_LIVRE_RISCO_PADRAO,
    )
    assert np.allclose(
        pesos_sem_choque.sort_values("ativo")["peso"],
        pesos_com_choque_futuro.sort_values("ativo")["peso"],
        atol=1e-10,
    )
    assert pesos_iguais(["A", "B"]) == {"A": 0.5, "B": 0.5}
    assert slug_cenario("RNA_60", 1.01, "1_n") != slug_cenario(
        "RNA_60", 1.01, "max_sharpe"
    )
    print(
        "OK: sinal t, compra t+1, gaps neutros legados, saida no 4o pregao "
        "e alocacoes 1/n, Sharpe75 e minima variancia75 validadas"
    )


def main() -> None:
    projeto = localizar_projeto()
    experimento_padrao = (
        projeto / "data" / "experimentos" / "correcao_deslocamento_completo"
    )
    parser = argparse.ArgumentParser(
        description="Simula 12 estrategias em 3 targets e 3 alocacoes causais"
    )
    parser.add_argument("--raiz-experimento", default=str(experimento_padrao))
    parser.add_argument("--raiz-saida")
    parser.add_argument("--estrategias", nargs="*", choices=ESTRATEGIAS)
    parser.add_argument("--targets", nargs="*", type=float)
    parser.add_argument("--alocacoes", nargs="*", choices=ALOCACOES)
    parser.add_argument("--ativos", nargs="*")
    parser.add_argument(
        "--janela-covariancia", type=int, default=JANELA_COVARIANCIA_PADRAO
    )
    parser.add_argument("--capital-inicial", type=float, default=CAPITAL_INICIAL_PADRAO)
    parser.add_argument(
        "--taxa-livre-risco",
        type=float,
        default=TAXA_LIVRE_RISCO_PADRAO,
        help="Taxa anual usada somente no maximo Sharpe",
    )
    parser.add_argument("--sobrescrever", action="store_true")
    parser.add_argument("--somente-ranking", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.janela_covariancia < 2:
        raise ValueError("--janela-covariancia deve ser pelo menos 2")
    if args.capital_inicial <= 0:
        raise ValueError("--capital-inicial deve ser positivo")

    raiz_experimento = Path(args.raiz_experimento).expanduser().resolve()
    raiz_saida = (
        Path(args.raiz_saida).expanduser().resolve()
        if args.raiz_saida
        else raiz_experimento / "data" / "pos_processamento_corrigido"
    )
    pastas = pastas_saida(raiz_saida)
    criar_pastas(pastas)
    estrategias = args.estrategias or list(ESTRATEGIAS)
    targets = args.targets or list(TARGETS)
    alocacoes = args.alocacoes or list(ALOCACOES)
    invalidos = [t for t in targets if not any(np.isclose(t, x) for x in TARGETS)]
    if invalidos:
        raise ValueError(f"Targets invalidos: {invalidos}; validos={TARGETS}")
    targets = [next(x for x in TARGETS if np.isclose(t, x)) for t in targets]

    if args.somente_ranking:
        _, completo = consolidar_relatorios(
            pastas, ESTRATEGIAS, TARGETS, ALOCACOES
        )
        if not completo:
            raise RuntimeError("Ranking incompleto: ainda nao existem os 108 cenarios")
        print(f"[ok] {pastas['relatorios'] / 'ranking_completo.csv'}")
        print(f"[ok] {pastas['relatorios'] / 'ranking_top6.csv'}")
        return

    todos_ativos = listar_ativos_sinais(pastas["sinais"])
    if args.ativos:
        solicitados = [ativo.upper() for ativo in args.ativos]
        ausentes = sorted(set(solicitados) - set(todos_ativos))
        if ausentes:
            raise ValueError(f"Ativos sem sinais corrigidos: {ausentes}")
        ativos = solicitados
    else:
        marcador_sinais = raiz_saida / "SINAIS_CONCLUIDOS.txt"
        if not marcador_sinais.exists():
            raise RuntimeError(
                f"Sinais completos ainda nao confirmados: {marcador_sinais}"
            )
        ativos = todos_ativos

    fingerprint = fingerprint_sinais(pastas["sinais"], ativos)
    pasta_curated = projeto / "data" / "pre_process" / "curated"
    pasta_raw = projeto / "data" / "pre_process" / "raw" / "refinitiv"
    print(
        f"Ativos: {len(ativos)} | estrategias: {len(estrategias)} | "
        f"targets: {len(targets)} | alocacoes: {len(alocacoes)} | "
        f"cenarios: {len(estrategias) * len(targets) * len(alocacoes)}",
        flush=True,
    )
    painel_precos = carregar_painel_precos_raw(pasta_raw, ativos)

    for alocacao in alocacoes:
        for target in targets:
            for estrategia in estrategias:
                processar_cenario(
                    pastas, pasta_curated, painel_precos, ativos, estrategia,
                    target, alocacao, args.janela_covariancia,
                    args.capital_inicial, args.taxa_livre_risco, fingerprint,
                    args.sobrescrever,
                )

    _, completo = consolidar_relatorios(
        pastas, ESTRATEGIAS, TARGETS, ALOCACOES
    )
    execucao_integral = (
        not args.ativos
        and set(estrategias) == set(ESTRATEGIAS)
        and len(targets) == len(TARGETS)
        and all(any(np.isclose(t, x) for t in targets) for x in TARGETS)
        and set(alocacoes) == set(ALOCACOES)
    )
    if completo and execucao_integral:
        marcador = raiz_saida / "CAPITAL_CONCLUIDO.txt"
        marcador.write_text(
            time.strftime("%Y-%m-%d %H:%M:%S")
            + f"\nativos={len(ativos)}"
            + f"\ncenarios={len(ESTRATEGIAS) * len(TARGETS) * len(ALOCACOES)}"
            + f"\nalocacoes={','.join(ALOCACOES)}\n",
            encoding="utf-8",
        )
        print(f"[pipeline de capital concluido] {marcador}", flush=True)
    else:
        print("Execucao parcial concluida; ranking final ainda nao foi marcado.")


if __name__ == "__main__":
    main()
