import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


MAPA_COLUNAS_REFINITIV = {
    "Date": "Exchange Date",
    "ACVOL_UNS": "Volume",
    "OPEN_PRC": "Open",
    "HIGH_1": "High",
    "LOW_1": "Low",
    "TRDPRC_1": "Close",
}


def ler_csv_refinitiv(caminho):
    caminho = Path(caminho)
    with caminho.open("r", encoding="utf-8-sig") as arquivo:
        primeira_linha = arquivo.readline()
    separador = ";" if primeira_linha.count(";") > primeira_linha.count(",") else ","
    df = pd.read_csv(caminho, sep=separador, encoding="utf-8-sig")
    df.columns = [str(col).strip().replace("\ufeff", "") for col in df.columns]
    df = df.rename(columns=MAPA_COLUNAS_REFINITIV)
    return df


def converter_numero_refinitiv(serie):
    if pd.api.types.is_numeric_dtype(serie):
        return pd.to_numeric(serie, errors="coerce")
    valores = serie.astype(str).str.strip().str.replace("\u00a0", "", regex=False)
    valores = valores.replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan})
    tem_virgula = valores.str.contains(",", na=False)
    valores.loc[tem_virgula] = (
        valores.loc[tem_virgula]
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(valores, errors="coerce")


def carregar_precos_validos_refinitiv(caminho):
    """Replica localmente a limpeza dos preços usada na base do Markowitz."""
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
    return df[colunas].copy()


def carregar_precos(caminho):
    df = ler_csv_refinitiv(caminho)
    obrigatorias = ["Exchange Date", "Open", "High", "Close"]
    faltantes = [col for col in obrigatorias if col not in df.columns]
    if faltantes:
        raise ValueError(f"Colunas ausentes em {caminho}: {faltantes}")
    df["Exchange Date"] = pd.to_datetime(df["Exchange Date"], errors="coerce")
    for col in ["Open", "High", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return (
        df.dropna(subset=obrigatorias)
        .drop_duplicates("Exchange Date", keep="last")
        .sort_values("Exchange Date")
        .reset_index(drop=True)
    )


def chave_cache(ativo, ano, janela):
    return json.dumps([ativo, "RF", int(ano), int(janela)], ensure_ascii=False)


def carregar_json(caminho, padrao=None):
    caminho = Path(caminho)
    if not caminho.exists():
        return {} if padrao is None else padrao
    with caminho.open("r", encoding="utf-8") as arquivo:
        return json.load(arquivo)


def salvar_json_atomico(dados, caminho):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix(caminho.suffix + ".tmp")
    with temporario.open("w", encoding="utf-8") as arquivo:
        json.dump(dados, arquivo, indent=2, ensure_ascii=False)
    os.replace(temporario, caminho)


def pesos_iguais(ativos):
    ativos = list(ativos)
    if not ativos:
        return {}
    peso = 1.0 / len(ativos)
    return {ativo: peso for ativo in ativos}


def normalizar_pesos(pesos):
    limpos = {ativo: max(0.0, float(valor)) for ativo, valor in pesos.items()}
    soma = sum(limpos.values())
    if soma <= 1e-12:
        return {}
    return {ativo: valor / soma for ativo, valor in limpos.items() if valor > 1e-12}


def resumo_curva(df, coluna, cenario):
    serie = pd.to_numeric(df[coluna], errors="coerce").dropna()
    datas = pd.to_datetime(df["data"], errors="coerce")
    retornos = serie.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)
    pico = serie.cummax()
    drawdown = serie / pico - 1
    return {
        "cenario": cenario,
        "data_inicial": datas.min().strftime("%Y-%m-%d"),
        "data_final": datas.max().strftime("%Y-%m-%d"),
        "capital_inicial": float(serie.iloc[0]),
        "capital_final": float(serie.iloc[-1]),
        "retorno_acumulado_pct": float((serie.iloc[-1] / serie.iloc[0] - 1) * 100),
        "drawdown_maximo_pct": float(drawdown.min() * 100),
        "volatilidade_diaria_pct": float(retornos.std(ddof=0) * 100),
    }
