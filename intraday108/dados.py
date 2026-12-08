"""Leitura dos dois formatos Refinitiv e conjunto r1–r15 usado na referência."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

COLUNAS_REFINITIV_NOVAS = {
    "Date": "Exchange Date",
    "ACVOL_UNS": "Volume",
    "OPEN_PRC": "Open",
    "HIGH_1": "High",
    "LOW_1": "Low",
    "TRDPRC_1": "Close",
}

COLUNAS_REFINITIV_PADRAO = ["Exchange Date", "Close", "Open", "Low", "High", "Volume"]


def ler_csv_refinitiv(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        primeira_linha = f.readline()

    separador = ";" if primeira_linha.count(";") > primeira_linha.count(",") else ","

    return pd.read_csv(path, sep=separador, encoding="utf-8-sig")


def normalizar_colunas_refinitiv(base_dados):
    base_dados = base_dados.copy()
    base_dados.columns = [
        str(col).strip().replace("\ufeff", "") for col in base_dados.columns
    ]

    base_dados = base_dados.rename(columns=COLUNAS_REFINITIV_NOVAS)
    base_dados = base_dados.drop(columns=["BID", "ASK"], errors="ignore")

    colunas_faltantes = [
        col for col in COLUNAS_REFINITIV_PADRAO if col not in base_dados.columns
    ]

    if colunas_faltantes:
        raise ValueError(
            f"Colunas obrigatórias ausentes no arquivo Refinitiv: {colunas_faltantes}"
        )

    return base_dados[COLUNAS_REFINITIV_PADRAO].copy()


def converter_data_refinitiv(coluna_data):
    if pd.api.types.is_datetime64_any_dtype(coluna_data):
        return pd.to_datetime(coluna_data, errors="coerce")

    datas_texto = coluna_data.astype(str).str.strip()
    datas_texto = datas_texto.replace(
        {
            "": np.nan,
            "nan": np.nan,
            "NaN": np.nan,
            "NaT": np.nan,
            "None": np.nan,
        }
    )

    datas = pd.to_datetime(datas_texto, errors="coerce")

    meses_pt = {
        "jan": "Jan",
        "fev": "Feb",
        "mar": "Mar",
        "abr": "Apr",
        "mai": "May",
        "jun": "Jun",
        "jul": "Jul",
        "ago": "Aug",
        "set": "Sep",
        "out": "Oct",
        "nov": "Nov",
        "dez": "Dec",
    }

    datas_pt = datas_texto.str.lower().str.replace(".", "", regex=False)

    for mes_pt, mes_en in meses_pt.items():
        datas_pt = datas_pt.str.replace(f"-{mes_pt}-", f"-{mes_en}-", regex=False)

    pendentes = datas.isna()

    if pendentes.any():
        datas_pt_convertidas = pd.to_datetime(
            datas_pt.loc[pendentes], format="%d-%b-%Y", errors="coerce"
        )
        datas.loc[pendentes] = datas_pt_convertidas

    pendentes = datas.isna()

    if pendentes.any():
        datas_dayfirst = pd.to_datetime(
            datas_texto.loc[pendentes], dayfirst=True, errors="coerce"
        )
        datas.loc[pendentes] = datas_dayfirst

    return datas


def converter_numero_refinitiv(coluna):
    if pd.api.types.is_numeric_dtype(coluna):
        return pd.to_numeric(coluna, errors="coerce")

    valores = coluna.astype(str).str.strip()
    valores = valores.str.replace("\u00a0", "", regex=False)
    valores = valores.replace(
        {
            "": np.nan,
            "nan": np.nan,
            "NaN": np.nan,
            "None": np.nan,
        }
    )

    tem_virgula = valores.str.contains(",", na=False)

    valores.loc[tem_virgula] = (
        valores.loc[tem_virgula]
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )

    return pd.to_numeric(valores, errors="coerce")


def ler_precos(dados, ativo):
    caminho = Path(dados) / "raw" / "refinitiv" / f"{ativo}.csv"
    tabela = normalizar_colunas_refinitiv(ler_csv_refinitiv(caminho))
    tabela["Exchange Date"] = converter_data_refinitiv(tabela["Exchange Date"])
    tabela = tabela.set_index("Exchange Date").sort_index()
    if tabela.index.hasnans or not tabela.index.is_unique:
        raise ValueError(f"Datas inválidas ou duplicadas em {caminho}")
    return tabela.apply(converter_numero_refinitiv)


def universo(dados):
    caminho = Path(dados) / "ibov" / "ibov_completo_tratado.csv"
    membros = pd.read_csv(caminho, index_col="Exchange Date", parse_dates=True)
    if not membros.index.is_unique or not membros.index.is_monotonic_increasing:
        raise ValueError(f"Calendário fora de ordem ou duplicado em {caminho}")
    antes = ler_precos(dados, "PETR4").loc[:"2004-12-31"].dropna().index[-260:]
    calendario = antes.append(membros.index)
    if not calendario.is_unique or not calendario.is_monotonic_increasing:
        raise ValueError("Pré-histórico e composição com datas incompatíveis")
    ativos = membros.columns[membros.eq(1).any()].tolist()
    return membros, calendario, ativos


def indicadores(base_dados):
    base_dados["r1"] = np.log(base_dados["Close"] / base_dados["Close"].shift(1))
    base_dados["r2"] = np.log(
        base_dados["Close"].shift(1) / base_dados["Close"].shift(2)
    )
    base_dados["r3"] = np.log(
        base_dados["Close"].shift(2) / base_dados["Close"].shift(3)
    )
    base_dados["r4"] = np.log(
        base_dados["Close"].shift(3) / base_dados["Close"].shift(4)
    )

    # Relações entre preços de abertura e máximos
    base_dados["r5"] = np.log(base_dados["High"] / base_dados["Open"])
    base_dados["r6"] = np.log(base_dados["High"] / base_dados["Open"].shift(1))
    base_dados["r7"] = np.log(base_dados["High"] / base_dados["Open"].shift(2))
    base_dados["r8"] = np.log(base_dados["High"] / base_dados["Open"].shift(3))

    # Relações entre máximos e abertura
    base_dados["r9"] = np.log(base_dados["High"].shift(1) / base_dados["Open"].shift(1))
    base_dados["r10"] = np.log(
        base_dados["High"].shift(2) / base_dados["Open"].shift(2)
    )
    base_dados["r11"] = np.log(
        base_dados["High"].shift(3) / base_dados["Open"].shift(3)
    )

    # Relações com mínimas
    base_dados["r12"] = np.log(base_dados["Low"] / base_dados["Open"])
    base_dados["r13"] = np.log(base_dados["Low"].shift(1) / base_dados["Open"].shift(1))
    base_dados["r14"] = np.log(base_dados["Low"].shift(2) / base_dados["Open"].shift(2))
    base_dados["r15"] = np.log(base_dados["Low"].shift(3) / base_dados["Open"].shift(3))

    return base_dados[[f"r{i}" for i in range(1, 16)]]


@lru_cache(maxsize=4)
def historico(dados, ativo, datas_ns):
    calendario = pd.to_datetime(np.frombuffer(datas_ns, dtype="int64"))
    tabela = ler_precos(dados, ativo).reindex(calendario)
    ohlc_valido = (
        tabela.gt(0).all(axis=1)
        & tabela.High.ge(tabela[["Open", "Low", "Close"]].max(axis=1))
        & tabela.Low.le(tabela[["Open", "High", "Close"]].min(axis=1))
    )
    x = indicadores(tabela.loc[ohlc_valido].copy()).reindex(calendario).to_numpy()
    amplitude = np.where(ohlc_valido, tabela.High / tabela.Open - 1, np.nan)
    precos = tabela[["Open", "High", "Close"]].where(lambda p: p.gt(0)).to_numpy()
    return x, amplitude, precos
