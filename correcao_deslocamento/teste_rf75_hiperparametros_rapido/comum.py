"""Funcoes autocontidas compartilhadas pelo teste rapido."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from config import (
    CONFIGURACOES_RF,
    CORRELACAO_MAXIMA,
    FEATURES,
    GAP,
    JANELA,
    LIMIAR_SINAL,
    PASTA_CURATED,
    SEMENTE,
    TARGET,
    TARGET_TEXTO,
    VERSAO_METODO,
)


COLUNAS_PREDICAO = [
    "ativo",
    "data",
    "target",
    "janela",
    "deslocamento_teste",
    "config_id",
    "target_real",
    "target_pred",
    "probabilidade_classe_1",
    "Open",
    "High",
    "Close",
    "resultado_real",
    "data_inicio_janela",
    "data_final_janela",
    "features",
    "assinatura_metodo",
]


def salvar_json_atomico(conteudo, caminho):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix(caminho.suffix + ".tmp")
    temporario.write_text(
        json.dumps(conteudo, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporario, caminho)


def carregar_json(caminho, padrao=None):
    caminho = Path(caminho)
    if not caminho.exists():
        return {} if padrao is None else padrao
    return json.loads(caminho.read_text(encoding="utf-8"))


def salvar_csv_atomico(df, caminho, compression=None):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix(caminho.suffix + ".tmp")
    df.to_csv(temporario, index=False, compression=compression)
    os.replace(temporario, caminho)


def assinatura_configuracao():
    bruto = json.dumps(
        {
            "versao": VERSAO_METODO,
            "target": TARGET,
            "janela": JANELA,
            "gap": GAP,
            "features": FEATURES,
            "configuracoes": CONFIGURACOES_RF,
            "correlacao_maxima": CORRELACAO_MAXIMA,
            "limiar": LIMIAR_SINAL,
        },
        sort_keys=True,
    )
    return hashlib.sha256(bruto.encode("utf-8")).hexdigest()


def carregar_base(ativo):
    caminho = PASTA_CURATED / f"{ativo}_target_{TARGET_TEXTO}.csv"
    if not caminho.exists():
        raise FileNotFoundError(f"Base nao encontrada: {caminho}")
    base = pd.read_csv(caminho)
    obrigatorias = [
        "Exchange Date", "target", "resultado_real", "Open", "High", "Close",
        *FEATURES,
    ]
    faltantes = [coluna for coluna in obrigatorias if coluna not in base]
    if faltantes:
        raise ValueError(f"{ativo}: colunas ausentes: {faltantes}")
    base["Exchange Date"] = pd.to_datetime(base["Exchange Date"], errors="coerce")
    for coluna in ["target", "resultado_real", "Open", "High", "Close", *FEATURES]:
        base[coluna] = pd.to_numeric(base[coluna], errors="coerce")
    # As ultimas quatro linhas nao possuem futuro observavel para formar o alvo.
    base = base.dropna(
        subset=["Exchange Date", "target", "resultado_real", *FEATURES]
    ).copy()
    base["target"] = base["target"].astype(int)
    return base.sort_values("Exchange Date").reset_index(drop=True)


def selecionar_features(x_treino, correlacao_maxima=CORRELACAO_MAXIMA):
    """Seleciona somente no treino e preserva retornos de escala pequena."""
    x = x_treino.loc[:, FEATURES].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.fillna(x.median(numeric_only=True))
    candidatas = [
        coluna for coluna in FEATURES
        if coluna in x and x[coluna].nunique(dropna=True) > 1
    ]
    if not candidatas:
        raise ValueError("Janela sem feature nao constante")
    correlacao = x[candidatas].corr().abs()
    mantidas = []
    for coluna in candidatas:
        if all(
            pd.isna(correlacao.loc[coluna, anterior])
            or correlacao.loc[coluna, anterior] <= correlacao_maxima
            for anterior in mantidas
        ):
            mantidas.append(coluna)
    return mantidas


def transformar(x_treino, x_teste, colunas):
    treino = x_treino.loc[:, colunas].apply(pd.to_numeric, errors="coerce")
    teste = x_teste.loc[:, colunas].apply(pd.to_numeric, errors="coerce")
    treino = treino.replace([np.inf, -np.inf], np.nan)
    teste = teste.replace([np.inf, -np.inf], np.nan)
    medianas = treino.median(numeric_only=True)
    treino = treino.fillna(medianas)
    teste = teste.fillna(medianas)
    if treino.isna().any().any() or teste.isna().any().any():
        raise ValueError("Feature totalmente ausente na janela")
    scaler = StandardScaler()
    return scaler.fit_transform(treino), scaler.transform(teste)


def prever_probabilidade(modelo, x):
    mapa = {classe: indice for indice, classe in enumerate(modelo.classes_)}
    if 1 not in mapa:
        return np.zeros(len(x), dtype=float)
    return modelo.predict_proba(x)[:, mapa[1]]


def ajustar_e_prever(
    x_treino,
    y_treino,
    x_teste,
    parametros,
    n_jobs=1,
    colunas_fixadas=None,
):
    # Para isolar apenas os hiperparametros, o protocolo preserva a regra do
    # piloto anterior: features escolhidas na primeira janela de cada ano e
    # reutilizadas naquele ano. A imputacao e a escala continuam sendo refeitas
    # exclusivamente na janela corrente de treino.
    colunas = list(colunas_fixadas) if colunas_fixadas else selecionar_features(x_treino)
    treino, teste = transformar(x_treino, x_teste, colunas)
    classes = np.unique(y_treino)
    if len(classes) == 1:
        probabilidades = np.repeat(float(classes[0]), len(x_teste))
    else:
        modelo = RandomForestClassifier(
            **parametros,
            random_state=SEMENTE,
            n_jobs=n_jobs,
        )
        modelo.fit(treino, y_treino)
        probabilidades = prever_probabilidade(modelo, teste)
    predicoes = (probabilidades >= LIMIAR_SINAL).astype(int)
    return probabilidades, predicoes, colunas


def limites_treino(indice_teste):
    fim = int(indice_teste) - GAP
    inicio = fim - JANELA
    if inicio < 0:
        raise ValueError("Historico insuficiente para janela e gap")
    return inicio, fim


def indices_validacao_mensal(base, inicio, fim):
    """Uma previsao rolling no ultimo pregao de cada mes de 2015--2019."""
    datas = base["Exchange Date"]
    elegiveis = base.loc[datas.between(pd.Timestamp(inicio), pd.Timestamp(fim))].copy()
    if elegiveis.empty:
        return []
    elegiveis["mes"] = elegiveis["Exchange Date"].dt.to_period("M")
    indices = elegiveis.groupby("mes", sort=True).tail(1).index.tolist()
    return [indice for indice in indices if indice - GAP - JANELA >= 0]


def indices_holdout(base, inicio, fim):
    datas = base["Exchange Date"]
    indices = base.index[datas.between(pd.Timestamp(inicio), pd.Timestamp(fim))]
    return [int(indice) for indice in indices if indice - GAP - JANELA >= 0]


def features_por_ano(base, indices):
    """Replica a selecao anual do piloto, sempre usando somente dados passados."""
    anos = sorted({int(base.at[indice, "Exchange Date"].year) for indice in indices})
    resultado = {}
    for ano in anos:
        candidatos = [
            int(indice)
            for indice in base.index[base["Exchange Date"].dt.year.eq(ano)]
            if int(indice) - GAP - JANELA >= 0
        ]
        if not candidatos:
            raise ValueError(f"Sem janela elegivel para selecionar features de {ano}")
        primeiro = min(candidatos)
        inicio, fim = limites_treino(primeiro)
        resultado[ano] = selecionar_features(base.loc[inicio : fim - 1, FEATURES])
    return resultado


def registro_predicao(base, ativo, indice, config_id, probabilidade, predicao, colunas):
    inicio, fim = limites_treino(indice)
    return {
        "ativo": ativo,
        "data": base.at[indice, "Exchange Date"].strftime("%Y-%m-%d"),
        "target": TARGET,
        "janela": JANELA,
        "deslocamento_teste": GAP,
        "config_id": config_id,
        "target_real": int(base.at[indice, "target"]),
        "target_pred": int(predicao),
        "probabilidade_classe_1": float(probabilidade),
        "Open": float(base.at[indice, "Open"]),
        "High": float(base.at[indice, "High"]),
        "Close": float(base.at[indice, "Close"]),
        "resultado_real": float(base.at[indice, "resultado_real"]),
        "data_inicio_janela": base.at[inicio, "Exchange Date"].strftime("%Y-%m-%d"),
        "data_final_janela": base.at[fim - 1, "Exchange Date"].strftime("%Y-%m-%d"),
        "features": json.dumps(colunas, ensure_ascii=False),
        "assinatura_metodo": assinatura_configuracao(),
    }


def prever_indice(
    base,
    ativo,
    indice,
    configuracao,
    n_jobs=1,
    colunas_fixadas=None,
):
    inicio, fim = limites_treino(indice)
    x_treino = base.loc[inicio : fim - 1, FEATURES]
    y_treino = base.loc[inicio : fim - 1, "target"].to_numpy(dtype=int)
    x_teste = base.loc[[indice], FEATURES]
    probabilidades, predicoes, colunas = ajustar_e_prever(
        x_treino,
        y_treino,
        x_teste,
        configuracao["params"],
        n_jobs=n_jobs,
        colunas_fixadas=colunas_fixadas,
    )
    return registro_predicao(
        base,
        ativo,
        indice,
        configuracao["id"],
        probabilidades[0],
        predicoes[0],
        colunas,
    )

