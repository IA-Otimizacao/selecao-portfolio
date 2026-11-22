"""Treina somente Random Forest, janela 75 e alvo 2%, com embargo correto de 4 dias."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

from config import (
    ALVO_TEXTO,
    ARQUIVO_PARAMETROS_LEGADOS,
    DESLOCAMENTO_TESTE,
    FEATURES,
    JANELA_TREINO,
    PASTA_CURATED,
    PASTA_PREDICOES,
    SEMENTE,
    criar_pastas_saida,
)
from util import carregar_json, chave_cache, salvar_json_atomico


GRADE_RF = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5, 10],
}
ARQUIVO_CACHE_LOCAL = PASTA_PREDICOES / "parametros_rf75.json"


def selecionar_features(x_janela, limite_correlacao=0.8):
    """Reimplementa localmente: baixa variância e correlação alta."""
    seletor = VarianceThreshold(threshold=0.01)
    try:
        valores = seletor.fit_transform(x_janela)
        colunas = list(x_janela.columns[seletor.get_support()])
        filtrado = pd.DataFrame(valores, columns=colunas, index=x_janela.index)
    except ValueError:
        coluna = x_janela.var(numeric_only=True).idxmax()
        return [coluna]

    if filtrado.shape[1] < 2:
        return list(filtrado.columns)

    correlacao = filtrado.corr(method="pearson").abs()
    colunas = list(filtrado.columns)
    remover = {
        coluna
        for j, coluna in enumerate(colunas)
        if any(correlacao.iloc[:j, j] > limite_correlacao)
    }
    return [coluna for coluna in colunas if coluna not in remover]


def parametros_enxutos(parametros):
    permitidos = RandomForestClassifier().get_params().keys()
    saida = {k: v for k, v in parametros.items() if k in permitidos}
    saida["random_state"] = SEMENTE
    saida["n_jobs"] = -1
    return saida


def obter_parametros(ativo, ano, x_treino, y_treino, cache_local, cache_legado):
    chave = chave_cache(ativo, ano, JANELA_TREINO)
    if chave in cache_local:
        return parametros_enxutos(cache_local[chave]), "cache_local"
    if chave in cache_legado:
        parametros = parametros_enxutos(cache_legado[chave])
        cache_local[chave] = parametros
        return parametros, "cache_dados_legado"

    grade = GridSearchCV(
        RandomForestClassifier(random_state=SEMENTE, n_jobs=-1),
        GRADE_RF,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
    )
    grade.fit(x_treino, y_treino)
    parametros = parametros_enxutos(grade.best_estimator_.get_params())
    cache_local[chave] = parametros
    return parametros, "grid_search_local"


def treinar_ativo(caminho, sobrescrever=False):
    ativo = caminho.name.split("_target_")[0]
    saida = PASTA_PREDICOES / f"{ativo}.csv.gz"
    if saida.exists() and not sobrescrever:
        # Arquivos realmente produzidos por este treinador têm a coluna `features`.
        # Dados importados para validar o pós-pipeline não têm essa coluna e serão
        # substituídos quando a execução integral for solicitada.
        colunas_existentes = set(pd.read_csv(saida, nrows=0).columns)
        if {"features", "origem_parametros", "target_pred"}.issubset(colunas_existentes):
            print(f"[pular] {ativo}: treino local já existe")
            return
        print(f"[refazer] {ativo}: substituindo previsão importada por treino local")

    base = pd.read_csv(caminho)
    faltantes = [c for c in ["Exchange Date", "target", "resultado_real", *FEATURES] if c not in base]
    if faltantes:
        raise ValueError(f"{ativo}: colunas ausentes: {faltantes}")

    base["Exchange Date"] = pd.to_datetime(base["Exchange Date"], errors="coerce")
    base = base.dropna(subset=["Exchange Date", "target", *FEATURES]).reset_index(drop=True)
    x = base[FEATURES].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(base["target"], errors="coerce").astype(int).to_numpy()
    total = len(base) - JANELA_TREINO - DESLOCAMENTO_TESTE
    if total <= 0:
        print(f"[pular] {ativo}: histórico insuficiente")
        return

    cache_local = carregar_json(ARQUIVO_CACHE_LOCAL)
    cache_legado = carregar_json(ARQUIVO_PARAMETROS_LEGADOS)
    features_por_ano = {}
    registros = []
    inicio = time.time()

    for i in range(total):
        idx_teste = i + JANELA_TREINO + DESLOCAMENTO_TESTE
        data_teste = base.at[idx_teste, "Exchange Date"]
        ano = int(data_teste.year)
        x_janela = x.iloc[i : i + JANELA_TREINO]
        y_janela = y[i : i + JANELA_TREINO]

        if ano not in features_por_ano:
            features_por_ano[ano] = selecionar_features(x_janela)
        colunas = features_por_ano[ano]

        scaler = StandardScaler()
        x_treino = scaler.fit_transform(x_janela[colunas])
        x_teste = scaler.transform(x.iloc[[idx_teste]][colunas])
        classes = np.unique(y_janela)

        if len(classes) == 1:
            predicao = int(classes[0])
            probabilidade = float(predicao)
            origem_parametros = "classe_unica"
        else:
            parametros, origem_parametros = obter_parametros(
                ativo, ano, x_treino, y_janela, cache_local, cache_legado
            )
            modelo = RandomForestClassifier(**parametros)
            modelo.fit(x_treino, y_janela)
            predicao = int(modelo.predict(x_teste)[0])
            probabilidades = dict(zip(modelo.classes_, modelo.predict_proba(x_teste)[0]))
            probabilidade = float(probabilidades.get(1, 0.0))

        registros.append(
            {
                "ativo": ativo,
                "data": data_teste.strftime("%Y-%m-%d"),
                "janela": JANELA_TREINO,
                "deslocamento_teste": DESLOCAMENTO_TESTE,
                "data_inicio_janela": base.at[i, "Exchange Date"].strftime("%Y-%m-%d"),
                "data_final_janela": base.at[i + JANELA_TREINO - 1, "Exchange Date"].strftime("%Y-%m-%d"),
                "target_real": int(y[idx_teste]),
                "target_pred": predicao,
                "probabilidade_classe_1": probabilidade,
                "Open": float(base.at[idx_teste, "Open"]),
                "High": float(base.at[idx_teste, "High"]),
                "Close": float(base.at[idx_teste, "Close"]),
                "resultado_real": float(base.at[idx_teste, "resultado_real"]),
                "features": json.dumps(colunas, ensure_ascii=False),
                "origem_parametros": origem_parametros,
            }
        )

        if (i + 1) % 500 == 0 or i + 1 == total:
            print(f"  {ativo}: {i + 1}/{total}")

    pd.DataFrame(registros).to_csv(saida, index=False, compression="gzip")
    salvar_json_atomico(cache_local, ARQUIVO_CACHE_LOCAL)
    print(f"[ok] {ativo}: {len(registros)} previsões em {(time.time() - inicio) / 60:.1f} min")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ativos", nargs="*", help="Ex.: PETR4 VALE3. Omitir para todos.")
    parser.add_argument("--sobrescrever", action="store_true")
    args = parser.parse_args()
    criar_pastas_saida()

    caminhos = sorted(PASTA_CURATED.glob(f"*_target_{ALVO_TEXTO}.csv"))
    if args.ativos:
        filtro = {a.upper() for a in args.ativos}
        caminhos = [p for p in caminhos if p.name.split("_target_")[0].upper() in filtro]
    if not caminhos:
        raise FileNotFoundError("Nenhum ativo correspondente foi encontrado em curated.")

    print(
        f"RF75 alvo 2% | embargo={DESLOCAMENTO_TESTE} | ativos={len(caminhos)}\n"
        "Regra: treino [i:i+75], teste e avaliação em i+75+4."
    )
    for caminho in caminhos:
        treinar_ativo(caminho, sobrescrever=args.sobrescrever)


if __name__ == "__main__":
    main()
