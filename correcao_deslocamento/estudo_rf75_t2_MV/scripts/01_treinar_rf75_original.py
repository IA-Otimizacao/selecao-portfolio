"""Retreino controlado RF75/2% reproduzindo a implementação original com gap 4."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

from config import (
    ALVO_TEXTO,
    DESLOCAMENTO_TESTE,
    FEATURES,
    HORIZONTE_ALVO,
    JANELA_TREINO,
    PASTA_CURATED,
    PASTA_PREDICOES,
    PASTA_PROJETO,
    SEMENTE,
    criar_pastas_saida,
)
from util import carregar_json, chave_cache, salvar_json_atomico

# Importante: esta é a função real do pipeline, inclusive o
# feature_engine.selection.DropCorrelatedFeatures. Não é uma aproximação local.
if str(PASTA_PROJETO) not in sys.path:
    sys.path.insert(0, str(PASTA_PROJETO))
from src.utils import features_selection


GRADE_RF = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5, 10],
}
ARQUIVO_CACHE_LOCAL = PASTA_PREDICOES / "parametros_rf75.json"
FONTES_CACHE = (
    PASTA_PROJETO
    / "data/experimentos/correcao_deslocamento_completo/data/train/params_cache.json",
    PASTA_PROJETO / "data/train/params_cache.json",
)


def parametros_rf(parametros):
    permitidos = RandomForestClassifier().get_params().keys()
    saida = {k: v for k, v in parametros.items() if k in permitidos}
    saida["random_state"] = SEMENTE
    # Paraleliza as árvores sem alterar a semente ou a lógica do estimador.
    saida["n_jobs"] = -1
    return saida


def carregar_cache_inicial():
    combinado = {}
    # A fonte principal prevalece. O cache é somente lido e copiado localmente.
    for caminho in reversed(FONTES_CACHE):
        combinado.update(carregar_json(caminho))
    combinado.update(carregar_json(ARQUIVO_CACHE_LOCAL))
    return combinado


def grid_original(x_treino, y_grid):
    grade = GridSearchCV(
        RandomForestClassifier(random_state=SEMENTE),
        GRADE_RF,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
    )
    grade.fit(x_treino, y_grid)
    return parametros_rf(grade.best_estimator_.get_params())


def recalcular_target(base, multiplicador, horizonte):
    """Recalcula o rótulo sem modificar os arquivos curated originais."""
    if horizonte == 4:
        return base
    if horizonte != 1:
        raise ValueError(f"Horizonte ainda não implementado neste estudo: {horizonte}")

    base = base.copy()
    compra = pd.to_numeric(base["Open"], errors="coerce").shift(-1)
    maxima = pd.to_numeric(base["High"], errors="coerce").shift(-1)
    fechamento = pd.to_numeric(base["Close"], errors="coerce").shift(-1)
    valido = compra.notna() & maxima.notna() & fechamento.notna()
    atingiu = valido & maxima.ge(compra * multiplicador)
    venda = fechamento.where(~atingiu, compra * multiplicador)

    base["compra"] = compra
    base["maximo"] = maxima
    base["venda"] = venda
    base["target"] = atingiu.astype(int)
    base["resultado_real"] = venda.div(compra).sub(1.0)
    return base.loc[valido].reset_index(drop=True)


def treinar_ativo(caminho, cache, sobrescrever=False):
    ativo = caminho.name.split("_target_")[0]
    saida = PASTA_PREDICOES / f"{ativo}.csv.gz"
    if saida.exists() and not sobrescrever:
        print(f"[pular] {ativo}: previsão local completa já existe", flush=True)
        return

    base = pd.read_csv(caminho)
    base_grid = pd.read_csv(PASTA_CURATED / f"{ativo}_target_1.01.csv")
    base = recalcular_target(base, 1.02, HORIZONTE_ALVO)
    base_grid = recalcular_target(base_grid, 1.01, HORIZONTE_ALVO)
    obrigatorias = ["Exchange Date", "target", "resultado_real", "Open", "High", "Close", *FEATURES]
    faltantes = [c for c in obrigatorias if c not in base]
    if faltantes:
        raise ValueError(f"{ativo}: colunas ausentes: {faltantes}")
    if len(base_grid) != len(base):
        raise ValueError(f"{ativo}: alvos 1% e 2% têm tamanhos diferentes")

    base["Exchange Date"] = pd.to_datetime(base["Exchange Date"], errors="coerce")
    base_grid["Exchange Date"] = pd.to_datetime(base_grid["Exchange Date"], errors="coerce")
    if not base["Exchange Date"].equals(base_grid["Exchange Date"]):
        raise ValueError(f"{ativo}: datas dos alvos 1% e 2% não coincidem")

    x = base[FEATURES]
    y = base["target"].to_numpy()
    y_grid = base_grid["target"].to_numpy()
    total = len(base) - JANELA_TREINO - DESLOCAMENTO_TESTE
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
            features_por_ano[ano] = list(
                features_selection(x_janela, correlation_threshold=0.8).columns
            )
        colunas = features_por_ano[ano]
        scaler = StandardScaler()
        x_treino = scaler.fit_transform(x_janela[colunas])
        x_teste = scaler.transform(x.iloc[[idx_teste]][colunas])

        classes = np.unique(y_janela)
        origem = "classe_unica"
        if len(classes) == 1:
            predicao = int(classes[0])
            probabilidade = float(predicao)
        else:
            chave = chave_cache(ativo, ano, JANELA_TREINO)
            if chave not in cache:
                # O pipeline original visita target 1.01 antes de 1.02 e reutiliza
                # os parâmetros por ativo/ano/janela. Este fallback preserva isso.
                y_janela_grid = y_grid[i : i + JANELA_TREINO]
                if len(np.unique(y_janela_grid)) < 2:
                    raise RuntimeError(f"{ativo}/{ano}: cache ausente e target 1% tem classe única")
                cache[chave] = grid_original(x_treino, y_janela_grid)
                salvar_json_atomico(cache, ARQUIVO_CACHE_LOCAL)
                origem = "grid_target_1.01"
            else:
                origem = "cache_original"
            modelo = RandomForestClassifier(**parametros_rf(cache[chave]))
            modelo.fit(x_treino, y_janela)
            predicao = int(modelo.predict(x_teste)[0])
            probabilidade = float(
                dict(zip(modelo.classes_, modelo.predict_proba(x_teste)[0])).get(1, 0.0)
            )

        registros.append(
            {
                "ativo": ativo,
                "data": data_teste.strftime("%Y-%m-%d"),
                "target": 1.02,
                "janela": JANELA_TREINO,
                "tecnica": "Random Forest",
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
                "origem_parametros": origem,
            }
        )
        if (i + 1) % 500 == 0 or i + 1 == total:
            print(f"  {ativo}: {i + 1}/{total}", flush=True)

    pd.DataFrame(registros).to_csv(saida, index=False, compression="gzip")
    salvar_json_atomico(cache, ARQUIVO_CACHE_LOCAL)
    print(f"[ok] {ativo}: {total} previsões em {(time.time()-inicio)/60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ativos", nargs="*")
    parser.add_argument("--sobrescrever", action="store_true")
    args = parser.parse_args()
    criar_pastas_saida()
    caminhos = sorted(PASTA_CURATED.glob(f"*_target_{ALVO_TEXTO}.csv"))
    if args.ativos:
        filtro = {a.upper() for a in args.ativos}
        caminhos = [p for p in caminhos if p.name.split("_target_")[0].upper() in filtro]
    if not caminhos:
        raise FileNotFoundError("Nenhum ativo correspondente encontrado")
    cache = carregar_cache_inicial()
    salvar_json_atomico(cache, ARQUIVO_CACHE_LOCAL)
    print(
        f"RF75 target 2% | gap={DESLOCAMENTO_TESTE} | {len(caminhos)} ativos | "
        "feature selection original",
        flush=True,
    )
    for caminho in caminhos:
        treinar_ativo(caminho, cache, sobrescrever=args.sobrescrever)


if __name__ == "__main__":
    main()
