"""Treina o piloto RF75/target 2% sem importar codigo do pipeline original.

As tres alteracoes experimentais sao:
1. selecao que remove apenas constantes e nao confunde escala com informacao;
2. cache novo cuja chave inclui explicitamente o target;
3. escolha de hiperparametros por validacao temporal purgada e retorno economico.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from config import (
    ATIVOS_PADRAO,
    CORRELACAO_MAXIMA,
    CV_SPLITS,
    CV_TEST_SIZE,
    FEATURES,
    GAP,
    GRADE_RF,
    JANELA,
    LIMIAR_SINAL,
    MIN_SINAIS_CV,
    PASTA_CURATED,
    PASTA_RESULTADOS_PADRAO,
    SEMENTE,
    TARGET,
    TARGET_TEXTO,
    criar_pastas,
)


VERSAO_METODO = "rf75_t2_features_constantes_cv_temporal_retorno_v1"
PENALIDADE_SEM_SINAIS = -1e100
COLUNAS_SAIDA = [
    "ativo",
    "data",
    "target",
    "janela",
    "tecnica",
    "deslocamento_teste",
    "data_inicio_janela",
    "data_final_janela",
    "target_real",
    "target_pred",
    "probabilidade_classe_1",
    "Open",
    "High",
    "Close",
    "resultado_real",
    "features",
    "origem_parametros",
    "decisao_cv_operar",
    "motivo_cv",
    "score_cv_economico",
    "precision_cv",
    "sinais_cv",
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


def selecionar_colunas_corrigida(x_treino, correlacao_maxima=CORRELACAO_MAXIMA):
    """Remove constantes e correlacoes usando apenas o trecho de treino.

    O filtro antigo usava variancia 0.01 antes da padronizacao, eliminando
    retornos em escala decimal. Aqui a variancia numerica nao decide: apenas
    colunas sem variacao sao removidas. A correlacao e invariante a escala.
    """
    x = x_treino.loc[:, FEATURES].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)
    medianas = x.median(numeric_only=True)
    x = x.fillna(medianas)

    nao_constantes = [
        coluna
        for coluna in FEATURES
        if coluna in x.columns and x[coluna].nunique(dropna=True) > 1
    ]
    if not nao_constantes:
        raise ValueError("A janela nao possui nenhuma feature nao constante")

    # Mantem a primeira coluna e remove apenas as seguintes que forem muito
    # correlacionadas a alguma coluna ja mantida. A ordem e deterministica.
    correlacao = x[nao_constantes].corr().abs()
    mantidas = []
    for coluna in nao_constantes:
        if all(
            pd.isna(correlacao.loc[coluna, anterior])
            or correlacao.loc[coluna, anterior] <= correlacao_maxima
            for anterior in mantidas
        ):
            mantidas.append(coluna)

    return mantidas


def transformar_treino_teste(x_treino, x_teste, colunas):
    """Imputa e padroniza sem usar nenhuma informacao do teste."""
    treino = x_treino.loc[:, colunas].apply(pd.to_numeric, errors="coerce")
    teste = x_teste.loc[:, colunas].apply(pd.to_numeric, errors="coerce")
    treino = treino.replace([np.inf, -np.inf], np.nan)
    teste = teste.replace([np.inf, -np.inf], np.nan)
    medianas = treino.median(numeric_only=True)
    treino = treino.fillna(medianas)
    teste = teste.fillna(medianas)

    if treino.isna().any().any() or teste.isna().any().any():
        raise ValueError("Ha feature inteiramente ausente na janela")

    scaler = StandardScaler()
    return scaler.fit_transform(treino), scaler.transform(teste)


def prever_modelo(modelo, x):
    probabilidades = modelo.predict_proba(x)
    mapa = {classe: i for i, classe in enumerate(modelo.classes_)}
    if 1 not in mapa:
        return np.zeros(len(x), dtype=float), np.zeros(len(x), dtype=int)
    probabilidade = probabilidades[:, mapa[1]]
    predicao = (probabilidade >= LIMIAR_SINAL).astype(int)
    return probabilidade, predicao


def avaliar_parametros_temporalmente(
    x,
    y,
    retornos,
    parametros,
    n_jobs,
):
    """Retorna score economico OOS em tres blocos temporais com gap 4.

    Score = soma dos retornos das operacoes sinalizadas / numero total de
    oportunidades de validacao. Isso combina qualidade e frequencia sem dar
    vantagem artificial a um candidato que emita um unico sinal.
    """
    cv = TimeSeriesSplit(
        n_splits=CV_SPLITS,
        test_size=CV_TEST_SIZE,
        gap=GAP,
    )
    retornos_sinalizados = []
    y_sinalizados = []
    total_validacao = 0

    for indices_treino, indices_validacao in cv.split(x):
        x_treino = x.iloc[indices_treino]
        x_validacao = x.iloc[indices_validacao]
        y_treino = y[indices_treino]
        y_validacao = y[indices_validacao]
        retorno_validacao = retornos[indices_validacao]

        colunas = selecionar_colunas_corrigida(x_treino)
        treino_pronto, validacao_pronta = transformar_treino_teste(
            x_treino,
            x_validacao,
            colunas,
        )

        if len(np.unique(y_treino)) == 1:
            predicao = np.repeat(int(y_treino[0]), len(indices_validacao))
        else:
            modelo = RandomForestClassifier(
                **parametros,
                random_state=SEMENTE,
                n_jobs=n_jobs,
            )
            modelo.fit(treino_pronto, y_treino)
            _, predicao = prever_modelo(modelo, validacao_pronta)

        mascara = predicao == 1
        retornos_sinalizados.extend(retorno_validacao[mascara].tolist())
        y_sinalizados.extend(y_validacao[mascara].tolist())
        total_validacao += len(indices_validacao)

    quantidade_sinais = len(retornos_sinalizados)
    elegivel = quantidade_sinais >= MIN_SINAIS_CV
    score_bruto = (
        float(np.sum(retornos_sinalizados) / total_validacao)
        if total_validacao
        else None
    )
    precisao_bruta = (
        float(np.mean(y_sinalizados)) if y_sinalizados else None
    )
    if not elegivel:
        # Valor finito para manter o cache em JSON estrito e ainda impedir que
        # um candidato sem operacoes seja escolhido artificialmente.
        score = PENALIDADE_SEM_SINAIS
    else:
        score = score_bruto

    return {
        "score_economico": score,
        "score_economico_bruto": score_bruto,
        "precision": precisao_bruta,
        "sinais": quantidade_sinais,
        "elegivel": elegivel,
        "observacoes_validacao": total_validacao,
        "retorno_medio_sinal": (
            float(np.mean(retornos_sinalizados)) if retornos_sinalizados else None
        ),
    }


def buscar_parametros_economicos(x, y, retornos, n_jobs):
    candidatos = []
    for parametros in ParameterGrid(GRADE_RF):
        diagnostico = avaliar_parametros_temporalmente(
            x=x,
            y=y,
            retornos=retornos,
            parametros=parametros,
            n_jobs=n_jobs,
        )
        candidatos.append({"params": dict(parametros), **diagnostico})

    elegiveis = [item for item in candidatos if item["elegivel"]]
    if not elegiveis:
        # Nao ha evidencia economica minima para escolher um RF. Forcar o
        # candidato "menos ruim" transformaria falta de informacao em operacao.
        # O regime e explicitamente classificado como nao operavel. Mantemos o
        # melhor candidato esparso apenas como diagnostico de auditoria.
        referencia = max(
            candidatos,
            key=lambda item: (
                item["score_economico_bruto"]
                if item["score_economico_bruto"] is not None
                else PENALIDADE_SEM_SINAIS,
                item["precision"] if item["precision"] is not None else -1.0,
                item["sinais"],
            ),
        )
        decisao = {
            "operar": False,
            "params": None,
            "motivo": (
                "nenhum candidato atingiu o minimo de "
                f"{MIN_SINAIS_CV} sinais nas validacoes temporais"
            ),
            "score_economico": None,
            "score_economico_bruto": referencia["score_economico_bruto"],
            "precision": referencia["precision"],
            "sinais": referencia["sinais"],
            "observacoes_validacao": referencia["observacoes_validacao"],
            "retorno_medio_sinal": referencia["retorno_medio_sinal"],
            "parametros_referencia_nao_usados": referencia["params"],
        }
        return decisao, candidatos

    # Desempates: maior precisao e depois mais sinais. Todos os criterios usam
    # somente as validacoes passadas, nunca a observacao de teste externa.
    melhor = max(
        elegiveis,
        key=lambda item: (
            item["score_economico"],
            item["precision"] if item["precision"] is not None else -1.0,
            item["sinais"],
        ),
    )
    return {
        "operar": True,
        "motivo": "candidato elegivel escolhido pelo score economico temporal",
        **melhor,
    }, candidatos


def chave_cache(ativo, ano):
    bruto = (
        f"{VERSAO_METODO}|ativo={ativo}|target={TARGET:.2f}|ano={ano}|"
        f"janela={JANELA}|gap={GAP}|limiar={LIMIAR_SINAL:.2f}"
    )
    return bruto


def assinatura_configuracao():
    bruto = json.dumps(
        {
            "versao": VERSAO_METODO,
            "target": TARGET,
            "janela": JANELA,
            "gap": GAP,
            "features": FEATURES,
            "grade": GRADE_RF,
            "cv_splits": CV_SPLITS,
            "cv_test_size": CV_TEST_SIZE,
            "min_sinais_cv": MIN_SINAIS_CV,
            "limiar_sinal": LIMIAR_SINAL,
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
        "Exchange Date",
        "target",
        "resultado_real",
        "Open",
        "High",
        "Close",
        *FEATURES,
    ]
    faltantes = [coluna for coluna in obrigatorias if coluna not in base.columns]
    if faltantes:
        raise ValueError(f"{ativo}: colunas ausentes: {faltantes}")

    base["Exchange Date"] = pd.to_datetime(base["Exchange Date"], errors="coerce")
    base["target"] = pd.to_numeric(base["target"], errors="coerce")
    base["resultado_real"] = pd.to_numeric(
        base["resultado_real"], errors="coerce"
    )

    # Higiene indispensavel: as quatro observacoes finais nao possuem futuro
    # para calcular o rotulo. Nao sao transformadas artificialmente em classe 0.
    base = base.dropna(
        subset=["Exchange Date", "target", "resultado_real", *FEATURES]
    ).copy()
    base["target"] = base["target"].astype(int)
    base = base.sort_values("Exchange Date").reset_index(drop=True)
    return base


def salvar_predicoes_atomico(df, caminho):
    caminho = Path(caminho)
    temporario = caminho.with_suffix(caminho.suffix + ".tmp")
    df.to_csv(temporario, index=False, compression="gzip")
    os.replace(temporario, caminho)


def carregar_predicoes(caminho):
    caminho = Path(caminho)
    if not caminho.exists():
        return pd.DataFrame(columns=COLUNAS_SAIDA)
    df = pd.read_csv(caminho)
    colunas_originais = set(df.columns)
    for coluna in COLUNAS_SAIDA:
        if coluna not in df.columns:
            df[coluna] = np.nan
    # Migra de forma deterministica as previsoes produzidas antes de a regra
    # explicita de nao operar ser adicionada. Todas elas vieram de anos com
    # candidato elegivel, pois o fluxo antigo parava no primeiro caso contrario.
    if "decisao_cv_operar" not in colunas_originais:
        df["decisao_cv_operar"] = True
    if "motivo_cv" not in colunas_originais:
        df["motivo_cv"] = "candidato elegivel escolhido pelo score economico temporal"
    return df[COLUNAS_SAIDA]


def treinar_ativo(
    ativo,
    pastas,
    cache,
    caminho_cache,
    progresso,
    caminho_progresso,
    n_jobs=2,
    sobrescrever=False,
    limite_previsoes=None,
):
    base = carregar_base(ativo)
    x = base[FEATURES]
    y = base["target"].to_numpy(dtype=int)
    retornos = base["resultado_real"].to_numpy(dtype=float)
    total = len(base) - JANELA - GAP
    if total <= 0:
        raise ValueError(f"{ativo}: historico insuficiente para janela {JANELA}")

    caminho_saida = pastas["predicoes"] / f"{ativo}.csv.gz"
    if sobrescrever and caminho_saida.exists():
        caminho_saida.unlink()
    existentes = carregar_predicoes(caminho_saida)
    datas_prontas = set(existentes["data"].astype(str))
    registros_novos = []
    features_por_ano = {}
    diagnostico_por_ano = {}
    inicio = time.time()
    novas_nesta_execucao = 0

    print(
        f"\n[{ativo}] {total} previsoes esperadas | "
        f"{len(datas_prontas)} ja salvas",
        flush=True,
    )

    for i in range(total):
        idx_teste = i + JANELA + GAP
        data_teste = base.at[idx_teste, "Exchange Date"]
        data_texto = data_teste.strftime("%Y-%m-%d")
        ano = int(data_teste.year)
        x_janela = x.iloc[i : i + JANELA]
        y_janela = y[i : i + JANELA]
        retornos_janela = retornos[i : i + JANELA]

        if ano not in features_por_ano:
            features_por_ano[ano] = selecionar_colunas_corrigida(x_janela)
            chave = chave_cache(ativo, ano)
            if chave not in cache:
                print(
                    f"  [{ativo}/{ano}] grid temporal-economico "
                    f"({len(list(ParameterGrid(GRADE_RF)))} candidatos)",
                    flush=True,
                )
                melhor, candidatos = buscar_parametros_economicos(
                    x=x_janela,
                    y=y_janela,
                    retornos=retornos_janela,
                    n_jobs=n_jobs,
                )
                cache[chave] = {
                    "ativo": ativo,
                    "target": TARGET,
                    "ano": ano,
                    "janela": JANELA,
                    "gap": GAP,
                    "metodo": VERSAO_METODO,
                    "operar": melhor["operar"],
                    "params": melhor["params"],
                    "diagnostico_melhor": {
                        k: v for k, v in melhor.items() if k != "params"
                    },
                    "candidatos": candidatos,
                }
                salvar_json_atomico(cache, caminho_cache)
                origem_parametros = (
                    "grid_temporal_economico_novo"
                    if melhor["operar"]
                    else "grid_temporal_economico_nao_operar"
                )
            else:
                operar_cache = cache[chave].get(
                    "operar", cache[chave].get("params") is not None
                )
                origem_parametros = (
                    "cache_local_target_1.02"
                    if operar_cache
                    else "cache_local_target_1.02_nao_operar"
                )
            operar = cache[chave].get(
                "operar", cache[chave].get("params") is not None
            )
            diagnostico_por_ano[ano] = {
                "origem": origem_parametros,
                "operar": operar,
                **cache[chave]["diagnostico_melhor"],
                "params": cache[chave]["params"],
            }

        if data_texto in datas_prontas:
            continue

        colunas = features_por_ano[ano]
        chave = chave_cache(ativo, ano)
        diagnostico = diagnostico_por_ano[ano]

        if not diagnostico["operar"]:
            # A ausencia de evidencia minima no CV vira uma decisao explicita
            # de ficar em caixa durante o regime/ano, e nao um RF forcado.
            predicao = 0
            probabilidade = 0.0
            origem = diagnostico["origem"]
        elif len(np.unique(y_janela)) == 1:
            predicao = int(y_janela[0])
            probabilidade = float(predicao)
            origem = "classe_unica"
        else:
            treino_pronto, teste_pronto = transformar_treino_teste(
                x_janela,
                x.iloc[[idx_teste]],
                colunas,
            )
            modelo = RandomForestClassifier(
                **cache[chave]["params"],
                random_state=SEMENTE,
                n_jobs=n_jobs,
            )
            modelo.fit(treino_pronto, y_janela)
            probabilidades, predicoes = prever_modelo(modelo, teste_pronto)
            probabilidade = float(probabilidades[0])
            predicao = int(predicoes[0])
            origem = diagnostico["origem"]

        registros_novos.append(
            {
                "ativo": ativo,
                "data": data_texto,
                "target": TARGET,
                "janela": JANELA,
                "tecnica": "Random Forest",
                "deslocamento_teste": GAP,
                "data_inicio_janela": base.at[i, "Exchange Date"].strftime(
                    "%Y-%m-%d"
                ),
                "data_final_janela": base.at[
                    i + JANELA - 1, "Exchange Date"
                ].strftime("%Y-%m-%d"),
                "target_real": int(y[idx_teste]),
                "target_pred": predicao,
                "probabilidade_classe_1": probabilidade,
                "Open": float(base.at[idx_teste, "Open"]),
                "High": float(base.at[idx_teste, "High"]),
                "Close": float(base.at[idx_teste, "Close"]),
                "resultado_real": float(retornos[idx_teste]),
                "features": json.dumps(colunas, ensure_ascii=False),
                "origem_parametros": origem,
                "decisao_cv_operar": bool(diagnostico["operar"]),
                "motivo_cv": diagnostico.get("motivo"),
                "score_cv_economico": diagnostico["score_economico"],
                "precision_cv": diagnostico["precision"],
                "sinais_cv": diagnostico["sinais"],
            }
        )
        datas_prontas.add(data_texto)
        novas_nesta_execucao += 1

        deve_salvar = (
            len(registros_novos) >= 250
            or i + 1 == total
            or (
                limite_previsoes is not None
                and novas_nesta_execucao >= limite_previsoes
            )
        )
        if deve_salvar:
            novos = pd.DataFrame(registros_novos, columns=COLUNAS_SAIDA)
            if existentes.empty:
                existentes = novos.copy()
            else:
                existentes = pd.concat([existentes, novos], ignore_index=True)
            existentes = existentes.drop_duplicates(subset=["data"], keep="last")
            existentes = existentes.sort_values("data").reset_index(drop=True)
            salvar_predicoes_atomico(existentes[COLUNAS_SAIDA], caminho_saida)
            registros_novos.clear()
            progresso.update(
                {
                    "ativo_atual": ativo,
                    "indice_atual": i,
                    "data_atual": data_texto,
                    "previsoes_salvas_ativo": len(existentes),
                    "atualizado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            salvar_json_atomico(progresso, caminho_progresso)
            print(
                f"  {ativo}: {len(existentes)}/{total} salvas | {data_texto}",
                flush=True,
            )

        if limite_previsoes is not None and novas_nesta_execucao >= limite_previsoes:
            print(f"  [{ativo}] limite de smoke/resume atingido", flush=True)
            break

    completo = len(existentes) >= total
    print(
        f"[{ativo}] {'completo' if completo else 'parcial'} em "
        f"{(time.time() - inicio) / 60:.1f} min",
        flush=True,
    )
    return completo, len(existentes), total


def main():
    parser = argparse.ArgumentParser(
        description="Piloto isolado RF75 target 2% com score economico temporal"
    )
    parser.add_argument("--raiz", default=str(PASTA_RESULTADOS_PADRAO))
    parser.add_argument("--ativos", nargs="*", default=ATIVOS_PADRAO)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=2,
        help="CPUs por Random Forest; use 1 ou 2 enquanto o pipeline completo roda",
    )
    parser.add_argument("--sobrescrever", action="store_true")
    parser.add_argument(
        "--limite-previsoes",
        type=int,
        help="Limita novas previsoes por ativo; util para smoke test",
    )
    args = parser.parse_args()

    ativos = [ativo.upper() for ativo in args.ativos]
    if not ativos:
        raise ValueError("Informe ao menos um ativo")
    if args.n_jobs == 0:
        raise ValueError("--n-jobs nao pode ser zero")

    pastas = criar_pastas(args.raiz)
    caminho_cache = pastas["cache"] / "parametros_rf75_target_1_02_economico.json"
    caminho_progresso = pastas["raiz"] / "progresso.json"
    caminho_manifesto = pastas["raiz"] / "manifesto.json"

    if args.sobrescrever:
        # O cache permanece: ele pertence a esta metodologia/target e nao ao
        # legado. Para recomputar tambem o grid, apague explicitamente a raiz.
        progresso = {}
    else:
        progresso = carregar_json(caminho_progresso)
    cache = carregar_json(caminho_cache)

    manifesto = {
        "metodo": VERSAO_METODO,
        "assinatura_configuracao": assinatura_configuracao(),
        "inicio_ou_retomada": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ativos": ativos,
        "target": TARGET,
        "janela": JANELA,
        "gap": GAP,
        "limiar_sinal": LIMIAR_SINAL,
        "criterio_grid": (
            "soma de resultado_real onde target_pred=1 dividida pelo total "
            "de observacoes de validacao"
        ),
        "cv": {
            "tipo": "TimeSeriesSplit",
            "splits": CV_SPLITS,
            "test_size": CV_TEST_SIZE,
            "gap": GAP,
            "selecao_features_dentro_fold": True,
        },
        "cache_legado_reutilizado": False,
        "cache_inclui_target": True,
        "regra_sem_evidencia_cv": (
            f"nao operar no ano se nenhum candidato atingir {MIN_SINAIS_CV} "
            "sinais nas validacoes temporais"
        ),
        "grade_rf": GRADE_RF,
        "n_jobs": args.n_jobs,
    }
    salvar_json_atomico(manifesto, caminho_manifesto)

    resultados = {}
    for ativo in ativos:
        completo, salvas, esperadas = treinar_ativo(
            ativo=ativo,
            pastas=pastas,
            cache=cache,
            caminho_cache=caminho_cache,
            progresso=progresso,
            caminho_progresso=caminho_progresso,
            n_jobs=args.n_jobs,
            sobrescrever=args.sobrescrever,
            limite_previsoes=args.limite_previsoes,
        )
        resultados[ativo] = {
            "completo": completo,
            "salvas": salvas,
            "esperadas": esperadas,
        }
        progresso["ativos"] = resultados
        salvar_json_atomico(progresso, caminho_progresso)

    todos_completos = all(item["completo"] for item in resultados.values())
    if todos_completos:
        (pastas["raiz"] / "TREINO_CONCLUIDO.txt").write_text(
            time.strftime("%Y-%m-%d %H:%M:%S") + "\n",
            encoding="utf-8",
        )
    print(f"\nResultados: {pastas['raiz']}", flush=True)
    print(
        "Treino completo." if todos_completos else "Treino parcial; execute o mesmo comando para retomar.",
        flush=True,
    )


if __name__ == "__main__":
    main()

