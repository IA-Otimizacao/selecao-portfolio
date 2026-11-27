"""Gera sinais individuais e ensembles sem vazamento temporal.

O ponto central e a associacao causal da ``precision`` in-sample. Dentro de
cada ativo/target/janela/tecnica, a n-esima janela de treino corresponde a
n-esima previsao OOS. A data usada pelo ensemble e sempre a data OOS, nunca a
data de inicio da janela.
"""

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from comum import (
    assinatura_metodo,
    carregar_json,
    normalizar_target,
    normalizar_tecnica,
    salvar_csv_atomico,
    salvar_json_atomico,
)
from config import (
    COMPONENTES,
    JANELAS,
    LIMIAR_PARCIAL_FRACAO,
    LIMIAR_PARCIAL_VOTOS,
    RAIZ_EXPERIMENTO_PADRAO,
    TARGETS,
    TECNICAS,
    VERSAO_METODO,
    criar_pastas_saida,
    pasta_treino,
    raiz_saida_padrao,
)


CHAVES_GRUPO = ["ativo", "target", "janela", "tecnica"]
COLUNAS_OUTPUT = [
    "ativo", "target", "janela", "tecnica", "data",
    "target_real", "target_pred", "resultado_real",
]
COLUNAS_INPUT = [
    "ativo", "target", "janela", "tecnica",
    "data_inicio_janela", "data_final_janela", "precision",
]


def universo_grupos_esperado():
    return {
        (round(target, 3), janela, tecnica)
        for target in TARGETS
        for janela in JANELAS
        for tecnica in TECNICAS
    }


def _normalizar_chaves(df):
    df = df.copy()
    df["ativo"] = df["ativo"].astype(str).str.strip().str.upper()
    df["target"] = normalizar_target(df["target"])
    df["janela"] = pd.to_numeric(df["janela"], errors="coerce").astype("Int64")
    df["tecnica"] = df["tecnica"].map(normalizar_tecnica)
    if df[["target", "janela"]].isna().any().any():
        raise ValueError("Target ou janela invalido nos artefatos de treino")
    return df


def carregar_output(caminho):
    df = pd.read_csv(caminho, usecols=COLUNAS_OUTPUT)
    df = _normalizar_chaves(df)
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    for coluna in ["target_real", "target_pred", "resultado_real"]:
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")
    if df["data"].isna().any():
        raise ValueError(f"Datas OOS invalidas em {caminho}")
    if not df["target_pred"].dropna().isin([0, 1]).all():
        raise ValueError(f"Predicoes nao binarias em {caminho}")
    duplicadas = df.duplicated(CHAVES_GRUPO + ["data"], keep=False)
    if duplicadas.any():
        raise ValueError(f"Previsoes OOS duplicadas em {caminho}")
    return df


def carregar_input(caminho):
    # usecols evita manter em memoria as duas colunas gigantes y_treino/y_in.
    df = pd.read_csv(caminho, usecols=COLUNAS_INPUT)
    df = _normalizar_chaves(df)
    for coluna in ["data_inicio_janela", "data_final_janela"]:
        df[coluna] = pd.to_datetime(df[coluna], errors="coerce")
    df["precision"] = pd.to_numeric(df["precision"], errors="coerce")
    if df[["data_inicio_janela", "data_final_janela"]].isna().any().any():
        raise ValueError(f"Datas de treino invalidas em {caminho}")
    duplicadas = df.duplicated(
        CHAVES_GRUPO + ["data_inicio_janela", "data_final_janela"],
        keep=False,
    )
    if duplicadas.any():
        raise ValueError(f"Janelas in-sample duplicadas em {caminho}")
    return df


def validar_universo_componentes(df, origem):
    esperadas = universo_grupos_esperado()
    presentes = {
        (round(float(linha.target), 3), int(linha.janela), linha.tecnica)
        for linha in df[["target", "janela", "tecnica"]]
        .drop_duplicates()
        .itertuples(index=False)
    }
    faltantes = sorted(esperadas - presentes, key=str)
    extras = sorted(presentes - esperadas, key=str)
    if faltantes or extras:
        raise ValueError(
            f"Universo de 27 grupos inesperado em {origem}; "
            f"faltantes={faltantes}, extras={extras}"
        )


def grupos_presentes_output(caminho):
    """Le apenas as chaves pequenas para auditar o universo antes da execucao."""
    df = pd.read_csv(
        caminho,
        usecols=[
            "target", "janela", "tecnica", "data",
            "target_real", "resultado_real",
        ],
    )
    df["target"] = pd.to_numeric(df["target"], errors="coerce").round(3)
    df["janela"] = pd.to_numeric(df["janela"], errors="coerce")
    df["tecnica"] = df["tecnica"].map(normalizar_tecnica)
    if df[["target", "janela", "tecnica"]].isna().any().any():
        raise ValueError(f"Chaves de modelo invalidas em {caminho}")
    presentes = {
        (round(float(linha.target), 3), int(linha.janela), linha.tecnica)
        for linha in df[["target", "janela", "tecnica"]]
        .drop_duplicates()
        .itertuples(index=False)
    }
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df["target_real"] = pd.to_numeric(df["target_real"], errors="coerce")
    df["resultado_real"] = pd.to_numeric(df["resultado_real"], errors="coerce")
    df["componente"] = df["tecnica"] + "_" + df["janela"].astype(int).astype(str)
    observavel = df["target_real"].isin([0, 1]) & df["resultado_real"].notna()
    contagens = (
        df.loc[observavel]
        .groupby(["target", "data"], observed=True)["componente"]
        .nunique()
    )
    completas = contagens.loc[contagens.eq(len(COMPONENTES))]
    por_target = {
        round(float(target), 3): int(quantidade)
        for target, quantidade in completas.groupby(level="target").size().items()
    }
    return presentes, por_target


def separar_ativos_com_nove_modelos(treino, ativos):
    """Mantem somente ativos com 3 targets x 3 janelas x 3 tecnicas.

    Um ativo parcial nao pode entrar no ensemble: preencher um modelo ausente
    com voto zero alteraria a regra, e usar precos fora do periodo elegivel do
    Ibovespa alteraria o universo. A exclusao fica registrada para auditoria.
    """
    esperado = universo_grupos_esperado()
    completos = []
    exclusoes = []
    for ativo in ativos:
        caminho = treino / "outputs" / f"target_previsto_{ativo}.csv"
        presentes, observaveis = grupos_presentes_output(caminho)
        faltantes = esperado - presentes
        extras = presentes - esperado
        targets_sem_oos = [
            target for target in TARGETS
            if observaveis.get(round(target, 3), 0) == 0
        ]
        if not faltantes and not extras and not targets_sem_oos:
            completos.append(ativo)
            continue
        exclusoes.append(
            {
                "ativo": ativo,
                "grupos_presentes": len(presentes),
                "grupos_esperados": len(esperado),
                "janelas_presentes": "|".join(
                    str(valor) for valor in sorted({item[1] for item in presentes})
                ),
                "janelas_faltantes": "|".join(
                    str(valor) for valor in sorted({item[1] for item in faltantes})
                ),
                "datas_oos_observaveis_com_9_por_target": "|".join(
                    f"{target:.3f}:{observaveis.get(round(target, 3), 0)}"
                    for target in TARGETS
                ),
                "motivo": (
                    "ativo sem 27 grupos ou sem OOS observavel comum aos 9 modelos; "
                    "excluido de tecnicas e ensembles para manter universo comum"
                ),
            }
        )
    return completos, exclusoes


def mapear_precision_causal(df_input, df_output):
    """Associa cada janela in-sample a data OOS correta por ordem causal."""
    validar_universo_componentes(df_input, "input")
    validar_universo_componentes(df_output, "output")

    cont_in = df_input.groupby(CHAVES_GRUPO, observed=True).size().sort_index()
    cont_out = df_output.groupby(CHAVES_GRUPO, observed=True).size().sort_index()
    if not cont_in.equals(cont_out):
        diferencas = pd.concat(
            [cont_in.rename("input"), cont_out.rename("output")], axis=1
        ).fillna(0)
        diferencas = diferencas.loc[diferencas["input"] != diferencas["output"]]
        raise ValueError(
            "Contagens input/output diferentes por grupo:\n"
            + diferencas.head(20).to_string()
        )

    entrada = df_input.sort_values(
        CHAVES_GRUPO + ["data_inicio_janela", "data_final_janela"]
    ).copy()
    saida = df_output.sort_values(CHAVES_GRUPO + ["data"]).copy()
    entrada["ordem"] = entrada.groupby(CHAVES_GRUPO, observed=True).cumcount()
    saida["ordem"] = saida.groupby(CHAVES_GRUPO, observed=True).cumcount()

    mapeado = saida.merge(
        entrada[
            CHAVES_GRUPO
            + ["ordem", "data_inicio_janela", "data_final_janela", "precision"]
        ],
        on=CHAVES_GRUPO + ["ordem"],
        how="inner",
        validate="one_to_one",
    )
    if len(mapeado) != len(saida):
        raise ValueError("Merge causal perdeu linhas")
    nao_causais = mapeado["data_final_janela"] >= mapeado["data"]
    if nao_causais.any():
        amostra = mapeado.loc[
            nao_causais,
            CHAVES_GRUPO + ["data_inicio_janela", "data_final_janela", "data"],
        ].head()
        raise ValueError("Janela termina no futuro da previsao:\n" + amostra.to_string())
    mapeado["componente"] = (
        mapeado["tecnica"] + "_" + mapeado["janela"].astype(str)
    )
    return mapeado


def _verdade_unica(mapeado):
    chaves = ["ativo", "target", "data"]
    agrupado = mapeado.groupby(chaves, observed=True, sort=True)
    inconsistentes_alvo = agrupado["target_real"].nunique(dropna=False).gt(1)
    if inconsistentes_alvo.any():
        raise ValueError("target_real diverge entre os nove componentes")

    # resultado_real e float; max-min evita falso conflito de representacao.
    # Ausente em somente parte dos componentes tambem e uma divergencia.
    tamanhos = agrupado.size()
    nulos_resultado = agrupado["resultado_real"].agg(lambda x: x.isna().sum())
    nulos_inconsistentes = nulos_resultado.ne(0) & nulos_resultado.ne(tamanhos)
    if nulos_inconsistentes.any():
        raise ValueError("resultado_real ausente em somente parte dos componentes")
    amplitude = agrupado["resultado_real"].agg(lambda x: x.max() - x.min())
    if amplitude.fillna(0).abs().gt(1e-10).any():
        raise ValueError("resultado_real diverge entre os nove componentes")

    return agrupado.agg(
        target_real=("target_real", "first"),
        resultado_real=("resultado_real", "first"),
        data_inicio_min=("data_inicio_janela", "min"),
        data_final_max=("data_final_janela", "max"),
        componentes_presentes=("componente", "nunique"),
    ).reset_index()


def construir_sinais(mapeado):
    """Preserva cada tecnica e habilita ensembles somente com nove votos."""
    chaves = ["ativo", "target", "data"]
    verdade = _verdade_unica(mapeado)
    pred = mapeado.pivot(
        index=chaves, columns="componente", values="target_pred"
    )
    precisao = mapeado.pivot(
        index=chaves, columns="componente", values="precision"
    )

    pred = pred.reindex(columns=COMPONENTES)
    precisao = precisao.reindex(columns=COMPONENTES)

    # A janela 60 comeca antes da 75, que comeca antes da 90. Cortar todas as
    # tecnicas pela intersecao das nove removeria previsoes individuais
    # perfeitamente validas. Apenas os ensembles exigem a intersecao completa.
    completas = pred.notna().all(axis=1)
    base = verdade.set_index(chaves).loc[pred.index].copy()
    if not base.loc[completas, "componentes_presentes"].eq(
        len(COMPONENTES)
    ).all():
        raise ValueError("Data marcada completa sem exatamente nove componentes")

    # O preprocessador deixa as quatro ultimas datas sem futuro observavel para
    # calcular a operacao de t+1 a t+4. O treino historico chegou a grava-las
    # com resultado_real ausente; elas nao podem entrar em sinais ou capital.
    verdade_observavel = (
        base["target_real"].notna()
        & base["resultado_real"].notna()
        & base["target_real"].isin([0, 1])
    )
    sem_resultado = base.loc[~verdade_observavel].reset_index()
    linhas_sem_resultado = int(len(sem_resultado))
    remocoes_por_target = [
        {
            "target": float(target),
            "linhas": int(len(grupo)),
            "datas_unicas": int(grupo["data"].nunique()),
        }
        for target, grupo in sem_resultado.groupby("target", sort=True)
    ]
    linhas_completas_antes_filtro = int(completas.sum())
    base = base.loc[verdade_observavel].copy()
    pred = pred.loc[base.index]
    precisao = precisao.loc[base.index]
    completas = completas.loc[base.index]
    if pred.empty:
        raise ValueError("Nenhuma data possui resultado futuro observavel")

    base = base.join(pred)
    pred_para_votos = pred.fillna(0).astype(int)
    votos = pred_para_votos.sum(axis=1).astype(int)
    base["ensemble_disponivel"] = completas.astype(int)
    base["votos_positivos"] = votos
    base["ensemble_total"] = (
        completas & votos.eq(len(COMPONENTES))
    ).astype(int)

    votos_familia = {
        tecnica: pred_para_votos[
            [c for c in COMPONENTES if c.startswith(f"{tecnica}_")]
        ].sum(axis=1)
        for tecnica in TECNICAS
    }
    base["ensemble_parcial"] = (
        completas
        & votos.ge(LIMIAR_PARCIAL_VOTOS)
        & votos_familia["RNA"].ge(1)
        & votos_familia["RandomForest"].ge(1)
        & votos_familia["SVC"].ge(1)
    ).astype(int)

    valores_precision = precisao.to_numpy(dtype=float)
    valores_pred = pred_para_votos.to_numpy(dtype=int)
    linhas_completas = completas.to_numpy(dtype=bool)
    maximos = np.full(len(precisao), np.nan, dtype=float)
    modelos = []
    quantidades = []
    sinal_precision = []
    componentes_array = np.asarray(COMPONENTES, dtype=object)

    for i in range(len(precisao)):
        if not linhas_completas[i]:
            modelos.append("")
            quantidades.append(0)
            sinal_precision.append(0)
            continue
        validas = np.isfinite(valores_precision[i])
        if not validas.any():
            modelos.append("")
            quantidades.append(0)
            sinal_precision.append(0)
            continue
        maior = float(np.nanmax(valores_precision[i]))
        maximos[i] = maior
        selecionadas = validas & np.isclose(
            valores_precision[i], maior, rtol=0.0, atol=1e-12
        )
        nomes = componentes_array[selecionadas].tolist()
        modelos.append(" | ".join(nomes))
        quantidades.append(len(nomes))
        # Regra original sem vazamento: em empate, todos os melhores precisam
        # votar 1. Discordancia ou unanimidade em 0 resulta em sinal 0.
        sinal_precision.append(int(np.all(valores_pred[i, selecionadas] == 1)))

    base["ensemble_precision"] = sinal_precision
    base["precision_max"] = maximos
    base["modelos_precision"] = modelos
    base["qtd_modelos_precision"] = quantidades
    base = base.reset_index()

    if not (base["data_final_max"] < base["data"]).all():
        raise ValueError("Auditoria agregada encontrou informacao futura")

    colunas = [
        "ativo", "target", "data", "target_real", "resultado_real",
        "data_inicio_min", "data_final_max",
        *COMPONENTES,
        "componentes_presentes", "ensemble_disponivel", "votos_positivos",
        "ensemble_total", "ensemble_parcial",
        "ensemble_precision", "precision_max", "modelos_precision",
        "qtd_modelos_precision",
    ]
    resultado = base[colunas].sort_values(["target", "data"]).reset_index(drop=True)
    resultado.attrs["linhas_sem_resultado_removidas"] = linhas_sem_resultado
    resultado.attrs["datas_sem_resultado_unicas_removidas"] = int(
        sem_resultado["data"].nunique()
    )
    resultado.attrs["remocoes_sem_resultado_por_target"] = remocoes_por_target
    resultado.attrs["linhas_completas_antes_filtro"] = (
        linhas_completas_antes_filtro
    )
    resultado.attrs["linhas_completas_depois_filtro"] = int(
        resultado["ensemble_disponivel"].sum()
    )
    return resultado


def processar_ativo(ativo, treino, pastas, sobrescrever=False):
    ativo = ativo.upper()
    caminho_output = treino / "outputs" / f"target_previsto_{ativo}.csv"
    caminho_input = treino / "inputs" / f"target_in_{ativo}.csv"
    caminho_sinais = pastas["sinais"] / f"{ativo}.csv.gz"
    caminho_auditoria = pastas["auditoria"] / f"{ativo}.json"
    if caminho_sinais.exists() and caminho_auditoria.exists() and not sobrescrever:
        auditoria = carregar_json(caminho_auditoria)
        if auditoria.get("assinatura_metodo") != assinatura_metodo():
            raise ValueError(
                f"{ativo}: saida existente pertence a outra versao; use outra raiz"
            )
        print(f"[pular] {ativo}: sinais corrigidos ja existem", flush=True)
        return auditoria, False
    if not caminho_output.exists() or not caminho_input.exists():
        raise FileNotFoundError(
            f"{ativo}: par input/output ausente: {caminho_input}, {caminho_output}"
        )

    inicio = time.time()
    df_output = carregar_output(caminho_output)
    df_input = carregar_input(caminho_input)
    mapeado = mapear_precision_causal(df_input, df_output)
    sinais = construir_sinais(mapeado)
    linhas_sem_resultado = int(
        sinais.attrs.get("linhas_sem_resultado_removidas", 0)
    )
    datas_sem_resultado = int(
        sinais.attrs.get("datas_sem_resultado_unicas_removidas", 0)
    )
    remocoes_por_target = sinais.attrs.get(
        "remocoes_sem_resultado_por_target", []
    )
    remocoes_por_target_lookup = {
        round(float(item["target"]), 3): item for item in remocoes_por_target
    }
    salvar_csv_atomico(sinais, caminho_sinais, compactar=True)

    por_target = []
    for target, grupo in sinais.groupby("target", sort=True):
        remocao = remocoes_por_target_lookup.get(round(float(target), 3), {})
        por_target.append(
            {
                "target": float(target),
                "linhas": int(len(grupo)),
                "linhas_com_9_componentes": int(
                    grupo["ensemble_disponivel"].sum()
                ),
                "data_inicial": grupo["data"].min().strftime("%Y-%m-%d"),
                "data_final": grupo["data"].max().strftime("%Y-%m-%d"),
                "sinais_total": int(grupo["ensemble_total"].sum()),
                "sinais_parcial": int(grupo["ensemble_parcial"].sum()),
                "sinais_precision": int(grupo["ensemble_precision"].sum()),
                "datas_sem_resultado_futuro_removidas": int(
                    remocao.get("datas_unicas", 0)
                ),
            }
        )
    auditoria = {
        "ativo": ativo,
        "assinatura_metodo": assinatura_metodo(),
        "versao_metodo": VERSAO_METODO,
        "arquivo_output": str(caminho_output),
        "arquivo_input": str(caminho_input),
        "linhas_output": int(len(df_output)),
        "linhas_input": int(len(df_input)),
        "grupos_input_output": int(
            mapeado[CHAVES_GRUPO].drop_duplicates().shape[0]
        ),
        "linhas_mapeadas": int(len(mapeado)),
        "linhas_com_9_componentes_antes_filtro": int(
            sinais.attrs.get("linhas_completas_antes_filtro", len(sinais))
        ),
        "linhas_sinais_total": int(len(sinais)),
        "linhas_sinais_com_9_componentes": int(
            sinais.attrs.get("linhas_completas_depois_filtro", 0)
        ),
        "linhas_sem_resultado_futuro_removidas": linhas_sem_resultado,
        "datas_sem_resultado_futuro_removidas": datas_sem_resultado,
        "remocoes_sem_resultado_por_target": remocoes_por_target,
        "precisoes_ausentes_mapeadas": int(mapeado["precision"].isna().sum()),
        "menor_fim_treino": mapeado["data_final_janela"].min().strftime("%Y-%m-%d"),
        "maior_data_oos_antes_filtro": mapeado["data"].max().strftime(
            "%Y-%m-%d"
        ),
        "maior_data_oos": sinais["data"].max().strftime("%Y-%m-%d"),
        "causalidade_validada": True,
        "limiar_parcial_votos": LIMIAR_PARCIAL_VOTOS,
        "por_target": por_target,
        "duracao_segundos": round(time.time() - inicio, 3),
    }
    salvar_json_atomico(auditoria, caminho_auditoria)
    print(
        f"[ok] {ativo}: {len(sinais):,} linhas | "
        f"{auditoria['duracao_segundos']:.1f}s",
        flush=True,
    )
    return auditoria, True


def listar_ativos(treino):
    ativos_out = {
        caminho.stem.replace("target_previsto_", "")
        for caminho in (treino / "outputs").glob("target_previsto_*.csv")
    }
    ativos_in = {
        caminho.stem.replace("target_in_", "")
        for caminho in (treino / "inputs").glob("target_in_*.csv")
    }
    somente_out = sorted(ativos_out - ativos_in)
    somente_in = sorted(ativos_in - ativos_out)
    if somente_out or somente_in:
        raise ValueError(
            f"Pares de treino incompletos; somente_output={somente_out}, "
            f"somente_input={somente_in}"
        )
    return sorted(ativos_out & ativos_in)


def validar_manifesto(pastas, raiz_experimento, permitir_atualizar=False):
    caminho = pastas["raiz"] / "manifesto.json"
    existente = carregar_json(caminho)
    assinatura = assinatura_metodo()
    if (
        existente
        and existente.get("assinatura_metodo") != assinatura
        and not permitir_atualizar
    ):
        raise ValueError(
            f"Raiz de saida ja pertence a outra versao: {caminho}"
        )
    manifesto = {
        "versao_metodo": VERSAO_METODO,
        "assinatura_metodo": assinatura,
        "raiz_experimento": str(Path(raiz_experimento).resolve()),
        "treino_reescrito": False,
        "total_componentes": len(COMPONENTES),
        "componentes": list(COMPONENTES),
        "regra_universo": (
            "somente ativos com 27 grupos: 3 targets x 3 janelas x 3 tecnicas"
        ),
        "tratamento_ativo_parcial": (
            "excluir de tecnicas e ensembles; nunca preencher voto ausente"
        ),
        "calendario_tecnicas": "cada componente preserva todas as suas datas OOS",
        "calendario_ensembles": "somente datas com os nove componentes",
        "ensemble_total": "9 votos positivos em 9",
        "ensemble_parcial": (
            f"ao menos {LIMIAR_PARCIAL_VOTOS}/9 votos e ao menos um de cada familia"
        ),
        "ensemble_precision": (
            "maior precision in-sample causalmente associada a data OOS; "
            "empates exigem unanimidade positiva"
        ),
        "observacao_precision": (
            "precision permanece in-sample; o conserto elimina o uso de janela futura"
        ),
    }
    salvar_json_atomico(manifesto, caminho)


def main():
    parser = argparse.ArgumentParser(
        description="Gera os nove votos e tres ensembles com alinhamento causal"
    )
    parser.add_argument(
        "--raiz-experimento", default=str(RAIZ_EXPERIMENTO_PADRAO)
    )
    parser.add_argument("--raiz-saida")
    parser.add_argument("--ativos", nargs="*")
    parser.add_argument("--limite-ativos", type=int)
    parser.add_argument("--sobrescrever", action="store_true")
    args = parser.parse_args()

    raiz_experimento = Path(args.raiz_experimento).expanduser().resolve()
    treino = pasta_treino(raiz_experimento)
    if not (treino / "outputs").is_dir() or not (treino / "inputs").is_dir():
        raise FileNotFoundError(f"Pasta de treino incompleta: {treino}")
    raiz_saida = (
        Path(args.raiz_saida).expanduser().resolve()
        if args.raiz_saida
        else raiz_saida_padrao(raiz_experimento)
    )
    pastas = criar_pastas_saida(raiz_saida)
    validar_manifesto(
        pastas, raiz_experimento, permitir_atualizar=args.sobrescrever
    )

    disponiveis = listar_ativos(treino)
    elegiveis, exclusoes = separar_ativos_com_nove_modelos(treino, disponiveis)
    salvar_csv_atomico(
        pd.DataFrame(
            exclusoes,
            columns=[
                "ativo", "grupos_presentes", "grupos_esperados",
                "janelas_presentes", "janelas_faltantes",
                "datas_oos_observaveis_com_9_por_target", "motivo",
            ],
        ),
        pastas["auditoria"] / "ativos_excluidos_universo.csv",
    )
    if args.ativos:
        solicitados = [ativo.upper() for ativo in args.ativos]
        ausentes = sorted(set(solicitados) - set(disponiveis))
        if ausentes:
            raise ValueError(f"Ativos sem par input/output: {ausentes}")
        inelegiveis = sorted(set(solicitados) - set(elegiveis))
        if inelegiveis:
            raise ValueError(
                "Ativos sem os 27 grupos necessarios ao ensemble: "
                f"{inelegiveis}. Consulte "
                "01_auditoria/ativos_excluidos_universo.csv"
            )
        ativos = solicitados
    else:
        ativos = elegiveis
    if args.limite_ativos is not None:
        if args.limite_ativos < 1:
            raise ValueError("--limite-ativos deve ser positivo")
        ativos = ativos[: args.limite_ativos]

    print(
        f"Experimento: {raiz_experimento}\nSaida isolada: {raiz_saida}\n"
        f"Ativos com os 27 grupos: {len(elegiveis)}\n"
        f"Ativos excluidos por treino parcial: {len(exclusoes)}\n"
        f"Ativos nesta execucao: {len(ativos)}",
        flush=True,
    )
    marcador_em_andamento = pastas["raiz"] / "SINAIS_EM_PROCESSAMENTO.txt"
    marcador_concluido = pastas["raiz"] / "SINAIS_CONCLUIDOS.txt"
    execucao_integral_solicitada = not args.ativos and args.limite_ativos is None
    if args.sobrescrever and execucao_integral_solicitada:
        if marcador_concluido.exists():
            os.replace(
                marcador_concluido,
                pastas["raiz"] / "SINAIS_CONCLUIDOS_ANTERIOR.txt",
            )
        marcador_em_andamento.write_text(
            time.strftime("%Y-%m-%d %H:%M:%S") + "\n",
            encoding="utf-8",
        )
    auditorias = []
    novos = 0
    for indice, ativo in enumerate(ativos, start=1):
        print(f"[{indice}/{len(ativos)}] {ativo}", flush=True)
        auditoria, criado = processar_ativo(
            ativo, treino, pastas, sobrescrever=args.sobrescrever
        )
        auditorias.append(auditoria)
        novos += int(criado)

    # Consolida todos os JSON existentes, nao apenas os desta chamada, para que
    # retomadas sempre deixem um inventario completo e deterministico.
    resumos = []
    for caminho in sorted(pastas["auditoria"].glob("*.json")):
        item = carregar_json(caminho)
        resumos.append(
            {
                "ativo": item.get("ativo"),
                "linhas_output": item.get("linhas_output"),
                "linhas_input": item.get("linhas_input"),
                "grupos_input_output": item.get("grupos_input_output"),
                "linhas_sinais_com_9_componentes": item.get(
                    "linhas_sinais_com_9_componentes"
                ),
                "datas_sem_resultado_futuro_removidas": item.get(
                    "datas_sem_resultado_futuro_removidas"
                ),
                "linhas_sem_resultado_futuro_removidas": item.get(
                    "linhas_sem_resultado_futuro_removidas"
                ),
                "maior_data_oos": item.get("maior_data_oos"),
                "precisoes_ausentes_mapeadas": item.get(
                    "precisoes_ausentes_mapeadas"
                ),
                "causalidade_validada": item.get("causalidade_validada"),
                "duracao_segundos": item.get("duracao_segundos"),
            }
        )
    salvar_csv_atomico(
        pd.DataFrame(resumos).sort_values("ativo"),
        pastas["auditoria"] / "resumo_ativos.csv",
    )

    execucao_completa = (
        not args.ativos
        and args.limite_ativos is None
        and len(resumos) == len(elegiveis)
    )
    if execucao_completa:
        marcador_concluido.write_text(
            time.strftime("%Y-%m-%d %H:%M:%S")
            + f"\nativos_incluidos={len(elegiveis)}"
            + f"\nativos_excluidos={len(exclusoes)}\n",
            encoding="utf-8",
        )
        if marcador_em_andamento.exists():
            marcador_em_andamento.unlink()
    print(
        f"Concluido: {len(auditorias)} ativos verificados, {novos} novos. "
        f"Completo={execucao_completa}",
        flush=True,
    )


if __name__ == "__main__":
    # A constante documentada precisa ser a operacao matematica correta.
    assert LIMIAR_PARCIAL_VOTOS == math.ceil(
        len(COMPONENTES) * LIMIAR_PARCIAL_FRACAO
    )
    main()

