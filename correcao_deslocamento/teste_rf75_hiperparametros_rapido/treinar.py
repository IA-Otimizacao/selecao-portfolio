"""Valida o grid antigo, congela um RF global e gera o holdout rolling."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from comum import (
    COLUNAS_PREDICAO,
    assinatura_configuracao,
    carregar_base,
    carregar_json,
    features_por_ano,
    indices_holdout,
    indices_validacao_mensal,
    prever_indice,
    salvar_csv_atomico,
    salvar_json_atomico,
)
from config import (
    ATIVOS_PADRAO,
    CONFIGURACOES_RF,
    CUSTO_VALIDACAO,
    FIM_HOLDOUT,
    FIM_VALIDACAO,
    INICIO_HOLDOUT,
    INICIO_VALIDACAO,
    MIN_SINAIS_VALIDACAO_GLOBAL,
    PASTA_RESULTADOS_PADRAO,
    TARGET,
    VERSAO_METODO,
    criar_pastas,
)


def carregar_predicoes(caminho):
    caminho = Path(caminho)
    if not caminho.exists():
        return pd.DataFrame(columns=COLUNAS_PREDICAO)
    try:
        df = pd.read_csv(caminho)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=COLUNAS_PREDICAO)
    faltantes = [coluna for coluna in COLUNAS_PREDICAO if coluna not in df]
    if faltantes:
        raise ValueError(f"Arquivo de retomada incompativel {caminho}: {faltantes}")
    assinaturas = set(df["assinatura_metodo"].dropna().astype(str))
    if assinaturas and assinaturas != {assinatura_configuracao()}:
        raise ValueError(
            f"{caminho} pertence a outra configuracao. Use outra --raiz ou "
            "--sobrescrever conscientemente."
        )
    return df[COLUNAS_PREDICAO]


def consolidar_e_salvar(existentes, novos, caminho, chaves):
    if novos:
        parte = pd.DataFrame(novos, columns=COLUNAS_PREDICAO)
        existentes = (
            parte.copy()
            if existentes.empty
            else pd.concat([existentes, parte], ignore_index=True)
        )
    existentes = (
        existentes.drop_duplicates(subset=chaves, keep="last")
        .sort_values(chaves)
        .reset_index(drop=True)
    )
    salvar_csv_atomico(existentes[COLUNAS_PREDICAO], caminho, compression="gzip")
    return existentes


def validar_ativo(ativo, pastas, n_jobs, limite_previsoes=None):
    base = carregar_base(ativo)
    indices = indices_validacao_mensal(base, INICIO_VALIDACAO, FIM_VALIDACAO)
    mapa_features = features_por_ano(base, indices)
    esperado = len(indices) * len(CONFIGURACOES_RF)
    caminho = pastas["validacao"] / f"{ativo}.csv.gz"
    existentes = carregar_predicoes(caminho)
    prontas = set(zip(existentes["config_id"].astype(str), existentes["data"].astype(str)))
    novos = []
    quantidade_nova = 0
    inicio_execucao = time.time()

    print(f"[{ativo}] validacao mensal: {len(existentes)}/{esperado}", flush=True)
    for configuracao in CONFIGURACOES_RF:
        for indice in indices:
            data = base.at[indice, "Exchange Date"].strftime("%Y-%m-%d")
            chave = (configuracao["id"], data)
            if chave in prontas:
                continue
            ano = int(base.at[indice, "Exchange Date"].year)
            novos.append(
                prever_indice(
                    base,
                    ativo,
                    indice,
                    configuracao,
                    n_jobs=n_jobs,
                    colunas_fixadas=mapa_features[ano],
                )
            )
            prontas.add(chave)
            quantidade_nova += 1
            if len(novos) >= 50:
                existentes = consolidar_e_salvar(
                    existentes, novos, caminho, ["config_id", "data"]
                )
                novos.clear()
                print(f"  {ativo}: {len(existentes)}/{esperado}", flush=True)
            if limite_previsoes and quantidade_nova >= limite_previsoes:
                break
        if limite_previsoes and quantidade_nova >= limite_previsoes:
            break

    existentes = consolidar_e_salvar(
        existentes, novos, caminho, ["config_id", "data"]
    )
    completo = len(existentes) == esperado
    print(
        f"[{ativo}] validacao {'completa' if completo else 'parcial'} "
        f"em {(time.time() - inicio_execucao) / 60:.1f} min",
        flush=True,
    )
    return completo


def metricas_configuracao(df):
    por_ativo = []
    for ativo, grupo in df.groupby("ativo"):
        pred = pd.to_numeric(grupo["target_pred"], errors="coerce").fillna(0).astype(int)
        retorno = pd.to_numeric(grupo["resultado_real"], errors="coerce").fillna(0.0)
        real = pd.to_numeric(grupo["target_real"], errors="coerce")
        mascara = pred.eq(1)
        por_ativo.append(
            {
                "ativo": ativo,
                "observacoes": int(len(grupo)),
                "sinais": int(mascara.sum()),
                "precision": float(real[mascara].mean()) if mascara.any() else np.nan,
                "score_bruto": float((pred * retorno).sum() / len(grupo)),
                "score_liquido_10bps": float(
                    (pred * (retorno - CUSTO_VALIDACAO)).sum() / len(grupo)
                ),
            }
        )
    detalhe = pd.DataFrame(por_ativo)
    sinais = int(detalhe["sinais"].sum())
    sinalizados = df.loc[pd.to_numeric(df["target_pred"], errors="coerce").eq(1)]
    return {
        "observacoes": int(len(df)),
        "sinais": sinais,
        "taxa_sinais": float(sinais / len(df)) if len(df) else 0.0,
        "precision": (
            float(pd.to_numeric(sinalizados["target_real"], errors="coerce").mean())
            if sinais else None
        ),
        # Cada ativo recebe o mesmo peso, para um historico longo nao dominar.
        "score_bruto_medio_ativos": float(detalhe["score_bruto"].mean()),
        "score_liquido_10bps_medio_ativos": float(
            detalhe["score_liquido_10bps"].mean()
        ),
        "fracao_ativos_score_liquido_positivo": float(
            detalhe["score_liquido_10bps"].gt(0).mean()
        ),
        "ativos": por_ativo,
    }


def escolher_configuracao_global(ativos, pastas):
    caminho_escolha = pastas["cache"] / "escolha_global.json"
    frames = []
    for ativo in ativos:
        caminho = pastas["validacao"] / f"{ativo}.csv.gz"
        if not caminho.exists():
            raise RuntimeError(f"Validacao ausente para {ativo}: {caminho}")
        frames.append(carregar_predicoes(caminho))
    validacao = pd.concat(frames, ignore_index=True)
    diagnosticos = []
    for ordem, configuracao in enumerate(CONFIGURACOES_RF):
        grupo = validacao.loc[validacao["config_id"].eq(configuracao["id"])]
        metricas = metricas_configuracao(grupo)
        diagnosticos.append(
            {
                "ordem": ordem,
                "id": configuracao["id"],
                "params": configuracao["params"],
                "elegivel": metricas["sinais"] >= MIN_SINAIS_VALIDACAO_GLOBAL,
                **metricas,
            }
        )
    elegiveis = [item for item in diagnosticos if item["elegivel"]]
    universo = elegiveis or diagnosticos
    vencedor = max(
        universo,
        key=lambda item: (
            item["score_liquido_10bps_medio_ativos"],
            item["score_bruto_medio_ativos"],
            item["precision"] if item["precision"] is not None else -1.0,
            -item["ordem"],
        ),
    )
    escolha = {
        "metodo": VERSAO_METODO,
        "assinatura_metodo": assinatura_configuracao(),
        "target": TARGET,
        "ativos_validacao": ativos,
        "periodo_validacao": [INICIO_VALIDACAO, FIM_VALIDACAO],
        "amostragem_validacao": "ultimo pregao de cada mes",
        "criterio_primario": "score liquido de 10 bps por oportunidade; media igual entre ativos",
        "config_id": vencedor["id"],
        "params": vencedor["params"],
        "evidencia_suficiente": bool(vencedor["elegivel"]),
        "diagnosticos": diagnosticos,
        "criado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    salvar_json_atomico(escolha, caminho_escolha)
    resumo = pd.DataFrame(
        [
            {k: v for k, v in item.items() if k not in {"params", "ativos"}}
            for item in diagnosticos
        ]
    )
    salvar_csv_atomico(
        resumo, pastas["relatorios"] / "ranking_validacao_2015_2019.csv"
    )
    print(
        f"[escolha global congelada] {vencedor['id']} | "
        f"score liquido={vencedor['score_liquido_10bps_medio_ativos']:.6f}",
        flush=True,
    )
    return escolha


def carregar_escolha_global(ativos, pastas):
    caminho = pastas["cache"] / "escolha_global.json"
    escolha = carregar_json(caminho)
    if not escolha:
        raise FileNotFoundError(
            f"Escolha global ausente: {caminho}. Execute primeiro --fase validacao."
        )
    if escolha.get("assinatura_metodo") != assinatura_configuracao():
        raise ValueError("Cache global pertence a outra configuracao metodologica")
    if escolha.get("ativos_validacao") != ativos:
        raise ValueError(
            "Lista de ativos difere da usada para congelar o vencedor. "
            "Repita a validacao em outra --raiz."
        )
    return escolha


def gerar_holdout_ativo(
    ativo, configuracao, pastas, n_jobs, limite_previsoes=None
):
    base = carregar_base(ativo)
    indices = indices_holdout(base, INICIO_HOLDOUT, FIM_HOLDOUT)
    mapa_features = features_por_ano(base, indices)
    caminho = pastas["predicoes"] / f"{ativo}.csv.gz"
    existentes = carregar_predicoes(caminho)
    ids = set(existentes["config_id"].dropna().astype(str))
    if ids and ids != {configuracao["id"]}:
        raise ValueError(
            f"{caminho} foi gerado com {sorted(ids)}, nao com {configuracao['id']}"
        )
    datas_prontas = set(existentes["data"].astype(str))
    novos = []
    quantidade_nova = 0
    inicio_execucao = time.time()
    print(f"[{ativo}] holdout: {len(existentes)}/{len(indices)}", flush=True)

    for indice in indices:
        data = base.at[indice, "Exchange Date"].strftime("%Y-%m-%d")
        if data in datas_prontas:
            continue
        ano = int(base.at[indice, "Exchange Date"].year)
        novos.append(
            prever_indice(
                base,
                ativo,
                indice,
                configuracao,
                n_jobs=n_jobs,
                colunas_fixadas=mapa_features[ano],
            )
        )
        datas_prontas.add(data)
        quantidade_nova += 1
        if len(novos) >= 250:
            existentes = consolidar_e_salvar(existentes, novos, caminho, ["data"])
            novos.clear()
            print(f"  {ativo}: {len(existentes)}/{len(indices)} | {data}", flush=True)
        if limite_previsoes and quantidade_nova >= limite_previsoes:
            break

    existentes = consolidar_e_salvar(existentes, novos, caminho, ["data"])
    completo = len(existentes) == len(indices)
    print(
        f"[{ativo}] holdout {'completo' if completo else 'parcial'} "
        f"em {(time.time() - inicio_execucao) / 60:.1f} min",
        flush=True,
    )
    return completo


def main():
    parser = argparse.ArgumentParser(
        description="RF75 target2: grid regularizado pre-2020 e holdout 2020-2025"
    )
    parser.add_argument("--fase", choices=["validacao", "holdout", "tudo"], default="tudo")
    parser.add_argument("--raiz", default=str(PASTA_RESULTADOS_PADRAO))
    parser.add_argument("--ativos", nargs="*", default=ATIVOS_PADRAO)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--limite-previsoes", type=int)
    parser.add_argument("--sobrescrever", action="store_true")
    args = parser.parse_args()
    ativos = [ativo.upper() for ativo in args.ativos]
    if not ativos:
        raise ValueError("Informe ao menos um ativo")
    if args.n_jobs == 0:
        raise ValueError("--n-jobs nao pode ser zero")

    pastas = criar_pastas(args.raiz)
    if args.sobrescrever:
        for ativo in ativos:
            for chave in ["validacao", "predicoes"]:
                caminho = pastas[chave] / f"{ativo}.csv.gz"
                if caminho.exists():
                    caminho.unlink()
        caminho_escolha = pastas["cache"] / "escolha_global.json"
        if caminho_escolha.exists():
            caminho_escolha.unlink()

    completos_validacao = True
    if args.fase in {"validacao", "tudo"}:
        completos_validacao = all(
            validar_ativo(
                ativo, pastas, args.n_jobs, limite_previsoes=args.limite_previsoes
            )
            for ativo in ativos
        )
        if completos_validacao:
            escolher_configuracao_global(ativos, pastas)
        else:
            print("Validacao parcial salva; execute novamente para retomar.", flush=True)

    if args.fase in {"holdout", "tudo"}:
        if not completos_validacao and args.fase == "tudo":
            return
        escolha = carregar_escolha_global(ativos, pastas)
        configuracao = {"id": escolha["config_id"], "params": escolha["params"]}
        for ativo in ativos:
            gerar_holdout_ativo(
                ativo,
                configuracao,
                pastas,
                args.n_jobs,
                limite_previsoes=args.limite_previsoes,
            )


if __name__ == "__main__":
    main()

