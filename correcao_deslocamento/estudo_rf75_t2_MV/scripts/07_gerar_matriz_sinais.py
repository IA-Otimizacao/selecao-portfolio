"""Gera a matriz dia x ativo com o sinal bruto previsto pelo modelo RF75."""

import argparse
from pathlib import Path

import pandas as pd


def localizar_projeto():
    candidatos = [Path.cwd().resolve(), *Path(__file__).resolve().parents]
    for candidato in candidatos:
        if (candidato / "data" / "estudos").is_dir():
            return candidato
    raise RuntimeError("Não foi possível localizar a raiz do projeto.")


def nome_ativo(caminho):
    return caminho.name.removesuffix(".csv.gz")


def main():
    projeto = localizar_projeto()
    raiz_padrao = projeto / "data" / "estudos" / "rf75_target2_gap4_original"

    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", default=str(raiz_padrao))
    args = parser.parse_args()

    raiz = Path(args.raiz).expanduser().resolve()
    pasta_predicoes = raiz / "resultados" / "01_predicoes"
    arquivo_saida = pasta_predicoes / "matriz_sinais_modelo_rf75_target_1_02.csv"
    arquivos = sorted(pasta_predicoes.glob("*.csv.gz"))
    if not arquivos:
        raise FileNotFoundError(f"Nenhuma previsão encontrada em {pasta_predicoes}")

    ativos = [nome_ativo(caminho) for caminho in arquivos]
    partes = []
    ativos_sem_previsao = []

    for caminho, ativo in zip(arquivos, ativos):
        try:
            previsoes = pd.read_csv(caminho, usecols=["data", "target_pred"])
        except pd.errors.EmptyDataError:
            ativos_sem_previsao.append(ativo)
            continue

        if previsoes.empty:
            ativos_sem_previsao.append(ativo)
            continue

        previsoes["data"] = pd.to_datetime(previsoes["data"], errors="coerce")
        previsoes["target_pred"] = pd.to_numeric(
            previsoes["target_pred"], errors="coerce"
        ).astype("Int64")
        previsoes = previsoes.dropna(subset=["data", "target_pred"])
        if previsoes.duplicated("data").any():
            raise ValueError(f"{ativo}: existem previsões duplicadas para a mesma data")
        valores_invalidos = set(previsoes["target_pred"].dropna().unique()) - {0, 1}
        if valores_invalidos:
            raise ValueError(f"{ativo}: sinais não binários: {sorted(valores_invalidos)}")

        previsoes["ativo"] = ativo
        partes.append(previsoes[["data", "ativo", "target_pred"]])

    if not partes:
        raise RuntimeError("Nenhum ativo possui previsões utilizáveis.")

    base = pd.concat(partes, ignore_index=True)
    if base.duplicated(["data", "ativo"]).any():
        raise ValueError("Existem pares data/ativo duplicados na base consolidada.")

    matriz = (
        base.pivot(index="data", columns="ativo", values="target_pred")
        .reindex(columns=ativos)
        .sort_index()
        .astype("Int64")
    )
    matriz.index = matriz.index.strftime("%Y-%m-%d")
    matriz.index.name = "dia"
    matriz.to_csv(arquivo_saida)

    print(
        f"[ok] {arquivo_saida} | dias={len(matriz)} | ativos={len(ativos)} | "
        f"ativos_sem_previsao={len(ativos_sem_previsao)}"
    )
    if ativos_sem_previsao:
        print("[sem previsão] " + ", ".join(ativos_sem_previsao))


if __name__ == "__main__":
    main()
