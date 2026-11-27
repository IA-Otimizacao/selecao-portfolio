"""Smoke tests sem escrever na raiz oficial do experimento."""

import numpy as np
import pandas as pd

from config import COMPONENTES
from gerar_sinais import construir_sinais, mapear_precision_causal


def montar_sintetico():
    entradas = []
    saidas = []
    data_oos = pd.Timestamp("2020-01-10")
    for indice, componente in enumerate(COMPONENTES):
        tecnica, janela = componente.rsplit("_", 1)
        tecnica_original = "Random Forest" if tecnica == "RandomForest" else tecnica
        inicio = pd.Timestamp("2019-01-01") + pd.Timedelta(days=indice)
        fim = pd.Timestamp("2020-01-03")
        entradas.append(
            {
                "ativo": "TESTE3", "target": 1.02, "janela": int(janela),
                "tecnica": tecnica_original, "data_inicio_janela": inicio,
                "data_final_janela": fim, "precision": 0.70,
            }
        )
        # Cinco votos, com ao menos um por familia. Todos os nove empatam em
        # precision, logo ensemble_precision deve ficar zero por discordancia.
        votos_positivos = {0, 1, 3, 4, 6}
        saidas.append(
            {
                "ativo": "TESTE3", "target": 1.02, "janela": int(janela),
                "tecnica": tecnica_original, "data": data_oos,
                "target_real": 1,
                "target_pred": int(indice in votos_positivos),
                "resultado_real": 0.02,
            }
        )
    # O teste unitario usa somente um target; pula a validacao do universo 27
    # chamando construir_sinais em um mapeamento ja formado.
    entrada = pd.DataFrame(entradas)
    saida = pd.DataFrame(saidas)
    for df in (entrada, saida):
        df["tecnica"] = df["tecnica"].str.replace(" ", "", regex=False)
    entrada["ordem"] = 0
    saida["ordem"] = 0
    mapeado = saida.merge(
        entrada[[
            "ativo", "target", "janela", "tecnica", "ordem",
            "data_inicio_janela", "data_final_janela", "precision",
        ]],
        on=["ativo", "target", "janela", "tecnica", "ordem"],
        validate="one_to_one",
    )
    mapeado["componente"] = (
        mapeado["tecnica"] + "_" + mapeado["janela"].astype(str)
    )
    return mapeado


def main():
    mapeado = montar_sintetico()
    sinais = construir_sinais(mapeado)
    linha = sinais.iloc[0]
    assert linha["votos_positivos"] == 5
    assert linha["ensemble_total"] == 0
    assert linha["ensemble_parcial"] == 1
    assert linha["ensemble_precision"] == 0
    assert linha["qtd_modelos_precision"] == 9

    # Desempata precision a favor de RNA_60, cujo voto sintetico e 1.
    mapeado.loc[mapeado["componente"].eq("RNA_60"), "precision"] = 0.9
    sinais = construir_sinais(mapeado)
    assert sinais.iloc[0]["ensemble_precision"] == 1
    assert sinais.iloc[0]["modelos_precision"] == "RNA_60"

    # Datas iniciais de uma tecnica nao podem ser descartadas apenas porque a
    # janela 90 ainda nao comecou. A tecnica individual permanece disponivel;
    # os ensembles ficam bloqueados ate existirem os nove votos.
    somente_60 = mapeado.loc[mapeado["janela"].eq(60)].copy()
    sinais_60 = construir_sinais(somente_60)
    linha_60 = sinais_60.iloc[0]
    assert linha_60["componentes_presentes"] == 3
    assert linha_60["ensemble_disponivel"] == 0
    assert linha_60[[
        "ensemble_total", "ensemble_parcial", "ensemble_precision"
    ]].sum() == 0
    assert pd.notna(linha_60["RNA_60"])
    assert pd.isna(linha_60["RNA_75"])

    # As quatro datas finais sem resultado futuro devem ser descartadas, sem
    # afetar a ultima data valida. Isso reproduz a cauda dos CSVs curated.
    sem_futuro = []
    for deslocamento in range(1, 5):
        dia = mapeado.copy()
        dia["data"] = dia["data"] + pd.Timedelta(days=deslocamento)
        dia["target_real"] = 0  # valor artificial deixado pelo preprocessador
        dia["resultado_real"] = np.nan
        sem_futuro.append(dia)
    cinco_dias = pd.concat([mapeado, *sem_futuro], ignore_index=True)
    sinais_filtrados = construir_sinais(cinco_dias)
    assert len(sinais_filtrados) == 1
    assert sinais_filtrados.attrs["linhas_sem_resultado_removidas"] == 4
    assert sinais_filtrados.attrs["datas_sem_resultado_unicas_removidas"] == 4
    assert sinais_filtrados["data"].max() == mapeado["data"].max()

    # A funcao publica deve rejeitar uma janela que termina na data OOS.
    ruim = mapeado.copy()
    ruim.loc[0, "data_final_janela"] = ruim.loc[0, "data"]
    try:
        construir_sinais(ruim)
    except ValueError as exc:
        assert "futura" in str(exc)
    else:
        raise AssertionError("Janela nao causal nao foi rejeitada")
    print(
        "OK: individuais preservados, total9, parcial5, empate precision e "
        "causalidade validados"
    )


if __name__ == "__main__":
    main()

