"""Importa previsões corrigidas existentes como dados para validar o pós-pipeline.

Este arquivo não é parte da execução oficial e não chama nenhum código legado.
As previsões importadas não possuem a coluna `features`; por isso o treinador
oficial as substitui, em vez de considerá-las treinos locais concluídos.
"""

import json
from pathlib import Path

import pandas as pd

from config import PASTA_DADOS, PASTA_PREDICOES, criar_pastas_saida


PASTA_FONTE = (
    PASTA_DADOS
    / "estudos"
    / "grade_threshold_probabilidades"
    / "rf75_target1_02_gap4"
    / "probabilidades_oos"
)
ARQUIVO_PROVENIENCIA = PASTA_PREDICOES / "proveniencia_validacao.json"


def main():
    criar_pastas_saida()
    arquivos = sorted(PASTA_FONTE.glob("*.csv"))
    if not arquivos:
        raise FileNotFoundError(f"Dados corrigidos de validação ausentes: {PASTA_FONTE}")

    importados = []
    preservados = []
    for caminho in arquivos:
        ativo = caminho.stem
        destino = PASTA_PREDICOES / f"{ativo}.csv.gz"
        if destino.exists():
            colunas = set(pd.read_csv(destino, nrows=0).columns)
            if "features" in colunas:
                preservados.append(ativo)
                continue

        df = pd.read_csv(caminho)
        df = df.rename(columns={"sinal_modelo_padrao": "target_pred"})
        df["resultado_real"] = pd.NA
        df["origem_parametros"] = "dados_corrigidos_importados_para_validacao"
        colunas_saida = [
            "data", "Open", "High", "Close", "target_real", "target_pred", "probabilidade_classe_1",
            "resultado_real", "origem_parametros",
        ]
        df[colunas_saida].to_csv(destino, index=False, compression="gzip")
        importados.append(ativo)

    proveniencia = {
        "uso": "validacao_do_pos_pipeline; nao equivale_a_retreino_local",
        "pasta_fonte": str(PASTA_FONTE),
        "ativos_importados": importados,
        "ativos_com_treino_local_preservado": preservados,
    }
    ARQUIVO_PROVENIENCIA.write_text(
        json.dumps(proveniencia, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[ok] importados={len(importados)} | treino local preservado={len(preservados)}")


if __name__ == "__main__":
    main()
