"""Executa o estudo RF75/2%/mínima variância em uma pasta isolada e retomável."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJETO = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
RAIZ_PADRAO = PROJETO / "data/estudos/rf75_target2_gap4_original"


def executar(script, env, argumentos=()):
    comando = [sys.executable, str(SCRIPTS / script), *argumentos]
    print(f"\n[executar] {' '.join(comando)}", flush=True)
    subprocess.run(comando, cwd=PROJETO, env=env, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", default=str(RAIZ_PADRAO))
    parser.add_argument("--ativos", nargs="*")
    parser.add_argument("--somente-treino", action="store_true")
    args = parser.parse_args()

    raiz = Path(args.raiz).expanduser().resolve()
    raiz.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CORRECAO_EXPERIMENTO_ROOT"] = str(raiz)
    manifesto = {
        "inicio": time.strftime("%Y-%m-%d %H:%M:%S"),
        "raiz": str(raiz),
        "modelo": "Random Forest",
        "janela": 75,
        "target": 1.02,
        "gap": 4,
        "otimizacao": "Markowitz minima variancia",
        "isolado_da_execucao_completa": True,
    }
    (raiz / "manifesto.json").write_text(
        json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    argumentos = ["--ativos", *args.ativos] if args.ativos else []
    executar("01_treinar_rf75_original.py", env, argumentos)
    if args.somente_treino or args.ativos:
        return
    executar("02_preparar_operacoes.py", env)
    executar("03_markowitz_min_variancia.py", env)
    executar("04_simular_capital.py", env)
    executar("05_comparar_capitais.py", env)
    print(f"\n[concluído] resultados em {raiz}", flush=True)


if __name__ == "__main__":
    main()
