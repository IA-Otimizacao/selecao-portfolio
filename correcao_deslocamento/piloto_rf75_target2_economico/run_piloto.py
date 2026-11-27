"""Executor retomavel do treino e da avaliacao do piloto."""

import argparse
import subprocess
import sys
from pathlib import Path

from config import ATIVOS_PADRAO, PASTA_RESULTADOS_PADRAO


PASTA_SCRIPT = Path(__file__).resolve().parent


def executar(script, argumentos):
    comando = [sys.executable, str(PASTA_SCRIPT / script), *argumentos]
    print(f"\n[executar] {' '.join(comando)}", flush=True)
    subprocess.run(comando, cwd=PASTA_SCRIPT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", default=str(PASTA_RESULTADOS_PADRAO))
    parser.add_argument("--ativos", nargs="*", default=ATIVOS_PADRAO)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--sobrescrever", action="store_true")
    parser.add_argument("--limite-previsoes", type=int)
    parser.add_argument("--somente-avaliar", action="store_true")
    args = parser.parse_args()

    comuns = ["--raiz", args.raiz, "--ativos", *args.ativos]
    if not args.somente_avaliar:
        treino = [*comuns, "--n-jobs", str(args.n_jobs)]
        if args.sobrescrever:
            treino.append("--sobrescrever")
        if args.limite_previsoes is not None:
            treino.extend(["--limite-previsoes", str(args.limite_previsoes)])
        executar("treinar.py", treino)

    executar("avaliar.py", comuns)


if __name__ == "__main__":
    main()

