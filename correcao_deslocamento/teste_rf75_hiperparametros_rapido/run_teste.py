"""Executa o estudo completo; pode ser chamado novamente para retomar."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from config import ATIVOS_PADRAO, PASTA_RESULTADOS_PADRAO


PASTA_SCRIPT = Path(__file__).resolve().parent


def executar(nome_script, argumentos):
    comando = [sys.executable, "-u", str(PASTA_SCRIPT / nome_script), *argumentos]
    print("\n$ " + " ".join(comando), flush=True)
    subprocess.run(comando, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", default=str(PASTA_RESULTADOS_PADRAO))
    parser.add_argument("--ativos", nargs="*", default=ATIVOS_PADRAO)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument(
        "--somente-treino",
        action="store_true",
        help="Nao executa comparacao de sinais nem capital ao terminar o holdout",
    )
    parser.add_argument(
        "--sem-capital",
        action="store_true",
        help="Executa a comparacao de sinais, mas pula o capital MV75",
    )
    args = parser.parse_args()
    comuns = [
        "--raiz", args.raiz,
        "--ativos", *[ativo.upper() for ativo in args.ativos],
    ]
    executar("treinar.py", ["--fase", "tudo", "--n-jobs", str(args.n_jobs), *comuns])
    if not args.somente_treino:
        executar("avaliar.py", comuns)
        if not args.sem_capital:
            executar("capital.py", comuns)

        raiz = Path(args.raiz).expanduser().resolve()
        marcador = raiz / "CONCLUIDO.txt"
        marcador.write_text(
            "Teste RF75 de hiperparametros concluido em "
            + time.strftime("%Y-%m-%d %H:%M:%S")
            + "\n",
            encoding="utf-8",
        )
        print(f"\n[concluido] {marcador}", flush=True)


if __name__ == "__main__":
    main()

