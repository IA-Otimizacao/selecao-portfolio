"""Executa, em ordem, todos os scripts locais do experimento."""

import argparse
import subprocess
import sys
from pathlib import Path


PASTA = Path(__file__).resolve().parent
ETAPAS = [
    "01_treinar_rf75.py",
    "02_preparar_operacoes.py",
    "03_markowitz_min_variancia.py",
    "04_simular_capital.py",
    "05_comparar_capitais.py",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ativos", nargs="*", help="Limita treino e operações (uso para teste).")
    parser.add_argument("--iniciar-em", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--sobrescrever-treino", action="store_true")
    args = parser.parse_args()

    for numero, script in enumerate(ETAPAS, start=1):
        if numero < args.iniciar_em:
            continue
        if numero == 5 and args.ativos:
            print("[pular] comparação oficial: execução limitada a poucos ativos")
            continue
        comando = [sys.executable, str(PASTA / script)]
        if numero in (1, 2) and args.ativos:
            comando.extend(["--ativos", *args.ativos])
        if numero == 1 and args.sobrescrever_treino:
            comando.append("--sobrescrever")
        print(f"\n=== Etapa {numero}/5: {script} ===", flush=True)
        subprocess.run(comando, cwd=PASTA.parent, check=True)


if __name__ == "__main__":
    main()
