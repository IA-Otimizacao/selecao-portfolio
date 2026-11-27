"""Orquestra o pos-processamento corrigido sem tocar no treino concluido.

Este arquivo deliberadamente chama os dois executores como subprocessos. Isso
mantem checkpoints e erros de cada fase isolados, ao mesmo tempo em que produz
um unico log facil de acompanhar.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


PASTA_SCRIPT = Path(__file__).resolve().parent
PASTA_PROJETO = PASTA_SCRIPT.parents[1]
EXPERIMENTO_PADRAO = (
    PASTA_PROJETO
    / "data"
    / "experimentos"
    / "correcao_deslocamento_completo"
)
CENARIOS_CAPITAL_ESPERADOS = 108


class Tee:
    """Escreve simultaneamente no terminal e no log."""

    def __init__(self, arquivo):
        self.arquivo = arquivo

    def escrever(self, texto: str) -> None:
        sys.stdout.write(texto)
        sys.stdout.flush()
        self.arquivo.write(texto)
        self.arquivo.flush()


def comando_fase(
    fase: str, experimento: Path, raiz_saida: Path
) -> list[str]:
    if fase == "sinais":
        script = PASTA_SCRIPT / "gerar_sinais.py"
    elif fase == "capital":
        script = PASTA_SCRIPT / "simular_capital.py"
    else:
        raise ValueError(f"Fase desconhecida: {fase}")

    return [
        sys.executable,
        "-u",
        str(script),
        "--raiz-experimento",
        str(experimento),
        "--raiz-saida",
        str(raiz_saida),
    ]


def marcador_fase(fase: str, raiz_saida: Path) -> Path:
    nomes = {
        "sinais": "SINAIS_CONCLUIDOS.txt",
        "capital": "CAPITAL_CONCLUIDO.txt",
    }
    return raiz_saida / nomes[fase]


def marcador_fase_valido(fase: str, raiz_saida: Path) -> bool:
    caminho = marcador_fase(fase, raiz_saida)
    if not caminho.exists():
        return False
    if fase != "capital":
        return True
    campos = {}
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        if "=" in linha:
            chave, valor = linha.split("=", 1)
            campos[chave.strip()] = valor.strip()
    try:
        return int(campos.get("cenarios", "0")) == CENARIOS_CAPITAL_ESPERADOS
    except ValueError:
        return False


def executar(comando: list[str], tee: Tee, dry_run: bool = False) -> None:
    tee.escrever("\n$ " + " ".join(comando) + "\n")
    if dry_run:
        return

    processo = subprocess.Popen(
        comando,
        cwd=PASTA_PROJETO,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert processo.stdout is not None
    for linha in processo.stdout:
        tee.escrever(linha)
    codigo = processo.wait()
    if codigo != 0:
        raise subprocess.CalledProcessError(codigo, comando)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pos-processamento causal com 108 cenarios de capital"
    )
    parser.add_argument(
        "--fase",
        choices=["sinais", "capital", "tudo"],
        default="tudo",
    )
    parser.add_argument(
        "--raiz-experimento",
        default=str(EXPERIMENTO_PADRAO),
        help="Raiz que contem data/train/outputs e data/train/inputs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Mostra os comandos sem executa-los",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Executa apenas os testes pequenos e nao processa o universo completo",
    )
    args = parser.parse_args()

    experimento = Path(args.raiz_experimento).expanduser().resolve()
    marcador_treino = experimento / ".etapas_concluidas" / "treino.ok"
    if not marcador_treino.exists():
        raise FileNotFoundError(
            f"Treino completo nao confirmado: {marcador_treino}"
        )

    raiz_saida = experimento / "data" / "pos_processamento_corrigido"
    pasta_logs = raiz_saida / "logs"
    pasta_logs.mkdir(parents=True, exist_ok=True)
    caminho_log = pasta_logs / f"execucao_{time.strftime('%Y%m%d_%H%M%S')}.log"

    with caminho_log.open("a", encoding="utf-8") as arquivo_log:
        tee = Tee(arquivo_log)
        tee.escrever(f"Experimento: {experimento}\n")
        tee.escrever(f"Saida isolada: {raiz_saida}\n")

        if args.smoke:
            executar(
                [sys.executable, "-u", str(PASTA_SCRIPT / "teste_smoke.py")],
                tee,
                dry_run=args.dry_run,
            )
            return

        fases = ["sinais", "capital"] if args.fase == "tudo" else [args.fase]
        for fase in fases:
            marcador = marcador_fase(fase, raiz_saida)
            if marcador_fase_valido(fase, raiz_saida) and not args.dry_run:
                tee.escrever(
                    f"[retomada] {fase} ja concluida; marcador: {marcador}\n"
                )
                continue
            inicio = time.time()
            executar(
                comando_fase(fase, experimento, raiz_saida),
                tee,
                dry_run=args.dry_run,
            )
            if not args.dry_run and not marcador_fase_valido(fase, raiz_saida):
                raise RuntimeError(
                    f"A fase {fase} terminou sem criar o marcador esperado: "
                    f"{marcador}"
                )
            tee.escrever(
                f"[fase concluida] {fase} em {(time.time() - inicio) / 60:.1f} min\n"
            )

        if not args.dry_run and args.fase == "tudo":
            faltantes = [
                str(marcador_fase(fase, raiz_saida))
                for fase in ("sinais", "capital")
                if not marcador_fase_valido(fase, raiz_saida)
            ]
            if faltantes:
                raise RuntimeError(
                    "Pipeline sem todos os marcadores: " + ", ".join(faltantes)
                )
            concluido = raiz_saida / "CONCLUIDO.txt"
            concluido.write_text(
                time.strftime("%Y-%m-%d %H:%M:%S") + "\n",
                encoding="utf-8",
            )
            tee.escrever(f"[pipeline concluido] {concluido}\n")

    print(f"Log: {caminho_log}")


if __name__ == "__main__":
    main()
