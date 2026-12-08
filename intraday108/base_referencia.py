"""Confere os insumos do backtest contra a lista de SHA-256 publicada no Git."""

from hashlib import file_digest, sha256
from pathlib import Path

MANIFESTO = Path(__file__).with_name("base.sha256")


def verificar(dados: Path) -> str:
    """Valida a base completa e devolve sua assinatura para os checkpoints."""
    # O identificador é idêntico em clones Windows e Unix (CRLF/LF).
    lista = MANIFESTO.read_text(encoding="ascii")
    falhas = []
    for linha in lista.splitlines():
        esperado, relativo = linha.split("  ", maxsplit=1)
        caminho = dados / relativo
        if not caminho.is_file():
            falhas.append(f"arquivo ausente: {relativo}")
            continue
        with caminho.open("rb") as arquivo:
            obtido = file_digest(arquivo, "sha256").hexdigest()
        if obtido != esperado:
            falhas.append(f"conteúdo divergente: {relativo}")
    if falhas:
        amostra = "\n".join(falhas[:10])
        raise ValueError(
            f"Base de referência em {dados} tem {len(falhas)} divergência(s).\n"
            f"{amostra}\nCopie os CSVs originais preservando seus bytes."
        )
    return sha256(lista.encode("ascii")).hexdigest()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dados", type=Path, help="pasta dados_brutos")
    args = parser.parse_args()
    print(f"Base conferida. SHA-256 do manifesto: {verificar(args.dados)}")
