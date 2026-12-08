import argparse
import hashlib
import json
import logging
import os
from importlib.metadata import version
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

# Um processo por worker. Limita também bibliotecas carregadas pelos filhos no Windows.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import carteiras, treino
from .base_referencia import verificar

MODELOS = ("SVC", "RNA", "RF")
COMPONENTES = tuple((m, n) for m in MODELOS for n in (60, 75, 90))
TARGET = {1: 0.01, 2: 0.015, 3: 0.02}
PACOTE = Path(__file__).resolve().parent
NOMES = tuple(f"{m}_{n}" for m, n in COMPONENTES) + tuple(carteiras.ENSEMBLES)
REFERENCIA = ("SVC_90", "minima_variancia")
LOG = logging.getLogger("intraday108")


def salvar(path, escrever):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        escrever(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def csv(path, df):
    salvar(path, lambda tmp: df.to_csv(tmp, index=False))


def salvar_json(path, obj):
    salvar(
        path, lambda tmp: tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    )


def ler(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assinatura_codigo():
    h = hashlib.sha256()
    for path in sorted([*PACOTE.glob("*.py"), PACOTE / "requirements.txt"]):
        if path.name.startswith("test_"):
            continue
        h.update(path.name.encode())
        h.update(path.read_text(encoding="utf-8").encode())
    return h.hexdigest()


def configurar_log(pasta):
    pasta.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                pasta / f"execucao-{os.getpid()}.log", encoding="utf-8"
            ),
        ],
    )


def inicializar_treino(dados, cal, membros, alvo, componentes):
    global CONTEXTO
    CONTEXTO = dados, cal, membros, alvo, componentes


def treinar(tarefa):
    ativo, ini, fim, arquivo = tarefa
    dados, cal, membros, alvo, componentes = CONTEXTO
    membro = membros[ativo].eq(1).reindex(cal, fill_value=False).to_numpy()
    s, p, precos = treino.treinar_ativo(
        dados, ativo, cal, membro, alvo, componentes, ini, fim
    )

    def escrever(tmp):
        with tmp.open("wb") as f:
            np.savez_compressed(f, sinais=s, precisao=p, precos=precos)

    salvar(arquivo, escrever)
    return ativo, int(membro[ini:fim].sum())


def duracao(segundos):
    h, resto = divmod(int(segundos), 3600)
    m, s = divmod(resto, 60)
    return f"{h}h{m:02}m{s:02}s"


def executar_treino(tarefas, contexto, workers):
    _, cal, membros, _, _ = contexto
    pesos = membros.reindex(cal).eq(1)
    faltam = [t for t in tarefas if not t[-1].is_file()]
    dias = sum(int(pesos[a].iloc[i:f].sum()) for a, i, f, _ in faltam)
    LOG.info(
        "Treino: %d blocos, %d prontos, %d pendentes, %d workers",
        len(tarefas),
        len(tarefas) - len(faltam),
        len(faltam),
        workers,
    )
    if not faltam:
        return
    inicio = time.monotonic()
    feitos = concluidos = 0
    with ProcessPoolExecutor(
        workers, initializer=inicializar_treino, initargs=contexto
    ) as pool:
        pendentes = {pool.submit(treinar, t) for t in faltam}
        ultimo = inicio
        while pendentes:
            prontos, pendentes = wait(
                pendentes, timeout=20, return_when=FIRST_COMPLETED
            )
            for futuro in prontos:
                ativo, peso = futuro.result()
                feitos += peso
                concluidos += 1
            agora = time.monotonic()
            if agora - ultimo >= 20 or not pendentes or (prontos and concluidos == 1):
                decorrido = agora - inicio
                eta = (
                    duracao(decorrido * (dias - feitos) / feitos)
                    if feitos
                    else "aguardando primeiros treinos"
                )
                LOG.info(
                    "Treino %d/%d blocos | %d/%d ativo-pregões | decorrido %s | ETA %s",
                    concluidos,
                    len(faltam),
                    feitos,
                    dias,
                    duracao(decorrido),
                    eta,
                )
                ultimo = agora


def validar_referencia(df):
    linha = df.iloc[-1]
    for campo, esperado in (("capital", 5076.06), ("caixa", 5060.76)):
        if round(float(linha[campo]), 2) != esperado:
            raise ValueError(
                f"Referência divergente: {campo}={linha[campo]:.8f}, esperado {esperado:.2f}"
            )


def executar(args):
    ref = args.comando == "referencia"
    maquina = 3 if ref else args.maquina
    nome = "referencia" if ref else f"maquina-{maquina}"
    piloto = getattr(args, "piloto", False)
    pasta = args.saida / ("piloto" if piloto else "completo") / nome
    configurar_log(pasta)
    for pin in (PACOTE / "requirements.txt").read_text().splitlines():
        pacote, esperada = pin.split("==")
        if version(pacote) != esperada:
            raise ValueError(
                f"Instale intraday108/requirements.txt: {pacote} requer {esperada}."
            )
    digest = verificar(args.dados)
    membros, cal, ativos = treino.universo(args.dados)
    inicio = len(cal) - len(membros)
    if piloto:
        cal = cal[: inicio + 6]
        membros = membros.iloc[:6]
        ativos = list(membros.columns[membros.eq(1).all()][:4])
    contrato = dict(
        codigo=assinatura_codigo(),
        dados=digest,
        maquina=maquina,
        modo=nome,
        piloto=piloto,
        inicio=str(cal[inicio].date()),
        fim=str(cal[-1].date()),
    )
    marca = pasta / "contrato.json"
    if marca.exists() and ler(marca) != contrato:
        raise ValueError(
            "Código, dados ou período mudou. Escolha uma nova pasta --saida."
        )
    salvar_json(marca, contrato)
    componentes = (("SVC", 90),) if ref else COMPONENTES
    LOG.info(
        "%s | target %.1f%% | %d ativos | %s a %s",
        nome,
        TARGET[maquina] * 100,
        len(ativos),
        contrato["inicio"],
        contrato["fim"],
    )
    # Fatias cobrem todos os preços, inclusive fora da composição (saídas pendentes).
    tamanho = len(cal) if ref or piloto else 252
    tarefas = [
        (a, i, min(i + tamanho, len(cal)), pasta / "treino" / a / f"{i}.npz")
        for a in sorted(ativos, key=lambda a: -int(membros[a].sum()))
        for i in range(0, len(cal), tamanho)
    ]
    contexto = (args.dados, cal, membros, TARGET[maquina], componentes)
    executar_treino(tarefas, contexto, args.workers)
    shape = (len(cal), len(ativos))
    pred = np.empty((*shape, len(componentes)), dtype=np.int8)
    prec = np.empty(pred.shape)
    precos = np.empty((*shape, 3))
    indices = {a: j for j, a in enumerate(ativos)}
    for a, i, f, arquivo in tarefas:
        j = indices[a]
        with np.load(arquivo) as z:
            pred[i:f, j], prec[i:f, j], precos[i:f, j] = (
                z["sinais"],
                z["precisao"],
                z["precos"],
            )
    sinais = {f"{m}_{n}": pred[:, :, j] for j, (m, n) in enumerate(componentes)}
    if not ref:
        sinais.update(
            carteiras.ensembles(pred.reshape(*shape, 3, 3), prec.reshape(*shape, 3, 3))
        )
    resumo = []
    pares = (
        [REFERENCIA] if ref else [(e, a) for e in NOMES for a in carteiras.ALOCACOES]
    )
    for k, (estrategia, alocacao) in enumerate(pares, 1):
        arq = pasta / "series" / f"{estrategia}-{alocacao}.csv"

        def progresso(i, total):
            LOG.info(
                "Série %d/%d %s %s | %d/%d pregões",
                k,
                len(pares),
                estrategia,
                alocacao,
                i,
                total,
            )

        if arq.exists():
            curva = pd.read_csv(arq)
        else:
            curva = carteiras.simular(
                cal,
                inicio,
                ativos,
                precos,
                sinais[estrategia],
                TARGET[maquina],
                alocacao,
                progresso,
            )
            if maquina == 3 and not piloto and (estrategia, alocacao) == REFERENCIA:
                validar_referencia(curva)
            csv(arq, curva)
        if maquina == 3 and not piloto and (estrategia, alocacao) == REFERENCIA:
            validar_referencia(curva)
        saldo = float(curva.capital.iloc[-1])
        LOG.info(
            "Concluída %d/%d | %s %s | capital %.2f | caixa %.2f",
            k,
            len(pares),
            estrategia,
            alocacao,
            saldo,
            curva.caixa.iloc[-1],
        )
        resumo.append(
            dict(
                estrategia=estrategia,
                alocacao=alocacao,
                target=TARGET[maquina],
                capital=saldo,
                caixa=curva.caixa.iloc[-1],
                queda_max_pct=100 * (1 - curva.capital / curva.capital.cummax()).max(),
            )
        )
    csv(
        pasta / "ranking.csv",
        pd.DataFrame(resumo).sort_values("capital", ascending=False),
    )
    salvar_json(pasta / "concluido.json", contrato)


def consolidar(args):
    pasta = args.saida / ("piloto" if args.piloto else "completo")
    configurar_log(pasta)
    wide, resumos, comum = {}, [], None
    for maquina, alvo in TARGET.items():
        origem = pasta / f"maquina-{maquina}"
        meta = ler(origem / "concluido.json")
        if (
            meta != ler(origem / "contrato.json")
            or meta["maquina"] != maquina
            or meta["piloto"] != args.piloto
            or meta["modo"] != f"maquina-{maquina}"
        ):
            raise ValueError(f"Lote incompatível em {origem}")
        chave = [meta[k] for k in ("codigo", "dados", "inicio", "fim")]
        if chave[0] != assinatura_codigo() or (comum and chave != comum):
            raise ValueError(
                "Os três lotes e o consolidador devem usar a mesma revisão e base."
            )
        comum = chave
        for e in NOMES:
            for a in carteiras.ALOCACOES:
                df = pd.read_csv(origem / "series" / f"{e}-{a}.csv", index_col="data")
                if (
                    len(df) != (6 if args.piloto else 5029)
                    or not df.index.is_unique
                    or not df.index.is_monotonic_increasing
                    or df.index[0] != meta["inicio"]
                    or df.index[-1] != meta["fim"]
                    or (wide and not df.index.equals(next(iter(wide.values())).index))
                    or not np.isfinite(df[["capital", "caixa"]]).all().all()
                ):
                    raise ValueError(f"Série incompleta: máquina {maquina}, {e}, {a}")
                if maquina == 3 and (e, a) == REFERENCIA and not args.piloto:
                    validar_referencia(df)
                wide[f"{alvo:g}-{e}-{a}"] = df.capital
                resumos.append(
                    dict(
                        target=alvo,
                        estrategia=e,
                        alocacao=a,
                        capital=df.capital.iloc[-1],
                        caixa=df.caixa.iloc[-1],
                        queda_max_pct=100
                        * (1 - df.capital.div(df.capital.cummax())).max(),
                    )
                )
    csv(pasta / "series_108.csv", pd.DataFrame(wide).reset_index())
    csv(
        pasta / "ranking_108.csv",
        pd.DataFrame(resumos).sort_values("capital", ascending=False),
    )
    LOG.info("108 séries consolidadas em %s", pasta)


def main():
    cli = argparse.ArgumentParser(
        description="Treina e simula as carteiras intraday de Paiva."
    )
    sub = cli.add_subparsers(dest="comando", required=True)
    for comando in ("referencia", "rodar", "consolidar"):
        p = sub.add_parser(comando)
        p.add_argument("--saida", type=Path, default=PACOTE / "saida")
        if comando != "consolidar":
            p.add_argument("--dados", type=Path, default=Path("dados_brutos"))
            p.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
        if comando != "referencia":
            p.add_argument(
                "--piloto",
                action="store_true",
                help="6 pregões e 4 ativos para verificar a instalação",
            )
        if comando == "rodar":
            p.add_argument("--maquina", type=int, choices=TARGET, required=True)
    args = cli.parse_args()
    if getattr(args, "workers", 1) < 1:
        cli.error("--workers deve ser positivo")
    with threadpool_limits(limits=1):
        if args.comando == "consolidar":
            consolidar(args)
        else:
            executar(args)
