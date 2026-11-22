"""Executa o pipeline original inteiro em uma árvore de saída isolada.

Os módulos originais usam caminhos relativos como ``./data/train``. Este executor
muda o diretório de trabalho para uma execução nomeada antes de importá-los. Com
isso, a lógica original é preservada e nenhum resultado antigo é sobrescrito.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


PASTA_PROJETO = Path(__file__).resolve().parent.parent
PASTA_EXPERIMENTOS = PASTA_PROJETO / "data" / "experimentos"
NOME_PADRAO = "correcao_deslocamento_completo"
ESPACO_MINIMO_BYTES = 32 * 1024**3


class Tee:
    def __init__(self, *arquivos):
        self.arquivos = arquivos

    def write(self, texto):
        for arquivo in self.arquivos:
            arquivo.write(texto)
            arquivo.flush()
        return len(texto)

    def flush(self):
        for arquivo in self.arquivos:
            arquivo.flush()


def nome_seguro(nome):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", nome):
        raise ValueError("O nome da execução aceita apenas letras, números, '_' e '-'.")
    return nome


def preparar_workspace(nome_execucao, raiz_personalizada=None):
    if raiz_personalizada:
        raiz = Path(raiz_personalizada).expanduser().resolve()
    else:
        raiz = (PASTA_EXPERIMENTOS / nome_seguro(nome_execucao)).resolve()
    data_execucao = raiz / "data"
    data_execucao.mkdir(parents=True, exist_ok=True)

    origem_pre_process = (PASTA_PROJETO / "data" / "pre_process").resolve()
    destino_pre_process = data_execucao / "pre_process"
    if destino_pre_process.exists() or destino_pre_process.is_symlink():
        if not destino_pre_process.is_symlink():
            raise RuntimeError(
                f"Destino de pre_process já existe e não é link: {destino_pre_process}"
            )
        if destino_pre_process.resolve() != origem_pre_process:
            raise RuntimeError(
                f"Link pre_process aponta para local inesperado: {destino_pre_process.resolve()}"
            )
    else:
        destino_pre_process.symlink_to(origem_pre_process, target_is_directory=True)

    for pasta in ["train", "ensemble", "tecnicas"]:
        (data_execucao / pasta).mkdir(parents=True, exist_ok=True)

    cache_origem = PASTA_PROJETO / "data" / "train" / "params_cache.json"
    cache_destino = data_execucao / "train" / "params_cache.json"
    if cache_origem.exists() and not cache_destino.exists():
        shutil.copy2(cache_origem, cache_destino)

    (raiz / "logs").mkdir(parents=True, exist_ok=True)
    (raiz / ".etapas_concluidas").mkdir(parents=True, exist_ok=True)

    manifesto = {
        "nome_execucao": nome_execucao,
        "raiz": str(raiz),
        "projeto": str(PASTA_PROJETO),
        "pre_process_compartilhado": str(origem_pre_process),
        "cache_parametros_copiado_de": str(cache_origem),
        "observacao": "Saídas isoladas; nenhuma pasta histórica de train/ensemble/tecnicas é usada.",
    }
    (raiz / "manifesto.json").write_text(
        json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return raiz


def verificar_espaco(raiz, bloquear=True):
    livre = shutil.disk_usage(raiz).free
    livre_gib = livre / 1024**3
    minimo_gib = ESPACO_MINIMO_BYTES / 1024**3
    print(f"Espaço livre no volume da execução: {livre_gib:.1f} GiB")
    if livre < ESPACO_MINIMO_BYTES:
        mensagem = (
            f"Espaço insuficiente para uma cópia completa. Recomendado: "
            f"{minimo_gib:.0f} GiB livres; disponível: {livre_gib:.1f} GiB. "
            "Libere espaço ou use --raiz em outro volume."
        )
        if bloquear:
            raise RuntimeError(mensagem)
        print(f"[AVISO] {mensagem}")


def marcador(raiz, etapa):
    return raiz / ".etapas_concluidas" / f"{etapa}.ok"


def marcar_concluida(raiz, etapa):
    marcador(raiz, etapa).write_text(
        time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8"
    )


def exigir_treino_completo(raiz, permitir_parcial):
    if marcador(raiz, "treino").exists() or permitir_parcial:
        return
    raise RuntimeError(
        "A etapa de treino completo ainda não foi marcada como concluída. "
        "Retome o treino ou use --permitir-parcial conscientemente."
    )


def executar_treino(ativos):
    from src.motor.train import DESLOCAMENTO_TESTE, main as run_train

    if DESLOCAMENTO_TESTE != 4:
        raise RuntimeError(
            f"DESLOCAMENTO_TESTE deveria ser 4, mas está em {DESLOCAMENTO_TESTE}."
        )
    print(f"\n[CONFIG] DESLOCAMENTO_TESTE={DESLOCAMENTO_TESTE}")
    print(f"[CONFIG] ativos={'todos' if not ativos else ', '.join(ativos)}")
    run_train(ativos_especificos=ativos)


def executar_ensemble():
    from src.motor.ensemble import run_ensemble

    run_ensemble()


def executar_tecnicas():
    """Pós-pipeline original para cada modelo + janela, além dos ensembles."""
    from src.tecnicas.base_mv_sharpe_tecnicas_7 import run_base_mv_sharpe_tecnicas
    from src.tecnicas.calculo_invest_tecnicas_2 import calcula_investimento_tecnicas
    from src.tecnicas.capital_mv_min_variancia_tecnicas_11 import (
        run_capital_mv_min_variancia_tecnicas,
    )
    from src.tecnicas.capital_mv_sharpe_tecnicas_10 import run_capital_mv_sharpe_tecnicas
    from src.tecnicas.capital_tecnicas_4 import calcula_capital_tecnicas
    from src.tecnicas.juncao_ativos_tecnicas_5 import run_juncao_ativos_tecnicas
    from src.tecnicas.juncao_tecnicas_intraday import run_juncao_tecnicas_intraday
    from src.tecnicas.n_tecnicas_6 import processar_estrategia_tecnicas
    from src.tecnicas.otimizacao_mv_min_variancia_tecnicas_9 import (
        run_otimizacao_mv_min_variancia_tecnicas,
    )
    from src.tecnicas.otimizacao_mv_sharpe_tecnicas_8 import (
        run_otimizacao_mv_sharpe_tecnicas,
    )
    from src.tecnicas.separacao_tecnicas_3 import run_separacao_tecnicas
    from src.tecnicas.target_tecnica_tecnicas_6 import (
        separar_targets_por_tecnica_tecnicas,
    )

    etapas = [
        ("1/11 Junção técnica + intraday", run_juncao_tecnicas_intraday),
        ("2/11 Cálculo monetário", calcula_investimento_tecnicas),
        ("3/11 Separação por família", run_separacao_tecnicas),
        ("4/11 Capital por ativo", calcula_capital_tecnicas),
        ("5/11 Junção de ativos", run_juncao_ativos_tecnicas),
        ("6/11 Separação por técnica + janela", separar_targets_por_tecnica_tecnicas),
        ("7/11 Estratégia 1/n", processar_estrategia_tecnicas),
        ("8/11 Base Markowitz", run_base_mv_sharpe_tecnicas),
        ("9/11 Máximo Sharpe", run_otimizacao_mv_sharpe_tecnicas),
        ("10/11 Mínima variância", run_otimizacao_mv_min_variancia_tecnicas),
        ("11a/11 Capital máximo Sharpe", run_capital_mv_sharpe_tecnicas),
        ("11b/11 Capital mínima variância", run_capital_mv_min_variancia_tecnicas),
    ]
    for titulo, funcao in etapas:
        print(f"\n[TÉCNICAS] {titulo}")
        funcao()


def executar_plots():
    from src.plot import main as plot_ensembles
    from src.plot_tecnicas import main as plot_tecnicas

    plot_ensembles()
    plot_tecnicas()


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline original com todas as saídas em uma execução isolada."
    )
    parser.add_argument("--nome", default=NOME_PADRAO)
    parser.add_argument(
        "--raiz",
        help="Diretório completo da execução, útil para usar outro disco.",
    )
    parser.add_argument(
        "--etapa",
        choices=["preparar", "treino", "ensemble", "tecnicas", "plots", "tudo"],
        default="tudo",
    )
    parser.add_argument("--ativos", nargs="*", help="Somente para teste do treino.")
    parser.add_argument("--permitir-parcial", action="store_true")
    parser.add_argument("--forcar-etapa", action="store_true")
    parser.add_argument("--ignorar-aviso-espaco", action="store_true")
    args = parser.parse_args()

    if args.etapa == "tudo" and args.ativos and not args.permitir_parcial:
        raise RuntimeError(
            "--etapa tudo com --ativos produziria um universo parcial. "
            "Use --etapa treino ou acrescente --permitir-parcial conscientemente."
        )

    raiz = preparar_workspace(args.nome, args.raiz)
    print(f"Workspace isolado: {raiz}")
    print(f"Saídas: {raiz / 'data'}")
    verificar_espaco(
        raiz,
        bloquear=(args.etapa != "preparar" and not args.ignorar_aviso_espaco),
    )
    if args.etapa == "preparar":
        return

    if str(PASTA_PROJETO) not in sys.path:
        sys.path.insert(0, str(PASTA_PROJETO))
    os.chdir(raiz)

    etapas = ["treino", "ensemble", "tecnicas", "plots"] if args.etapa == "tudo" else [args.etapa]
    log_path = raiz / "logs" / f"execucao_{time.strftime('%Y%m%d_%H%M%S')}.log"
    with log_path.open("a", encoding="utf-8") as log:
        tee_out = Tee(sys.stdout, log)
        tee_err = Tee(sys.stderr, log)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            for etapa in etapas:
                if marcador(raiz, etapa).exists() and not args.forcar_etapa:
                    print(f"\n[PULAR] Etapa já concluída: {etapa}")
                    continue
                print(f"\n{'=' * 72}\n[INÍCIO] {etapa.upper()}\n{'=' * 72}")
                inicio = time.time()
                if etapa == "treino":
                    executar_treino(args.ativos)
                    if not args.ativos:
                        marcar_concluida(raiz, etapa)
                    else:
                        parcial = raiz / ".etapas_concluidas" / "treinos_parciais.log"
                        with parcial.open("a", encoding="utf-8") as arquivo:
                            arquivo.write(
                                f"{time.strftime('%Y-%m-%d %H:%M:%S')} | "
                                f"{', '.join(args.ativos)}\n"
                            )
                        print("[AVISO] Treino parcial não recebe marcador de conclusão.")
                elif etapa == "ensemble":
                    exigir_treino_completo(raiz, args.permitir_parcial)
                    executar_ensemble()
                    marcar_concluida(raiz, etapa)
                elif etapa == "tecnicas":
                    exigir_treino_completo(raiz, args.permitir_parcial)
                    if not marcador(raiz, "ensemble").exists() and not args.permitir_parcial:
                        raise RuntimeError("Execute o ensemble antes da etapa técnicas.")
                    executar_tecnicas()
                    marcar_concluida(raiz, etapa)
                elif etapa == "plots":
                    executar_plots()
                    marcar_concluida(raiz, etapa)
                print(f"[FIM] {etapa} em {(time.time() - inicio) / 60:.1f} min")

    print(f"Log salvo em: {log_path}")


if __name__ == "__main__":
    main()
