"""Executa RF75/target 2%/horizonte 1/Markowitz MV75 de forma retomável."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJETO = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent / "estudo_rf75_t2_MV" / "scripts"
RAIZ_PADRAO = PROJETO / "data" / "estudos" / "rf75_target2_horizonte1_mv75"


def salvar_manifesto(caminho, dados):
    temporario = caminho.with_suffix(".tmp")
    temporario.write_text(
        json.dumps(dados, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporario, caminho)


def executar(script, env, argumentos=()):
    comando = [sys.executable, str(SCRIPTS / script), *argumentos]
    print(f"\n[executar] {' '.join(comando)}", flush=True)
    subprocess.run(comando, cwd=PROJETO, env=env, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raiz", default=str(RAIZ_PADRAO))
    parser.add_argument("--ativos", nargs="*")
    args = parser.parse_args()

    raiz = Path(args.raiz).expanduser().resolve()
    raiz.mkdir(parents=True, exist_ok=True)
    manifesto_path = raiz / "manifesto.json"
    marcador_andamento = raiz / "EM_ANDAMENTO.txt"
    marcador_concluido = raiz / "CONCLUIDO.txt"
    marcador_erro = raiz / "ERRO.txt"
    for marcador in (marcador_concluido, marcador_erro):
        marcador.unlink(missing_ok=True)

    manifesto = {
        "status": "em_andamento",
        "inicio": time.strftime("%Y-%m-%d %H:%M:%S"),
        "raiz": str(raiz),
        "modelo": "Random Forest",
        "janela_treinamento": 75,
        "target": 1.02,
        "horizonte_target": 1,
        "permanencia_maxima": 1,
        "deslocamento_teste": 1,
        "otimizacao": "Markowitz minima variancia",
        "janela_covariancia": 75,
        "historico_previo_markowitz": True,
        "ativos_solicitados": args.ativos or "todos",
    }
    salvar_manifesto(manifesto_path, manifesto)
    marcador_andamento.write_text(
        "Experimento em andamento. Consulte execucao.log e manifesto.json.\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["CORRECAO_EXPERIMENTO_ROOT"] = str(raiz)
    env["CORRECAO_HORIZONTE_ALVO"] = "1"
    env["CORRECAO_DESLOCAMENTO_TESTE"] = "1"
    env["CORRECAO_JANELA_COVARIANCIA"] = "75"
    env["CORRECAO_MARKOWITZ_HISTORICO_PREVIO"] = "1"
    caminho_modulos = str(PROJETO / "correcao_deslocamento")
    env["PYTHONPATH"] = caminho_modulos + os.pathsep + env.get("PYTHONPATH", "")

    try:
        argumentos = ["--ativos", *args.ativos] if args.ativos else []
        executar("01_treinar_rf75_original.py", env, argumentos)
        if args.ativos:
            manifesto["status"] = "treino_parcial_concluido"
        else:
            executar("02_preparar_operacoes.py", env)
            executar("03_markowitz_min_variancia.py", env)
            executar("04_simular_capital.py", env)
            executar("06_gerar_auditoria_alocacoes.py", env, ["--raiz", str(raiz), "--horizonte", "1"])
            executar("07_gerar_matriz_sinais.py", env, ["--raiz", str(raiz)])
            manifesto["status"] = "concluido"
        manifesto["fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
        salvar_manifesto(manifesto_path, manifesto)
        marcador_andamento.unlink(missing_ok=True)
        marcador_concluido.write_text(
            f"Experimento concluído em {manifesto['fim']}.\n", encoding="utf-8"
        )
        print(f"\n[concluído] resultados em {raiz}", flush=True)
    except Exception as exc:
        manifesto["status"] = "erro"
        manifesto["fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
        manifesto["erro"] = repr(exc)
        salvar_manifesto(manifesto_path, manifesto)
        marcador_andamento.unlink(missing_ok=True)
        marcador_erro.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
