"""Utilitarios pequenos e autocontidos do pos-processamento corrigido."""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from config import (
    COMPONENTES,
    JANELAS,
    LIMIAR_PARCIAL_FRACAO,
    LIMIAR_PARCIAL_VOTOS,
    TARGETS,
    TECNICAS,
    VERSAO_METODO,
)


def normalizar_tecnica(valor):
    texto = str(valor).strip().replace(" ", "")
    if texto == "RandomForest":
        return texto
    if texto in {"RNA", "SVC"}:
        return texto
    raise ValueError(f"Tecnica desconhecida: {valor!r}")


def assinatura_metodo():
    conteudo = {
        "versao": VERSAO_METODO,
        "targets": TARGETS,
        "janelas": JANELAS,
        "tecnicas": TECNICAS,
        "componentes": COMPONENTES,
        "limiar_parcial_fracao": LIMIAR_PARCIAL_FRACAO,
        "limiar_parcial_votos": LIMIAR_PARCIAL_VOTOS,
        "mapeamento_precision": (
            "ordinal por ativo,target,janela,tecnica; input ordenado por "
            "inicio/final e output por data OOS"
        ),
    }
    bruto = json.dumps(conteudo, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(bruto.encode("utf-8")).hexdigest()


def salvar_json_atomico(conteudo, caminho):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + ".tmp")
    temporario.write_text(
        json.dumps(conteudo, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporario, caminho)


def carregar_json(caminho, padrao=None):
    caminho = Path(caminho)
    if not caminho.exists():
        return {} if padrao is None else padrao
    return json.loads(caminho.read_text(encoding="utf-8"))


def salvar_csv_atomico(df, caminho, compactar=False):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + ".tmp")
    df.to_csv(
        temporario,
        index=False,
        compression="gzip" if compactar else None,
    )
    os.replace(temporario, caminho)


def normalizar_target(serie):
    return pd.to_numeric(serie, errors="coerce").round(3)

