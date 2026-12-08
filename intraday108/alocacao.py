"""Otimizadores do estudo original, preservados para reprodução da referência."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

EPSILON = 1e-12


def normalizar_pesos(pesos: dict[str, float]) -> dict[str, float]:
    limpos = {
        str(ativo): max(0.0, float(valor))
        for ativo, valor in pesos.items()
        if np.isfinite(valor)
    }
    soma = sum(limpos.values())
    if soma <= EPSILON:
        return {}
    return {ativo: valor / soma for ativo, valor in limpos.items() if valor > EPSILON}


def pesos_iguais(ativos) -> dict[str, float]:
    ativos = list(dict.fromkeys(str(ativo) for ativo in ativos))
    if not ativos:
        return {}
    peso = 1.0 / len(ativos)
    return {ativo: peso for ativo in ativos}


def otimizar_minima_variancia(
    precos_historicos: pd.DataFrame,
    ativos_selecionados: list[str],
    janela: int,
) -> tuple[dict[str, float], str, pd.DataFrame]:
    """Peso long-only usando somente fechamentos anteriores a decisao."""
    ativos = list(dict.fromkeys(ativos_selecionados))
    if not ativos:
        return {}, "sem_ativos", pd.DataFrame()
    if len(ativos) == 1:
        return {ativos[0]: 1.0}, "ativo_unico", pd.DataFrame()

    existentes = [ativo for ativo in ativos if ativo in precos_historicos.columns]
    if not existentes:
        return pesos_iguais(ativos), "pesos_iguais_sem_preco_raw", pd.DataFrame()

    dados = precos_historicos[existentes].tail(janela).copy()
    dados = dados.dropna(axis=1, thresh=janela).ffill().dropna()
    validos = list(dados.columns)
    if len(dados) < janela or len(validos) < 2:
        fallback = validos or ativos
        return (
            pesos_iguais(fallback),
            "pesos_iguais_historico_insuficiente",
            dados,
        )

    retornos = dados.pct_change(fill_method=None).dropna(how="any")
    if len(retornos) < 2:
        return pesos_iguais(validos), "pesos_iguais_retorno_insuficiente", dados

    cov = retornos.cov().to_numpy(dtype=float) * 252.0
    if not np.isfinite(cov).all():
        return pesos_iguais(validos), "pesos_iguais_covariancia_invalida", dados

    # Equivalente ao reparo PSD usado pelos pacotes de fronteira eficiente.
    cov = (cov + cov.T) / 2.0
    try:
        autovalores, autovetores = np.linalg.eigh(cov)
        autovalores = np.clip(autovalores, 0.0, None)
        cov = (autovetores * autovalores) @ autovetores.T
    except np.linalg.LinAlgError:
        return pesos_iguais(validos), "pesos_iguais_covariancia_singular", dados

    quantidade = len(validos)
    inicial = np.full(quantidade, 1.0 / quantidade)
    resultado = minimize(
        lambda w: float(w @ cov @ w),
        inicial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * quantidade,
        constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not resultado.success or not np.isfinite(resultado.x).all():
        return pesos_iguais(validos), "pesos_iguais_falha_otimizador", dados

    vetor = np.maximum(resultado.x, 0.0)
    vetor[np.abs(vetor) < 1e-10] = 0.0
    pesos = normalizar_pesos(dict(zip(validos, vetor)))
    if not pesos:
        return pesos_iguais(validos), "pesos_iguais_pesos_nulos", dados
    return pesos, "minima_variancia", dados


def otimizar_max_sharpe(
    precos_historicos: pd.DataFrame,
    ativos_selecionados: list[str],
    janela: int,
    taxa_livre_risco: float,
) -> tuple[dict[str, float], str, pd.DataFrame]:
    """Maximo Sharpe long-only com precos estritamente anteriores a decisao.

    Replica a convencao do PyPortfolioOpt legado: retorno geometrico e
    covariancia amostral anualizados em 252 pregoes, com taxa livre de risco
    anual de 2% por padrao. A formulacao transformada evita dividir diretamente
    por uma volatilidade quase nula durante a otimizacao.
    """
    ativos = list(dict.fromkeys(ativos_selecionados))
    if not ativos:
        return {}, "sem_ativos", pd.DataFrame()
    if len(ativos) == 1:
        return {ativos[0]: 1.0}, "ativo_unico", pd.DataFrame()

    existentes = [ativo for ativo in ativos if ativo in precos_historicos.columns]
    if not existentes:
        return (
            pesos_iguais(ativos),
            "pesos_iguais_sharpe_sem_preco_raw",
            pd.DataFrame(),
        )

    dados = precos_historicos[existentes].tail(janela).copy()
    dados = dados.dropna(axis=1, thresh=janela).ffill().dropna()
    validos = list(dados.columns)
    if len(dados) < janela or len(validos) < 2:
        fallback = validos or ativos
        return (
            pesos_iguais(fallback),
            "pesos_iguais_sharpe_historico_insuficiente",
            dados,
        )

    retornos = dados.pct_change(fill_method=None).dropna(how="any")
    if len(retornos) < 2:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_retorno_insuficiente",
            dados,
        )

    crescimento = (1.0 + retornos).prod(axis=0)
    mu = crescimento.pow(252.0 / len(retornos)).to_numpy(dtype=float) - 1.0
    cov = retornos.cov().to_numpy(dtype=float) * 252.0
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_estimativas_invalidas",
            dados,
        )

    cov = (cov + cov.T) / 2.0
    try:
        autovalores, autovetores = np.linalg.eigh(cov)
        autovalores = np.clip(autovalores, 0.0, None)
        cov = (autovetores * autovalores) @ autovetores.T
    except np.linalg.LinAlgError:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_covariancia_singular",
            dados,
        )

    excesso = mu - float(taxa_livre_risco)
    maior_excesso = float(np.max(excesso))
    if maior_excesso <= EPSILON:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_sem_retorno_acima_rf",
            dados,
        )

    escala_cov = float(np.max(np.abs(cov)))
    if escala_cov <= EPSILON:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_covariancia_nula",
            dados,
        )
    cov_escalada = cov / escala_cov

    quantidade = len(validos)
    melhor = int(np.argmax(excesso))
    inicial = np.zeros(quantidade + 1, dtype=float)
    inicial[melhor] = 1.0
    inicial[-1] = 1.0

    def objetivo(z):
        y = z[:-1]
        return float(y @ cov_escalada @ y)

    restricoes = [
        {
            "type": "eq",
            "fun": lambda z: float(excesso @ z[:-1] - maior_excesso),
        },
        {
            "type": "eq",
            "fun": lambda z: float(z[:-1].sum() - z[-1]),
        },
    ]
    resultado = minimize(
        objetivo,
        inicial,
        method="SLSQP",
        bounds=[(0.0, None)] * (quantidade + 1),
        constraints=restricoes,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not resultado.success or not np.isfinite(resultado.x).all():
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_falha_otimizador",
            dados,
        )

    k = float(resultado.x[-1])
    if k <= EPSILON:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_escala_nula",
            dados,
        )
    vetor = np.maximum(resultado.x[:-1] / k, 0.0)
    vetor[np.abs(vetor) < 1e-10] = 0.0
    pesos = normalizar_pesos(dict(zip(validos, vetor)))
    if not pesos:
        return (
            pesos_iguais(validos),
            "pesos_iguais_sharpe_pesos_nulos",
            dados,
        )
    return pesos, "max_sharpe", dados
