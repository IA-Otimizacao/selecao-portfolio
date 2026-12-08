"""Votos por ativo e simulação de uma carteira intraday com capital contínuo."""

from collections import Counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .alocacao import otimizar_max_sharpe, otimizar_minima_variancia, pesos_iguais

ALOCACOES = ("iguais", "minima_variancia", "max_sharpe")
ENSEMBLES = ("ensemble_total", "ensemble_parcial", "ensemble_precisao")
JANELA_RETORNOS = 75


def ensembles(sinais, precisao):
    """Recebe (dias, ativos, famílias, janelas); -1 significa previsão indisponível."""
    if (
        sinais.ndim != 4
        or sinais.shape[-2:] != (3, 3)
        or precisao.shape != sinais.shape
    ):
        raise ValueError(
            "Esperadas nove previsões e precisões por dia/ativo (3 famílias × 3 janelas)."
        )
    eixos = (-2, -1)
    completos = (sinais >= 0).all(axis=eixos)
    votos = sinais == 1
    unanimidade = votos.all(axis=eixos)
    parcial = (votos.sum(axis=eixos) >= 5) & votos.any(axis=-1).all(axis=-1)

    validas = np.isfinite(precisao)
    maxima = np.where(validas, precisao, -np.inf).max(axis=eixos, keepdims=True)
    melhores = validas & np.isclose(precisao, maxima, atol=1e-12, rtol=0)
    por_precisao = melhores.any(axis=eixos) & (votos | ~melhores).all(axis=eixos)
    return {
        nome: np.where(completos, regra, -1).astype(np.int8)
        for nome, regra in zip(
            ENSEMBLES, (unanimidade, parcial, por_precisao), strict=True
        )
    }


class Carteira:
    """Posições não executáveis ficam marcadas até a próxima abertura da base."""

    def __init__(self):
        self.caixa = 100.0
        self.posicoes = {}  # índice -> (quantidade, custo, última cotação)
        self.lucro_realizado = 0.0

    def dia(self, cotacoes, ordens, alvo):
        abertura, maxima, fechamento = cotacoes.T
        for j, (quantidade, custo, _) in list(self.posicoes.items()):
            if np.isfinite(abertura[j]):
                venda = quantidade * abertura[j]
                self.caixa += venda
                self.lucro_realizado += venda - custo
                del self.posicoes[j]

        disponivel = self.caixa
        for j, peso in ordens:
            custo = disponivel * peso
            compra = abertura[j]
            if custo <= 1e-10 or not np.isfinite(compra):
                continue
            self.caixa -= custo
            if maxima[j] >= compra * (1.0 + alvo - 1e-12):
                self.caixa += custo + custo * alvo
                self.lucro_realizado += custo * alvo
            else:
                self.posicoes[j] = (custo / compra, custo, compra)

        capital = self.caixa
        for j, (quantidade, custo, marca) in self.posicoes.items():
            if np.isfinite(fechamento[j]):
                marca = fechamento[j]
                self.posicoes[j] = (quantidade, custo, marca)
            capital += quantidade * marca
        return capital


def simular(calendario, inicio, ativos, precos, sinais, alvo, alocacao, progresso=None):
    """Executa uma série diária. Preços têm eixos dia, ativo e (Open, High, Close).

    O callback recebe (pregões concluídos, pregões totais). Atributos do
    DataFrame guardam a contagem dos estados do otimizador para auditoria.
    """
    ativos = list(ativos)
    if alocacao not in ALOCACOES:
        raise ValueError(f"Alocação desconhecida: {alocacao}")
    if not 0 <= inicio < len(calendario) or not 0 < alvo < 1:
        raise ValueError("Início ou alvo fora do intervalo.")
    if sinais.shape != (len(calendario), len(ativos)) or precos.shape != (
        *sinais.shape,
        3,
    ):
        raise ValueError("Calendário, ativos, sinais e preços incompatíveis.")

    indices = {ativo: j for j, ativo in enumerate(ativos)}
    fechamentos = pd.DataFrame(precos[:, :, 2], columns=ativos, index=calendario)
    carteira = Carteira()
    # Para estimar 75 retornos da referência são necessários 76 fechamentos.
    observacoes = JANELA_RETORNOS + 1
    total = len(calendario) - inicio
    diario = []
    estados = Counter()
    with threadpool_limits(limits=1):
        for i in range(inicio, len(calendario)):
            selecionados = [ativos[j] for j in np.flatnonzero(sinais[i] == 1)]
            if alocacao == "iguais":
                pesos = pesos_iguais(selecionados)
                estado = "pesos_iguais"
            else:
                historico = fechamentos.iloc[max(0, i - observacoes) : i]
                if alocacao == "minima_variancia":
                    pesos, estado, _ = otimizar_minima_variancia(
                        historico, selecionados, observacoes
                    )
                else:
                    pesos, estado, _ = otimizar_max_sharpe(
                        historico, selecionados, observacoes, 0.02
                    )
            estados[estado] += 1
            ordens = ((indices[nome], peso) for nome, peso in pesos.items())
            capital = carteira.dia(precos[i], ordens, alvo)
            diario.append(
                (calendario[i], capital, carteira.caixa, len(carteira.posicoes))
            )
            feitos = i - inicio + 1
            if progresso and (feitos % 100 == 0 or feitos == total):
                progresso(feitos, total)

    ganho_aberto = sum(
        q * marca - custo for q, custo, marca in carteira.posicoes.values()
    )
    esperado = 100 + carteira.lucro_realizado + ganho_aberto
    if not np.isclose(esperado, capital, rtol=1e-12, atol=1e-6):
        raise RuntimeError(f"Falha de conciliação contábil: {esperado} x {capital}")
    serie = pd.DataFrame(
        diario, columns=["data", "capital", "caixa", "posicoes_abertas"]
    )
    serie.attrs["estados_alocacao"] = dict(estados)
    return serie
