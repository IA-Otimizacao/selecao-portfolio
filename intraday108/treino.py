"""Walk-forward diário. Os indicadores de d-1 são usados para operar em d."""

import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.svm import _libsvm
from threadpoolctl import threadpool_limits

from .dados import historico, universo


def ajustar(modelo, x, y, entrada):
    if y.min() == y.max():
        # precision com zero_division=0.
        return int(y[0]), float(y[0])
    if modelo == "SVC":
        ajuste = _libsvm.fit(x, y, kernel="rbf", C=1, gamma=1 / 15, tol=0.001)
        pred = _libsvm.predict(
            np.vstack([entrada, x]), *ajuste[:7], kernel="rbf", gamma=1 / 15
        )
    else:
        if modelo == "RNA":
            estimador = MLPClassifier(
                hidden_layer_sizes=(10,),
                activation="relu",
                solver="adam",
                max_iter=300,
                random_state=42,
            )
        elif modelo == "RF":
            estimador = RandomForestClassifier(
                n_estimators=50, max_depth=10, n_jobs=1, random_state=42
            )
        else:
            raise ValueError(f"Modelo inválido: {modelo}")
        estimador.fit(x, y)
        pred = estimador.predict(np.vstack([entrada, x]))
    positivos = pred[1:] == 1
    precisao = y[positivos].mean() if positivos.any() else 0.0
    return int(pred[0]), precisao


def treinar_ativo(dados, ativo, cal, membro, alvo, componentes, inicio=0, fim=None):
    """Retorna sinais, precisões in-sample e preços entre inicio (incl.) e fim (excl.)."""
    fim = len(cal) if fim is None else fim
    if not 0 <= inicio <= fim <= len(cal) or len(membro) != len(cal):
        raise ValueError(
            "Intervalo ou máscara de composição incompatível com calendário"
        )
    sinais = np.full((fim - inicio, len(componentes)), -1, dtype=np.int8)
    precisao = np.full(sinais.shape, np.nan)
    x, amplitude, precos = historico(
        dados, ativo, cal.to_numpy(dtype="datetime64[ns]").tobytes()
    )
    grupos = {}
    for coluna, (modelo, janela) in enumerate(componentes):
        grupos.setdefault(janela, []).append((coluna, modelo))
    _libsvm.set_verbosity_wrap(0)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for i in np.flatnonzero(np.asarray(membro)[inicio:fim]) + inicio:
            for janela, modelos in grupos.items():
                if i < janela + 1:
                    continue
                rotulos = amplitude[i - janela : i]
                treino = x[i - janela - 1 : i - 1]
                entrada = x[i - 1 : i]
                if not (
                    np.isfinite(rotulos).all()
                    and np.isfinite(treino).all()
                    and np.isfinite(entrada).all()
                ):
                    continue
                y = (rotulos >= alvo - 1e-12).astype(float)
                media = treino.mean(axis=0)
                desvio = treino.std(axis=0)
                desvio[desvio < 1e-12] = 1
                z = np.ascontiguousarray((treino - media) / desvio)
                ponto = np.ascontiguousarray((entrada - media) / desvio)
                for coluna, modelo in modelos:
                    p, score = ajustar(modelo, z, y, ponto)
                    sinais[i - inicio, coluna] = p
                    precisao[i - inicio, coluna] = score
    return sinais, precisao, precos[inicio:fim]
