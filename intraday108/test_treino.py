"""A última observação de treino deve anteceder os indicadores usados na entrada."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from .treino import treinar_ativo


class AlinhamentoIntraday(unittest.TestCase):
    def test_data_de_entrada_e_ultimo_rotulo(self):
        n = 60
        i = n + 3
        g = np.random.default_rng(19)
        x = g.normal(size=(i + 2, 15))
        amplitude = g.uniform(0.0, 0.04, size=i + 2)
        calendario = pd.bdate_range("2005-01-03", periods=i + 2)
        membro = np.zeros(len(x), dtype=bool)
        membro[i] = True
        precos = np.ones((len(x), 3))
        with (
            patch("intraday108.treino.historico", return_value=(x, amplitude, precos)),
            patch("intraday108.treino.ajustar", return_value=(1, 0.5)) as ajuste,
        ):
            sinais, scores, _ = treinar_ativo(
                ".", "TEST3", calendario, membro, 0.02, [("SVC", n)], i - 1, i + 1
            )
        ajuste.assert_called_once()
        _, z, y, ponto = ajuste.call_args.args
        treino = x[i - n - 1 : i - 1]
        np.testing.assert_allclose(z, (treino - treino.mean(0)) / treino.std(0))
        np.testing.assert_allclose(
            ponto[0], (x[i - 1] - treino.mean(0)) / treino.std(0)
        )
        np.testing.assert_array_equal(y, amplitude[i - n : i] >= 0.02 - 1e-12)
        self.assertEqual(sinais[:, 0].tolist(), [-1, 1])
        np.testing.assert_equal(scores[:, 0], [np.nan, 0.5])


if __name__ == "__main__":
    unittest.main()
