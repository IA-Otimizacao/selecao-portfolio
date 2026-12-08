import unittest

import numpy as np
import pandas as pd

from .carteiras import ensembles, simular


class TesteCarteiras(unittest.TestCase):
    def test_votos_exigem_nove_componentes_e_cada_familia(self):
        sinais = np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 0, 1, 1, 0, 1, 0, 0],
                [1, 1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, -1],
            ]
        ).reshape(4, 1, 3, 3)
        precisao = np.zeros_like(sinais, dtype=float)
        # Empate entre um voto sim e um não na segunda data.
        precisao[1, 0, 0, :] = [0.8, 0.7, 0.8]
        precisao[2, 0, 0, 0] = 0.8
        saida = ensembles(sinais, precisao)
        np.testing.assert_array_equal(saida["ensemble_total"][:, 0], [1, 0, 0, -1])
        np.testing.assert_array_equal(saida["ensemble_parcial"][:, 0], [1, 1, 0, -1])
        np.testing.assert_array_equal(saida["ensemble_precisao"][:, 0], [1, 0, 1, -1])

    def test_falha_espera_proxima_abertura_e_conserva_marca(self):
        # A ordem usa a abertura de D0, fica indisponível em D1/D2,
        # vende em D3 e reaplica o caixa desse dia ao sinal D3.
        precos = np.array(
            [
                [[100, 101, 98]],
                [[np.nan, np.nan, 97]],
                [[np.nan, np.nan, np.nan]],
                [[90, 92, 91]],
            ]
        )
        serie = simular(
            pd.date_range("2021-01-01", periods=4),
            0,
            ["X"],
            precos,
            np.ones((4, 1)),
            0.02,
            "iguais",
        )
        np.testing.assert_allclose(serie.capital, [98, 97, 97, 91.8])
        np.testing.assert_allclose(serie.caixa, [0, 0, 0, 91.8])
        np.testing.assert_array_equal(serie.posicoes_abertas, [1, 1, 1, 0])

    def test_venda_intraday_nao_financia_outra_ordem_no_mesmo_dia(self):
        precos = np.array([[[100, 102, 98], [100, 100, 98]]])
        serie = simular(
            pd.date_range("2021-01-01", periods=1),
            0,
            ["X", "Y"],
            precos,
            np.ones((1, 2)),
            0.02,
            "iguais",
        )
        self.assertAlmostEqual(serie.caixa.iat[0], 51)
        self.assertAlmostEqual(serie.capital.iat[0], 100)


if __name__ == "__main__":
    unittest.main()
