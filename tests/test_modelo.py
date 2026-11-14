import unittest
from modelo import RegressaoLinear


class TestRegressaoLinear(unittest.TestCase):
    def test_previsao_inicial(self):
        self.assertEqual(RegressaoLinear().prever(5), 0.0)

    def test_aprendizado(self):
        modelo = RegressaoLinear(taxa_aprendizado=0.01, epocas=3000)
        modelo.treinar([1, 2, 3, 4], [3, 5, 7, 9])
        self.assertAlmostEqual(modelo.prever(5), 11, delta=0.1)
        self.assertLess(modelo.historico[-1], modelo.historico[0])

    def test_tamanhos_invalidos(self):
        with self.assertRaises(ValueError):
            RegressaoLinear().treinar([1, 2], [3])

    def test_parametros_invalidos(self):
        with self.assertRaises(ValueError):
            RegressaoLinear(taxa_aprendizado=0)


if __name__ == '__main__':
    unittest.main()
