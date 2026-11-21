import unittest
from modelo import RegressaoLinear

from avaliacao import (
    erro_absoluto_medio,
    erro_quadratico_medio,
    separar_treino_teste,
)


class TestAvaliacao(unittest.TestCase):
    def test_separa_indices_sem_vazamento(self):
        treino_x, treino_y, teste_x, teste_y = separar_treino_teste(
            [1, 2, 3, 4, 5], [10, 20, 30, 40, 50], [1, 3]
        )
        self.assertEqual((treino_x, treino_y), ([1, 3, 5], [10, 30, 50]))
        self.assertEqual((teste_x, teste_y), ([2, 4], [20, 40]))

    def test_metricas_com_resultado_conhecido(self):
        # Erros absolutos 1 e 3; quadrados 1 e 9.
        self.assertEqual(erro_absoluto_medio([2, 4], [3, 7]), 2)
        self.assertEqual(erro_quadratico_medio([2, 4], [3, 7]), 5)

    def test_metricas_invalidas(self):
        for metrica in (erro_absoluto_medio, erro_quadratico_medio):
            with self.subTest(metrica=metrica.__name__):
                with self.assertRaises(ValueError):
                    metrica([], [])
                with self.assertRaises(ValueError):
                    metrica([1, 2], [1])

    def test_separacao_invalida(self):
        casos = [
            ([1], [2], [0]),
            ([1, 2], [3], [0]),
            ([1, 2], [3, 4], []),
            ([1, 2], [3, 4], [1, 1]),
            ([1, 2], [3, 4], [2]),
            ([1, 2], [3, 4], [0, 1]),
        ]
        for entradas, saidas, indices in casos:
            with self.subTest(caso=(entradas, saidas, indices)):
                with self.assertRaises(ValueError):
                    separar_treino_teste(entradas, saidas, indices)

    def test_teste_nao_influencia_treinamento(self):
        horas = [1, 2, 3, 4, 5, 6, 7]
        notas = [22, 31, 43, 49, 63, 70, 83]
        treino_x, treino_y, _, _ = separar_treino_teste(horas, notas, [2, 5])
        modelo_1 = RegressaoLinear().treinar(treino_x, treino_y)
        # Mudanças apenas nos rótulos reservados para teste não alteram o ajuste.
        outras_notas = [22, 31, 999, 49, 63, 999, 83]
        treino_x2, treino_y2, _, _ = separar_treino_teste(horas, outras_notas, [2, 5])
        modelo_2 = RegressaoLinear().treinar(treino_x2, treino_y2)
        self.assertEqual((modelo_1.peso, modelo_1.vies), (modelo_2.peso, modelo_2.vies))


if __name__ == '__main__':
    unittest.main()
