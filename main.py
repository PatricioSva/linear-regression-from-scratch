"""Projeto 001, versão 0.2.0: aprendizado e avaliação em dados separados."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from avaliacao import (
    erro_absoluto_medio,
    erro_quadratico_medio,
    separar_treino_teste,
)
from modelo import RegressaoLinear


def executar():
    # Exemplos fictícios. Os índices 2 e 5 correspondem a 3 e 6 horas.
    horas = [1, 2, 3, 4, 5, 6, 7]
    notas = [22, 31, 43, 49, 63, 70, 83]
    treino_x, treino_y, teste_x, teste_y = separar_treino_teste(
        horas, notas, indices_teste=[2, 5]
    )

    modelo = RegressaoLinear(taxa_aprendizado=0.01, epocas=3000)
    modelo.treinar(treino_x, treino_y)  # O teste NÃO participa do ajuste.

    treino_previsto = [modelo.prever(x) for x in treino_x]
    teste_previsto = [modelo.prever(x) for x in teste_x]
    mse_treino = erro_quadratico_medio(treino_y, treino_previsto)
    mse_teste = erro_quadratico_medio(teste_y, teste_previsto)
    mae_treino = erro_absoluto_medio(treino_y, treino_previsto)
    mae_teste = erro_absoluto_medio(teste_y, teste_previsto)

    print('Projeto 001 | Versão 0.2.0 | Dados simulados')
    print(f'Treinamento: {len(treino_x)} exemplos | Teste: {len(teste_x)} exemplos')
    print(f'Peso: {modelo.peso:.4f} | Viés: {modelo.vies:.4f}')
    print(f'MSE treino: {mse_treino:.4f} | MSE teste: {mse_teste:.4f}')
    print(f'MAE treino: {mae_treino:.4f} | MAE teste: {mae_teste:.4f}')
    print(f'Previsão para 8 horas (extrapolação): {modelo.prever(8):.2f}')
    print('Aviso: apenas 2 exemplos de teste; não indica desempenho real.')

    saida = Path(__file__).resolve().parent / 'resultados'
    saida.mkdir(exist_ok=True)

    plt.figure()
    plt.scatter(treino_x, treino_y, marker='o', label='Treinamento (5)')
    plt.scatter(teste_x, teste_y, marker='x', s=85, label='Teste (2)')
    plt.plot(horas, [modelo.prever(x) for x in horas], label='Regressão treinada')
    plt.xlabel('Horas de estudo (simuladas)')
    plt.ylabel('Nota (simulada)')
    plt.title('Regressão linear: treino versus teste')
    plt.legend()
    plt.tight_layout()
    plt.savefig(saida / 'previsoes_v0_2_0.png')
    plt.close()

    plt.figure()
    plt.plot(range(1, len(modelo.historico) + 1), modelo.historico)
    plt.xlabel('Época')
    plt.ylabel('MSE no treino')
    plt.title('Erro de treinamento ao longo das épocas')
    plt.tight_layout()
    plt.savefig(saida / 'erro_v0_2_0.png')
    plt.close()
    print('Gráficos atualizados em resultados/')

    return {
        'modelo': modelo,
        'treino_x': treino_x,
        'teste_x': teste_x,
        'mse_treino': mse_treino,
        'mse_teste': mse_teste,
        'mae_treino': mae_treino,
        'mae_teste': mae_teste,
    }


if __name__ == '__main__':
    executar()
