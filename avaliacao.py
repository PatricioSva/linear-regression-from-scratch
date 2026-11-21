"""Rotinas didáticas de separação e avaliação, sem bibliotecas de ML."""


def separar_treino_teste(entradas, saidas, indices_teste):
    """Reserva índices fixos de teste, preservando a ordem dos exemplos."""
    if len(entradas) != len(saidas) or len(entradas) < 2:
        raise ValueError('Forneça pelo menos dois pares de entrada e saída')
    indices = list(indices_teste)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError('Informe índices de teste únicos e não vazios')
    if any(not isinstance(i, int) or i < 0 or i >= len(entradas) for i in indices):
        raise ValueError('Índice de teste inválido')
    if len(indices) == len(entradas):
        raise ValueError('É necessário preservar exemplos para treinamento')

    indices = set(indices)
    treino_x, treino_y, teste_x, teste_y = [], [], [], []
    for i, (x, y) in enumerate(zip(entradas, saidas)):
        if i in indices:
            teste_x.append(x)
            teste_y.append(y)
        else:
            treino_x.append(x)
            treino_y.append(y)
    return treino_x, treino_y, teste_x, teste_y


def erro_quadratico_medio(reais, previstos):
    """MSE: média dos quadrados das diferenças."""
    if len(reais) != len(previstos) or not reais:
        raise ValueError('Listas de mesmo tamanho e não vazias são obrigatórias')
    return sum((real - previsto) ** 2 for real, previsto in zip(reais, previstos)) / len(reais)


def erro_absoluto_medio(reais, previstos):
    """MAE: média dos valores absolutos das diferenças."""
    if len(reais) != len(previstos) or not reais:
        raise ValueError('Listas de mesmo tamanho e não vazias são obrigatórias')
    return sum(abs(real - previsto) for real, previsto in zip(reais, previstos)) / len(reais)
