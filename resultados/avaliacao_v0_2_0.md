# Experimento da versão 0.2.0 | 21/11/2026

## Configuração
- Dados fictícios: horas `[1,2,3,4,5,6,7]`; notas `[22,31,43,49,63,70,83]`.
- Treino: horas `[1,2,4,5,7]`; teste: horas `[3,6]` (índices 2 e 5).
- Modelo: regressão linear em Python puro; taxa de aprendizado `0.01`; `3000` épocas.

## Saída de referência (execução neste ambiente)
```text
Treinamento: 5 exemplos | Teste: 2 exemplos
Peso: 10.2456 | Viés: 10.6667
MSE treino: 1.9649 | MSE teste: 3.5650
MAE treino: 1.1228 | MAE teste: 1.8684
Previsão para 8 horas (extrapolação): 92.63
```

## Interpretação
O MSE e o MAE foram maiores nos dois exemplos de teste do que nos cinco exemplos utilizados para treinamento. Isso **não demonstra generalização**: é apenas uma ilustração do processo correto de reservar observações que não participam do ajuste.

Os PNGs da versão 0.2.0 são gerados por `python main.py` e usam nomes terminados em `_v0_2_0.png`. Os gráficos antigos permanecem como registros da v0.1.0.

## Verificações
- 9 testes automatizados executados e aprovados neste ambiente.
- Verificação no computador do estudante: pendente.
