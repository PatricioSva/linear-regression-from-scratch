# Projeto 001 | Como uma máquina aprende?

**Versão 0.2.0 (21/11/2026)**. Regressão linear implementada em Python puro com gradiente descendente. Nesta versão, o treinamento utiliza **5 exemplos** e a avaliação utiliza **2 exemplos reservados**, que não participam do ajuste dos parâmetros.

> **Importante:** os sete pares de horas/notas são **inteiramente fictícios**. Este projeto é didático e não permite concluir nada sobre notas reais, nem comprova generalização. O conjunto de teste é extremamente pequeno e foi selecionado por índices fixos.

## O que foi desenvolvido

- Regressão linear `y = peso * x + vies`, com gradiente descendente em lote (sem `scikit-learn`).
- Separação reproduzível entre treinamento (horas 1, 2, 4, 5 e 7) e teste (horas 3 e 6).
- Comparação de duas métricas: **MSE** (erro quadrático médio) e **MAE** (erro absoluto médio), calculadas separadamente no treino e no teste.
- Gráficos que distinguem pontos de treino e de teste e mostram a curva do MSE de treinamento.
- Nove testes automatizados (incluindo um teste de ausência de vazamento do conjunto de teste para o treinamento).

## Organização

```text
main.py                     # Executa o experimento e gera gráficos
modelo.py                   # Regressão linear e gradiente descendente
avaliacao.py                # Separação dos dados, MSE e MAE
tests/test_modelo.py        # Testes do modelo
tests/test_avaliacao.py      # Testes de métricas e separação
resultados/avaliacao_v0_2_0.md  # Resultado de referência
REGISTRO.md                 # Estado, decisões e próximos passos
```

## Como executar (Linux Mint, dentro da pasta do projeto)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

O programa cria `resultados/previsoes_v0_2_0.png` e `resultados/erro_v0_2_0.png`. As imagens `previsoes.png` e `erro.png` do repositório são registros da versão 0.1.0.

## Resultados de referência da versão 0.2.0

| Métrica | Treino (5 observações) | Teste (2 observações) |
|---|---:|---:|
| MSE | 1,9649 | 3,5650 |
| MAE | 1,1228 | 1,8684 |

Esses valores foram obtidos em execução local com Python e Matplotlib. Não compare diretamente com o MSE da v0.1.0 como se fosse o mesmo experimento, porque a seleção dos exemplos de treino mudou.

A previsão para 8 horas é uma **extrapolação** (fora do conjunto observado) e **não deve ser usada para decisões reais**.

## Próximos passos

1. Reproduzir os resultados no computador do estudante e conferir os gráficos.
2. Alterar os índices reservados para teste e comparar as métricas.
3. Trabalhar com um conjunto maior de dados e uma avaliação mais representativa.

## Transparência

Código inicial e atualização 0.2.0 desenvolvidos com assistência de IA. Execuções, compreensão, modificações e validações do estudante serão documentadas progressivamente. A existência de testes automatizados não equivale ao domínio independente da implementação.
