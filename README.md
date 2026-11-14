# Projeto 001: Como uma máquina aprende?

Regressão linear implementada do zero em Python, com gradiente descendente e erro quadrático médio. Os dados de estudo/notas são **simulados** e não sustentam inferências reais sobre desempenho escolar.

## Arquivos
- `modelo.py`: modelo e treinamento.
- `main.py`: exemplo executável e gráficos.
- `tests/test_modelo.py`: testes automatizados.
- `requirements.txt`: dependência para gráficos.
- `REGISTRO.md`: acompanhamento do projeto.

## Executar (Linux Mint)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

As imagens geradas ficam em `resultados/`. O modelo usa apenas Python padrão; Matplotlib é necessário para os gráficos.

## Limitações
A avaliação atual mede o erro nos mesmos dados usados para treinamento. Ainda não há conjunto de teste separado nem validação com dados reais. Previsões fora do intervalo observado são extrapolações.

## Transparência
Implementação inicial desenvolvida com assistência de IA; compreensão, alterações e validação pelo estudante serão registradas progressivamente.
