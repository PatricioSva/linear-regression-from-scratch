# Registro técnico | Projeto 001

- **Objetivo:** entender previsão linear, erro, otimização e avaliação de Machine Learning por experimentos concretos.
- **Versão atual preparada:** 0.2.0 (21/11/2026).
- **Publicação anterior:** 0.1.0 (14/11/2026), GitHub `PatricioSva/regressao-linear-do-zero`.
- **Arquivos principais:** `main.py`, `modelo.py`, `avaliacao.py`, `requirements.txt`, `tests/test_modelo.py`, `tests/test_avaliacao.py`, `README.md`, `.gitignore`.
- **Funcionalidades concluídas:** previsão linear, gradiente descendente em lote, gráfico de convergência, separação de treino/teste, MSE/MAE para os dois conjuntos, gráfico com pontos distinguidos.
- **Testes executados neste ambiente:** `python -m unittest discover -s tests -v`: 9/9 aprovados. `python main.py`: executado; resultados em `resultados/avaliacao_v0_2_0.md`; gráficos gerados neste ambiente. **Execução da v0.2.0 no Linux Mint do estudante ainda precisa ser confirmada.**
- **Decisões técnicas:** modelo matemático em Python padrão; Matplotlib só para gráficos; dados simulados; índices 2 e 5 fixos para teste; sem treinamento com exemplos reservados; nenhum `scikit-learn`.
- **Conhecimentos a consolidar:** o papel de treino/teste; por que separar antes de treinar; interpretação de MSE/MAE; gradientes, derivadas, atualização de peso/viés; limites da amostra.
- **Limitações:** só 7 observações sintéticas e 2 de teste; desempenho não generalizável; seleção não aleatória; ausência de dados reais e de validação cruzada; extrapolações não confiáveis; sensibilidade da taxa de aprendizado.
- **Problemas encontrados e resolvidos:** o primeiro teste da nova suíte não importava `RegressaoLinear`; importação corrigida, 9 testes aprovados.
- **Próxima etapa:** sincronizar a versão com o Linux Mint; confirmar testes e gráficos; realizar alteração independente de índices de teste; registrar comparação em commit posterior.
- **Autoria e transparência:** implementação criada com assistência de IA, aprofundamento e alterações independentes em progresso.
