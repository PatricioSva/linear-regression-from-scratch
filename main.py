from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from modelo import RegressaoLinear

# Dados artificiais, apenas para fins didáticos.
horas = [1, 2, 3, 4, 5, 6, 7]
notas = [22, 31, 43, 49, 63, 70, 83]

modelo = RegressaoLinear(taxa_aprendizado=0.01, epocas=3000)
modelo.treinar(horas, notas)

print(f'Peso aprendido: {modelo.peso:.4f}')
print(f'Viés aprendido: {modelo.vies:.4f}')
print(f'Erro quadrático médio inicial: {modelo.historico[0]:.4f}')
print(f'Erro quadrático médio final: {modelo.historico[-1]:.4f}')
print(f'Previsão para 8 horas: {modelo.prever(8):.2f}')

saida = Path('resultados')
saida.mkdir(exist_ok=True)

plt.figure()
plt.scatter(horas, notas, label='Dados observados')
plt.plot(horas, [modelo.prever(x) for x in horas], label='Modelo treinado')
plt.xlabel('Horas de estudo')
plt.ylabel('Nota')
plt.title('Regressão linear: dados e previsões')
plt.legend()
plt.tight_layout()
plt.savefig(saida / 'previsoes.png')
plt.close()

plt.figure()
plt.plot(range(1, len(modelo.historico) + 1), modelo.historico)
plt.xlabel('Época')
plt.ylabel('Erro quadrático médio')
plt.title('Evolução do erro durante o treinamento')
plt.tight_layout()
plt.savefig(saida / 'erro.png')
plt.close()
print('Gráficos salvos na pasta resultados/')
