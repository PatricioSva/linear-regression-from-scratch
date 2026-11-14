class RegressaoLinear:
    def __init__(self, taxa_aprendizado=0.01, epocas=3000):
        if taxa_aprendizado <= 0 or epocas < 1:
            raise ValueError('Taxa deve ser positiva e épocas >= 1')
        self.taxa_aprendizado = taxa_aprendizado
        self.epocas = epocas
        self.peso = 0.0
        self.vies = 0.0
        self.historico = []

    def prever(self, x):
        return self.peso * x + self.vies

    def treinar(self, entradas, saidas):
        if len(entradas) != len(saidas) or not entradas:
            raise ValueError('Entradas e saídas devem ter o mesmo tamanho não nulo')
        n = len(entradas)
        self.historico = []
        for _ in range(self.epocas):
            erros = [self.prever(x) - y for x, y in zip(entradas, saidas)]
            grad_peso = (2 / n) * sum(e * x for e, x in zip(erros, entradas))
            grad_vies = (2 / n) * sum(erros)
            self.peso -= self.taxa_aprendizado * grad_peso
            self.vies -= self.taxa_aprendizado * grad_vies
            mse = sum((self.prever(x) - y) ** 2 for x, y in zip(entradas, saidas)) / n
            self.historico.append(mse)
        return self
