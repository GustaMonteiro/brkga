import pandas as pd
import numpy as np

import random

def calculate_fitness(solution_vector: list[int], df: pd.DataFrame, tpm_limit: float) -> float:
    """
    solution_vector: binário [0, 1, 0...]
    Retorna o custo total (penalizado se estourar o limite).
    """
    tpm_usage = 0
    total_cost = 0

    for i, choice in enumerate(solution_vector):
        task = df.iloc[i]

        if choice == 1: # TPM
            tpm_usage += task['tpm_cost_ms']
            total_cost += task['tpm_cost_ms'] # Custo é só o tempo
        else: # CPU
            # Custo = Tempo CPU + Penalidade Segurança
            total_cost += task['cpu_cost_ms'] + task['security_priority']

    # PENALIDADE DE INVIABILIDADE (Para o BRKGA aprender a não estourar)
    # Se estourar o limite do TPM, aplicamos um custo infinito ou muito alto
    if tpm_usage > tpm_limit:
        return float('inf')

    return total_cost

class BRKGA_Knapsack:
    def __init__(self, df: pd.DataFrame, tpm_limit: float, num_gens: int = 50, pop_size: int = 100):
        self.df = df
        self.tpm_limit = tpm_limit
        self.n = len(df)
        self.pop_size = pop_size
        self.num_gens = num_gens
        self.population = np.random.rand(self.pop_size, self.n) # Chaves aleatórias

    def decode(self, chromosome: np.ndarray) -> list[int]:
        """
        DECODER INTELIGENTE PARA MOCHILA:
        O cromossomo define a PRIORIDADE de inserção.
        Não usamos 0.5 como corte. Usamos a ordem dos valores.
        """
        # Cria lista de tuplas (valor_gene, indice_tarefa)
        priority_list: list[tuple[float, int]] = []
        for i, gene_val in enumerate(chromosome):
            priority_list.append((gene_val, i))

        # Ordena: genes maiores indicam maior prioridade para entrar no TPM
        priority_list.sort(key=lambda x: x[0], reverse=True)

        solution = [0] * self.n
        current_usage = 0

        for _, original_idx in priority_list:
            task_weight = self.df.iloc[original_idx]['tpm_cost_ms']

            # Heurística do Decoder: Tenta colocar no TPM se couber
            if current_usage + task_weight <= self.tpm_limit:

                # Verificação extra: Vale a pena matematicamente?
                # (Opcional, mas ajuda o decoder a convergir mais rápido)
                cost_cpu = self.df.iloc[original_idx]['cpu_cost_ms'] + self.df.iloc[original_idx]['security_priority']
                cost_tpm = task_weight

                if cost_cpu > cost_tpm: # Só coloca se o TPM for vantajoso em custo
                    solution[original_idx] = 1
                    current_usage += task_weight

        return solution

    def evolve(self) -> tuple[list[int], float]:
        elite_size = int(self.pop_size * 0.2)
        mutant_size = int(self.pop_size * 0.1)

        scored_pop: list[tuple[float, np.ndarray]] = []

        for g in range(self.num_gens):
            scored_pop = []
            for chrom in self.population:
                sol = self.decode(chrom)
                fit = calculate_fitness(sol, self.df, self.tpm_limit)
                scored_pop.append((fit, chrom))

            scored_pop.sort(key=lambda x: x[0])

            if g % 10 == 0:
                print(f"Gen {g}: Melhor Custo = {scored_pop[0][0]:.2f}")

            elites = [x[1] for x in scored_pop[:elite_size]]
            mutants = np.random.rand(mutant_size, self.n)

            offspring: list[np.ndarray] = []
            non_elites = [x[1] for x in scored_pop[elite_size:]]

            while len(offspring) < (self.pop_size - elite_size - mutant_size):
                pA = random.choice(elites)
                pB = random.choice(non_elites)
                child = [pA[i] if random.random() > 0.3 else pB[i] for i in range(self.n)]
                offspring.append(np.array(child))

            self.population = np.vstack((elites, offspring, mutants))

        best_chrom = scored_pop[0][1]
        return self.decode(best_chrom), scored_pop[0][0]