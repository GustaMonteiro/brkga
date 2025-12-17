import pandas as pd
import numpy as np

import random

def calculate_fitness(solution_vector: list[int], df: pd.DataFrame, tpm_limit: float) -> float:
    """
    solution_vector: binary [0, 1, 0...]
    Returns the total cost (penalized if exceeds the limit).
    """
    tpm_usage = 0
    total_cost = 0

    for i, choice in enumerate(solution_vector):
        task = df.iloc[i]

        if choice == 1: # TPM
            tpm_usage += task['tpm_cost_ms']
            total_cost += task['tpm_cost_ms'] # Cost is just the time
        else: # CPU
            # Cost = CPU Time + Security Penalty
            total_cost += task['cpu_cost_ms'] + task['security_priority']

    # INFEASIBILITY PENALTY (So BRKGA learns not to exceed)
    # If TPM limit is exceeded, we apply an infinite or very high cost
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
        self.population = np.random.rand(self.pop_size, self.n) # Random keys

    def decode(self, chromosome: np.ndarray) -> list[int]:
        """
        INTELLIGENT DECODER FOR KNAPSACK:
        The chromosome defines the insertion PRIORITY.
        """
        # Create list of tuples (gene_value, task_index)
        priority_list: list[tuple[float, int]] = []
        for i, gene_val in enumerate(chromosome):
            priority_list.append((gene_val, i))

        # Sort: larger genes indicate higher priority to enter TPM
        priority_list.sort(key=lambda x: x[0], reverse=True)

        solution = [0] * self.n
        current_usage = 0

        for _, original_idx in priority_list:
            task_weight = self.df.iloc[original_idx]['tpm_cost_ms']

            # Decoder Heuristic: Try to place in TPM if it fits
            if current_usage + task_weight <= self.tpm_limit:

                # Extra check: Is it mathematically worth it?
                # (Optional, but helps the decoder converge faster)
                cost_cpu = self.df.iloc[original_idx]['cpu_cost_ms'] + self.df.iloc[original_idx]['security_priority']
                cost_tpm = task_weight

                if cost_cpu > cost_tpm: # Only place if TPM is cost-effective
                    solution[original_idx] = 1
                    current_usage += task_weight

        return solution

    def evolve(self) -> tuple[list[int], float, list[dict[str, float]]]:
        elite_size = int(self.pop_size * 0.2)
        mutant_size = int(self.pop_size * 0.1)

        scored_pop: list[tuple[float, np.ndarray]] = []
        history: list[dict[str, float]] = []

        for g in range(self.num_gens):
            scored_pop = []
            for chrom in self.population:
                sol = self.decode(chrom)
                fit = calculate_fitness(sol, self.df, self.tpm_limit)
                scored_pop.append((fit, chrom))

            scored_pop.sort(key=lambda x: x[0])

            # Track convergence history
            best_fitness = scored_pop[0][0]
            avg_fitness = np.mean([x[0] for x in scored_pop if x[0] != float('inf')])
            history.append({
                "generation": g,
                "best_fitness": best_fitness,
                "avg_fitness": avg_fitness # type: ignore
            })

            if g % 10 == 0:
                print(f"Gen {g}: Best Cost = {scored_pop[0][0]:.2f}")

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
        return self.decode(best_chrom), scored_pop[0][0], history