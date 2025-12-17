import numpy as np
import random

from dataset_generators import generate_dataset_constrained, generate_adversarial_dataset
from brkga import BRKGA_Knapsack, calculate_fitness
from greedy_solver import solve_greedy_knapsack

def with_adversarial_dataset(num_tasks: int = 150, num_gens: int = 60, pop_size: int = 200, tpm_limit: float = 0.1):
    df, limit = generate_adversarial_dataset(num_tasks=num_tasks, tpm_limit=tpm_limit)

    print(f"\n--- Guloso (Knapsack Heuristic) ---")
    greedy_sol = solve_greedy_knapsack(df, limit)
    greedy_cost = calculate_fitness(greedy_sol, df, limit)
    tpm_used_g = df[np.array(greedy_sol) == 1]['tpm_cost_ms'].sum() # type: ignore
    print(f"Custo: {greedy_cost:.2f} | TPM Usado: {tpm_used_g}/{limit}")

    print(f"\n--- BRKGA (Priority Decoder) ---")
    solver = BRKGA_Knapsack(df, limit, num_gens=num_gens, pop_size=pop_size)
    brkga_sol, brkga_cost = solver.evolve()
    tpm_used_b = df[np.array(brkga_sol) == 1]['tpm_cost_ms'].sum() # type: ignore
    print(f"Custo: {brkga_cost:.2f} | TPM Usado: {tpm_used_b}/{limit}")

    print(f"Vantagem BRKGA sobre Greedy: {greedy_cost - brkga_cost:.2f}")

def with_constrained_dataset(num_tasks: int = 150, num_gens: int = 60, pop_size: int = 200, tpm_limit: float = 0.1):
    df, limit = generate_dataset_constrained(num_tasks=num_tasks, tpm_limit=tpm_limit)
    print(f"\n--- Guloso (Knapsack Heuristic) ---")
    greedy_sol = solve_greedy_knapsack(df, limit)
    greedy_cost = calculate_fitness(greedy_sol, df, limit)
    tpm_used_g = df[np.array(greedy_sol) == 1]['tpm_cost_ms'].sum() # type: ignore
    print(f"Custo: {greedy_cost:.2f} | TPM Usado: {tpm_used_g}/{limit}")

    print(f"\n--- BRKGA (Priority Decoder) ---")
    solver = BRKGA_Knapsack(df, limit, num_gens=num_gens, pop_size=pop_size)
    brkga_sol, brkga_cost = solver.evolve()
    tpm_used_b = df[np.array(brkga_sol) == 1]['tpm_cost_ms'].sum() # type: ignore
    print(f"Custo: {brkga_cost:.2f} | TPM Usado: {tpm_used_b}/{limit}")

    print(f"Vantagem BRKGA sobre Greedy: {greedy_cost - brkga_cost:.2f}")


if __name__ == "__main__":
    np.random.seed(42)
    random.seed(42)

    num_tasks = 150
    num_gens = 60
    pop_size = 300

    with_adversarial_dataset(num_tasks=num_tasks, num_gens=num_gens, pop_size=pop_size, tpm_limit=0.1)
    print("\n\n============================\n\n")
    with_constrained_dataset(num_tasks=num_tasks, num_gens=num_gens, pop_size=pop_size, tpm_limit=0.2)
