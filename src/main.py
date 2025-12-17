import numpy as np
import random
import matplotlib.pyplot as plt

from dataset_generators import generate_dataset_constrained, generate_adversarial_dataset
from brkga import BRKGA_Knapsack, calculate_fitness
from greedy_solver import solve_greedy_knapsack

def plot_convergence(history: list[dict[str, float]], title: str = "BRKGA Convergence"):
    """
    Plot the convergence of best fitness and average fitness across generations.
    """
    gens = [h["generation"] for h in history]
    best = [h["best_fitness"] for h in history]
    avg = [h["avg_fitness"] for h in history]

    plt.figure(figsize=(10, 5)) # type: ignore
    plt.plot(gens, best, marker='.', label='Best Fitness', linewidth=2) # type: ignore
    plt.plot(gens, avg, marker='.', label='Average Fitness', linewidth=2, alpha=0.7) # type: ignore
    plt.xlabel('Generation') # type: ignore
    plt.ylabel('Fitness (Cost)') # type: ignore
    plt.title(title) # type: ignore
    plt.grid(True, alpha=0.3) # type: ignore
    plt.legend() # type: ignore
    plt.tight_layout() # type: ignore
    plt.show() # type: ignore

def with_adversarial_dataset(num_tasks: int = 150, num_gens: int = 60, pop_size: int = 200, tpm_limit: float = 0.1):
    df, limit = generate_adversarial_dataset(num_tasks=num_tasks, tpm_limit=tpm_limit)

    print(f"\n--- Greedy (Knapsack Heuristic) ---")
    greedy_sol = solve_greedy_knapsack(df, limit)
    greedy_cost = calculate_fitness(greedy_sol, df, limit)
    tpm_used_g = df[np.array(greedy_sol) == 1]['tpm_cost_ms'].sum() # type: ignore
    print(f"Cost: {greedy_cost:.2f} | TPM Used: {tpm_used_g}/{limit}")

    print(f"\n--- BRKGA (Priority Decoder) ---")
    solver = BRKGA_Knapsack(df, limit, num_gens=num_gens, pop_size=pop_size)
    brkga_sol, brkga_cost, history = solver.evolve()
    tpm_used_b = df[np.array(brkga_sol) == 1]['tpm_cost_ms'].sum() # type: ignore
    print(f"Cost: {brkga_cost:.2f} | TPM Used: {tpm_used_b}/{limit}")

    print(f"BRKGA Advantage over Greedy: {greedy_cost - brkga_cost:.2f}")
    
    # Plot convergence
    plot_convergence(history, "BRKGA Convergence - Adversarial Dataset")

def with_constrained_dataset(num_tasks: int = 150, num_gens: int = 60, pop_size: int = 200, tpm_limit: float = 0.1):
    df, limit = generate_dataset_constrained(num_tasks=num_tasks, tpm_limit=tpm_limit)
    print(f"\n--- Greedy (Knapsack Heuristic) ---")
    greedy_sol = solve_greedy_knapsack(df, limit)
    greedy_cost = calculate_fitness(greedy_sol, df, limit)
    tpm_used_g = df[np.array(greedy_sol) == 1]['tpm_cost_ms'].sum() # type: ignore
    print(f"Cost: {greedy_cost:.2f} | TPM Used: {tpm_used_g}/{limit}")

    print(f"\n--- BRKGA (Priority Decoder) ---")
    solver = BRKGA_Knapsack(df, limit, num_gens=num_gens, pop_size=pop_size)
    brkga_sol, brkga_cost, history = solver.evolve()
    tpm_used_b = df[np.array(brkga_sol) == 1]['tpm_cost_ms'].sum() # type: ignore
    print(f"Cost: {brkga_cost:.2f} | TPM Used: {tpm_used_b}/{limit}")

    print(f"BRKGA Advantage over Greedy: {greedy_cost - brkga_cost:.2f}")
    
    # Plot convergence
    plot_convergence(history, "BRKGA Convergence - Constrained Dataset")


if __name__ == "__main__":
    np.random.seed(42)
    random.seed(42)

    num_tasks = 150
    num_gens = 60
    pop_size = 300

    with_adversarial_dataset(num_tasks=num_tasks, num_gens=num_gens, pop_size=pop_size, tpm_limit=0.1)
    print("\n\n============================\n\n")
    with_constrained_dataset(num_tasks=num_tasks, num_gens=num_gens, pop_size=pop_size, tpm_limit=0.2)
