import pandas as pd
from typing import Any

def solve_greedy_knapsack(df: pd.DataFrame, tpm_limit: int):
    # 1. Calculate the "Profit" of moving each task to TPM
    # Profit = (Total_CPU_Cost) - (TPM_Cost)
    # If Profit < 0, the task is worse on TPM even without considering the limit (TPM too slow and priority low)

    tasks: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        cost_on_cpu = row['cpu_cost_ms'] + row['security_priority']
        cost_on_tpm = row['tpm_cost_ms']
        profit = cost_on_cpu - cost_on_tpm

        # Profit / Weight Ratio (Weight is the time spent on TPM)
        ratio = profit / cost_on_tpm if cost_on_tpm > 0 else 0

        tasks.append({
            'original_index': idx,
            'profit': profit,
            'weight': cost_on_tpm,
            'ratio': ratio
        })

    # 2. Sort by best cost-benefit (Ratio descending)
    # Only consider tasks where profit is positive
    tasks.sort(key=lambda x: x['ratio'], reverse=True)

    current_tpm_time = 0
    solution = [0] * len(df) # Start everything on CPU

    for t in tasks:
        if t['profit'] > 0: # Only worthwhile if there's real gain
            if current_tpm_time + t['weight'] <= tpm_limit:
                # Fits in the knapsack (TPM)!
                solution[t['original_index']] = 1
                current_tpm_time += t['weight']

    return solution