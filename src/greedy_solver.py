import pandas as pd
from typing import Any

def solve_greedy_knapsack(df: pd.DataFrame, tpm_limit: int):
    # 1. Calcular o "Lucro" de mover cada tarefa para o TPM
    # Lucro = (Custo_CPU_Total) - (Custo_TPM)
    # Se Lucro < 0, a tarefa é pior no TPM mesmo sem considerar o limite (TPM muito lento e prioridade baixa)

    tasks: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        cost_on_cpu = row['cpu_cost_ms'] + row['security_priority']
        cost_on_tpm = row['tpm_cost_ms']
        profit = cost_on_cpu - cost_on_tpm

        # Razão Lucro / Peso (Peso é o tempo gasto no TPM)
        ratio = profit / cost_on_tpm if cost_on_tpm > 0 else 0

        tasks.append({
            'original_index': idx,
            'profit': profit,
            'weight': cost_on_tpm,
            'ratio': ratio
        })

    # 2. Ordenar pelo melhor custo-benefício (Ratio decrescente)
    # Só consideramos tarefas onde o lucro é positivo
    tasks.sort(key=lambda x: x['ratio'], reverse=True)

    current_tpm_time = 0
    solution = [0] * len(df) # Começa tudo na CPU

    for t in tasks:
        if t['profit'] > 0: # Só vale a pena se tiver ganho real
            if current_tpm_time + t['weight'] <= tpm_limit:
                # Cabe na mochila (TPM)!
                solution[t['original_index']] = 1
                current_tpm_time += t['weight']

    return solution