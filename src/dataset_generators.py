import pandas as pd
import numpy as np

def generate_dataset_constrained(num_tasks: int = 20, filename: str = 'tasks_constrained.csv', tpm_limit: float = 0.2) -> tuple[pd.DataFrame, int]:
    print("Generating dataset with more balanced tasks...")

    data: dict[str, np.ndarray | range] = {
        'id': range(1, num_tasks + 1),
        'tpm_cost_ms': np.random.randint(200, 1500, num_tasks),
        'cpu_cost_ms': np.random.randint(5, 50, num_tasks),
        'security_priority': np.random.randint(450, 2000, num_tasks)
    }

    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)

    total_tpm_demand = df['tpm_cost_ms'].sum()
    tpm_limit = int(total_tpm_demand * tpm_limit)

    print(f"Dataset generated. TPM Limit: {tpm_limit}ms (Total Demand: {total_tpm_demand}ms)")
    return df, tpm_limit

def generate_adversarial_dataset(num_tasks: int = 20, filename: str = 'tasks_adversarial.csv', tpm_limit: float = 0.2) -> tuple[pd.DataFrame, int]:
    print("Generating adversarial dataset...")

    # Divide into two groups: 20% "Traps" and 80% "Efficient"
    num_traps = int(num_tasks * 0.2)
    num_efficient = num_tasks - num_traps
    
    # --- Group A: Traps (High TPM Cost, High Priority) ---
    # Greedy will want to pick these due to high penalty value
    tpm_cost_traps = np.random.randint(1200, 1500, num_traps) 
    priority_traps = np.random.randint(1800, 2500, num_traps)
    
    # --- Group B: Efficient (Low TPM Cost, Medium Priority) ---
    # Greedy ignores these initially, but they have better density (value/weight)
    tpm_cost_efficient = np.random.randint(200, 400, num_efficient)
    priority_efficient = np.random.randint(500, 800, num_efficient)
    
    tpm_costs = np.concatenate([tpm_cost_traps, tpm_cost_efficient])
    priorities = np.concatenate([priority_traps, priority_efficient])
    
    # CPU cost is generally low and constant for both, or proportional
    cpu_costs = np.random.randint(60, 600, num_tasks)

    indices = np.arange(num_tasks)
    np.random.shuffle(indices)
    
    data: dict[str, np.ndarray] = {
        'id': indices + 1,
        'tpm_cost_ms': tpm_costs[indices],
        'cpu_cost_ms': cpu_costs[indices],
        'security_priority': priorities[indices]
    }
    
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)

    total_tpm_demand = df['tpm_cost_ms'].sum()
    tpm_limit = int(total_tpm_demand * tpm_limit)

    print(f"Dataset generated. TPM Limit: {tpm_limit}ms (Total Demand: {total_tpm_demand}ms)")
    return df, tpm_limit
