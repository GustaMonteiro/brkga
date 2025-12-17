# Alocação de Tarefas com Restrições de Segurança e Hardware (TPM vs CPU)

Este repositório contém a implementação de um trabalho prático para a disciplina de **Programação Matemática** (Mestrado Acadêmico). O projeto aborda um problema de otimização combinatória focado na alocação eficiente de tarefas computacionais, considerando restrições de hardware seguro (TPM) e penalidades de segurança.

## Descrição do Problema

O problema consiste em alocar um conjunto de tarefas que precisam ser processadas. Para cada tarefa, existem duas opções de processamento:

1.  **Chip TPM (Trusted Platform Module):**
    -   É um ambiente seguro, mas possui recursos limitados.
    -   Possui um custo de tempo de execução ($T_i$).
    -   O TPM tem uma capacidade máxima de processamento (limite de tempo total disponível).

2.  **CPU (Processador Padrão):**
    -   É um ambiente menos seguro para certas tarefas críticas.
    -   Possui um custo de tempo de execução ($C_i$).
    -   Se uma tarefa for alocada na CPU, incorre-se em uma **penalidade de segurança** ($P_i$).

**Objetivo:** Minimizar o custo total, que é a soma dos tempos de execução (no TPM ou CPU) mais as penalidades de segurança (apenas para tarefas na CPU), respeitando a capacidade máxima do TPM.

Este problema é modelado como uma variação do **Problema da Mochila Binária (Binary Knapsack Problem)**.

---

## Modelagem Matemática

Seja $n$ o número de tarefas. Definimos a variável de decisão binária $x_i$ para cada tarefa $i$:

$$
x_i = \begin{cases} 
1 & \text{se a tarefa } i \text{ é alocada no TPM} \\
0 & \text{se a tarefa } i \text{ é alocada na CPU}
\end{cases}
$$

**Parâmetros:**
*   $T_i$: Custo de tempo no TPM para a tarefa $i$.
*   $C_i$: Custo de tempo na CPU para a tarefa $i$.
*   $P_i$: Penalidade de segurança para a tarefa $i$.
*   $L$: Capacidade total do TPM (limite de tempo).

**Função Objetivo (Minimização de Custo):**

$$
\text{Minimizar } Z = \sum_{i=1}^{n} \left[ x_i \cdot T_i + (1 - x_i) \cdot (C_i + P_i) \right]
$$

**Sujeito a:**

$$
\sum_{i=1}^{n} x_i \cdot T_i \le L
$$

$$
x_i \in \{0, 1\}, \quad \forall i = 1, \dots, n
$$

### Equivalência com o Problema da Mochila

Podemos reescrever a função objetivo para evidenciar a estrutura de maximização de "lucro" (economia):

$$
Z = \sum_{i=1}^{n} (C_i + P_i) - \sum_{i=1}^{n} x_i \cdot \underbrace{(C_i + P_i - T_i)}_{\text{Lucro}_i}
$$

Minimizar o custo total $Z$ é equivalente a **maximizar** a soma dos "lucros" das tarefas escolhidas para o TPM, onde o lucro é a economia gerada ao não pagar o custo da CPU e a penalidade.

---

## Algoritmos Implementados

### 1. Algoritmo Guloso (Baseline)

O algoritmo guloso (`greedy_solver.py`) serve como base de comparação. Ele utiliza uma heurística clássica da mochila baseada na razão custo-benefício.

1.  Calcula-se o **Lucro** de mover a tarefa para o TPM: $\text{Lucro}_i = (C_i + P_i) - T_i$.
2.  Calcula-se a **Razão (Densidade)**: $R_i = \frac{\text{Lucro}_i}{T_i}$ (Lucro por unidade de tempo consumida no TPM).
3.  As tarefas são ordenadas de forma decrescente por $R_i$.
4.  O algoritmo itera sobre a lista ordenada e insere a tarefa no TPM se:
    -   Houver capacidade disponível.
    -   O lucro for positivo (vale a pena mover para o TPM).

### 2. BRKGA (Biased Random-Key Genetic Algorithm)

O BRKGA (`brkga.py`) é uma meta-heurística evolutiva eficiente para problemas combinatórios.

*   **Cromossomo:** Um vetor de números reais (chaves aleatórias) no intervalo $[0, 1]$, onde cada gene corresponde a uma tarefa.
*   **Decodificador (Decoder):** Transforma o cromossomo em uma solução válida.
    1.  As chaves aleatórias são usadas como **prioridades**.
    2.  As tarefas são ordenadas de acordo com suas chaves (do maior para o menor).
    3.  O decodificador percorre as tarefas nessa ordem de prioridade e tenta inseri-las no TPM, respeitando a capacidade e verificando se a inserção reduz o custo total.
*   **Evolução:** O algoritmo mantém uma população de soluções e evolui através de gerações, utilizando elitismo e cruzamento enviesado (biased crossover) para gerar novos indivíduos.

---

## Estrutura do Projeto

```
.
├── requirements.txt          # Dependências do projeto
├── jupyter/
│   └── programacao-matematica-brkga.ipynb  # Notebook para análise e testes
└── src/
    ├── brkga.py              # Implementação da classe BRKGA
    ├── dataset_generators.py # Geradores de instâncias (Normal e Adversarial)
    ├── greedy_solver.py      # Implementação do algoritmo Guloso
    ├── main.py               # Script principal de execução e comparação
    ├── tasks_adversarial.csv # Dataset gerado (cenário adversarial)
    └── tasks_constrained.csv # Dataset gerado (cenário padrão)
```

## Como Executar

1.  **Instale as dependências:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Execute o script principal:**
    ```bash
    python src/main.py
    ```

O script `main.py` irá:
1.  Gerar dois tipos de datasets (um balanceado e um adversarial projetado para enganar o guloso).
2.  Executar o Algoritmo Guloso.
3.  Executar o BRKGA.
4.  Comparar os custos e exibir o ganho do BRKGA sobre o Guloso.
5.  Plotar gráficos de convergência do BRKGA.
