import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
NUM_NODES = 200
STEPS = 100
SHOCK_STEP = 50
SHOCK_SEVERITY = 0.8  # 80% reduction
THRESHOLD = 5.0       # The "Need" line

def run_simulation(mode="Control"):
    # 1. Setup Network
    G = nx.barabasi_albert_graph(NUM_NODES, 3)
    for n in G.nodes():
        G.nodes[n]['wealth'] = np.random.pareto(2) + 5.0
        G.nodes[n]['merit'] = nx.pagerank(G)[n] * 100 
        G.nodes[n]['active'] = True

    history = []

    for t in range(STEPS):
        current_liquidity = 150.0
        if t >= SHOCK_STEP:
            current_liquidity *= (1 - SHOCK_SEVERITY)

        nodes_list = [n for n in G.nodes() if G.nodes[n]['active']]
        
        # If the whole network dies, record 0 and move on
        if not nodes_list:
            history.append(0)
            continue

        if mode == "Control":
            # Traditional: Money follows existing Wealth
            weights = np.array([G.nodes[n]['wealth'] for n in nodes_list])
        else:
            # Constitutional: Money follows Resonance (Merit + Need)
            weights = []
            for n in nodes_list:
                need = max(0, THRESHOLD - G.nodes[n]['wealth'])
                merit = G.nodes[n]['merit']
                resonance = (merit * 0.7) + (need * 0.3)
                weights.append(resonance)
            weights = np.array(weights)

        # --- THE FIX: Ensure weights are non-negative and sum > 0 ---
        weights = np.maximum(weights, 0) # Clip negative values to 0
        weight_sum = weights.sum()

        if weight_sum > 0:
            prob = weights / weight_sum
            # Distribute liquidity
            distribution = np.random.multinomial(int(current_liquidity), prob)
            for i, n in enumerate(nodes_list):
                G.nodes[n]['wealth'] += distribution[i]
        
        # Entropy: Living costs apply to everyone
        for n in list(G.nodes()):
            if G.nodes[n]['active']:
                G.nodes[n]['wealth'] -= 2.0 # Cost of operation
                if G.nodes[n]['wealth'] <= 0:
                    G.nodes[n]['active'] = False

        active_count = sum(1 for n in G.nodes if G.nodes[n]['active'])
        history.append(active_count / NUM_NODES)

    return history

# --- EXECUTION ---
print("Simulating Control Group...")
control_res = run_simulation(mode="Control")

print("Simulating KLP Protocol...")
exp_res = run_simulation(mode="Experimental")

plt.figure(figsize=(10, 6))
plt.plot(control_res, label="Traditional System", color='red', alpha=0.7)
plt.plot(exp_res, label="KLP Protocol (Constitutional)", color='blue', linewidth=2)
plt.axvline(x=SHOCK_STEP, color='black', linestyle='--', label="Supply Shock")
plt.ylim(0, 1.05)
plt.title("Systemic Resilience: Active Node Ratio")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()
