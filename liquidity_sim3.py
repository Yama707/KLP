import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# --- EVOLUTIONARY PARAMETERS ---
NUM_NODES = 300
STEPS = 150
SHOCK_STEP = 75
SHOCK_SEVERITY = 0.6
COST_OF_LIVING = 1.2
BASAL_THRESHOLD = 5.0
MERIT_DECAY = 0.05  # 5% loss of reputation per turn if idle
UTILITY_SPOOL = 0.5  # How much "Need" a node can fix for neighbors per turn

def run_simulation(mode="Control"):
    np.random.seed(42)
    G = nx.barabasi_albert_graph(NUM_NODES, 3)
    
    # Initial State
    for n in G.nodes():
        G.nodes[n]['wealth'] = 15.0
        G.nodes[n]['merit'] = 1.0  # Everyone starts with base potential
        G.nodes[n]['active'] = True

    history = []
    
    for t in range(STEPS):
        # 1. Energy Inflow
        inflow = (NUM_NODES * COST_OF_LIVING)
        if t >= SHOCK_STEP:
            inflow *= (1 - SHOCK_SEVERITY)

        active_nodes = [n for n in G.nodes() if G.nodes[n]['active']]
        if not active_nodes:
            history.append(0); continue

        # 2. Distribution Phase
        weights = []
        for n in active_nodes:
            if mode == "Control":
                weights.append(max(G.nodes[n]['wealth'], 1e-6))
            else:
                # KLP uses the evolved Merit and current Need
                need = max(0, BASAL_THRESHOLD - G.nodes[n]['wealth'])
                weights.append((G.nodes[n]['merit'] * 0.7) + (need * 0.3))

        weights = np.array(weights)
        if weights.sum() > 0:
            probs = weights / weights.sum()
            distribution = np.random.multinomial(int(inflow), probs)
            for i, n in enumerate(active_nodes):
                G.nodes[n]['wealth'] += distribution[i]

        # 3. Utility & Merit Evolution (The Kinetic Layer)
        for n in active_nodes:
            # Merit Decays naturally
            G.nodes[n]['merit'] *= (1 - MERIT_DECAY)
            
            # Node 'Works' to help neighbors
            neighbors = list(G.neighbors(n))
            for nb in neighbors:
                if G.nodes[nb]['active']:
                    # If neighbor is in 'Need', node n provides Utility
                    neighbor_need = max(0, BASAL_THRESHOLD - G.nodes[nb]['wealth'])
                    contribution = min(UTILITY_SPOOL, neighbor_need)
                    
                    # Reward the node with Merit for helping
                    G.nodes[n]['merit'] += contribution * 0.2

        # 4. Entropy (Survival Check)
        for n in active_nodes:
            G.nodes[n]['wealth'] -= COST_OF_LIVING
            if G.nodes[n]['wealth'] <= 0:
                G.nodes[n]['active'] = False

        history.append(len(active_nodes) / NUM_NODES)

    return history

# --- EXECUTION ---
print("Simulating Evolutionary Control...")
control = run_simulation(mode="Control")
print("Simulating Evolutionary KLP...")
klp = run_simulation(mode="Experimental")

plt.figure(figsize=(12, 6))
plt.plot(control, label="Control (Wealth-Centric)", color='#e74c3c')
plt.plot(klp, label="KLP (Utility-Merit-Need)", color='#3498db', lw=3)
plt.axvline(x=SHOCK_STEP, color='black', linestyle='--')
plt.title("Evolutionary Resilience: The Impact of Merit Decay & Utility")
plt.ylabel("System Connectivity (%)")
plt.legend()
plt.show()
