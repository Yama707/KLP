import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# --- VILLAGE CONFIG ---
NUM_NODES = 50
STEPS = 100
SHOCK_STEP = 40
INTEREST_RATE = 0.05 # 5% debt penalty in Control
BASAL_THRESHOLD = 8.0

def run_village_sim(mode="Control"):
    np.random.seed(42)
    # A small-world network (everyone knows everyone)
    G = nx.watts_strogatz_graph(NUM_NODES, 4, 0.3)
    
    for n in G.nodes():
        G.nodes[n]['wealth'] = 20.0
        G.nodes[n]['active'] = True
        # Assign some nodes as "High Friction" (Inefficient Tech)
        G.nodes[n]['friction'] = 3.0 if n % 5 == 0 else 1.0
        # Calculate initial Merit (Centrality)
        G.nodes[n]['merit'] = nx.pagerank(G)[n] * 100

    history = []
    for t in range(STEPS):
        # 1. Total Village Income (e.g., Harvest/Exports)
        income = 80.0
        if t >= SHOCK_STEP: income *= 0.4 # 60% Drought Shock

        active_nodes = [n for n in G.nodes() if G.nodes[n]['active']]
        if not active_nodes: history.append(0); continue

        # 2. Distribution Logic
        weights = []
        for n in active_nodes:
            if mode == "Control":
                # Real-world complexity: Wealth-based + Hub Advantage
                # Wealthy nodes (Landowners) capture more income
                weights.append(max(G.nodes[n]['wealth'], 0.1))
            else:
                # KLP: R = (Merit + Need) / Friction
                need = max(0, BASAL_THRESHOLD - G.nodes[n]['wealth'])
                merit = G.nodes[n]['merit']
                omega = G.nodes[n]['friction']
                resonance = (merit * 0.6 + need * 0.4) / omega
                weights.append(resonance)

        weights = np.array(weights)
        if weights.sum() > 0:
            dist = np.random.multinomial(int(income), weights / weights.sum())
            for i, n in enumerate(active_nodes):
                G.nodes[n]['wealth'] += dist[i]

        # 3. The "Control" Debt Trap
        for n in active_nodes:
            if mode == "Control" and G.nodes[n]['wealth'] < 10:
                # Node takes 'Debt' to survive, pays interest next turn
                G.nodes[n]['wealth'] -= (G.nodes[n]['wealth'] * INTEREST_RATE)
            
            # Cost of Living
            G.nodes[n]['wealth'] -= 1.5
            if G.nodes[n]['wealth'] <= 0:
                G.nodes[n]['active'] = False

        history.append(len(active_nodes) / NUM_NODES)
    return history

# --- EXECUTION ---
control_v = run_village_sim("Control")
klp_v = run_village_sim("KLP")

plt.figure(figsize=(10, 5))
plt.plot(control_v, label="Control (Debt/Wealth Model)", color='#e74c3c')
plt.plot(klp_v, label="KLP (Resonance/Friction Model)", color='#3498db', lw=3)
plt.axvline(x=SHOCK_STEP, color='black', linestyle='--', label="Drought Shock")
plt.title("Village Economy: The Impact of Debt vs. Constitutional Flow")
plt.ylabel("Active Workforce (%)")
plt.legend()
plt.show()
