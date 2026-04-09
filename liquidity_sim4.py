import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# --- 2008 HISTORICAL PARAMETERS ---
NUM_NODES = 300
STEPS = 200
SHOCK_START = 50
SHOCK_END = 100 # The shock IS temporary (Historical Reality)
SHOCK_SEVERITY = 0.7 
BASE_METABOLISM = 1.2

def run_2008_sim(mode="Bailout"):
    np.random.seed(42)
    G = nx.barabasi_albert_graph(NUM_NODES, 3)
    centrality = nx.pagerank(G)
    
    for n in G.nodes():
        # Banks/Hubs start wealthy, others start lean
        G.nodes[n]['wealth'] = 50.0 if G.degree(n) > 10 else 10.0
        G.nodes[n]['merit'] = centrality[n] * 1000
        G.nodes[n]['active'] = True

    history = []
    
    for t in range(STEPS):
        # Normal Inflow vs. Crunch
        inflow = (NUM_NODES * BASE_METABOLISM)
        if SHOCK_START <= t <= SHOCK_END:
            inflow *= (1 - SHOCK_SEVERITY)

        active_nodes = [n for n in G.nodes() if G.nodes[n]['active']]
        if not active_nodes:
            history.append(0); continue

        # --- THE CORE DIFFERENCE ---
        weights = []
        for n in active_nodes:
            if mode == "Bailout":
                # Save the "Too Big To Fail" (Highest Wealth/Size)
                weights.append(max(G.nodes[n]['wealth'], 1e-6))
            else:
                # KLP: Protect the Flow (Merit + Need)
                need = max(0, 5.0 - G.nodes[n]['wealth'])
                weights.append((G.nodes[n]['merit'] * 0.8) + (need * 0.2))

        weights = np.array(weights)
        if weights.sum() > 0:
            probs = weights / weights.sum()
            distribution = np.random.multinomial(int(inflow), probs)
            for i, n in enumerate(active_nodes):
                G.nodes[n]['wealth'] += distribution[i]

        # Metabolism
        for n in active_nodes:
            G.nodes[n]['wealth'] -= BASE_METABOLISM
            if G.nodes[n]['wealth'] <= 0:
                G.nodes[n]['active'] = False

        history.append(len(active_nodes) / NUM_NODES)

    return history

# --- RUN SIMULATION ---
print("Simulating 2008 'Too Big to Fail' Bailout...")
bailout_res = run_2008_sim(mode="Bailout")

print("Simulating 2008 KLP Protocol...")
klp_res = run_2008_sim(mode="KLP")

# --- PLOTTING ---
plt.figure(figsize=(12, 6))
plt.fill_between(range(SHOCK_START, SHOCK_END), 0, 1.1, color='gray', alpha=0.2, label="Historical Credit Crunch")
plt.plot(bailout_res, label="2008 'Too Big to Fail' Logic", color='#e74c3c', lw=2)
plt.plot(klp_res, label="KLP Protocol Logic", color='#3498db', lw=3)

plt.title("Historical Backtest: 2008 Credit Crunch (Bailout vs. KLP)", fontsize=14)
plt.xlabel("Months (Time Steps)", fontsize=12)
plt.ylabel("System Connectivity (Active Nodes)", fontsize=12)
plt.legend()
plt.grid(alpha=0.2)
plt.show()
