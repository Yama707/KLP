import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# --- SYSTEM PARAMETERS (The Physics of the World) ---
NUM_NODES = 300
STEPS = 120
SHOCK_STEP = 60
SHOCK_SEVERITY = 0.5   # 50% cut in resources
COST_OF_LIVING = 1.0   # Each node needs 1.0 unit per turn to survive
SURVIVAL_THRESHOLD = 5.0 # The "Need" target (Universal Basal Threshold)

def run_simulation(mode="Control"):
    # Create an identical network for both runs
    # Barabási-Albert model simulates the real-world 'hub and spoke' economy
    np.random.seed(42) 
    G = nx.barabasi_albert_graph(NUM_NODES, 3)
    
    # Calculate PageRank (Merit) once at the start
    centrality = nx.pagerank(G)
    
    for n in G.nodes():
        # Everyone starts with a small cushion of 10 units
        G.nodes[n]['wealth'] = 10.0
        G.nodes[n]['merit'] = centrality[n] * 1000 # Normalized centrality
        G.nodes[n]['active'] = True

    history = []
    
    # Base liquidity needed for 100% survival is (NUM_NODES * COST_OF_LIVING)
    equilibrium_liquidity = NUM_NODES * COST_OF_LIVING

    for t in range(STEPS):
        # Apply the Shock
        if t < SHOCK_STEP:
            total_inflow = equilibrium_liquidity
        else:
            total_inflow = equilibrium_liquidity * (1 - SHOCK_SEVERITY)

        # Identify who is still "alive"
        active_nodes = [n for n in G.nodes() if G.nodes[n]['active']]
        if not active_nodes:
            history.append(0)
            continue

        # --- DISTRIBUTION LOGIC ---
        weights = []
        for n in active_nodes:
            if mode == "Control":
                # TRADITIONAL: Liquidity flows toward existing wealth (Collateral)
                # We add a tiny epsilon (1e-6) so 0-wealth nodes have a 0% chance
                w = max(G.nodes[n]['wealth'], 1e-6)
            else:
                # KLP PROTOCOL: Resonance = (Merit * 0.5) + (Need * 0.5)
                merit = G.nodes[n]['merit']
                need = max(0, SURVIVAL_THRESHOLD - G.nodes[n]['wealth'])
                w = (merit * 0.5) + (need * 0.5)
            weights.append(w)

        # Convert weights to probabilities
        weights = np.array(weights)
        if weights.sum() > 0:
            probs = weights / weights.sum()
            # Distribute the inflow among active nodes
            amounts = np.random.multinomial(int(total_inflow), probs)
            for i, n in enumerate(active_nodes):
                G.nodes[n]['wealth'] += amounts[i]

        # --- ENTROPY (Cost of Living) ---
        for n in active_nodes:
            G.nodes[n]['wealth'] -= COST_OF_LIVING
            if G.nodes[n]['wealth'] <= 0:
                G.nodes[n]['active'] = False

        # Record survival percentage
        history.append(len(active_nodes) / NUM_NODES)

    return history

# --- RUN & COMPARE ---
print("Running Fair Control (Wealth-Based)...")
control_history = run_simulation(mode="Control")

print("Running Fair Experimental (KLP Protocol)...")
klp_history = run_simulation(mode="Experimental")

# --- PLOTTING ---
plt.figure(figsize=(12, 6))
plt.plot(control_history, label="Control: Wealth-Based Distribution", color='#e74c3c', lw=2)
plt.plot(klp_history, label="Experimental: KLP Constitutional Protocol", color='#3498db', lw=3)
plt.axvline(x=SHOCK_STEP, color='#2c3e50', linestyle='--', label="Systemic Supply Shock")

plt.title("Systemic Resilience Test: Control vs. KLP", fontsize=14)
plt.xlabel("Time Steps (Economic Cycles)", fontsize=12)
plt.ylabel("Survival Rate (% of Nodes Active)", fontsize=12)
plt.ylim(0, 1.1)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
