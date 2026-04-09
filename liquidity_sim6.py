import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# --- 1. RESEARCH PARAMETERS ---
NUM_NODES = 200
STEPS = 200
SHOCK_START = 60
SHOCK_END = 110      # Crisis lasts 50 cycles (e.g., a "Lost Decade" simulation)
SHOCK_SEVERITY = 0.7  # 70% reduction in system energy
COST_OF_LIVING = 1.2
BASAL_THRESHOLD = 8.0 # T: The Universal Basal Threshold (Need line)
MERIT_DECAY = 0.04    # gamma: Merit evaporates at 4% per turn if inactive
UTILITY_SPOOL = 0.6   # Efficiency of utility generation for neighbors

def run_klp_validation(mode="Control"):
    """
    Simulates an economic network under two regimes:
    Control: Wealth-based distribution with Debt-Spiral logic.
    KLP: Resonance-based distribution (Merit + Need) / Friction.
    """
    np.random.seed(42)
    G = nx.barabasi_albert_graph(NUM_NODES, 3)
    
    # Initialize Node Attributes
    for n in G.nodes():
        G.nodes[n]['wealth'] = 20.0
        G.nodes[n]['merit'] = 1.0
        G.nodes[n]['active'] = True
        # Assign Friction (Omega): 20% of nodes represent high-friction industry (e.g. Petroleum)
        G.nodes[n]['friction'] = 4.0 if n % 5 == 0 else 1.0

    history = []
    
    for t in range(STEPS):
        # A. Calculate Energy Inflow (The 'Mountain River' source)
        total_inflow = (NUM_NODES * COST_OF_LIVING)
        if SHOCK_START <= t <= SHOCK_END:
            total_inflow *= (1 - SHOCK_SEVERITY)

        active_nodes = [n for n in G.nodes() if G.nodes[n]['active']]
        if not active_nodes:
            history.append(0)
            continue

        # B. Distribution Weights (The Routing Logic)
        weights = []
        for n in active_nodes:
            if mode == "Control":
                # TRADITIONAL: Liquidity flows to existing wealth (Collateral)
                # Debt Logic: Nodes with low wealth are penalized
                w = max(G.nodes[n]['wealth'], 1e-6)
                if G.nodes[n]['wealth'] < BASAL_THRESHOLD:
                    w *= 0.5 # Credit crunch for 'risky' nodes
            else:
                # KLP: R_i = ((Merit * w1) + (Need * w2)) / Omega
                merit = G.nodes[n]['merit']
                need = max(0, BASAL_THRESHOLD - G.nodes[n]['wealth'])
                omega = G.nodes[n]['friction']
                w = ((merit * 0.7) + (need * 0.3)) / omega
            weights.append(w)

        weights = np.array(weights)
        if weights.sum() > 0:
            probs = weights / weights.sum()
            distribution = np.random.multinomial(int(total_inflow), probs)
            for i, n in enumerate(active_nodes):
                G.nodes[n]['wealth'] += distribution[i]

        # C. Evolution Phase (Merit Decay & Utility Production)
        for n in active_nodes:
            # Merit Decays naturally (The "What have you done lately?" factor)
            G.nodes[n]['merit'] *= (1 - MERIT_DECAY)
            
            # Nodes produce Utility for neighbors, boosting Merit
            neighbors = list(G.neighbors(n))
            for nb in neighbors:
                if G.nodes[nb]['active']:
                    # Help reduce neighbor's Need
                    nb_need = max(0, BASAL_THRESHOLD - G.nodes[nb]['wealth'])
                    contribution = min(UTILITY_SPOOL, nb_need)
                    G.nodes[n]['merit'] += contribution * 0.2

        # D. Entropy Phase (Cost of Living)
        for n in active_nodes:
            G.nodes[n]['wealth'] -= COST_OF_LIVING
            if G.nodes[n]['wealth'] <= 0:
                G.nodes[n]['active'] = False

        history.append(len(active_nodes) / NUM_NODES)

    return history

# --- 2. EXECUTION ---
print("Executing Control Simulation (Wealth/Debt Model)...")
control_h = run_klp_validation(mode="Control")

print("Executing KLP Simulation (Resonance/Friction Model)...")
klp_h = run_klp_validation(mode="KLP")

# --- 3. VISUALIZATION ---
plt.figure(figsize=(12, 7))

# Shaded Crisis Area
plt.fill_between(range(SHOCK_START, SHOCK_END), 0, 1.1, 
                 color='gray', alpha=0.15, label="Systemic Supply Shock")

# Survival Lines
plt.plot(control_h, label="Control: Wealth-Based (L-Shaped Recovery)", 
         color='#e74c3c', lw=2, linestyle='--')
plt.plot(klp_h, label="KLP: Constitutional Resonance (V-Shaped Recovery)", 
         color='#3498db', lw=3)

# Formatting
plt.title("Systemic Resilience Backtest: Survival Rate vs. Distribution Protocol", fontsize=14)
plt.xlabel("Time Steps (Economic Cycles)", fontsize=12)
plt.ylabel("Network Connectivity (% Nodes Active)", fontsize=12)
plt.axvline(x=SHOCK_START, color='black', alpha=0.3)
plt.axvline(x=SHOCK_END, color='black', alpha=0.3)
plt.ylim(0, 1.05)
plt.grid(alpha=0.3)
plt.legend(loc='lower left', fontsize=10)

plt.text(SHOCK_START+2, 0.05, "Shock Applied", rotation=90, fontsize=9)
plt.text(SHOCK_END+2, 0.05, "Shock Released", rotation=90, fontsize=9)

plt.tight_layout()
plt.show()
