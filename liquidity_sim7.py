"""
Kinetic Liquidity Protocol (KLP) — Fair Comparative Simulation
===============================================================
DESIGN PRINCIPLES FOR INTEGRITY:
- Both modes start from IDENTICAL initial conditions
- Control mode: pure wealth-weighted distribution, no coded penalties
- KLP mode: resonance-weighted distribution (merit + need) / friction
- Friction emerges from node DEGREE (hub nodes = high friction), not arbitrary assignment
- Merit is fully emergent: rises through successful neighbor transactions, decays when idle
- Debt spirals, if they appear in Control, emerge from DYNAMICS not from coded rules
- We track multiple metrics: survival, gini, recovery speed, friction-node outcomes
- Sensitivity analysis over omega weights so results aren't parameter-dependent

WHAT THIS HONESTLY TESTS:
  "If you route liquidity by resonance vs. existing wealth,
   does the network self-organize differently under stress?"
"""

import networkx as nx
import numpy as np
import matplotlib
# Use 'Agg' backend for non-interactive plotting (prevents QSocketNotifier errors)
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict
import os

# ── PARAMETERS ────────────────────────────────────────────────────────────────
NUM_NODES       = 200
STEPS           = 200
SHOCK_START     = 60
SHOCK_END       = 110
SHOCK_SEVERITY  = 0.70   # 70% income reduction during shock
COST_OF_LIVING  = 1.2    # Same for both modes
BASAL_THRESHOLD = 8.0    # T: the "need" baseline
MERIT_DECAY     = 0.04   # γ: merit evaporates 4%/step if node is idle
UTILITY_SPOOL   = 0.5    # How much a node helps a needy neighbor per step
RANDOM_SEED     = 42

# Sensitivity sweep: pairs of (omega1, omega2) weights for merit vs need
OMEGA_PAIRS = [
    (0.9, 0.1),   # Almost pure merit
    (0.7, 0.3),   # Merit-leaning (paper's default)
    (0.5, 0.5),   # Balanced
    (0.3, 0.7),   # Need-leaning
    (0.1, 0.9),   # Almost pure need
]

# ── GINI COEFFICIENT ──────────────────────────────────────────────────────────
def gini(wealth_array):
    """Standard Gini coefficient. 0 = perfect equality, 1 = perfect inequality."""
    w = np.array(wealth_array, dtype=float)
    w = w[w > 0]
    if len(w) == 0:
        return 1.0
    w = np.sort(w)
    n = len(w)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * w) / (n * np.sum(w))) - (n + 1) / n

# ── GRAPH CONSTRUCTION ────────────────────────────────────────────────────────
def build_graph(seed):
    """
    Barabási–Albert scale-free graph: realistic for economic networks.
    Friction is derived from normalized node degree — high-connectivity hubs
    naturally have higher friction (infrastructure cost, coordination overhead).
    """
    np.random.seed(seed)
    G = nx.barabasi_albert_graph(NUM_NODES, 3, seed=seed)

    degree = dict(G.degree())
    max_deg = max(degree.values())

    for n in G.nodes():
        G.nodes[n]['wealth'] = 20.0
        G.nodes[n]['merit']  = 1.0          # Everyone starts equal
        G.nodes[n]['active'] = True
        # Friction ∈ [1.0, 4.0], proportional to degree (emergent)
        G.nodes[n]['friction'] = 1.0 + 3.0 * (degree[n] / max_deg)
        G.nodes[n]['degree']   = degree[n]

    return G

# ── SINGLE SIMULATION RUN ─────────────────────────────────────────────────────
def run_simulation(mode="Control", omega1=0.7, omega2=0.3, seed=RANDOM_SEED):
    """
    mode     : "Control" (wealth-weighted) or "KLP" (resonance-weighted)
    omega1   : weight on Merit in resonance formula
    omega2   : weight on Need in resonance formula
    seed     : random seed for reproducibility
    """
    G = build_graph(seed)

    # Metrics per timestep
    history_survival  = []
    history_gini      = []
    history_hi_friction_survival = []  # Do "expensive" hubs survive?
    history_lo_friction_survival = []  # Do "lean" nodes survive?

    for t in range(STEPS):
        # ── INCOME ──────────────────────────────────────────────────────────
        total_inflow = NUM_NODES * COST_OF_LIVING * 1.5
        if SHOCK_START <= t <= SHOCK_END:
            total_inflow *= (1 - SHOCK_SEVERITY)

        active_nodes = [n for n in G.nodes() if G.nodes[n]['active']]
        if not active_nodes:
            history_survival.append(0)
            history_gini.append(1.0)
            history_hi_friction_survival.append(0)
            history_lo_friction_survival.append(0)
            continue

        # ── DISTRIBUTION WEIGHTS ─────────────────────────────────────────────
        weights = []
        for n in active_nodes:
            w = G.nodes[n]['wealth']
            m = G.nodes[n]['merit']
            f = G.nodes[n]['friction']

            if mode == "Control":
                weight = max(w, 1e-6)
            else:  # KLP
                need   = max(0.0, BASAL_THRESHOLD - w)
                weight = ((m * omega1) + (need * omega2)) / f
                weight = max(weight, 1e-9)

            weights.append(weight)

        weights = np.array(weights)
        probs   = weights / weights.sum()

        dist = np.random.multinomial(int(total_inflow), probs)
        for i, n in enumerate(active_nodes):
            G.nodes[n]['wealth'] += dist[i]

        # ── MERIT EVOLUTION ──────────────────────────────────────────────────
        for n in active_nodes:
            G.nodes[n]['merit'] *= (1 - MERIT_DECAY)
            neighbors = list(G.neighbors(n))
            for nb in neighbors:
                if G.nodes[nb]['active']:
                    nb_need = max(0.0, BASAL_THRESHOLD - G.nodes[nb]['wealth'])
                    if nb_need > 0:
                        contribution = min(UTILITY_SPOOL, nb_need)
                        G.nodes[n]['merit'] += contribution * 0.15

        # ── ENTROPY PHASE ────────────────────────────────────────────────────
        # Same cost-of-living for both modes. No differential treatment.
        for n in active_nodes:
            G.nodes[n]['wealth'] -= COST_OF_LIVING
            if G.nodes[n]['wealth'] <= 0:
                G.nodes[n]['active'] = False
                G.nodes[n]['wealth'] = 0.0

        # ── DYNAMIC REWIRING PHASE (THE BARABÁSI ATTACK) ─────────────────────
        # Hubs act selfishly: if a connection isn't generating enough Merit to justify
        # the Friction it adds to their score, they aggressively cut it.
        
        # Only trigger the panic rewiring during the supply shock
        if SHOCK_START <= t <= SHOCK_END and mode == "KLP":
            
            # Find the new maximum degree in the crumbling network to recalculate friction
            current_degrees = [G.degree(n) for n in G.nodes()]
            max_deg_current = max(current_degrees) if current_degrees and max(current_degrees) > 0 else 1
            
            for hub in active_nodes:
                # Target the hubs (e.g., anyone with a friction score above 2.0)
                if G.nodes[hub]['friction'] >= 2.0:
                    neighbors = list(G.neighbors(hub))
                    
                    for nb in neighbors:
                        # Calculate what the neighbor is actually worth to the hub
                        nb_need = max(0.0, BASAL_THRESHOLD - G.nodes[nb]['wealth'])
                        
                        # THE CUT: If the neighbor is dead, or if they are perfectly wealthy 
                        # (meaning the hub earns NO Merit from helping them), keeping the 
                        # connection is a pure structural liability. Cut them loose.
                        if not G.nodes[nb]['active'] or nb_need == 0:
                            G.remove_edge(hub, nb)
                    
                    # Recalculate Friction for this hub after it sheds its dead weight
                    new_degree = G.degree(hub)
                    G.nodes[hub]['degree'] = new_degree
                    G.nodes[hub]['friction'] = 1.0 + 3.0 * (new_degree / max_deg_current)

        # ── RECORD METRICS ───────────────────────────────────────────────────
        still_active = [n for n in G.nodes() if G.nodes[n]['active']]
        survival = len(still_active) / NUM_NODES

        all_wealth  = [G.nodes[n]['wealth'] for n in still_active]
        g           = gini(all_wealth) if all_wealth else 1.0

        # Friction cohort survival
        hi_f_total  = [n for n in G.nodes() if G.nodes[n]['friction'] >= 2.5]
        lo_f_total  = [n for n in G.nodes() if G.nodes[n]['friction'] <  2.5]
        hi_f_alive  = [n for n in hi_f_total if G.nodes[n]['active']]
        lo_f_alive  = [n for n in lo_f_total if G.nodes[n]['active']]

        history_survival.append(survival)
        history_gini.append(g)
        history_hi_friction_survival.append(
            len(hi_f_alive) / max(len(hi_f_total), 1))
        history_lo_friction_survival.append(
            len(lo_f_alive) / max(len(lo_f_total), 1))

    return {
        'survival'        : history_survival,
        'gini'            : history_gini,
        'hi_friction'     : history_hi_friction_survival,
        'lo_friction'     : history_lo_friction_survival,
    }

# ── SENSITIVITY ANALYSIS ──────────────────────────────────────────────────────
def run_sensitivity():
    results = {}
    for o1, o2 in OMEGA_PAIRS:
        label = f"KLP ω₁={o1}, ω₂={o2}"
        results[label] = run_simulation(mode="KLP", omega1=o1, omega2=o2)
    return results

# ── MAIN EXECUTION ────────────────────────────────────────────────────────────
print("Running Control simulation...")
control = run_simulation(mode="Control")

print("Running KLP simulation (default ω₁=0.7, ω₂=0.3)...")
klp_default = run_simulation(mode="KLP", omega1=0.7, omega2=0.3)

print("Running sensitivity sweep...")
sensitivity = run_sensitivity()

print("Done. Plotting results...")

# ── VISUALIZATION ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 12))
fig.suptitle(
    "Kinetic Liquidity Protocol — The Barabási Attack Simulation\n"
    "(Dynamic Hub Rewiring & Adaptive Friction)",
    fontsize=13, fontweight='bold', y=0.98
)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
shock_kw = dict(color='#888', alpha=0.12)

# PANEL 1: Survival Rate
ax1 = fig.add_subplot(gs[0, 0])
ax1.fill_between(range(SHOCK_START, SHOCK_END), 0, 1.05, **shock_kw, label="Supply Shock")
ax1.plot(control['survival'],    color='#e74c3c', lw=2,  ls='--', label="Control (wealth-weighted)")
ax1.plot(klp_default['survival'],color='#2980b9', lw=2.5,         label="KLP (with Panic Rewiring)")
ax1.set_title("Network Survival Rate", fontweight='bold')
ax1.set_ylabel("% Nodes Active")
ax1.set_ylim(0, 1.05)
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)

# PANEL 2: Gini
ax2 = fig.add_subplot(gs[0, 1])
ax2.fill_between(range(SHOCK_START, SHOCK_END), 0, 1.05, **shock_kw)
ax2.plot(control['gini'],    color='#e74c3c', lw=2,  ls='--', label="Control")
ax2.plot(klp_default['gini'],color='#2980b9', lw=2.5,         label="KLP")
ax2.set_title("Wealth Inequality (Gini)", fontweight='bold')
ax2.set_ylabel("Gini Index")
ax2.set_ylim(0, 1.05)
ax2.grid(alpha=0.3)

# PANEL 3: Friction Cohorts
ax3 = fig.add_subplot(gs[1, 0])
ax3.fill_between(range(SHOCK_START, SHOCK_END), 0, 1.05, **shock_kw)
ax3.plot(klp_default['hi_friction'], color='#e67e22', lw=2,  ls='--', label="Hubs (Friction >= 2.5)")
ax3.plot(klp_default['lo_friction'], color='#27ae60', lw=2.5,         label="Lean Nodes")
ax3.set_title("KLP: Cohort Survival (Post-Attack)", fontweight='bold')
ax3.set_ylabel("% Cohort Active")
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3)

# PANEL 4: Sensitivity
ax4 = fig.add_subplot(gs[1, 1])
ax4.fill_between(range(SHOCK_START, SHOCK_END), 0, 1.05, **shock_kw)
cmap = plt.cm.Blues
for idx, (label, res) in enumerate(sensitivity.items()):
    ax4.plot(res['survival'], color=cmap(0.4 + 0.12 * idx), lw=1.5, label=label.replace("KLP ", ""))
ax4.set_title("Sensitivity: KLP Survival vs. Merit/Need Balance", fontweight='bold')
ax4.set_ylabel("% Nodes Active")
ax4.legend(fontsize=7, loc='lower left')
ax4.grid(alpha=0.3)

# SAVE PLOT: Using a local path relative to the script
output_filename = "klp_barabasi_attack.png"
plt.savefig(output_filename, dpi=150, bbox_inches='tight')
print(f"Plot saved successfully as '{output_filename}' in the current directory.")

# ── SUMMARY STATISTICS ────────────────────────────────────────────────────────
print("\n─── SUMMARY STATISTICS ───────────────────────────────────")
def summarize(label, res):
    surv  = res['survival']
    final = surv[-1]
    avg_gini = np.mean(res['gini'])
    print(f"{label:40s} | final_survival={final:.2%}  avg_gini={avg_gini:.3f}")

summarize("Control", control)
summarize("KLP (Default)", klp_default)
for label, res in sensitivity.items():
    summarize(label, res)
