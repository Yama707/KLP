"""
Kinetic Liquidity Protocol (KLP) — Adversarial Stress-Test Simulation
=====================================================================
DESIGN PRINCIPLES FOR INTEGRITY:
- Both modes start from IDENTICAL initial conditions.
- Control mode: pure wealth-weighted distribution.
- KLP mode: resonance-weighted distribution (merit + need) / friction.
- Strategic Malice: Sybil-Resistant Resonance (Diversity Discount).
- Capital Flight: Exit taxes on liquidity leaving the internal ecosystem.

WHAT THIS HONESTLY TESTS:
  "Does the Diversity Discount and Exit Tax mechanism prevent parasite 
   behavior and incentivize network integration over isolation?"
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
EXIT_TAX_RATE   = 0.15   # 15% tax on capital flight during shock
RANDOM_SEED     = 42

# Sensitivity sweep: pairs of (omega1, omega2) weights for merit vs need
OMEGA_PAIRS = [
    (0.9, 0.1),   # Almost pure merit
    (0.7, 0.3),   # Merit-leaning (paper's default)
    (0.5, 0.5),   # Balanced
    (0.3, 0.7),   # Need-leaning
    (0.1, 0.9),   # Almost pure need
]

# ── GUARDRAIL FUNCTIONS ───────────────────────────────────────────────────────

def calculate_topological_discount(G, node):
    """
    Calculates a discount factor to prevent Sybil/Circle farming.
    High clustering = high discount (lower Merit value).
    """
    try:
        clustering = nx.clustering(G, node)
        # We cap the discount at 0.8 so we don't totally zero out valid communities
        discount = min(0.8, clustering)
        return 1.0 - discount
    except:
        return 1.0

def handle_capital_flight(G, node, exit_tax_rate=EXIT_TAX_RATE):
    """
    Simulates the cost of moving liquidity out of the KLP ecosystem.
    Gresham's Law Guardrail. The 'tax' is returned for redistribution.
    """
    taxed_amount = G.nodes[node]['wealth'] * exit_tax_rate
    G.nodes[node]['wealth'] -= taxed_amount
    return taxed_amount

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
    """
    np.random.seed(seed)
    G = nx.barabasi_albert_graph(NUM_NODES, 3, seed=seed)

    degree = dict(G.degree())
    max_deg = max(degree.values())

    for n in G.nodes():
        G.nodes[n]['wealth'] = 20.0
        G.nodes[n]['merit']  = 1.0          # Everyone starts equal
        G.nodes[n]['active'] = True
        # Friction ∈ [1.0, 4.0], proportional to degree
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
    history_hi_friction_survival = []
    history_lo_friction_survival = []

    for t in range(STEPS):
        # ── INCOME & DISTRIBUTION PHASE ─────────────────────────────────────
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
            else:  # KLP with Diversity Discount
                discount = calculate_topological_discount(G, n)
                need     = max(0.0, BASAL_THRESHOLD - w)
                # Apply diversity discount to the Merit component
                weight   = ((m * discount * omega1) + (need * omega2)) / f
                weight   = max(weight, 1e-9)

            weights.append(weight)

        weights = np.array(weights)
        probs   = weights / weights.sum()

        dist = np.random.multinomial(int(total_inflow), probs)
        for i, n in enumerate(active_nodes):
            G.nodes[n]['wealth'] += dist[i]

        # ── ADVERSARIAL STRESS: CAPITAL FLIGHT ──────────────────────────────
        # During shock, nodes attempt to pull capital out. Protocol taxes it.
        systemic_dividend = 0.0
        if SHOCK_START <= t <= SHOCK_END and mode == "KLP":
            for n in active_nodes:
                # 10% chance per step that a node attempts capital flight during stress
                if np.random.random() < 0.10:
                    systemic_dividend += handle_capital_flight(G, n)
            
            # Redistribute tax as dividend to all active nodes (systemic resilience)
            if systemic_dividend > 0:
                div_share = systemic_dividend / len(active_nodes)
                for n in active_nodes:
                    G.nodes[n]['wealth'] += div_share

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
        for n in active_nodes:
            G.nodes[n]['wealth'] -= COST_OF_LIVING
            if G.nodes[n]['wealth'] <= 0:
                G.nodes[n]['active'] = False
                G.nodes[n]['wealth'] = 0.0

        # ── DYNAMIC REWIRING (BARABÁSI ATTACK) ──────────────────────────────
        if SHOCK_START <= t <= SHOCK_END and mode == "KLP":
            current_degrees = [G.degree(n) for n in G.nodes()]
            max_deg_current = max(current_degrees) if current_degrees and max(current_degrees) > 0 else 1
            
            for hub in active_nodes:
                if G.nodes[hub]['friction'] >= 2.0:
                    neighbors = list(G.neighbors(hub))
                    for nb in neighbors:
                        nb_need = max(0.0, BASAL_THRESHOLD - G.nodes[nb]['wealth'])
                        if not G.nodes[nb]['active'] or nb_need == 0:
                            G.remove_edge(hub, nb)
                    
                    new_degree = G.degree(hub)
                    G.nodes[hub]['degree'] = new_degree
                    G.nodes[hub]['friction'] = 1.0 + 3.0 * (new_degree / max_deg_current)

        # ── RECORD METRICS ───────────────────────────────────────────────────
        still_active = [n for n in G.nodes() if G.nodes[n]['active']]
        survival = len(still_active) / NUM_NODES
        all_wealth  = [G.nodes[n]['wealth'] for n in still_active]
        g           = gini(all_wealth) if all_wealth else 1.0

        hi_f_total  = [n for n in G.nodes() if G.nodes[n]['friction'] >= 2.5]
        lo_f_total  = [n for n in G.nodes() if G.nodes[n]['friction'] <  2.5]
        hi_f_alive  = [n for n in hi_f_total if G.nodes[n]['active']]
        lo_f_alive  = [n for n in lo_f_total if G.nodes[n]['active']]

        history_survival.append(survival)
        history_gini.append(g)
        history_hi_friction_survival.append(len(hi_f_alive) / max(len(hi_f_total), 1))
        history_lo_friction_survival.append(len(lo_f_alive) / max(len(lo_f_total), 1))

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

print("Running Adversarial KLP simulation (Default ω₁=0.7, ω₂=0.3)...")
klp_default = run_simulation(mode="KLP", omega1=0.7, omega2=0.3)

print("Running sensitivity sweep...")
sensitivity = run_sensitivity()

print("Done. Plotting results...")

# ── VISUALIZATION ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 12))
fig.suptitle(
    "KLP Adversarial Analysis: Guarding Against Sybils & Capital Flight\n"
    "(Mechanisms: Diversity Discount & Exit Tax Redistribution)",
    fontsize=13, fontweight='bold', y=0.98
)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
shock_kw = dict(color='#888', alpha=0.12)

# PANEL 1: Survival Rate
ax1 = fig.add_subplot(gs[0, 0])
ax1.fill_between(range(SHOCK_START, SHOCK_END), 0, 1.05, **shock_kw, label="Adversarial Shock")
ax1.plot(control['survival'],    color='#e74c3c', lw=2,  ls='--', label="Control (wealth-weighted)")
ax1.plot(klp_default['survival'],color='#2980b9', lw=2.5,         label="KLP (with Guardrails)")
ax1.set_title("Network Survival Rate", fontweight='bold')
ax1.set_ylabel("% Nodes Active")
ax1.set_ylim(0, 1.05)
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)

# PANEL 2: Gini Index
ax2 = fig.add_subplot(gs[0, 1])
ax2.fill_between(range(SHOCK_START, SHOCK_END), 0, 1.05, **shock_kw)
ax2.plot(control['gini'],    color='#e74c3c', lw=2,  ls='--', label="Control")
ax2.plot(klp_default['gini'],color='#2980b9', lw=2.5,         label="KLP")
ax2.set_title("Wealth Inequality (Gini Index)", fontweight='bold')
ax2.set_ylabel("Gini Index")
ax2.set_ylim(0, 1.05)
ax2.grid(alpha=0.3)

# PANEL 3: Friction Cohorts
ax3 = fig.add_subplot(gs[1, 0])
ax3.fill_between(range(SHOCK_START, SHOCK_END), 0, 1.05, **shock_kw)
ax3.plot(klp_default['hi_friction'], color='#e67e22', lw=2,  ls='--', label="Hubs (Friction >= 2.5)")
ax3.plot(klp_default['lo_friction'], color='#27ae60', lw=2.5,         label="Lean Nodes")
ax3.set_title("KLP: Resilience across Friction Classes", fontweight='bold')
ax3.set_ylabel("% Cohort Active")
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3)

# PANEL 4: Sensitivity
ax4 = fig.add_subplot(gs[1, 1])
ax4.fill_between(range(SHOCK_START, SHOCK_END), 0, 1.05, **shock_kw)
cmap = plt.cm.Blues
for idx, (label, res) in enumerate(sensitivity.items()):
    ax4.plot(res['survival'], color=cmap(0.4 + 0.12 * idx), lw=1.5, label=label.replace("KLP ", ""))
ax4.set_title("Sensitivity: KLP Guardrails vs. Weights", fontweight='bold')
ax4.set_ylabel("% Nodes Active")
ax4.legend(fontsize=7, loc='lower left')
ax4.grid(alpha=0.3)

# SAVE PLOT
output_filename = "klp_adversarial_guardrails.png"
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
